"""Stage 4 - feature engineering.

features_full  (one row per admission, for analytics and the dashboard)
    clinical: diagnosis / procedure / medication / lab counts, abnormal-lab ratio
    hospital & ICU: hospital LOS, ICU LOS, ICU stays, first ICU unit
    journey: total events, transfers, ICU entries, previous admissions, ICU hours
    encoded categoricals: gender, admission type, insurance, ethnicity group (StringIndexer)
    -> uses WHOLE-STAY information, so it is NOT used for mortality prediction.

features_24h   (one row per admission in the prediction cohort, for the mortality models)
    Only information available at ADMITTIME + 24 h:
      demographics & admission info, prior history (previous admissions / ICU stays),
      ED time, labs charted up to 24 h (counts, abnormal ratio, min/max of key labs),
      medications started on the admission day, ICU entry and transfers in the first 24 h.
    Excluded as leakage: hospital LOS, ICU LOS, discharge location, diagnoses and procedures
    (ICD codes are assigned at discharge), whole-stay counts.
    Cohort: adults (age >= 18) still in hospital and alive 24 h after admission.
"""
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from .common import check, read_parquet, save_json, timed, write_parquet
from .config import Config
from .integrate import register_views

# key labs (MIMIC-III ITEMIDs from D_LABITEMS)
KEY_LABS = {50912: "CREATININE", 51006: "BUN", 51301: "WBC", 51222: "HEMOGLOBIN", 51265: "PLATELETS",
            50983: "SODIUM", 50971: "POTASSIUM", 50882: "BICARBONATE", 50931: "GLUCOSE", 50813: "LACTATE"}

CATEGORICAL_24H = ["GENDER", "ADMISSION_TYPE", "ADMISSION_LOCATION", "INSURANCE", "ETHNICITY_GROUP",
                   "FIRST_ICU_UNIT_24H"]
LABEL = "HOSPITAL_EXPIRE_FLAG"
LEAKAGE_COLUMNS = ["HOSP_LOS_DAYS", "ICU_LOS_DAYS", "DISCHARGE_LOCATION", "DISCHTIME", "DEATHTIME",
                   "N_DIAGNOSES", "N_PROCEDURES", "N_LABS", "N_PRESCRIPTIONS", "TOTAL_EVENTS",
                   "N_ICU_STAYS", "READMIT_30D"]

ETHNICITY_SQL = """
CASE WHEN ETHNICITY LIKE 'WHITE%' THEN 'WHITE'
     WHEN ETHNICITY LIKE 'BLACK%' THEN 'BLACK'
     WHEN ETHNICITY LIKE 'HISPANIC%' THEN 'HISPANIC'
     WHEN ETHNICITY LIKE 'ASIAN%' THEN 'ASIAN'
     WHEN ETHNICITY IN ('UNKNOWN', 'UNKNOWN/NOT SPECIFIED', 'UNABLE TO OBTAIN', 'PATIENT DECLINED TO ANSWER')
          THEN 'UNKNOWN'
     ELSE 'OTHER' END"""

FULL_SQL = f"""
SELECT a.SUBJECT_ID, a.HADM_ID, a.ADMITTIME, a.DISCHTIME, a.AGE, a.GENDER, a.ADMISSION_TYPE,
       a.ADMISSION_LOCATION, a.DISCHARGE_LOCATION, a.INSURANCE, a.ETHNICITY, {ETHNICITY_SQL} AS ETHNICITY_GROUP,
       a.PRIMARY_DX, a.PRIMARY_DX_TITLE,
       a.N_DIAGNOSES, a.N_PROCEDURES, a.N_PRESCRIPTIONS, a.N_DISTINCT_DRUGS, a.N_LABS, a.N_ABNORMAL_LABS,
       COALESCE(a.ABNORMAL_LAB_RATIO, 0) AS ABNORMAL_LAB_RATIO, a.N_DISTINCT_LAB_ITEMS,
       a.HOSP_LOS_DAYS, a.ICU_LOS_DAYS, a.N_ICU_STAYS, COALESCE(a.FIRST_ICU_UNIT, 'NONE') AS FIRST_ICU_UNIT,
       j.TOTAL_EVENTS, j.TRANSFER_COUNT, j.ICU_ENTRIES, j.ICU_HOURS, j.N_DISTINCT_CARE_UNITS,
       a.N_PREV_ADMISSIONS, j.JOURNEY_SPAN_HOURS, j.CARE_UNIT_PATH_RAW,
       a.DAYS_TO_NEXT_ADMISSION, a.READMIT_30D, a.HOSPITAL_EXPIRE_FLAG
FROM admission_level a JOIN journey_features j ON a.HADM_ID = j.HADM_ID
"""


def key_lab_cols():
    cols = []
    for item, name in KEY_LABS.items():
        cols.append(f"MIN(CASE WHEN l.ITEMID = {item} THEN l.VALUENUM END) AS {name}_MIN")
        cols.append(f"MAX(CASE WHEN l.ITEMID = {item} THEN l.VALUENUM END) AS {name}_MAX")
    return ",\n         ".join(cols)


H24_SQL = f"""
WITH cohort AS (
  SELECT * FROM admission_level
  WHERE AGE >= 18
    AND DISCHTIME > ADMITTIME + INTERVAL 24 HOURS
    AND (DEATHTIME IS NULL OR DEATHTIME > ADMITTIME + INTERVAL 24 HOURS)),
lab AS (
  SELECT l.HADM_ID, COUNT(*) AS LAB_COUNT_24H, SUM(l.IS_ABNORMAL) AS ABNORMAL_LAB_COUNT_24H,
         COUNT(DISTINCT l.ITEMID) AS DISTINCT_LAB_ITEMS_24H,
         {key_lab_cols()}
  FROM labevents l JOIN cohort c ON l.HADM_ID = c.HADM_ID
  WHERE l.CHARTTIME <= c.ADMITTIME + INTERVAL 24 HOURS
  GROUP BY l.HADM_ID),
med AS (   -- STARTDATE has day resolution: only drugs started on the admission day are surely < 24 h
  SELECT r.HADM_ID, COUNT(*) AS MED_COUNT_24H, COUNT(DISTINCT r.DRUG) AS DISTINCT_DRUGS_24H
  FROM prescriptions r JOIN cohort c ON r.HADM_ID = c.HADM_ID
  WHERE r.STARTDATE <= CAST(TO_DATE(c.ADMITTIME) AS TIMESTAMP)
  GROUP BY r.HADM_ID),
icu AS (
  SELECT i.HADM_ID, COUNT(*) AS ICU_ENTRIES_24H,
         MIN((UNIX_SECONDS(i.INTIME) - UNIX_SECONDS(c.ADMITTIME)) / 3600.0) AS HOURS_TO_ICU,
         MIN_BY(i.FIRST_CAREUNIT, i.INTIME) AS FIRST_ICU_UNIT_24H
  FROM icustays i JOIN cohort c ON i.HADM_ID = c.HADM_ID
  WHERE i.INTIME <= c.ADMITTIME + INTERVAL 24 HOURS
  GROUP BY i.HADM_ID),
tr AS (
  SELECT t.HADM_ID, COUNT(*) AS TRANSFERS_24H
  FROM transfers t JOIN cohort c ON t.HADM_ID = c.HADM_ID
  WHERE t.EVENTTYPE = 'transfer' AND t.INTIME <= c.ADMITTIME + INTERVAL 24 HOURS
  GROUP BY t.HADM_ID),
prev AS (   -- history from EARLIER admissions only
  SELECT c.HADM_ID, COALESCE(SUM(p.N_ICU_STAYS), 0) AS PREV_ICU_STAYS,
         MIN((UNIX_SECONDS(c.ADMITTIME) - UNIX_SECONDS(p.DISCHTIME)) / 86400.0) AS DAYS_SINCE_LAST_DISCHARGE
  FROM cohort c LEFT JOIN admission_level p
    ON p.SUBJECT_ID = c.SUBJECT_ID AND p.DISCHTIME <= c.ADMITTIME AND p.HADM_ID <> c.HADM_ID
  GROUP BY c.HADM_ID)
SELECT c.SUBJECT_ID, c.HADM_ID, c.ADMITTIME,
       c.AGE, c.GENDER, c.ADMISSION_TYPE, c.ADMISSION_LOCATION, c.INSURANCE,
       {ETHNICITY_SQL.replace('ETHNICITY', 'c.ETHNICITY')} AS ETHNICITY_GROUP,
       c.N_PREV_ADMISSIONS, prev.PREV_ICU_STAYS,
       COALESCE(prev.DAYS_SINCE_LAST_DISCHARGE, 9999.0) AS DAYS_SINCE_LAST_DISCHARGE,
       CASE WHEN c.EDREGTIME IS NOT NULL THEN 1 ELSE 0 END AS HAS_ED_VISIT,
       COALESCE((UNIX_SECONDS(c.EDOUTTIME) - UNIX_SECONDS(c.EDREGTIME)) / 3600.0, 0) AS ED_HOURS,
       COALESCE(lab.LAB_COUNT_24H, 0) AS LAB_COUNT_24H,
       COALESCE(lab.ABNORMAL_LAB_COUNT_24H, 0) AS ABNORMAL_LAB_COUNT_24H,
       CASE WHEN lab.LAB_COUNT_24H > 0 THEN lab.ABNORMAL_LAB_COUNT_24H / lab.LAB_COUNT_24H ELSE 0 END AS ABNORMAL_LAB_RATIO_24H,
       COALESCE(lab.DISTINCT_LAB_ITEMS_24H, 0) AS DISTINCT_LAB_ITEMS_24H,
       {", ".join(f"lab.{n}_MIN, lab.{n}_MAX" for n in KEY_LABS.values())},
       COALESCE(med.MED_COUNT_24H, 0) AS MED_COUNT_24H, COALESCE(med.DISTINCT_DRUGS_24H, 0) AS DISTINCT_DRUGS_24H,
       COALESCE(icu.ICU_ENTRIES_24H, 0) AS ICU_ENTRIES_24H,
       CASE WHEN icu.ICU_ENTRIES_24H > 0 THEN 1 ELSE 0 END AS ICU_WITHIN_24H,
       COALESCE(GREATEST(icu.HOURS_TO_ICU, 0), 24.0) AS HOURS_TO_ICU,
       COALESCE(icu.FIRST_ICU_UNIT_24H, 'NONE') AS FIRST_ICU_UNIT_24H,
       COALESCE(tr.TRANSFERS_24H, 0) AS TRANSFERS_24H,
       COALESCE(lab.LAB_COUNT_24H, 0) + COALESCE(med.MED_COUNT_24H, 0) + COALESCE(tr.TRANSFERS_24H, 0)
         + COALESCE(icu.ICU_ENTRIES_24H, 0) AS EVENTS_24H,
       c.HOSPITAL_EXPIRE_FLAG
FROM cohort c
LEFT JOIN lab  ON c.HADM_ID = lab.HADM_ID
LEFT JOIN med  ON c.HADM_ID = med.HADM_ID
LEFT JOIN icu  ON c.HADM_ID = icu.HADM_ID
LEFT JOIN tr   ON c.HADM_ID = tr.HADM_ID
LEFT JOIN prev ON c.HADM_ID = prev.HADM_ID
"""


def numeric_24h_columns(df):
    skip = {"SUBJECT_ID", "HADM_ID", "ADMITTIME", LABEL} | set(CATEGORICAL_24H)
    return [c for c, t in df.dtypes if c not in skip and t in ("int", "bigint", "double", "float")]


def run(spark: SparkSession, cfg: Config):
    checks = []
    register_views(spark, cfg)
    read_parquet(spark, cfg.integrated_dir / "admission_level").createOrReplaceTempView("admission_level")
    read_parquet(spark, cfg.journey_dir / "journey_features").createOrReplaceTempView("journey_features")
    n_adm = spark.table("admission_level").count()

    with timed("features: full-stay feature table (analytics)"):
        full = spark.sql(FULL_SQL)
        cats = ["GENDER", "ADMISSION_TYPE", "INSURANCE", "ETHNICITY_GROUP"]
        idx = Pipeline(stages=[StringIndexer(inputCol=c, outputCol=c + "_IDX", handleInvalid="keep")
                               for c in cats]).fit(full)
        full = idx.transform(full)
        write_parquet(full, cfg.features_dir / "features_full")
        full = read_parquet(spark, cfg.features_dir / "features_full")
        nf = full.count()
        check(nf == n_adm, f"features_full rows ({nf:,}) == admissions ({n_adm:,})", checks)
        encodings = {c: idx.stages[i].labels for i, c in enumerate(cats)}

    with timed("features: first-24h feature table (models)"):
        h24 = spark.sql(H24_SQL)
        write_parquet(h24, cfg.features_dir / "features_24h")
        h24 = read_parquet(spark, cfg.features_dir / "features_24h")
        n24 = h24.count()
        check(h24.select("HADM_ID").distinct().count() == n24, "features_24h: HADM_ID unique", checks)
        check(n24 <= n_adm, f"features_24h cohort ({n24:,}) <= admissions ({n_adm:,})", checks)
        leaked = [c for c in h24.columns if c in LEAKAGE_COLUMNS]
        check(not leaked, f"features_24h has no leakage columns {leaked}", checks)
        # spot-check the time window: no lab in the 24h counts may be later than ADMITTIME + 24h
        late = spark.sql("""
            SELECT COUNT(*) c FROM labevents l JOIN admission_level a ON l.HADM_ID = a.HADM_ID
            WHERE l.CHARTTIME > a.ADMITTIME + INTERVAL 24 HOURS""").first()["c"]
        lab24 = h24.agg(F.sum("LAB_COUNT_24H")).first()[0]
        total_labs = spark.sql("SELECT COUNT(*) c FROM labevents WHERE HADM_ID IN (SELECT HADM_ID FROM admission_level)").first()["c"]
        check(lab24 <= total_labs - late, "features_24h: lab counts only use labs charted <= 24 h", checks)
        pos = h24.agg(F.avg(LABEL)).first()[0]
        excluded = n_adm - n24
        print(f"  cohort {n24:,} admissions (excluded {excluded:,}: <18 y, or discharged/died within 24 h); "
              f"mortality {pos:.3f}")
        nulls = {c: round(v, 4) for c, v in
                 h24.select([F.avg(F.col(c).isNull().cast("int")).alias(c) for c in h24.columns]).first().asDict().items()
                 if v and v > 0}

    save_json({"features_full_rows": nf, "features_24h_rows": n24, "excluded_from_cohort": excluded,
               "mortality_rate_24h_cohort": pos,
               "full_columns": full.columns, "h24_columns": h24.columns,
               "h24_numeric": numeric_24h_columns(h24), "h24_categorical": CATEGORICAL_24H,
               "leakage_columns_excluded": LEAKAGE_COLUMNS, "h24_null_rates": nulls,
               "categorical_encodings": encodings, "checks": checks}, cfg.metrics_dir / "features_report.json")

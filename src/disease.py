"""Stage 10 - disease intelligence: reusable disease-level analytical tables.

Everything is keyed by ICD-9 diagnosis code and built with Spark SQL from the cleaned and
integrated tables. Written to parquet/disease/:

  dx_admission            one row per (HADM_ID, ICD9_CODE): the diagnosis with its ICD-9 chapter and
                          the admission's demographics and outcomes (bridge table for drill-down)
  admission_drugs         one row per (HADM_ID, DRUG)
  admission_procedures    one row per (HADM_ID, procedure code) with title and ICD-9 procedure chapter
  admission_labs          one row per (HADM_ID, ITEMID) with test and abnormal counts
  admission_steps         ordered pathway steps per admission (admission, care-unit entries,
                          first lab, first medication, discharge/death) with times. Diagnoses
                          and procedures are not steps: MIMIC-III records no time for them.
  disease_profile         one row per diagnosis code: volumes, LOS, ICU, mortality, readmission
  disease_medications     (code, drug)       frequency, share, lift and observed outcomes
  disease_procedures      (code, procedure)  same
  disease_labs            (code, lab test)   frequency, tests per admission, abnormal share
  disease_secondary_dx    (code, other code) co-recorded diagnoses with lift
  disease_discharge       (code, discharge location)
  disease_pathways        (code, full step path) share and observed outcomes
  disease_transitions     (code, step number, from step, to step) share, time between, outcomes

Definitions
  * "Disease" = an ICD-9 code recorded for the admission in any position (IS_PRIMARY marks the
    first-listed code). Codes are billing codes assigned at discharge.
  * LIFT = share of the disease's admissions with the item / share of all admissions with it.
    Lift near 1 means the item is simply common in the hospital, not specific to the disease.
  * Outcomes next to an item are observed rates among admissions that have both the diagnosis
    and the item. They are descriptive: not adjusted, not evidence of treatment effect.
  * Readmission: next admission of the same patient within 30 days of discharge, among
    admissions discharged alive.
"""
from pyspark.sql import SparkSession

from .common import check, read_parquet, save_json, timed, write_parquet
from .config import Config
from .integrate import register_views

# ICD-9-CM diagnosis chapters (first three digits of the code; V and E codes are supplementary)
DX_CHAPTERS = [(1, 139, "Infectious and parasitic diseases"), (140, 239, "Neoplasms"),
               (240, 279, "Endocrine, nutritional, metabolic, immunity"), (280, 289, "Blood and blood-forming organs"),
               (290, 319, "Mental disorders"), (320, 389, "Nervous system and sense organs"),
               (390, 459, "Circulatory system"), (460, 519, "Respiratory system"), (520, 579, "Digestive system"),
               (580, 629, "Genitourinary system"), (630, 679, "Pregnancy, childbirth, puerperium"),
               (680, 709, "Skin and subcutaneous tissue"), (710, 739, "Musculoskeletal and connective tissue"),
               (740, 759, "Congenital anomalies"), (760, 779, "Perinatal conditions"),
               (780, 799, "Symptoms, signs, ill-defined conditions"), (800, 999, "Injury and poisoning")]
# ICD-9-CM volume 3 procedure chapters (first two digits of the code)
PX_CHAPTERS = [(0, 0, "Procedures and interventions, NEC"), (1, 5, "Nervous system"), (6, 7, "Endocrine system"),
               (8, 16, "Eye"), (17, 17, "Other miscellaneous procedures"), (18, 20, "Ear"),
               (21, 29, "Nose, mouth, pharynx"), (30, 34, "Respiratory system"), (35, 39, "Cardiovascular system"),
               (40, 41, "Hemic and lymphatic system"), (42, 54, "Digestive system"), (55, 59, "Urinary system"),
               (60, 64, "Male genital organs"), (65, 71, "Female genital organs"), (72, 75, "Obstetrical procedures"),
               (76, 84, "Musculoskeletal system"), (85, 86, "Integumentary system"),
               (87, 99, "Miscellaneous diagnostic and therapeutic")]

MIN_ADMISSIONS = 5      # item tables are built for diagnoses with at least this many admissions
TOP_ITEMS = 40          # items kept per diagnosis in each item table
MAX_STEPS = 10          # pathway steps kept per admission for the transition table


def dx_chapter_sql(col):
    ranges = " ".join(f"WHEN TRY_CAST(SUBSTR({col}, 1, 3) AS INT) BETWEEN {a} AND {b} THEN '{n}'" for a, b, n in DX_CHAPTERS)
    return (f"CASE WHEN {col} LIKE 'V%' THEN 'Supplementary factors (V codes)' "
            f"WHEN {col} LIKE 'E%' THEN 'External causes (E codes)' {ranges} ELSE 'Unknown' END")


def px_chapter_sql(col):
    ranges = " ".join(f"WHEN TRY_CAST(SUBSTR({col}, 1, 2) AS INT) BETWEEN {a} AND {b} THEN '{n}'" for a, b, n in PX_CHAPTERS)
    return f"CASE {ranges} ELSE 'Unknown' END"


DX_ADMISSION_SQL = f"""
WITH d AS (
  SELECT HADM_ID, ICD9_CODE, MIN(COALESCE(SEQ_NUM, 999)) AS SEQ_NUM
  FROM diagnoses_icd WHERE ICD9_CODE IS NOT NULL GROUP BY HADM_ID, ICD9_CODE)
SELECT /*+ BROADCAST(t) */ d.ICD9_CODE, f.HADM_ID, f.SUBJECT_ID, d.SEQ_NUM,
       CASE WHEN d.ICD9_CODE = f.PRIMARY_DX THEN 1 ELSE 0 END AS IS_PRIMARY,
       t.SHORT_TITLE AS TITLE, t.LONG_TITLE,
       SUBSTR(d.ICD9_CODE, 1, CASE WHEN d.ICD9_CODE LIKE 'E%' THEN 4 ELSE 3 END) AS DX_CATEGORY,
       {dx_chapter_sql('d.ICD9_CODE')} AS CHAPTER,
       f.ADMITTIME, f.AGE,
       CASE WHEN f.AGE < 18 THEN '<18' WHEN f.AGE < 45 THEN '18-44' WHEN f.AGE < 65 THEN '45-64'
            WHEN f.AGE < 80 THEN '65-79' WHEN f.AGE >= 80 THEN '80+' ELSE 'unknown' END AS AGE_GROUP,
       f.GENDER, f.ADMISSION_TYPE, f.DISCHARGE_LOCATION, f.HOSP_LOS_DAYS, f.ICU_LOS_DAYS, f.N_ICU_STAYS,
       f.N_DIAGNOSES, f.N_PREV_ADMISSIONS, f.HOSPITAL_EXPIRE_FLAG, f.READMIT_30D
FROM d JOIN features_full f ON d.HADM_ID = f.HADM_ID
LEFT JOIN d_icd_diagnoses t ON d.ICD9_CODE = t.ICD9_CODE
"""

PROFILE_SQL = """
SELECT ICD9_CODE, MAX(TITLE) AS TITLE, MAX(LONG_TITLE) AS LONG_TITLE, MAX(CHAPTER) AS CHAPTER,
       COUNT(*) AS N_ADMISSIONS, COUNT(DISTINCT SUBJECT_ID) AS N_PATIENTS, SUM(IS_PRIMARY) AS N_AS_PRIMARY,
       ROUND(AVG(AGE), 1) AS MEAN_AGE,
       ROUND(AVG(CASE WHEN GENDER = 'F' THEN 1.0 ELSE 0.0 END), 4) AS SHARE_FEMALE,
       ROUND(AVG(HOSP_LOS_DAYS), 2) AS MEAN_LOS_DAYS,
       ROUND(PERCENTILE(HOSP_LOS_DAYS, 0.5), 2) AS MEDIAN_LOS_DAYS,
       ROUND(PERCENTILE(HOSP_LOS_DAYS, 0.25), 2) AS P25_LOS_DAYS,
       ROUND(PERCENTILE(HOSP_LOS_DAYS, 0.75), 2) AS P75_LOS_DAYS,
       SUM(CASE WHEN N_ICU_STAYS > 0 THEN 1 ELSE 0 END) AS N_ICU_ADMISSIONS,
       ROUND(AVG(CASE WHEN N_ICU_STAYS > 0 THEN 1.0 ELSE 0.0 END), 4) AS ICU_RATE,
       ROUND(AVG(CASE WHEN N_ICU_STAYS > 0 THEN ICU_LOS_DAYS END), 2) AS MEAN_ICU_LOS_DAYS,
       ROUND(PERCENTILE(CASE WHEN N_ICU_STAYS > 0 THEN ICU_LOS_DAYS END, 0.5), 2) AS MEDIAN_ICU_LOS_DAYS,
       SUM(HOSPITAL_EXPIRE_FLAG) AS N_DEATHS,
       ROUND(AVG(HOSPITAL_EXPIRE_FLAG), 4) AS MORTALITY,
       ROUND(PERCENTILE(CASE WHEN HOSPITAL_EXPIRE_FLAG = 1 THEN HOSP_LOS_DAYS END, 0.5), 2) AS MEDIAN_DAYS_TO_DEATH,
       SUM(CASE WHEN HOSPITAL_EXPIRE_FLAG = 0 THEN 1 ELSE 0 END) AS N_DISCHARGED_ALIVE,
       SUM(CASE WHEN HOSPITAL_EXPIRE_FLAG = 0 THEN READMIT_30D ELSE 0 END) AS N_READMIT_30D,
       ROUND(AVG(CASE WHEN HOSPITAL_EXPIRE_FLAG = 0 THEN READMIT_30D END), 4) AS READMIT_30D_RATE
FROM dx_admission GROUP BY ICD9_CODE
"""


def item_sql(item_view, item_cols, extra_aggs="", n_adm=1):
    """Diagnosis x item table: join the (HADM_ID, item) table to dx_admission, aggregate, add lift
    against the item's share of all admissions, keep the TOP_ITEMS most frequent items per code."""
    keys = ", ".join(f"i.{c}" for c in item_cols)
    return f"""
    WITH overall AS (
      SELECT {item_cols[0]} AS K, COUNT(DISTINCT HADM_ID) / {float(n_adm)} AS OVERALL_SHARE
      FROM {item_view} GROUP BY {item_cols[0]}),
    agg AS (
      SELECT d.ICD9_CODE, {keys},
             COUNT(*) AS N_ADMISSIONS, COUNT(DISTINCT d.SUBJECT_ID) AS N_PATIENTS,
             ROUND(AVG(d.HOSPITAL_EXPIRE_FLAG), 4) AS MORTALITY,
             ROUND(PERCENTILE_APPROX(d.HOSP_LOS_DAYS, 0.5), 2) AS MEDIAN_LOS_DAYS,
             ROUND(AVG(CASE WHEN d.N_ICU_STAYS > 0 THEN d.ICU_LOS_DAYS END), 2) AS MEAN_ICU_LOS_DAYS{extra_aggs}
      FROM dx_admission d JOIN big_dx b ON d.ICD9_CODE = b.ICD9_CODE
      JOIN {item_view} i ON d.HADM_ID = i.HADM_ID
      GROUP BY d.ICD9_CODE, {keys}),
    ranked AS (
      SELECT a.*, b.N AS N_DISEASE_ADMISSIONS, ROUND(a.N_ADMISSIONS / b.N, 4) AS SHARE,
             ROUND(o.OVERALL_SHARE, 4) AS OVERALL_SHARE,
             ROUND((a.N_ADMISSIONS / b.N) / o.OVERALL_SHARE, 3) AS LIFT,
             ROW_NUMBER() OVER (PARTITION BY a.ICD9_CODE ORDER BY a.N_ADMISSIONS DESC, a.{item_cols[0]}) AS RANK
      FROM agg a JOIN big_dx b ON a.ICD9_CODE = b.ICD9_CODE
      JOIN overall o ON a.{item_cols[0]} = o.K)
    SELECT * FROM ranked WHERE RANK <= {TOP_ITEMS}"""


STEPS_SQL = """
WITH a AS (SELECT HADM_ID, SUBJECT_ID, ADMITTIME, DISCHTIME, HOSPITAL_EXPIRE_FLAG, DISCHARGE_LOCATION FROM admission_level),
units AS (
  SELECT t.HADM_ID, t.INTIME, COALESCE(t.CURR_CAREUNIT, 'WARD') AS UNIT,
         LAG(COALESCE(t.CURR_CAREUNIT, 'WARD')) OVER (PARTITION BY t.HADM_ID ORDER BY t.INTIME, t.ROW_ID) AS PREV_UNIT
  FROM transfers t JOIN a ON t.HADM_ID = a.HADM_ID
  WHERE t.EVENTTYPE IN ('admit', 'transfer') AND t.INTIME <= a.DISCHTIME),
raw AS (
  SELECT HADM_ID, ADMITTIME AS T, 0 AS PRI, 'Admission' AS STEP FROM a
  UNION ALL
  SELECT HADM_ID, INTIME, 1, CASE WHEN UNIT = 'WARD' THEN 'Ward' ELSE CONCAT('ICU: ', UNIT) END
  FROM units WHERE PREV_UNIT IS NULL OR PREV_UNIT <> UNIT
  UNION ALL
  SELECT l.HADM_ID, MIN(l.CHARTTIME), 2, 'First lab test'
  FROM labevents l JOIN a ON l.HADM_ID = a.HADM_ID WHERE l.CHARTTIME <= a.DISCHTIME GROUP BY l.HADM_ID
  UNION ALL
  -- PRESCRIPTIONS has start DATES only: the first order is placed at midday of its start date
  -- (midpoint of the day), then kept inside the stay
  SELECT r.HADM_ID, LEAST(MIN(r.STARTDATE) + INTERVAL 12 HOURS, MAX(a.DISCHTIME)), 3, 'First medication order'
  FROM prescriptions r JOIN a ON r.HADM_ID = a.HADM_ID WHERE r.STARTDATE <= a.DISCHTIME GROUP BY r.HADM_ID
  UNION ALL
  SELECT HADM_ID, DISCHTIME, 9,
         CASE WHEN HOSPITAL_EXPIRE_FLAG = 1 THEN 'Death in hospital'
              WHEN UPPER(DISCHARGE_LOCATION) LIKE '%HOSPICE%' THEN 'Discharge: hospice'
              WHEN UPPER(DISCHARGE_LOCATION) LIKE 'HOME%' THEN 'Discharge: home'
              ELSE 'Discharge: other facility' END
  FROM a),
clamped AS (  -- pre-admission labs and date-only medication starts are moved to the admission time
  SELECT r.HADM_ID, a.SUBJECT_ID, GREATEST(r.T, a.ADMITTIME) AS T, r.PRI, r.STEP, a.ADMITTIME
  FROM raw r JOIN a ON r.HADM_ID = a.HADM_ID),
numbered AS (
  SELECT *, ROW_NUMBER() OVER (PARTITION BY HADM_ID ORDER BY T, PRI, STEP) AS STEP_NO FROM clamped)
SELECT HADM_ID, SUBJECT_ID, STEP_NO, STEP, T AS STEP_TIME,
       ROUND((UNIX_SECONDS(T) - UNIX_SECONDS(ADMITTIME)) / 3600.0, 2) AS HOURS_SINCE_ADMIT,
       LEAD(STEP) OVER (PARTITION BY HADM_ID ORDER BY STEP_NO) AS NEXT_STEP,
       ROUND((UNIX_SECONDS(LEAD(T) OVER (PARTITION BY HADM_ID ORDER BY STEP_NO)) - UNIX_SECONDS(T)) / 3600.0, 2) AS HOURS_TO_NEXT
FROM numbered
"""

PATHWAYS_SQL = """
WITH p AS (
  -- the final step (discharge destination / death) is left out of the pathway text, so the
  -- observed outcomes of a pathway are not fixed by its own definition
  SELECT HADM_ID, CONCAT_WS(' > ', TRANSFORM(SORT_ARRAY(COLLECT_LIST(STRUCT(STEP_NO, STEP))), x -> x.STEP)) AS PATHWAY,
         COUNT(*) AS N_STEPS
  FROM admission_steps WHERE NEXT_STEP IS NOT NULL GROUP BY HADM_ID),
agg AS (
  SELECT d.ICD9_CODE, p.PATHWAY, MAX(p.N_STEPS) AS N_STEPS, COUNT(*) AS N_ADMISSIONS,
         COUNT(DISTINCT d.SUBJECT_ID) AS N_PATIENTS,
         ROUND(AVG(d.HOSPITAL_EXPIRE_FLAG), 4) AS MORTALITY,
         ROUND(PERCENTILE_APPROX(d.HOSP_LOS_DAYS, 0.5), 2) AS MEDIAN_LOS_DAYS,
         ROUND(AVG(d.ICU_LOS_DAYS), 2) AS MEAN_ICU_LOS_DAYS
  FROM dx_admission d JOIN big_dx b ON d.ICD9_CODE = b.ICD9_CODE JOIN p ON d.HADM_ID = p.HADM_ID
  GROUP BY d.ICD9_CODE, p.PATHWAY)
SELECT a.*, ROUND(a.N_ADMISSIONS / b.N, 4) AS SHARE,
       ROW_NUMBER() OVER (PARTITION BY a.ICD9_CODE ORDER BY a.N_ADMISSIONS DESC, a.PATHWAY) AS RANK
FROM agg a JOIN big_dx b ON a.ICD9_CODE = b.ICD9_CODE
QUALIFY RANK <= 25
"""

TRANSITIONS_SQL = f"""
SELECT d.ICD9_CODE, s.STEP_NO, s.STEP AS FROM_STEP, s.NEXT_STEP AS TO_STEP,
       COUNT(*) AS N_ADMISSIONS, COUNT(DISTINCT d.SUBJECT_ID) AS N_PATIENTS,
       ROUND(COUNT(*) / MAX(b.N), 4) AS SHARE_OF_DISEASE_ADMISSIONS,
       ROUND(AVG(s.HOURS_TO_NEXT), 2) AS MEAN_HOURS, ROUND(PERCENTILE_APPROX(s.HOURS_TO_NEXT, 0.5), 2) AS MEDIAN_HOURS,
       ROUND(AVG(d.HOSPITAL_EXPIRE_FLAG), 4) AS MORTALITY,
       ROUND(PERCENTILE_APPROX(d.HOSP_LOS_DAYS, 0.5), 2) AS MEDIAN_LOS_DAYS
FROM dx_admission d JOIN big_dx b ON d.ICD9_CODE = b.ICD9_CODE
JOIN admission_steps s ON d.HADM_ID = s.HADM_ID
WHERE s.NEXT_STEP IS NOT NULL AND s.STEP_NO <= {MAX_STEPS}
GROUP BY d.ICD9_CODE, s.STEP_NO, s.STEP, s.NEXT_STEP
"""


def run(spark: SparkSession, cfg: Config):
    checks, out, D = [], {}, cfg.disease_dir
    D.mkdir(parents=True, exist_ok=True)
    register_views(spark, cfg)
    read_parquet(spark, cfg.features_dir / "features_full").createOrReplaceTempView("features_full")
    read_parquet(spark, cfg.integrated_dir / "admission_level").createOrReplaceTempView("admission_level")
    n_adm = spark.table("features_full").count()

    def save(df, name, sort_cols=None, parts=None):
        write_parquet(df, D / name, partitions=parts, sort_cols=sort_cols)
        d = read_parquet(spark, D / name)
        d.createOrReplaceTempView(name)
        out.setdefault("rows", {})[name] = d.count()
        return d

    with timed("disease: diagnosis-admission bridge + mappings"):
        dxa = save(spark.sql(DX_ADMISSION_SQL), "dx_admission", sort_cols=["ICD9_CODE", "HADM_ID"], parts=4)
        n_src = spark.sql("SELECT COUNT(*) c FROM (SELECT DISTINCT HADM_ID, ICD9_CODE FROM diagnoses_icd "
                          "WHERE ICD9_CODE IS NOT NULL AND HADM_ID IN (SELECT HADM_ID FROM features_full))").first()["c"]
        check(out["rows"]["dx_admission"] == n_src,
              f"dx_admission rows ({out['rows']['dx_admission']:,}) == distinct (HADM_ID, ICD9_CODE) in DIAGNOSES_ICD ({n_src:,})", checks)
        prim = dxa.where("IS_PRIMARY = 1").count()
        with_dx = spark.sql("SELECT COUNT(*) c FROM features_full WHERE PRIMARY_DX IS NOT NULL").first()["c"]
        check(prim == with_dx, f"exactly one primary diagnosis row per admission with diagnoses ({prim:,} == {with_dx:,})", checks)
        m = spark.sql("""SELECT AVG(CASE WHEN TITLE IS NULL THEN 1.0 ELSE 0.0 END) AS no_title,
                                AVG(CASE WHEN CHAPTER = 'Unknown' THEN 1.0 ELSE 0.0 END) AS no_chapter
                         FROM dx_admission""").first()
        out["dx_rows_without_dictionary_title"] = round(m["no_title"], 4)
        out["dx_rows_without_chapter"] = round(m["no_chapter"], 4)
        out["chapters"] = [r.asDict() for r in spark.sql(
            "SELECT CHAPTER, COUNT(DISTINCT ICD9_CODE) AS N_CODES, COUNT(*) AS N_DX_ROWS, COUNT(DISTINCT HADM_ID) AS N_ADMISSIONS "
            "FROM dx_admission GROUP BY CHAPTER ORDER BY N_ADMISSIONS DESC").collect()]
        print(f"  dictionary title missing for {m['no_title']:.2%} of rows; chapter unknown for {m['no_chapter']:.2%}")

    with timed("disease: admission x drug / procedure / lab tables"):
        save(spark.sql("""
            SELECT r.HADM_ID, r.DRUG, COUNT(*) AS N_ORDERS, MAX(r.DRUG_TYPE) AS DRUG_TYPE,
                   MIN(DATEDIFF(r.STARTDATE, a.ADMITTIME)) AS FIRST_DAY,
                   SUM(DATEDIFF(COALESCE(r.ENDDATE, r.STARTDATE), r.STARTDATE) + 1) AS ORDER_DAYS
            FROM prescriptions r JOIN admission_level a ON r.HADM_ID = a.HADM_ID
            WHERE r.DRUG IS NOT NULL AND r.STARTDATE <= a.DISCHTIME
            GROUP BY r.HADM_ID, r.DRUG"""), "admission_drugs", sort_cols=["HADM_ID"], parts=4)
        save(spark.sql(f"""
            SELECT /*+ BROADCAST(t) */ p.HADM_ID, p.ICD9_CODE AS PROC_CODE, MIN(p.SEQ_NUM) AS SEQ_NUM,
                   MAX(t.SHORT_TITLE) AS PROC_TITLE, MAX(t.LONG_TITLE) AS PROC_LONG_TITLE,
                   {px_chapter_sql('p.ICD9_CODE')} AS PROC_CHAPTER
            FROM procedures_icd p JOIN admission_level a ON p.HADM_ID = a.HADM_ID
            LEFT JOIN d_icd_procedures t ON p.ICD9_CODE = t.ICD9_CODE
            WHERE p.ICD9_CODE IS NOT NULL GROUP BY p.HADM_ID, p.ICD9_CODE"""),
             "admission_procedures", sort_cols=["HADM_ID"], parts=1)
        save(spark.sql("""
            SELECT /*+ BROADCAST(t) */ l.HADM_ID, l.ITEMID, MAX(COALESCE(t.LABEL, CAST(l.ITEMID AS STRING))) AS LAB,
                   MAX(t.FLUID) AS FLUID, MAX(t.CATEGORY) AS CATEGORY, COUNT(*) AS N_TESTS,
                   SUM(l.IS_ABNORMAL) AS N_ABNORMAL
            FROM labevents l JOIN admission_level a ON l.HADM_ID = a.HADM_ID
            LEFT JOIN d_labitems t ON l.ITEMID = t.ITEMID
            GROUP BY l.HADM_ID, l.ITEMID"""), "admission_labs", sort_cols=["HADM_ID"], parts=4)
        for name, key in (("admission_drugs", "DRUG"), ("admission_procedures", "PROC_CODE"), ("admission_labs", "ITEMID")):
            dup = spark.sql(f"SELECT COUNT(*) c FROM (SELECT 1 FROM {name} GROUP BY HADM_ID, {key} HAVING COUNT(*) > 1)").first()["c"]
            check(dup == 0, f"{name}: (HADM_ID, {key}) unique", checks)
        lab_sum = spark.sql("SELECT SUM(N_TESTS) s FROM admission_labs").first()["s"]
        lab_src = spark.sql("SELECT COUNT(*) c FROM labevents l JOIN admission_level a ON l.HADM_ID = a.HADM_ID").first()["c"]
        check(lab_sum == lab_src, f"admission_labs test counts add up to linked LABEVENTS rows ({lab_src:,})", checks)
        out["procedure_rows_without_title"] = spark.sql(
            "SELECT ROUND(AVG(CASE WHEN PROC_TITLE IS NULL THEN 1.0 ELSE 0.0 END), 4) c FROM admission_procedures").first()["c"]

    with timed("disease: profile per diagnosis"):
        prof = save(spark.sql(PROFILE_SQL).coalesce(1), "disease_profile")
        tot = prof.selectExpr("SUM(N_ADMISSIONS) s").first()["s"]
        check(tot == out["rows"]["dx_admission"], "disease_profile admissions add up to dx_admission rows", checks)
        spark.sql(f"SELECT ICD9_CODE, N_ADMISSIONS AS N FROM disease_profile WHERE N_ADMISSIONS >= {MIN_ADMISSIONS}") \
            .cache().createOrReplaceTempView("big_dx")
        out["n_diagnosis_codes"] = prof.count()
        out["n_codes_with_item_tables"] = spark.table("big_dx").count()
        out["min_admissions_for_item_tables"] = MIN_ADMISSIONS
        print(f"  {out['n_diagnosis_codes']:,} diagnosis codes; {out['n_codes_with_item_tables']:,} with >= {MIN_ADMISSIONS} admissions")

    with timed("disease: medications, procedures, labs, co-diagnoses, discharge per diagnosis"):
        save(spark.sql(item_sql("admission_drugs", ["DRUG"], n_adm=n_adm)), "disease_medications",
             sort_cols=["ICD9_CODE", "RANK"], parts=2)
        save(spark.sql(item_sql("admission_procedures", ["PROC_CODE", "PROC_TITLE", "PROC_CHAPTER"], n_adm=n_adm)),
             "disease_procedures", sort_cols=["ICD9_CODE", "RANK"], parts=1)
        lab_aggs = """,
             SUM(i.N_TESTS) AS N_TEST_EVENTS, ROUND(AVG(i.N_TESTS), 2) AS MEAN_TESTS_PER_ADMISSION,
             PERCENTILE_APPROX(i.N_TESTS, 0.5) AS MEDIAN_TESTS_PER_ADMISSION,
             SUM(i.N_ABNORMAL) AS N_ABNORMAL_EVENTS,
             ROUND(SUM(i.N_ABNORMAL) / SUM(i.N_TESTS), 4) AS ABNORMAL_EVENT_SHARE,
             ROUND(AVG(CASE WHEN i.N_ABNORMAL > 0 THEN 1.0 ELSE 0.0 END), 4) AS SHARE_ADM_WITH_ABNORMAL,
             ROUND(AVG(CASE WHEN i.N_ABNORMAL > 0 THEN d.HOSPITAL_EXPIRE_FLAG END), 4) AS MORTALITY_IF_ABNORMAL,
             ROUND(AVG(CASE WHEN i.N_ABNORMAL = 0 THEN d.HOSPITAL_EXPIRE_FLAG END), 4) AS MORTALITY_IF_NORMAL"""
        save(spark.sql(item_sql("admission_labs", ["ITEMID", "LAB", "FLUID"], lab_aggs, n_adm)), "disease_labs",
             sort_cols=["ICD9_CODE", "RANK"], parts=2)
        spark.sql("SELECT HADM_ID, ICD9_CODE AS OTHER_CODE, TITLE AS OTHER_TITLE, CHAPTER AS OTHER_CHAPTER FROM dx_admission") \
            .createOrReplaceTempView("other_dx")
        sec = spark.sql(item_sql("other_dx", ["OTHER_CODE", "OTHER_TITLE", "OTHER_CHAPTER"], n_adm=n_adm)
                        .replace("JOIN other_dx i ON d.HADM_ID = i.HADM_ID",
                                 "JOIN other_dx i ON d.HADM_ID = i.HADM_ID AND d.ICD9_CODE <> i.OTHER_CODE"))
        save(sec, "disease_secondary_dx", sort_cols=["ICD9_CODE", "RANK"], parts=2)
        save(spark.sql("""
            SELECT d.ICD9_CODE, COALESCE(d.DISCHARGE_LOCATION, 'UNKNOWN') AS DISCHARGE_LOCATION, COUNT(*) AS N_ADMISSIONS,
                   ROUND(COUNT(*) / MAX(b.N), 4) AS SHARE, ROUND(PERCENTILE_APPROX(d.HOSP_LOS_DAYS, 0.5), 2) AS MEDIAN_LOS_DAYS
            FROM dx_admission d JOIN big_dx b ON d.ICD9_CODE = b.ICD9_CODE
            GROUP BY d.ICD9_CODE, COALESCE(d.DISCHARGE_LOCATION, 'UNKNOWN')""").coalesce(1), "disease_discharge")
        bad = spark.sql("SELECT COUNT(*) c FROM disease_medications WHERE SHARE > 1 OR N_ADMISSIONS > N_DISEASE_ADMISSIONS").first()["c"] \
            + spark.sql("SELECT COUNT(*) c FROM disease_labs WHERE SHARE > 1").first()["c"] \
            + spark.sql("SELECT COUNT(*) c FROM disease_secondary_dx WHERE SHARE > 1").first()["c"]
        check(bad == 0, "item tables: no item is counted in more admissions than the diagnosis has (no join duplication)", checks)
        ds_tot = spark.sql("SELECT SUM(N_ADMISSIONS) s FROM disease_discharge").first()["s"]
        big_tot = spark.sql("SELECT SUM(N) s FROM big_dx").first()["s"]
        check(ds_tot == big_tot, "disease_discharge counts add up to the diagnoses' admissions", checks)

    with timed("disease: pathway steps per admission"):
        steps = save(spark.sql(STEPS_SQL), "admission_steps", sort_cols=["HADM_ID", "STEP_NO"], parts=2)
        first_ok = steps.where("STEP_NO = 1 AND STEP = 'Admission'").count()
        last_ok = steps.where("NEXT_STEP IS NULL AND (STEP LIKE 'Discharge%' OR STEP = 'Death in hospital')").count()
        check(first_ok == n_adm, f"every admission's pathway starts with 'Admission' ({first_ok:,} of {n_adm:,})", checks)
        check(last_ok == n_adm, f"every admission's pathway ends with discharge or death ({last_ok:,} of {n_adm:,})", checks)
        neg = steps.where("HOURS_TO_NEXT < 0").count()
        check(neg == 0, "pathway steps are in time order (no negative time between steps)", checks)
        out["steps_per_admission"] = round(out["rows"]["admission_steps"] / n_adm, 2)
        out["step_counts"] = {r["STEP"]: r["count"] for r in steps.groupBy("STEP").count().collect()}

    with timed("disease: pathways and transitions per diagnosis"):
        save(spark.sql(PATHWAYS_SQL), "disease_pathways", sort_cols=["ICD9_CODE", "RANK"], parts=1)
        save(spark.sql(TRANSITIONS_SQL), "disease_transitions", sort_cols=["ICD9_CODE", "STEP_NO"], parts=1)
        bad = spark.sql("""SELECT COUNT(*) c FROM (SELECT ICD9_CODE, STEP_NO, SUM(SHARE_OF_DISEASE_ADMISSIONS) s
                           FROM disease_transitions GROUP BY ICD9_CODE, STEP_NO HAVING s > 1.001)""").first()["c"]
        check(bad == 0, "disease_transitions: shares at each step number sum to at most 100% per diagnosis", checks)
        s1 = spark.sql("""SELECT COUNT(*) c FROM (SELECT t.ICD9_CODE FROM disease_transitions t JOIN big_dx b
                          ON t.ICD9_CODE = b.ICD9_CODE WHERE t.STEP_NO = 1
                          GROUP BY t.ICD9_CODE HAVING SUM(t.N_ADMISSIONS) <> MAX(b.N))""").first()["c"]
        check(s1 == 0, "disease_transitions: step-1 transitions cover every admission of each diagnosis", checks)

    top = spark.sql("""SELECT ICD9_CODE, TITLE, CHAPTER, N_ADMISSIONS, N_PATIENTS, MEDIAN_LOS_DAYS, ICU_RATE, MORTALITY,
                              READMIT_30D_RATE FROM disease_profile ORDER BY N_ADMISSIONS DESC LIMIT 10""").collect()
    out["top_diagnoses"] = [r.asDict() for r in top]
    out["checks"] = checks
    save_json(out, cfg.metrics_dir / "disease_report.json")
    spark.catalog.clearCache()

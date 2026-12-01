"""Stage 2 - integration with Spark SQL.

Registers the cleaned Parquet tables as temp views and builds four integrated datasets:
  admission_level  one row per HADM_ID
  patient_level    one row per SUBJECT_ID
  icu_level        one row per ICUSTAY_ID
  event_level      one row per lab event linked to an admission (enriched with D_LABITEMS)
Every one-to-many table is aggregated to the join key BEFORE it is joined, so joins never
multiply rows; row counts are checked against the driving table afterwards.
"""
from pyspark.sql import SparkSession

from .common import check, pq, read_parquet, save_json, timed, write_parquet
from .config import Config

VIEWS = ["PATIENTS", "ADMISSIONS", "ICUSTAYS", "TRANSFERS", "DIAGNOSES_ICD", "PROCEDURES_ICD",
         "LABEVENTS", "PRESCRIPTIONS", "D_ICD_DIAGNOSES", "D_ICD_PROCEDURES", "D_LABITEMS"]


def register_views(spark: SparkSession, cfg: Config):
    present = []
    for v in VIEWS:
        p = cfg.clean_dir / v
        if p.exists():
            read_parquet(spark, p).createOrReplaceTempView(v.lower())
            present.append(v)
        else:
            # empty view with no rows so the SQL still runs when an optional table is absent
            print(f"  view {v.lower()} missing - optional table not present")
    return present


ADMISSION_SQL = """
WITH dx AS (
  SELECT HADM_ID, COUNT(*) AS N_DIAGNOSES, COUNT(DISTINCT ICD9_CODE) AS N_DISTINCT_DX,
         MIN_BY(ICD9_CODE, COALESCE(SEQ_NUM, 999)) AS PRIMARY_DX
  FROM diagnoses_icd GROUP BY HADM_ID),
px AS (
  SELECT HADM_ID, COUNT(*) AS N_PROCEDURES FROM procedures_icd GROUP BY HADM_ID),
lab AS (
  SELECT HADM_ID, COUNT(*) AS N_LABS, SUM(IS_ABNORMAL) AS N_ABNORMAL_LABS,
         COUNT(DISTINCT ITEMID) AS N_DISTINCT_LAB_ITEMS
  FROM labevents WHERE HADM_ID IS NOT NULL GROUP BY HADM_ID),
rx AS (
  SELECT HADM_ID, COUNT(*) AS N_PRESCRIPTIONS, COUNT(DISTINCT DRUG) AS N_DISTINCT_DRUGS
  FROM prescriptions GROUP BY HADM_ID),
icu AS (
  -- ICU days are clipped to the hospital stay: in real MIMIC-III some ICU out-times fall after the
  -- recorded discharge, which made ICU LOS exceed hospital LOS. ICU_LOS_RECORDED_DAYS keeps the raw sum.
  SELECT i.HADM_ID, COUNT(*) AS N_ICU_STAYS,
         SUM(GREATEST(0.0, (UNIX_SECONDS(LEAST(i.OUTTIME, adm.DISCHTIME)) - UNIX_SECONDS(GREATEST(i.INTIME, adm.ADMITTIME))) / 86400.0)) AS ICU_LOS_DAYS,
         SUM(i.ICU_LOS_DAYS) AS ICU_LOS_RECORDED_DAYS,
         MIN(i.INTIME) AS FIRST_ICU_INTIME, MIN_BY(i.FIRST_CAREUNIT, i.INTIME) AS FIRST_ICU_UNIT
  FROM icustays i JOIN admissions adm ON i.HADM_ID = adm.HADM_ID GROUP BY i.HADM_ID),
tr AS (
  SELECT HADM_ID, SUM(CASE WHEN EVENTTYPE = 'transfer' THEN 1 ELSE 0 END) AS N_TRANSFERS,
         COUNT(*) AS N_TRANSFER_ROWS
  FROM transfers GROUP BY HADM_ID),
seq AS (
  SELECT HADM_ID,
         ROW_NUMBER() OVER (PARTITION BY SUBJECT_ID ORDER BY ADMITTIME, HADM_ID) - 1 AS N_PREV_ADMISSIONS,
         LEAD(ADMITTIME) OVER (PARTITION BY SUBJECT_ID ORDER BY ADMITTIME, HADM_ID) AS NEXT_ADMITTIME,
         LEAD(HADM_ID)   OVER (PARTITION BY SUBJECT_ID ORDER BY ADMITTIME, HADM_ID) AS NEXT_HADM_ID
  FROM admissions)
SELECT a.SUBJECT_ID, a.HADM_ID, a.ADMITTIME, a.DISCHTIME, a.DEATHTIME, a.ADMISSION_TYPE,
       a.ADMISSION_LOCATION, a.DISCHARGE_LOCATION, a.INSURANCE, a.LANGUAGE, a.RELIGION,
       a.MARITAL_STATUS, a.ETHNICITY, a.EDREGTIME, a.EDOUTTIME, a.DIAGNOSIS AS ADMIT_DIAGNOSIS,
       a.HOSPITAL_EXPIRE_FLAG, a.HOSP_LOS_DAYS, a.AGE, a.AGE_SHIFTED_GT89, a.GENDER,
       COALESCE(dx.N_DIAGNOSES, 0) AS N_DIAGNOSES, COALESCE(dx.N_DISTINCT_DX, 0) AS N_DISTINCT_DX,
       dx.PRIMARY_DX, d.SHORT_TITLE AS PRIMARY_DX_TITLE,
       COALESCE(px.N_PROCEDURES, 0) AS N_PROCEDURES,
       COALESCE(lab.N_LABS, 0) AS N_LABS, COALESCE(lab.N_ABNORMAL_LABS, 0) AS N_ABNORMAL_LABS,
       CASE WHEN lab.N_LABS > 0 THEN lab.N_ABNORMAL_LABS / lab.N_LABS END AS ABNORMAL_LAB_RATIO,
       COALESCE(lab.N_DISTINCT_LAB_ITEMS, 0) AS N_DISTINCT_LAB_ITEMS,
       COALESCE(rx.N_PRESCRIPTIONS, 0) AS N_PRESCRIPTIONS, COALESCE(rx.N_DISTINCT_DRUGS, 0) AS N_DISTINCT_DRUGS,
       COALESCE(icu.N_ICU_STAYS, 0) AS N_ICU_STAYS, COALESCE(icu.ICU_LOS_DAYS, 0) AS ICU_LOS_DAYS, COALESCE(icu.ICU_LOS_RECORDED_DAYS, 0) AS ICU_LOS_RECORDED_DAYS,
       icu.FIRST_ICU_INTIME, icu.FIRST_ICU_UNIT,
       COALESCE(tr.N_TRANSFERS, 0) AS N_TRANSFERS,
       seq.N_PREV_ADMISSIONS, seq.NEXT_ADMITTIME, seq.NEXT_HADM_ID,
       (UNIX_SECONDS(seq.NEXT_ADMITTIME) - UNIX_SECONDS(a.DISCHTIME)) / 86400.0 AS DAYS_TO_NEXT_ADMISSION,
       CASE WHEN a.HOSPITAL_EXPIRE_FLAG = 0 AND seq.NEXT_ADMITTIME IS NOT NULL
             AND (UNIX_SECONDS(seq.NEXT_ADMITTIME) - UNIX_SECONDS(a.DISCHTIME)) <= 30 * 86400
            THEN 1 ELSE 0 END AS READMIT_30D
FROM admissions a
LEFT JOIN dx  ON a.HADM_ID = dx.HADM_ID
LEFT JOIN px  ON a.HADM_ID = px.HADM_ID
LEFT JOIN lab ON a.HADM_ID = lab.HADM_ID
LEFT JOIN rx  ON a.HADM_ID = rx.HADM_ID
LEFT JOIN icu ON a.HADM_ID = icu.HADM_ID
LEFT JOIN tr  ON a.HADM_ID = tr.HADM_ID
LEFT JOIN seq ON a.HADM_ID = seq.HADM_ID
LEFT JOIN d_icd_diagnoses d ON dx.PRIMARY_DX = d.ICD9_CODE
"""

PATIENT_SQL = """
SELECT p.SUBJECT_ID, p.GENDER, p.DOB, p.DOD, p.EXPIRE_FLAG,
       COUNT(a.HADM_ID) AS N_ADMISSIONS, MIN(a.ADMITTIME) AS FIRST_ADMITTIME,
       MAX(a.DISCHTIME) AS LAST_DISCHTIME, MIN_BY(a.AGE, a.ADMITTIME) AS AGE_FIRST_ADMISSION,
       SUM(a.HOSP_LOS_DAYS) AS TOTAL_HOSP_DAYS, SUM(a.N_ICU_STAYS) AS N_ICU_STAYS,
       SUM(a.ICU_LOS_DAYS) AS TOTAL_ICU_DAYS, MAX(a.HOSPITAL_EXPIRE_FLAG) AS DIED_IN_HOSPITAL,
       SUM(a.READMIT_30D) AS N_READMIT_30D, SUM(a.N_DIAGNOSES) AS N_DIAGNOSES,
       SUM(a.N_LABS) AS N_LABS, SUM(a.N_PRESCRIPTIONS) AS N_PRESCRIPTIONS
FROM patients p
LEFT JOIN admission_level a ON p.SUBJECT_ID = a.SUBJECT_ID
GROUP BY p.SUBJECT_ID, p.GENDER, p.DOB, p.DOD, p.EXPIRE_FLAG
"""

ICU_SQL = """
WITH rx AS (
  SELECT ICUSTAY_ID, COUNT(*) AS N_PRESCRIPTIONS_ICU FROM prescriptions
  WHERE ICUSTAY_ID IS NOT NULL GROUP BY ICUSTAY_ID),
lab AS (
  SELECT i.ICUSTAY_ID, COUNT(*) AS N_LABS_ICU, SUM(l.IS_ABNORMAL) AS N_ABNORMAL_LABS_ICU
  FROM icustays i JOIN labevents l
    ON l.HADM_ID = i.HADM_ID AND l.CHARTTIME >= i.INTIME AND l.CHARTTIME <= i.OUTTIME
  GROUP BY i.ICUSTAY_ID),
tr AS (
  SELECT ICUSTAY_ID, COUNT(*) AS N_TRANSFER_ROWS_ICU FROM transfers
  WHERE ICUSTAY_ID IS NOT NULL GROUP BY ICUSTAY_ID)
SELECT i.SUBJECT_ID, i.HADM_ID, i.ICUSTAY_ID, i.DBSOURCE, i.FIRST_CAREUNIT, i.LAST_CAREUNIT,
       i.FIRST_WARDID, i.LAST_WARDID, i.INTIME, i.OUTTIME, i.ICU_LOS_DAYS,
       ROW_NUMBER() OVER (PARTITION BY i.HADM_ID ORDER BY i.INTIME, i.ICUSTAY_ID) AS ICU_STAY_SEQ,
       (UNIX_SECONDS(i.INTIME) - UNIX_SECONDS(a.ADMITTIME)) / 3600.0 AS HOURS_ADMIT_TO_ICU,
       a.AGE, a.GENDER, a.ADMISSION_TYPE, a.HOSPITAL_EXPIRE_FLAG,
       CASE WHEN a.DEATHTIME IS NOT NULL AND a.DEATHTIME >= i.INTIME
             AND a.DEATHTIME <= i.OUTTIME + INTERVAL 6 HOURS THEN 1 ELSE 0 END AS DIED_IN_ICU,
       COALESCE(rx.N_PRESCRIPTIONS_ICU, 0) AS N_PRESCRIPTIONS_ICU,
       COALESCE(lab.N_LABS_ICU, 0) AS N_LABS_ICU, COALESCE(lab.N_ABNORMAL_LABS_ICU, 0) AS N_ABNORMAL_LABS_ICU,
       COALESCE(tr.N_TRANSFER_ROWS_ICU, 0) AS N_TRANSFER_ROWS_ICU
FROM icustays i
JOIN admissions a ON i.HADM_ID = a.HADM_ID
LEFT JOIN rx  ON i.ICUSTAY_ID = rx.ICUSTAY_ID
LEFT JOIN lab ON i.ICUSTAY_ID = lab.ICUSTAY_ID
LEFT JOIN tr  ON i.ICUSTAY_ID = tr.ICUSTAY_ID
"""

EVENT_SQL = """
SELECT /*+ BROADCAST(d), BROADCAST(a) */
       l.SUBJECT_ID, l.HADM_ID, l.ITEMID, d.LABEL, d.FLUID, d.CATEGORY, l.CHARTTIME,
       l.VALUE, l.VALUENUM, l.VALUEUOM, l.FLAG, l.IS_ABNORMAL,
       (UNIX_SECONDS(l.CHARTTIME) - UNIX_SECONDS(a.ADMITTIME)) / 3600.0 AS HOURS_SINCE_ADMIT,
       CASE WHEN l.CHARTTIME < a.ADMITTIME THEN 'before_admission'
            WHEN l.CHARTTIME > a.DISCHTIME THEN 'after_discharge' ELSE 'during_stay' END AS TIME_WINDOW
FROM labevents l
JOIN admissions a ON l.HADM_ID = a.HADM_ID
LEFT JOIN d_labitems d ON l.ITEMID = d.ITEMID
"""


def run(spark: SparkSession, cfg: Config):
    checks, counts = [], {}
    register_views(spark, cfg)
    n_adm = spark.table("admissions").count()
    n_pat = spark.table("patients").count()
    n_icu = spark.table("icustays").count()
    n_lab_linked = spark.sql("SELECT COUNT(*) c FROM labevents WHERE HADM_ID IS NOT NULL").first()["c"]

    with timed("integrate: admission_level"):
        write_parquet(spark.sql(ADMISSION_SQL), cfg.integrated_dir / "admission_level")
        adm = read_parquet(spark, cfg.integrated_dir / "admission_level")
        adm.createOrReplaceTempView("admission_level")
        counts["admission_level"] = n = adm.count()
        check(n == n_adm, f"admission_level rows ({n:,}) == ADMISSIONS rows ({n_adm:,}) - no multiplication", checks)
        check(adm.select("HADM_ID").distinct().count() == n, "admission_level: HADM_ID unique", checks)
        check(adm.where("NEXT_ADMITTIME IS NOT NULL AND NEXT_ADMITTIME < ADMITTIME").count() == 0,
              "admission_level: next admission is after this admission", checks)

    with timed("integrate: patient_level"):
        write_parquet(spark.sql(PATIENT_SQL), cfg.integrated_dir / "patient_level")
        pat = read_parquet(spark, cfg.integrated_dir / "patient_level")
        counts["patient_level"] = n = pat.count()
        check(n == n_pat, f"patient_level rows ({n:,}) == PATIENTS rows ({n_pat:,})", checks)
        tot = pat.agg({"N_ADMISSIONS": "sum"}).first()[0]
        check(tot == n_adm, f"sum of N_ADMISSIONS ({tot:,}) == admissions ({n_adm:,})", checks)

    with timed("integrate: icu_level"):
        write_parquet(spark.sql(ICU_SQL), cfg.integrated_dir / "icu_level")
        icu = read_parquet(spark, cfg.integrated_dir / "icu_level")
        counts["icu_level"] = n = icu.count()
        check(n == n_icu, f"icu_level rows ({n:,}) == ICUSTAYS rows ({n_icu:,})", checks)
        check(icu.select("ICUSTAY_ID").distinct().count() == n, "icu_level: ICUSTAY_ID unique", checks)
        check(icu.where("OUTTIME < INTIME").count() == 0, "icu_level: OUTTIME >= INTIME", checks)

    with timed("integrate: event_level (labs)"):
        write_parquet(spark.sql(EVENT_SQL), cfg.integrated_dir / "event_level")
        ev = read_parquet(spark, cfg.integrated_dir / "event_level")
        counts["event_level"] = n = ev.count()
        check(n == n_lab_linked, f"event_level rows ({n:,}) == linked LABEVENTS ({n_lab_linked:,})", checks)
        windows = {r["TIME_WINDOW"]: r["count"] for r in ev.groupBy("TIME_WINDOW").count().collect()}
        print(f"  lab time windows: {windows}")

    save_json({"counts": counts, "lab_time_windows": windows, "checks": checks},
              cfg.metrics_dir / "integrate_report.json")

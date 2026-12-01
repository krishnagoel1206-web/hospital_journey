"""Stage 11 - tables behind the Disease Pathway Explorer and the Patient Journey Simulator.

Written to parquet/simulator/:
  adm_sim        one row per admission: age, sex, admission type, outcome, hospital and ICU LOS, ICU timing,
                 surgery and complication flags, one 0/1 column per disease group, first-24h lab summary,
                 time to first lab and first medication.
  lab24          one row per admission x lab test (the tests used by the simulator): results charted from 24 h
                 before to 24 h after admission (ED labs count as the initial assessment), abnormal count, first value.
  lab_reference  one row per lab test in the data: unit, how often it is flagged abnormal, and the range of values that the
                 source flagged as NOT abnormal (2.5th-97.5th percentile).  This is a range observed in the
                 data, not a clinically validated reference interval.

Nothing here is invented: every column is a count, a flag or a time taken from the cleaned MIMIC-III-schema tables.
"""
import re

from pyspark.sql import SparkSession

from .clinical_maps import (COMPLICATION_DX_REGEX, DISEASE_GROUPS, LABS, SIM_LAB_IDS, SURGERY_PROC_REGEX,
                            sql_in)
from .common import check, read_parquet, save_json, timed, write_parquet
from .config import Config
from .integrate import register_views


def slug(name: str) -> str:
    return "D_" + re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_").upper()


def adm_sql():
    dx_cols = ",\n         ".join(
        f"MAX(CASE WHEN ICD9_CODE RLIKE '{rx}' THEN 1 ELSE 0 END) AS {slug(g)}" for g, rx in DISEASE_GROUPS.items())
    return f"""
WITH dx AS (
  SELECT HADM_ID,
         {dx_cols},
         MAX(CASE WHEN ICD9_CODE RLIKE '{COMPLICATION_DX_REGEX}' THEN 1 ELSE 0 END) AS HAS_COMPLICATION
  FROM diagnoses_icd GROUP BY HADM_ID),
px AS (
  SELECT HADM_ID, SUM(CASE WHEN ICD9_CODE RLIKE '{SURGERY_PROC_REGEX}' THEN 1 ELSE 0 END) AS N_SURGICAL_PROCEDURES
  FROM procedures_icd GROUP BY HADM_ID),
lab24 AS (
  SELECT l.HADM_ID, COUNT(*) AS LAB24_N_RESULTS, SUM(l.IS_ABNORMAL) AS LAB24_N_ABNORMAL,
         COUNT(DISTINCT l.ITEMID) AS LAB24_N_TESTS
  FROM labevents l JOIN admissions a ON l.HADM_ID = a.HADM_ID
  WHERE l.CHARTTIME >= a.ADMITTIME - INTERVAL 24 HOURS AND l.CHARTTIME <= a.ADMITTIME + INTERVAL 24 HOURS
  GROUP BY l.HADM_ID),
lab1 AS (
  SELECT l.HADM_ID, MIN(l.CHARTTIME) AS FIRST_LAB_TIME
  FROM labevents l JOIN admissions a ON l.HADM_ID = a.HADM_ID WHERE l.CHARTTIME <= a.DISCHTIME GROUP BY l.HADM_ID),
rx1 AS (
  SELECT r.HADM_ID, MIN(r.STARTDATE) AS FIRST_RX_DATE
  FROM prescriptions r JOIN admissions a ON r.HADM_ID = a.HADM_ID WHERE r.STARTDATE <= a.DISCHTIME GROUP BY r.HADM_ID)
SELECT al.HADM_ID, al.SUBJECT_ID, al.AGE, al.GENDER, al.ADMISSION_TYPE, al.DISCHARGE_LOCATION,
       al.HOSPITAL_EXPIRE_FLAG AS DIED, al.HOSP_LOS_DAYS, al.ICU_LOS_DAYS,
       CASE WHEN al.N_ICU_STAYS > 0 THEN 1 ELSE 0 END AS HAS_ICU, al.N_ICU_STAYS, al.FIRST_ICU_UNIT,
       CASE WHEN al.N_ICU_STAYS > 0 THEN GREATEST(0.0D, (UNIX_SECONDS(al.FIRST_ICU_INTIME) - UNIX_SECONDS(al.ADMITTIME)) / 3600.0D) END AS HOURS_TO_ICU,
       COALESCE(px.N_SURGICAL_PROCEDURES, 0) AS N_SURGICAL_PROCEDURES,
       CASE WHEN COALESCE(px.N_SURGICAL_PROCEDURES, 0) > 0 THEN 1 ELSE 0 END AS HAS_SURGERY,
       COALESCE(dx.HAS_COMPLICATION, 0) AS HAS_COMPLICATION,
       {", ".join("COALESCE(dx." + slug(g) + ", 0) AS " + slug(g) for g in DISEASE_GROUPS)},
       COALESCE(lab24.LAB24_N_RESULTS, 0) AS LAB24_N_RESULTS, COALESCE(lab24.LAB24_N_ABNORMAL, 0) AS LAB24_N_ABNORMAL,
       COALESCE(lab24.LAB24_N_TESTS, 0) AS LAB24_N_TESTS,
       CASE WHEN COALESCE(lab24.LAB24_N_RESULTS, 0) = 0 THEN 'no labs'
            WHEN lab24.LAB24_N_ABNORMAL > 0 THEN 'abnormal' ELSE 'normal' END AS LAB24_STATUS,
       (UNIX_SECONDS(lab1.FIRST_LAB_TIME) - UNIX_SECONDS(al.ADMITTIME)) / 3600.0D AS FIRST_LAB_HOURS,
       GREATEST(0, DATEDIFF(rx1.FIRST_RX_DATE, CAST(al.ADMITTIME AS DATE))) AS FIRST_RX_DAY
FROM admission_level al
LEFT JOIN dx   ON al.HADM_ID = dx.HADM_ID
LEFT JOIN px   ON al.HADM_ID = px.HADM_ID
LEFT JOIN lab24 ON al.HADM_ID = lab24.HADM_ID
LEFT JOIN lab1 ON al.HADM_ID = lab1.HADM_ID
LEFT JOIN rx1  ON al.HADM_ID = rx1.HADM_ID
"""


LAB24_SQL = f"""
SELECT l.HADM_ID, l.ITEMID, COUNT(*) AS N_RESULTS, SUM(l.IS_ABNORMAL) AS N_ABNORMAL,
       MIN_BY(l.VALUENUM, l.CHARTTIME) AS FIRST_VALUE,
       MIN_BY(l.IS_ABNORMAL, l.CHARTTIME) AS FIRST_ABNORMAL,
       (UNIX_SECONDS(MIN(l.CHARTTIME)) - UNIX_SECONDS(MIN(a.ADMITTIME))) / 3600.0D AS FIRST_HOURS
FROM labevents l JOIN admissions a ON l.HADM_ID = a.HADM_ID
WHERE l.ITEMID IN ({sql_in(SIM_LAB_IDS)})
  AND l.CHARTTIME >= a.ADMITTIME - INTERVAL 24 HOURS AND l.CHARTTIME <= a.ADMITTIME + INTERVAL 24 HOURS
GROUP BY l.HADM_ID, l.ITEMID
"""

LAB_REF_SQL = """
SELECT l.ITEMID, MAX(d.LABEL) AS LABEL, mode(l.VALUEUOM) AS UNIT, COUNT(*) AS N_RESULTS,
       SUM(l.IS_ABNORMAL) AS N_ABNORMAL,
       percentile_approx(CASE WHEN l.IS_ABNORMAL = 0 THEN l.VALUENUM END, array(0.025, 0.5, 0.975)) AS NORMAL_PCT,
       percentile_approx(CASE WHEN l.IS_ABNORMAL = 1 THEN l.VALUENUM END, array(0.5)) AS ABNORMAL_MEDIAN,
       SUM(CASE WHEN l.IS_ABNORMAL = 1 AND l.VALUENUM IS NOT NULL THEN 1 ELSE 0 END) AS N_ABNORMAL_NUMERIC
FROM labevents l LEFT JOIN d_labitems d ON l.ITEMID = d.ITEMID
GROUP BY l.ITEMID
"""


def run(spark: SparkSession, cfg: Config):
    checks = []
    out = cfg.out_dir / "parquet" / "simulator"
    register_views(spark, cfg)
    read_parquet(spark, cfg.integrated_dir / "admission_level").createOrReplaceTempView("admission_level")

    with timed("simulator: admission table (disease groups, surgery, complications, first-24h labs)"):
        write_parquet(spark.sql(adm_sql()), out / "adm_sim")
        adm = read_parquet(spark, out / "adm_sim")
        n, n_adm = adm.count(), spark.table("admissions").count()
        check(n == n_adm, f"adm_sim rows ({n:,}) == admissions ({n_adm:,})", checks)
        check(adm.select("HADM_ID").distinct().count() == n, "adm_sim: HADM_ID unique", checks)
        check(adm.where("ICU_LOS_DAYS > HOSP_LOS_DAYS + 0.0005").count() == 0,
              "adm_sim: ICU LOS never exceeds hospital LOS", checks)
        check(adm.where("HAS_ICU = 1 AND HOURS_TO_ICU IS NULL").count() == 0, "adm_sim: every ICU admission has a time to ICU", checks)
        groups = {g: adm.where(f"{slug(g)} = 1").count() for g in DISEASE_GROUPS}
        print("  admissions per disease group:", groups)

    with timed("simulator: first-24h lab results per admission x test"):
        write_parquet(spark.sql(LAB24_SQL), out / "lab24")
        l24 = read_parquet(spark, out / "lab24")
        nl = l24.count()
        check(nl == l24.select("HADM_ID", "ITEMID").distinct().count(), "lab24: (HADM_ID, ITEMID) unique", checks)
        bad = l24.join(adm.select("HADM_ID"), "HADM_ID", "left_anti").count()
        check(bad == 0, f"lab24: every row belongs to an admission ({bad} orphans)", checks)

    with timed("simulator: lab reference (observed ranges)"):
        write_parquet(spark.sql(LAB_REF_SQL), out / "lab_reference")
        ref = read_parquet(spark, out / "lab_reference")
        print(f"  {ref.count()} lab tests profiled")

    save_json({"admissions": n, "admissions_per_disease_group": groups, "lab24_rows": nl, "checks": checks,
               "definitions": {"surgery": f"any ICD-9 procedure code matching {SURGERY_PROC_REGEX} (operations 01-86)",
                               "complication": f"any ICD-9 diagnosis code matching {COMPLICATION_DX_REGEX} (996-999)",
                               "lab window": "24 h before to 24 h after admission",
                               "disease groups": DISEASE_GROUPS,
                               "labs": {str(k): v[0] for k, v in LABS.items()}}},
              cfg.metrics_dir / "simulator_report.json")

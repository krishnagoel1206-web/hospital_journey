"""Stage 3 - patient journey.

Builds one chronologically ordered event table for every admission (journey_events) by
UNION-ing, in Spark SQL:
  ADMISSION, TRANSFER (ward/ICU moves), ICU_IN / ICU_OUT, LAB, MEDICATION, PROCEDURE,
  DIAGNOSIS, DISCHARGE and NEXT_ADMISSION.
Diagnoses and procedures have no timestamp in MIMIC-III (they are coded for billing at
discharge), so they are placed at DISCHTIME, just before the DISCHARGE event.
Labs linked to the admission but charted before ADMITTIME (ED labs) are kept and flagged;
labs charted after DISCHTIME are left out of the journey.
Journey features per admission are written to journey_features.
"""
from pyspark.sql import SparkSession

from .common import check, read_parquet, save_json, timed, write_parquet
from .config import Config
from .integrate import register_views

PRIORITY = {"ADMISSION": 0, "TRANSFER": 1, "ICU_IN": 2, "LAB": 3, "MEDICATION": 4, "ICU_OUT": 5,
            "PROCEDURE": 6, "DIAGNOSIS": 7, "DISCHARGE": 8, "NEXT_ADMISSION": 9}

EVENTS_SQL = """
WITH a AS (SELECT HADM_ID, SUBJECT_ID, ADMITTIME, DISCHTIME FROM admissions),
ev AS (
  SELECT SUBJECT_ID, HADM_ID, ADMITTIME AS EVENT_TIME, 'ADMISSION' AS EVENT_TYPE,
         CONCAT(ADMISSION_TYPE, ' via ', ADMISSION_LOCATION) AS DETAIL, ADMISSION_TYPE AS CODE,
         CAST(NULL AS DOUBLE) AS VALUENUM, CAST(NULL AS INT) AS IS_ABNORMAL, CAST(NULL AS STRING) AS CARE_UNIT,
         CAST(NULL AS STRING) AS VALUE_TEXT, CAST(NULL AS STRING) AS UNIT
  FROM admissions
  UNION ALL
  SELECT t.SUBJECT_ID, t.HADM_ID, t.INTIME, 'TRANSFER',
         CONCAT(COALESCE(t.PREV_CAREUNIT, 'WARD'), ' -> ', COALESCE(t.CURR_CAREUNIT, 'WARD')),
         CAST(t.CURR_WARDID AS STRING), NULL, NULL, COALESCE(t.CURR_CAREUNIT, 'WARD'), NULL, NULL
  FROM transfers t WHERE t.EVENTTYPE = 'transfer'
  UNION ALL
  SELECT SUBJECT_ID, HADM_ID, INTIME, 'ICU_IN', CONCAT('ICU stay ', ICUSTAY_ID, ' in ', FIRST_CAREUNIT),
         CAST(ICUSTAY_ID AS STRING), NULL, NULL, FIRST_CAREUNIT, NULL, NULL
  FROM icustays
  UNION ALL
  SELECT i.SUBJECT_ID, i.HADM_ID, LEAST(i.OUTTIME, a.DISCHTIME), 'ICU_OUT',
         CONCAT('left ', i.LAST_CAREUNIT, ' after ', ROUND(i.ICU_LOS_DAYS * 24, 1), ' h',
                CASE WHEN i.OUTTIME > a.DISCHTIME THEN ' (recorded ICU out-time after discharge; capped)' ELSE '' END),
         CAST(i.ICUSTAY_ID AS STRING), i.ICU_LOS_DAYS, NULL, i.LAST_CAREUNIT, NULL, NULL
  FROM icustays i JOIN a ON i.HADM_ID = a.HADM_ID WHERE i.OUTTIME IS NOT NULL
  UNION ALL
  SELECT /*+ BROADCAST(d) */ l.SUBJECT_ID, l.HADM_ID, l.CHARTTIME, 'LAB',
         CONCAT(COALESCE(d.LABEL, CAST(l.ITEMID AS STRING)), ' = ', COALESCE(l.VALUE, ''),
                ' ', COALESCE(l.VALUEUOM, ''), CASE WHEN l.IS_ABNORMAL = 1 THEN ' (abnormal)' ELSE '' END),
         CAST(l.ITEMID AS STRING), l.VALUENUM, l.IS_ABNORMAL, NULL, l.VALUE, l.VALUEUOM
  FROM labevents l JOIN a ON l.HADM_ID = a.HADM_ID
  LEFT JOIN d_labitems d ON l.ITEMID = d.ITEMID
  WHERE l.CHARTTIME <= a.DISCHTIME
  UNION ALL
  SELECT r.SUBJECT_ID, r.HADM_ID, r.STARTDATE, 'MEDICATION',
         CONCAT(r.DRUG, COALESCE(CONCAT(' ', r.DOSE_VAL_RX, ' ', r.DOSE_UNIT_RX), ''), COALESCE(CONCAT(' ', r.ROUTE), '')),
         r.DRUG, NULL, NULL, NULL, NULL, NULL
  FROM prescriptions r JOIN a ON r.HADM_ID = a.HADM_ID
  WHERE r.STARTDATE <= a.DISCHTIME
  UNION ALL
  SELECT /*+ BROADCAST(d) */ p.SUBJECT_ID, p.HADM_ID, a.DISCHTIME, 'PROCEDURE',
         CONCAT(p.ICD9_CODE, ' ', COALESCE(d.SHORT_TITLE, '')), p.ICD9_CODE, CAST(p.SEQ_NUM AS DOUBLE), NULL, NULL, NULL, NULL
  FROM procedures_icd p JOIN a ON p.HADM_ID = a.HADM_ID
  LEFT JOIN d_icd_procedures d ON p.ICD9_CODE = d.ICD9_CODE
  UNION ALL
  SELECT /*+ BROADCAST(d) */ x.SUBJECT_ID, x.HADM_ID, a.DISCHTIME, 'DIAGNOSIS',
         CONCAT(x.ICD9_CODE, ' ', COALESCE(d.SHORT_TITLE, '')), x.ICD9_CODE, CAST(x.SEQ_NUM AS DOUBLE), NULL, NULL, NULL, NULL
  FROM diagnoses_icd x JOIN a ON x.HADM_ID = a.HADM_ID
  LEFT JOIN d_icd_diagnoses d ON x.ICD9_CODE = d.ICD9_CODE
  UNION ALL
  SELECT SUBJECT_ID, HADM_ID, DISCHTIME, 'DISCHARGE',
         CASE WHEN HOSPITAL_EXPIRE_FLAG = 1 THEN 'died in hospital' ELSE CONCAT('discharged to ', DISCHARGE_LOCATION) END,
         DISCHARGE_LOCATION, HOSP_LOS_DAYS, NULL, NULL, NULL, NULL
  FROM admissions
  UNION ALL
  SELECT SUBJECT_ID, HADM_ID, NEXT_ADMITTIME, 'NEXT_ADMISSION',
         CONCAT('readmitted after ', ROUND(DAYS_TO_NEXT_ADMISSION, 1), ' days (HADM ', NEXT_HADM_ID, ')'),
         CAST(NEXT_HADM_ID AS STRING), DAYS_TO_NEXT_ADMISSION, NULL, NULL, NULL, NULL
  FROM admission_level WHERE NEXT_ADMITTIME IS NOT NULL
)
SELECT ev.*, p.EVENT_PRIORITY,
       (UNIX_SECONDS(ev.EVENT_TIME) - UNIX_SECONDS(a.ADMITTIME)) / 3600.0D AS HOURS_SINCE_ADMIT,
       CASE WHEN ev.EVENT_TIME < a.ADMITTIME THEN 1 ELSE 0 END AS BEFORE_ADMISSION,
       ROW_NUMBER() OVER (PARTITION BY ev.HADM_ID
                          ORDER BY ev.EVENT_TIME, p.EVENT_PRIORITY, ev.CODE, ev.DETAIL) AS EVENT_SEQ
FROM ev
JOIN a ON ev.HADM_ID = a.HADM_ID
JOIN priority p ON ev.EVENT_TYPE = p.EVENT_TYPE
"""

FEATURES_SQL = """
WITH e AS (
  SELECT HADM_ID,
         COUNT(*) AS TOTAL_EVENTS,
         SUM(CASE WHEN EVENT_TYPE = 'LAB' THEN 1 ELSE 0 END) AS N_LAB_EVENTS,
         SUM(CASE WHEN EVENT_TYPE = 'MEDICATION' THEN 1 ELSE 0 END) AS N_MED_EVENTS,
         SUM(CASE WHEN EVENT_TYPE = 'TRANSFER' THEN 1 ELSE 0 END) AS TRANSFER_COUNT,
         SUM(CASE WHEN EVENT_TYPE = 'ICU_IN' THEN 1 ELSE 0 END) AS ICU_ENTRIES,
         SUM(CASE WHEN EVENT_TYPE = 'ICU_OUT' THEN VALUENUM * 24 ELSE 0 END) AS ICU_HOURS,
         COUNT(DISTINCT CARE_UNIT) AS N_DISTINCT_CARE_UNITS,
         MIN(EVENT_TIME) AS FIRST_EVENT_TIME,
         MAX(CASE WHEN EVENT_TYPE <> 'NEXT_ADMISSION' THEN EVENT_TIME END) AS LAST_EVENT_TIME
  FROM journey_events GROUP BY HADM_ID),
units AS (
  SELECT HADM_ID, CONCAT_WS(' > ', TRANSFORM(SORT_ARRAY(COLLECT_LIST(STRUCT(EVENT_SEQ, CARE_UNIT))), x -> x.CARE_UNIT)) AS CARE_UNIT_PATH_RAW
  FROM journey_events WHERE EVENT_TYPE IN ('TRANSFER', 'ICU_IN') AND CARE_UNIT IS NOT NULL
  GROUP BY HADM_ID)
SELECT a.SUBJECT_ID, a.HADM_ID, e.TOTAL_EVENTS, e.N_LAB_EVENTS, e.N_MED_EVENTS, e.TRANSFER_COUNT,
       e.ICU_ENTRIES, ROUND(e.ICU_HOURS, 2) AS ICU_HOURS, e.N_DISTINCT_CARE_UNITS,
       a.N_PREV_ADMISSIONS,
       ROUND((UNIX_SECONDS(e.LAST_EVENT_TIME) - UNIX_SECONDS(e.FIRST_EVENT_TIME)) / 3600.0, 2) AS JOURNEY_SPAN_HOURS,
       COALESCE(u.CARE_UNIT_PATH_RAW, 'WARD') AS CARE_UNIT_PATH_RAW,
       CASE WHEN a.NEXT_ADMITTIME IS NOT NULL THEN 1 ELSE 0 END AS HAS_NEXT_ADMISSION,
       a.DAYS_TO_NEXT_ADMISSION, a.READMIT_30D, a.HOSPITAL_EXPIRE_FLAG, a.HOSP_LOS_DAYS, a.ICU_LOS_DAYS
FROM admission_level a
JOIN e ON a.HADM_ID = e.HADM_ID
LEFT JOIN units u ON a.HADM_ID = u.HADM_ID
"""


def run(spark: SparkSession, cfg: Config):
    checks = []
    register_views(spark, cfg)
    read_parquet(spark, cfg.integrated_dir / "admission_level").createOrReplaceTempView("admission_level")
    spark.createDataFrame(list(PRIORITY.items()), "EVENT_TYPE string, EVENT_PRIORITY int") \
        .createOrReplaceTempView("priority")

    with timed("journey: build ordered event table"):
        ev = spark.sql(EVENTS_SQL)
        # range-partition by admission and sort, so the dashboard can read one admission quickly
        write_parquet(ev, cfg.journey_dir / "journey_events", partitions=max(cfg.shuffle_partitions, 8),
                      sort_cols=["HADM_ID", "EVENT_SEQ"])
        je = read_parquet(spark, cfg.journey_dir / "journey_events")
        je.createOrReplaceTempView("journey_events")

    with timed("journey: verify events"):
        n = je.count()
        by_type = {r["EVENT_TYPE"]: r["count"] for r in je.groupBy("EVENT_TYPE").count().collect()}
        print(f"  {n:,} events: {by_type}")
        n_adm = spark.table("admissions").count()
        check(by_type.get("ADMISSION", 0) == n_adm and by_type.get("DISCHARGE", 0) == n_adm,
              "journey: exactly one ADMISSION and one DISCHARGE event per admission", checks)
        dup = spark.sql("SELECT COUNT(*) c FROM (SELECT HADM_ID, EVENT_SEQ FROM journey_events "
                        "GROUP BY HADM_ID, EVENT_SEQ HAVING COUNT(*) > 1)").first()["c"]
        check(dup == 0, "journey: (HADM_ID, EVENT_SEQ) unique", checks)
        bad_order = spark.sql("""
            SELECT COUNT(*) c FROM journey_events j
            JOIN (SELECT HADM_ID, EVENT_SEQ AS ADM_SEQ FROM journey_events WHERE EVENT_TYPE='ADMISSION') s1 USING (HADM_ID)
            JOIN (SELECT HADM_ID, EVENT_SEQ AS DIS_SEQ FROM journey_events WHERE EVENT_TYPE='DISCHARGE') s2 USING (HADM_ID)
            WHERE (j.BEFORE_ADMISSION = 0 AND j.EVENT_TYPE <> 'ADMISSION' AND j.EVENT_SEQ < ADM_SEQ)
               OR (j.EVENT_TYPE NOT IN ('DISCHARGE', 'NEXT_ADMISSION') AND j.EVENT_SEQ > DIS_SEQ)""").first()["c"]
        check(bad_order == 0, "journey: in-stay events lie between ADMISSION and DISCHARGE in sequence", checks)
        nonmono = spark.sql("""
            SELECT COUNT(*) c FROM (SELECT EVENT_TIME, LAG(EVENT_TIME) OVER (PARTITION BY HADM_ID ORDER BY EVENT_SEQ) prev
                                    FROM journey_events) WHERE prev > EVENT_TIME""").first()["c"]
        check(nonmono == 0, "journey: EVENT_TIME non-decreasing along EVENT_SEQ", checks)
        pre = je.where("BEFORE_ADMISSION = 1").count()
        excluded = spark.sql("""
            SELECT
              (SELECT COUNT(*) FROM labevents l JOIN admissions a USING (HADM_ID) WHERE l.CHARTTIME > a.DISCHTIME) AS labs_after_discharge_excluded,
              (SELECT COUNT(*) FROM prescriptions r JOIN admissions a USING (HADM_ID) WHERE r.STARTDATE > a.DISCHTIME) AS meds_after_discharge_excluded,
              (SELECT COUNT(*) FROM icustays i JOIN admissions a USING (HADM_ID) WHERE i.OUTTIME > a.DISCHTIME) AS icu_outtime_capped_at_discharge
        """).first().asDict()
        print(f"  pre-admission events kept: {pre:,}; {excluded}")

    with timed("journey: journey features"):
        jf = spark.sql(FEATURES_SQL)
        write_parquet(jf, cfg.journey_dir / "journey_features")
        jf = read_parquet(spark, cfg.journey_dir / "journey_features")
        nf = jf.count()
        check(nf == n_adm, f"journey_features rows ({nf:,}) == admissions ({n_adm:,})", checks)
        summary = jf.selectExpr("AVG(TOTAL_EVENTS) avg_events", "AVG(TRANSFER_COUNT) avg_transfers",
                                "AVG(ICU_ENTRIES) avg_icu_entries", "AVG(ICU_HOURS) avg_icu_hours",
                                "AVG(N_PREV_ADMISSIONS) avg_prev_adm").first().asDict()
        print(f"  {summary}")

    save_json({"events": n, "events_by_type": by_type, "pre_admission_events": pre, "excluded_or_capped": excluded,
               "feature_summary": summary, "checks": checks}, cfg.metrics_dir / "journey_report.json")

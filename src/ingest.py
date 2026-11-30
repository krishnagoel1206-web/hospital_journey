"""Stage 1 - ingestion and cleaning.

* Finds each table in the data folder (file name and header case may vary; .csv or .csv.gz).
* Loads it with an explicit typed schema (column types below; header names are matched
  case-insensitively and normalised to UPPERCASE).
* Profiles the raw table (rows, columns, header case, null rates).
* Cleans: exact-duplicate removal (ignoring ROW_ID), required keys, invalid times,
  categorical blanks -> 'UNKNOWN', referential integrity against ADMISSIONS.
* Derives hospital LOS, ICU LOS and age at admission (>89 shifted ages capped at 90).
* Writes cleaned tables as Parquet; every later stage reads Parquet only.
"""
import gzip
from pathlib import Path

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql import types as T

from .common import (CheckFailed, check, null_rates, pq, read_parquet, save_json, timed,
                     write_parquet)
from .config import CORE_TABLES, DICT_TABLES, Config

I, L, D, S, TS = T.IntegerType(), T.LongType(), T.DoubleType(), T.StringType(), T.TimestampType()

# Explicit column types (MIMIC-III v1.4). Columns not listed are read as strings.
SCHEMAS = {
    "PATIENTS": {"ROW_ID": L, "SUBJECT_ID": I, "GENDER": S, "DOB": TS, "DOD": TS, "DOD_HOSP": TS,
                 "DOD_SSN": TS, "EXPIRE_FLAG": I},
    "ADMISSIONS": {"ROW_ID": L, "SUBJECT_ID": I, "HADM_ID": I, "ADMITTIME": TS, "DISCHTIME": TS,
                   "DEATHTIME": TS, "ADMISSION_TYPE": S, "ADMISSION_LOCATION": S,
                   "DISCHARGE_LOCATION": S, "INSURANCE": S, "LANGUAGE": S, "RELIGION": S,
                   "MARITAL_STATUS": S, "ETHNICITY": S, "EDREGTIME": TS, "EDOUTTIME": TS,
                   "DIAGNOSIS": S, "HOSPITAL_EXPIRE_FLAG": I, "HAS_CHARTEVENTS_DATA": I},
    "ICUSTAYS": {"ROW_ID": L, "SUBJECT_ID": I, "HADM_ID": I, "ICUSTAY_ID": I, "DBSOURCE": S,
                 "FIRST_CAREUNIT": S, "LAST_CAREUNIT": S, "FIRST_WARDID": I, "LAST_WARDID": I,
                 "INTIME": TS, "OUTTIME": TS, "LOS": D},
    "TRANSFERS": {"ROW_ID": L, "SUBJECT_ID": I, "HADM_ID": I, "ICUSTAY_ID": I, "DBSOURCE": S,
                  "EVENTTYPE": S, "PREV_CAREUNIT": S, "CURR_CAREUNIT": S, "PREV_WARDID": I,
                  "CURR_WARDID": I, "INTIME": TS, "OUTTIME": TS, "LOS": D},
    "DIAGNOSES_ICD": {"ROW_ID": L, "SUBJECT_ID": I, "HADM_ID": I, "SEQ_NUM": I, "ICD9_CODE": S},
    "PROCEDURES_ICD": {"ROW_ID": L, "SUBJECT_ID": I, "HADM_ID": I, "SEQ_NUM": I, "ICD9_CODE": S},
    "LABEVENTS": {"ROW_ID": L, "SUBJECT_ID": I, "HADM_ID": I, "ITEMID": I, "CHARTTIME": TS,
                  "VALUE": S, "VALUENUM": D, "VALUEUOM": S, "FLAG": S},
    "PRESCRIPTIONS": {"ROW_ID": L, "SUBJECT_ID": I, "HADM_ID": I, "ICUSTAY_ID": I, "STARTDATE": TS,
                      "ENDDATE": TS, "DRUG_TYPE": S, "DRUG": S, "DRUG_NAME_POE": S,
                      "DRUG_NAME_GENERIC": S, "FORMULARY_DRUG_CD": S, "GSN": S, "NDC": S,
                      "PROD_STRENGTH": S, "DOSE_VAL_RX": S, "DOSE_UNIT_RX": S, "FORM_VAL_DISP": S,
                      "FORM_UNIT_DISP": S, "ROUTE": S},
    "CHARTEVENTS": {"ROW_ID": L, "SUBJECT_ID": I, "HADM_ID": I, "ICUSTAY_ID": I, "ITEMID": I,
                    "CHARTTIME": TS, "STORETIME": TS, "CGID": I, "VALUE": S, "VALUENUM": D,
                    "VALUEUOM": S, "WARNING": I, "ERROR": I, "RESULTSTATUS": S, "STOPPED": S},
    "D_ICD_DIAGNOSES": {"ROW_ID": L, "ICD9_CODE": S, "SHORT_TITLE": S, "LONG_TITLE": S},
    "D_ICD_PROCEDURES": {"ROW_ID": L, "ICD9_CODE": S, "SHORT_TITLE": S, "LONG_TITLE": S},
    "D_LABITEMS": {"ROW_ID": L, "ITEMID": I, "LABEL": S, "FLUID": S, "CATEGORY": S, "LOINC_CODE": S},
}
REQUIRED = {"PATIENTS", "ADMISSIONS", "ICUSTAYS"}
TS_FORMAT = "yyyy-MM-dd HH:mm:ss"


def find_table(data_dir: Path, name: str):
    """Case-insensitive lookup of NAME.csv / NAME.csv.gz anywhere under data_dir."""
    wanted = {name.lower() + ".csv", name.lower() + ".csv.gz"}
    for p in sorted(data_dir.rglob("*")):
        if p.is_file() and p.name.lower() in wanted:
            return p
    return None


def read_header(path: Path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", newline="") as f:
        line = f.readline().strip().lstrip("﻿")
    return [c.strip().strip('"') for c in line.split(",")]


def read_raw(spark: SparkSession, path: Path, table: str):
    """Read a CSV with an explicit schema built from its own header order."""
    header = read_header(path)
    types = SCHEMAS.get(table, {})
    schema = T.StructType([T.StructField(h.upper(), types.get(h.upper(), S), True) for h in header])
    df = (spark.read.option("header", True).option("mode", "PERMISSIVE")
          .option("timestampFormat", TS_FORMAT).option("quote", '"').option("escape", '"')
          .option("enforceSchema", True)
          .schema(schema).csv(pq(path)))
    case = "lower" if all(h == h.lower() for h in header) else \
        "upper" if all(h == h.upper() for h in header) else "mixed"
    missing = [c for c in types if c not in schema.fieldNames() and c != "ROW_ID"]
    return df, case, header, missing


def sample_patients(df: DataFrame, cfg: Config) -> DataFrame:
    """Deterministic patient sample (same patients in every table) for scalability runs."""
    if cfg.sample_frac >= 1.0 or "SUBJECT_ID" not in df.columns:
        return df
    bucket = F.pmod(F.xxhash64(F.col("SUBJECT_ID"), F.lit(cfg.seed)), F.lit(10000))
    return df.where(bucket < int(cfg.sample_frac * 10000))


def dedupe(df: DataFrame):
    cols = [c for c in df.columns if c != "ROW_ID"]
    return df.dropDuplicates(cols)


def norm_cat(c):
    v = F.upper(F.trim(F.col(c)))
    return F.when(v.isNull() | (v == ""), F.lit("UNKNOWN")).otherwise(v)


def hours_between(end, start):
    return (F.col(end).cast("long") - F.col(start).cast("long")) / 3600.0


# ----------------------------------------------------------------------------- per-table cleaning
def clean_patients(df):
    df = df.where(F.col("SUBJECT_ID").isNotNull())
    g = F.upper(F.trim(F.col("GENDER")))
    df = df.withColumn("GENDER", F.when(g.isin("M", "F"), g).otherwise(F.lit("UNKNOWN")))
    df = df.withColumn("EXPIRE_FLAG", F.coalesce(F.col("EXPIRE_FLAG"), F.col("DOD").isNotNull().cast("int")))
    # one row per patient (keep the lowest ROW_ID if the source has conflicting rows)
    return df.orderBy("ROW_ID").dropDuplicates(["SUBJECT_ID"])


def clean_admissions(df, patients):
    df = df.where(F.col("SUBJECT_ID").isNotNull() & F.col("HADM_ID").isNotNull()
                  & F.col("ADMITTIME").isNotNull() & F.col("DISCHTIME").isNotNull())
    df = df.where(F.col("DISCHTIME") >= F.col("ADMITTIME"))          # invalid stays removed
    for c in ("ADMISSION_TYPE", "ADMISSION_LOCATION", "DISCHARGE_LOCATION", "INSURANCE",
              "LANGUAGE", "RELIGION", "MARITAL_STATUS", "ETHNICITY"):
        if c in df.columns:
            df = df.withColumn(c, norm_cat(c))
    df = df.withColumn("HOSPITAL_EXPIRE_FLAG",
                       F.coalesce(F.col("HOSPITAL_EXPIRE_FLAG"), F.col("DEATHTIME").isNotNull().cast("int")))
    # ED times are only valid if EDREG <= EDOUT
    if "EDREGTIME" in df.columns and "EDOUTTIME" in df.columns:
        bad = F.col("EDOUTTIME") < F.col("EDREGTIME")
        df = df.withColumn("EDREGTIME", F.when(bad, None).otherwise(F.col("EDREGTIME"))) \
               .withColumn("EDOUTTIME", F.when(bad, None).otherwise(F.col("EDOUTTIME")))
    df = df.withColumn("HOSP_LOS_DAYS", F.round(hours_between("DISCHTIME", "ADMITTIME") / 24.0, 4))
    # age at admission; MIMIC shifts DOB of patients >89 by ~300 years -> cap at 90
    p = patients.select("SUBJECT_ID", "DOB", "GENDER")
    df = df.join(p, "SUBJECT_ID", "left")
    age = F.months_between(F.col("ADMITTIME"), F.col("DOB")) / 12.0
    df = df.withColumn("AGE_RAW", F.round(age, 2)) \
           .withColumn("AGE", F.round(F.when(age < 0, None).when(age > 89, 90.0).otherwise(age), 2)) \
           .withColumn("AGE_SHIFTED_GT89", (age > 89).cast("int")) \
           .drop("DOB")
    return df.orderBy("ROW_ID").dropDuplicates(["HADM_ID"])


def clean_icustays(df):
    df = df.where(F.col("ICUSTAY_ID").isNotNull() & F.col("HADM_ID").isNotNull() & F.col("INTIME").isNotNull())
    df = df.withColumn("OUTTIME", F.when(F.col("OUTTIME") < F.col("INTIME"), None).otherwise(F.col("OUTTIME")))
    for c in ("FIRST_CAREUNIT", "LAST_CAREUNIT", "DBSOURCE"):
        df = df.withColumn(c, norm_cat(c))
    df = df.withColumn("ICU_LOS_DAYS", F.round(hours_between("OUTTIME", "INTIME") / 24.0, 4))
    return df.orderBy("ROW_ID").dropDuplicates(["ICUSTAY_ID"])


def clean_transfers(df):
    df = df.where(F.col("HADM_ID").isNotNull() & F.col("INTIME").isNotNull())
    df = df.withColumn("EVENTTYPE", F.lower(F.trim(F.col("EVENTTYPE"))))
    df = df.withColumn("OUTTIME", F.when(F.col("OUTTIME") < F.col("INTIME"), None).otherwise(F.col("OUTTIME")))
    for c in ("PREV_CAREUNIT", "CURR_CAREUNIT"):  # NULL care unit = general ward in MIMIC
        v = F.upper(F.trim(F.col(c)))
        df = df.withColumn(c, F.when(v.isNull() | (v == ""), None).otherwise(v))
    return df.withColumn("LOS_HOURS", F.round(hours_between("OUTTIME", "INTIME"), 2))


def clean_icd(df):
    df = df.where(F.col("HADM_ID").isNotNull() & F.col("ICD9_CODE").isNotNull())
    return df.withColumn("ICD9_CODE", F.upper(F.trim(F.col("ICD9_CODE")))).where(F.col("ICD9_CODE") != "")


def clean_labevents(df):
    df = df.where(F.col("SUBJECT_ID").isNotNull() & F.col("ITEMID").isNotNull() & F.col("CHARTTIME").isNotNull())
    flag = F.lower(F.trim(F.col("FLAG")))
    return df.withColumn("FLAG", flag).withColumn("IS_ABNORMAL", (flag == "abnormal").cast("int"))


def clean_prescriptions(df):
    df = df.where(F.col("HADM_ID").isNotNull() & F.col("STARTDATE").isNotNull() & F.col("DRUG").isNotNull())
    df = df.withColumn("ENDDATE", F.when(F.col("ENDDATE") < F.col("STARTDATE"), None).otherwise(F.col("ENDDATE")))
    return df.withColumn("DRUG", F.trim(F.col("DRUG"))).withColumn("DRUG_TYPE", norm_cat("DRUG_TYPE"))


def clean_chartevents(df):
    df = df.where(F.col("HADM_ID").isNotNull() & F.col("ITEMID").isNotNull() & F.col("CHARTTIME").isNotNull())
    if "ERROR" in df.columns:
        df = df.where(F.coalesce(F.col("ERROR"), F.lit(0)) == 0)
    return df


def clean_dict(df, key):
    return df.where(F.col(key).isNotNull()).orderBy("ROW_ID").dropDuplicates([key])


# ----------------------------------------------------------------------------- stage entry point
def run(spark: SparkSession, cfg: Config):
    cfg.ensure_dirs()
    tables = CORE_TABLES + DICT_TABLES + (["CHARTEVENTS"] if cfg.include_chartevents else [])
    profile, report, checks = {}, {}, []
    raw = {}

    with timed("ingest: locate + profile raw CSVs"):
        for t in tables:
            p = find_table(cfg.data_dir, t)
            if p is None:
                if t in REQUIRED:
                    raise CheckFailed(f"{t}.csv not found under {cfg.data_dir}")
                print(f"  {t:<18} not found - skipped")
                continue
            df, case, header, missing = read_raw(spark, p, t)
            df = sample_patients(df, cfg)
            raw[t] = df
            n = df.count()
            profile[t] = {"file": p.name, "size_mb": round(p.stat().st_size / 1e6, 2), "rows": n,
                          "columns": len(header), "header_case": case,
                          "expected_columns_missing": missing,
                          "null_rates": null_rates(df) if t not in DICT_TABLES else {}}
            print(f"  {t:<18} {n:>12,} rows  {len(header):>2} cols  header={case}  {p.stat().st_size/1e6:8.1f} MB")
        not_used = sorted({f.name for f in cfg.data_dir.rglob('*.csv*')} -
                          {v['file'] for v in profile.values()})
        profile["_files_not_used"] = not_used

    with timed("ingest: clean + derive + write Parquet"):
        def finish(name, raw_df, cleaned, n_dedup=None):
            write_parquet(cleaned, cfg.clean_dir / name)
            n_raw = profile[name]["rows"]
            n_clean = read_parquet(spark, cfg.clean_dir / name).count()
            report[name] = {"raw_rows": n_raw, "after_dedup": n_dedup, "clean_rows": n_clean,
                            "duplicates_removed": (n_raw - n_dedup) if n_dedup is not None else None,
                            "invalid_or_unlinked_removed": (n_dedup - n_clean) if n_dedup is not None else None}
            print(f"  {name:<18} raw {n_raw:>12,} -> dedup {n_dedup if n_dedup is not None else '-':>12} "
                  f"-> clean {n_clean:>12,}")

        # patients first (admissions need DOB for age)
        pat_d = dedupe(raw["PATIENTS"]).persist()
        finish("PATIENTS", raw["PATIENTS"], clean_patients(pat_d), pat_d.count())
        patients = read_parquet(spark, cfg.clean_dir / "PATIENTS")

        adm_d = dedupe(raw["ADMISSIONS"]).persist()
        finish("ADMISSIONS", raw["ADMISSIONS"], clean_admissions(adm_d, patients), adm_d.count())
        adm_keys = read_parquet(spark, cfg.clean_dir / "ADMISSIONS").select("HADM_ID")

        cleaners = {"ICUSTAYS": clean_icustays, "TRANSFERS": clean_transfers,
                    "DIAGNOSES_ICD": clean_icd, "PROCEDURES_ICD": clean_icd,
                    "LABEVENTS": clean_labevents, "PRESCRIPTIONS": clean_prescriptions,
                    "CHARTEVENTS": clean_chartevents}
        for t, fn in cleaners.items():
            if t not in raw:
                continue
            d = dedupe(raw[t]).persist()
            nd = d.count()
            cleaned = fn(d)
            if t == "LABEVENTS":
                # labs without HADM_ID are outpatient labs (kept); labs with an unknown HADM_ID are dropped
                linked = cleaned.where(F.col("HADM_ID").isNotNull()).join(adm_keys, "HADM_ID", "left_semi")
                cleaned = linked.unionByName(cleaned.where(F.col("HADM_ID").isNull()))
            else:
                cleaned = cleaned.join(adm_keys, "HADM_ID", "left_semi")   # referential integrity
            finish(t, raw[t], cleaned, nd)
            d.unpersist()
        for t, key in (("D_ICD_DIAGNOSES", "ICD9_CODE"), ("D_ICD_PROCEDURES", "ICD9_CODE"),
                       ("D_LABITEMS", "ITEMID")):
            if t in raw:
                finish(t, raw[t], clean_dict(raw[t], key), None)
        pat_d.unpersist()
        adm_d.unpersist()

    with timed("ingest: verify"):
        P = read_parquet(spark, cfg.clean_dir / "PATIENTS")
        A = read_parquet(spark, cfg.clean_dir / "ADMISSIONS")
        IC = read_parquet(spark, cfg.clean_dir / "ICUSTAYS")
        check(P.count() == P.select("SUBJECT_ID").distinct().count(), "PATIENTS: SUBJECT_ID unique", checks)
        check(A.count() == A.select("HADM_ID").distinct().count(), "ADMISSIONS: HADM_ID unique", checks)
        check(IC.count() == IC.select("ICUSTAY_ID").distinct().count(), "ICUSTAYS: ICUSTAY_ID unique", checks)
        check(A.where(F.col("DISCHTIME") < F.col("ADMITTIME")).count() == 0, "ADMISSIONS: DISCHTIME >= ADMITTIME", checks)
        check(A.where(F.col("AGE") > 90).count() == 0, "ADMISSIONS: AGE capped at 90", checks)
        check(IC.where(F.col("OUTTIME") < F.col("INTIME")).count() == 0, "ICUSTAYS: OUTTIME >= INTIME", checks)
        orphan = A.join(P, "SUBJECT_ID", "left_anti").count()
        check(orphan == 0, f"ADMISSIONS: every SUBJECT_ID in PATIENTS ({orphan} orphans)", checks)
        age_stats = A.agg(F.min("AGE").alias("min"), F.expr("percentile_approx(AGE, 0.5)").alias("median"),
                          F.max("AGE").alias("max"), F.sum("AGE_SHIFTED_GT89").alias("n_shifted_gt89"),
                          F.sum(F.col("AGE").isNull().cast("int")).alias("n_null")).first().asDict()
        los_stats = A.agg(F.min("HOSP_LOS_DAYS").alias("min"),
                          F.expr("percentile_approx(HOSP_LOS_DAYS, 0.5)").alias("median"),
                          F.max("HOSP_LOS_DAYS").alias("max")).first().asDict()
        print(f"  age: {age_stats}\n  hospital LOS days: {los_stats}")

    save_json({"tables": profile}, cfg.metrics_dir / "ingest_profile.json")
    save_json({"cleaning": report, "checks": checks, "age_stats": age_stats, "hosp_los_stats": los_stats},
              cfg.metrics_dir / "ingest_report.json")
    return report

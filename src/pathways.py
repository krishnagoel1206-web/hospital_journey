"""Stage 6 - clinical and treatment pathway analysis.

* Most common diagnoses, procedures and drugs (with outcomes per diagnosis).
* Care-unit pathways per admission from TRANSFERS (consecutive repeats collapsed, ending in
  DISCHARGE or DEATH) and their mortality, LOS, ICU duration and 30-day readmission.
* Milestone event-type sequences from the journey table (ADMISSION/TRANSFER/ICU_IN/...).
* Frequent sequential patterns of care units with Spark ML PrefixSpan.
* Frequent diagnosis itemsets and association rules with Spark ML FP-Growth, plus the
  outcomes of admissions that contain each itemset.
"""
import csv

from pyspark.ml.fpm import FPGrowth, PrefixSpan
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from .common import read_parquet, save_json, timed, write_parquet
from .config import Config
from .integrate import register_views

OUTCOMES = """COUNT(*) AS N_ADMISSIONS,
       ROUND(AVG(f.HOSPITAL_EXPIRE_FLAG), 4) AS MORTALITY,
       ROUND(AVG(f.HOSP_LOS_DAYS), 2) AS MEAN_LOS_DAYS,
       ROUND(PERCENTILE_APPROX(f.HOSP_LOS_DAYS, 0.5), 2) AS MEDIAN_LOS_DAYS,
       ROUND(AVG(f.ICU_LOS_DAYS), 2) AS MEAN_ICU_DAYS,
       ROUND(AVG(CASE WHEN f.HOSPITAL_EXPIRE_FLAG = 0 THEN f.READMIT_30D END), 4) AS READMIT_30D_RATE"""

UNIT_PATH_SQL = """
WITH steps AS (
  SELECT HADM_ID, SORT_ARRAY(COLLECT_LIST(STRUCT(INTIME, COALESCE(CURR_CAREUNIT, 'WARD') AS UNIT))) AS s
  FROM transfers WHERE EVENTTYPE IN ('admit', 'transfer') GROUP BY HADM_ID),
units AS (SELECT HADM_ID, TRANSFORM(s, x -> x.UNIT) AS u FROM steps),
collapsed AS (SELECT HADM_ID, FILTER(u, (x, i) -> i = 0 OR x <> u[i - 1]) AS PATH FROM units)
SELECT f.HADM_ID,
       -- outcome-free path (used to relate pathways to mortality / LOS / readmission)
       CONCAT_WS(' > ', COALESCE(c.PATH, ARRAY('WARD'))) AS CARE_UNIT_PATH,
       CONCAT_WS(' > ', CONCAT(COALESCE(c.PATH, ARRAY('WARD')),
                 ARRAY(CASE WHEN f.HOSPITAL_EXPIRE_FLAG = 1 THEN 'DEATH' ELSE 'DISCHARGE' END))) AS CARE_UNIT_PATH_WITH_END,
       COALESCE(c.PATH, ARRAY('WARD')) AS PATH_ARRAY
FROM features_full f LEFT JOIN collapsed c ON f.HADM_ID = c.HADM_ID
"""

MILESTONE_SQL = """
WITH m AS (
  SELECT HADM_ID, SORT_ARRAY(COLLECT_LIST(STRUCT(EVENT_SEQ, EVENT_TYPE))) AS s
  FROM journey_events
  WHERE EVENT_TYPE IN ('ADMISSION', 'TRANSFER', 'ICU_IN', 'ICU_OUT', 'DISCHARGE')   -- NEXT_ADMISSION left out: it is an outcome
  GROUP BY HADM_ID),
t AS (SELECT HADM_ID, TRANSFORM(s, x -> x.EVENT_TYPE) AS u FROM m)
SELECT HADM_ID, CONCAT_WS(' > ', FILTER(u, (x, i) -> i = 0 OR x <> u[i - 1])) AS EVENT_SEQUENCE FROM t
"""


def outcomes_by(spark, view, key, n=20, min_n=1):
    return spark.sql(f"""
        SELECT {key}, {OUTCOMES} FROM {view} p JOIN features_full f ON p.HADM_ID = f.HADM_ID
        GROUP BY {key} HAVING COUNT(*) >= {min_n} ORDER BY N_ADMISSIONS DESC LIMIT {n}""")


def to_csv(rows, path):
    rows = [r.asDict() if hasattr(r, "asDict") else r for r in rows]
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (", ".join(map(str, v)) if isinstance(v, list) else v) for k, v in r.items()})


def run(spark: SparkSession, cfg: Config):
    register_views(spark, cfg)
    read_parquet(spark, cfg.features_dir / "features_full").createOrReplaceTempView("features_full")
    read_parquet(spark, cfg.journey_dir / "journey_events").createOrReplaceTempView("journey_events")
    n_adm = spark.table("features_full").count()
    min_n = max(3, int(n_adm * 0.002))   # hide tiny groups from outcome tables
    out, A, M = {}, cfg.analytics_dir, cfg.metrics_dir

    with timed("pathways: top diagnoses / procedures / drugs"):
        top_dx = spark.sql(f"""
            SELECT d.ICD9_CODE, MAX(t.SHORT_TITLE) AS TITLE, {OUTCOMES},
                   ROUND(COUNT(*) / {n_adm}, 4) AS SHARE_OF_ADMISSIONS
            FROM (SELECT DISTINCT HADM_ID, ICD9_CODE FROM diagnoses_icd) d
            JOIN features_full f ON d.HADM_ID = f.HADM_ID
            LEFT JOIN d_icd_diagnoses t ON d.ICD9_CODE = t.ICD9_CODE
            GROUP BY d.ICD9_CODE ORDER BY N_ADMISSIONS DESC LIMIT 25""")
        top_px = spark.sql(f"""
            SELECT p.ICD9_CODE, MAX(t.SHORT_TITLE) AS TITLE, {OUTCOMES},
                   ROUND(COUNT(*) / {n_adm}, 4) AS SHARE_OF_ADMISSIONS
            FROM (SELECT DISTINCT HADM_ID, ICD9_CODE FROM procedures_icd) p
            JOIN features_full f ON p.HADM_ID = f.HADM_ID
            LEFT JOIN d_icd_procedures t ON p.ICD9_CODE = t.ICD9_CODE
            GROUP BY p.ICD9_CODE ORDER BY N_ADMISSIONS DESC LIMIT 25""")
        top_rx = spark.sql(f"""
            SELECT DRUG, COUNT(*) AS N_PRESCRIPTIONS, COUNT(DISTINCT HADM_ID) AS N_ADMISSIONS,
                   ROUND(COUNT(DISTINCT HADM_ID) / {n_adm}, 4) AS SHARE_OF_ADMISSIONS
            FROM prescriptions GROUP BY DRUG ORDER BY N_PRESCRIPTIONS DESC LIMIT 25""")
        for name, d in (("top_diagnoses", top_dx), ("top_procedures", top_px), ("top_drugs", top_rx)):
            write_parquet(d.coalesce(1), A / name)
            rows = d.collect()
            to_csv(rows, M / f"{name}.csv")
            out[name] = [r.asDict() for r in rows[:10]]

    with timed("pathways: care-unit pathways + outcomes"):
        paths = spark.sql(UNIT_PATH_SQL)
        write_parquet(paths, A / "admission_care_unit_path")
        read_parquet(spark, A / "admission_care_unit_path").createOrReplaceTempView("unit_paths")
        unit_out = outcomes_by(spark, "unit_paths", "CARE_UNIT_PATH", 20, min_n)
        write_parquet(unit_out.coalesce(1), A / "care_unit_path_outcomes")
        rows = unit_out.collect()
        to_csv(rows, M / "care_unit_path_outcomes.csv")
        out["care_unit_paths"] = [r.asDict() for r in rows[:10]]
        out["n_distinct_care_unit_paths"] = spark.sql("SELECT COUNT(DISTINCT CARE_UNIT_PATH) c FROM unit_paths").first()["c"]

        # outcomes by first ICU unit and by number of transfers
        first_icu = spark.sql(f"SELECT f.FIRST_ICU_UNIT, {OUTCOMES} FROM features_full f GROUP BY f.FIRST_ICU_UNIT ORDER BY N_ADMISSIONS DESC")
        transfers = spark.sql(f"""SELECT CASE WHEN f.TRANSFER_COUNT >= 4 THEN '4+' ELSE CAST(f.TRANSFER_COUNT AS STRING) END AS TRANSFERS,
                                  {OUTCOMES} FROM features_full f GROUP BY 1 ORDER BY 1""")
        adm_type = spark.sql(f"SELECT f.ADMISSION_TYPE, {OUTCOMES} FROM features_full f GROUP BY 1 ORDER BY N_ADMISSIONS DESC")
        for name, d in (("outcomes_by_first_icu_unit", first_icu), ("outcomes_by_transfer_count", transfers),
                        ("outcomes_by_admission_type", adm_type)):
            write_parquet(d.coalesce(1), A / name)
            rows = d.collect()
            to_csv(rows, M / f"{name}.csv")
            out[name] = [r.asDict() for r in rows]

    with timed("pathways: milestone event sequences"):
        ms = spark.sql(MILESTONE_SQL)
        ms.createOrReplaceTempView("milestones")
        ms_out = outcomes_by(spark, "milestones", "EVENT_SEQUENCE", 15, min_n)
        write_parquet(ms_out.coalesce(1), A / "event_sequence_outcomes")
        rows = ms_out.collect()
        to_csv(rows, M / "event_sequence_outcomes.csv")
        out["event_sequences"] = [r.asDict() for r in rows[:10]]

    with timed("pathways: PrefixSpan on care-unit sequences"):
        seqs = spark.sql("SELECT TRANSFORM(PATH_ARRAY, x -> ARRAY(x)) AS sequence FROM unit_paths")
        ps = PrefixSpan(minSupport=0.02, maxPatternLength=4, maxLocalProjDBSize=32000000)
        pat = ps.findFrequentSequentialPatterns(seqs) \
            .withColumn("PATTERN", F.expr("CONCAT_WS(' > ', TRANSFORM(sequence, x -> ARRAY_JOIN(x, '+')))")) \
            .withColumn("LENGTH", F.size("sequence")) \
            .withColumn("SUPPORT", F.round(F.col("freq") / n_adm, 4)) \
            .select("PATTERN", "LENGTH", F.col("freq").alias("N_ADMISSIONS"), "SUPPORT") \
            .where("LENGTH >= 2").orderBy(F.desc("N_ADMISSIONS"))
        write_parquet(pat.coalesce(1), A / "care_unit_sequential_patterns")
        rows = pat.limit(30).collect()
        to_csv(rows, M / "care_unit_sequential_patterns.csv")
        out["prefixspan_top"] = [r.asDict() for r in rows[:10]]

    with timed("pathways: FP-Growth on diagnoses"):
        baskets = spark.sql("SELECT HADM_ID, COLLECT_SET(ICD9_CODE) AS items FROM diagnoses_icd GROUP BY HADM_ID").cache()
        n_b = baskets.count()
        min_sup = 0.05 if n_b < 2000 else 0.02
        fp = FPGrowth(itemsCol="items", minSupport=min_sup, minConfidence=0.3).fit(baskets)
        titles = {r["ICD9_CODE"]: r["SHORT_TITLE"] for r in
                  spark.table("d_icd_diagnoses").select("ICD9_CODE", "SHORT_TITLE").collect()}
        sets = fp.freqItemsets.withColumn("SIZE", F.size("items")).withColumn("SUPPORT", F.round(F.col("freq") / n_b, 4))
        multi = sets.where("SIZE >= 2").orderBy(F.desc("freq")).limit(25).withColumn("SET_ID", F.monotonically_increasing_id()).cache()
        # outcomes of admissions containing every code of the itemset
        multi.createOrReplaceTempView("itemsets")
        baskets.createOrReplaceTempView("baskets")
        set_out = spark.sql(f"""
            SELECT s.SET_ID, FIRST(s.items) AS ITEMS, FIRST(s.freq) AS N_ADMISSIONS, FIRST(s.SUPPORT) AS SUPPORT,
                   ROUND(AVG(f.HOSPITAL_EXPIRE_FLAG), 4) AS MORTALITY, ROUND(AVG(f.HOSP_LOS_DAYS), 2) AS MEAN_LOS_DAYS,
                   ROUND(AVG(f.ICU_LOS_DAYS), 2) AS MEAN_ICU_DAYS,
                   ROUND(AVG(CASE WHEN f.HOSPITAL_EXPIRE_FLAG = 0 THEN f.READMIT_30D END), 4) AS READMIT_30D_RATE
            FROM itemsets s CROSS JOIN baskets b JOIN features_full f ON b.HADM_ID = f.HADM_ID
            WHERE SIZE(ARRAY_EXCEPT(s.items, b.items)) = 0
            GROUP BY s.SET_ID ORDER BY N_ADMISSIONS DESC""").collect()
        itemset_rows = [{"items": " + ".join(r["ITEMS"]),
                         "titles": " + ".join(titles.get(c, c) or c for c in r["ITEMS"]),
                         "n_admissions": r["N_ADMISSIONS"], "support": r["SUPPORT"], "mortality": r["MORTALITY"],
                         "mean_los_days": r["MEAN_LOS_DAYS"], "mean_icu_days": r["MEAN_ICU_DAYS"],
                         "readmit_30d_rate": r["READMIT_30D_RATE"]} for r in set_out]
        rules = fp.associationRules.orderBy(F.desc("lift")).limit(25).collect()
        rule_rows = [{"antecedent": " + ".join(titles.get(c, c) or c for c in r["antecedent"]),
                      "consequent": " + ".join(titles.get(c, c) or c for c in r["consequent"]),
                      "confidence": round(r["confidence"], 4), "lift": round(r["lift"], 3),
                      "support": round(r["support"], 4)} for r in rules]
        to_csv(itemset_rows, M / "fpgrowth_itemsets.csv")
        to_csv(rule_rows, M / "fpgrowth_rules.csv")
        spark.createDataFrame(itemset_rows).coalesce(1).write.mode("overwrite").parquet(str(A / "fpgrowth_itemsets").replace("\\", "/")) if itemset_rows else None
        spark.createDataFrame(rule_rows).coalesce(1).write.mode("overwrite").parquet(str(A / "fpgrowth_rules").replace("\\", "/")) if rule_rows else None
        out["fpgrowth"] = {"min_support": min_sup, "baskets": n_b, "n_frequent_itemsets": sets.count(),
                           "top_itemsets": itemset_rows[:10], "top_rules_by_lift": rule_rows[:10]}
        baskets.unpersist()
        multi.unpersist()

    with timed("pathways: readmission overview + figures"):
        ov = spark.sql("""SELECT COUNT(*) n, ROUND(AVG(HOSPITAL_EXPIRE_FLAG), 4) mortality,
                                 ROUND(AVG(CASE WHEN HOSPITAL_EXPIRE_FLAG = 0 THEN READMIT_30D END), 4) readmit_30d_rate,
                                 ROUND(AVG(HOSP_LOS_DAYS), 2) mean_los, ROUND(AVG(ICU_LOS_DAYS), 2) mean_icu_days
                          FROM features_full""").first().asDict()
        out["overview"] = ov
        plot(out, cfg)

    save_json(out, M / "pathways_report.json")
    print(f"  overview: {ov}")


def plot(out, cfg: Config):
    from .viz import SERIES, TEXT2, bar_kwargs, plt, save
    s = cfg.out_dir.name
    dx = out["top_diagnoses"][:12][::-1]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh([f"{d['ICD9_CODE']} {(d['TITLE'] or '')[:28]}" for d in dx], [d["N_ADMISSIONS"] for d in dx], **bar_kwargs())
    ax.set(xlabel="admissions with this diagnosis", title=f"Most common diagnoses ({s})")
    ax.grid(axis="y", visible=False)
    save(fig, cfg.figures_dir / "top_diagnoses.png")

    rx = out["top_drugs"][:12][::-1]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh([d["DRUG"][:34] for d in rx], [d["N_PRESCRIPTIONS"] for d in rx], **bar_kwargs())
    ax.set(xlabel="prescriptions", title=f"Most prescribed drugs ({s})")
    ax.grid(axis="y", visible=False)
    save(fig, cfg.figures_dir / "top_drugs.png")

    cu = out["care_unit_paths"][:10][::-1]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    labels = [c["CARE_UNIT_PATH"][:46] for c in cu]
    axes[0].barh(labels, [c["N_ADMISSIONS"] for c in cu], **bar_kwargs(SERIES[0]))
    axes[0].set(xlabel="admissions", title=f"Care-unit pathways ({s})")
    axes[1].barh(labels, [c["MORTALITY"] for c in cu], **bar_kwargs(SERIES[0]))
    axes[1].set(xlabel="in-hospital mortality", title="Mortality by pathway")
    for ax in axes:
        ax.grid(axis="y", visible=False)
    save(fig, cfg.figures_dir / "care_unit_pathways.png")

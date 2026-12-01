"""Stage 7 - hospital resource analytics.

* ICU occupancy over time by care unit (daily census from ICU stays -> monthly average).
* Simple forecast of monthly ICU occupancy: Spark ML LinearRegression on lagged values and
  month-of-year, evaluated on the last 24 months against naive baselines, then 12 months ahead.
* LOS distributions (hospital and ICU), by admission type.
* Transfer flows between units, admissions by type and time, medication demand.
Note: MIMIC-III shifts every patient's dates by a random offset, so calendar trends are not the
real hospital's history (day of week, hour of day and seasonality are preserved).
"""
import csv
import math

from pyspark.ml.feature import VectorAssembler
from pyspark.ml.regression import LinearRegression
from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F

from .common import read_parquet, save_json, timed, write_parquet
from .config import Config
from .integrate import register_views

LAGS = [1, 2, 3, 12]
HOLDOUT_MONTHS = 24
HORIZON = 12


def to_csv(rows, path):
    rows = [r.asDict() if hasattr(r, "asDict") else r for r in rows]
    if rows:
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


def save_small(spark_df, cfg, name):
    write_parquet(spark_df.coalesce(1), cfg.analytics_dir / name)
    rows = read_parquet(spark_df.sparkSession, cfg.analytics_dir / name).collect()
    to_csv(rows, cfg.metrics_dir / f"{name}.csv")
    return rows


def forecast(spark, monthly, cfg):
    """monthly: DataFrame(MONTH date, CENSUS double) with every month present.
    The series is first trimmed to its active period (between 1% and 99% of cumulative ICU
    patient-days): the ramp-up/ramp-down tails at the edges of the shifted date range are
    almost empty months and would make the holdout meaningless."""
    cum = Window.orderBy("MONTH").rowsBetween(Window.unboundedPreceding, 0)
    tot = monthly.agg(F.sum("CENSUS")).first()[0] or 0.0
    shares = monthly.withColumn("CUM", F.sum("CENSUS").over(cum) / F.lit(tot if tot else 1.0))
    active = shares.where((F.col("CUM") >= 0.01) & (F.col("CUM") <= 0.99)).select("MONTH", "CENSUS")
    span = active.agg(F.min("MONTH").alias("a"), F.max("MONTH").alias("b"), F.count("*").alias("n")).first()
    monthly = active
    w = Window.orderBy("MONTH")
    df = monthly.withColumn("T", F.row_number().over(w))
    for k in LAGS:
        df = df.withColumn(f"LAG{k}", F.lag("CENSUS", k).over(w))
    df = (df.withColumn("M_SIN", F.sin(2 * math.pi * F.month("MONTH") / 12))
            .withColumn("M_COS", F.cos(2 * math.pi * F.month("MONTH") / 12))
            .dropna())
    write_parquet(active.coalesce(1), cfg.analytics_dir / "icu_monthly_census_active")
    n = df.count()
    if n < HOLDOUT_MONTHS + 24:
        return {"skipped": f"only {n} usable months"}, [], []
    cut = df.agg(F.max("T")).first()[0] - HOLDOUT_MONTHS
    feats = [f"LAG{k}" for k in LAGS] + ["M_SIN", "M_COS"]
    asm = VectorAssembler(inputCols=feats, outputCol="features")
    train, test = asm.transform(df.where(F.col("T") <= cut)), asm.transform(df.where(F.col("T") > cut))
    lr = LinearRegression(featuresCol="features", labelCol="CENSUS", regParam=0.01).fit(train)
    pred = lr.transform(test).select("MONTH", "CENSUS", "prediction", "LAG1", "LAG12").orderBy("MONTH").collect()

    def err(pairs):
        mae = sum(abs(a - b) for a, b in pairs) / len(pairs)
        rmse = math.sqrt(sum((a - b) ** 2 for a, b in pairs) / len(pairs))
        return round(mae, 4), round(rmse, 4)
    m_lr = err([(r["CENSUS"], r["prediction"]) for r in pred])
    m_naive = err([(r["CENSUS"], r["LAG1"]) for r in pred])
    m_seas = err([(r["CENSUS"], r["LAG12"]) for r in pred])
    metrics = {"model": "LinearRegression(lags 1,2,3,12 + month sin/cos)",
               "active_period": {"from": str(span["a"]), "to": str(span["b"]), "months": span["n"],
                                 "rule": "months between 1% and 99% of cumulative ICU patient-days"},
               "mean_monthly_census_active": round(active.agg(F.avg("CENSUS")).first()[0], 4),
               "train_months": cut - max(LAGS),
               "holdout_months": HOLDOUT_MONTHS,
               "mae_rmse": {"linear_regression": m_lr, "naive_last_month": m_naive, "seasonal_naive_lag12": m_seas},
               "coefficients": dict(zip(feats, [round(c, 4) for c in lr.coefficients])),
               "intercept": round(lr.intercept, 4)}
    # recursive 12-month-ahead forecast from the full history (refit on all months)
    full = LinearRegression(featuresCol="features", labelCol="CENSUS", regParam=0.01).fit(asm.transform(df))
    hist = [(r["MONTH"], r["CENSUS"]) for r in monthly.orderBy("MONTH").collect()]
    values = [v for _, v in hist]
    last = hist[-1][0]
    future = []
    from pyspark.ml.linalg import Vectors
    y, m = last.year, last.month
    for _ in range(HORIZON):
        m += 1
        if m > 12:
            y, m = y + 1, 1
        x = [values[-k] for k in LAGS] + [math.sin(2 * math.pi * m / 12), math.cos(2 * math.pi * m / 12)]
        v = float(full.intercept + sum(c * xi for c, xi in zip(full.coefficients, x)))
        v = max(v, 0.0)
        values.append(v)
        future.append({"MONTH": f"{y:04d}-{m:02d}-01", "FORECAST_CENSUS": round(v, 3)})
    holdout = [{"MONTH": str(r["MONTH"]), "ACTUAL": round(r["CENSUS"], 3), "PREDICTED": round(r["prediction"], 3)}
               for r in pred]
    return metrics, holdout, future


def run(spark: SparkSession, cfg: Config):
    register_views(spark, cfg)
    read_parquet(spark, cfg.features_dir / "features_full").createOrReplaceTempView("features_full")
    out = {}

    with timed("resources: ICU census"):
        # one row per ICU stay per calendar day it touches
        daily = spark.sql("""
            SELECT DAY, FIRST_CAREUNIT AS CARE_UNIT, COUNT(*) AS CENSUS
            FROM (SELECT FIRST_CAREUNIT,
                         EXPLODE(SEQUENCE(TO_DATE(INTIME), TO_DATE(COALESCE(OUTTIME, INTIME)), INTERVAL 1 DAY)) AS DAY
                  FROM icustays)
            GROUP BY DAY, FIRST_CAREUNIT""")
        write_parquet(daily, cfg.analytics_dir / "icu_daily_census")
        daily = read_parquet(spark, cfg.analytics_dir / "icu_daily_census")
        daily.createOrReplaceTempView("icu_daily")
        # monthly average daily census per unit (days without patients count as 0)
        monthly_unit = spark.sql("""
            SELECT TRUNC(DAY, 'MM') AS MONTH, CARE_UNIT,
                   ROUND(SUM(CENSUS) / DAY(LAST_DAY(TRUNC(DAY, 'MM'))), 4) AS AVG_DAILY_CENSUS
            FROM icu_daily GROUP BY TRUNC(DAY, 'MM'), CARE_UNIT""")
        write_parquet(monthly_unit, cfg.analytics_dir / "icu_monthly_census_by_unit")
        # complete month calendar for the total
        rng = spark.sql("SELECT MIN(TRUNC(DAY,'MM')) a, MAX(TRUNC(DAY,'MM')) b FROM icu_daily").first()
        months = spark.sql(f"SELECT EXPLODE(SEQUENCE(DATE'{rng['a']}', DATE'{rng['b']}', INTERVAL 1 MONTH)) AS MONTH")
        tot = spark.sql("""SELECT TRUNC(DAY,'MM') MONTH, SUM(CENSUS) / DAY(LAST_DAY(TRUNC(DAY,'MM'))) AS CENSUS
                           FROM icu_daily GROUP BY TRUNC(DAY,'MM')""")
        monthly = months.join(tot, "MONTH", "left").fillna(0.0, ["CENSUS"]).cache()
        write_parquet(monthly, cfg.analytics_dir / "icu_monthly_census_total")
        by_unit = spark.sql("""SELECT CARE_UNIT, COUNT(*) AS DAYS_WITH_PATIENTS, ROUND(AVG(CENSUS), 3) AS MEAN_CENSUS_WHEN_OPEN,
                                      MAX(CENSUS) AS PEAK_CENSUS, SUM(CENSUS) AS PATIENT_DAYS
                               FROM icu_daily GROUP BY CARE_UNIT ORDER BY PATIENT_DAYS DESC""")
        out["icu_census_by_unit"] = [r.asDict() for r in save_small(by_unit, cfg, "icu_census_by_unit")]
        out["months_covered"] = monthly.count()

    with timed("resources: ICU occupancy forecast"):
        fmetrics, holdout, future = forecast(spark, monthly, cfg)
        out["forecast"] = fmetrics
        to_csv(holdout, cfg.metrics_dir / "icu_forecast_holdout.csv")
        to_csv(future, cfg.metrics_dir / "icu_forecast_next12.csv")
        print(f"  forecast: {fmetrics.get('mae_rmse', fmetrics)}")

    with timed("resources: LOS distributions"):
        los_hist = spark.sql("""
            SELECT 'hospital' AS KIND, LEAST(FLOOR(HOSP_LOS_DAYS), 30) AS LOS_DAY_BIN, COUNT(*) AS N FROM features_full GROUP BY 2
            UNION ALL
            SELECT 'icu', LEAST(FLOOR(ICU_LOS_DAYS), 30), COUNT(*) FROM icustays WHERE ICU_LOS_DAYS IS NOT NULL GROUP BY 2
            ORDER BY 1, 2""")
        out["los_histogram"] = [r.asDict() for r in save_small(los_hist, cfg, "los_histogram")]
        los_type = spark.sql("""
            SELECT ADMISSION_TYPE, COUNT(*) AS N, ROUND(AVG(HOSP_LOS_DAYS), 2) AS MEAN_LOS,
                   ROUND(PERCENTILE_APPROX(HOSP_LOS_DAYS, 0.25), 2) AS P25, ROUND(PERCENTILE_APPROX(HOSP_LOS_DAYS, 0.5), 2) AS MEDIAN,
                   ROUND(PERCENTILE_APPROX(HOSP_LOS_DAYS, 0.75), 2) AS P75, ROUND(PERCENTILE_APPROX(HOSP_LOS_DAYS, 0.95), 2) AS P95,
                   ROUND(AVG(ICU_LOS_DAYS), 2) AS MEAN_ICU_DAYS
            FROM features_full GROUP BY ADMISSION_TYPE ORDER BY N DESC""")
        out["los_by_admission_type"] = [r.asDict() for r in save_small(los_type, cfg, "los_by_admission_type")]

    with timed("resources: transfer flows"):
        flows = spark.sql("""
            SELECT COALESCE(PREV_CAREUNIT, 'WARD') AS FROM_UNIT, COALESCE(CURR_CAREUNIT, 'WARD') AS TO_UNIT, COUNT(*) AS N
            FROM transfers WHERE EVENTTYPE = 'transfer' GROUP BY 1, 2 ORDER BY N DESC""")
        out["transfer_flows_top"] = [r.asDict() for r in save_small(flows, cfg, "transfer_flows")][:15]

    with timed("resources: admissions by type and time"):
        by_time = spark.sql("""
            SELECT ADMISSION_TYPE, HOUR(ADMITTIME) AS HOUR, DAYOFWEEK(ADMITTIME) AS DOW, MONTH(ADMITTIME) AS MONTH,
                   COUNT(*) AS N
            FROM features_full GROUP BY 1, 2, 3, 4""")
        write_parquet(by_time, cfg.analytics_dir / "admissions_by_time")
        bt = read_parquet(spark, cfg.analytics_dir / "admissions_by_time")
        hour = bt.groupBy("ADMISSION_TYPE", "HOUR").agg(F.sum("N").alias("N")).orderBy("ADMISSION_TYPE", "HOUR")
        dow = bt.groupBy("ADMISSION_TYPE", "DOW").agg(F.sum("N").alias("N")).orderBy("ADMISSION_TYPE", "DOW")
        mon = bt.groupBy("ADMISSION_TYPE", "MONTH").agg(F.sum("N").alias("N")).orderBy("ADMISSION_TYPE", "MONTH")
        out["admissions_by_type"] = {r["ADMISSION_TYPE"]: r["N"] for r in
                                     bt.groupBy("ADMISSION_TYPE").agg(F.sum("N").alias("N")).collect()}
        hour_rows = save_small(hour, cfg, "admissions_by_hour")
        dow_rows = save_small(dow, cfg, "admissions_by_dow")
        save_small(mon, cfg, "admissions_by_month")

    with timed("resources: medication demand"):
        top = [r["DRUG"] for r in spark.sql("SELECT DRUG, COUNT(*) n FROM prescriptions GROUP BY DRUG ORDER BY n DESC LIMIT 10").collect()]
        demand = spark.sql("""SELECT DRUG, COUNT(*) AS N_PRESCRIPTIONS, COUNT(DISTINCT HADM_ID) AS N_ADMISSIONS,
                                     ROUND(AVG(DATEDIFF(COALESCE(ENDDATE, STARTDATE), STARTDATE) + 1), 2) AS MEAN_DAYS_PRESCRIBED,
                                     SUM(DATEDIFF(COALESCE(ENDDATE, STARTDATE), STARTDATE) + 1) AS DRUG_DAYS
                              FROM prescriptions GROUP BY DRUG ORDER BY N_PRESCRIPTIONS DESC LIMIT 25""")
        out["medication_demand_top"] = [r.asDict() for r in save_small(demand, cfg, "medication_demand")][:10]
        out["prescriptions_per_patient_day"] = round(
            spark.table("prescriptions").count() / spark.sql("SELECT SUM(HOSP_LOS_DAYS) s FROM features_full").first()["s"], 3)

    with timed("resources: figures"):
        plot(spark, cfg, monthly, holdout, future, out, hour_rows, flows.collect(), top)
    save_json(out, cfg.metrics_dir / "resources_report.json")
    monthly.unpersist()


def plot(spark, cfg, monthly, holdout, future, out, hour_rows, flows, top_drugs):
    import datetime as dt
    from .viz import SERIES, SEQ_CMAP, TEXT2, bar_kwargs, plt, save
    s = cfg.out_dir.name
    # ICU occupancy: last 10 years of the ACTIVE period + holdout prediction + forecast
    act = read_parquet(spark, cfg.analytics_dir / "icu_monthly_census_active")
    hist = [(r["MONTH"], r["CENSUS"]) for r in act.orderBy("MONTH").collect()]
    hist = hist[-120:]
    fig, ax = plt.subplots(figsize=(10, 4.6))
    ax.plot([h[0] for h in hist], [h[1] for h in hist], color=SERIES[0], label="actual (avg daily ICU census)")
    if holdout:
        ax.plot([dt.date.fromisoformat(h["MONTH"]) for h in holdout], [h["PREDICTED"] for h in holdout],
                color=SERIES[1], label="model on 24-month holdout")
    if future:
        ax.plot([dt.date.fromisoformat(f["MONTH"]) for f in future], [f["FORECAST_CENSUS"] for f in future],
                color=SERIES[1], linestyle="--", label="12-month forecast")
    ax.set(ylabel="patients in ICU (monthly mean)",
           title=f"ICU occupancy and forecast - last 10 years of the active period ({s})")
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=3)
    save(fig, cfg.figures_dir / "icu_occupancy_forecast.png")

    # occupancy by care unit (monthly, last 10 years), small multiples on one shared axis
    units = [u["CARE_UNIT"] for u in out["icu_census_by_unit"]][:6]
    mu = {}
    for r in read_parquet(spark, cfg.analytics_dir / "icu_monthly_census_by_unit").collect():
        mu.setdefault(r["CARE_UNIT"], {})[r["MONTH"]] = r["AVG_DAILY_CENSUS"]
    months = [h[0] for h in hist]
    fig, axes = plt.subplots(len(units), 1, figsize=(10, 1.5 * len(units) + 0.8), sharex=True, sharey=True)
    axes = axes if len(units) > 1 else [axes]
    for ax, u in zip(axes, units):
        ax.plot(months, [mu.get(u, {}).get(m, 0.0) for m in months], color=SERIES[0], linewidth=1.5)
        ax.set_ylabel(u, rotation=0, ha="right", va="center")
    axes[0].set_title(f"ICU occupancy by care unit - monthly mean census ({s})")
    save(fig, cfg.figures_dir / "icu_occupancy_by_unit.png")

    # LOS histograms
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, kind in zip(axes, ("hospital", "icu")):
        rows = [r for r in out["los_histogram"] if r["KIND"] == kind]
        ax.bar([r["LOS_DAY_BIN"] for r in rows], [r["N"] for r in rows], width=1.0, **bar_kwargs())
        ax.set_xticks([0, 5, 10, 15, 20, 25, 30], ["0", "5", "10", "15", "20", "25", "30+"])
        ax.set(xlabel="whole-day bin (30+ = 30 days or longer)",
               ylabel="admissions" if kind == "hospital" else "ICU stays",
               title=f"{kind.capitalize()} LOS ({s})")
    save(fig, cfg.figures_dir / "los_distributions.png")

    # transfer flow matrix
    names = sorted({f["FROM_UNIT"] for f in flows} | {f["TO_UNIT"] for f in flows})
    ix = {n: i for i, n in enumerate(names)}
    mat = [[0] * len(names) for _ in names]
    for f in flows:
        mat[ix[f["FROM_UNIT"]]][ix[f["TO_UNIT"]]] = f["N"]
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    import numpy as np
    cmap = SEQ_CMAP.copy()
    cmap.set_bad("#ffffff")   # no transfers -> blank surface, not the lightest blue
    ax.imshow(np.ma.masked_equal(np.array(mat, dtype=float), 0), cmap=cmap)
    mx = max(max(r) for r in mat) or 1
    for i in range(len(names)):
        for j in range(len(names)):
            if mat[i][j]:
                ax.text(j, i, f"{mat[i][j]:,}", ha="center", va="center", fontsize=8,
                        color="#ffffff" if mat[i][j] > mx * 0.55 else "#191919")
    ax.set_xticks(range(len(names)), names, rotation=45)
    ax.set_yticks(range(len(names)), names)
    ax.set(xlabel="to unit", ylabel="from unit", title=f"Transfer flows between units ({s})")
    ax.grid(False)
    save(fig, cfg.figures_dir / "transfer_flows.png")

    # admissions by hour of day per admission type (lines, fixed colour per type)
    types = sorted({r["ADMISSION_TYPE"] for r in hour_rows})
    fig, ax = plt.subplots(figsize=(9, 3.8))
    for i, t in enumerate(types[:4]):
        rows = sorted([r for r in hour_rows if r["ADMISSION_TYPE"] == t], key=lambda r: r["HOUR"])
        ax.plot([r["HOUR"] for r in rows], [r["N"] for r in rows], color=SERIES[i], label=t, marker="o", markersize=3)
    ax.set(xlabel="hour of admission", ylabel="admissions", title=f"Admissions by hour and type ({s})", xticks=range(0, 24, 3))
    ax.legend()
    save(fig, cfg.figures_dir / "admissions_by_hour.png")

    # medication demand
    md = out["medication_demand_top"][::-1]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.barh([m["DRUG"][:34] for m in md], [m["DRUG_DAYS"] for m in md], **bar_kwargs())
    ax.set(xlabel="drug-days prescribed", title=f"Medication demand - top drugs ({s})")
    ax.grid(axis="y", visible=False)
    save(fig, cfg.figures_dir / "medication_demand.png")

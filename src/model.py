"""Stage 5 - early (first-24-hours) in-hospital mortality prediction with Spark ML.

* Input: features_24h only (no whole-stay / discharge information - see features.py).
* Split by PATIENT (80/20 on a hash of SUBJECT_ID): no patient is in both train and test.
* Class imbalance: per-row class weights (n / (2 * n_class)) via weightCol in every model.
* Models: Logistic Regression, Decision Tree, Random Forest, Gradient-Boosted Trees, each a
  Spark ML Pipeline (StringIndexer -> OneHotEncoder -> Imputer -> VectorAssembler [-> scaler] -> model).
* Metrics on the test set: ROC-AUC, PR-AUC, accuracy, balanced accuracy, precision, recall,
  specificity, F1, confusion matrix (threshold 0.5 on weighted models), feature importance.
* The best model by ROC-AUC scores every cohort admission (risk for the dashboard).
"""
import csv

from pyspark.ml import Pipeline
from pyspark.ml.classification import (DecisionTreeClassifier, GBTClassifier, LogisticRegression,
                                       RandomForestClassifier)
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.feature import Imputer, OneHotEncoder, StandardScaler, StringIndexer, VectorAssembler
from pyspark.ml.functions import vector_to_array
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from .common import check, pq, read_parquet, save_json, timed, write_parquet
from .config import Config
from .features import CATEGORICAL_24H, LABEL, LEAKAGE_COLUMNS, numeric_24h_columns

TEST_PCT = 20


def preprocessing(numeric, scale):
    idx = [StringIndexer(inputCol=c, outputCol=c + "_IX", handleInvalid="keep") for c in CATEGORICAL_24H]
    ohe = OneHotEncoder(inputCols=[c + "_IX" for c in CATEGORICAL_24H],
                        outputCols=[c + "_OH" for c in CATEGORICAL_24H], handleInvalid="keep")
    imp = Imputer(inputCols=numeric, outputCols=[c + "_I" for c in numeric], strategy="median")
    asm = VectorAssembler(inputCols=[c + "_I" for c in numeric] + [c + "_OH" for c in CATEGORICAL_24H],
                          outputCol="raw_features" if scale else "features", handleInvalid="keep")
    stages = idx + [ohe, imp, asm]
    if scale:
        stages.append(StandardScaler(inputCol="raw_features", outputCol="features", withMean=True, withStd=True))
    return stages


def make_models(seed):
    common = dict(featuresCol="features", labelCol=LABEL, weightCol="WEIGHT")
    return {
        "LogisticRegression": (LogisticRegression(maxIter=200, regParam=0.01, elasticNetParam=0.0, **common), True),
        "DecisionTree": (DecisionTreeClassifier(maxDepth=6, minInstancesPerNode=5, seed=seed, **common), False),
        "RandomForest": (RandomForestClassifier(numTrees=150, maxDepth=8, minInstancesPerNode=5,
                                                featureSubsetStrategy="sqrt", seed=seed, **common), False),
        "GBT": (GBTClassifier(maxIter=80, maxDepth=4, stepSize=0.1, seed=seed, **common), False),
    }


def feature_names(df, col="features"):
    attrs = df.schema[col].metadata.get("ml_attr", {}).get("attrs", {})
    names = {}
    for group in attrs.values():
        for a in group:
            n = a["name"]
            names[a["idx"]] = n[:-2] if n.endswith("_I") else n.replace("_OH_", "=")
    return [names.get(i, f"f{i}") for i in range(max(names) + 1)] if names else []


def evaluate(pred):
    pred = pred.withColumn("P1", vector_to_array("probability")[1]).cache()
    roc = BinaryClassificationEvaluator(labelCol=LABEL, rawPredictionCol="P1", metricName="areaUnderROC").evaluate(pred)
    pr = BinaryClassificationEvaluator(labelCol=LABEL, rawPredictionCol="P1", metricName="areaUnderPR").evaluate(pred)
    cm = {(int(r[LABEL]), int(r["prediction"])): r["count"]
          for r in pred.groupBy(LABEL, "prediction").count().collect()}
    tn, fp, fn, tp = cm.get((0, 0), 0), cm.get((0, 1), 0), cm.get((1, 0), 0), cm.get((1, 1), 0)
    n = tn + fp + fn + tp
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    spec = tn / (tn + fp) if tn + fp else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    # ROC curve from 200 probability bins (computed in Spark, tiny result collected)
    bins = (pred.select(F.least(F.floor(F.col("P1") * 200), F.lit(199)).alias("b"), F.col(LABEL).alias("y"))
            .groupBy("b").agg(F.sum("y").alias("pos"), F.sum(1 - F.col("y")).alias("neg"))
            .orderBy(F.desc("b")).collect())
    P, N = sum(r["pos"] for r in bins), sum(r["neg"] for r in bins)
    tpr, fpr, cp, cn = [0.0], [0.0], 0, 0
    for r in bins:
        cp += r["pos"]
        cn += r["neg"]
        tpr.append(cp / P if P else 0.0)
        fpr.append(cn / N if N else 0.0)
    pred.unpersist()
    return {"roc_auc": round(roc, 4), "pr_auc": round(pr, 4), "accuracy": round((tp + tn) / n, 4),
            "balanced_accuracy": round((rec + spec) / 2, 4), "precision": round(prec, 4),
            "recall": round(rec, 4), "specificity": round(spec, 4), "f1": round(f1, 4),
            "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp}, "n_test": n,
            "roc_curve": {"fpr": [round(x, 4) for x in fpr], "tpr": [round(x, 4) for x in tpr]}}


def importance(model_name, fitted, names):
    m = fitted.stages[-1]
    if model_name == "LogisticRegression":
        vals = list(m.coefficients.toArray())
        kind = "standardized coefficient"
    else:
        vals = list(m.featureImportances.toArray())
        kind = "impurity importance"
    rows = sorted(zip(names, vals), key=lambda x: -abs(x[1]))
    return kind, [{"feature": f, "value": round(float(v), 5)} for f, v in rows]


def plot_all(results, cfg: Config, title_suffix):
    from .viz import MODEL_COLORS, SERIES, TEXT2, bar_kwargs, plt, save
    # ROC curves
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    for name, r in results.items():
        ax.plot(r["roc_curve"]["fpr"], r["roc_curve"]["tpr"], color=MODEL_COLORS[name],
                label=f"{name} (AUC {r['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], color=TEXT2, linewidth=1, linestyle="--", label="chance")
    ax.set(xlabel="False positive rate", ylabel="True positive rate", xlim=(0, 1), ylim=(0, 1.01),
           title=f"ROC curves - first-24h mortality ({title_suffix})")
    ax.legend(loc="lower right")
    save(fig, cfg.figures_dir / "model_roc_curves.png")
    # metric comparison (small multiples, one axis each -> no dual axis)
    metrics = ["roc_auc", "pr_auc", "balanced_accuracy", "precision", "recall", "f1"]
    fig, axes = plt.subplots(1, len(metrics), figsize=(14, 3.6), sharey=True)
    names = list(results)
    for ax, m in zip(axes, metrics):
        vals = [results[n][m] for n in names]
        ax.bar(range(len(names)), vals, **{**bar_kwargs(), "color": [MODEL_COLORS[n] for n in names]})
        for i, v in enumerate(vals):
            ax.text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=8, color=TEXT2)
        ax.set_xticks(range(len(names)), [n.replace("LogisticRegression", "LogReg").replace("RandomForest", "RF")
                                          .replace("DecisionTree", "DT") for n in names], fontsize=8)
        ax.set_title(m.replace("_", " "), fontsize=10)
        ax.set_ylim(0, 1.1)
    fig.suptitle(f"Test-set metrics by model ({title_suffix})", x=0.01, ha="left", fontweight="bold")
    save(fig, cfg.figures_dir / "model_comparison.png")
    # confusion matrices
    fig, axes = plt.subplots(1, len(results), figsize=(3.2 * len(results), 3.2))
    from .viz import SEQ_CMAP
    for ax, (name, r) in zip(axes, results.items()):
        c = r["confusion_matrix"]
        mat = [[c["tn"], c["fp"]], [c["fn"], c["tp"]]]
        ax.imshow(mat, cmap=SEQ_CMAP)
        mx = max(max(row) for row in mat)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{mat[i][j]:,}", ha="center", va="center",
                        color="#ffffff" if mat[i][j] > mx * 0.55 else "#191919", fontsize=11)
        ax.set_xticks([0, 1], ["pred survive", "pred die"])
        ax.set_yticks([0, 1], ["survived", "died"])
        ax.grid(False)
        ax.set_title(name, fontsize=10)
    save(fig, cfg.figures_dir / "model_confusion_matrices.png")


def plot_importance(name, kind, imp, cfg: Config, title_suffix):
    from .viz import SERIES, bar_kwargs, plt, save
    top = imp[:15][::-1]
    fig, ax = plt.subplots(figsize=(7, 5.2))
    ax.barh([t["feature"] for t in top], [abs(t["value"]) for t in top], **bar_kwargs(SERIES[0]))
    ax.set(xlabel=f"|{kind}|", title=f"Top features - {name} ({title_suffix})")
    ax.grid(axis="y", visible=False)
    save(fig, cfg.figures_dir / f"feature_importance_{name}.png")


CV_MAX_ROWS = 5000


def grouped_cv(df, numeric, seed, k=5):
    import statistics
    fold = F.pmod(F.xxhash64(F.col("SUBJECT_ID"), F.lit(seed + 1)), F.lit(k))
    d = df.withColumn("FOLD", fold).cache()
    out = {}
    for name in make_models(seed):
        rocs, prs = [], []
        for f in range(k):
            tr, te = d.where(F.col("FOLD") != f), d.where(F.col("FOLD") == f)
            n, pos = tr.count(), tr.agg(F.sum(LABEL)).first()[0]
            tpos = te.agg(F.sum(LABEL)).first()[0] or 0
            if not pos or tpos == 0 or tpos == te.count():
                continue  # fold without both classes cannot be scored
            w = F.when(F.col(LABEL) == 1, n / (2.0 * pos)).otherwise(n / (2.0 * (n - pos)))
            est, scale = make_models(seed)[name]
            pipe = Pipeline(stages=preprocessing(numeric, scale) + [est]).fit(tr.withColumn("WEIGHT", w))
            p = pipe.transform(te.withColumn("WEIGHT", F.lit(1.0))).withColumn("P1", vector_to_array("probability")[1])
            ev = BinaryClassificationEvaluator(labelCol=LABEL, rawPredictionCol="P1")
            rocs.append(ev.evaluate(p, {ev.metricName: "areaUnderROC"}))
            prs.append(ev.evaluate(p, {ev.metricName: "areaUnderPR"}))
        out[name] = {"folds_scored": len(rocs),
                     "roc_auc_mean": round(statistics.mean(rocs), 4), "roc_auc_sd": round(statistics.pstdev(rocs), 4),
                     "pr_auc_mean": round(statistics.mean(prs), 4), "pr_auc_sd": round(statistics.pstdev(prs), 4),
                     "roc_auc_folds": [round(x, 4) for x in rocs]}
    d.unpersist()
    return out


def run(spark: SparkSession, cfg: Config):
    checks = []
    df = read_parquet(spark, cfg.features_dir / "features_24h")
    leaked = [c for c in df.columns if c in LEAKAGE_COLUMNS]
    check(not leaked, f"model input contains no leakage columns {leaked}", checks)
    numeric = numeric_24h_columns(df)
    df = df.withColumn(LABEL, F.col(LABEL).cast("double"))

    with timed("model: patient-level split + class weights"):
        bucket = F.pmod(F.xxhash64(F.col("SUBJECT_ID"), F.lit(cfg.seed)), F.lit(100))
        df = df.withColumn("SPLIT", F.when(bucket < TEST_PCT, "test").otherwise("train"))
        train = df.where("SPLIT = 'train'")
        test = df.where("SPLIT = 'test'")
        overlap = train.select("SUBJECT_ID").intersect(test.select("SUBJECT_ID")).count()
        check(overlap == 0, f"no patient in both train and test (overlap {overlap})", checks)
        stats = {r["SPLIT"]: (r["n"], r["pos"]) for r in
                 df.groupBy("SPLIT").agg(F.count("*").alias("n"), F.sum(LABEL).alias("pos")).collect()}
        n_tr, pos_tr = stats["train"]
        w_pos, w_neg = n_tr / (2.0 * pos_tr), n_tr / (2.0 * (n_tr - pos_tr))
        weight = F.when(F.col(LABEL) == 1, w_pos).otherwise(w_neg)
        train = train.withColumn("WEIGHT", weight).cache()
        test = test.withColumn("WEIGHT", weight).cache()
        split_info = {k: {"admissions": v[0], "deaths": int(v[1]), "mortality": round(v[1] / v[0], 4)}
                      for k, v in stats.items()}
        split_info["class_weights"] = {"positive": round(w_pos, 4), "negative": round(w_neg, 4)}
        split_info["patients"] = {r["SPLIT"]: r["c"] for r in
                                  df.groupBy("SPLIT").agg(F.countDistinct("SUBJECT_ID").alias("c")).collect()}
        # a numeric column with no values in training cannot be imputed -> drop it
        nn = train.select([F.count(c).alias(c) for c in numeric]).first().asDict()
        dropped = [c for c in numeric if nn[c] == 0]
        numeric = [c for c in numeric if nn[c] > 0]
        split_info["numeric_features_dropped_all_null"] = dropped
        print(f"  {split_info}")

    results, importances, fitted_models, times = {}, {}, {}, {}
    suffix = cfg.out_dir.name
    for name, (est, scale) in make_models(cfg.seed).items():
        with timed(f"model: train + evaluate {name}"):
            import time
            t0 = time.time()
            pipe = Pipeline(stages=preprocessing(numeric, scale) + [est]).fit(train)
            times[name] = round(time.time() - t0, 2)
            pred = pipe.transform(test)
            results[name] = evaluate(pred)
            results[name]["train_seconds"] = times[name]
            names = feature_names(pred, "raw_features" if scale else "features")
            kind, imp = importance(name, pipe, names)
            importances[name] = {"kind": kind, "features": imp}
            fitted_models[name] = pipe
            r = results[name]
            print(f"  {name:<18} ROC-AUC {r['roc_auc']:.3f}  PR-AUC {r['pr_auc']:.3f}  acc {r['accuracy']:.3f}  "
                  f"bal-acc {r['balanced_accuracy']:.3f}  P {r['precision']:.3f}  R {r['recall']:.3f}  "
                  f"F1 {r['f1']:.3f}  CM {r['confusion_matrix']}")

    # small cohorts (e.g. the 100-patient demo): one 20% test split is too noisy, so also run
    # 5-fold cross-validation grouped by patient and report mean +/- sd ROC-AUC / PR-AUC.
    cv = None
    if df.count() < CV_MAX_ROWS and not cfg.extra.get("no_cv"):
        with timed("model: 5-fold patient-grouped cross-validation"):
            cv = grouped_cv(df, numeric, cfg.seed)
            for n, r in cv.items():
                print(f"  CV {n:<18} ROC-AUC {r['roc_auc_mean']:.3f} +/- {r['roc_auc_sd']:.3f}   "
                      f"PR-AUC {r['pr_auc_mean']:.3f} +/- {r['pr_auc_sd']:.3f}")

    best = max(results, key=lambda n: results[n]["roc_auc"])
    with timed(f"model: score cohort with best model ({best})"):
        scored = (fitted_models[best].transform(df.withColumn("WEIGHT", F.lit(1.0)))
                  .select("SUBJECT_ID", "HADM_ID", "SPLIT", LABEL,
                          F.round(vector_to_array("probability")[1], 4).alias("MORTALITY_RISK")))
        write_parquet(scored.withColumn("MODEL", F.lit(best)), cfg.model_dir / "predictions")
        fitted_models[best].write().overwrite().save(pq(cfg.model_dir / "best_pipeline"))
        nscored = read_parquet(spark, cfg.model_dir / "predictions").count()
        check(nscored == df.count(), f"predictions for every cohort admission ({nscored:,})", checks)

    # ---- outputs
    majority = {"accuracy_if_always_survive": round(1 - split_info["test"]["mortality"], 4)}
    save_json({"best_model": best, "split": split_info, "baseline": majority, "results": results,
               "grouped_cv_5fold": cv,
               "numeric_features": numeric, "categorical_features": CATEGORICAL_24H,
               "hyperparameters": {n: {p.name: v for p, v in e.extractParamMap().items()
                                       if p.name not in ("featuresCol", "labelCol", "weightCol")}
                                   for n, (e, _) in make_models(cfg.seed).items()},
               "checks": checks}, cfg.metrics_dir / "model_metrics.json")
    save_json(importances, cfg.metrics_dir / "feature_importance.json")
    with open(cfg.metrics_dir / "model_comparison.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "roc_auc", "pr_auc", "accuracy", "balanced_accuracy", "precision", "recall",
                    "specificity", "f1", "tn", "fp", "fn", "tp", "train_seconds"])
        for n, r in results.items():
            c = r["confusion_matrix"]
            w.writerow([n, r["roc_auc"], r["pr_auc"], r["accuracy"], r["balanced_accuracy"], r["precision"],
                        r["recall"], r["specificity"], r["f1"], c["tn"], c["fp"], c["fn"], c["tp"], r["train_seconds"]])
    with open(cfg.metrics_dir / "feature_importance.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "kind", "rank", "feature", "value"])
        for n, d in importances.items():
            for i, row in enumerate(d["features"], 1):
                w.writerow([n, d["kind"], i, row["feature"], row["value"]])
    plot_all(results, cfg, suffix)
    for n in results:
        plot_importance(n, importances[n]["kind"], importances[n]["features"], cfg, suffix)
    train.unpersist()
    test.unpersist()
    print(f"  best model by ROC-AUC: {best}")

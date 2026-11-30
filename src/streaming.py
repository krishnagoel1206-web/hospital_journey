"""Stage 8b - Spark Structured Streaming replay of LABEVENTS.

1. Takes cleaned LABEVENTS linked to an admission (at most --stream-max-rows rows, the earliest
   by CHARTTIME), cuts them into N_BATCHES consecutive CHARTTIME slices, and writes one Parquet
   file per slice into a source folder, in CHARTTIME order.
2. A streaming query reads that folder with maxFilesPerTrigger=1 (one slice per micro-batch,
   i.e. replayed in CHARTTIME order) and keeps a running count of labs and abnormal labs per
   admission in Spark state (groupBy + outputMode 'update'). Each micro-batch's updated rows are
   appended to a Parquet sink with the batch id.
3. Verification: the final streaming state equals a batch aggregation of the same rows.
"""
import os
import shutil
import time

from pyspark.ml.feature import Bucketizer
from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F

from .common import check, pq, read_parquet, save_json, timed
from .config import Config

N_BATCHES = 20


def run(spark: SparkSession, cfg: Config):
    checks = []
    max_rows = int(cfg.extra.get("stream_max_rows", 2_000_000))
    base = cfg.out_dir / "streaming"
    staging, source, ckpt = cfg.work_dir / "stream_staging", base / "source", cfg.work_dir / "stream_checkpoint"
    sink = base / "running_abnormal_counts_updates"
    for d in (staging, source, ckpt, sink):
        shutil.rmtree(d, ignore_errors=True)
    source.mkdir(parents=True, exist_ok=True)

    with timed("streaming: prepare CHARTTIME-ordered source files"):
        labs = (read_parquet(spark, cfg.clean_dir / "LABEVENTS").where("HADM_ID IS NOT NULL")
                .select("SUBJECT_ID", "HADM_ID", "ITEMID", "CHARTTIME", "VALUENUM", "IS_ABNORMAL")
                .withColumn("TS", F.col("CHARTTIME").cast("long")))
        n_all = labs.count()
        if n_all > max_rows:
            cut = labs.approxQuantile("TS", [max_rows / n_all], 0.001)[0]
            labs = labs.where(F.col("TS") <= cut)
        qs = labs.approxQuantile("TS", [i / N_BATCHES for i in range(1, N_BATCHES)], 0.001)
        splits = [-float("inf")] + sorted(set(qs)) + [float("inf")]
        labs = Bucketizer(splits=splits, inputCol="TS", outputCol="B").transform(labs) \
            .withColumn("BATCH", F.col("B").cast("int")).drop("B", "TS")
        labs.repartition("BATCH").write.mode("overwrite").partitionBy("BATCH").parquet(pq(staging))
        # move slices into the watched folder one by one, oldest CHARTTIME first, with increasing mtimes
        n_files = 0
        t_base = time.time() - 10_000
        for b in sorted(int(p.name.split("=")[1]) for p in staging.glob("BATCH=*")):
            for i, f in enumerate(sorted((staging / f"BATCH={b}").glob("*.parquet"))):
                dst = source / f"slice-{b:04d}-{i:02d}.parquet"
                shutil.move(str(f), dst)
                os.utime(dst, (t_base + n_files, t_base + n_files))
                n_files += 1
        n_rows = read_parquet(spark, source).count()
        print(f"  {n_rows:,} lab rows (of {n_all:,}) in {n_files} CHARTTIME-ordered slices")

    with timed("streaming: run streaming query"):
        schema = read_parquet(spark, source).schema
        stream = (spark.readStream.schema(schema).option("maxFilesPerTrigger", 1).parquet(pq(source)))
        running = (stream.groupBy("HADM_ID")
                   .agg(F.count("*").alias("LAB_COUNT"), F.sum("IS_ABNORMAL").alias("ABNORMAL_COUNT"),
                        F.max("CHARTTIME").alias("LAST_CHARTTIME")))
        batch_log = []

        def sink_batch(df, batch_id):
            t0 = time.time()
            df.withColumn("BATCH_ID", F.lit(batch_id)).write.mode("append").parquet(pq(sink))
            batch_log.append({"batch_id": batch_id, "updated_admissions": df.count(),
                              "sink_seconds": round(time.time() - t0, 3)})

        q = (running.writeStream.outputMode("update").foreachBatch(sink_batch)
             .option("checkpointLocation", pq(ckpt)).trigger(availableNow=True).start())
        q.awaitTermination()
        progress = [{"batch_id": p["batchId"], "input_rows": p["numInputRows"],
                     "rows_per_second": round(p.get("processedRowsPerSecond", 0.0), 1),
                     "trigger_ms": p["durationMs"].get("triggerExecution")} for p in q.recentProgress
                    if p["numInputRows"] > 0]

    with timed("streaming: verify against batch aggregation"):
        upd = read_parquet(spark, sink)
        w = Window.partitionBy("HADM_ID").orderBy(F.desc("BATCH_ID"))
        final = upd.withColumn("r", F.row_number().over(w)).where("r = 1").drop("r")
        batch = (read_parquet(spark, source).groupBy("HADM_ID")
                 .agg(F.count("*").alias("B_LAB"), F.sum("IS_ABNORMAL").alias("B_ABN")))
        mism = final.join(batch, "HADM_ID", "full_outer").where(
            "LAB_COUNT IS NULL OR B_LAB IS NULL OR LAB_COUNT <> B_LAB OR ABNORMAL_COUNT <> B_ABN").count()
        check(mism == 0, f"streaming final state == batch aggregation for every admission ({mism} mismatches)", checks)
        final.write.mode("overwrite").parquet(pq(base / "running_abnormal_counts_final"))
        totals = final.agg(F.count("*").alias("admissions"), F.sum("LAB_COUNT").alias("labs"),
                           F.sum("ABNORMAL_COUNT").alias("abnormal")).first().asDict()
        print(f"  {len(progress)} micro-batches; final state {totals}")

    # cumulative abnormal labs after each micro-batch (from the source slices, in order)
    per_slice = (read_parquet(spark, source).select(F.col("_metadata.file_name").alias("SLICE"), "IS_ABNORMAL")
                 .groupBy("SLICE").agg(F.count("*").alias("rows"), F.sum("IS_ABNORMAL").alias("abnormal"))
                 .orderBy("SLICE").collect())
    cum_abn, acc = [], 0
    for r in per_slice:
        acc += r["abnormal"]
        cum_abn.append(acc)
    plot(cfg, progress, cum_abn)
    save_json({"rows_replayed": n_rows, "rows_available": n_all, "slices": n_files, "micro_batches": progress,
               "sink_log": batch_log, "final_state_totals": totals, "checks": checks},
              cfg.metrics_dir / "streaming_report.json")


def plot(cfg, progress, cum_abn):
    from .viz import SERIES, bar_kwargs, plt, save
    s = cfg.out_dir.name
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    axes[0].bar([p["batch_id"] for p in progress], [p["rows_per_second"] for p in progress], **bar_kwargs())
    axes[0].set(xlabel="micro-batch", ylabel="rows / second", title=f"Streaming throughput ({s})")
    axes[1].plot(range(len(cum_abn)), cum_abn, color=SERIES[0], marker="o", markersize=4)
    axes[1].set(xlabel="micro-batch (CHARTTIME order)", ylabel="abnormal labs so far",
                title="Running abnormal-lab count (all admissions)")
    save(fig, cfg.figures_dir / "streaming_replay.png")

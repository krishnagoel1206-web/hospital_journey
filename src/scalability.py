"""Stage 9 - scalability evidence.

Experiment A (data size): run the main stages (ingest, integrate, journey, features, model)
on 10%, 25%, 50% and 100% of patients (deterministic patient sample, same patients in every
table) with the default shuffle-partition setting, timing every stage.
Experiment B (shuffle partitions): run ingest -> features on 100% of patients with several
spark.sql.shuffle.partitions values.
Every run writes to a scratch folder under _work/ (deleted afterwards) so the real outputs are
not touched. Results: metrics/scalability_results.csv + figures/scalability_*.png.
"""
import csv
import importlib
import shutil
import time
from dataclasses import replace

from pyspark.sql import SparkSession

from .common import read_parquet, save_json
from .config import Config

SIZE_STAGES = ["ingest", "integrate", "journey", "features", "model"]
PARTITION_STAGES = ["ingest", "integrate", "journey", "features"]


def standby_events(t_start: float, t_end: float) -> int:
    """Windows: number of sleep (Kernel-Power 42) / Modern Standby entry (506) events between two
    epoch times. A run that overlaps one has a meaningless wall-clock time."""
    import os
    import subprocess
    if os.name != "nt":
        return 0
    start = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(t_start - 1))
    end = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(t_end + 1))
    ps = ("$e = Get-WinEvent -FilterHashtable @{LogName='System'; Id=42,506; "
          f"StartTime=[datetime]'{start}'; EndTime=[datetime]'{end}'}} -ErrorAction SilentlyContinue; "
          "@($e).Count")
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True,
                             timeout=60).stdout.strip()
        return int(out or 0)
    except Exception:
        return 0


def run_timed(spark, cfg, frac, partitions, stages, tag, attempts=3):
    """run_once, repeated if the machine slept / entered standby during the run."""
    for attempt in range(1, attempts + 1):
        t0 = time.time()
        times, size = run_once(spark, cfg, frac, partitions, stages, tag)
        ev = standby_events(t0, time.time())
        if ev == 0:
            return times, size, attempt - 1
        print(f"### {tag}: {ev} sleep/standby event(s) during the run - timing discarded, re-running")
    raise RuntimeError(f"{tag}: machine kept entering standby; timings unusable")


def run_once(spark, cfg: Config, frac, partitions, stages, tag):
    sub = replace(cfg, out_dir=cfg.work_dir / "scalability" / tag, sample_frac=frac,
                  shuffle_partitions=partitions, extra={**cfg.extra, "no_cv": True})
    shutil.rmtree(sub.out_dir, ignore_errors=True)
    sub.ensure_dirs()
    spark.conf.set("spark.sql.shuffle.partitions", str(partitions))
    spark.catalog.clearCache()
    times = {}
    for s in stages:
        t0 = time.time()
        importlib.import_module(f"src.{s}").run(spark, sub)
        times[s] = round(time.time() - t0, 2)
    pats = read_parquet(spark, sub.clean_dir / "PATIENTS").count()
    adms = read_parquet(spark, sub.clean_dir / "ADMISSIONS").count()
    labs = read_parquet(spark, sub.clean_dir / "LABEVENTS").count()
    shutil.rmtree(sub.out_dir, ignore_errors=True)
    return times, {"patients": pats, "admissions": adms, "lab_rows": labs}


def run(spark: SparkSession, cfg: Config):
    fracs = cfg.extra.get("scale_fracs", [0.1, 0.25, 0.5, 1.0])
    parts = cfg.extra.get("scale_partitions", [4, 8, 16, 64, 200])
    rows = []
    # warm-up (JVM JIT, OS file cache) so the first timed run is not penalised; result discarded
    print("\n### scalability warm-up run (discarded)")
    run_once(spark, cfg, min(fracs), cfg.shuffle_partitions, ["ingest", "integrate"], "warmup")
    print(f"\n### scalability A: data size {fracs} at {cfg.shuffle_partitions} shuffle partitions")
    for f in fracs:
        times, size, reruns = run_timed(spark, cfg, f, cfg.shuffle_partitions, SIZE_STAGES, f"size_{f}")
        for s, t in times.items():
            rows.append({"experiment": "data_size", "fraction": f, "shuffle_partitions": cfg.shuffle_partitions,
                         **size, "stage": s, "seconds": t, "standby_reruns": reruns})
        print(f"### size {f}: {size} {times} total {sum(times.values()):.1f}s")
    print(f"\n### scalability B: shuffle partitions {parts} at 100% data")
    for p in parts:
        times, size, reruns = run_timed(spark, cfg, 1.0, p, PARTITION_STAGES, f"parts_{p}")
        for s, t in times.items():
            rows.append({"experiment": "shuffle_partitions", "fraction": 1.0, "shuffle_partitions": p,
                         **size, "stage": s, "seconds": t, "standby_reruns": reruns})
        print(f"### partitions {p}: {times} total {sum(times.values()):.1f}s")
    spark.conf.set("spark.sql.shuffle.partitions", str(cfg.shuffle_partitions))

    path = cfg.metrics_dir / "scalability_results.csv"
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    save_json({"rows": rows, "driver_memory": cfg.driver_memory, "master": cfg.master,
               "default_shuffle_partitions": cfg.shuffle_partitions}, cfg.metrics_dir / "scalability_results.json")
    plot(rows, cfg)


def plot(rows, cfg: Config):
    from .viz import SERIES, TEXT2, bar_kwargs, plt, save
    s = cfg.out_dir.name
    size = [r for r in rows if r["experiment"] == "data_size"]
    fracs = sorted({r["fraction"] for r in size})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    ax = axes[0]
    for i, st in enumerate(SIZE_STAGES):
        ax.plot([r["lab_rows"] / 1e6 for f in fracs for r in size if r["fraction"] == f and r["stage"] == st],
                [r["seconds"] for f in fracs for r in size if r["fraction"] == f and r["stage"] == st],
                color=SERIES[i], marker="o", markersize=5, label=st)
    ax.set(xlabel="LABEVENTS rows (millions)", ylabel="seconds", title=f"Stage time vs data size ({s})")
    ax.legend()
    ax = axes[1]
    tot = {f: sum(r["seconds"] for r in size if r["fraction"] == f) for f in fracs}
    labs = {f: next(r["lab_rows"] for r in size if r["fraction"] == f) for f in fracs}
    ax.plot([labs[f] / 1e6 for f in fracs], [tot[f] for f in fracs], color=SERIES[0], marker="o", markersize=5,
            label="measured total")
    f0 = fracs[0]
    ax.plot([labs[f] / 1e6 for f in fracs], [tot[f0] * labs[f] / labs[f0] for f in fracs], color=TEXT2,
            linestyle="--", linewidth=1, label=f"linear from {int(f0*100)}%")
    for f in fracs:
        ax.annotate(f"{int(f*100)}%", (labs[f] / 1e6, tot[f]), textcoords="offset points", xytext=(4, -12),
                    fontsize=8, color=TEXT2)
    ax.set(xlabel="LABEVENTS rows (millions)", ylabel="seconds (all stages)", title="Total pipeline time")
    ax.legend()
    save(fig, cfg.figures_dir / "scalability_data_size.png")

    part = [r for r in rows if r["experiment"] == "shuffle_partitions"]
    ps = sorted({r["shuffle_partitions"] for r in part})
    fig, ax = plt.subplots(figsize=(8, 4))
    bottom = [0.0] * len(ps)
    for i, st in enumerate(PARTITION_STAGES):
        vals = [next(r["seconds"] for r in part if r["shuffle_partitions"] == p and r["stage"] == st) for p in ps]
        ax.bar([str(p) for p in ps], vals, bottom=bottom, label=st, **bar_kwargs(SERIES[i]))
        bottom = [b + v for b, v in zip(bottom, vals)]
    for i, b in enumerate(bottom):
        ax.text(i, b + 2, f"{b:.0f}s", ha="center", fontsize=9, color=TEXT2)
    ax.set(xlabel="spark.sql.shuffle.partitions", ylabel="seconds",
           title=f"Ingest -> features time by shuffle partitions, 100% data ({s})")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    save(fig, cfg.figures_dir / "scalability_shuffle_partitions.png")

"""Single entry point for the AI Hospital Intelligence & Patient Journey Platform.

Examples
  python run_pipeline.py --data "C:/path/to/synthetic_mimic" --out outputs/synthetic
  python run_pipeline.py --data "C:/path/to/mimic-demo"     --out outputs/demo
  python run_pipeline.py --data ... --out ... --stage model          # one stage
  python run_pipeline.py --data ... --out ... --stage ingest,integrate
Stages: ingest, integrate, journey, features, model, pathways, resources, disease, simulator, streaming, scalability
('all' runs ingest..streaming; scalability is run separately because it re-runs the pipeline
 several times.)
"""
import argparse
import sys
import time
from pathlib import Path

from src.config import DEFAULT_DRIVER_MEMORY, DEFAULT_SHUFFLE_PARTITIONS, STAGES, Config
from src.common import get_spark, save_json, stage_times

DEFAULT_STAGES = [s for s in STAGES if s != "scalability"]


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="folder with the MIMIC-III-schema CSV files")
    ap.add_argument("--out", required=True, help="output folder (Parquet, metrics, figures)")
    ap.add_argument("--stage", default="all", help="'all' or comma-separated stage names")
    ap.add_argument("--driver-memory", default=DEFAULT_DRIVER_MEMORY)
    ap.add_argument("--shuffle-partitions", type=int, default=DEFAULT_SHUFFLE_PARTITIONS)
    ap.add_argument("--master", default="local[*]")
    ap.add_argument("--include-chartevents", action="store_true",
                    help="also ingest CHARTEVENTS (off by default; very large in full MIMIC-III)")
    ap.add_argument("--sample-frac", type=float, default=1.0, help="fraction of patients to use")
    ap.add_argument("--stream-max-rows", type=int, default=2_000_000,
                    help="max LABEVENTS rows replayed by the streaming job")
    ap.add_argument("--scale-fracs", default="0.1,0.25,0.5,1.0")
    ap.add_argument("--scale-partitions", default="4,8,16,64,200")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--date-window", default="2000-01-01,2016-12-31",
                    help="start,end: every patient timeline is placed inside this window (whole-patient shifts); 'off' to disable")
    return ap.parse_args(argv)


def build_config(a) -> Config:
    data = Path(a.data).expanduser().resolve()
    if not data.is_dir():
        sys.exit(f"ERROR: data folder not found: {data}")
    return Config(data_dir=data, out_dir=Path(a.out).expanduser().resolve(),
                  driver_memory=a.driver_memory, shuffle_partitions=a.shuffle_partitions,
                  master=a.master, include_chartevents=a.include_chartevents,
                  sample_frac=a.sample_frac, seed=a.seed,
                  extra={"date_window": None if a.date_window == "off" else tuple(a.date_window.split(",")),
                         "stream_max_rows": a.stream_max_rows,
                         "scale_fracs": [float(x) for x in a.scale_fracs.split(",")],
                         "scale_partitions": [int(x) for x in a.scale_partitions.split(",")]})


def keep_awake(on: bool):
    """Windows only: ask the OS not to sleep, and not to turn the display off (which triggers
    Modern Standby and suspends Spark), while this process runs. Released on exit.
    Closing the laptop lid still suspends the machine."""
    if sys.platform != "win32":
        return
    import ctypes
    ES_CONTINUOUS, ES_SYSTEM_REQUIRED, ES_DISPLAY_REQUIRED = 0x80000000, 0x00000001, 0x00000002
    flags = ES_CONTINUOUS | ((ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED) if on else 0)
    ctypes.windll.kernel32.SetThreadExecutionState(flags)


def run_stages(spark, cfg: Config, stages):
    import importlib
    timings = {}
    for s in stages:
        t0 = time.time()
        importlib.import_module(f"src.{s}").run(spark, cfg)
        timings[s] = round(time.time() - t0, 2)
        print(f"\n##### stage '{s}' finished in {timings[s]:.1f}s\n", flush=True)
    return timings


def main(argv=None):
    a = parse_args(argv)
    cfg = build_config(a)
    stages = DEFAULT_STAGES if a.stage == "all" else [s.strip() for s in a.stage.split(",")]
    bad = [s for s in stages if s not in STAGES]
    if bad:
        sys.exit(f"ERROR: unknown stage(s) {bad}; choose from {STAGES}")
    cfg.ensure_dirs()
    print(f"data={cfg.data_dir}\nout={cfg.out_dir}\nstages={stages}\n"
          f"driver_memory={cfg.driver_memory} shuffle_partitions={cfg.shuffle_partitions} "
          f"sample_frac={cfg.sample_frac}")
    keep_awake(True)   # a laptop going to sleep mid-run would corrupt the stage timings
    spark = get_spark(cfg)
    try:
        timings = run_stages(spark, cfg, stages)
    finally:
        spark.stop()
        keep_awake(False)
    log = cfg.metrics_dir / "run_log.json"
    prev = {}
    if log.exists():
        import json
        prev = json.loads(log.read_text())
    prev.setdefault("runs", []).append({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "stages": timings,
                                        "substeps": stage_times(), "driver_memory": cfg.driver_memory,
                                        "shuffle_partitions": cfg.shuffle_partitions,
                                        "data_dir": str(cfg.data_dir)})
    save_json(prev, log)
    print("\nStage timings (s):", timings)


if __name__ == "__main__":
    main()

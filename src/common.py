"""Shared helpers: Spark session, Parquet I/O, timing, metrics files and output checks."""
import json
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from .config import Config

_STAGE_TIMES = {}


def _find_java_home():
    """Spark 4 needs a full JDK 17 or 21. Preference: PIPELINE_JAVA_HOME, then a JDK 21/17 under
    ~/.jdks, then the existing JAVA_HOME."""
    if os.environ.get("PIPELINE_JAVA_HOME"):
        return os.environ["PIPELINE_JAVA_HOME"]
    jdks = Path.home() / ".jdks"
    if jdks.is_dir():
        for prefix in ("jdk-21", "jdk-17"):
            for d in sorted(jdks.glob(prefix + "*"), reverse=True):
                if (d / "bin" / ("java.exe" if os.name == "nt" else "java")).exists():
                    return str(d)
    return os.environ.get("JAVA_HOME")


def setup_env():
    java_home = _find_java_home()
    if java_home:
        os.environ["JAVA_HOME"] = java_home
        os.environ["PATH"] = str(Path(java_home) / "bin") + os.pathsep + os.environ.get("PATH", "")
    # Spark's Windows launch scripts fail to locate SPARK_HOME when paths contain spaces,
    # so point it at the installed pyspark package explicitly.
    import pyspark
    os.environ.setdefault("SPARK_HOME", str(Path(pyspark.__file__).parent))
    # Spark's Python workers must use the same interpreter as the driver.
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)


LOCALFS_SRC = Path(__file__).resolve().parents[1] / "tools" / "localfs"
LOCALFS_JAR = LOCALFS_SRC / "no-winutils-localfs.jar"
LOCALFS_CLASS = "bda.localfs.NoWinutilsLocalFileSystem"


def windows_localfs_jar():
    """On Windows without HADOOP_HOME/winutils, build (once) a tiny Hadoop local file system that
    avoids winutils.exe (see tools/localfs/NoWinutilsLocalFileSystem.java). Returns the jar path
    or None when not needed."""
    if os.name != "nt" or os.environ.get("HADOOP_HOME"):
        return None
    if LOCALFS_JAR.exists():
        return LOCALFS_JAR
    import glob
    import subprocess
    import pyspark
    java_home = Path(os.environ["JAVA_HOME"])
    api = glob.glob(str(Path(pyspark.__file__).parent / "jars" / "hadoop-client-api-*.jar"))
    if not api:
        raise RuntimeError("hadoop-client-api jar not found in pyspark/jars")
    build = LOCALFS_SRC / "build"
    build.mkdir(exist_ok=True)
    subprocess.run([str(java_home / "bin" / "javac.exe"), "-cp", api[0], "-d", str(build),
                    str(LOCALFS_SRC / "NoWinutilsLocalFileSystem.java")], check=True)
    subprocess.run([str(java_home / "bin" / "jar.exe"), "cf", str(LOCALFS_JAR), "-C", str(build), "."],
                   check=True)
    return LOCALFS_JAR


def get_spark(cfg: Config, app_name: str = "hospital-intelligence") -> SparkSession:
    setup_env()
    jar = windows_localfs_jar()
    local_tmp = cfg.work_dir / "spark_local"
    local_tmp.mkdir(parents=True, exist_ok=True)
    builder = (SparkSession.builder.appName(app_name)
               .master(cfg.master)
               .config("spark.driver.memory", cfg.driver_memory)
               .config("spark.sql.shuffle.partitions", str(cfg.shuffle_partitions))
               .config("spark.sql.adaptive.enabled", "true")
               # MIMIC dates are shifted into 2100-2200 and DOBs of >89s into the 1800s; keep the
               # session timezone fixed so derived durations never depend on the machine's DST rules.
               .config("spark.sql.session.timeZone", "UTC")
               # Non-ANSI mode: malformed numbers/dates become NULL (then handled as missing)
               # instead of failing the whole job.
               .config("spark.sql.ansi.enabled", "false")
               .config("spark.local.dir", str(local_tmp))
               .config("spark.ui.showConsoleProgress", "false")
               .config("spark.sql.parquet.compression.codec", "snappy"))
    if jar is not None:
        builder = (builder.config("spark.driver.extraClassPath", str(jar))
                   .config("spark.executor.extraClassPath", str(jar))
                   .config("spark.hadoop.fs.file.impl", LOCALFS_CLASS)
                   .config("spark.hadoop.fs.file.impl.disable.cache", "true")
                   # streaming checkpoints: use the FileSystem API (goes through fs.file.impl)
                   .config("spark.sql.streaming.checkpointFileManagerClass",
                           "org.apache.spark.sql.execution.streaming.checkpointing.FileSystemBasedCheckpointFileManager"))
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    spark.conf.set("spark.sql.shuffle.partitions", str(cfg.shuffle_partitions))
    return spark


def pq(path: Path) -> str:
    return str(path).replace("\\", "/")


def clear_dir(path: Path):
    """Delete an output folder before Spark rewrites it.

    Spark's 'overwrite' mode did not remove the old part files on this Windows/OneDrive setup, so
    every re-run appended a second copy of each table (the demo run held every row twice).
    Removing the folder ourselves guarantees the new Parquet is the only content."""
    import shutil
    import time as _t
    p = Path(path)
    for attempt in range(5):
        if not p.exists():
            return
        try:
            shutil.rmtree(p)
            return
        except OSError:
            _t.sleep(1.0 + attempt)
    if p.exists():
        raise RuntimeError(f"could not clear {p}; close programs that hold files in it and re-run")


def write_parquet(df: DataFrame, path: Path, partitions: int = None, sort_cols=None):
    if partitions:
        df = df.repartition(partitions) if not sort_cols else df.repartitionByRange(partitions, *sort_cols)
    if sort_cols:
        df = df.sortWithinPartitions(*sort_cols)
    clear_dir(path)
    df.write.mode("overwrite").parquet(pq(path))


def read_parquet(spark: SparkSession, path: Path) -> DataFrame:
    return spark.read.parquet(pq(path))


@contextmanager
def timed(name: str):
    t0 = time.time()
    print(f"\n=== {name} ...", flush=True)
    yield
    dt = time.time() - t0
    _STAGE_TIMES[name] = round(dt, 2)
    print(f"=== {name} done in {dt:.1f}s", flush=True)


def stage_times():
    return dict(_STAGE_TIMES)


def save_json(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str))


def load_json(path: Path):
    return json.loads(Path(path).read_text())


# ----------------------------------------------------------------------------- verification
class CheckFailed(AssertionError):
    pass


def check(cond: bool, msg: str, results: list):
    results.append({"check": msg, "ok": bool(cond)})
    print(f"  [{'OK' if cond else 'FAIL'}] {msg}", flush=True)
    if not cond:
        raise CheckFailed(msg)


def assert_unique(df: DataFrame, keys, name: str, results: list):
    n = df.count()
    k = df.select(*keys).distinct().count()
    check(n == k, f"{name}: key {keys} unique ({n:,} rows, {k:,} distinct keys)", results)
    return n


def null_rates(df: DataFrame) -> dict:
    n = df.count()
    if n == 0:
        return {}
    row = df.select([F.sum(F.col(c).isNull().cast("int")).alias(c) for c in df.columns]).first()
    return {c: round(row[c] / n, 4) for c in df.columns}

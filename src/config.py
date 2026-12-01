"""Paths and Spark settings for the pipeline.

Everything data-dependent is passed in (data folder, output folder), so the same code runs on
the MIMIC-III demo, the synthetic dataset and the full MIMIC-III without changes.
Defaults can be overridden by command-line flags in run_pipeline.py or by environment variables.
"""
import os
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Spark settings sized for the development machine (8 cores, 16 GB RAM, ~3 GB usually free).
# Override with --driver-memory / --shuffle-partitions or SPARK_DRIVER_MEMORY / SPARK_SHUFFLE_PARTITIONS.
DEFAULT_DRIVER_MEMORY = os.environ.get("SPARK_DRIVER_MEMORY", "4g")
DEFAULT_SHUFFLE_PARTITIONS = int(os.environ.get("SPARK_SHUFFLE_PARTITIONS", "16"))
DEFAULT_MASTER = os.environ.get("SPARK_MASTER", "local[*]")

# Tables the pipeline uses. CHARTEVENTS is optional and off by default (see README).
CORE_TABLES = ["PATIENTS", "ADMISSIONS", "ICUSTAYS", "TRANSFERS", "DIAGNOSES_ICD",
               "PROCEDURES_ICD", "LABEVENTS", "PRESCRIPTIONS"]
DICT_TABLES = ["D_ICD_DIAGNOSES", "D_ICD_PROCEDURES", "D_LABITEMS"]

STAGES = ["ingest", "integrate", "journey", "features", "model", "pathways", "resources",
          "disease", "simulator", "streaming", "scalability"]


@dataclass
class Config:
    data_dir: Path
    out_dir: Path
    driver_memory: str = DEFAULT_DRIVER_MEMORY
    shuffle_partitions: int = DEFAULT_SHUFFLE_PARTITIONS
    master: str = DEFAULT_MASTER
    include_chartevents: bool = False
    sample_frac: float = 1.0          # fraction of patients to keep (scalability runs)
    seed: int = 42
    extra: dict = field(default_factory=dict)

    # ---- output locations (all derived from out_dir)
    @property
    def clean_dir(self) -> Path:
        return self.out_dir / "parquet" / "clean"

    @property
    def integrated_dir(self) -> Path:
        return self.out_dir / "parquet" / "integrated"

    @property
    def journey_dir(self) -> Path:
        return self.out_dir / "parquet" / "journey"

    @property
    def features_dir(self) -> Path:
        return self.out_dir / "parquet" / "features"

    @property
    def model_dir(self) -> Path:
        return self.out_dir / "parquet" / "model"

    @property
    def analytics_dir(self) -> Path:
        return self.out_dir / "parquet" / "analytics"

    @property
    def disease_dir(self) -> Path:
        return self.out_dir / "parquet" / "disease"

    @property
    def metrics_dir(self) -> Path:
        return self.out_dir / "metrics"

    @property
    def figures_dir(self) -> Path:
        return self.out_dir / "figures"

    @property
    def work_dir(self) -> Path:
        return self.out_dir / "_work"

    def ensure_dirs(self):
        for d in (self.clean_dir, self.integrated_dir, self.journey_dir, self.features_dir,
                  self.model_dir, self.analytics_dir, self.disease_dir, self.metrics_dir, self.figures_dir, self.work_dir):
            d.mkdir(parents=True, exist_ok=True)

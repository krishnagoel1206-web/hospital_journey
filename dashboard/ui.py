"""Shared data-access and chart helpers for the dashboard pages."""
import argparse
import json
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import pyarrow.dataset as ds
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
EVENT_COLORS = {"ADMISSION": SERIES[0], "TRANSFER": SERIES[1], "ICU_IN": SERIES[2], "ICU_OUT": SERIES[2],
                "LAB": SERIES[3], "MEDICATION": SERIES[4], "PROCEDURE": SERIES[5], "DIAGNOSIS": SERIES[6],
                "DISCHARGE": SERIES[7], "NEXT_ADMISSION": "#666666"}
MODEL_COLORS = {"LogisticRegression": SERIES[0], "DecisionTree": SERIES[1], "RandomForest": SERIES[2], "GBT": SERIES[3]}



# ----------------------------------------------------------------------------- data access
def cli_out():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    a, _ = ap.parse_known_args(sys.argv[1:])
    return a.out


def runs():
    base = ROOT / "outputs"
    return sorted(p.name for p in base.iterdir() if (p / "parquet").is_dir()) if base.is_dir() else []


def naive(df):
    """Drop the UTC marker from timestamps so tables and charts show the recorded clock time."""
    for c in df.columns:
        if isinstance(df[c].dtype, pd.DatetimeTZDtype):
            df[c] = df[c].dt.tz_localize(None)
    return df


@st.cache_data(show_spinner=False)
def read_pq(path: str, columns=None):
    p = Path(path)
    if not p.exists():
        return pd.DataFrame()
    return naive(ds.dataset(str(p), format="parquet").to_table(columns=columns).to_pandas())


@st.cache_data(show_spinner=False)
def read_filtered(path: str, col: str, value, columns=None):
    """Rows of a Parquet dataset where col == value (filter pushed down to the files)."""
    p = Path(path)
    if not p.exists():
        return pd.DataFrame()
    d = ds.dataset(str(p), format="parquet")
    return naive(d.to_table(filter=ds.field(col) == value, columns=columns).to_pandas())


@st.cache_data(show_spinner=False)
def read_json(path: str):
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else {}


@st.cache_data(show_spinner=False)
def journey_for(path: str, hadm: int):
    d = ds.dataset(path, format="parquet")
    return naive(d.to_table(filter=ds.field("HADM_ID") == hadm).to_pandas()).sort_values("EVENT_SEQ")


def csv(out: Path, name):
    p = out / "metrics" / f"{name}.csv"
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


def is_synthetic(out: Path):
    log = read_json(str(out / "metrics" / "run_log.json"))
    for r in reversed(log.get("runs", [])):
        man = Path(r.get("data_dir", "")) / "MANIFEST.json"
        if man.exists():
            return bool(json.loads(man.read_text()).get("synthetic"))
    return "synthetic" in out.name.lower()


def kpi_row(items):
    cols = st.columns(len(items))
    for c, (label, value) in zip(cols, items):
        c.metric(label, value)


def bar(df, x, y, title, color=SERIES[0], sort="-x", tooltip=None, height=None):
    ch = alt.Chart(df).mark_bar(color=color, cornerRadiusEnd=4).encode(
        x=alt.X(x) if isinstance(x, str) else x, y=alt.Y(y, sort=sort, title=None), tooltip=tooltip or list(df.columns))
    return ch.properties(title=title, height=height or max(160, 24 * len(df)))

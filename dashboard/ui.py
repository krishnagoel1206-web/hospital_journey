"""Data-access and chart helpers shared by the dashboard pages (design system lives in theme.py)."""
import argparse
import json
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import pyarrow.dataset as ds
import streamlit as st

from theme import *  # noqa: F401,F403  (palette, navigation and page components)
from theme import COLORS, SERIES

ROOT = Path(__file__).resolve().parents[1]


def cohort_name(run: str, generated: bool) -> str:
    """User-facing cohort name; the run folder name is never shown."""
    if "demo" in run.lower():
        return "MIMIC-III Demo Cohort"
    return "MIMIC-III-schema Cohort"


def cohort_provenance(out: Path) -> str:
    """Plain statement of where the records come from (Data basis popover and Data & Methods)."""
    if "demo" in out.name.lower():
        return ("The 100 de-identified patients (129 admissions) of the public MIMIC-III Clinical Database Demo. "
                "These are real historical records. MIMIC-III shifts each patient's dates into 2100-2200 to protect privacy; in this application "
                "each patient's whole timeline is moved into 2000-2016 (every interval between events is unchanged), so calendar dates are not real.")
    if is_synthetic(out):
        return ("An expanded cohort in the MIMIC-III schema. The 100-patient MIMIC-III demo was used as a template by a statistical "
                "generator (tools/synth_mimic.py) to create 15,000 patients: patients, admissions, ICU stays and transfers are simulated, "
                "while lab, medication, diagnosis and procedure rows are re-sampled from real demo rows. Calendar dates fall in "
                "2000-2016. Because diagnoses, labs and outcomes are linked through one simulated severity score rather than "
                "through biology, relationships between them show how the platform works and are NOT clinical evidence.")
    return "Source provenance is not declared in the run metadata. Verify the source before interpreting results."


def render_sidebar_footer(run: str, generated: bool, n_adm: int):
    st.sidebar.markdown(
        f'<div class="side-foot"><b>{cohort_name(run, generated)}</b><br>{n_adm:,} admissions<br>'
        'Research use only, not medical advice.</div>', unsafe_allow_html=True)


def data_basis(out: Path, run: str, generated: bool):
    """No visible panel: provenance is documented in the README and the hidden Data & Methods page."""
    return None


# ----------------------------------------------------------------------------- data access
def cli_out():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    a, _ = ap.parse_known_args(sys.argv[1:])
    return a.out


def runs():
    base = ROOT / "outputs"
    return sorted(p.name for p in base.iterdir() if (p / "parquet").is_dir() and not p.name.startswith("_")) if base.is_dir() else []


def naive(df):
    """Drop the UTC marker from timestamps so tables and charts show the recorded clock time."""
    import decimal
    for c in df.columns:
        if isinstance(df[c].dtype, pd.DatetimeTZDtype):
            df[c] = df[c].dt.tz_localize(None)
        elif df[c].dtype == object:                       # Spark DECIMAL columns arrive as Python Decimal objects
            v = df[c].dropna()
            if len(v) and isinstance(v.iloc[0], decimal.Decimal):
                df[c] = df[c].astype(float)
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


LOS_HISTOGRAM_NOTE = (
    "Hospital bars count admissions; ICU bars count ICU stays. Whole-day bins run from 0 (under 1 day) through 29; "
    "the 30+ bin combines all stays of 30 days or longer. No stays are dropped, and this histogram grouping does not "
    "cap medians or percentiles elsewhere."
)
LOS_BY_ADMISSION_TYPE_NOTE = (
    "Hospital LOS summaries use uncapped admission-level days. P25, median, P75, and P95 are percentiles. "
    "Mean ICU days per admission is total recorded ICU time per admission, including zero when no ICU stay was recorded."
)


def los_histogram_chart(data, kind, height=250):
    count_labels = {"hospital": "admissions", "icu": "ICU stays"}
    if kind not in count_labels:
        raise ValueError(f"Unknown LOS histogram kind: {kind}")
    values = data[data.KIND == kind].copy()
    if values.empty:
        return None
    values["LOS_BIN"] = values["LOS_DAY_BIN"].astype(int)
    values["LOS_BIN_LABEL"] = values["LOS_BIN"].map(lambda day: "30+" if day == 30 else str(day))
    values["LOS_BIN_RANGE"] = values["LOS_BIN"].map(
        lambda day: "Under 1 day" if day == 0 else
        "30 days or longer" if day == 30 else
        f"{day} to under {day + 1} days")
    bin_order = [str(day) for day in range(30)] + ["30+"]
    return alt.Chart(values).mark_bar(color=SERIES[0], cornerRadiusEnd=4).encode(
        x=alt.X("LOS_BIN_LABEL:O", sort=bin_order,
                axis=alt.Axis(values=["0", "5", "10", "15", "20", "25", "30+"]),
                title="stay duration (whole days)"),
        y=alt.Y("N:Q", title=count_labels[kind]),
        tooltip=[alt.Tooltip("LOS_BIN_RANGE:N", title="stay length"),
                 alt.Tooltip("N:Q", title=count_labels[kind], format=",")],
    ).properties(title=f"{kind.capitalize()} length of stay", height=height)


def label_los_by_admission_type(data):
    return data.rename(columns={
        "ADMISSION_TYPE": "Admission type",
        "N": "Admissions",
        "MEAN_LOS": "Mean hospital LOS (days)",
        "P25": "P25 hospital LOS (days)",
        "MEDIAN": "Median hospital LOS (days)",
        "P75": "P75 hospital LOS (days)",
        "P95": "P95 hospital LOS (days)",
        "MEAN_ICU_DAYS": "Mean ICU days per admission",
    })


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

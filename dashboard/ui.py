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

# Design tokens.  Keep chart colours distinct and high-contrast: the softer surfaces belong
# to the app shell, not to the clinical data itself.
COLORS = {
    "ink": "#25312D",
    "muted": "#68736F",
    "line": "#DED9D0",
    "canvas": "#F5F1EA",
    "surface": "#FFFCF7",
    "sand": "#E8DED0",
    "champagne": "#D8BE9B",
    "sage": "#5A8176",
    "clay": "#B86D53",
    "plum": "#765D76",
    "blue": "#477E9E",
}
SERIES = [COLORS["blue"], COLORS["clay"], COLORS["sage"], "#B38737", COLORS["plum"], "#4A7565", "#7A6BAE", "#B15454"]
EVENT_COLORS = {"ADMISSION": SERIES[0], "TRANSFER": SERIES[1], "ICU_IN": SERIES[2], "ICU_OUT": SERIES[2],
                "LAB": SERIES[3], "MEDICATION": SERIES[4], "PROCEDURE": SERIES[5], "DIAGNOSIS": SERIES[6],
                "DISCHARGE": SERIES[7], "NEXT_ADMISSION": "#666666"}
MODEL_COLORS = {"LogisticRegression": SERIES[0], "DecisionTree": SERIES[1], "RandomForest": SERIES[2], "GBT": SERIES[3]}


def apply_theme():
    """Apply the shared premium-but-readable Streamlit visual system."""
    st.markdown(
        f"""
        <style>
        :root {{
            color-scheme: light;
            --ink: {COLORS['ink']}; --muted: {COLORS['muted']}; --line: {COLORS['line']};
            --canvas: {COLORS['canvas']}; --surface: {COLORS['surface']};
            --champagne: {COLORS['champagne']}; --sage: {COLORS['sage']};
            --focus: {COLORS['blue']}; --clay: {COLORS['clay']};
        }}
        .stApp {{
            color: var(--ink);
            background:
                radial-gradient(ellipse 35rem 24rem at 88% -5%, rgba(216,190,155,.42), transparent 72%),
                radial-gradient(ellipse 28rem 22rem at 5% 22%, rgba(157,185,172,.18), transparent 74%),
                radial-gradient(ellipse 25rem 20rem at 60% 97%, rgba(228,207,183,.18), transparent 75%),
                var(--canvas);
        }}
        [data-testid="stHeader"] {{
            background: rgba(255,252,247,.9); border-bottom: 1px solid rgba(126,111,91,.12);
            backdrop-filter: blur(14px);
        }}
        [data-testid="stHeader"] [data-testid="stToolbar"] {{ background: transparent; }}
        [data-testid="stHeader"] button {{ color: var(--ink); }}
        .block-container {{ max-width: 1500px; padding: 2rem clamp(1.15rem, 3.2vw, 2.7rem) 4.5rem; }}
        [data-testid="stSidebar"] {{
            background: rgba(255,252,247,.83);
            border-right: 1px solid rgba(126,111,91,.16);
            backdrop-filter: blur(18px);
        }}
        [data-testid="stSidebar"] > div:first-child {{ padding-top: 1.35rem; }}
        [data-testid="stSidebar"] .stButton > button {{
            width: 100%; justify-content: flex-start; text-align: left;
            border-radius: 12px; padding: .55rem .8rem;
        }}
        [data-testid="stSidebar"] [data-testid="stBaseButton-secondary"] {{
            background: transparent; border-color: transparent; color: var(--muted);
        }}
        [data-testid="stSidebar"] [data-testid="stBaseButton-secondary"]:hover {{
            background: rgba(90,129,118,.09); border-color: rgba(90,129,118,.12);
            color: var(--ink); box-shadow: none;
        }}
        [data-testid="stSidebar"] [data-testid="stBaseButton-primary"] {{
            background: var(--sage); border-color: var(--sage); color: #fff;
            font-weight: 650; box-shadow: 0 6px 16px rgba(90,129,118,.18);
        }}
        [data-testid="stSidebar"] [data-testid="stBaseButton-primary"] p {{ color: #fff; }}
        :focus-visible {{ outline: 3px solid rgba(71,126,158,.7); outline-offset: 2px; }}
        h1, h2, h3, h4, h5, h6 {{ color: var(--ink); letter-spacing: -.04em; }}
        h1 {{ font-size: clamp(2.15rem, 4vw, 3.35rem); font-weight: 680; margin-bottom: .25rem; }}
        h2 {{ font-size: 1.45rem; font-weight: 620; }}
        h3 {{ font-size: 1.05rem; font-weight: 620; }}
        p, [data-testid="stCaptionContainer"] {{ color: var(--muted); }}
        [data-testid="stMetric"] {{
            background: linear-gradient(140deg, rgba(255,255,255,.72), rgba(255,250,243,.48));
            border: 1px solid rgba(255,255,255,.72); border-radius: 20px; padding: .9rem .5rem;
            box-shadow: 0 12px 32px rgba(83,67,46,.065), inset 0 1px 0 rgba(255,255,255,.5);
            backdrop-filter: blur(12px);
        }}
        [data-testid="stMetricLabel"] {{ color: var(--muted); font-size: .7rem; letter-spacing: .02em; line-height: 1.3; white-space: normal; }}
        [data-testid="stMetricLabel"] [data-testid="stMarkdownContainer"],
        [data-testid="stMetricValue"] [data-testid="stMarkdownContainer"] {{
            width: auto; overflow: visible; text-overflow: clip; white-space: normal !important;
            overflow-wrap: normal; word-break: normal;
        }}
        [data-testid="stMetricLabel"] p, [data-testid="stMetricValue"] p {{ white-space: normal !important; overflow-wrap: normal; word-break: normal; }}
        [data-testid="stMetricValue"] {{ color: var(--ink); font-size: clamp(1rem, 1.55vw, 1.52rem); white-space: normal; overflow-wrap: normal; }}
        [data-testid="stTabs"] [data-baseweb="tab-list"] {{ gap: .45rem; border-bottom: 1px solid var(--line); }}
        [data-testid="stTabs"] [data-baseweb="tab"] {{
            height: 2.6rem; padding: 0 .75rem; color: var(--muted); font-weight: 550;
        }}
        [data-testid="stTabs"] [aria-selected="true"] {{
            color: var(--ink); border-bottom-color: var(--sage);
        }}
        [data-testid="stDataFrame"] {{ border: 1px solid rgba(129,112,92,.16); border-radius: 14px; overflow: hidden; }}
        [data-baseweb="select"] > div, [data-baseweb="input"] > div {{
            background: rgba(255,252,247,.86); border-color: rgba(129,112,92,.25);
        }}
        .stButton > button {{
            border-radius: 999px; border: 1px solid rgba(90,129,118,.3); color: var(--ink);
            background: rgba(255,252,247,.82); padding: .42rem 1rem; transition: all .18s ease;
        }}
        .stButton > button:hover {{ background: var(--sage); border-color: var(--sage); color: #fff; box-shadow: 0 8px 20px rgba(90,129,118,.22); }}
        .hi-eyebrow {{ color: var(--sage); font-size: .73rem; font-weight: 750; letter-spacing: .13em; text-transform: uppercase; }}
        .hi-hero {{
            position: relative; overflow: hidden; isolation: isolate; padding: 1.75rem 1.9rem; margin: 0 0 1.7rem;
            border: 1px solid rgba(255,255,255,.75); border-radius: 30px;
            background: linear-gradient(125deg, rgba(255,253,249,.84), rgba(239,228,213,.56));
            box-shadow: 0 18px 52px rgba(84,65,43,.09), inset 0 1px 0 rgba(255,255,255,.65); backdrop-filter: blur(16px);
        }}
        .hi-hero::before {{ content:""; position:absolute; z-index:-1; width:15rem; height:15rem; border-radius:48% 52% 61% 39% / 43% 43% 57% 57%; right:-4.5rem; top:-8rem; background:rgba(213,184,150,.25); filter:blur(2px); transform:rotate(20deg); }}
        .hi-hero::after {{ content:""; position:absolute; z-index:-1; width:8rem; height:8rem; border-radius:63% 37% 50% 50% / 48% 58% 42% 52%; left:45%; bottom:-5.5rem; background:rgba(137,172,158,.14); transform:rotate(-18deg); }}
        .hi-hero h1 {{ margin: .18rem 0 .45rem; }}
        .hi-hero p {{ max-width: 50rem; margin: 0; font-size: 1rem; line-height: 1.55; }}
        .hi-hero-topline {{ display:flex; align-items:center; justify-content:space-between; gap:1rem; margin-bottom:.45rem; }}
        .hi-cohort-badge {{ display:inline-flex; align-items:center; gap:.45rem; border:1px solid rgba(90,129,118,.2); border-radius:999px; padding:.32rem .68rem; background:rgba(255,252,247,.7); color:var(--ink); font-size:.75rem; font-weight:650; white-space:nowrap; }}
        .hi-cohort-badge::before {{ content:""; width:.42rem; height:.42rem; border-radius:50%; background:var(--sage); }}
        .hi-brand {{ display:flex; align-items:center; gap:.65rem; font-weight:720; color:var(--ink); font-size:1.03rem; margin:0 0 1.25rem; }}
        .hi-mark {{ display:inline-flex; width:2rem; height:2rem; align-items:center; justify-content:center; border-radius:10px; background:linear-gradient(135deg, #6D968A, #C9A776); color:#fff; box-shadow:0 6px 16px rgba(90,129,118,.2); }}
        .hi-patient-group {{ margin:.6rem 0 1.35rem; padding:.8rem .85rem; border-radius:14px; background:rgba(235,226,213,.6); color:var(--muted); font-size:.78rem; line-height:1.45; }}
        .hi-nav-group {{ margin:.85rem 0 .28rem; color:var(--muted); font-size:.68rem; font-weight:750; letter-spacing:.1em; text-transform:uppercase; }}
        [data-testid="stVerticalBlockBorderWrapper"] {{
            height: 100%; border: 1px solid rgba(255,255,255,.75); border-radius: 22px;
            background: linear-gradient(145deg, rgba(255,253,249,.72), rgba(238,226,210,.38));
            box-shadow: 0 12px 30px rgba(83,67,46,.055), inset 0 1px 0 rgba(255,255,255,.55); backdrop-filter: blur(12px);
        }}
        [data-testid="stVerticalBlockBorderWrapper"] > div {{ padding: .25rem .15rem; }}
        @media (max-width: 760px) {{
            .block-container {{ padding: 1.2rem 1rem 3rem; }}
            .hi-hero {{ border-radius: 23px; padding: 1.3rem 1.2rem; }}
            .hi-hero-topline {{ align-items:flex-start; flex-direction:column; gap:.5rem; }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def cohort_name(run: str, generated: bool) -> str:
    """Return a user-facing patient-group name without changing the underlying run identifier."""
    if generated:
        return "Hospital Patients Record"
    if "demo" in run.lower() or "mimic" in run.lower():
        return "MIMIC-III Demo Patient Group"
    return "Selected Patient Group"


def render_sidebar_brand():
    """Render the shared sidebar identity before navigation controls."""
    st.sidebar.markdown('<div class="hi-brand"><span class="hi-mark">✦</span>Hospital Intelligence</div>', unsafe_allow_html=True)
    st.sidebar.caption("Explore patient records, journeys, and hospital operations.")


NAV_GROUPS = [
    ("Overview", [("Hospital Overview", ":material/dashboard:", "Patient-group signals and key measures.")]),
    ("Patient care", [
        ("Patient Journey", ":material/timeline:", "Follow one admission through recorded events."),
        ("Disease Intelligence", ":material/biotech:", "Explore diagnoses, records, and outcomes."),
    ]),
    ("Clinical analysis", [
        ("Clinical Pathways", ":material/account_tree:", "Explore recorded care sequences."),
        ("Treatment Patterns", ":material/medication:", "Compare observed treatment patterns."),
        ("Outcomes & Models", ":material/monitor_heart:", "Review outcome models and evaluation."),
    ]),
    ("Operations & methods", [
        ("Operations & Resources", ":material/monitoring:", "Explore stays, occupancy, and resource use."),
        ("Methods & Reliability", ":material/fact_check:", "Review provenance, validation, and limitations."),
    ]),
]


def _set_active_workspace(page: str):
    st.session_state["view"] = page


def render_navigation(pages: list[str]) -> str:
    """Render grouped app navigation and return the active workspace."""
    if not pages:
        raise ValueError("Navigation requires at least one page.")
    if st.session_state.get("view") not in pages:
        st.session_state["view"] = pages[0]

    st.sidebar.markdown("#### Explore")
    for group, items in NAV_GROUPS:
        available = [(page, icon, help_text) for page, icon, help_text in items if page in pages]
        if not available:
            continue
        st.sidebar.markdown(f'<div class="hi-nav-group">{group}</div>', unsafe_allow_html=True)
        for page, icon, help_text in available:
            st.sidebar.button(
                page,
                key=f"workspace_{page}",
                icon=icon,
                help=help_text,
                type="primary" if st.session_state["view"] == page else "secondary",
                on_click=_set_active_workspace,
                args=(page,),
                width="stretch",
            )
    return st.session_state["view"]


def render_cohort_context(run: str, generated: bool):
    """Identify the selected patient group without exposing an internal run identifier."""
    label = cohort_name(run, generated)
    if generated:
        source = "Generated demonstration data"
    elif "demo" in run.lower() or "mimic" in run.lower():
        source = "De-identified MIMIC-III Demo research data"
    else:
        source = "See Methods & Reliability for source details"
    st.sidebar.markdown(f'<div class="hi-patient-group"><strong>{label}</strong><br>Data source: {source}</div>', unsafe_allow_html=True)


def render_shell(view: str, run: str, generated: bool):
    """Render page-level product framing and active patient-group context."""
    label = cohort_name(run, generated)
    page_copy = {
        "Hospital Overview": ("Hospital overview", "A focused starting point for the selected patient records, their clinical activity, and operational signals."),
        "Patient Journey": ("Patient journey", "Follow one admission through care events, observations, and recorded outcomes."),
        "Disease Intelligence": ("Clinical intelligence", "Explore diagnosis-centred patterns across recorded admissions."),
        "Outcomes & Models": ("Outcomes & models", "Understand recorded outcomes, model scope, and evaluation evidence without mistaking estimates for care advice."),
        "Clinical Pathways": ("Clinical pathways", "See how recorded care steps connect from admission through disposition."),
        "Operations & Resources": ("Operations & resources", "Interpret recorded ICU utilization, stay patterns, transfer flows, and medication-demand indicators."),
        "Treatment Patterns": ("Treatment patterns", "Compare observed medication and procedure patterns with appropriate caution."),
        "Methods & Reliability": ("Methods & reliability", "Review pipeline validation, scalability measurements, streaming replay, and data-use limitations."),
    }
    title, description = page_copy[view]
    st.markdown(
        f'<header class="hi-hero" aria-label="Page introduction">'
        f'<div class="hi-hero-topline"><span class="hi-eyebrow">HOSPITAL INTELLIGENCE</span>'
        f'<span class="hi-cohort-badge">{label}</span></div>'
        f'<h1>{title}</h1><p>{description}</p></header>',
        unsafe_allow_html=True,
    )


def cohort_provenance(out: Path) -> str:
    """Describe the selected output's source without presenting generated records as real."""
    if is_synthetic(out):
        return ("Generated demonstration records created using the MIMIC-III demo as a template. "
                "They are not actual MIMIC-III patient records and are not clinical findings.")
    if "demo" in out.name.lower() or "mimic" in out.name.lower():
        return ("De-identified MIMIC-III Demo research records with shifted dates. "
                "These historical data are for research and education, not clinical decision-making.")
    return ("Source provenance is not declared in the available run metadata. "
            "Verify the source before interpreting results.")


def render_provenance_note(generated: bool):
    """Keep a brief research-data note visible; full provenance lives in Methods & Reliability."""
    if not generated:
        st.caption("Research data are for exploration, not clinical decision-making. See Methods & Reliability for provenance.")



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

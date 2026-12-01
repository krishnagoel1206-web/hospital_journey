"""Design system: palette, stylesheet, sidebar navigation and reusable page components."""
from pathlib import Path

import pandas as pd
import streamlit as st

# ----------------------------------------------------------------------------- design tokens
# Warm ivory / sand surfaces with frosted-glass panels.  Data colours stay saturated enough to read on the ivory
# background, and status colours keep one meaning everywhere (green = within range, amber = abnormal, red = adverse).
COLORS = {
    "ink": "#2A2521", "muted": "#7B6F63", "line": "#E6DCCD", "canvas": "#F6F0E6", "surface": "#FFFCF7",
    "navy": "#2A2521", "navy2": "#3A332D",
    "teal": "#4A7C76", "teal_dark": "#365F5A", "teal_soft": "#E4EEEA",
    "bronze": "#B07A55", "bronze_dark": "#8F5E3E", "bronze_soft": "#F3E3D3",
    "blue": "#587C9C", "green": "#5E8C6A", "amber": "#C98A2E", "red": "#B5524A", "violet": "#85698F", "slate": "#8A8176",
    # legacy keys used by older pages
    "sand": "#EFE6D8", "champagne": "#C9B9A4", "sage": "#4A7C76", "clay": "#B5524A", "plum": "#85698F",
}
SERIES = [COLORS["teal"], COLORS["bronze"], COLORS["blue"], COLORS["violet"], COLORS["amber"], COLORS["green"],
          COLORS["slate"], COLORS["red"]]
STATUS = {"normal": COLORS["green"], "abnormal": COLORS["amber"], "critical": COLORS["red"], "none": COLORS["slate"]}
EVENT_COLORS = {"ADMISSION": COLORS["blue"], "TRANSFER": COLORS["slate"], "ICU_IN": COLORS["red"], "ICU_OUT": COLORS["red"],
                "LAB": COLORS["amber"], "MEDICATION": COLORS["violet"], "PROCEDURE": COLORS["green"],
                "DIAGNOSIS": COLORS["teal"], "DISCHARGE": COLORS["ink"], "NEXT_ADMISSION": "#B8AEA1"}
MODEL_COLORS = {"LogisticRegression": SERIES[0], "DecisionTree": SERIES[1], "RandomForest": SERIES[2], "GBT": SERIES[3]}


def apply_theme():
    """One stylesheet for the whole application (desktop, laptop, tablet and phone widths)."""
    css = """
        :root { color-scheme: light; --ink:@ink; --muted:@muted; --line:@line; --canvas:@canvas; --surface:@surface;
                --teal:@teal; --teal-dark:@teal_dark; --teal-soft:@teal_soft; --bronze:@bronze; --bronze-dark:@bronze_dark; --bronze-soft:@bronze_soft;
                --green:@green; --amber:@amber; --red:@red; --glass:rgba(255,252,247,.72); --glass-line:rgba(255,255,255,.75);
                --shadow:0 10px 34px rgba(110,80,50,.09); --radius:18px; }
        html, body, .stApp { font-family: Inter, "Segoe UI", Roboto, system-ui, -apple-system, sans-serif; }
        .stApp { color: var(--ink);
            background: radial-gradient(ellipse 46rem 30rem at 92% -6%, rgba(232,196,160,.50), transparent 70%),
                        radial-gradient(ellipse 38rem 28rem at -4% 38%, rgba(214,203,184,.45), transparent 72%),
                        radial-gradient(ellipse 30rem 24rem at 70% 100%, rgba(236,214,192,.40), transparent 74%), var(--canvas); }
        [data-testid="stHeader"] { background: transparent; }
        .block-container { max-width: 1280px; padding: 1.8rem clamp(1rem, 3vw, 2.6rem) 4.5rem; }
        h1, h2, h3, h4 { color: var(--ink); letter-spacing: -.02em; font-weight: 600; }
        h3 { font-size: 1.1rem; } h4 { font-size: 1rem; }
        p, li, label { color: var(--ink); }
        [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p { color: var(--muted); font-size: .84rem; line-height: 1.55; }
        :focus-visible { outline: 3px solid rgba(176,122,85,.55); outline-offset: 2px; }

        /* sidebar: frosted ivory rail */
        [data-testid="stSidebar"] { background: rgba(255,251,244,.62); backdrop-filter: blur(22px); -webkit-backdrop-filter: blur(22px);
            border-right: 1px solid rgba(255,255,255,.7); box-shadow: 6px 0 30px rgba(110,80,50,.05); }
        [data-testid="stSidebar"] > div:first-child { padding-top: 1.2rem; }
        [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p { color: var(--muted); font-size: .76rem; }
        [data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"], [data-testid="stSidebar"] .stButton > button {
            width: 100%; justify-content: flex-start !important; text-align: left; gap: .7rem; border-radius: 14px; padding: .55rem .85rem;
            background: transparent !important; border: 1px solid transparent !important; color: #5E534A !important; font-weight: 500;
            font-size: .92rem; box-shadow: none !important; min-height: 2.5rem; }
        [data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"]:hover { background: rgba(255,255,255,.7) !important; color: var(--ink) !important; border-color: rgba(255,255,255,.9) !important; }
        [data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] {
            width: 100%; justify-content: flex-start !important; text-align: left; gap: .7rem; padding: .55rem .85rem; min-height: 2.5rem;
            background: linear-gradient(135deg, rgba(255,255,255,.95), rgba(243,227,211,.9)) !important; color: var(--ink) !important; font-weight: 650;
            border: 1px solid rgba(255,255,255,.95) !important; border-radius: 14px; box-shadow: 0 6px 18px rgba(130,90,55,.14) !important; }
        [data-testid="stSidebar"] button p, [data-testid="stSidebar"] button span { color: inherit !important; font-size: .92rem; }
        [data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] span[data-testid="stIconMaterial"] { color: var(--bronze-dark) !important; }
        [data-testid="stSidebar"] button > div { justify-content: flex-start !important; width: 100%; }
        [data-testid="stSidebar"] button [data-testid="stMarkdownContainer"] { text-align: left !important; flex: 1; }
        .nav-group { margin: 1.15rem 0 .35rem .45rem; font-size: .66rem; font-weight: 700; letter-spacing: .14em; text-transform: uppercase; color: #A39484 !important; }
        .brand { display:flex; align-items:center; gap:.75rem; padding:.1rem .35rem 1rem; margin-bottom:.3rem; }
        .brand-mark { width:2.3rem; height:2.3rem; border-radius:14px; background:linear-gradient(145deg,#E9C7A6,#B07A55); display:flex; align-items:center; justify-content:center;
            color:#fff !important; font-weight:700; font-size:1.05rem; flex:none; box-shadow: 0 6px 16px rgba(176,122,85,.35); }
        .brand-name { color:var(--ink) !important; font-weight:650; font-size:1rem; line-height:1.15; letter-spacing:-.01em; }
        .brand-sub { color:var(--muted) !important; font-size:.72rem; }
        .side-foot { margin-top:1.5rem; padding:.75rem .9rem; border-radius:16px; background:rgba(255,255,255,.55); border:1px solid rgba(255,255,255,.8);
            font-size:.76rem; line-height:1.5; color:var(--muted) !important; }
        .side-foot b { color:var(--ink) !important; }

        /* page header, sections, glass cards */
        .page-head { margin:0 0 1.3rem; padding-bottom:1rem; border-bottom:1px solid var(--line); }
        .page-head h1 { font-size: clamp(1.6rem, 2.6vw, 2.1rem); margin:0 0 .3rem; font-weight:600; padding:0; letter-spacing:-.03em; }
        .page-head p { color:#5E534A; margin:0; max-width:48rem; font-size:1rem; line-height:1.55; }
        .page-head .why { margin-top:.35rem; font-size:.85rem; color:var(--muted); }
        .page-head .why b { color:var(--bronze-dark); font-weight:600; }
        .section { margin: 1.7rem 0 .55rem; }
        .section h3 { margin:0; font-size:1.12rem; padding:0; } .section p { margin:.2rem 0 0; color:var(--muted); font-size:.9rem; }
        .kpis { display:grid; grid-template-columns:repeat(auto-fit,minmax(11.5rem,1fr)); gap:.85rem; margin:.5rem 0 .7rem; }
        .kpi { background:var(--glass); backdrop-filter: blur(14px); border:1px solid var(--glass-line); border-radius:var(--radius); padding:.95rem 1.1rem; box-shadow:var(--shadow); position:relative; overflow:hidden; }
        .kpi::before { content:""; position:absolute; left:0; top:.9rem; bottom:.9rem; width:3px; border-radius:3px; background:var(--teal); }
        .kpi.green::before { background:var(--green); } .kpi.amber::before { background:var(--amber); } .kpi.red::before { background:var(--red); }
        .kpi.blue::before { background:@blue; } .kpi.slate::before { background:@slate; }
        .kpi .l { font-size:.7rem; font-weight:650; color:var(--muted); text-transform:uppercase; letter-spacing:.07em; }
        .kpi .v { font-size:1.6rem; font-weight:600; color:var(--ink); line-height:1.3; letter-spacing:-.02em; }
        .kpi .s { font-size:.78rem; color:var(--muted); line-height:1.4; }
        .callout { border-radius:14px; padding:.8rem 1.05rem; font-size:.88rem; line-height:1.55; margin:.55rem 0; border:1px solid var(--glass-line); background:var(--glass); backdrop-filter: blur(10px); }
        .callout.info, .callout.note { background:rgba(255,252,247,.7); } .callout.warn { background:var(--bronze-soft); border-color:#EBD3BC; }
        .callout.good { background:var(--teal-soft); border-color:#CFE0DA; } .callout b { color:var(--ink); }
        .insight { border-left:3px solid var(--bronze); background:rgba(255,252,247,.7); border-radius:0 14px 14px 0; padding:.75rem 1.05rem; margin:.6rem 0 .9rem; font-size:.93rem; line-height:1.6; }
        .insight .h { font-size:.7rem; font-weight:700; letter-spacing:.1em; text-transform:uppercase; color:var(--bronze-dark); margin-bottom:.2rem; }
        .insight ul { margin:.2rem 0 0 1.1rem; padding:0; } .insight li { margin:.15rem 0; }
        .steps { display:flex; flex-wrap:wrap; align-items:stretch; gap:.5rem; margin:.5rem 0 .9rem; }
        .step { background:var(--glass); backdrop-filter: blur(10px); border:1px solid var(--glass-line); border-radius:14px; padding:.6rem .8rem; min-width:7.5rem; flex:1 1 8rem; box-shadow:0 4px 16px rgba(110,80,50,.06); border-top:3px solid var(--teal); }
        .step .t { font-size:.64rem; font-weight:700; color:var(--muted); text-transform:uppercase; letter-spacing:.08em; }
        .step .n { font-size:.9rem; font-weight:600; color:var(--ink); line-height:1.3; } .step .d { font-size:.76rem; color:var(--muted); line-height:1.4; }
        .step.red { border-top-color:var(--red); } .step.amber { border-top-color:var(--amber); } .step.green { border-top-color:var(--green); }
        .step.violet { border-top-color:@violet; } .step.blue { border-top-color:@blue; } .step.slate { border-top-color:@slate; }

        /* native widgets */
        [data-testid="stVerticalBlockBorderWrapper"] { background:var(--glass); backdrop-filter: blur(12px); border:1px solid var(--glass-line); border-radius:var(--radius); box-shadow:var(--shadow); }
        [data-testid="stExpander"] { background:var(--glass); border:1px solid var(--glass-line) !important; border-radius:16px; box-shadow:0 4px 16px rgba(110,80,50,.05); }
        [data-testid="stMetric"] { background:var(--glass); border:1px solid var(--glass-line); border-radius:16px; padding:.75rem .95rem; box-shadow:0 4px 16px rgba(110,80,50,.05); }
        [data-testid="stMetricLabel"] p { font-size:.76rem; color:var(--muted); white-space:normal; }
        [data-testid="stMetricValue"] { font-size:clamp(1.1rem,1.8vw,1.5rem); font-weight:600; }
        [data-testid="stTabs"] [data-baseweb="tab-list"] { gap:.3rem; border-bottom:1px solid var(--line); flex-wrap:wrap; }
        [data-testid="stTabs"] [data-baseweb="tab"] { height:2.5rem; padding:0 .9rem; color:var(--muted); font-weight:550; }
        [data-testid="stTabs"] [aria-selected="true"] { color:var(--bronze-dark); }
        [data-testid="stTabs"] [data-baseweb="tab-highlight"] { background:var(--bronze); }
        [data-testid="stDataFrame"] { border:1px solid var(--line); border-radius:14px; overflow:hidden; max-width:100%; background:rgba(255,253,249,.92); }
        .stButton > button { border-radius:999px; border:1px solid #DCCDB9; background:rgba(255,253,249,.9); color:var(--ink); font-weight:550; padding:.4rem 1.1rem; }
        .stButton > button:hover { border-color:var(--bronze); color:var(--bronze-dark); }
        .main button[data-testid="stBaseButton-primary"] { background:linear-gradient(135deg,#C79468,#B07A55); border:0; color:#fff; box-shadow:0 8px 20px rgba(176,122,85,.28); }
        .main button[data-testid="stBaseButton-primary"]:hover { background:linear-gradient(135deg,#B8845A,#9C6643); color:#fff; }
        [data-baseweb="select"] > div, [data-baseweb="input"] > div { background:rgba(255,253,249,.92); border-color:#DCCDB9; border-radius:12px; }
        [data-testid="stPlotlyChart"] { background:rgba(255,253,249,.55); border:1px solid var(--glass-line); border-radius:16px; padding:.35rem; max-width:100%; overflow-x:auto; }
        [data-testid="stSidebar"] [data-baseweb="select"] * { color: var(--ink) !important; }
        @media (max-width: 900px) { .block-container { padding: 1rem .9rem 3rem; } .kpi .v { font-size:1.3rem; } }
        @media (max-width: 640px) { .step { flex:1 1 100%; } }
    """
    for k, v in COLORS.items():
        css = css.replace("@" + k, v)
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


# ----------------------------------------------------------------------------- navigation
NAV_GROUPS = [
    ("Overview", [("Overview", ":material/space_dashboard:", "What this platform shows and where to start.")]),
    ("Explore & predict", [
        ("Explore Disease Pathways", ":material/account_tree:", "See the admission pathways patients with a disease follow."),
        ("Patient Journey Simulator", ":material/route:", "Estimate a hospital journey, stay and risk for a scenario."),
    ]),
    ("Patient records", [
        ("Patient Journey Reconstruction", ":material/timeline:", "Inspect one recorded admission, event by event."),
    ]),
    ("Analysis", [
        ("Clinical Outcomes & Risk", ":material/monitor_heart:", "Labs, medications, procedures, length of stay and mortality."),
        ("Diagnosis Profiles", ":material/biotech:", "Profile of any ICD-9 diagnosis in the data."),
        ("Treatment Patterns", ":material/medication:", "Observed medication and procedure patterns."),
    ]),
    ("System", [
        ("Operations & Resources", ":material/bed:", "ICU occupancy, transfers and medication demand."),
        ("Outcome Models", ":material/model_training:", "How the 24-hour mortality model was built and tested."),
    ]),
]
ALL_PAGES = [p for _, items in NAV_GROUPS for p, _, _ in items]


def _set_view(page: str):
    st.session_state["view"] = page


def render_brand():
    st.sidebar.markdown(
        '<div class="brand"><div class="brand-mark">H</div><div><div class="brand-name">Hospital Journey<br>Intelligence</div>'
        '<div class="brand-sub">Clinical outcome exploration</div></div></div>', unsafe_allow_html=True)


def render_navigation(pages=None) -> str:
    pages = pages or ALL_PAGES
    if st.session_state.get("view") not in pages:
        st.session_state["view"] = pages[0]
    for group, items in NAV_GROUPS:
        shown = [(p, i, h) for p, i, h in items if p in pages]
        if not shown:
            continue
        st.sidebar.markdown(f'<div class="nav-group">{group}</div>', unsafe_allow_html=True)
        for page, icon, hint in shown:
            st.sidebar.button(page, key=f"nav_{page}", icon=icon, help=hint, width="stretch",
                              type="primary" if st.session_state["view"] == page else "secondary",
                              on_click=_set_view, args=(page,))
    return st.session_state["view"]


def go(page: str):
    """Callback for in-page buttons that jump to another section."""
    st.session_state["view"] = page


# ----------------------------------------------------------------------------- page components
def page_header(title: str, subtitle: str, why: str | None = None):
    w = f'<div class="why"><b>Why it matters:</b> {why}</div>' if why else ""
    st.markdown(f'<div class="page-head"><h1>{title}</h1><p>{subtitle}</p>{w}</div>', unsafe_allow_html=True)


def insight(title: str, points):
    """A short plain-language interpretation placed under a chart.  points: list of sentences (HTML allowed)."""
    items = "".join(f"<li>{p}</li>" for p in points)
    st.markdown(f'<div class="insight"><div class="h">{title}</div><ul>{items}</ul></div>', unsafe_allow_html=True)


def section(title: str, desc: str | None = None):
    d = f"<p>{desc}</p>" if desc else ""
    st.markdown(f'<div class="section"><h3>{title}</h3>{d}</div>', unsafe_allow_html=True)


def callout(text: str, kind: str = "info"):
    st.markdown(f'<div class="callout {kind}">{text}</div>', unsafe_allow_html=True)


def kpi_cards(items):
    """items: (label, value, sub, tone) tuples; tone in teal|green|amber|red|blue|slate."""
    html = ""
    for it in items:
        label, value, sub = it[0], it[1], it[2] if len(it) > 2 else ""
        tone = it[3] if len(it) > 3 else "teal"
        html += f'<div class="kpi {tone}"><div class="l">{label}</div><div class="v">{value}</div><div class="s">{sub}</div></div>'
    st.markdown(f'<div class="kpis">{html}</div>', unsafe_allow_html=True)


def step_cards(steps):
    """steps: (kind, title, detail, tone) in order - a care-pathway strip that wraps on small screens."""
    html = ""
    for kind, name, detail, tone in steps:
        html += f'<div class="step {tone}"><div class="t">{kind}</div><div class="n">{name}</div><div class="d">{detail}</div></div>'
    st.markdown(f'<div class="steps">{html}</div>', unsafe_allow_html=True)


def fmt_days(x, digits=1):
    return "n/a" if x is None or pd.isna(x) else f"{x:.{digits}f} days"


def fmt_pct(x, digits=1):
    return "n/a" if x is None or pd.isna(x) else f"{x:.{digits}%}"


def style_fig(fig, height=360, legend=True):
    """Consistent Plotly look: warm grid, quiet axes, compact hover label."""
    fig.update_layout(
        height=height, margin=dict(l=8, r=8, t=44, b=8), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, Segoe UI, system-ui, sans-serif", size=12, color=COLORS["ink"]),
        title=dict(font=dict(size=14, color=COLORS["ink"]), x=0, xanchor="left"),
        hoverlabel=dict(bgcolor="#FFFCF7", font_size=12, font_color=COLORS["ink"], bordercolor=COLORS["line"]),
        showlegend=legend, legend=dict(orientation="h", y=-0.22, x=0, title=None),
    )
    fig.update_xaxes(gridcolor="#EBE1D2", zerolinecolor="#DCCDB9", automargin=True)
    fig.update_yaxes(gridcolor="#EBE1D2", zerolinecolor="#DCCDB9", automargin=True)
    return fig


def short(label, n=34):
    """Truncate a long label for an axis; the full text stays in the hover tooltip."""
    label = str(label)
    return label if len(label) <= n else label[: n - 1].rstrip() + "…"


def dname(text: str) -> str:
    """Disease name for the middle of a sentence: lower-case, but keep acronyms (COPD, GI) and ICU as written."""
    return " ".join(w if (w.isupper() and len(w) > 1) else w.lower() for w in str(text).split())

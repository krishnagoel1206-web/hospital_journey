"""Overview: what the platform answers, the cohort at a glance, and where to start."""
import numpy as np
import plotly.graph_objects as go
import streamlit as st

import engine
import loaders
from ui import COLORS, callout, data_basis, fmt_pct, go as goto, kpi_cards, section, short, style_fig


def render(PQ, OUT, run, generated, full):
    df = loaders.cohort(str(PQ)) if loaders.simulator_ready(PQ) else None
    n_adm, n_pat = len(full), full.SUBJECT_ID.nunique()
    icu = (full.N_ICU_STAYS > 0).mean()
    _, c2 = st.columns([3, 1])
    with c2:
        data_basis(OUT, run, generated)
    kpi_cards([
        ("Patients", f"{n_pat:,}", "distinct patients"),
        ("Admissions", f"{n_adm:,}", f"{n_adm / n_pat:.2f} per patient", "blue"),
        ("ICU admission", fmt_pct(icu), ("every admission includes an ICU stay" if icu >= 0.97 else f"{int((full.N_ICU_STAYS > 0).sum()):,} admissions with an ICU stay"), "amber"),
        ("Median hospital stay", f"{full.HOSP_LOS_DAYS.median():.1f} days", f"middle half {full.HOSP_LOS_DAYS.quantile(.25):.1f}–{full.HOSP_LOS_DAYS.quantile(.75):.1f} days", "blue"),
        ("In-hospital mortality", fmt_pct(full.HOSPITAL_EXPIRE_FLAG.mean()), f"{int(full.HOSPITAL_EXPIRE_FLAG.sum()):,} deaths", "red"),
    ])

    section("What would you like to find out?")
    cols = st.columns(3)
    cards = [("Explore Disease Pathways", "What route do patients with a disease take?",
              "Pick a disease and see the admission pathways, how common each is, and how outcomes differ between patient groups.", "Explore pathways"),
             ("Patient Journey Simulator", "What might a hospital stay look like?",
              "Describe a patient, set lab results to normal or abnormal, and see the expected pathway, stay, mortality estimates and timeline.", "Open simulator"),
             ("Patient Journey Reconstruction", "What actually happened to one patient?",
              "Open a recorded admission and inspect its lab values, medications, procedures, transfers and ICU stays in time order.", "Open a patient")]
    for col, (page, q, d, b) in zip(cols, cards):
        with col.container(border=True):
            st.markdown(f"**{q}**")
            st.caption(d)
            st.button(b, key=f"ov_{page}", on_click=goto, args=(page,), type="primary")

    if df is not None:
        section("The cohort at a glance", "Two questions that frame everything else: how long do patients stay, and which diseases are most common?")
        a, b = st.columns(2)
        hi = float(df.HOSP_LOS_DAYS.quantile(.99))
        fig = go.Figure(go.Histogram(x=df.HOSP_LOS_DAYS.clip(upper=hi), xbins=dict(start=0, end=hi, size=max(hi / 40, 0.25)), marker_color=COLORS["blue"],
                                     hovertemplate="stays starting at %{x:.1f} days<br>%{y:,} admissions<extra></extra>"))
        fig.add_vline(x=df.HOSP_LOS_DAYS.median(), line_dash="dash", line_color=COLORS["red"], annotation_text=f"median {df.HOSP_LOS_DAYS.median():.1f} d")
        fig.update_xaxes(title="Hospital stay (days)")
        fig.update_yaxes(title="Admissions")
        fig.update_layout(title="How long do patients usually stay?")
        a.plotly_chart(style_fig(fig, 330, legend=False), width="stretch")
        a.caption("Most stays are short; a long tail of lengthy stays pulls the mean above the median.")
        counts = engine.disease_counts(df).sort_values(ascending=False).head(10)
        mort = [df[df[engine.slug(g)] == 1].DIED.mean() for g in counts.index]
        fig = go.Figure(go.Bar(y=[short(g, 24) for g in counts.index], x=counts.values, orientation="h", marker_color=COLORS["teal"],
                               customdata=np.stack([counts.index, mort], axis=-1),
                               hovertemplate="<b>%{customdata[0]}</b><br>%{x:,} admissions · mortality %{customdata[1]:.1%}<extra></extra>"))
        fig.update_yaxes(autorange="reversed", title=None)
        fig.update_xaxes(title="Admissions")
        fig.update_layout(title="Which diseases are most common?")
        b.plotly_chart(style_fig(fig, 330, legend=False), width="stretch")
        b.caption("A disease counts when any of its ICD-9 codes is recorded on the admission, so one admission can appear in several groups.")
    st.caption("For research and education. Figures describe recorded hospital data and are not medical advice.")

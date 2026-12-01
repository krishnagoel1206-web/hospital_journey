"""'Hospital stay by group' chart with progressive disclosure.

Hover shows only the group, its average stay and how many admissions it has.  Clicking a bar (or choosing the group in the
selector) opens a detail panel with the median, spread, ICU stay and mortality.
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import engine
from theme import COLORS, style_fig, short


def _detail(name: str, g: pd.DataFrame):
    n = len(g)
    icu = g[g.HAS_ICU == 1]
    d = int(g.DIED.sum())
    lo, hi = engine.wilson(d, n)
    with st.container(border=True):
        st.markdown(f"**{name}** · {n:,} admissions")
        c = st.columns(5)
        c[0].metric("Average stay", f"{g.HOSP_LOS_DAYS.mean():.1f} days")
        c[1].metric("Median stay", f"{g.HOSP_LOS_DAYS.median():.1f} days", f"middle half {g.HOSP_LOS_DAYS.quantile(.25):.1f}–{g.HOSP_LOS_DAYS.quantile(.75):.1f}", delta_color="off")
        c[2].metric("ICU stay (ICU patients)", f"{icu.ICU_LOS_DAYS.mean():.1f} days" if len(icu) else "none", f"{len(icu) / n:.0%} had ICU care", delta_color="off")
        c[3].metric("In-hospital deaths", f"{d / n:.1%}", f"{d:,} of {n:,}", delta_color="off")
        c[4].metric("Mortality, 95% interval", f"{lo:.1%}–{hi:.1%}")
        top = float(g.HOSP_LOS_DAYS.quantile(.98))
        fig = go.Figure(go.Histogram(x=g.HOSP_LOS_DAYS.clip(upper=top), xbins=dict(start=0, end=top, size=max(top / 30, 0.25)), marker_color=COLORS["bronze"],
                                     hovertemplate="%{y:,} admissions<extra></extra>"))
        fig.add_vline(x=g.HOSP_LOS_DAYS.median(), line_dash="dash", line_color=COLORS["ink"])
        fig.update_xaxes(title="Hospital stay (days); dashed line = median")
        fig.update_yaxes(title="Admissions")
        fig.update_layout(title="How stays are spread in this group")
        st.plotly_chart(style_fig(fig, 240, legend=False), width="stretch", key=f"gs_hist_{abs(hash(name)) % 10**8}")


def render(groups: dict, key: str, title: str, colors=None, height=None, min_n=10):
    """groups: ordered mapping name -> admissions frame (needs HOSP_LOS_DAYS, HAS_ICU, ICU_LOS_DAYS, DIED)."""
    groups = {k: v for k, v in groups.items() if len(v) >= min_n}
    if not groups:
        st.info("Not enough admissions to compare.")
        return
    names = list(groups)
    means = [float(groups[k].HOSP_LOS_DAYS.mean()) for k in names]
    ns = [len(groups[k]) for k in names]
    fig = go.Figure(go.Bar(
        y=[short(k, 36) for k in names], x=means, orientation="h", marker_color=colors or [COLORS["teal"]] * len(names),
        text=[f"{m:.1f} d · n={n:,}" for m, n in zip(means, ns)], textposition="outside", cliponaxis=False, customdata=np.array([names, ns], dtype=object).T,
        hovertemplate="<b>%{customdata[0]}</b><br>Average stay %{x:.1f} days<br>%{customdata[1]:,} admissions<extra></extra>"))
    fig.update_yaxes(autorange="reversed", title=None)
    fig.update_xaxes(title="Average hospital stay (days)", range=[0, max(means) * 1.3], rangemode="tozero")
    fig.update_layout(title=title)
    ev = st.plotly_chart(style_fig(fig, height or 70 + 46 * len(names), legend=False), width="stretch", on_select="rerun",
                         selection_mode="points", key=f"gs_{key}")
    st.caption("Hover for the average stay and number of admissions. Click a bar for the full picture, or pick a group below.")
    picked = None
    pts = (ev.selection.get("points") if ev and ev.selection else None) or []
    if pts:
        idx = pts[0].get("point_index", pts[0].get("point_number"))
        if idx is not None and 0 <= idx < len(names):
            picked = names[idx]
    sel = st.selectbox("Show details for", ["—"] + names, key=f"gs_sel_{key}")
    chosen = picked or (sel if sel != "—" else None)
    if chosen:
        _detail(chosen, groups[chosen])

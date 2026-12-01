"""Clinical Outcomes & Risk: laboratory investigations, medications, procedures and surgery, length of stay and mortality,
for the whole cohort or one disease.  All figures are observed counts and rates with their denominators."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import engine
import groupstay
import loaders
from src.clinical_maps import LABS
from ui import COLORS, SERIES, callout, dname, data_basis, fmt_days, fmt_pct, insight, kpi_cards, section, short, style_fig


AGE_BINS = [0, 40, 55, 65, 75, 85, 200]
AGE_LABELS = ["under 40", "40–54", "55–64", "65–74", "75–84", "85 and over"]
FACTORS = ["Disease", "Age group", "Key lab results", "Surgery", "Complication", "ICU timing"]


def _factor_groups(factor, df, sub, scoped):
    """Ordered mapping label -> admissions, for one grouping factor.  'Disease' always uses the whole cohort."""
    if factor == "Disease":
        counts = engine.disease_counts(df)
        picks = [g for g in counts.sort_values(ascending=False).index if counts[g] >= 30][:10]
        return {g: df[df[engine.slug(g)] == 1] for g in picks}
    if factor == "Age group":
        ag = pd.cut(sub.AGE, AGE_BINS, labels=AGE_LABELS, right=False)
        return {l: sub[ag == l] for l in AGE_LABELS}
    if factor == "Key lab results":
        lab = "key labs" if scoped else "first-24 h labs"
        return {f"All {lab} normal": sub[sub.LAB24_STATUS == "normal"], f"Any {lab} abnormal": sub[sub.LAB24_STATUS == "abnormal"]}
    if factor == "Surgery":
        return {"No surgical procedure": sub[sub.HAS_SURGERY == 0], "Surgical procedure": sub[sub.HAS_SURGERY == 1]}
    if factor == "Complication":
        return {"No complication coded": sub[sub.HAS_COMPLICATION == 0], "Complication coded": sub[sub.HAS_COMPLICATION == 1]}
    return {t: sub[sub.ICU_TIMING == t] for t in engine.ICU_TIMING}


def _factor_options(sub):
    opts = list(FACTORS)
    if float(sub.HAS_ICU.mean()) >= 0.97:
        return opts
    return opts


def _wilson_err(k, n):
    lo, hi = zip(*[engine.wilson(int(a), int(b)) for a, b in zip(k, n)])
    p = np.array(k) / np.maximum(np.array(n), 1)
    return p, p - np.array(lo), np.array(hi) - p


def _rate_bars(labels, k, n, title, color=COLORS["red"], ytitle="In-hospital mortality", height=340, max_label=26):
    p, em, ep = _wilson_err(k, n)
    xs = [short(l, max_label) for l in labels]
    fig = go.Figure(go.Bar(
        x=xs, y=p, marker_color=color, error_y=dict(type="data", symmetric=False, array=ep, arrayminus=em, color="#5C6B7C"),
        customdata=np.stack([labels, k, n], axis=-1),
        hovertemplate="<b>%{customdata[0]}</b><br>%{y:.1%} (%{customdata[1]:,} of %{customdata[2]:,} admissions)<extra></extra>"))
    fig.update_yaxes(tickformat=".0%", title=ytitle, rangemode="tozero")
    fig.update_xaxes(title=None, tickangle=-30 if max(len(x) for x in xs) > 12 else 0)
    fig.update_layout(title=title)
    return style_fig(fig, height, legend=False)


def _group_table(df, col, order=None, label=None):
    g = df.groupby(col, observed=True).agg(Admissions=("HADM_ID", "size"), Deaths=("DIED", "sum"), MedianStay=("HOSP_LOS_DAYS", "median"),
                                           ICU=("HAS_ICU", "mean")).reset_index()
    if order:
        g[col] = pd.Categorical(g[col], order, ordered=True)
        g = g.sort_values(col)
    g["Mortality"] = g.Deaths / g.Admissions
    return g.rename(columns={col: label or col, "MedianStay": "Median stay (days)", "ICU": "ICU admission"})


# ----------------------------------------------------------------------------- tabs
def _labs(df, sub, L24, AL, ref, scope):
    section("Which tests are performed, and how often?", f"Laboratory results for {scope}. “First 24 h” covers the initial assessment (24 h before to 24 h after admission).")
    h = set(sub.HADM_ID)
    l24 = L24[L24.HADM_ID.isin(h)]
    n = len(sub)
    rows = []
    for i, (name, _) in LABS.items():
        t = l24[l24.ITEMID == i]
        if len(t) < 10:
            continue
        adm_ab = set(t[t.N_ABNORMAL > 0].HADM_ID)
        all_t = AL[(AL.ITEMID == i) & AL.HADM_ID.isin(h)]
        total_results = float(all_t.N_TESTS.sum())
        first24 = float(t.N_RESULTS.sum())
        s_ab, s_no = sub[sub.HADM_ID.isin(adm_ab)], sub[sub.HADM_ID.isin(set(t.HADM_ID) - adm_ab)]
        rows.append({"Test": name, "Admissions tested (first 24 h)": len(t), "Share of admissions": len(t) / n,
                     "Abnormal in first 24 h": len(adm_ab) / len(t), "Results per admission (whole stay)": total_results / max(all_t.HADM_ID.nunique(), 1),
                     "Share of results in first 24 h": first24 / total_results if total_results else np.nan,
                     "ICU if abnormal": s_ab.HAS_ICU.mean() if len(s_ab) >= 10 else np.nan, "ICU if normal": s_no.HAS_ICU.mean() if len(s_no) >= 10 else np.nan,
                     "Median stay if abnormal": s_ab.HOSP_LOS_DAYS.median() if len(s_ab) >= 10 else np.nan,
                     "Median stay if normal": s_no.HOSP_LOS_DAYS.median() if len(s_no) >= 10 else np.nan,
                     "Mortality if abnormal": s_ab.DIED.mean() if len(s_ab) >= 10 else np.nan, "Mortality if normal": s_no.DIED.mean() if len(s_no) >= 10 else np.nan,
                     "n abnormal": len(s_ab), "n normal": len(s_no)})
    t = pd.DataFrame(rows).sort_values("Admissions tested (first 24 h)", ascending=False)
    if t.empty:
        st.info("Too few admissions with these tests to summarise.")
        return
    top = t.head(10)
    fig = go.Figure()
    fig.add_trace(go.Bar(y=top.Test, x=top["Share of admissions"], orientation="h", name="Tested in first 24 h", marker_color=COLORS["teal"],
                         customdata=top["Admissions tested (first 24 h)"], hovertemplate="%{y}: %{x:.0%} of admissions tested (%{customdata:,} admissions)<extra></extra>"))
    fig.add_trace(go.Bar(y=top.Test, x=top["Share of admissions"] * top["Abnormal in first 24 h"], orientation="h", name="…of which abnormal",
                         marker_color=COLORS["amber"], customdata=top["Abnormal in first 24 h"],
                         hovertemplate="%{y}: abnormal in %{customdata:.0%} of tested admissions<extra></extra>"))
    fig.update_yaxes(autorange="reversed", title=None)
    fig.update_xaxes(tickformat=".0%", title=f"Share of the {n:,} admissions")
    fig.update_layout(barmode="overlay", title="Most frequently tested labs and how often they were abnormal")
    st.plotly_chart(style_fig(fig, 60 + 36 * len(top) + 40), width="stretch")
    section("What follows an abnormal result?", "Outcomes of admissions with at least one abnormal first-24 h result of the test versus those with only normal results.")
    cols = ["Test", "n abnormal", "n normal", "ICU if abnormal", "ICU if normal", "Median stay if abnormal", "Median stay if normal",
            "Mortality if abnormal", "Mortality if normal", "Share of results in first 24 h"]
    if float(sub.HAS_ICU.mean()) >= 0.97:                    # every admission has an ICU stay: the ICU columns carry no information
        cols = [c for c in cols if not c.startswith("ICU if")]
    show = t[cols]
    st.dataframe(show, hide_index=True, width="stretch", column_config={
        c: st.column_config.NumberColumn(format="percent") for c in ["ICU if abnormal", "ICU if normal", "Mortality if abnormal", "Mortality if normal", "Share of results in first 24 h"] if c in show.columns}
        | {c: st.column_config.NumberColumn(format="%.1f") for c in ["Median stay if abnormal", "Median stay if normal"]})
    st.caption("“Share of results in first 24 h” shows the stage at which a test is mostly done: a low value means most results are repeat checks later in the stay. "
               "Groups with fewer than 10 admissions are left blank.")


def _meds(df, sub, D, scope):
    section("Which medications are given, and when?", f"Orders for {scope}. The first day is the day of the stay (day 1 = admission date) of a drug's first order.")
    n = len(sub)
    d = D[D.HADM_ID.isin(set(sub.HADM_ID))]
    g = d.groupby("DRUG").agg(adm=("HADM_ID", "nunique"), q1=("FIRST_DAY", lambda s: s.quantile(.25)), med=("FIRST_DAY", "median"),
                              q3=("FIRST_DAY", lambda s: s.quantile(.75)), days=("ORDER_DAYS", "median")).sort_values("adm", ascending=False).head(12)
    c1, c2 = st.columns(2)
    fig = go.Figure(go.Bar(y=[short(x, 30) for x in g.index], x=g.adm / n, orientation="h", marker_color=COLORS["violet"],
                           customdata=np.stack([g.index, g.adm], axis=-1),
                           hovertemplate="<b>%{customdata[0]}</b><br>%{x:.0%} of admissions (%{customdata[1]:,})<extra></extra>"))
    fig.update_yaxes(autorange="reversed", title=None)
    fig.update_xaxes(tickformat=".0%", title="Share of admissions")
    fig.update_layout(title="Most commonly ordered medications")
    c1.plotly_chart(style_fig(fig, 60 + 30 * len(g) + 50, legend=False), width="stretch")
    fig = go.Figure(go.Scatter(
        y=[short(x, 30) for x in g.index], x=g.med, mode="markers", marker=dict(size=10, color=COLORS["violet"]),
        error_x=dict(type="data", symmetric=False, array=(g.q3 - g.med).clip(lower=0), arrayminus=(g.med - g.q1).clip(lower=0), color="#9FB4C7"),
        customdata=np.stack([g.index, g.q1, g.med, g.q3, g.days], axis=-1),
        hovertemplate="<b>%{customdata[0]}</b><br>first ordered on day %{customdata[2]:.0f} (middle half: day %{customdata[1]:.0f}–%{customdata[3]:.0f})<br>"
                      "typical order length %{customdata[4]:.0f} day(s)<extra></extra>"))
    fig.update_yaxes(autorange="reversed", title=None)
    fig.update_xaxes(title="Day of stay of first order", rangemode="tozero")
    fig.update_layout(title="Typical medication timeline (median first-order day, middle half)")
    c2.plotly_chart(style_fig(fig, 60 + 30 * len(g) + 50, legend=False), width="stretch")
    st.caption("Medication orders carry a date, not a time, so the timeline is in days.")
    section("ICU versus non-ICU use", "Drugs whose use differs most between admissions with and without an ICU stay.")
    a, b = set(sub[sub.HAS_ICU == 1].HADM_ID), set(sub[sub.HAS_ICU == 0].HADM_ID)
    if len(a) >= 20 and len(b) >= 20:
        pa = d[d.HADM_ID.isin(a)].groupby("DRUG").HADM_ID.nunique() / len(a)
        pb = d[d.HADM_ID.isin(b)].groupby("DRUG").HADM_ID.nunique() / len(b)
        t = pd.concat([pa.rename("ICU"), pb.rename("Non-ICU")], axis=1).fillna(0)
        t["Difference"] = t.ICU - t["Non-ICU"]
        t = t[(t.ICU + t["Non-ICU"]) >= 0.1]
        t = t.reindex(t.Difference.abs().sort_values(ascending=False).index).head(10)
        fig = go.Figure()
        fig.add_trace(go.Bar(y=[short(x, 30) for x in t.index], x=t.ICU, orientation="h", name=f"ICU admissions (n={len(a):,})", marker_color=COLORS["red"],
                             customdata=t.index, hovertemplate="%{customdata}: %{x:.0%} of ICU admissions<extra></extra>"))
        fig.add_trace(go.Bar(y=[short(x, 30) for x in t.index], x=t["Non-ICU"], orientation="h", name=f"No ICU stay (n={len(b):,})", marker_color=COLORS["blue"],
                             customdata=t.index, hovertemplate="%{customdata}: %{x:.0%} of non-ICU admissions<extra></extra>"))
        fig.update_yaxes(autorange="reversed", title=None)
        fig.update_xaxes(tickformat=".0%", title="Share of admissions given the drug")
        fig.update_layout(barmode="group", title="Medication use: ICU versus non-ICU admissions")
        st.plotly_chart(style_fig(fig, 60 + 46 * len(t) + 60), width="stretch")
    else:
        st.info("Too few ICU or non-ICU admissions in this selection to compare.")


def _procs(df, sub, P, scope):
    section("Procedures and surgery", f"Procedures coded for {scope}. They are coded at discharge and have no time in MIMIC-III, so their stage in the stay cannot be shown.")
    n = len(sub)
    p = P[P.HADM_ID.isin(set(sub.HADM_ID))]
    top = p.groupby("PROC_TITLE").HADM_ID.nunique().sort_values(ascending=False).head(10)
    rows = []
    for title, k in top.items():
        has = set(p[p.PROC_TITLE == title].HADM_ID)
        a, b = sub[sub.HADM_ID.isin(has)], sub[~sub.HADM_ID.isin(has)]
        rows.append({"Procedure": title, "Admissions": k, "Share": k / n, "Median stay with": a.HOSP_LOS_DAYS.median(), "Median stay without": b.HOSP_LOS_DAYS.median(),
                     "Mortality with": a.DIED.mean(), "Mortality without": b.DIED.mean()})
    t = pd.DataFrame(rows)
    if t.empty:
        st.info("No procedures recorded for this selection.")
        return
    fig = go.Figure(go.Bar(y=[short(x, 34) for x in t.Procedure], x=t.Share, orientation="h", marker_color=COLORS["green"], customdata=np.stack([t.Procedure, t.Admissions], axis=-1),
                           hovertemplate="<b>%{customdata[0]}</b><br>%{x:.0%} of admissions (%{customdata[1]:,})<extra></extra>"))
    fig.update_yaxes(autorange="reversed", title=None)
    fig.update_xaxes(tickformat=".0%", title="Share of admissions")
    fig.update_layout(title="Most common procedures")
    st.plotly_chart(style_fig(fig, 60 + 32 * len(t) + 40, legend=False), width="stretch")
    st.dataframe(t, hide_index=True, width="stretch", column_config={
        "Share": st.column_config.NumberColumn(format="percent"), "Mortality with": st.column_config.NumberColumn(format="percent"),
        "Mortality without": st.column_config.NumberColumn(format="percent"), "Median stay with": st.column_config.NumberColumn(format="%.1f days"),
        "Median stay without": st.column_config.NumberColumn(format="%.1f days")})
    section("Does surgery go with a longer stay?", "“Surgery” means an ICD-9 operation code (01–86); other procedure codes are diagnostic or supportive.")
    groupstay.render({"No surgical procedure": sub[sub.HAS_SURGERY == 0], "Surgical procedure": sub[sub.HAS_SURGERY == 1]}, "oc_surg",
                     "Does hospital stay differ with and without surgery?", colors=[COLORS["slate"], COLORS["green"]])


def _los(df, sub, scope, scoped):
    section("How long do patients stay in hospital?", f"Length of stay for {scope}.")
    n = len(sub)
    med = sub.HOSP_LOS_DAYS.median()
    hi = float(sub.HOSP_LOS_DAYS.quantile(.99))
    fig = go.Figure(go.Histogram(x=sub.HOSP_LOS_DAYS.clip(upper=hi), xbins=dict(start=0, end=hi, size=max(hi / 40, 0.25)), marker_color=COLORS["bronze"],
                                 hovertemplate="%{y:,} admissions<extra></extra>"))
    fig.add_vline(x=med, line_dash="dash", line_color=COLORS["ink"], annotation_text=f"median {med:.1f} d", annotation_position="top")
    fig.update_xaxes(title="Hospital stay (days)")
    fig.update_yaxes(title="Admissions")
    fig.update_layout(title=f"How are the {n:,} hospital stays distributed?")
    st.plotly_chart(style_fig(fig, 320, legend=False), width="stretch")
    icu = sub[sub.HAS_ICU == 1]
    insight("What this shows", [
        f"Most stays are short, with a long tail of lengthy ones: the middle half run <b>{sub.HOSP_LOS_DAYS.quantile(.25):.1f}–{sub.HOSP_LOS_DAYS.quantile(.75):.1f} days</b>, "
        f"the average is {sub.HOSP_LOS_DAYS.mean():.1f} days and the longest is {sub.HOSP_LOS_DAYS.max():.0f} days.",
        (f"Among the {len(icu):,} admissions with ICU care, the average hospital stay was {icu.HOSP_LOS_DAYS.mean():.1f} days, of which {icu.ICU_LOS_DAYS.mean():.1f} days were in intensive care." if len(icu) else "No admissions in this selection had ICU care.")])
    section("Which groups stay longest?", "Pick how to group the admissions. Hover for the average and size of each group; click a bar for its full detail.")
    factor = st.radio("Group admissions by", FACTORS, horizontal=True, key="oc_los_factor")
    groups = _factor_groups(factor, df, sub, scoped)
    groupstay.render(groups, f"oc_los_{factor}", f"Does the average stay differ by {factor.lower()}?")


def _mort(df, sub, scope, scoped):
    section("How does in-hospital mortality differ between patient groups?", f"Observed in-hospital mortality for {scope}. Every bar shows the number of admissions behind it.")
    n, d = len(sub), int(sub.DIED.sum())
    lo, hi = engine.wilson(d, n)
    icu = sub[sub.HAS_ICU == 1]
    cards = [("Overall mortality", fmt_pct(d / n), f"{d:,} of {n:,} admissions · 95% interval {lo:.1%}–{hi:.1%}", "red")]
    if float(sub.HAS_ICU.mean()) < 0.97:
        cards += [("ICU patients", fmt_pct(icu.DIED.mean()), f"{int(icu.DIED.sum()):,} of {len(icu):,}", "red"),
                  ("Non-ICU patients", fmt_pct(sub[sub.HAS_ICU == 0].DIED.mean()), f"{int(sub[sub.HAS_ICU == 0].DIED.sum()):,} of {int((sub.HAS_ICU == 0).sum()):,}", "slate")]
    kpi_cards(cards)
    options = list(FACTORS)
    if float(sub.HAS_ICU.mean()) < 0.97:
        options.insert(2, "ICU stay")
    factor = st.radio("Compare mortality by", options, horizontal=True, key="oc_mort_factor")
    if factor == "ICU stay":
        groups = {"No ICU stay": sub[sub.HAS_ICU == 0], "ICU stay": sub[sub.HAS_ICU == 1]}
    else:
        groups = _factor_groups(factor, df, sub, scoped)
    rows = [(k, int(g.DIED.sum()), len(g)) for k, g in groups.items() if len(g) >= 10]
    if not rows:
        st.info("Not enough admissions to compare.")
        return
    rows.sort(key=lambda r: -r[1] / r[2])
    base = (int(df.DIED.sum()) / len(df)) if factor == "Disease" else d / n
    rate = [k / m for _, k, m in rows]
    fig = go.Figure(go.Bar(
        y=[short(r[0], 34) for r in rows], x=rate, orientation="h", marker_color=[COLORS["bronze"] if r > base else COLORS["teal"] for r in rate],
        text=[f"{r:.1%} · n={m:,}" for r, (_, _, m) in zip(rate, rows)], textposition="outside", cliponaxis=False,
        customdata=np.array([[r[0], r[1], r[2]] for r in rows], dtype=object),
        hovertemplate="<b>%{customdata[0]}</b><br>Mortality %{x:.1%}<br>%{customdata[1]:,} of %{customdata[2]:,} admissions<extra></extra>"))
    fig.add_vline(x=base, line_dash="dash", line_color=COLORS["ink"], annotation_text=f"{'cohort' if factor == 'Disease' else 'average'} {base:.1%}", annotation_position="top")
    fig.update_yaxes(autorange="reversed", title=None)
    fig.update_xaxes(title="In-hospital mortality", tickformat=".0%", rangemode="tozero", range=[0, max(max(rate), base) * 1.35])
    fig.update_layout(title=f"Which {factor.lower()} groups have the highest observed mortality?")
    st.plotly_chart(style_fig(fig, 90 + 46 * len(rows), legend=False), width="stretch")
    st.caption("Bars in bronze are above the average, bars in teal are below it. The label on each bar gives the mortality rate and the number of admissions.")
    big = [r for r in rows if r[2] >= 30]
    if len(big) >= 2:
        h, l = big[0], big[-1]
        insight("What this shows", [f"Observed mortality was highest for <b>{h[0].lower()}</b> ({h[1] / h[2]:.1%}, {h[1]:,} of {h[2]:,}) and lowest for <b>{l[0].lower()}</b> ({l[1] / l[2]:.1%}, {l[1]:,} of {l[2]:,}).",
                                    "These are shares of recorded admissions; they describe what happened in this cohort and are not a prediction for an individual."])
    st.caption("Groups with fewer than 10 admissions are not shown.")


# ----------------------------------------------------------------------------- page
def render(PQ, OUT, run, generated):
    loaders.require_simulator(PQ)
    pq = str(PQ)
    df = loaders.cohort(pq)
    minimum = engine.MIN_GROUP_ADMISSIONS if len(df) > 2000 else 8
    c1, c2 = st.columns([2.2, 1])
    choice = c1.selectbox("Show results for", ["All admissions"] + engine.available_diseases(df, minimum), key="oc_scope",
                          help="Filters every tab on this page. A disease is a group of ICD-9 codes recorded on the admission.")
    with c2:
        st.write("")
        data_basis(OUT, run, generated)
    sub = df if choice == "All admissions" else engine.disease_frame(df, choice)
    scope = "all admissions" if choice == "All admissions" else f"admissions with {dname(choice)}"
    st.caption(f"{len(sub):,} admissions · {sub.SUBJECT_ID.nunique():,} patients")
    tabs = st.tabs(["Laboratory investigations", "Medications", "Procedures & surgery", "Length of stay", "Mortality"])
    with tabs[0]:
        _labs(df, sub, loaders.lab24(pq), loaders.admission_labs(pq), loaders.lab_reference(pq), scope)
    with tabs[1]:
        _meds(df, sub, loaders.drugs(pq), scope)
    with tabs[2]:
        _procs(df, sub, loaders.procedures(pq), scope)
    with tabs[3]:
        _los(df, sub, scope, choice != 'All admissions')
    with tabs[4]:
        _mort(df, sub, scope, choice != 'All admissions')

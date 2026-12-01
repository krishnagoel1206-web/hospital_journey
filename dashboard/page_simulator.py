"""Patient Journey Simulator.

A scenario (disease, age, sex, admission type, comorbidities, first-24 h lab results, surgery, complication) is turned
into: the most common pathway among similar recorded admissions, model estimates of hospital and ICU stay and of
mortality, and a timeline built from the median timings of similar admissions.  All numbers come from the cohort.
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import engine
import labrefs
import loaders
from src.clinical_maps import COMORBIDITIES, DISEASE_LABS, LABS
from ui import COLORS, callout, dname, data_basis, fmt_pct, insight, kpi_cards, section, short, step_cards, style_fig

STAGE_TITLES = ["Admission", "Key labs (first 24 h)", "Treatment", "Level of care"]
TONES = {"PATH_LABS": {"Key labs normal": "green", "Key labs abnormal": "amber", "Key labs not tested": "slate"},
         "PATH_CARE": {"Ward only": "blue", "ICU within 24 h": "red", "ICU after 24 h": "red"}}


@st.cache_resource(show_spinner="Fitting outcome models for this disease…")
def get_models(pq: str, disease: str):
    return engine.SimulatorModels(loaders.cohort(pq), disease)


def _reset(disease):
    for i in DISEASE_LABS[disease]:
        st.session_state[f"sim_lab_{i}"] = "Normal"
    st.session_state["sim_surg"] = False
    st.session_state["sim_comp"] = False


# ----------------------------------------------------------------------------- laboratory rows
def _lab_row(i, sub, disease):
    name, why = LABS[i]
    thr = labrefs.DISEASE_THRESHOLDS.get((disease, i))
    with st.container(border=True):
        a, b = st.columns([2.2, 1])
        a.markdown(f"**{name}**")
        a.caption(why)
        line = f"Usual adult range: {labrefs.range_text(i)}"
        if thr and "label" in thr:
            line += f" · {disease} criterion: {thr['label']}"
        a.caption(line)
        st.session_state.setdefault(f"sim_lab_{i}", "Normal")
        b.segmented_control(f"{name} result", ["Normal", "Abnormal"], key=f"sim_lab_{i}", label_visibility="collapsed",
                            help="Choose the scenario to explore: a normal or an abnormal result.")
        tested = sub[sub[f"TESTED_{i}"] == 1]
        ab, no = tested[tested[f"ABN_{i}"] == 1], tested[tested[f"ABN_{i}"] == 0]
        if len(ab) >= 10 and len(no) >= 10:
            with st.expander("How this result relates to what happened next"):
                st.markdown(f"Tested in the first 24 h in {len(tested) / len(sub):.0%} of these admissions and flagged abnormal in {len(ab) / len(tested):.0%} of those.")
                st.markdown(f"When flagged abnormal versus normal: median stay **{ab.HOSP_LOS_DAYS.median():.1f} vs {no.HOSP_LOS_DAYS.median():.1f} days**, "
                            f"mortality **{ab.DIED.mean():.1%} vs {no.DIED.mean():.1%}** (n={len(ab):,} vs {len(no):,}).")


# ----------------------------------------------------------------------------- display helpers
def _path_strip(row):
    n = max(row.ADMISSIONS, 1)
    outc = f"Home {row['Discharged home'] / n:.0%} · facility {row['Discharged to facility / other'] / n:.0%} · died {row['Died in hospital'] / n:.0%}"
    step_cards([(STAGE_TITLES[i], row[s], "", TONES.get(s, {}).get(row[s], "teal")) for i, s in enumerate(engine.PATH_STAGES)]
               + [("Outcomes", "Discharge / death", outc, "green")])


def _treatments(sub, D, P, L24):
    h = sub.HADM_ID
    n = max(len(sub), 1)
    c1, c2, c3 = st.columns(3)
    t = L24[L24.HADM_ID.isin(h)].groupby("ITEMID").agg(adm=("HADM_ID", "nunique"), abn=("N_ABNORMAL", lambda s: (s > 0).sum())).sort_values("adm", ascending=False).head(6)
    c1.markdown("**Laboratory investigations**")
    c1.caption("tested in the first 24 h")
    c1.markdown("\n".join(f"- {LABS[i][0]} · {r.adm / n:.0%}" for i, r in t.iterrows() if i in LABS) or "- none")
    d = D[D.HADM_ID.isin(h)].groupby("DRUG").agg(adm=("HADM_ID", "nunique"), day=("FIRST_DAY", "median")).sort_values("adm", ascending=False).head(6)
    c2.markdown("**Medications you might expect**")
    c2.caption("share of similar admissions · typical first day")
    c2.markdown("\n".join(f"- {k} · {r.adm / n:.0%} · day {int(r.day) if pd.notna(r.day) else '?'}" for k, r in d.iterrows()) or "- none")
    p = P[P.HADM_ID.isin(h)].groupby("PROC_TITLE").HADM_ID.nunique().sort_values(ascending=False).head(6)
    c3.markdown("**Procedures that may occur**")
    c3.caption("coded at discharge, so their time is not recorded")
    c3.markdown("\n".join(f"- {k} · {v / n:.0%}" for k, v in p.items()) or "- none")


def _stay_chart(labels, mid, lo, hi):
    fig = go.Figure(go.Bar(
        y=[short(s, 44) for s in labels], x=mid, orientation="h", marker_color=[COLORS["teal"]] + [COLORS["champagne"]] * (len(labels) - 2) + [COLORS["bronze"]],
        text=[f"{m:.1f} d" for m in mid], textposition="outside", cliponaxis=False, customdata=np.array([labels, lo, hi], dtype=object).T,
        hovertemplate="<b>%{customdata[0]}</b><br>Typical stay %{x:.1f} days<extra></extra>"))
    fig.update_yaxes(autorange="reversed", title=None)
    fig.update_xaxes(title="Estimated typical hospital stay (days)", rangemode="tozero", range=[0, max(mid) * 1.25])
    fig.update_layout(title="How would the stay change in other scenarios?")
    return style_fig(fig, 70 + 44 * len(labels), legend=False)


def _risk_chart(ms):
    fig = go.Figure(go.Bar(
        y=[short(s, 46) for s in ms.SCENARIO], x=ms.RISK, orientation="h",
        marker_color=[COLORS["teal"]] + [COLORS["champagne"]] * (len(ms) - 2) + [COLORS["bronze"]],
        text=[f"{r:.1%}" for r in ms.RISK], textposition="outside", cliponaxis=False, customdata=np.array(ms.SCENARIO),
        hovertemplate="<b>%{customdata}</b><br>Estimated mortality %{x:.1%}<extra></extra>"))
    fig.update_yaxes(autorange="reversed", title=None)
    fig.update_xaxes(title="Estimated in-hospital mortality", tickformat=".0%", rangemode="tozero", range=[0, float(ms.RISK.max()) * 1.3])
    fig.update_layout(title="How does estimated mortality change across scenarios?")
    return style_fig(fig, 70 + 44 * len(ms), legend=False)


def _timeline(sub, est, s, p_icu, icu_likely):
    """Gantt-style journey in days since admission, from median timings of similar admissions."""
    stay = est["los"]
    first_lab = sub.FIRST_LAB_HOURS.dropna()
    first_lab_d = max(float(first_lab.median()), 0) / 24 if len(first_lab) else 0.0
    icu = sub[sub.HAS_ICU == 1]
    icu_in_d = float(icu.HOURS_TO_ICU.median()) / 24 if len(icu) else None
    icu_len = min(float(icu.ICU_LOS_DAYS.median()), stay) if len(icu) else None
    rx_day = float(sub.FIRST_RX_DAY.median()) if sub.FIRST_RX_DAY.notna().any() else 0.0
    rows = [("1 Hospital admission", 0, max(stay * 0.012, 0.04), COLORS["blue"], f"Admitted as {s.admission_type.title()} · day 0", "Entered the data at admission"),
            ("2 Initial assessment", 0, min(1.0, stay), COLORS["teal"], "Initial assessment and first-24 h investigations", "Window used for first-24 h labs"),
            ("3 Laboratory investigations", first_lab_d, max(min(1.0, stay) - first_lab_d, 0.05), COLORS["amber"],
             f"First lab result about {first_lab_d * 24:.1f} h after admission (median of similar admissions)", "Median time to first lab"),
            ("4 Clinical assessment (diagnosis coded)", max(stay - 0.05, 0), 0.05, COLORS["slate"],
             "Diagnosis codes are assigned when the patient leaves, so their time is the end of the stay", "Coded at discharge"),
            ("5 Medication administration", min(rx_day, stay), max(stay - rx_day, 0.1), COLORS["violet"],
             f"First medication order on day {rx_day:.0f} (median); orders have a date, not a time", "Median first-order day")]
    if s.surgery:
        rows.append(("6 Procedure / surgery", 0, stay, COLORS["green"], "A surgical procedure is recorded during the stay; MIMIC-III does not record its time", "Time not recorded"))
    if icu_likely and icu_in_d is not None:
        rows.append(("7 ICU admission", min(icu_in_d, stay), max(min(icu_len, stay - icu_in_d), 0.1), COLORS["red"],
                     f"ICU entry about {icu_in_d * 24:.0f} h after admission for {icu_len:.1f} days (medians of similar ICU admissions)", "Median ICU timing"))
    elif p_icu >= 0.1 and icu_in_d is not None:
        rows.append(("7 ICU admission (possible)", min(icu_in_d, stay), max(min(icu_len, stay - icu_in_d), 0.1), "#E2B3AB",
                     f"Possible: {p_icu:.0%} of similar patients had an ICU stay", "Model probability"))
    rows.append(("8 Ward monitoring", 0, stay, COLORS["champagne"], "General ward care and monitoring through the stay", "Whole stay"))
    rows.append(("9 Discharge", max(stay - 0.04, 0), 0.04, COLORS["ink"], f"Estimated discharge after about {stay:.1f} days", "Model median"))
    fig = go.Figure()
    for name, start, length, color, tip, basis in rows:
        fig.add_trace(go.Bar(y=[name], x=[length], base=[start], orientation="h", marker_color=color, showlegend=False,
                             hovertemplate=f"<b>{name[2:]}</b><br>{tip}<extra></extra>"))
    fig.update_yaxes(autorange="reversed", title=None)
    fig.update_xaxes(title="Days since admission", range=[0, max(stay * 1.08, 1)], rangemode="tozero")
    fig.update_layout(barmode="overlay", title="What does the estimated journey look like over time?")
    return style_fig(fig, 56 + 40 * len(rows), legend=False), rows


# ----------------------------------------------------------------------------- page
def render(PQ, OUT, run, generated):
    loaders.require_simulator(PQ)
    pq = str(PQ)
    df = loaders.cohort(pq)
    minimum = engine.MIN_GROUP_ADMISSIONS if len(df) > 2000 else 8
    diseases = engine.available_diseases(df, minimum)
    counts = engine.disease_counts(df)
    D, P, L24 = loaders.drugs(pq), loaders.procedures(pq), loaders.lab24(pq)

    _, right = st.columns([3, 1])
    with right:
        data_basis(OUT, run, generated)

    section("1 · Who is the patient?", "Choose the disease and describe the patient. Only characteristics recorded in the data are offered.")
    c1, c2, c3, c4 = st.columns([1.6, 1, 1, 1.2])
    disease = c1.selectbox("Disease", diseases, key="sim_disease", format_func=lambda g: f"{g} · {int(counts[g]):,} admissions")
    age = c2.slider("Age (years)", 18, 90, 65, key="sim_age", help="Ages above 89 are recorded as 90 in MIMIC-III.")
    sex = c3.radio("Sex", ["Male", "Female"], horizontal=True, key="sim_sex")
    types = [t for t in ["EMERGENCY", "URGENT", "ELECTIVE"] if t in set(df.ADMISSION_TYPE)]
    atype = c4.selectbox("Admission type", types, key="sim_type", format_func=str.title)
    comorb = st.multiselect("Other conditions (comorbidities)", [g for g in COMORBIDITIES if g != disease and counts.get(g, 0) >= minimum], key="sim_comorb",
                            help="Recorded as additional diagnosis groups on the same admission.")
    sub_d = engine.disease_frame(df, disease)
    models = get_models(pq, disease)

    h1, h2 = st.columns([4, 1])
    with h1:
        section("2 · What do the laboratory results show?", f"Set each test usually used for {dname(disease)} to normal or abnormal and watch the rest of the page respond.")
    h2.write("")
    h2.button("Reset scenario", key="sim_reset", on_click=_reset, args=(disease,), width="stretch", help="Sets every test to normal and clears surgery and complication.")
    for i in DISEASE_LABS[disease]:
        _lab_row(i, sub_d, disease)
    k1, k2 = st.columns(2)
    surgery = k1.toggle("A surgical procedure takes place", key="sim_surg", help="Any ICD-9 operation code (01–86) recorded for the admission.")
    comp = k2.toggle("A complication occurs", key="sim_comp", help="Any ICD-9 diagnosis code 996–999 (complications of surgical and medical care).")

    s = engine.Scenario(disease=disease, age=float(age), sex="M" if sex == "Male" else "F", admission_type=atype, comorbidities=list(comorb),
                        labs={i: st.session_state.get(f"sim_lab_{i}") == "Abnormal" for i in DISEASE_LABS[disease]}, surgery=bool(surgery), complication=bool(comp))
    est = models.estimate(s)
    match, relaxed = engine.scenario_filter(df, s)
    pt = engine.pathway_table(match)
    n_abn = sum(s.labs.values())

    section("3 · What route is this patient likely to take?",
            f"The most common route among {len(match):,} recorded admissions with {dname(disease)} that match these choices.")
    if relaxed:
        st.caption("Few admissions matched every choice, so these were not used to select similar admissions: " + ", ".join(relaxed) + ".")
    top = pt.iloc[0]
    st.markdown(f"**Most likely route** · {top.SHARE:.0%} of matching admissions (n={int(top.ADMISSIONS):,})")
    _path_strip(top)
    if n_abn:
        base_m, _ = engine.scenario_filter(df, s.replace(labs={}))
        bpt = engine.pathway_table(base_m)
        if len(bpt):
            st.markdown("**With normal results instead**")
            _path_strip(bpt.iloc[0])
    if len(pt) > 1:
        st.caption("Other common routes: " + " · ".join(f"{r.PATHWAY} ({r.SHARE:.0%})" for r in pt.iloc[1:4].itertuples()))

    section("4 · How long might the stay be?", "Model estimates for this scenario. “Typical” is the median; the range covers the middle half of similar stays.")
    obs = engine.summarise(match)
    kpi_cards([
        ("Hospital stay", f"{est['los']:.1f} days", f"typical range {est['los_q1']:.1f}–{est['los_q3']:.1f} days", "blue"),
        ("ICU stay, if admitted", f"{est['icu_los']:.1f} days", f"typical range {est['icu_los_q1']:.1f}–{est['icu_los_q3']:.1f} days", "red"),
        (("Admissions with an ICU stay" if models.icu_always else "Chance of an ICU stay"), fmt_pct(est["icu_probability"], 0),
         ("every admission in this cohort includes one" if models.icu_always else f"95% interval {est['icu_probability_lo']:.0%}–{est['icu_probability_hi']:.0%}"), "amber"),
        ("Likely discharge", match.OUTCOME.value_counts().index[0].replace("Discharged ", ""), f"{match.OUTCOME.value_counts(normalize=True).iloc[0]:.0%} of similar admissions", "teal"),
    ])
    ls = engine.los_scenarios(models, s)
    st.plotly_chart(_stay_chart(list(ls.SCENARIO), list(ls.HOSPITAL_LOS), list(ls.HOSPITAL_Q1), list(ls.HOSPITAL_Q3)), width="stretch")
    worst = ls.iloc[1:5].sort_values("HOSPITAL_LOS").iloc[-1]
    insight("What this shows", [
        f"For this patient the typical stay is about <b>{est['los']:.1f} days</b>; among {obs['n']:,} similar recorded admissions the median was {obs['los_median']:.1f} days.",
        f"The longest estimated stay among the alternatives is <b>{worst.HOSPITAL_LOS:.1f} days</b> ({worst.SCENARIO.lower()}).",
        f"The model explains {models.los.r2:.0%} of the variation in stays, so individual stays differ widely: read the range, not just the single number."])

    section("5 · Which tests, medications and procedures are likely?", "What was most often recorded for similar admissions.")
    _treatments(match, D, P, L24)

    section("6 · How does the mortality risk change?", "Estimated in-hospital mortality when one factor changes from the baseline patient. Lines show the scenario you built in the last row.")
    ms = engine.mortality_scenarios(models, s)
    st.plotly_chart(_risk_chart(ms), width="stretch")
    mx = ms.iloc[1:-1].sort_values("RISK").iloc[-1]
    insight("What this shows", [
        f"The baseline estimate is <b>{ms.RISK.iloc[0]:.1%}</b>; your scenario is <b>{ms.RISK.iloc[-1]:.1%}</b>.",
        f"The largest increase among the single changes is <b>{mx.SCENARIO.lower()}</b> ({mx.RISK:.1%}). These are statistical associations in {models.mort.n:,} recorded admissions ({models.mort.events:,} deaths)."])
    with st.expander("See the intervals behind these estimates"):
        t = ms.assign(RISK=ms.RISK.map(lambda v: f"{v:.1%}"), INTERVAL=ms.apply(lambda r: f"{r.LO:.1%}–{r.HI:.1%}", axis=1), VS=ms.VS_BASELINE.map(lambda v: f"{v * 100:+.1f} points"))
        st.dataframe(t[["SCENARIO", "RISK", "INTERVAL", "VS"]].rename(columns={"SCENARIO": "Scenario", "RISK": "Estimated risk", "INTERVAL": "95% interval", "VS": "Change from baseline"}), hide_index=True, width="stretch")
    with st.expander("Mortality by time to first ICU stay (observed)"):
        icu_sub = df[df.HAS_ICU == 1]
        in_d = icu_sub[engine.slug(disease)] == 1
        icu_sub = icu_sub[in_d] if in_d.sum() >= 60 else icu_sub
        g = icu_sub.groupby("ICU_TIMING").agg(n=("HADM_ID", "size"), deaths=("DIED", "sum")).reset_index()
        g["Mortality"] = g.deaths / g.n
        g["95% interval"] = [f"{engine.wilson(r.deaths, r.n)[0]:.1%}–{engine.wilson(r.deaths, r.n)[1]:.1%}" for r in g.itertuples()]
        st.dataframe(g.rename(columns={"ICU_TIMING": "ICU timing", "n": "ICU admissions", "deaths": "Deaths"}), hide_index=True, width="stretch",
                     column_config={"Mortality": st.column_config.NumberColumn(format="percent")})
        st.caption("Among admissions with an ICU stay" + (f" and {dname(disease)}" if in_d.sum() >= 60 else "") + ". Admission and ICU entry times are recorded; other treatment start times are not.")

    section("7 · What might the journey look like over time?", "A timeline from the median timings of similar admissions and the estimated stay.")
    fig, rows = _timeline(match, est, s, est["icu_probability"], top.PATH_CARE != "Ward only")
    st.plotly_chart(fig, width="stretch")
    with st.expander("Timeline as a table"):
        st.dataframe(pd.DataFrame([{"Stage": r[0][2:], "Starts (day)": round(r[1], 2), "Lasts (days)": round(r[2], 2), "Basis": r[5], "Detail": r[4]} for r in rows]),
                     hide_index=True, width="stretch")
    st.caption("Estimates summarise recorded admissions and statistical models fitted to them. They are not medical advice.")

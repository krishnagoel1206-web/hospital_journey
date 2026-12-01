"""Disease-centred pages: Disease Intelligence, Clinical Pathways, Treatment Patterns.

All three read the tables written by the 'disease' pipeline stage (parquet/disease) and share one
disease selector, so a diagnosis chosen on one page stays selected on the others. Small per-disease
comparisons (a few thousand admissions) are done here in pandas; everything else is precomputed in Spark.
"""
import math

import altair as alt
import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import streamlit as st

from ui import SERIES, bar, cohort_provenance, kpi_row, naive, read_filtered, read_pq

PAGES = ["Disease Intelligence", "Clinical Pathways", "Treatment Patterns"]
STEP_ORDER = ["Admission", "Ward", "ICU: MICU", "ICU: SICU", "ICU: CCU", "ICU: CSRU", "ICU: TSICU", "ICU: NICU",
              "First lab test", "First medication order", "Discharge: home", "Discharge: other facility",
              "Discharge: hospice", "Death in hospital"]
TERMINAL = ("Discharge: home", "Discharge: other facility", "Discharge: hospice", "Death in hospital")
OBSERVATIONAL = ("These are **observed rates among admissions in the selected patient group**, not treatment effects. Illness "
                 "severity can affect which treatments are recorded (confounding by indication), and a patient must "
                 "survive long enough to receive a treatment at all. A lower rate in one group does not show that its "
                 "treatment works better.")
PATHWAY_TIME_NOTE = (
    "- **Recorded:** admission, care-unit transfer, lab-chart, and discharge timestamps.\n"
    "- **First lab:** uses the earliest lab chart time; if that is before admission, it is shown at admission.\n"
    "- **Prescription start:** the source records a date, not a time. The first order is shown at midday on that date "
    "and bounded to the admission window.\n"
    "- **In-hospital death:** shown at discharge time, not at an exact death time.\n"
    "- Diagnoses and procedures are omitted from pathway steps because their source records have no event timestamp."
)
PATHWAY_TIME_SUMMARY = (
    "Pathway times are a mix of recorded and adjusted values: pre-admission first labs are placed at admission, "
    "date-only prescription starts at midday, and in-hospital death at discharge time."
)


# ----------------------------------------------------------------------------- small statistics
def wilson(k, n, z=1.96):
    """95% Wilson score interval for a proportion."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def pct_ci(k, n):
    lo, hi = wilson(k, n)
    return "n/a" if n == 0 else f"{k / n:.1%} ({lo:.1%}-{hi:.1%})"


def odds_ratio(a, b, c, d):
    """Crude odds ratio with Woolf 95% CI. a,b = events/non-events exposed; c,d = unexposed."""
    if min(a, b, c, d) == 0:
        return None
    o = (a * d) / (b * c)
    se = math.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
    return o, o * math.exp(-1.96 * se), o * math.exp(1.96 * se)


def mantel_haenszel(df, exposed, event, strata):
    """Mantel-Haenszel odds ratio across strata, Robins-Breslow-Greenland 95% CI."""
    R = S = PR = PSQR = QS = 0.0
    used = 0
    for _, g in df.groupby(strata, observed=True):
        n = len(g)
        a = int(((g[exposed] == 1) & (g[event] == 1)).sum())
        b = int(((g[exposed] == 1) & (g[event] == 0)).sum())
        c = int(((g[exposed] == 0) & (g[event] == 1)).sum())
        d = int(((g[exposed] == 0) & (g[event] == 0)).sum())
        if (a + b) == 0 or (c + d) == 0:
            continue                      # stratum has only one group: carries no information
        used += 1
        r, s, p, q = a * d / n, b * c / n, (a + d) / n, (b + c) / n
        R, S, PR, PSQR, QS = R + r, S + s, PR + p * r, PSQR + p * s + q * r, QS + q * s
    if R == 0 or S == 0:
        return None
    o = R / S
    se = math.sqrt(PR / (2 * R * R) + PSQR / (2 * R * S) + QS / (2 * S * S))
    return o, o * math.exp(-1.96 * se), o * math.exp(1.96 * se), used


# ----------------------------------------------------------------------------- data access
@st.cache_data(show_spinner=False)
def by_hadm(path: str, hadms: tuple, columns=None):
    d = ds.dataset(path, format="parquet")
    return naive(d.to_table(filter=ds.field("HADM_ID").isin(list(hadms)), columns=columns).to_pandas())


def disease_tables(D, code):
    return {n: read_filtered(str(D / n), "ICD9_CODE", code) for n in
            ("disease_medications", "disease_procedures", "disease_labs", "disease_secondary_dx", "disease_discharge")}


def pick_disease(D):
    prof = read_pq(str(D / "disease_profile"))
    st.sidebar.markdown("---")
    st.sidebar.markdown("#### Diagnosis focus")
    chapters = ["All chapters"] + sorted(prof.CHAPTER.dropna().unique())
    ch = st.sidebar.selectbox("Diagnosis family", chapters, key="dx_chapter")
    eligible = prof[prof.N_ADMISSIONS >= 5]
    if ch != "All chapters":
        eligible = eligible[eligible.CHAPTER == ch]
    eligible = eligible.sort_values("N_ADMISSIONS", ascending=False)
    if eligible.empty:
        st.warning("No diagnosis in this chapter has 5 or more admissions.")
        st.stop()
    codes = list(eligible.ICD9_CODE)
    label = {r.ICD9_CODE: f"{r.ICD9_CODE} - {r.TITLE or 'no dictionary title'} ({r.N_ADMISSIONS:,} adm.)"
             for r in eligible.itertuples()}
    if st.session_state.get("dx_code") not in codes:
        st.session_state["dx_code"] = st.session_state.get("dx_keep") if st.session_state.get("dx_keep") in codes else codes[0]
    code = st.sidebar.selectbox("Diagnosis (search ICD-9 or label)", codes, format_func=label.get, key="dx_code")
    st.session_state["dx_keep"] = code      # survives pages where the selector is not shown
    st.sidebar.caption(f"{len(codes):,} diagnoses with 5+ admissions. A diagnosis counts when its ICD-9 code is "
                       "recorded for the admission in any position.")
    return prof, prof[prof.ICD9_CODE == code].iloc[0]


def render(view, PQ, full):
    D = PQ / "disease"
    if not (D / "disease_profile").exists():
        st.error("Disease tables not found. Run: `python run_pipeline.py --data ... --out outputs/<run> --stage disease`")
        st.stop()
    prof, p = pick_disease(D)
    code = p.ICD9_CODE
    st.markdown(f"### {code} · {p.LONG_TITLE or p.TITLE or 'no dictionary title'}")
    st.caption(f"ICD-9 chapter: {p.CHAPTER} · recorded in {p.N_ADMISSIONS:,} admissions of {p.N_PATIENTS:,} patients "
               f"· first-listed (primary) diagnosis in {p.N_AS_PRIMARY:,}")
    dxa = read_filtered(str(D / "dx_admission"), "ICD9_CODE", code)
    if view == "Disease Intelligence":
        disease_intelligence(D, prof, p, dxa, full)
    elif view == "Clinical Pathways":
        clinical_pathways(D, p, dxa)
    else:
        treatment_patterns(D, p, dxa)


# ============================================================================= DISEASE INTELLIGENCE
def disease_intelligence(D, prof, p, dxa, full):
    code = p.ICD9_CODE
    t = disease_tables(D, code)
    base_mort, base_los = full.HOSPITAL_EXPIRE_FLAG.mean(), full.HOSP_LOS_DAYS.median()
    st.markdown("### Diagnosis snapshot")
    kpi_row([("Admissions", f"{p.N_ADMISSIONS:,}"), ("Patients", f"{p.N_PATIENTS:,}"),
             ("Median hospital stay", f"{p.MEDIAN_LOS_DAYS:.1f} days"),
             ("ICU admission rate", f"{p.ICU_RATE:.1%}"), ("In-hospital mortality", f"{p.MORTALITY:.1%}")])
    st.caption(f"Patient-group comparison: mortality {base_mort:.1%}; median hospital stay {base_los:.1f} days. "
               f"This diagnosis's mortality 95% interval: {pct_ci(int(p.N_DEATHS), int(p.N_ADMISSIONS))}. "
               f"Recorded 30-day readmission among discharged admissions: {p.READMIT_30D_RATE:.1%}" if pd.notna(p.READMIT_30D_RATE) else
               f"Patient-group comparison: mortality {base_mort:.1%}; median hospital stay {base_los:.1f} days.")
    st.caption("Start with the diagnosis profile, review its recorded clinical data, then inspect matching admissions or related patterns.")
    tabs = st.tabs(["Diagnosis profile", "Clinical records", "Related patterns", "Matching admissions"])
    with tabs[0]:
        profile_tab, los_tab = st.tabs(["Profile", "Length of stay"])
    with tabs[1]:
        medications_tab, procedures_tab, labs_tab = st.tabs(["Medications", "Procedures", "Lab tests"])
    with tabs[2]:
        co_diagnosis_tab, relationship_tab = st.tabs(["Co-recorded diagnoses", "Relationship graph"])

    with profile_tab:
        c1, c2 = st.columns([1, 1])
        rows = [("Admissions with this diagnosis", f"{p.N_ADMISSIONS:,}"), ("Unique patients", f"{p.N_PATIENTS:,}"),
                ("Mean age", f"{p.MEAN_AGE:.1f}"), ("Female", f"{p.SHARE_FEMALE:.1%}"),
                ("Hospital LOS, mean / median (IQR)", f"{p.MEAN_LOS_DAYS:.1f} / {p.MEDIAN_LOS_DAYS:.1f} "
                                                      f"({p.P25_LOS_DAYS:.1f}-{p.P75_LOS_DAYS:.1f}) days"),
                ("Admissions with an ICU stay", f"{p.N_ICU_ADMISSIONS:,} ({p.ICU_RATE:.1%})"),
                ("ICU LOS, mean / median (ICU admissions)", f"{p.MEAN_ICU_LOS_DAYS:.1f} / {p.MEDIAN_ICU_LOS_DAYS:.1f} days"
                 if pd.notna(p.MEAN_ICU_LOS_DAYS) else "n/a"),
                ("In-hospital deaths", f"{p.N_DEATHS:,} of {p.N_ADMISSIONS:,} = {pct_ci(int(p.N_DEATHS), int(p.N_ADMISSIONS))}"),
                ("Median days from admission to death", f"{p.MEDIAN_DAYS_TO_DEATH:.1f}" if pd.notna(p.MEDIAN_DAYS_TO_DEATH) else "n/a"),
                ("Readmitted within 30 days", f"{p.N_READMIT_30D:,} of {p.N_DISCHARGED_ALIVE:,} discharged alive = "
                                              f"{pct_ci(int(p.N_READMIT_30D), int(p.N_DISCHARGED_ALIVE))}")]
        c1.dataframe(pd.DataFrame(rows, columns=["Measure", "Value"]), hide_index=True, width="stretch")
        dis = t["disease_discharge"].sort_values("N_ADMISSIONS", ascending=False)
        if not dis.empty:
            c2.altair_chart(bar(dis.head(10), alt.X("SHARE:Q", axis=alt.Axis(format="%"), title="share of admissions"),
                                "DISCHARGE_LOCATION:N", "Discharge outcomes",
                                tooltip=["DISCHARGE_LOCATION", "N_ADMISSIONS", alt.Tooltip("SHARE:Q", format=".1%"),
                                         "MEDIAN_LOS_DAYS"]), width="stretch")
        with st.expander("Definitions and limits"):
            st.markdown(
                "- **Diagnosis**: ICD-9 billing code assigned at discharge; any position counts. One admission has many "
                "codes, so outcomes belong to the admission, not to this diagnosis alone.\n"
                "- **Hospital LOS**: discharge time minus admission time. Discharge is not the same as recovery.\n"
                "- **ICU LOS**: sum of the admission's ICU stays, among admissions with at least one.\n"
                "- **Mortality**: death during the admission (HOSPITAL_EXPIRE_FLAG). Intervals are 95% Wilson intervals.\n"
                "- **30-day readmission**: the same patient's next admission starts within 30 days of discharge, among "
                "admissions discharged alive. Admissions to other hospitals are not visible.\n"
                "- MIMIC-III is historical, de-identified data from one hospital's ICU patients, with dates shifted "
                "per patient. It is not real-time data.")
        st.download_button("Download research summary (Markdown)",
                           summary_md(p, t, base_mort, base_los, cohort_provenance(D.parent.parent)),
                           file_name=f"disease_{code}_summary.md")

    def item_tab(tab, df, name_col, title, extra_cols, note):
        with tab:
            if df.empty:
                st.info("No records for this diagnosis.")
                return
            order = st.radio("Rank by", ["Frequency", "Lift (how specific to this diagnosis)"], horizontal=True,
                             key=f"rank_{title}")
            d = df.sort_values("N_ADMISSIONS", ascending=False)
            if order.startswith("Lift"):
                d = d[d.N_ADMISSIONS >= max(5, 0.02 * p.N_ADMISSIONS)].sort_values("LIFT", ascending=False)
            c1, c2 = st.columns([1, 1])
            top = d.head(15)
            c1.altair_chart(bar(top, alt.X("SHARE:Q", axis=alt.Axis(format="%"), title="share of this diagnosis's admissions"),
                                f"{name_col}:N", f"{title}: share of admissions", sort=list(top[name_col]),
                                tooltip=[name_col, "N_ADMISSIONS", "N_PATIENTS", alt.Tooltip("SHARE:Q", format=".1%"),
                                         alt.Tooltip("OVERALL_SHARE:Q", format=".1%", title="share of all admissions"), "LIFT"]),
                            width="stretch")
            c2.altair_chart(bar(top, alt.X("LIFT:Q", title="lift (1 = as common as in all admissions)"), f"{name_col}:N",
                                f"{title}: lift", color=SERIES[1], sort=list(top[name_col]),
                                tooltip=[name_col, "LIFT", "N_ADMISSIONS"]), width="stretch")
            cols = [c for c in extra_cols + ["N_ADMISSIONS", "N_PATIENTS", "SHARE", "OVERALL_SHARE", "LIFT", "MORTALITY",
                                             "MEDIAN_LOS_DAYS", "MEAN_ICU_LOS_DAYS"] if c in d.columns]
            st.dataframe(d[cols], hide_index=True, width="stretch")
            st.caption(note)

    freq_note = ("**Share** = how often it is recorded with this diagnosis. **Lift** = share here / share in all "
                 "admissions; near 1 means it is common everywhere, not tied to this diagnosis. Mortality and LOS are "
                 "observed in admissions that have both; they say nothing about effectiveness. " + OBSERVATIONAL)
    item_tab(medications_tab, t["disease_medications"], "DRUG", "Medications", ["DRUG"],
             "Medications are prescription orders (PRESCRIPTIONS), not confirmed administrations. " + freq_note)
    px = t["disease_procedures"].copy()
    if not px.empty:
        px["PROCEDURE"] = px.PROC_CODE + " " + px.PROC_TITLE.fillna("(no dictionary title)")
    item_tab(procedures_tab, px, "PROCEDURE", "Procedures", ["PROC_CODE", "PROC_TITLE", "PROC_CHAPTER"],
             "ICD-9 procedure codes with titles from D_ICD_PROCEDURES; the body-system group is the ICD-9-CM chapter "
             "of the code. Surgical / non-surgical is not classified (needs an external procedure-class file). "
             "A procedure being common here does not mean a patient with this diagnosis needs it. " + freq_note)

    with labs_tab:
        lab = t["disease_labs"].copy()
        if lab.empty:
            st.info("No lab records for this diagnosis.")
        else:
            share_columns = ["ABNORMAL_EVENT_SHARE", "SHARE_ADM_WITH_ABNORMAL",
                             "MORTALITY_IF_ABNORMAL", "MORTALITY_IF_NORMAL"]
            lab[share_columns] = lab[share_columns].astype(float)
            lab = lab.sort_values("N_ADMISSIONS", ascending=False)
            st.caption("Lab summaries show test counts and recorded flags, not numeric result values, units, or time trends.")
            top = lab.head(15)
            c1, c2 = st.columns(2)
            c1.altair_chart(bar(top, alt.X("MEAN_TESTS_PER_ADMISSION:Q", title="mean tests per admission"), "LAB:N",
                                "Most frequent lab tests", sort=list(top.LAB),
                                tooltip=["LAB", "FLUID", "N_ADMISSIONS", "N_TEST_EVENTS", "MEAN_TESTS_PER_ADMISSION",
                                         "MEDIAN_TESTS_PER_ADMISSION"]), width="stretch")
            abnormal_min_admissions = max(5, 0.1 * p.N_ADMISSIONS)
            ab = lab[lab.N_ADMISSIONS >= abnormal_min_admissions].sort_values(
                "SHARE_ADM_WITH_ABNORMAL", ascending=False).head(15)
            c2.altair_chart(bar(
                ab,
                alt.X("SHARE_ADM_WITH_ABNORMAL:Q", axis=alt.Axis(format=".1%"),
                      title="share of admissions with this test flagged abnormal"),
                "LAB:N", "Admissions with a flagged result", color=SERIES[1], sort=list(ab.LAB),
                tooltip=["LAB",
                         alt.Tooltip("N_ADMISSIONS:Q", format=",", title="admissions with this test"),
                         alt.Tooltip("SHARE_ADM_WITH_ABNORMAL:Q", format=".1%",
                                                title="admissions with a flagged result"),
                         alt.Tooltip("ABNORMAL_EVENT_SHARE:Q", format=".1%",
                                                title="share of test events flagged abnormal"),
                         alt.Tooltip("MORTALITY_IF_ABNORMAL:Q", format=".1%",
                                                title="observed mortality, flagged"),
                         alt.Tooltip("MORTALITY_IF_NORMAL:Q", format=".1%",
                                                title="observed mortality, no flagged result")]), width="stretch")
            st.dataframe(lab[["LAB", "FLUID", "N_ADMISSIONS", "N_PATIENTS", "N_TEST_EVENTS", "MEAN_TESTS_PER_ADMISSION",
                              "MEDIAN_TESTS_PER_ADMISSION", "N_ABNORMAL_EVENTS", "ABNORMAL_EVENT_SHARE",
                              "SHARE_ADM_WITH_ABNORMAL", "MORTALITY_IF_ABNORMAL", "MORTALITY_IF_NORMAL", "LIFT"]],
                         hide_index=True, width="stretch")
            st.caption(f"The abnormal-results chart includes lab tests recorded in at least "
                       f"{abnormal_min_admissions:.0f} admissions with this diagnosis.")
            st.caption("Admissions with a flagged result is calculated among admissions with that test; abnormal event "
                       "share is flagged test events divided by all test events. 'Abnormal' is the source lab's "
                       "reference-range flag, not a derived threshold or critical-value alert. Mortality columns are "
                       "observed hospital mortality among admissions with that lab and at least one vs no flagged "
                       "result (blank when a group is empty); these comparisons are descriptive, not risk estimates "
                       "or treatment effects.")

    sec = t["disease_secondary_dx"].copy()
    if not sec.empty:
        sec["DIAGNOSIS"] = sec.OTHER_CODE + " " + sec.OTHER_TITLE.fillna("(no dictionary title)")
    item_tab(co_diagnosis_tab, sec, "DIAGNOSIS", "Co-recorded diagnoses", ["OTHER_CODE", "OTHER_TITLE", "OTHER_CHAPTER"],
             "Diagnoses coded in the same admission. Codes carry no time, so this cannot tell a complication from a "
             "pre-existing condition, and co-occurrence is not causation. " + freq_note)

    with relationship_tab:
        relationship_graph(D, p, dxa, t)
    with los_tab:
        length_of_stay(prof, p, dxa)
    with tabs[3]:
        patients_and_journeys(D, p, dxa)


def summary_md(p, t, base_mort, base_los, provenance):
    def top(df, col, n=10):
        if df.empty:
            return "_none recorded_\n"
        d = df.sort_values("N_ADMISSIONS", ascending=False).head(n)
        return "\n".join(f"| {getattr(r, col)} | {r.N_ADMISSIONS:,} | {r.SHARE:.1%} | {r.LIFT:.2f} |" for r in d.itertuples()) + "\n"
    head = "| Item | Admissions | Share | Lift |\n|---|---|---|---|\n"
    px, sec = t["disease_procedures"].copy(), t["disease_secondary_dx"].copy()
    if not px.empty:
        px["P"] = px.PROC_CODE + " " + px.PROC_TITLE.fillna("")
    if not sec.empty:
        sec["S"] = sec.OTHER_CODE + " " + sec.OTHER_TITLE.fillna("")
    return (f"# {p.ICD9_CODE} - {p.LONG_TITLE or p.TITLE}\n\nICD-9 chapter: {p.CHAPTER}\n\n"
            f"- Admissions: {p.N_ADMISSIONS:,} (patients: {p.N_PATIENTS:,}; first-listed diagnosis in {p.N_AS_PRIMARY:,})\n"
            f"- Hospital LOS: mean {p.MEAN_LOS_DAYS:.1f}, median {p.MEDIAN_LOS_DAYS:.1f} (IQR {p.P25_LOS_DAYS:.1f}-{p.P75_LOS_DAYS:.1f}) days; "
            f"all admissions median {base_los:.1f}\n"
            f"- ICU: {p.ICU_RATE:.1%} of admissions; ICU LOS mean {p.MEAN_ICU_LOS_DAYS}, median {p.MEDIAN_ICU_LOS_DAYS} days\n"
            f"- In-hospital mortality: {pct_ci(int(p.N_DEATHS), int(p.N_ADMISSIONS))}; all admissions {base_mort:.1%}\n"
            f"- 30-day readmission (discharged alive): {pct_ci(int(p.N_READMIT_30D), int(p.N_DISCHARGED_ALIVE))}\n\n"
            f"**Data provenance:** {provenance}\n\n"
            f"## Most frequent medications (orders)\n{head}{top(t['disease_medications'], 'DRUG')}\n"
            f"## Most frequent procedures\n{head}{top(px, 'P') if not px.empty else '_none recorded_'}\n"
            f"## Most frequent lab tests\n{head}{top(t['disease_labs'], 'LAB')}\n"
            f"## Most frequent co-recorded diagnoses\n{head}{top(sec, 'S') if not sec.empty else '_none recorded_'}\n"
            "## Notes\nObserved rates in the selected patient group. Share = frequency; lift = share relative to "
            "all admissions. Neither is evidence of treatment effect. Discharge is not recovery.\n")


# ----------------------------------------------------------------------------- relationship graph
def relationship_graph(D, p, dxa, t):
    st.markdown("**Diagnosis → medications → procedures → lab tests → outcome.** Line width = share of this "
                "diagnosis's admissions that have both ends. Click a node (or pick it below) for its numbers.")
    c1, c2 = st.columns([1, 2])
    by = c1.radio("Choose nodes by", ["Frequency", "Lift"], horizontal=True, key="graph_by")
    n_nodes = c2.slider("Nodes per column", 4, 10, 7, key="graph_n")
    hadms = tuple(sorted(dxa.HADM_ID))
    n = len(hadms)
    died = set(dxa.HADM_ID[dxa.HOSPITAL_EXPIRE_FLAG == 1])

    def choose(df, min_share=0.03):
        if df.empty:
            return df
        d = df[df.SHARE >= min_share] if by == "Lift" else df
        return d.sort_values("LIFT" if by == "Lift" else "N_ADMISSIONS", ascending=False).head(n_nodes)
    med, prc, lab = choose(t["disease_medications"]), choose(t["disease_procedures"]), choose(t["disease_labs"])
    drugs = by_hadm(str(D / "admission_drugs"), hadms, ["HADM_ID", "DRUG"])
    procs = by_hadm(str(D / "admission_procedures"), hadms, ["HADM_ID", "PROC_CODE"])
    labs = by_hadm(str(D / "admission_labs"), hadms, ["HADM_ID", "LAB"])
    sets = {}
    for layer, df, col, src, scol in ((1, med, "DRUG", drugs, "DRUG"), (2, prc, "PROC_CODE", procs, "PROC_CODE"),
                                      (3, lab, "LAB", labs, "LAB")):
        for r in df.itertuples():
            key = getattr(r, col)
            label = key if layer != 2 else f"{r.PROC_CODE} {r.PROC_TITLE or ''}".strip()
            sets[(layer, label)] = (set(src.HADM_ID[src[scol] == key]), r)
    nodes = [{"id": "L0", "layer": 0, "label": f"{p.ICD9_CODE} {p.TITLE or ''}".strip(), "kind": "Diagnosis", "n": n,
              "share": 1.0, "lift": None, "mortality": float(p.MORTALITY), "median_los": float(p.MEDIAN_LOS_DAYS)}]
    members = {"L0": set(hadms)}
    kinds = {1: "Medication", 2: "Procedure", 3: "Lab test"}
    for (layer, label), (s, r) in sets.items():
        nid = f"L{layer}:{label}"
        members[nid] = s
        nodes.append({"id": nid, "layer": layer, "label": label, "kind": kinds[layer], "n": len(s), "share": len(s) / n,
                      "lift": float(r.LIFT), "mortality": float(r.MORTALITY), "median_los": float(r.MEDIAN_LOS_DAYS)})
    for nid, label, s in (("L4:surv", "Discharged alive", set(hadms) - died), ("L4:died", "Died in hospital", died)):
        members[nid] = s
        sub = dxa[dxa.HADM_ID.isin(s)]
        nodes.append({"id": nid, "layer": 4, "label": label, "kind": "Outcome", "n": len(s), "share": len(s) / n,
                      "lift": None, "mortality": 1.0 if nid.endswith("died") else 0.0,
                      "median_los": float(sub.HOSP_LOS_DAYS.median()) if len(sub) else None})
    nd = pd.DataFrame(nodes)
    present = sorted(nd.layer.unique())
    nd["x"] = nd.layer.map({l: i for i, l in enumerate(present)})
    nd["y"] = nd.groupby("layer").cumcount() - (nd.groupby("layer").layer.transform("size") - 1) / 2
    edges = []
    for a, b in zip(present[:-1], present[1:]):
        for s in nd[nd.layer == a].itertuples():
            cand = [(len(members[s.id] & members[e.id]), e) for e in nd[nd.layer == b].itertuples()]
            cand = sorted([c for c in cand if c[0] > 0], key=lambda c: -c[0])
            keep = cand if (a == 0 or b == 4) else cand[:3]
            for k, e in keep:
                edges.append({"edge": f"{s.id}|{e.id}", "from": s.label, "to": e.label, "both": k, "share": k / n,
                              "x": s.x, "y": s.y, "x2": e.x, "y2": e.y})
    ed = pd.DataFrame(edges)
    xs = alt.X("x:Q", axis=None, scale=alt.Scale(domain=[-0.25, len(present) - 0.35]))
    ys = alt.Y("y:Q", axis=None, scale=alt.Scale(domain=[nd.y.max() + 0.7, nd.y.min() - 0.9]))
    color = alt.Color("kind:N", scale=alt.Scale(domain=["Diagnosis", "Medication", "Procedure", "Lab test", "Outcome"],
                                                range=SERIES[:5]), legend=alt.Legend(title=None, orient="top"))
    sel = alt.selection_point(name="node", fields=["id"], on="click")
    layers = []
    if not ed.empty:
        layers.append(alt.Chart(ed).mark_rule(opacity=0.3, color="#8a8a8a").encode(
            x=xs, y=ys, x2="x2:Q", y2="y2:Q",
            strokeWidth=alt.StrokeWidth("share:Q", scale=alt.Scale(domain=[0, 1], range=[0.4, 7]), legend=None),
            tooltip=["from", "to", alt.Tooltip("both:Q", title="admissions with both"),
                     alt.Tooltip("share:Q", format=".1%", title="share of diagnosis admissions")]))
    pts = alt.Chart(nd).mark_circle(stroke="white", strokeWidth=2).encode(
        x=xs, y=ys, color=color,
        size=alt.Size("share:Q", scale=alt.Scale(domain=[0, 1], range=[90, 900]), legend=None),
        opacity=alt.condition(sel, alt.value(1.0), alt.value(0.45)),
        tooltip=["kind", "label", alt.Tooltip("n:Q", title="admissions", format=","),
                 alt.Tooltip("share:Q", format=".1%"), alt.Tooltip("lift:Q", format=".2f"),
                 alt.Tooltip("mortality:Q", format=".1%", title="observed mortality"),
                 alt.Tooltip("median_los:Q", format=".1f", title="median LOS (days)")]).add_params(sel)
    nd["short"] = nd.label.str.slice(0, 26)
    txt = alt.Chart(nd).mark_text(align="left", dx=14, dy=-9, fontSize=11).encode(x=xs, y=ys, text="short:N")
    chart = alt.layer(*layers, pts, txt).properties(height=max(360, 62 * int(nd.groupby("layer").size().max())))
    picked = None
    try:
        ev = st.altair_chart(chart, width="stretch", on_select="rerun", key=f"graph_{p.ICD9_CODE}")
        pts_sel = (ev or {}).get("selection", {}).get("node", [])
        if pts_sel:
            picked = pts_sel[0].get("id")
    except Exception:                       # selection not supported for this chart: fall back to the picker
        st.altair_chart(chart, width="stretch")
    ids = list(nd.id)
    labels = dict(zip(nd.id, nd.kind + ": " + nd.label))
    choice = st.selectbox("Node", ids, index=ids.index(picked) if picked in ids else 0, format_func=labels.get,
                          key=f"node_{p.ICD9_CODE}_{picked}")
    r = nd[nd.id == choice].iloc[0]
    kpi_row([("Admissions", f"{int(r.n):,}"), ("Share of diagnosis admissions", f"{r.share:.1%}"),
             ("Lift vs all admissions", f"{r.lift:.2f}" if pd.notna(r.lift) else "n/a"),
             ("Observed mortality", f"{r.mortality:.1%}" if pd.notna(r.mortality) else "n/a"),
             ("Median hospital LOS", f"{r.median_los:.1f} d" if pd.notna(r.median_los) else "n/a")])
    if not ed.empty:
        con = ed[(ed["from"] == r.label) | (ed["to"] == r.label)].copy()
        con["connected to"] = np.where(con["from"] == r.label, con["to"], con["from"])
        st.dataframe(con[["connected to", "both", "share"]].rename(columns={"both": "admissions with both",
                     "share": "share of diagnosis admissions"}).sort_values("admissions with both", ascending=False),
                     hide_index=True, width="stretch")
    st.caption("Node size and line width show **frequency** only. Lift shows statistical association with the "
               "diagnosis. Neither shows effectiveness: the most used medication is not thereby the best one. "
               "Between medication, procedure and lab columns only each node's three strongest links are drawn.")


# ----------------------------------------------------------------------------- length of stay
def length_of_stay(prof, p, dxa):
    d = dxa.copy()
    d["Outcome"] = np.where(d.HOSPITAL_EXPIRE_FLAG == 1, "Died in hospital", "Discharged alive")
    cap = float(d.HOSP_LOS_DAYS.quantile(0.99))
    hospital_hist = d[d.HOSP_LOS_DAYS <= cap]
    hospital_tail = int((d.HOSP_LOS_DAYS > cap).sum())
    oc = alt.Color("Outcome:N", scale=alt.Scale(domain=["Discharged alive", "Died in hospital"], range=[SERIES[0], SERIES[1]]),
                   legend=alt.Legend(orient="top", title=None))
    c1, c2 = st.columns(2)
    c1.altair_chart(alt.Chart(hospital_hist).mark_bar(cornerRadiusEnd=3).encode(
        x=alt.X("HOSP_LOS_DAYS:Q", bin=alt.Bin(maxbins=40),
                title="hospital LOS, admission to discharge or death (days)"),
        y=alt.Y("count():Q", title="admissions", stack=True), color=oc,
        tooltip=["Outcome", alt.Tooltip("count():Q", title="admissions", format=",")])
        .properties(title=f"Hospital LOS through P99 ({cap:.1f} days)", height=280), width="stretch")
    icu = d[d.N_ICU_STAYS > 0]
    if not icu.empty:
        icap = float(icu.ICU_LOS_DAYS.quantile(0.99))
        icu_hist = icu[icu.ICU_LOS_DAYS <= icap]
        icu_tail = int((icu.ICU_LOS_DAYS > icap).sum())
        c2.altair_chart(alt.Chart(icu_hist).mark_bar(cornerRadiusEnd=3).encode(
            x=alt.X("ICU_LOS_DAYS:Q", bin=alt.Bin(maxbins=40), title="total ICU days per admission"),
            y=alt.Y("count():Q", title="admissions with an ICU stay", stack=True), color=oc,
            tooltip=["Outcome", alt.Tooltip("count():Q", title="admissions", format=",")])
            .properties(title=f"Total ICU LOS per admission through P99 ({icap:.1f} days)", height=280), width="stretch")
        icu_note = (f"ICU: {len(icu_hist):,} of {len(icu):,} admissions with an ICU stay shown through P99 "
                    f"({icap:.1f} days); {icu_tail:,} above P99 are omitted from that histogram.")
    else:
        c2.info("No admissions with an ICU stay for this diagnosis.")
        icu_note = "No admissions with an ICU stay are available for this diagnosis."
    st.caption(f"Hospital: {len(hospital_hist):,} of {len(d):,} admissions shown through P99 ({cap:.1f} days); "
               f"{hospital_tail:,} above P99 are omitted from that histogram. {icu_note} "
               "The summary table and box plot use uncapped LOS values.")
    by = st.radio("Box plots by", ["Outcome", "AGE_GROUP", "GENDER", "ADMISSION_TYPE"], horizontal=True, key="los_by")
    st.altair_chart(alt.Chart(d).mark_boxplot(extent=1.5, size=22, color=SERIES[0], outliers={"size": 6, "opacity": 0.3}).encode(
        x=alt.X("HOSP_LOS_DAYS:Q", title="hospital LOS (days)", scale=alt.Scale(type="symlog")),
        y=alt.Y(f"{by}:N", title=None)).properties(height=max(140, 46 * d[by].nunique()),
                                                    title=f"Hospital LOS by {by.replace('_', ' ').lower()} (all admissions; symlog axis)"),
        width="stretch")
    g = d.groupby(by, observed=True).agg(admissions=("HADM_ID", "size"), mean_los=("HOSP_LOS_DAYS", "mean"),
                                         median_los=("HOSP_LOS_DAYS", "median"), mean_icu_los=("ICU_LOS_DAYS", "mean"),
                                         mortality=("HOSPITAL_EXPIRE_FLAG", "mean")).round(3).reset_index()
    g = g.rename(columns={
        by: by.replace("_", " ").title(),
        "admissions": "Admissions",
        "mean_los": "Mean hospital LOS (days)",
        "median_los": "Median hospital LOS (days)",
        "mean_icu_los": "Mean total ICU days per admission",
        "mortality": "In-hospital mortality",
    })
    st.dataframe(g, hide_index=True, width="stretch")
    st.caption("The box shows the median and interquartile range; whiskers extend 1.5 IQR, and outlying admissions "
               "remain visible as points. The symlog axis compresses the long-stay tail for readability; no values "
               "are capped in the box plot or group summaries.")
    peers = prof[(prof.CHAPTER == p.CHAPTER) & (prof.N_ADMISSIONS >= max(5, 0.01 * prof.N_ADMISSIONS.max()))] \
        .sort_values("N_ADMISSIONS", ascending=False).head(15).copy()
    if p.ICD9_CODE not in set(peers.ICD9_CODE):
        peers = pd.concat([peers, prof[prof.ICD9_CODE == p.ICD9_CODE]])
    peers["DIAGNOSIS"] = peers.ICD9_CODE + " " + peers.TITLE.fillna("")
    peers["Selected"] = np.where(peers.ICD9_CODE == p.ICD9_CODE, "this diagnosis", "same chapter")
    peers = peers.sort_values("MEDIAN_LOS_DAYS", ascending=False)
    st.altair_chart(alt.Chart(peers).mark_bar(cornerRadiusEnd=4).encode(
        x=alt.X("MEDIAN_LOS_DAYS:Q", title="median hospital LOS (days)"),
        y=alt.Y("DIAGNOSIS:N", sort=list(peers.DIAGNOSIS), title=None),
        color=alt.Color("Selected:N", scale=alt.Scale(domain=["this diagnosis", "same chapter"], range=[SERIES[1], SERIES[0]]),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=["DIAGNOSIS", "N_ADMISSIONS", "MEDIAN_LOS_DAYS", "MEAN_LOS_DAYS", "P25_LOS_DAYS", "P75_LOS_DAYS",
                 "MEDIAN_ICU_LOS_DAYS", alt.Tooltip("MORTALITY:Q", format=".1%")])
        .properties(title=f"Median hospital LOS: most common diagnoses in '{p.CHAPTER}'", height=max(200, 24 * len(peers))),
        width="stretch")
    st.caption("Length of stay is the time from admission to discharge or death. Discharge (often to another "
               "facility) does not mean recovery or cure, so no 'cure duration' is reported.")


# ----------------------------------------------------------------------------- patients and journeys
def patients_and_journeys(D, p, dxa):
    st.markdown("#### Matching admissions")
    st.caption(f"Admissions where ICD-9 {p.ICD9_CODE} is recorded in any diagnosis position. Filter the list, compare journeys, or open one in **Patient Journey**.")
    c1, c2, c3, c4 = st.columns(4)
    ages = c1.multiselect("Age group", sorted(dxa.AGE_GROUP.unique()), key="pj_age")
    gender = c2.multiselect("Gender", sorted(dxa.GENDER.dropna().unique()), key="pj_gender")
    outcome = c3.selectbox("Outcome", ["All", "Discharged alive", "Died in hospital"], key="pj_out")
    primary = c4.checkbox("First-listed diagnosis only", key="pj_primary")
    d = dxa
    if ages:
        d = d[d.AGE_GROUP.isin(ages)]
    if gender:
        d = d[d.GENDER.isin(gender)]
    if outcome != "All":
        d = d[d.HOSPITAL_EXPIRE_FLAG == (1 if outcome.startswith("Died") else 0)]
    if primary:
        d = d[d.IS_PRIMARY == 1]
    d = d.sort_values("ADMITTIME")
    st.caption(f"{len(d):,} admissions of {d.SUBJECT_ID.nunique():,} patients match. IDs are local to this patient group and intended only for linking records within this output.")
    if len(d) > 2000:
        st.caption("The table and admission picker show the first 2,000 matching admissions in admission-date order. Use filters to narrow the results.")
    show = d[["SUBJECT_ID", "HADM_ID", "ADMITTIME", "AGE", "GENDER", "ADMISSION_TYPE", "IS_PRIMARY", "N_DIAGNOSES",
              "HOSP_LOS_DAYS", "ICU_LOS_DAYS", "HOSPITAL_EXPIRE_FLAG", "READMIT_30D", "DISCHARGE_LOCATION"]]
    st.dataframe(show.head(2000), hide_index=True, width="stretch", height=260)
    if d.empty:
        return
    lab = {r.HADM_ID: f"{r.HADM_ID} · patient {r.SUBJECT_ID} · {r.AGE:.0f}{r.GENDER} · LOS {r.HOSP_LOS_DAYS:.1f} d · "
                      f"{'died' if r.HOSPITAL_EXPIRE_FLAG == 1 else 'alive'}" for r in d.head(2000).itertuples()}
    c1, c2 = st.columns([3, 1])
    one = c1.selectbox("Open an admission in Patient Journey", list(lab), format_func=lab.get, key=f"pj_open_{p.ICD9_CODE}")
    c2.write("")
    c2.write("")
    if c2.button("Open journey", key="pj_go"):
        row = d[d.HADM_ID == one].iloc[0]
        st.session_state["_goto"] = (int(row.SUBJECT_ID), int(one))
        st.rerun()

    st.markdown("#### Compare journeys")
    default = list(lab)[:2]
    pick = st.multiselect("Admissions to compare (2 to 4)", list(lab), default=default, format_func=lab.get,
                          max_selections=4, key=f"pj_cmp_{p.ICD9_CODE}")
    if len(pick) < 2:
        st.info("Choose at least two admissions.")
        return
    hadms = tuple(sorted(int(h) for h in pick))
    steps = by_hadm(str(D / "admission_steps"), hadms).sort_values(["HADM_ID", "STEP_NO"])
    drugs = by_hadm(str(D / "admission_drugs"), hadms, ["HADM_ID", "DRUG"])
    procs = by_hadm(str(D / "admission_procedures"), hadms, ["HADM_ID", "PROC_CODE", "PROC_TITLE"])
    procs["PROC"] = procs.PROC_CODE + " " + procs.PROC_TITLE.fillna("")
    labs = by_hadm(str(D / "admission_labs"), hadms, ["HADM_ID", "LAB", "N_ABNORMAL"])
    rows = []
    for h in pick:
        r = d[d.HADM_ID == h].iloc[0]
        s = steps[steps.HADM_ID == h]
        rows.append({"Admission": str(h), "Age": round(r.AGE), "Gender": r.GENDER, "Admission type": r.ADMISSION_TYPE,
                     "Hospital LOS (d)": round(r.HOSP_LOS_DAYS, 1), "ICU LOS (d)": round(r.ICU_LOS_DAYS, 1),
                     "ICU stays": int(r.N_ICU_STAYS), "Outcome": "died in hospital" if r.HOSPITAL_EXPIRE_FLAG == 1 else
                     f"discharged: {r.DISCHARGE_LOCATION}", "Diagnoses": int(r.N_DIAGNOSES),
                     "Distinct drugs": int((drugs.HADM_ID == h).sum()), "Procedures": int((procs.HADM_ID == h).sum()),
                     "Lab tests with abnormal result": int(((labs.HADM_ID == h) & (labs.N_ABNORMAL > 0)).sum()),
                     "Pathway": " > ".join(s.STEP)})
    st.dataframe(pd.DataFrame(rows).set_index("Admission").T.astype(str), width="stretch")
    steps["Admission"] = steps.HADM_ID.astype(str)
    steps["DAYS"] = steps.HOURS_SINCE_ADMIT.astype(float) / 24
    used = [s for s in STEP_ORDER if s in set(steps.STEP)] + sorted(set(steps.STEP) - set(STEP_ORDER))
    base = alt.Chart(steps).encode(x=alt.X("DAYS:Q", title="days since admission"), y=alt.Y("Admission:N", title=None))
    st.altair_chart((base.mark_line(color="#c9c9c9", strokeWidth=2).encode(detail="Admission:N")
                     + base.mark_point(filled=True, size=110, opacity=0.9).encode(
                         color=alt.Color("STEP:N", sort=used, legend=alt.Legend(orient="top", title=None, columns=5)),
                         shape=alt.Shape("STEP:N", sort=used, legend=None),
                         tooltip=["Admission", "STEP", "STEP_TIME", alt.Tooltip("DAYS:Q", format=".2f")]))
                    .properties(height=70 + 46 * len(pick), title="Pathway steps over time"), width="stretch")
    st.caption(PATHWAY_TIME_SUMMARY)

    def common_and_unique(df, col, title):
        per = {h: set(df[col][df.HADM_ID == h]) for h in pick}
        common = set.intersection(*per.values()) if per else set()
        with st.expander(f"{title}: {len(common)} common to all selected admissions"):
            st.write(", ".join(sorted(common)) or "none")
            for h in pick:
                only = per[h] - set.union(*(per[o] for o in pick if o != h))
                st.markdown(f"**Only in {h}** ({len(only)}): " + (", ".join(sorted(only)[:60]) or "none"))
    common_and_unique(drugs, "DRUG", "Medications")
    common_and_unique(procs, "PROC", "Procedures")
    common_and_unique(labs, "LAB", "Lab tests")
    st.caption("Differences between individual journeys are descriptive. Patients with the same diagnosis code differ "
               "in severity and in their other conditions, so different treatment does not explain different outcomes.")


# ============================================================================= CLINICAL PATHWAYS
def clinical_pathways(D, p, dxa):
    code = p.ICD9_CODE
    tr = read_filtered(str(D / "disease_transitions"), "ICD9_CODE", code)
    pw = read_filtered(str(D / "disease_pathways"), "ICD9_CODE", code).sort_values("RANK")
    if tr.empty:
        st.info("No pathway data for this diagnosis.")
        return
    for c in ("MEAN_HOURS", "MEDIAN_HOURS", "SHARE_OF_DISEASE_ADMISSIONS"):
        tr[c] = tr[c].astype(float)
    top_share = pw.SHARE.iloc[0] if not pw.empty else float("nan")
    kpi_row([("Diagnosis admissions", f"{p.N_ADMISSIONS:,}"), ("Recorded pathways", f"{len(pw):,}"),
             ("Most common pathway", f"{top_share:.1%}" if pd.notna(top_share) else "n/a"),
             ("In-hospital mortality", f"{p.MORTALITY:.1%}"), ("Median hospital stay", f"{p.MEDIAN_LOS_DAYS:.1f} days")])
    st.caption("Read pathways as recorded care sequences, not prescriptive care plans. Start with the flow, then inspect common routes or what followed a selected step.")
    with st.expander("Recorded and inferred pathway times", expanded=True):
        st.markdown(PATHWAY_TIME_NOTE)
    tabs = st.tabs(["Explore the flow", "Common routes & outcomes", "What happened next"])

    with tabs[0]:
        c1, c2 = st.columns(2)
        min_share = c1.slider("Hide transitions followed by fewer than (% of admissions)", 0.0, 20.0, 2.0, 0.5, key="pw_min") / 100
        max_step = c2.slider("Steps shown", 3, 10, 8, key="pw_steps")
        e = tr[(tr.SHARE_OF_DISEASE_ADMISSIONS >= min_share) & (tr.STEP_NO <= max_step)].copy()
        if e.empty:
            st.info("No transition is that common; lower the threshold.")
        else:
            e["edge"] = e.STEP_NO.astype(str) + "|" + e.FROM_STEP + "|" + e.TO_STEP
            a = e.assign(x=e.STEP_NO, step=e.FROM_STEP)
            b = e.assign(x=e.STEP_NO + 1, step=e.TO_STEP)
            line = pd.concat([a, b])
            outn = e.groupby(["STEP_NO", "FROM_STEP"]).N_ADMISSIONS.sum().reset_index().set_axis(["x", "step", "n"], axis=1)
            inn = e.groupby(["STEP_NO", "TO_STEP"]).N_ADMISSIONS.sum().reset_index().set_axis(["x", "step", "n"], axis=1)
            inn["x"] += 1
            nodes = pd.concat([outn, inn]).groupby(["x", "step"]).n.max().reset_index()
            nodes["share"] = nodes.n / p.N_ADMISSIONS
            nodes["kind"] = np.select([nodes.step.str.startswith("ICU"), nodes.step == "Death in hospital",
                                       nodes.step.str.startswith("Discharge"), nodes.step.str.startswith("First")],
                                      ["ICU", "Death", "Discharge", "First lab / medication"], "Admission / ward")
            order = [s for s in STEP_ORDER if s in set(nodes.step)] + sorted(set(nodes.step) - set(STEP_ORDER))
            xs = alt.X("x:O", title="step number in the admission", axis=alt.Axis(labelAngle=0))
            ys = alt.Y("step:N", sort=order, title=None)
            lines = alt.Chart(line).mark_line(opacity=0.35, color="#8a8a8a").encode(
                x=xs, y=ys, detail="edge:N",
                strokeWidth=alt.StrokeWidth("SHARE_OF_DISEASE_ADMISSIONS:Q", scale=alt.Scale(domain=[0, 1], range=[0.6, 14]), legend=None),
                tooltip=["FROM_STEP", "TO_STEP", alt.Tooltip("N_ADMISSIONS:Q", format=","),
                         alt.Tooltip("SHARE_OF_DISEASE_ADMISSIONS:Q", format=".1%", title="share of admissions"),
                         alt.Tooltip("MEDIAN_HOURS:Q", title="median hours between"),
                         alt.Tooltip("MEAN_HOURS:Q", title="mean hours between")])
            pts = alt.Chart(nodes).mark_circle(stroke="white", strokeWidth=2, opacity=1).encode(
                x=xs, y=ys, size=alt.Size("share:Q", scale=alt.Scale(domain=[0, 1], range=[60, 1100]), legend=None),
                color=alt.Color("kind:N", scale=alt.Scale(domain=["Admission / ward", "ICU", "First lab / medication", "Discharge", "Death"],
                                                          range=[SERIES[0], SERIES[1], SERIES[2], SERIES[3], SERIES[4]]),
                                legend=alt.Legend(orient="top", title=None)),
                tooltip=["step", alt.Tooltip("x:O", title="step number"), alt.Tooltip("n:Q", title="admissions", format=","),
                         alt.Tooltip("share:Q", format=".1%")])
            st.altair_chart((lines + pts).properties(height=max(300, 44 * len(order))), width="stretch")
            st.caption("Read left to right: each column is the n-th recorded step of an admission, each row a kind of "
                       "step. Line width = share of this diagnosis's admissions making that move; hover a line for the "
                       "time between the two steps.")
        t = tr.sort_values(["STEP_NO", "N_ADMISSIONS"], ascending=[True, False])
        t = t[t.STEP_NO <= max_step].rename(columns={"SHARE_OF_DISEASE_ADMISSIONS": "SHARE"})
        st.dataframe(t[["STEP_NO", "FROM_STEP", "TO_STEP", "N_ADMISSIONS", "N_PATIENTS", "SHARE", "MEAN_HOURS", "MEDIAN_HOURS"]],
                     hide_index=True, width="stretch", height=280)

    with tabs[1]:
        if pw.empty:
            st.info("No pathways.")
        else:
            lo_hi = [wilson(round(r.MORTALITY * r.N_ADMISSIONS), r.N_ADMISSIONS) for r in pw.itertuples()]
            pw["MORTALITY_95CI"] = [f"{lo:.1%}-{hi:.1%}" for lo, hi in lo_hi]
            st.dataframe(pw[["RANK", "PATHWAY", "N_ADMISSIONS", "N_PATIENTS", "SHARE", "MORTALITY", "MORTALITY_95CI",
                             "MEDIAN_LOS_DAYS", "MEAN_ICU_LOS_DAYS"]], hide_index=True, width="stretch")
            top = pw.head(10).copy()
            top["P"] = "#" + top.RANK.astype(str)
            c1, c2 = st.columns(2)
            c1.altair_chart(bar(top, alt.X("SHARE:Q", axis=alt.Axis(format="%"), title="share of admissions"), "P:N",
                                "Ten most common pathways", sort=list(top.P),
                                tooltip=["PATHWAY", "N_ADMISSIONS", alt.Tooltip("SHARE:Q", format=".1%")]), width="stretch")
            c2.altair_chart(bar(top, alt.X("MORTALITY:Q", axis=alt.Axis(format="%"), title="observed in-hospital mortality"),
                                "P:N", "Observed mortality per pathway", color=SERIES[1], sort=list(top.P),
                                tooltip=["PATHWAY", "N_ADMISSIONS", alt.Tooltip("MORTALITY:Q", format=".1%"),
                                         "MORTALITY_95CI", "MEDIAN_LOS_DAYS"]), width="stretch")
            st.caption(f"The {len(pw)} most common pathways cover {pw.SHARE.sum():.0%} of admissions. A pathway is the "
                       "ordered steps **before** the final discharge or death step, so its outcome is not fixed by its "
                       "definition. Pathways still reflect severity (for example a second ICU stay), so outcome "
                       "differences between pathways are not effects of the pathway. " + OBSERVATIONAL)

    with tabs[2]:
        st.markdown("**What was recorded next?** For admissions with this diagnosis that reached a given step, the "
                    "share that moved to each next step. These are historical frequencies, not a clinical "
                    "recommendation and not a validated prediction for a patient.")
        froms = [s for s in STEP_ORDER if s in set(tr.FROM_STEP)] + sorted(set(tr.FROM_STEP) - set(STEP_ORDER))
        c1, c2 = st.columns(2)
        cur = c1.selectbox("Current step", froms, index=min(1, len(froms) - 1), key="nx_from")
        pos = c2.selectbox("Position in the admission", ["Any position"] + [f"Step {i}" for i in sorted(tr.STEP_NO[tr.FROM_STEP == cur].unique())],
                           key=f"nx_pos_{cur}")
        s = tr[tr.FROM_STEP == cur]
        if pos != "Any position":
            s = s[s.STEP_NO == int(pos.split()[1])]
        s = s.assign(W=s.MEAN_HOURS * s.N_ADMISSIONS)
        g = s.groupby("TO_STEP").agg(N=("N_ADMISSIONS", "sum"), W=("W", "sum")).reset_index()
        g["PROBABILITY"] = g.N / g.N.sum()
        g["MEAN_HOURS_TO_NEXT"] = (g.W / g.N).round(2)
        g = g.sort_values("N", ascending=False)
        g["CI95"] = [f"{lo:.1%}-{hi:.1%}" for lo, hi in (wilson(int(n), int(g.N.sum())) for n in g.N)]
        st.altair_chart(bar(g, alt.X("PROBABILITY:Q", axis=alt.Axis(format="%"), title="share of times this step came next"),
                            "TO_STEP:N", f"After '{cur}' ({int(g.N.sum()):,} occurrences)", sort=list(g.TO_STEP),
                            tooltip=["TO_STEP", alt.Tooltip("N:Q", format=","), alt.Tooltip("PROBABILITY:Q", format=".1%"),
                                     "CI95", "MEAN_HOURS_TO_NEXT"]), width="stretch")
        st.dataframe(g[["TO_STEP", "N", "PROBABILITY", "CI95", "MEAN_HOURS_TO_NEXT"]], hide_index=True, width="stretch")
        st.caption("This is a first-order transition table: it looks only at the current step, not at the patient's "
                   "labs, age or earlier steps, and it has not been tested on held-out patients. A trained and "
                   "evaluated next-event model is a later phase.")


# ============================================================================= TREATMENT PATTERNS
def treatment_patterns(D, p, dxa):
    code = p.ICD9_CODE
    hadms = tuple(sorted(dxa.HADM_ID))
    drugs = by_hadm(str(D / "admission_drugs"), hadms, ["HADM_ID", "DRUG", "FIRST_DAY", "ORDER_DAYS"])
    procs = by_hadm(str(D / "admission_procedures"), hadms, ["HADM_ID", "PROC_CODE", "PROC_TITLE"])
    procs["PROC"] = procs.PROC_CODE + " " + procs.PROC_TITLE.fillna("")
    st.markdown("### Observed treatment patterns")
    kpi_row([("Admissions", f"{len(dxa):,}"), ("Medication orders", f"{len(drugs):,}"),
             ("Procedure records", f"{len(procs):,}"), ("In-hospital mortality", f"{dxa.HOSPITAL_EXPIRE_FLAG.mean():.1%}"),
             ("Median hospital stay", f"{dxa.HOSP_LOS_DAYS.median():.1f} days")])
    st.caption("Compare recorded patterns alongside this diagnosis. These summaries describe observed admissions; they do not model alternate treatment choices.")
    st.warning(OBSERVATIONAL + " No what-if scenario or patient-specific treatment-effect estimate is generated.")
    tabs = st.tabs(["Compare observed groups", "Medication patterns", "Procedure patterns", "Timing & duration"])
    d = dxa.copy()
    d["EMERGENCY"] = (d.ADMISSION_TYPE == "EMERGENCY").astype(int)
    d["ALIVE"] = 1 - d.HOSPITAL_EXPIRE_FLAG

    with tabs[0]:
        kind = st.radio("Define groups by", ["Medication", "Procedure"], horizontal=True, key="tp_kind")
        src, col = (drugs, "DRUG") if kind == "Medication" else (procs, "PROC")
        record_label = "medication orders" if kind == "Medication" else "procedure records"
        freq = src.groupby(col).HADM_ID.nunique().sort_values(ascending=False)
        opts = list(freq.index[:150])
        if not opts:
            st.info(f"No {kind.lower()} records for this diagnosis.")
        else:
            fmt = lambda x: f"{x} ({freq[x]:,} admissions; {freq[x] / len(d):.0%})"
            mid = next((o for o in opts if 0.2 <= freq[o] / len(d) <= 0.8), opts[0])
            c1, c2 = st.columns(2)
            a_items = c1.multiselect("Group A — has all selected records", opts, default=[mid], format_func=fmt,
                                     key=f"tp_a_{code}_{kind}")
            b_items = c2.multiselect("Group B — has all selected records", opts, format_func=fmt,
                                     help="Leave empty to compare Group A with every admission not in A.",
                                     key=f"tp_b_{code}_{kind}")
            st.caption(f"Groups use recorded {record_label} per admission. A contains admissions with all selected A "
                       f"items; B contains admissions with all selected B items but excludes A, or everyone not in A "
                       f"when blank. Admissions in neither group are omitted. Presence does not encode timing, dose, "
                       "or indication, and a medication order does not confirm administration.")

            def having(items):
                s = None
                for it in items:
                    h = set(src.HADM_ID[src[col] == it])
                    s = h if s is None else s & h
                return s or set()
            if not a_items:
                st.info("Choose at least one item for group A.")
            else:
                A = having(a_items)
                B = (having(b_items) - A) if b_items else (set(d.HADM_ID) - A)
                d["GROUP"] = np.where(d.HADM_ID.isin(A), "A", np.where(d.HADM_ID.isin(B), "B", None))
                g = d[d.GROUP.notna()].copy()
                name = {"A": "A: " + " + ".join(a_items), "B": "B: " + (" + ".join(b_items) + " (not A)" if b_items else "not A")}
                rows = []
                for k in ("A", "B"):
                    x = g[g.GROUP == k]
                    alive = x[x.HOSPITAL_EXPIRE_FLAG == 0]
                    icu = x[x.N_ICU_STAYS > 0]
                    rows.append({"Group": name[k][:70], "Admissions": len(x), "Patients": x.SUBJECT_ID.nunique(),
                                 "In-hospital mortality (95% CI)": pct_ci(int(x.HOSPITAL_EXPIRE_FLAG.sum()), len(x)),
                                 "30-day readmission among discharged alive (95% CI)": pct_ci(int(alive.READMIT_30D.sum()), len(alive)),
                                 "Median hospital LOS (d)": round(x.HOSP_LOS_DAYS.median(), 1) if len(x) else None,
                                 "Median total ICU days per admission with ICU stay": round(icu.ICU_LOS_DAYS.median(), 1) if len(icu) else None,
                                 "Mean age at admission": round(x.AGE.mean(), 1) if len(x) else None,
                                 "Female admissions": f"{(x.GENDER == 'F').mean():.0%}" if len(x) else None,
                                 "Emergency admissions": f"{x.EMERGENCY.mean():.0%}" if len(x) else None,
                                 "Mean diagnoses per admission": round(x.N_DIAGNOSES.mean(), 1) if len(x) else None})
                st.dataframe(pd.DataFrame(rows).set_index("Group").T.astype(str), width="stretch")
                st.caption("Mortality uses all admissions in each group; 30-day readmission uses discharged-alive "
                           "admissions; median total ICU LOS uses admissions with an ICU stay. Outcome proportions "
                           "include 95% Wilson score intervals.")
                na, nb = (g.GROUP == "A").sum(), (g.GROUP == "B").sum()
                if min(na, nb) < 10:
                    st.info("A group has fewer than 10 admissions. The group summary remains available, but the "
                            "odds-ratio, risk-difference, and LOS comparison plot are withheld.")
                else:
                    g["EXPOSED"] = (g.GROUP == "A").astype(int)
                    a_ = int(((g.EXPOSED == 1) & (g.HOSPITAL_EXPIRE_FLAG == 1)).sum())
                    b_ = int(((g.EXPOSED == 1) & (g.HOSPITAL_EXPIRE_FLAG == 0)).sum())
                    c_ = int(((g.EXPOSED == 0) & (g.HOSPITAL_EXPIRE_FLAG == 1)).sum())
                    d_ = int(((g.EXPOSED == 0) & (g.HOSPITAL_EXPIRE_FLAG == 0)).sum())
                    crude = odds_ratio(a_, b_, c_, d_)
                    g["NDX_BAND"] = pd.cut(g.N_DIAGNOSES, [0, 8, 14, 1000], labels=["<=8 dx", "9-14 dx", "15+ dx"])
                    mh = mantel_haenszel(g, "EXPOSED", "HOSPITAL_EXPIRE_FLAG", ["AGE_GROUP", "ADMISSION_TYPE", "NDX_BAND"])
                    f3 = lambda r: "not estimable (a cell is zero)" if r is None else f"{r[0]:.2f} (95% CI {r[1]:.2f}-{r[2]:.2f})"
                    st.markdown("#### Observed mortality association (A vs B)")
                    st.markdown(f"**Crude odds ratio:** {f3(crude)}  \n- **Mantel–Haenszel odds ratio**, stratified "
                                f"by age group, admission type and diagnosis-count band"
                                f"{' (' + str(mh[3]) + ' strata)' if mh else ''}: {f3(mh)}")
                    rd = a_ / (a_ + b_) - c_ / (c_ + d_)
                    se = math.sqrt(a_ * b_ / (a_ + b_) ** 3 + c_ * d_ / (c_ + d_) ** 3)
                    st.markdown(f"**Observed mortality difference (A minus B):** {rd * 100:+.1f} percentage points "
                                f"(approx. 95% Wald CI {rd * 100 - 1.96 * se * 100:+.1f} to "
                                f"{rd * 100 + 1.96 * se * 100:+.1f} percentage points)")
                    st.caption("An odds ratio above 1 means higher odds of recorded in-hospital death in A, not a "
                               "probability ratio. The stratified estimate accounts only for age group, admission "
                               "type and diagnosis-count band; it does not account for illness severity, treatment "
                               "indication or timing, or other confounders. Neither statistic estimates what would "
                               "happen if a patient received a different treatment. The risk-difference Wald interval "
                               "is approximate and can be imprecise for small groups or rates near 0% or 100%.")
                    los = g.copy()
                    los["Group"] = los.GROUP.map({"A": "A", "B": "B"})
                    st.altair_chart(alt.Chart(los).mark_boxplot(extent=1.5, size=24, outliers={"size": 6, "opacity": 0.3}).encode(
                        x=alt.X("HOSP_LOS_DAYS:Q", title="hospital LOS (days)", scale=alt.Scale(type="symlog")),
                        y=alt.Y("Group:N", title=None),
                        color=alt.Color("Group:N", scale=alt.Scale(domain=["A", "B"], range=[SERIES[0], SERIES[1]]), legend=None))
                        .properties(height=150, title="Observed hospital LOS in A/B groups"), width="stretch")
                    st.caption("The box shows the median and interquartile range; whiskers extend 1.5 IQR, with outlying "
                               "admissions shown as points. The symmetric-log axis compresses the long-stay tail for "
                               "readability; LOS values are not capped.")

    def combos(tab, src, col, label):
        with tab:
            freq = src.groupby(col).HADM_ID.nunique().sort_values(ascending=False)
            top = list(freq.index[:20])
            if len(top) < 2:
                st.info(f"Fewer than two {label} recorded for this diagnosis.")
                return
            m = (src[src[col].isin(top)].assign(v=1).pivot_table(index="HADM_ID", columns=col, values="v", aggfunc="max", fill_value=0)
                 .reindex(d.HADM_ID.values, fill_value=0))
            co = m.T.dot(m)
            y = d.set_index("HADM_ID")
            rows = []
            for i, x in enumerate(top):
                for z in top[i + 1:]:
                    k = int(co.loc[x, z])
                    if k < max(5, 0.01 * len(d)):
                        continue
                    both = m.index[(m[x] == 1) & (m[z] == 1)]
                    sub = y.loc[both]
                    exp = freq[x] * freq[z] / len(d)
                    rows.append({"COMBINATION": f"{x} + {z}", "N_ADMISSIONS": k, "SHARE": k / len(d), "LIFT": round(k / exp, 2),
                                 "MORTALITY": sub.HOSPITAL_EXPIRE_FLAG.mean(),
                                 "MORTALITY_95CI": "{:.1%}-{:.1%}".format(*wilson(int(sub.HOSPITAL_EXPIRE_FLAG.sum()), len(sub))),
                                 "MEDIAN_LOS_DAYS": round(sub.HOSP_LOS_DAYS.median(), 2),
                                 "MEAN_ICU_LOS_DAYS": round(sub.ICU_LOS_DAYS.mean(), 2)})
            if not rows:
                st.info("No pair is recorded together often enough.")
                return
            r = pd.DataFrame(rows).sort_values("N_ADMISSIONS", ascending=False)
            t15 = r.head(15)
            st.altair_chart(bar(t15, alt.X("SHARE:Q", axis=alt.Axis(format="%"), title="share of this diagnosis's admissions"),
                                "COMBINATION:N", f"Most common {label} pairs", sort=list(t15.COMBINATION),
                                tooltip=["COMBINATION", "N_ADMISSIONS", alt.Tooltip("SHARE:Q", format=".1%"), "LIFT",
                                         alt.Tooltip("MORTALITY:Q", format=".1%"), "MORTALITY_95CI"]), width="stretch")
            st.dataframe(r, hide_index=True, width="stretch", height=320)
            st.caption(f"Pairs among the 20 most frequent {label} for this diagnosis, recorded in the same admission. "
                       "LIFT here = observed pairs / pairs expected if the two were independent within this diagnosis. "
                       "Outcomes are observed, unadjusted rates.")
    combos(tabs[1], drugs, "DRUG", "medications")
    combos(tabs[2], procs, "PROC", "procedures")

    with tabs[3]:
        if drugs.empty:
            st.info("No medication records for this diagnosis.")
        else:
            g = drugs.groupby("DRUG").agg(N_ADMISSIONS=("HADM_ID", "nunique"), MEDIAN_FIRST_DAY=("FIRST_DAY", "median"),
                                          STARTED_ON_ADMISSION_DAY=("FIRST_DAY", lambda s: (s <= 0).mean()),
                                          MEDIAN_ORDER_DAYS=("ORDER_DAYS", "median"), MEAN_ORDER_DAYS=("ORDER_DAYS", "mean")) \
                .reset_index().sort_values("N_ADMISSIONS", ascending=False).head(25)
            g["MEAN_ORDER_DAYS"] = g.MEAN_ORDER_DAYS.round(1)
            c1, c2 = st.columns(2)
            c1.altair_chart(bar(g.head(15), alt.X("MEDIAN_FIRST_DAY:Q", title="median day of first order (0 = admission day)"),
                                "DRUG:N", "When medications start", sort=list(g.head(15).DRUG),
                                tooltip=["DRUG", "N_ADMISSIONS", "MEDIAN_FIRST_DAY",
                                         alt.Tooltip("STARTED_ON_ADMISSION_DAY:Q", format=".0%")]), width="stretch")
            c2.altair_chart(bar(g.head(15), alt.X("MEDIAN_ORDER_DAYS:Q", title="median order-days per admission"),
                                "DRUG:N", "How long medications are ordered", color=SERIES[1], sort=list(g.head(15).DRUG),
                                tooltip=["DRUG", "N_ADMISSIONS", "MEDIAN_ORDER_DAYS", "MEAN_ORDER_DAYS"]), width="stretch")
            st.dataframe(g, hide_index=True, width="stretch")
            st.caption("From PRESCRIPTIONS start and end dates (day resolution). ORDER_DAYS adds up the days of every "
                       "order of the drug in the admission, so overlapping orders count twice; it is an ordering "
                       "duration, not a confirmed administration duration and not a purchasing quantity. Procedures "
                       "have no recorded time in MIMIC-III, so medication-procedure sequences cannot be built.")

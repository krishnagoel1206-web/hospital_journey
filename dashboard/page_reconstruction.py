"""Patient Journey Reconstruction: one recorded admission, event by event, with every lab result, medication,
procedure, transfer and ICU stay, plus checks that the reconstruction is internally consistent.
Everything shown is a recorded value; there are no model estimates on this page."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import engine
import loaders
from src.clinical_maps import DISEASE_GROUPS
from ui import (COLORS, EVENT_COLORS, SERIES, callout, data_basis, fmt_days, journey_for, kpi_cards, read_filtered, read_pq,
                section, short, style_fig)

UNIT_COLORS = {"WARD": "#9FB4C7", "MICU": COLORS["red"], "SICU": COLORS["amber"], "CCU": COLORS["violet"], "CSRU": COLORS["green"],
               "TSICU": COLORS["blue"], "NICU": COLORS["teal"]}


def _date(ts):
    return f"{ts:%d %b %Y, %H:%M}"


def _range_text(ref, item):
    if ref is None or item not in ref.index:
        return "not available"
    r = ref.loc[item]
    if pd.isna(r.NORMAL_LO) or pd.isna(r.NORMAL_HI):
        return "not available"
    return f"{r.NORMAL_LO:.3g} – {r.NORMAL_HI:.3g}"


@st.cache_data(show_spinner=False)
def _subject_index(pq: str):
    a = read_pq(f"{pq}/integrated/admission_level", ["SUBJECT_ID", "HADM_ID", "ADMITTIME", "N_ICU_STAYS", "PRIMARY_DX_TITLE"])
    return a


def _random_patient(subjects):
    """Callback: runs before the widgets are rebuilt, so it may set their state."""
    st.session_state["rc_sid"] = int(np.random.choice(subjects))
    st.session_state.pop("rc_hadm", None)


def _choose(PQ, df):
    """Patient and admission selection (always above the record)."""
    st.markdown("##### Select an admission")
    c1, c2, c3, c4 = st.columns([1.3, 1, 1.4, 0.9])
    diseases = ["Any disease"] + [g for g in DISEASE_GROUPS if g in set(engine.available_diseases(df, 8, list(DISEASE_GROUPS)))]
    dis = c1.selectbox("Filter by disease (optional)", diseases, key="rc_dis")
    icu_only = c1.checkbox("Only admissions with an ICU stay", key="rc_icu")
    pool = df
    if dis != "Any disease":
        pool = pool[pool[engine.slug(dis)] == 1]
    if icu_only:
        pool = pool[pool.HAS_ICU == 1]
    subjects = sorted(pool.SUBJECT_ID.unique())
    if not subjects:
        st.warning("No admissions match this filter.")
        st.stop()
    if st.session_state.get("rc_sid") not in subjects:
        st.session_state["rc_sid"] = subjects[0]
    sid = c2.selectbox("Patient ID", subjects, key="rc_sid", help="Type to search. IDs are de-identified.")
    adm = pool[pool.SUBJECT_ID == sid].merge(_subject_index(str(PQ))[["HADM_ID", "ADMITTIME"]], on="HADM_ID").sort_values("ADMITTIME")
    hadms = list(adm.HADM_ID)
    if st.session_state.get("rc_hadm") not in hadms:
        st.session_state["rc_hadm"] = hadms[0]
    hadm = c3.selectbox("Admission", hadms, key="rc_hadm", format_func=lambda h: f"#{h} · {adm.set_index('HADM_ID').loc[h, 'ADMITTIME']:%d %b %Y}")
    c4.write("")
    c4.write("")
    c4.button("Random patient", key="rc_random", width="stretch", on_click=_random_patient, args=(subjects,))
    return int(sid), int(hadm)


# ----------------------------------------------------------------------------- data for one admission
def _load(PQ, sid, hadm):
    pq = str(PQ)
    a = read_filtered(f"{pq}/integrated/admission_level", "HADM_ID", hadm).iloc[0]
    j = journey_for(f"{pq}/journey/journey_events", hadm).copy()
    j["HOURS_SINCE_ADMIT"] = j.HOURS_SINCE_ADMIT.astype(float)
    rx = read_filtered(f"{pq}/clean/PRESCRIPTIONS", "HADM_ID", hadm,
                       ["SUBJECT_ID", "DRUG", "DRUG_TYPE", "DOSE_VAL_RX", "DOSE_UNIT_RX", "ROUTE", "STARTDATE", "ENDDATE"])
    tr = read_filtered(f"{pq}/clean/TRANSFERS", "HADM_ID", hadm,
                       ["SUBJECT_ID", "EVENTTYPE", "PREV_CAREUNIT", "CURR_CAREUNIT", "CURR_WARDID", "INTIME", "OUTTIME", "LOS_HOURS"])
    icu = read_filtered(f"{pq}/integrated/icu_level", "HADM_ID", hadm,
                        ["SUBJECT_ID", "ICUSTAY_ID", "FIRST_CAREUNIT", "LAST_CAREUNIT", "INTIME", "OUTTIME", "ICU_LOS_DAYS", "HOURS_ADMIT_TO_ICU", "DIED_IN_ICU"])
    return a, j, rx, tr.sort_values("INTIME"), icu.sort_values("INTIME")


def _checks(a, j, rx, tr, icu, sid):
    admit, disch = pd.Timestamp(a.ADMITTIME), pd.Timestamp(a.DISCHTIME)
    rows = []

    def add(name, ok, detail):
        rows.append({"Check": name, "Result": "Passed" if ok else "Review", "Detail": detail})

    ids = set(j.SUBJECT_ID.unique()) | set(rx.SUBJECT_ID.unique()) | set(tr.SUBJECT_ID.unique()) | set(icu.SUBJECT_ID.unique())
    add("Every event belongs to this patient and admission", ids <= {sid} and j.HADM_ID.nunique() == 1,
        f"{len(j):,} events, {len(rx):,} medication orders, {len(tr)} transfers, {len(icu)} ICU stays; patient IDs found: {sorted(ids)}")
    ordered = bool(j.EVENT_TIME.is_monotonic_increasing)
    add("Events are in time order", ordered, "EVENT_TIME never decreases along the event sequence")
    los_h = (disch - admit).total_seconds() / 86400
    add("Hospital stay equals discharge minus admission", abs(los_h - a.HOSP_LOS_DAYS) < 0.001,
        f"{_date(admit)} → {_date(disch)} = {los_h:.3f} days; stored {a.HOSP_LOS_DAYS:.3f}")
    if len(icu):
        clip = (icu.OUTTIME.fillna(disch).clip(upper=disch) - icu.INTIME.clip(lower=admit)).dt.total_seconds().clip(lower=0).sum() / 86400
        add("ICU stay equals time between ICU in and out (within the admission)", abs(clip - a.ICU_LOS_DAYS) < 0.001,
            f"recomputed {clip:.3f} days; stored {a.ICU_LOS_DAYS:.3f}; raw recorded {a.ICU_LOS_RECORDED_DAYS:.3f}")
        inside = ((icu.INTIME >= admit - pd.Timedelta(hours=1)) & (icu.INTIME <= disch)).all()
        add("ICU stays begin during the admission", bool(inside), f"first ICU entry {max(icu.HOURS_ADMIT_TO_ICU.min(), 0):.1f} h after admission")
        late = int((icu.OUTTIME > disch).sum())
        add("ICU stays end by discharge", late == 0, "all end by discharge" if late == 0 else f"{late} ICU out-time(s) are after discharge in the source; ICU days are cut at discharge")
    else:
        add("ICU stay", a.ICU_LOS_DAYS == 0, "no ICU stay recorded")
    dup = j[j.EVENT_TYPE != "MEDICATION"].duplicated(["EVENT_TYPE", "EVENT_TIME", "DETAIL"]).sum()
    rep = int(j[j.EVENT_TYPE == "MEDICATION"].duplicated(["EVENT_TIME", "DETAIL"]).sum())
    add("No duplicate events", dup == 0,
        f"{int(dup)} repeated lab / location / diagnosis events. Exact duplicate source rows are removed when the data is loaded"
        + (f"; {rep} medication order(s) repeat the same drug, dose, route and date but are separate order records (for example different end dates), so they are kept" if rep else ""))
    out_ev = j[(j.EVENT_TYPE.isin(["TRANSFER", "ICU_IN", "ICU_OUT", "MEDICATION"])) & ((j.EVENT_TIME > disch) | (j.EVENT_TIME < admit.normalize()))]
    add("Care events fall inside the admission", out_ev.empty, f"{len(out_ev)} outside the admission window")
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- timeline
def _timeline(j, a, tr, rx, ref):
    admit = pd.Timestamp(a.ADMITTIME)
    stay_h = (pd.Timestamp(a.DISCHTIME) - admit).total_seconds() / 3600
    lab = j[j.EVENT_TYPE == "LAB"]
    meds = rx.copy()
    fig = go.Figure()
    if len(tr):
        for r in tr[tr.EVENTTYPE != "discharge"].itertuples():
            unit = r.CURR_CAREUNIT or "WARD"
            out = r.OUTTIME if pd.notna(r.OUTTIME) else pd.Timestamp(a.DISCHTIME)
            x0 = (r.INTIME - admit).total_seconds() / 3600
            x1 = (min(out, pd.Timestamp(a.DISCHTIME)) - admit).total_seconds() / 3600
            fig.add_trace(go.Bar(y=["Care location"], x=[max(x1 - x0, 0.2)], base=[x0], orientation="h", showlegend=False,
                                 marker=dict(color=UNIT_COLORS.get(unit, COLORS["slate"]), line=dict(color="white", width=1)),
                                 hovertemplate=f"<b>{unit}</b><br>{r.INTIME:%d %b %Y %H:%M} → {out:%d %b %Y %H:%M}<br>{x1 - x0:.1f} hours<extra></extra>"))
    cap = 4000
    if len(lab):
        lab = lab.sort_values("IS_ABNORMAL", ascending=False).head(cap).sort_values("EVENT_TIME")
        fig.add_trace(go.Scatter(
            x=lab.HOURS_SINCE_ADMIT, y=["Laboratory results"] * len(lab), mode="markers", name="Lab result",
            marker=dict(size=7, color=np.where(lab.IS_ABNORMAL.fillna(0) == 1, COLORS["amber"], COLORS["green"]), opacity=.8),
            customdata=np.stack([lab.EVENT_TIME.dt.strftime("%d %b %Y %H:%M"), lab.DETAIL], axis=-1),
            hovertemplate="%{customdata[1]}<br>%{customdata[0]} · %{x:.1f} h from admission<extra></extra>", showlegend=False))
    if len(meds):
        ms = meds.assign(H=(meds.STARTDATE - admit).dt.total_seconds() / 3600)
        ms["TXT"] = ms.DRUG + " " + (ms.DOSE_VAL_RX.fillna("") + " " + ms.DOSE_UNIT_RX.fillna("")).str.strip()
        fig.add_trace(go.Scatter(
            x=ms.H, y=["Medication orders"] * len(ms), mode="markers", showlegend=False,
            marker=dict(size=8, color=COLORS["violet"], symbol="diamond", opacity=.75),
            customdata=np.stack([ms.TXT, ms.STARTDATE.dt.strftime("%d %b %Y")], axis=-1),
            hovertemplate="<b>%{customdata[0]}</b><br>order start %{customdata[1]} (date only)<extra></extra>"))
    key = j[j.EVENT_TYPE.isin(["ADMISSION", "ICU_IN", "ICU_OUT", "DISCHARGE"])]
    sym = {"ADMISSION": "triangle-right", "ICU_IN": "triangle-up", "ICU_OUT": "triangle-down", "DISCHARGE": "square"}
    for t, g in key.groupby("EVENT_TYPE"):
        fig.add_trace(go.Scatter(x=g.HOURS_SINCE_ADMIT, y=["Key events"] * len(g), mode="markers", showlegend=False,
                                 marker=dict(size=13, color=EVENT_COLORS[t], symbol=sym[t], line=dict(color="white", width=1)),
                                 customdata=np.stack([g.EVENT_TIME.dt.strftime("%d %b %Y %H:%M"), g.DETAIL], axis=-1),
                                 hovertemplate=f"<b>{t.replace('_', ' ').title()}</b><br>%{{customdata[1]}}<br>%{{customdata[0]}}<extra></extra>"))
    lo = min(0.0, float(j[j.EVENT_TYPE.isin(['LAB'])].HOURS_SINCE_ADMIT.min()) if len(lab) else 0.0)
    unit_days = stay_h > 72
    ticks = np.linspace(max(lo, 0), stay_h, 7)
    fig.update_xaxes(range=[lo - stay_h * 0.02, stay_h * 1.02], title="Time since admission",
                     tickvals=ticks, ticktext=[f"{t / 24:.1f} d" if unit_days else f"{t:.0f} h" for t in ticks])
    fig.update_yaxes(categoryorder="array", categoryarray=["Key events", "Care location", "Medication orders", "Laboratory results"],
                     autorange="reversed", title=None)
    fig.update_layout(title="Chronological journey (admission to discharge)", barmode="overlay")
    return style_fig(fig, 330, legend=False), (len(j[j.EVENT_TYPE == "LAB"]), cap)


# ----------------------------------------------------------------------------- tabs
def _labs_tab(j, a, ref):
    lab = j[j.EVENT_TYPE == "LAB"].copy()
    if lab.empty:
        st.info("No laboratory results are linked to this admission.")
        return
    parts = lab.DETAIL.str.split(" = ", n=1, expand=True)
    lab["Test"] = parts[0]
    lab["Recorded value"] = lab.VALUE_TEXT.fillna("")
    lab["Unit"] = lab.UNIT.fillna("")
    lab["Reference range"] = lab.CODE.astype(int).map(lambda i: _range_text(ref, i))
    lab["Status"] = np.where(lab.IS_ABNORMAL.fillna(0) == 1, "Abnormal", "Normal")
    lab["Measured at"] = lab.EVENT_TIME
    lab["Hours from admission"] = lab.HOURS_SINCE_ADMIT.round(1)
    lab["Available during admission"] = np.where(lab.BEFORE_ADMISSION == 1, "Before admission (ED / pre-admission)", "Yes, during the stay")
    n_abn = int((lab.Status == "Abnormal").sum())
    kpi_cards([("Lab results", f"{len(lab):,}", f"{lab.Test.nunique()} different tests"), ("Abnormal", f"{n_abn:,}", f"{n_abn / len(lab):.0%} of results", "amber"),
               ("Before admission", f"{int((lab.BEFORE_ADMISSION == 1).sum()):,}", "charted before the admission time (ED labs)", "slate")])
    f1, f2 = st.columns([1, 2])
    only_abn = f1.checkbox("Abnormal results only", key="rc_abn")
    pick = f2.multiselect("Tests", sorted(lab.Test.unique()), key="rc_tests", placeholder="All tests")
    t = lab
    if only_abn:
        t = t[t.Status == "Abnormal"]
    if pick:
        t = t[t.Test.isin(pick)]
    st.dataframe(t[["Test", "Recorded value", "Unit", "Reference range", "Status", "Measured at", "Hours from admission", "Available during admission"]],
                 hide_index=True, width="stretch", height=420,
                 column_config={"Measured at": st.column_config.DatetimeColumn(format="DD MMM YYYY, HH:mm"),
                                "Reference range": st.column_config.TextColumn(help="Range of values the source flagged as normal for this test in the whole cohort (2.5th–97.5th percentile). It is not a clinically validated reference interval.")})
    st.caption("Reference range = values the source system flagged as not abnormal across this cohort (2.5th–97.5th percentile); it is shown for orientation and is not a clinical reference interval. "
               "Results charted after discharge are excluded from the reconstruction.")
    numeric = lab[lab.VALUENUM.notna()]
    if len(numeric):
        test = st.selectbox("Trend for one test", list(numeric.Test.value_counts().index), key="rc_trend")
        d = numeric[numeric.Test == test]
        fig = go.Figure(go.Scatter(
            x=d["Hours from admission"], y=d.VALUENUM, mode="lines+markers", line=dict(color="#9FB4C7", width=1.5),
            marker=dict(size=9, color=np.where(d.Status == "Abnormal", COLORS["amber"], COLORS["green"]), line=dict(color="white", width=1)),
            customdata=np.stack([d["Measured at"].dt.strftime("%d %b %Y %H:%M"), d.Status, d.Unit], axis=-1),
            hovertemplate="%{y:.3g} %{customdata[2]} · %{customdata[1]}<br>%{customdata[0]}<extra></extra>"))
        fig.update_xaxes(title="Hours since admission")
        fig.update_yaxes(title=f"{test} ({d.Unit.iloc[0] or 'no unit recorded'})")
        fig.update_layout(title=f"{test} during the admission ({len(d)} results; amber = flagged abnormal)")
        st.plotly_chart(style_fig(fig, 300, legend=False), width="stretch")


def _meds_tab(rx, a):
    if rx.empty:
        st.info("No medication orders are recorded for this admission.")
        return
    admit = pd.Timestamp(a.ADMITTIME).normalize()
    r = rx.copy()
    r["ENDDATE"] = r.ENDDATE.fillna(r.STARTDATE)
    r["Day started"] = (r.STARTDATE - admit).dt.days + 1
    r["Days ordered"] = (r.ENDDATE - r.STARTDATE).dt.days + 1
    r["Dose"] = (r.DOSE_VAL_RX.fillna("") + " " + r.DOSE_UNIT_RX.fillna("")).str.strip()
    r = r.sort_values(["STARTDATE", "DRUG"])
    kpi_cards([("Medication orders", f"{len(r):,}", f"{r.DRUG.nunique()} different drugs"), ("Started on admission day", f"{r[r['Day started'] <= 1].DRUG.nunique()}", "different drugs"),
               ("Most used route", str(r.ROUTE.mode().iloc[0]) if r.ROUTE.notna().any() else "n/a", "")])
    g = r.groupby("DRUG").agg(start=("STARTDATE", "min"), end=("ENDDATE", "max"), orders=("DRUG", "size"), days=("Days ordered", "sum")).sort_values("days", ascending=False).head(30)
    g = g.sort_values("start")
    fig = go.Figure(go.Bar(
        y=[short(d, 30) for d in g.index], x=((g.end - g.start).dt.days + 1), base=((g.start - admit).dt.days + 1), orientation="h",
        marker_color=COLORS["violet"], customdata=np.stack([g.index, g.start.dt.strftime("%d %b %Y"), g.end.dt.strftime("%d %b %Y"), g.orders], axis=-1),
        hovertemplate="<b>%{customdata[0]}</b><br>%{customdata[1]} → %{customdata[2]}<br>%{customdata[3]} order(s)<extra></extra>"))
    fig.update_yaxes(autorange="reversed", title=None)
    fig.update_xaxes(title="Day of stay (day 1 = admission date)")
    fig.update_layout(title=f"When each drug was ordered ({len(g)} drugs with the most ordered days)")
    st.plotly_chart(style_fig(fig, max(260, 22 * len(g) + 80), legend=False), width="stretch")
    st.dataframe(r[["STARTDATE", "ENDDATE", "Day started", "Days ordered", "DRUG", "Dose", "ROUTE", "DRUG_TYPE"]].rename(columns={
        "STARTDATE": "Order start", "ENDDATE": "Order end", "DRUG": "Drug", "ROUTE": "Route", "DRUG_TYPE": "Type"}),
        hide_index=True, width="stretch", height=380,
        column_config={"Order start": st.column_config.DatetimeColumn(format="DD MMM YYYY"), "Order end": st.column_config.DatetimeColumn(format="DD MMM YYYY")})
    st.caption("These are hospital medication orders. Orders carry a start and end date, not a time, and MIMIC-III does not record the exact dose-by-dose administration here.")


def _units_tab(tr, icu, a):
    c1, c2 = st.columns(2)
    c1.markdown("**Recorded locations**")
    c1.caption(f"Admitted from {a.ADMISSION_LOCATION.title()} · discharged to {a.DISCHARGE_LOCATION.title()}")
    if tr.empty:
        c1.info("No transfer records.")
    else:
        t = tr[tr.EVENTTYPE != "discharge"].copy()
        t["Unit"] = t.CURR_CAREUNIT.fillna("WARD")
        t["From"] = t.PREV_CAREUNIT.fillna("WARD")
        c1.dataframe(t[["INTIME", "OUTTIME", "From", "Unit", "LOS_HOURS", "EVENTTYPE"]].rename(columns={"INTIME": "In", "OUTTIME": "Out", "LOS_HOURS": "Hours", "EVENTTYPE": "Event"}),
                     hide_index=True, width="stretch")
    c2.markdown(f"**ICU stays** ({len(icu)})")
    if icu.empty:
        c2.info("No ICU stay in this admission.")
    else:
        i = icu.copy()
        disch = pd.Timestamp(a.DISCHTIME)
        i["Days in ICU (recorded)"] = i.ICU_LOS_DAYS
        i["Days within admission"] = ((i.OUTTIME.fillna(disch).clip(upper=disch) - i.INTIME).dt.total_seconds() / 86400).clip(lower=0).round(3)
        c2.dataframe(i[["ICUSTAY_ID", "FIRST_CAREUNIT", "LAST_CAREUNIT", "INTIME", "OUTTIME", "HOURS_ADMIT_TO_ICU", "Days in ICU (recorded)", "Days within admission"]],
                     hide_index=True, width="stretch")


def _coding_tab(j):
    dx = j[j.EVENT_TYPE == "DIAGNOSIS"].sort_values("VALUENUM")
    pr = j[j.EVENT_TYPE == "PROCEDURE"].sort_values("VALUENUM")
    c1, c2 = st.columns(2)
    c1.markdown(f"**Diagnoses** ({len(dx)}, in coded priority order)")
    c1.dataframe(pd.DataFrame({"#": dx.VALUENUM.astype("Int64"), "ICD-9": dx.CODE, "Diagnosis": dx.DETAIL.str.split(" ", n=1).str[1]}), hide_index=True, width="stretch", height=380)
    c2.markdown(f"**Procedures** ({len(pr)})")
    c2.dataframe(pd.DataFrame({"#": pr.VALUENUM.astype("Int64"), "ICD-9": pr.CODE, "Procedure": pr.DETAIL.str.split(" ", n=1).str[1]}), hide_index=True, width="stretch", height=380)
    st.caption("Diagnoses and procedures are coded when the patient leaves the hospital and have no timestamp in MIMIC-III.")


# ----------------------------------------------------------------------------- page
def render(PQ, OUT, run, generated, df):
    loaders.require_simulator(PQ)
    ref = loaders.lab_reference(str(PQ))
    sid, hadm = _choose(PQ, df)
    a, j, rx, tr, icu = _load(PQ, sid, hadm)
    admit, disch = pd.Timestamp(a.ADMITTIME), pd.Timestamp(a.DISCHTIME)
    died = a.HOSPITAL_EXPIRE_FLAG == 1
    dx_n = int((j.EVENT_TYPE == "DIAGNOSIS").sum())
    _, right = st.columns([3, 1])
    with right:
        data_basis(OUT, run, generated)
    section(f"Admission #{hadm} · patient {sid}", f"{a.GENDER} · age {a.AGE:.0f}{'+' if a.AGE >= 90 else ''} · {a.ADMISSION_TYPE.title()} admission from {a.ADMISSION_LOCATION.title()}")
    kpi_cards([
        ("Admitted", _date(admit), a.ADMIT_DIAGNOSIS.title() if isinstance(a.ADMIT_DIAGNOSIS, str) else "reason not recorded", "blue"),
        ("Discharged", _date(disch), "died in hospital" if died else f"to {a.DISCHARGE_LOCATION.title()}", "red" if died else "green"),
        ("Hospital stay (actual)", fmt_days(a.HOSP_LOS_DAYS), f"{a.HOSP_LOS_DAYS * 24:.0f} hours", "blue"),
        ("ICU stay (actual)", fmt_days(a.ICU_LOS_DAYS) if a.N_ICU_STAYS else "none", f"{int(a.N_ICU_STAYS)} ICU stay(s)" + (f" · first at {max(icu.HOURS_ADMIT_TO_ICU.min(), 0):.0f} h" if len(icu) else ""), "red"),
        ("Primary diagnosis", short(a.PRIMARY_DX_TITLE or "not coded", 28), f"{dx_n} diagnosis codes · {int((j.EVENT_TYPE == 'PROCEDURE').sum())} procedures"),
        ("Final outcome", "Died in hospital" if died else "Survived to discharge", "in-hospital outcome as recorded", "red" if died else "green"),
    ])
    if "demo" in run.lower():
        st.caption("MIMIC-III hides real dates; each patient's timeline is placed inside 2000-2016 and the intervals between events are the recorded ones.")
    if pd.notna(a.NEXT_ADMITTIME):
        st.caption(f"This patient was admitted again {a.DAYS_TO_NEXT_ADMISSION:.0f} days after discharge (not shown on the timeline).")

    tabs = st.tabs(["Journey timeline", "Laboratory results", "Medications", "Care units & ICU", "Diagnoses & procedures", "Data checks"])
    with tabs[0]:
        fig, (n_lab, cap) = _timeline(j, a, tr, rx, ref)
        st.plotly_chart(fig, width="stretch")
        st.caption("Rows: care location (bars), laboratory results (green = normal, amber = flagged abnormal), medication orders (diamonds, date only), and key events. "
                   "Hover any mark for details. " + (f"Showing {cap:,} of {n_lab:,} lab results (abnormal first); all are in the Laboratory tab. " if n_lab > cap else "")
                   + "The x-axis covers only this admission.")
        section("Event log", "Everything that happened during this admission, in order.")
        kinds = [t for t in EVENT_COLORS if t in set(j.EVENT_TYPE) and t != "NEXT_ADMISSION"]
        chosen = st.multiselect("Event types", kinds, default=[k for k in kinds if k not in ("LAB", "MEDICATION", "DIAGNOSIS", "PROCEDURE")], key="rc_kinds")
        e = j[j.EVENT_TYPE.isin(chosen)]
        st.dataframe(e[["EVENT_SEQ", "EVENT_TIME", "HOURS_SINCE_ADMIT", "EVENT_TYPE", "DETAIL"]].rename(columns={
            "EVENT_SEQ": "#", "EVENT_TIME": "Time", "HOURS_SINCE_ADMIT": "Hours from admission", "EVENT_TYPE": "Type", "DETAIL": "Detail"}),
            hide_index=True, width="stretch", height=380,
            column_config={"Time": st.column_config.DatetimeColumn(format="DD MMM YYYY, HH:mm"), "Hours from admission": st.column_config.NumberColumn(format="%.1f")})
        st.caption(f"{len(e):,} of {len(j):,} events shown.")
    with tabs[1]:
        _labs_tab(j, a, ref)
    with tabs[2]:
        _meds_tab(rx, a)
    with tabs[3]:
        _units_tab(tr, icu, a)
    with tabs[4]:
        _coding_tab(j)
    with tabs[5]:
        ck = _checks(a, j, rx, tr, icu, sid)
        st.dataframe(ck, hide_index=True, width="stretch")
        ok = (ck.Result == "Passed").all()
        callout("All consistency checks passed for this admission." if ok else
                "One or more checks need review; the detail column explains what differs in the source data.", "good" if ok else "warn")

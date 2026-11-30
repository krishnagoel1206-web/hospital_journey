"""AI Hospital Intelligence & Patient Journey Platform - Streamlit dashboard.

Reads only the pipeline outputs (Parquet + metrics) from an outputs/<run> folder:
    streamlit run dashboard/app.py
    streamlit run dashboard/app.py -- --out outputs/synthetic
"""
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ui import *  # noqa: F401,F403  (shared helpers and palette)
import ui

st.set_page_config(page_title="Hospital Intelligence", page_icon="🏥", layout="wide")


# ----------------------------------------------------------------------------- sidebar
available = runs()
if not available:
    st.error("No pipeline outputs found under outputs/. Run `python run_pipeline.py --data ... --out outputs/<name>` first.")
    st.stop()
default = Path(cli_out()).name if cli_out() else ("synthetic" if "synthetic" in available else available[0])
run = st.sidebar.selectbox("Output run", available, index=available.index(default) if default in available else 0)
OUT = ROOT / "outputs" / run
PQ = OUT / "parquet"
PAGES = ["Hospital Overview", "Patient Journey", "Disease Intelligence", "Clinical Pathways", "Treatment Patterns"]
_goto = st.session_state.pop("_goto", None)      # drill-down from a disease page to one admission
if _goto:
    st.session_state.update({"view": "Patient Journey", "sid": _goto[0], "hadm": _goto[1], "only_pred": False})
view = st.sidebar.radio("Section", PAGES, key="view")
synthetic = is_synthetic(OUT)
st.sidebar.caption(f"Folder: outputs/{run}")

st.title("AI Hospital Intelligence & Patient Journey Platform")
if synthetic:
    st.warning("**Synthetic data** (MIMIC-III schema, generated from the 100-patient demo). Numbers show that the "
               "pipeline works and scales; they are **not clinical findings**.")
else:
    st.info("MIMIC-III demo data (100 real, de-identified patients). Small sample: treat model results as a check, "
            "not evidence.")

full = read_pq(str(PQ / "features" / "features_full"))
if full.empty:
    st.error("features_full not found - run the pipeline through the 'features' stage.")
    st.stop()

# ============================================================================= HOSPITAL VIEW
if view == "Hospital Overview":
    icu = read_pq(str(PQ / "integrated" / "icu_level"), ["ICUSTAY_ID", "ICU_LOS_DAYS"])
    surv = full[full.HOSPITAL_EXPIRE_FLAG == 0]
    kpi_row([("Patients", f"{full.SUBJECT_ID.nunique():,}"), ("Admissions", f"{len(full):,}"),
             ("ICU stays", f"{len(icu):,}"), ("In-hospital mortality", f"{full.HOSPITAL_EXPIRE_FLAG.mean():.1%}"),
             ("Median LOS (days)", f"{full.HOSP_LOS_DAYS.median():.1f}"),
             ("30-day readmission", f"{surv.READMIT_30D.mean():.1%}")])

    t1, t2, t3, t4, t5 = st.tabs(["Pathways", "Resources", "Mortality models", "Scalability", "Streaming"])

    with t1:
        c1, c2 = st.columns(2)
        dx = csv(OUT, "top_diagnoses").head(15)
        if not dx.empty:
            dx["LABEL"] = dx.ICD9_CODE.astype(str) + " " + dx.TITLE.fillna("")
            c1.altair_chart(bar(dx, "N_ADMISSIONS:Q", "LABEL:N", "Most common diagnoses",
                                tooltip=["LABEL", "N_ADMISSIONS", "MORTALITY", "MEAN_LOS_DAYS", "READMIT_30D_RATE"]),
                            width="stretch")
        rx = csv(OUT, "top_drugs").head(15)
        if not rx.empty:
            c2.altair_chart(bar(rx, "N_PRESCRIPTIONS:Q", "DRUG:N", "Most prescribed drugs"), width="stretch")
        px_ = csv(OUT, "top_procedures").head(10)
        st.subheader("Care-unit pathways and outcomes")
        cu = csv(OUT, "care_unit_path_outcomes")
        if not cu.empty:
            c1, c2 = st.columns(2)
            c1.altair_chart(bar(cu.head(12), "N_ADMISSIONS:Q", "CARE_UNIT_PATH:N", "Admissions per pathway"),
                            width="stretch")
            c2.altair_chart(bar(cu.head(12), "MORTALITY:Q", "CARE_UNIT_PATH:N", "Mortality per pathway",
                                sort=list(cu.head(12).CARE_UNIT_PATH)), width="stretch")
            st.dataframe(cu, width="stretch", hide_index=True)
        c1, c2 = st.columns(2)
        c1.markdown("**Milestone event sequences**")
        c1.dataframe(csv(OUT, "event_sequence_outcomes"), width="stretch", hide_index=True)
        c2.markdown("**Frequent care-unit sequences (PrefixSpan)**")
        c2.dataframe(csv(OUT, "care_unit_sequential_patterns"), width="stretch", hide_index=True)
        st.markdown("**Frequent diagnosis combinations (FP-Growth) and their outcomes**")
        st.dataframe(csv(OUT, "fpgrowth_itemsets"), width="stretch", hide_index=True)
        st.markdown("**Association rules by lift**")
        st.dataframe(csv(OUT, "fpgrowth_rules"), width="stretch", hide_index=True)
        if not px_.empty:
            st.markdown("**Most common procedures**")
            st.dataframe(px_, width="stretch", hide_index=True)

    with t2:
        # active period (1%-99% of ICU patient-days) - the same series the forecast was trained on
        tot = read_pq(str(PQ / "analytics" / "icu_monthly_census_active"))
        if tot.empty:
            tot = read_pq(str(PQ / "analytics" / "icu_monthly_census_total"))
        fc = csv(OUT, "icu_forecast_next12")
        ho = csv(OUT, "icu_forecast_holdout")
        rep = read_json(str(OUT / "metrics" / "resources_report.json"))
        if not tot.empty:
            tot["MONTH"] = pd.to_datetime(tot["MONTH"])
            tot = tot.sort_values("MONTH")
            years = st.slider("Years of ICU history to show", 1, max(1, int(len(tot) / 12)), min(10, max(1, int(len(tot) / 12))))
            hist = tot.tail(12 * years).assign(SERIES="actual")
            layers = [hist.rename(columns={"CENSUS": "VALUE"})[["MONTH", "VALUE", "SERIES"]]]
            if not ho.empty:
                layers.append(ho.assign(MONTH=pd.to_datetime(ho.MONTH), VALUE=ho.PREDICTED, SERIES="holdout prediction")[["MONTH", "VALUE", "SERIES"]])
            if not fc.empty:
                layers.append(fc.assign(MONTH=pd.to_datetime(fc.MONTH), VALUE=fc.FORECAST_CENSUS, SERIES="12-month forecast")[["MONTH", "VALUE", "SERIES"]])
            df = pd.concat(layers)
            ch = alt.Chart(df).mark_line(strokeWidth=2).encode(
                x=alt.X("MONTH:T", title=None), y=alt.Y("VALUE:Q", title="avg daily ICU census"),
                color=alt.Color("SERIES:N", scale=alt.Scale(domain=["actual", "holdout prediction", "12-month forecast"],
                                                            range=[SERIES[0], SERIES[1], SERIES[2]]), title=None),
                tooltip=["MONTH:T", alt.Tooltip("VALUE:Q", format=".2f"), "SERIES:N"])
            st.altair_chart(ch.properties(title="ICU occupancy (monthly mean of daily census) and forecast", height=300),
                            width="stretch")
            f = rep.get("forecast", {})
            if "mae_rmse" in f:
                st.caption("Holdout (last 24 months) MAE / RMSE - " + ", ".join(
                    f"{k}: {v[0]:.3f} / {v[1]:.3f}" for k, v in f["mae_rmse"].items()))
            st.caption("MIMIC-III shifts each patient's dates randomly, so calendar trends are not the real hospital's history.")
        unit = read_pq(str(PQ / "analytics" / "icu_monthly_census_by_unit"))
        if not unit.empty:
            unit["MONTH"] = pd.to_datetime(unit["MONTH"])
            end = pd.to_datetime(tot.MONTH).max() if not tot.empty else unit.MONTH.max()
            u = unit[(unit.MONTH > end - pd.DateOffset(years=5)) & (unit.MONTH <= end)]
            ch = alt.Chart(u).mark_line(strokeWidth=1.5, color=SERIES[0]).encode(
                x=alt.X("MONTH:T", title=None), y=alt.Y("AVG_DAILY_CENSUS:Q", title="census"),
                tooltip=["MONTH:T", "CARE_UNIT", alt.Tooltip("AVG_DAILY_CENSUS:Q", format=".2f")]
            ).properties(height=90).facet(row=alt.Row("CARE_UNIT:N", title=None))
            st.markdown("**Occupancy by ICU care unit (last 5 years)**")
            st.altair_chart(ch, width="stretch")
        c1, c2 = st.columns(2)
        los = csv(OUT, "los_histogram")
        if not los.empty:
            for c, kind in ((c1, "hospital"), (c2, "icu")):
                d = los[los.KIND == kind]
                c.altair_chart(alt.Chart(d).mark_bar(color=SERIES[0], cornerRadiusEnd=4).encode(
                    x=alt.X("LOS_DAY_BIN:O", title="days (30 = 30+)"), y=alt.Y("N:Q", title="stays"),
                    tooltip=["LOS_DAY_BIN", "N"]).properties(title=f"{kind.capitalize()} LOS distribution", height=240),
                    width="stretch")
        st.dataframe(csv(OUT, "los_by_admission_type"), width="stretch", hide_index=True)
        c1, c2 = st.columns(2)
        flows = csv(OUT, "transfer_flows")
        if not flows.empty:
            c1.altair_chart(alt.Chart(flows).mark_rect().encode(
                x=alt.X("TO_UNIT:N", title="to"), y=alt.Y("FROM_UNIT:N", title="from"),
                color=alt.Color("N:Q", scale=alt.Scale(range=["#cce3fd", "#0e3d7e"]), title="transfers"),
                tooltip=["FROM_UNIT", "TO_UNIT", "N"]).properties(title="Transfer flows between units", height=300),
                width="stretch")
        hr = csv(OUT, "admissions_by_hour")
        if not hr.empty:
            types = list(hr.groupby("ADMISSION_TYPE").N.sum().sort_values(ascending=False).index[:4])
            c2.altair_chart(alt.Chart(hr[hr.ADMISSION_TYPE.isin(types)]).mark_line(point=True, strokeWidth=2).encode(
                x=alt.X("HOUR:O", title="hour of admission"), y=alt.Y("N:Q", title="admissions"),
                color=alt.Color("ADMISSION_TYPE:N", scale=alt.Scale(domain=types, range=SERIES[:len(types)]), title=None),
                tooltip=["ADMISSION_TYPE", "HOUR", "N"]).properties(title="Admissions by hour and type", height=300),
                width="stretch")
        md = csv(OUT, "medication_demand")
        if not md.empty:
            st.altair_chart(bar(md.head(15), "DRUG_DAYS:Q", "DRUG:N", "Medication demand (drug-days)"),
                            width="stretch")

    with t3:
        mm = read_json(str(OUT / "metrics" / "model_metrics.json"))
        if not mm:
            st.info("Run the 'model' stage to see model results.")
        else:
            sp = mm["split"]
            st.markdown(f"Early mortality prediction from the **first 24 hours** only. Patient-level split: "
                        f"train {sp['train']['admissions']:,} admissions ({sp['patients']['train']:,} patients), "
                        f"test {sp['test']['admissions']:,} admissions ({sp['patients']['test']:,} patients); "
                        f"test mortality {sp['test']['mortality']:.1%}. Class weights "
                        f"{sp['class_weights']}. Best by ROC-AUC: **{mm['best_model']}**.")
            comp = csv(OUT, "model_comparison")
            st.dataframe(comp, width="stretch", hide_index=True)
            if mm.get("grouped_cv_5fold"):
                cv = pd.DataFrame([{"model": k, **{x: v[x] for x in ("roc_auc_mean", "roc_auc_sd", "pr_auc_mean", "pr_auc_sd")}}
                                   for k, v in mm["grouped_cv_5fold"].items()])
                st.markdown("**5-fold patient-grouped cross-validation** (more reliable than one small test split)")
                st.dataframe(cv, width="stretch", hide_index=True)
            roc = pd.concat([pd.DataFrame({"FPR": r["roc_curve"]["fpr"], "TPR": r["roc_curve"]["tpr"],
                                           "MODEL": f"{n} (AUC {r['roc_auc']:.3f})", "M": n})
                             for n, r in mm["results"].items()])
            dom = [f"{n} (AUC {r['roc_auc']:.3f})" for n, r in mm["results"].items()]
            c1, c2 = st.columns(2)
            c1.altair_chart(alt.Chart(roc).mark_line(strokeWidth=2).encode(
                x=alt.X("FPR:Q", title="false positive rate"), y=alt.Y("TPR:Q", title="true positive rate"),
                color=alt.Color("MODEL:N", scale=alt.Scale(domain=dom, range=[MODEL_COLORS[n] for n in mm["results"]]),
                                title=None, legend=alt.Legend(orient="bottom", columns=2)),
                tooltip=["MODEL", "FPR", "TPR"]).properties(title="ROC curves (test set)", height=360),
                width="stretch")
            fi = read_json(str(OUT / "metrics" / "feature_importance.json"))
            m = c2.selectbox("Feature importance for", list(fi), index=list(fi).index(mm["best_model"]))
            d = pd.DataFrame(fi[m]["features"][:15]).assign(ABS=lambda x: x.value.abs())
            c2.altair_chart(bar(d, "ABS:Q", "feature:N", f"Top features - {m} ({fi[m]['kind']})",
                                tooltip=["feature", "value"], height=360), width="stretch")
            cm = pd.DataFrame([{"model": n, **r["confusion_matrix"]} for n, r in mm["results"].items()])
            st.markdown("**Confusion matrices (threshold 0.5 on class-weighted models)**")
            st.dataframe(cm, width="stretch", hide_index=True)

    with t4:
        sc = csv(OUT, "scalability_results")
        if sc.empty:
            st.info("Run `python run_pipeline.py ... --stage scalability` to produce scalability results.")
        else:
            size = sc[sc.experiment == "data_size"]
            tot = size.groupby(["fraction", "lab_rows"], as_index=False).seconds.sum()
            c1, c2 = st.columns(2)
            c1.altair_chart(alt.Chart(size).mark_line(point=True, strokeWidth=2).encode(
                x=alt.X("fraction:O", title="share of patients"), y=alt.Y("seconds:Q"),
                color=alt.Color("stage:N", scale=alt.Scale(domain=["ingest", "integrate", "journey", "features", "model"],
                                                           range=SERIES[:5]), title=None),
                tooltip=["stage", "fraction", "patients", "lab_rows", "seconds"]).properties(
                title="Stage time vs data size", height=320), width="stretch")
            part = sc[sc.experiment == "shuffle_partitions"]
            c2.altair_chart(alt.Chart(part).mark_bar().encode(
                x=alt.X("shuffle_partitions:O", title="spark.sql.shuffle.partitions"), y=alt.Y("sum(seconds):Q", title="seconds"),
                color=alt.Color("stage:N", scale=alt.Scale(domain=["ingest", "integrate", "journey", "features"],
                                                           range=SERIES[:4]), title=None),
                tooltip=["stage", "shuffle_partitions", "seconds"]).properties(
                title="Ingest -> features time by shuffle partitions (100%)", height=320), width="stretch")
            st.dataframe(tot.rename(columns={"seconds": "total_seconds"}), width="stretch", hide_index=True)
            st.dataframe(sc, width="stretch", hide_index=True)

    with t5:
        sr = read_json(str(OUT / "metrics" / "streaming_report.json"))
        if not sr:
            st.info("Run the 'streaming' stage.")
        else:
            kpi_row([("Lab rows replayed", f"{sr['rows_replayed']:,}"), ("Micro-batches", len(sr["micro_batches"])),
                     ("Admissions tracked", f"{sr['final_state_totals']['admissions']:,}"),
                     ("Abnormal labs counted", f"{sr['final_state_totals']['abnormal']:,}")])
            mb = pd.DataFrame(sr["micro_batches"])
            st.altair_chart(alt.Chart(mb).mark_bar(color=SERIES[0], cornerRadiusEnd=4).encode(
                x=alt.X("batch_id:O", title="micro-batch"), y=alt.Y("rows_per_second:Q", title="rows / second"),
                tooltip=list(mb.columns)).properties(title="Streaming throughput per micro-batch", height=260),
                width="stretch")
            fin = read_pq(str(OUT / "streaming" / "running_abnormal_counts_final"))
            if not fin.empty:
                st.markdown("**Admissions with the most abnormal labs (final streaming state)**")
                st.dataframe(fin.sort_values("ABNORMAL_COUNT", ascending=False).head(20), width="stretch",
                             hide_index=True)

# ============================================================================= PATIENT VIEW
elif view == "Patient Journey":
    preds = read_pq(str(PQ / "model" / "predictions"))
    h24 = read_pq(str(PQ / "features" / "features_24h"))
    st.sidebar.markdown("---")
    st.session_state.setdefault("only_pred", True)
    only_pred = st.sidebar.checkbox("Only admissions with a risk prediction", key="only_pred")
    pool = full[full.HADM_ID.isin(preds.HADM_ID)] if (only_pred and not preds.empty) else full
    subjects = sorted(pool.SUBJECT_ID.unique())
    if st.session_state.get("sid") not in subjects:
        st.session_state.pop("sid", None)
    sid = st.sidebar.selectbox("Patient (SUBJECT_ID)", subjects, key="sid")
    adms = full[full.SUBJECT_ID == sid].sort_values("ADMITTIME")
    if st.session_state.get("hadm") not in list(adms.HADM_ID):
        st.session_state.pop("hadm", None)
    hadm = st.sidebar.selectbox("Admission (HADM_ID)", list(adms.HADM_ID), key="hadm",
                                format_func=lambda h: f"{h} - {adms.set_index('HADM_ID').loc[h, 'ADMITTIME']:%Y-%m-%d}")
    a = adms.set_index("HADM_ID").loc[hadm]

    st.subheader(f"Patient {sid} - admission {hadm}")
    p = preds[preds.HADM_ID == hadm]
    risk = f"{p.MORTALITY_RISK.iloc[0]:.1%}" if not p.empty else "n/a"
    kpi_row([("Age", f"{a.AGE:.0f}" if pd.notna(a.AGE) else "n/a"), ("Gender", a.GENDER),
             ("Admission type", a.ADMISSION_TYPE), ("Predicted mortality risk (24 h)", risk),
             ("Outcome", "died in hospital" if a.HOSPITAL_EXPIRE_FLAG == 1 else "survived"),
             ("Hospital LOS (days)", f"{a.HOSP_LOS_DAYS:.1f}")])
    if not p.empty:
        st.caption(f"Model: {p.MODEL.iloc[0]}; this admission was in the **{p.SPLIT.iloc[0]}** set"
                   + (" (seen in training, so its risk is optimistic)." if p.SPLIT.iloc[0] == "train" else "."))
    else:
        st.caption("No risk prediction: admission is outside the 24-hour cohort (under 18, or discharged/died within 24 h).")

    # ------------------------------------------------------------------ data for this admission
    j = journey_for(str(PQ / "journey" / "journey_events"), int(hadm)).copy()
    admit, disch = pd.Timestamp(a.ADMITTIME), pd.Timestamp(a.DISCHTIME)
    day0 = admit.normalize()
    died = a.HOSPITAL_EXPIRE_FLAG == 1

    def day_of(ts):          # calendar day of the stay: admission date = day 1, earlier = 0
        return ((ts.dt.normalize() - day0).dt.days + 1).clip(lower=0)

    def day_label(d):
        return "Before admission day" if d == 0 else f"Day {d} - {(day0 + pd.Timedelta(days=d - 1)):%Y-%m-%d}"

    j["DAY"] = day_of(j.EVENT_TIME)
    rx = read_filtered(str(PQ / "clean" / "PRESCRIPTIONS"), "HADM_ID", int(hadm),
                       ["DRUG", "DRUG_TYPE", "DOSE_VAL_RX", "DOSE_UNIT_RX", "ROUTE", "PROD_STRENGTH", "STARTDATE", "ENDDATE"])
    if not rx.empty:
        rx = rx[rx.STARTDATE <= disch].copy()
        rx["ENDDATE"] = rx.ENDDATE.fillna(rx.STARTDATE)
        rx["START_DAY"], rx["END_DAY"] = day_of(rx.STARTDATE), day_of(rx.ENDDATE)
        rx["DAYS"] = (rx.ENDDATE - rx.STARTDATE).dt.days + 1
        rx["DOSE"] = (rx.DOSE_VAL_RX.fillna("") + " " + rx.DOSE_UNIT_RX.fillna("")).str.strip()
        rx = rx.sort_values(["STARTDATE", "DRUG"])
    tr = read_filtered(str(PQ / "clean" / "TRANSFERS"), "HADM_ID", int(hadm),
                       ["EVENTTYPE", "PREV_CAREUNIT", "CURR_CAREUNIT", "CURR_WARDID", "INTIME", "OUTTIME", "LOS_HOURS"])
    if not tr.empty:
        tr = tr[tr.EVENTTYPE != "discharge"].sort_values("INTIME").copy()
        tr["UNIT"] = tr.CURR_CAREUNIT.fillna("WARD")
        tr["OUT"] = tr.OUTTIME.fillna(disch)
    icu = read_filtered(str(PQ / "integrated" / "icu_level"), "HADM_ID", int(hadm),
                        ["ICUSTAY_ID", "FIRST_CAREUNIT", "LAST_CAREUNIT", "INTIME", "OUTTIME", "ICU_LOS_DAYS",
                         "HOURS_ADMIT_TO_ICU", "DIED_IN_ICU"])
    icu = icu.sort_values("INTIME") if not icu.empty else icu
    adm_row = read_filtered(str(PQ / "integrated" / "admission_level"), "HADM_ID", int(hadm), ["ADMIT_DIAGNOSIS"])
    complaint = adm_row.ADMIT_DIAGNOSIS.iloc[0] if not adm_row.empty and pd.notna(adm_row.ADMIT_DIAGNOSIS.iloc[0]) else None

    lab = j[j.EVENT_TYPE == "LAB"].copy()
    if not lab.empty:
        parts = lab.DETAIL.str.split(" = ", n=1, expand=True)
        lab["TEST"] = parts[0]
        lab["RESULT"] = parts[1].str.replace(" (abnormal)", "", regex=False).str.strip() if parts.shape[1] > 1 else ""
        lab["STATUS"] = lab.IS_ABNORMAL.map({1: "abnormal", 0: "normal"}).fillna("normal")
    dx = j[j.EVENT_TYPE == "DIAGNOSIS"].sort_values("VALUENUM")
    pr = j[j.EVENT_TYPE == "PROCEDURE"].sort_values("VALUENUM")
    nxt = j[j.EVENT_TYPE == "NEXT_ADMISSION"]
    last_day = int(day_of(pd.Series([disch])).iloc[0])
    med_adm = rx[rx.START_DAY <= 1] if not rx.empty else rx

    tabs = st.tabs(["Journey summary", "Day by day", "Medications", "Lab tests", "Diagnoses & procedures",
                    "Care units & ICU", "Timeline & event log", "Risk features"])

    # ------------------------------------------------------------------ 1. summary
    with tabs[0]:
        steps = [f"**Admitted** on {admit:%Y-%m-%d at %H:%M} as **{a.ADMISSION_TYPE}** admission via "
                 f"{a.ADMISSION_LOCATION}" + (f", for: *{complaint}*" if complaint else "") + "."]
        steps.append(f"**Patient:** {a.GENDER}, age {a.AGE:.0f}{' (90 = 90 or older)' if a.AGE >= 90 else ''}, "
                     f"insurance {a.INSURANCE}, ethnicity {a.ETHNICITY}. "
                     f"Previous admissions in this dataset: {int(a.N_PREV_ADMISSIONS)}.")
        if not med_adm.empty:
            names = list(dict.fromkeys(med_adm.DRUG))
            steps.append(f"**Medications ordered on the admission day:** {len(names)} drugs - "
                         + ", ".join(names[:12]) + (f" and {len(names) - 12} more" if len(names) > 12 else "")
                         + ". (Full list in the Medications tab.)")
        else:
            steps.append("**Medications ordered on the admission day:** none recorded.")
        if not icu.empty:
            for _, r in icu.iterrows():
                steps.append(f"**ICU stay** in {r.FIRST_CAREUNIT}"
                             + (f" (moved to {r.LAST_CAREUNIT})" if r.LAST_CAREUNIT != r.FIRST_CAREUNIT else "")
                             + f": entered {r.INTIME:%Y-%m-%d %H:%M}, {max(r.HOURS_ADMIT_TO_ICU, 0):.1f} h after admission, "
                             f"stayed {r.ICU_LOS_DAYS:.1f} days.")
        else:
            steps.append("**No ICU stay** in this admission.")
        if not tr.empty:
            path = [u for i, u in enumerate(tr.UNIT) if i == 0 or u != tr.UNIT.iloc[i - 1]]
            steps.append("**Care-unit path:** " + " → ".join(path) + ".")
        steps.append(f"**During the stay:** {len(lab):,} lab results ({int(lab.IS_ABNORMAL.fillna(0).sum()) if len(lab) else 0:,} abnormal), "
                     f"{len(rx):,} medication orders for {rx.DRUG.nunique() if len(rx) else 0} different drugs, "
                     f"{len(pr)} procedures.")
        if len(dx):
            steps.append(f"**Diagnoses coded at discharge:** {len(dx)}. Main diagnosis: {dx.DETAIL.iloc[0]}.")
        steps.append((f"**Died in hospital** on {disch:%Y-%m-%d at %H:%M}" if died else
                      f"**Discharged** on {disch:%Y-%m-%d at %H:%M} to {a.DISCHARGE_LOCATION}")
                     + f", after {a.HOSP_LOS_DAYS:.1f} days in hospital.")
        if len(nxt):
            steps.append(f"**Next admission:** {nxt.DETAIL.iloc[0]}"
                         + (" - counts as a 30-day readmission." if a.READMIT_30D == 1 else "."))
        elif not died:
            steps.append("**No later admission** in this dataset.")
        st.markdown("\n".join(f"{i}. {s}" for i, s in enumerate(steps, 1)))
        st.caption("Medications are hospital orders from PRESCRIPTIONS; MIMIC-III does not record what the patient "
                   "was taking at home before admission. Diagnoses and procedures have no timestamp in MIMIC-III "
                   "(they are coded at discharge).")
        st.markdown("**All admissions of this patient**")
        st.dataframe(adms[["HADM_ID", "ADMITTIME", "DISCHTIME", "ADMISSION_TYPE", "PRIMARY_DX_TITLE", "HOSP_LOS_DAYS",
                           "ICU_LOS_DAYS", "CARE_UNIT_PATH_RAW", "HOSPITAL_EXPIRE_FLAG", "READMIT_30D"]],
                     width="stretch", hide_index=True)

    # ------------------------------------------------------------------ 2. day by day
    with tabs[1]:
        stay = j[~j.EVENT_TYPE.isin(["DIAGNOSIS", "PROCEDURE", "NEXT_ADMISSION"])]
        days = list(range(int(stay.DAY.min()), last_day + 1))
        rows = []
        for d in days:
            d_start = day0 + pd.Timedelta(days=d - 1)
            d_end = d_start + pd.Timedelta(days=1)
            units = list(dict.fromkeys(tr[(tr.INTIME < d_end) & (tr.OUT >= d_start)].UNIT)) if (d > 0 and not tr.empty) else []
            ev = stay[(stay.DAY == d) & stay.EVENT_TYPE.isin(["ADMISSION", "TRANSFER", "ICU_IN", "ICU_OUT", "DISCHARGE"])]
            rows.append({"Day": "Before" if d == 0 else d,
                         "Date": "" if d == 0 else f"{d_start:%Y-%m-%d}",
                         "Care unit(s)": " → ".join(units),
                         "Medications started": int((rx.START_DAY == d).sum()) if len(rx) else 0,
                         "Medications active": int(((rx.START_DAY <= d) & (rx.END_DAY >= d)).sum()) if len(rx) else 0,
                         "Lab results": int((lab.DAY == d).sum()) if len(lab) else 0,
                         "Abnormal labs": int(lab[lab.DAY == d].IS_ABNORMAL.fillna(0).sum()) if len(lab) else 0,
                         "Key events": "; ".join(f"{t:%H:%M} {x}" for t, x in zip(ev.EVENT_TIME, ev.DETAIL))})
        per_day = pd.DataFrame(rows)
        cnt = stay[stay.EVENT_TYPE.isin(["LAB", "MEDICATION"])].groupby(["DAY", "EVENT_TYPE"]).size().reset_index(name="N")
        if len(cnt):
            st.altair_chart(alt.Chart(cnt).mark_bar(stroke="#ffffff", strokeWidth=1).encode(
                x=alt.X("DAY:O", title="day of stay (0 = before the admission day)"), y=alt.Y("N:Q", title="events"),
                color=alt.Color("EVENT_TYPE:N", scale=alt.Scale(domain=["LAB", "MEDICATION"],
                                                                range=[EVENT_COLORS["LAB"], EVENT_COLORS["MEDICATION"]]), title=None),
                tooltip=["DAY", "EVENT_TYPE", "N"]).properties(title="Lab results and new medication orders per day", height=220),
                width="stretch")
        st.dataframe(per_day, width="stretch", hide_index=True, height=min(420, 60 + 35 * len(per_day)))
        d = st.selectbox("Show one day in detail", days, index=days.index(1) if 1 in days else 0, format_func=day_label)
        ev = stay[(stay.DAY == d) & ~stay.EVENT_TYPE.isin(["LAB", "MEDICATION"])]
        st.markdown(f"#### {day_label(d)}")
        if len(ev):
            st.markdown("\n".join(f"- **{t:%H:%M}** - {ty.replace('_', ' ').title()}: {x}"
                                  for t, ty, x in zip(ev.EVENT_TIME, ev.EVENT_TYPE, ev.DETAIL)))
        c1, c2 = st.columns(2)
        act = rx[(rx.START_DAY <= d) & (rx.END_DAY >= d)].copy() if len(rx) else rx
        c1.markdown(f"**Medications on this day** ({len(act)})")
        if len(act):
            act["STARTED"] = act.START_DAY.eq(d).map({True: "started today", False: "continuing"})
            c1.dataframe(act[["DRUG", "DOSE", "ROUTE", "STARTED", "STARTDATE", "ENDDATE"]], width="stretch",
                         hide_index=True, height=360)
        dl = lab[lab.DAY == d].sort_values(["IS_ABNORMAL", "EVENT_TIME"], ascending=[False, True]) if len(lab) else lab
        c2.markdown(f"**Lab results on this day** ({len(dl)}, abnormal first)")
        if len(dl):
            c2.dataframe(dl[["EVENT_TIME", "TEST", "RESULT", "STATUS"]], width="stretch", hide_index=True, height=360)

    # ------------------------------------------------------------------ 3. medications
    with tabs[2]:
        if rx.empty:
            st.info("No medication orders recorded for this admission.")
        else:
            kpi_row([("Medication orders", f"{len(rx):,}"), ("Different drugs", rx.DRUG.nunique()),
                     ("Ordered on admission day", med_adm.DRUG.nunique()),
                     ("Most used route", rx.ROUTE.mode().iloc[0] if rx.ROUTE.notna().any() else "n/a")])
            st.markdown("**Medications ordered on the admission day**")
            st.dataframe(med_adm[["DRUG", "DOSE", "ROUTE", "PROD_STRENGTH", "DRUG_TYPE", "STARTDATE", "ENDDATE", "DAYS"]],
                         width="stretch", hide_index=True, height=min(320, 60 + 35 * len(med_adm)))
            g = rx.assign(END_PLUS=rx.ENDDATE + pd.Timedelta(days=1))
            top = g.groupby("DRUG").DAYS.sum().sort_values(ascending=False)
            shown = list(top.index[:50])
            g = g[g.DRUG.isin(shown)]
            order = list(g.groupby("DRUG").STARTDATE.min().sort_values().index)
            st.altair_chart(alt.Chart(g).mark_bar(color=SERIES[0], cornerRadius=3, height=10).encode(
                x=alt.X("STARTDATE:T", title=None), x2="END_PLUS:T", y=alt.Y("DRUG:N", sort=order, title=None),
                tooltip=["DRUG", "DOSE", "ROUTE", "STARTDATE:T", "ENDDATE:T", "DAYS"]).properties(
                title="When each drug was given" + (f" (50 longest-running of {len(top)} drugs)" if len(top) > 50 else ""),
                height=max(160, 18 * len(order))), width="stretch")
            st.markdown("**All medication orders in this admission**")
            st.dataframe(rx[["STARTDATE", "ENDDATE", "DAYS", "DRUG", "DOSE", "ROUTE", "PROD_STRENGTH", "DRUG_TYPE"]],
                         width="stretch", hide_index=True, height=420)

    # ------------------------------------------------------------------ 4. labs
    with tabs[3]:
        if lab.empty:
            st.info("No lab results linked to this admission.")
        else:
            summ = (lab.groupby("TEST").agg(RESULTS=("TEST", "size"), ABNORMAL=("IS_ABNORMAL", lambda s: int(s.fillna(0).sum())),
                                            FIRST=("VALUENUM", "first"), LAST=("VALUENUM", "last"),
                                            MIN=("VALUENUM", "min"), MAX=("VALUENUM", "max"))
                    .reset_index().sort_values(["ABNORMAL", "RESULTS"], ascending=False))
            kpi_row([("Lab results", f"{len(lab):,}"), ("Different tests", len(summ)),
                     ("Abnormal results", f"{int(lab.IS_ABNORMAL.fillna(0).sum()):,}"),
                     ("Abnormal share", f"{lab.IS_ABNORMAL.fillna(0).mean():.0%}")])
            numeric = lab[lab.VALUENUM.notna()]
            choices = list(numeric.TEST.value_counts().index)
            if choices:
                t = st.selectbox("Lab test trend", choices)
                d = numeric[numeric.TEST == t]
                base = alt.Chart(d).encode(x=alt.X("EVENT_TIME:T", title=None), y=alt.Y("VALUENUM:Q", title=t, scale=alt.Scale(zero=False)))
                pts = base.mark_circle(size=70, stroke="#ffffff", strokeWidth=1).encode(
                    color=alt.Color("STATUS:N", scale=alt.Scale(domain=["normal", "abnormal"], range=[SERIES[0], SERIES[1]]), title=None),
                    tooltip=["EVENT_TIME:T", "TEST", "RESULT", "STATUS"])
                st.altair_chart((base.mark_line(color="#9c9c9c", strokeWidth=1.5) + pts).properties(
                    title=f"{t} over the stay ({len(d)} results)", height=280), width="stretch")
            c1, c2 = st.columns(2)
            c1.markdown("**Summary per test** (most abnormal first)")
            c1.dataframe(summ, width="stretch", hide_index=True, height=420)
            c2.markdown("**All lab results in time order**")
            c2.dataframe(lab[["EVENT_TIME", "TEST", "RESULT", "STATUS"]], width="stretch", hide_index=True, height=420)

    # ------------------------------------------------------------------ 5. diagnoses & procedures
    with tabs[4]:
        c1, c2 = st.columns(2)
        c1.markdown(f"**Diagnoses** ({len(dx)}, in coded priority order)")
        c1.dataframe(pd.DataFrame({"#": dx.VALUENUM.astype("Int64"), "ICD-9": dx.CODE, "Diagnosis": dx.DETAIL}),
                     width="stretch", hide_index=True, height=460)
        c2.markdown(f"**Procedures** ({len(pr)})")
        c2.dataframe(pd.DataFrame({"#": pr.VALUENUM.astype("Int64"), "ICD-9": pr.CODE, "Procedure": pr.DETAIL}),
                     width="stretch", hide_index=True, height=460)
        st.caption("MIMIC-III stores these codes without a time; they are assigned at discharge for the whole stay.")

    # ------------------------------------------------------------------ 6. care units & ICU
    with tabs[5]:
        if tr.empty:
            st.info("No transfer records for this admission.")
        else:
            units = list(dict.fromkeys(tr.UNIT))
            st.altair_chart(alt.Chart(tr).mark_bar(cornerRadius=3, height=18).encode(
                x=alt.X("INTIME:T", title=None), x2="OUT:T", y=alt.Y("UNIT:N", sort=units, title=None),
                color=alt.Color("UNIT:N", scale=alt.Scale(domain=units, range=SERIES[:len(units)]), legend=None),
                tooltip=["UNIT", "CURR_WARDID", "INTIME:T", "OUT:T", "LOS_HOURS"]).properties(
                title="Where the patient was", height=60 + 34 * len(units)), width="stretch")
            st.markdown("**Location history**")
            st.dataframe(tr.rename(columns={"OUT": "UNTIL"})[["INTIME", "UNTIL", "UNIT", "CURR_WARDID", "LOS_HOURS", "EVENTTYPE"]],
                         width="stretch", hide_index=True)
        st.markdown(f"**ICU stays** ({len(icu)})")
        if len(icu):
            st.dataframe(icu, width="stretch", hide_index=True)

    # ------------------------------------------------------------------ 7. timeline & event log
    with tabs[6]:
        types = [t for t in EVENT_COLORS if t in set(j.EVENT_TYPE)]
        chosen = st.multiselect("Event types", types, default=types)
        jj = j[j.EVENT_TYPE.isin(chosen)]
        if len(jj):
            ch = alt.Chart(jj).mark_circle(size=70, opacity=0.85, stroke="#ffffff", strokeWidth=1).encode(
                x=alt.X("HOURS_SINCE_ADMIT:Q", title="hours since admission"),
                y=alt.Y("EVENT_TYPE:N", sort=types, title=None),
                color=alt.Color("EVENT_TYPE:N", scale=alt.Scale(domain=list(EVENT_COLORS), range=list(EVENT_COLORS.values())),
                                legend=None),
                tooltip=["EVENT_SEQ", "EVENT_TIME:T", "EVENT_TYPE", "DETAIL", alt.Tooltip("HOURS_SINCE_ADMIT:Q", format=".1f")])
            rule = alt.Chart(pd.DataFrame({"x": [24]})).mark_rule(strokeDash=[4, 4], color="#666666").encode(x="x:Q")
            st.altair_chart((ch + rule).properties(title="Journey timeline (dashed line = 24 h prediction point)",
                                                    height=60 + 34 * len(types)).interactive(bind_y=False),
                            width="stretch")
        st.markdown(f"**Ordered event log** ({len(jj):,} of {len(j):,} events)")
        st.dataframe(jj[["EVENT_SEQ", "EVENT_TIME", "EVENT_TYPE", "DETAIL", "HOURS_SINCE_ADMIT"]], width="stretch",
                     hide_index=True, height=520)

    # ------------------------------------------------------------------ 8. risk features
    with tabs[7]:
        f = h24[h24.HADM_ID == hadm]
        if f.empty:
            st.info("This admission is outside the 24-hour prediction cohort.")
        else:
            st.markdown(f"Predicted in-hospital mortality risk 24 hours after admission: **{risk}**. "
                        "The model only sees the values below (first 24 hours).")
            kv = f.iloc[0].drop(labels=["SUBJECT_ID", "HADM_ID", "ADMITTIME", "HOSPITAL_EXPIRE_FLAG"], errors="ignore")
            st.dataframe(pd.DataFrame({"feature": kv.index,
                                       "value": ["" if pd.isna(v) else (str(round(v, 2)) if isinstance(v, float) else str(v))
                                                 for v in kv.values]}),
                         width="stretch", hide_index=True, height=520)

# ============================================================================= DISEASE PAGES
else:
    import disease_pages
    disease_pages.render(view, PQ, full)

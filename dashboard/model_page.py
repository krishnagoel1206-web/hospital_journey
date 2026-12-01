"""Dedicated presentation of outcome-model scope and evaluation evidence."""
import altair as alt
import pandas as pd
import streamlit as st

from ui import MODEL_COLORS, SERIES, bar, csv, kpi_row, read_json, read_pq


def open_patient_journey():
    """Navigation callback runs before the sidebar navigation widget is rendered."""
    st.session_state["view"] = "Patient Journey"


def render(out, pq, full):
    """Render the existing model outputs without recomputing or reinterpreting them."""
    metrics = read_json(str(out / "metrics" / "model_metrics.json"))
    if not metrics:
        st.info("Outcome-model outputs are not available for this patient group. Run the pipeline's `model` stage to add them.")
        return

    predictions = read_pq(str(pq / "model" / "predictions"), ["HADM_ID", "MORTALITY_RISK", "MODEL", "SPLIT"])
    split = metrics["split"]
    best = metrics["best_model"]
    best_result = metrics["results"][best]
    observed = full.HOSPITAL_EXPIRE_FLAG.mean()

    st.markdown("### Early outcome model")
    st.info("**For academic exploration only.** These are model estimates of recorded in-hospital mortality after the first 24 hours of an admission. They are not diagnoses, treatment advice, guaranteed outcomes, or what-if scenarios. The dashboard does not estimate how an individual outcome would change under a different treatment or care pathway. Candidate models are ranked on the same test split shown below, so the top score is not an independent final validation and may be optimistic.")
    kpi_row([
        ("Admissions in patient group", f"{len(full):,}"),
        ("Eligible after 24 hours", f"{len(predictions):,}"),
        ("Observed patient-group mortality", f"{observed:.1%}"),
        ("Highest test ROC-AUC", f"{best_result['roc_auc']:.3f}"),
        ("Top-ranked model", best),
    ])
    st.caption(f"The evaluation test set contains {split['test']['admissions']:,} admissions from {split['patients']['test']:,} held-out patients; "
               f"observed test mortality is {split['test']['mortality']:.1%}. Candidate models are ranked on this same split.")

    tabs = st.tabs(["What is predicted", "Test-set evaluation", "Technical detail"])

    with tabs[0]:
        left, right = st.columns([1.1, 0.9])
        with left:
            st.markdown("#### Prediction scope")
            st.markdown(
                "The model estimates the chance that an admission has a **recorded in-hospital death**. "
                "It uses only information available during the first 24 hours of the admission."
            )
            st.markdown("**Use Patient Journey for an individual record**")
            st.caption("There, an estimate is shown only when that admission is eligible for the 24-hour prediction, together with its recorded event history and model inputs.")
            st.button("Open patient journey", key="model_open_patient", on_click=open_patient_journey)
        with right:
            st.markdown("#### Observed data vs model output")
            st.dataframe(pd.DataFrame([
                {"Concept": "Recorded outcome", "Meaning": "Whether death was recorded during an admission", "Source": "Patient-group record"},
                {"Concept": "Model estimate", "Meaning": "Estimated risk after 24 hours", "Source": f"{best} prediction"},
                {"Concept": "Evaluation", "Meaning": "How well estimates separated held-out outcomes", "Source": "Patient-held-out test set"},
            ]), hide_index=True, width="stretch")
        with st.expander("Inputs, exclusions, and limitations"):
            st.markdown(
                "- Inputs include admission context, prior utilization, early laboratory summaries, medication counts, ICU activity, and transfers from the first 24 hours.\n"
                "- Admissions with less than 24 hours of observable stay and admissions for patients under 18 are not eligible for the 24-hour prediction.\n"
                "- The model is evaluated on this patient group only. It is not validated for clinical deployment and should not be used for patient care."
            )

    with tabs[1]:
        st.markdown("#### Candidate model comparison on the patient-held-out test set")
        comparison = csv(out, "model_comparison")
        if not comparison.empty:
            st.dataframe(comparison, width="stretch", hide_index=True)
        roc = pd.concat([
            pd.DataFrame({"FPR": result["roc_curve"]["fpr"], "TPR": result["roc_curve"]["tpr"],
                          "MODEL": f"{name} (AUC {result['roc_auc']:.3f})"})
            for name, result in metrics["results"].items()
        ])
        labels = [f"{name} (AUC {result['roc_auc']:.3f})" for name, result in metrics["results"].items()]
        roc_chart = alt.Chart(roc).mark_line(strokeWidth=2.3).encode(
            x=alt.X("FPR:Q", title="false-positive rate"), y=alt.Y("TPR:Q", title="true-positive rate"),
            color=alt.Color("MODEL:N", scale=alt.Scale(domain=labels, range=[MODEL_COLORS[name] for name in metrics["results"]]),
                            title=None, legend=alt.Legend(orient="bottom", columns=2)),
            tooltip=["MODEL", alt.Tooltip("FPR:Q", format=".3f"), alt.Tooltip("TPR:Q", format=".3f")],
        ).properties(title="ROC curves on the patient-held-out test set", height=360)
        st.altair_chart(roc_chart, width="stretch")
        st.caption("ROC-AUC measures ranking discrimination over thresholds. Since the top model is chosen using this same test set, "
                   "its reported score may be optimistic and is not an independent final estimate. It does not establish clinical "
                   "usefulness or a recommended decision threshold.")
        if metrics.get("grouped_cv_5fold"):
            with st.expander("Five-fold patient-grouped cross-validation"):
                cv = pd.DataFrame([
                    {"model": name, **{field: values[field] for field in ("roc_auc_mean", "roc_auc_sd", "pr_auc_mean", "pr_auc_sd")}}
                    for name, values in metrics["grouped_cv_5fold"].items()
                ])
                st.dataframe(cv, width="stretch", hide_index=True)

    with tabs[2]:
        st.markdown("#### Model behavior and threshold-dependent results")
        importances = read_json(str(out / "metrics" / "feature_importance.json"))
        if importances:
            selected = st.selectbox("Feature importance model", list(importances),
                                    index=list(importances).index(best), key="model_feature_importance")
            importance = pd.DataFrame(importances[selected]["features"][:15]).assign(ABS=lambda frame: frame.value.abs())
            st.altair_chart(bar(importance, "ABS:Q", "feature:N", f"Top features — {selected} ({importances[selected]['kind']})",
                                tooltip=["feature", "value"], height=360), width="stretch")
            st.caption("Feature importance describes how this fitted model used variables; it does not show causation or the effect of changing a variable.")
        confusion = pd.DataFrame([{"model": name, **result["confusion_matrix"]} for name, result in metrics["results"].items()])
        st.markdown("#### Confusion matrices")
        st.dataframe(confusion, width="stretch", hide_index=True)
        st.caption("These counts use a 0.5 threshold on class-weighted models. Different thresholds trade false positives against false negatives; no threshold is recommended here.")

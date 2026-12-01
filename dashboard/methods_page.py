"""Data provenance, validation, scalability, and streaming presentation."""
import re

import altair as alt
import pandas as pd
import streamlit as st

from ui import SERIES, cohort_name, cohort_provenance, csv, is_synthetic, kpi_row, read_json, read_pq


CHECK_REPORTS = (
    ("Ingestion", "ingest_report.json"),
    ("Integration", "integrate_report.json"),
    ("Journey", "journey_report.json"),
    ("Features", "features_report.json"),
    ("Disease", "disease_report.json"),
    ("Model", "model_metrics.json"),
    ("Streaming", "streaming_report.json"),
)


def _check_rows(out):
    rows = []
    available = []
    missing = []
    for stage, filename in CHECK_REPORTS:
        report = read_json(str(out / "metrics" / filename))
        checks = report.get("checks")
        if not isinstance(checks, list):
            missing.append(stage)
            continue
        available.append(stage)
        for check in checks:
            result = check.get("ok")
            status = "Passed" if result is True else "Failed" if result is False else "Unknown"
            validation = re.sub(r"\bcohort\b", "patient group", str(check.get("check", "")), flags=re.IGNORECASE)
            rows.append({"Pipeline stage": stage, "Validation": validation, "Status": status})
    return pd.DataFrame(rows, columns=["Pipeline stage", "Validation", "Status"]), available, missing


def render(out, pq):
    """Use recorded reports and metrics only; this page never reruns the pipeline."""
    checks, available_reports, missing_reports = _check_rows(out)
    passed = int((checks.Status == "Passed").sum())
    failed = int((checks.Status == "Failed").sum())
    unknown = int((checks.Status == "Unknown").sum())
    streaming = read_json(str(out / "metrics" / "streaming_report.json"))
    scale = csv(out, "scalability_results")
    rows_replayed = streaming.get("rows_replayed")
    rows_replayed_label = f"{rows_replayed:,}" if isinstance(rows_replayed, int) else "n/a"

    st.markdown("### Methods & reliability")
    kpi_row([
        ("Recorded validation checks", f"{len(checks):,}"),
        ("Checks passed", f"{passed:,}"),
        ("Checks failed", f"{failed:,}"),
        ("Checks with unknown status", f"{unknown:,}"),
        ("Reports with checks", f"{len(available_reports)} / {len(CHECK_REPORTS)}"),
    ])
    kpi_row([
        ("Scalability measurements", f"{len(scale):,}"),
        ("Streaming rows replayed", rows_replayed_label),
    ])
    st.caption("This workspace reports saved pipeline outputs only; it does not rerun or validate a new pipeline execution. "
               "These results support academic review and transparency, not clinical decision-making.")

    tabs = st.tabs(["Validation & provenance", "Scalability", "Streaming replay"])
    with tabs[0]:
        st.markdown("#### Recorded pipeline validations")
        if checks.empty:
            st.info("No saved validation reports were found for this patient group.")
        else:
            st.dataframe(checks, hide_index=True, width="stretch", height=440)
        available_label = ", ".join(available_reports) if available_reports else "none"
        missing_label = ", ".join(missing_reports) if missing_reports else "none"
        st.caption(f"Reports with checks: {available_label}. Reports not available: {missing_label}. "
                   "A missing report is not counted as a pass or a failure.")
        if not checks.empty:
            st.caption("Checks cover source cleaning, row cardinality, uniqueness, event order, model leakage exclusion, "
                       "patient-level split separation, prediction coverage, streaming/batch reconciliation, and "
                       "disease-pathway construction where those stages were run.")
        with st.expander("Dataset provenance and limits", expanded=True):
            generated = is_synthetic(out)
            st.markdown(f"**{cohort_name(out.name, generated)}.** {cohort_provenance(out)}")
            st.markdown(
                "The dashboard reads materialized PySpark outputs. Counts and outcomes are descriptive; "
                "they do not establish treatment effects or predict guaranteed future outcomes."
            )

    with tabs[1]:
        st.markdown("#### Pipeline scalability")
        if scale.empty:
            st.info("No scalability run is available. Run the pipeline's `scalability` stage to add results.")
        else:
            size = scale[scale.experiment == "data_size"]
            totals = size.groupby(["fraction", "lab_rows"], as_index=False).seconds.sum()
            left, right = st.columns(2)
            left.altair_chart(alt.Chart(size).mark_line(point=True, strokeWidth=2).encode(
                x=alt.X("fraction:O", title="share of patients"), y=alt.Y("seconds:Q", title="elapsed time (seconds)"),
                color=alt.Color("stage:N", scale=alt.Scale(domain=["ingest", "integrate", "journey", "features", "model"],
                                                            range=SERIES[:5]), title=None),
                tooltip=["stage", "fraction", "patients", "lab_rows", "seconds"],
            ).properties(title="Stage time as patient-group size changes", height=320), width="stretch")
            partitions = scale[scale.experiment == "shuffle_partitions"]
            right.altair_chart(alt.Chart(partitions).mark_bar().encode(
                x=alt.X("shuffle_partitions:O", title="shuffle partitions"), y=alt.Y("sum(seconds):Q", title="elapsed time (seconds)"),
                color=alt.Color("stage:N", scale=alt.Scale(domain=["ingest", "integrate", "journey", "features"],
                                                            range=SERIES[:4]), title=None),
                tooltip=["stage", "shuffle_partitions", "seconds"],
            ).properties(title="Pipeline time by shuffle configuration", height=320), width="stretch")
            st.dataframe(totals.rename(columns={"seconds": "total_seconds"}), width="stretch", hide_index=True)

    with tabs[2]:
        st.markdown("#### Structured streaming replay")
        if not streaming:
            st.info("No streaming replay report is available. Run the pipeline's `streaming` stage to add it.")
        else:
            kpi_row([
                ("Lab rows replayed", f"{streaming['rows_replayed']:,}"),
                ("Micro-batches", len(streaming["micro_batches"])),
                ("Admissions tracked", f"{streaming['final_state_totals']['admissions']:,}"),
                ("Abnormal labs counted", f"{streaming['final_state_totals']['abnormal']:,}"),
            ])
            batches = pd.DataFrame(streaming["micro_batches"])
            st.altair_chart(alt.Chart(batches).mark_bar(color=SERIES[0], cornerRadiusEnd=4).encode(
                x=alt.X("batch_id:O", title="micro-batch"), y=alt.Y("rows_per_second:Q", title="rows per second"),
                tooltip=list(batches.columns),
            ).properties(title="Streaming throughput by micro-batch", height=280), width="stretch")
            final = read_pq(str(out / "streaming" / "running_abnormal_counts_final"))
            if not final.empty:
                with st.expander("Admissions with the most recorded abnormal labs"):
                    st.dataframe(final.sort_values("ABNORMAL_COUNT", ascending=False).head(20), width="stretch", hide_index=True)

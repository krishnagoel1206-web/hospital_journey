"""Dedicated hospital operations and resource-intelligence workspace."""
import altair as alt
import pandas as pd
import streamlit as st

from ui import (LOS_BY_ADMISSION_TYPE_NOTE, LOS_HISTOGRAM_NOTE, SERIES, bar, csv, kpi_row,
                cohort_provenance, label_los_by_admission_type, los_histogram_chart, read_json, read_pq)


def render(out, pq, full):
    """Present existing resource outputs with operational context; no metrics are recomputed."""
    icu = read_pq(str(pq / "integrated" / "icu_level"), ["ICUSTAY_ID", "ICU_LOS_DAYS"])
    total = read_pq(str(pq / "analytics" / "icu_monthly_census_active"))
    if total.empty:
        total = read_pq(str(pq / "analytics" / "icu_monthly_census_total"))
    forecast = csv(out, "icu_forecast_next12")
    holdout = csv(out, "icu_forecast_holdout")
    report = read_json(str(out / "metrics" / "resources_report.json"))

    st.markdown("### Hospital resource intelligence")
    kpi_row([
        ("Admissions", f"{len(full):,}"),
        ("ICU stays", f"{len(icu):,}"),
        ("Median ICU stay", f"{icu.ICU_LOS_DAYS.median():.1f} days" if not icu.empty else "n/a"),
        ("Median hospital stay", f"{full.HOSP_LOS_DAYS.median():.1f} days"),
        ("Care-unit paths", f"{full.CARE_UNIT_PATH_RAW.nunique():,}"),
    ])
    st.caption("These are retrospective patient-group summaries, not a live operational feed. "
               f"{cohort_provenance(out)} Occupancy patterns are not a real hospital's operating history or a capacity recommendation.")

    tabs = st.tabs(["Occupancy & forecast", "Stays & patient flow", "Medication demand"])
    with tabs[0]:
        st.markdown("#### ICU occupancy")
        if not total.empty:
            total["MONTH"] = pd.to_datetime(total["MONTH"])
            total = total.sort_values("MONTH")
            max_years = max(1, int(len(total) / 12))
            years = st.slider("Years of recorded ICU history", 1, max_years, min(10, max_years), key="resource_years")
            history = total.tail(12 * years).assign(SERIES="recorded monthly mean")
            layers = [history.rename(columns={"CENSUS": "VALUE"})[["MONTH", "VALUE", "SERIES"]]]
            if not holdout.empty:
                layers.append(holdout.assign(MONTH=pd.to_datetime(holdout.MONTH), VALUE=holdout.PREDICTED,
                                             SERIES="holdout backtest prediction")[["MONTH", "VALUE", "SERIES"]])
            if not forecast.empty:
                layers.append(forecast.assign(MONTH=pd.to_datetime(forecast.MONTH), VALUE=forecast.FORECAST_CENSUS,
                                              SERIES="12-month projection")[["MONTH", "VALUE", "SERIES"]])
            occupancy = pd.concat(layers)
            chart = alt.Chart(occupancy).mark_line(strokeWidth=2.25).encode(
                x=alt.X("MONTH:T", title=None), y=alt.Y("VALUE:Q", title="average daily ICU census"),
                color=alt.Color("SERIES:N", scale=alt.Scale(
                    domain=["recorded monthly mean", "holdout backtest prediction", "12-month projection"],
                    range=[SERIES[0], SERIES[1], SERIES[2]],
                ), title=None),
                tooltip=["MONTH:T", alt.Tooltip("VALUE:Q", format=".2f"), "SERIES:N"],
            ).properties(title="Recorded ICU occupancy and projection", height=330)
            st.altair_chart(chart, width="stretch")
            details = report.get("forecast", {})
            mae_rmse = details.get("mae_rmse", {})
            if mae_rmse:
                model_labels = {
                    "linear_regression": "Linear regression",
                    "naive_last_month": "Naive last-month baseline",
                    "seasonal_naive_lag12": "Seasonal-naive 12-month baseline",
                }
                scores = ", ".join(
                    f"{model_labels.get(name, name.replace('_', ' '))}: MAE {values[0]:.3f}, RMSE {values[1]:.3f}"
                    for name, values in mae_rmse.items()
                )
                holdout_months = details.get("holdout_months")
                if holdout_months is None:
                    st.caption(f"Holdout backtest scores (errors in average daily ICU census, patients): {scores}.")
                else:
                    st.caption(f"Backtest evaluated on the last {holdout_months} active-series months. "
                               f"Errors are in average daily ICU census (patients); lower is better. {scores}.")
            else:
                st.info("Saved holdout forecast metrics are not available.")
            if not forecast.empty:
                st.caption("The 12-month projection is a single model-generated path, not observed occupancy. "
                           "No prediction interval is shown, and it is not a hospital capacity recommendation.")
        else:
            st.info("ICU occupancy outputs are not available for this run.")

        unit = read_pq(str(pq / "analytics" / "icu_monthly_census_by_unit"))
        if not unit.empty:
            unit["MONTH"] = pd.to_datetime(unit["MONTH"])
            end = total.MONTH.max() if not total.empty else unit.MONTH.max()
            recent = unit[(unit.MONTH > end - pd.DateOffset(years=5)) & (unit.MONTH <= end)]
            unit_chart = alt.Chart(recent).mark_line(strokeWidth=1.6, color=SERIES[0]).encode(
                x=alt.X("MONTH:T", title=None), y=alt.Y("AVG_DAILY_CENSUS:Q", title="average daily census"),
                tooltip=["MONTH:T", "CARE_UNIT", alt.Tooltip("AVG_DAILY_CENSUS:Q", format=".2f")],
            ).properties(height=95).facet(row=alt.Row("CARE_UNIT:N", title=None))
            with st.expander("Occupancy by ICU care unit"):
                st.altair_chart(unit_chart, width="stretch")

    with tabs[1]:
        st.markdown("#### Stay duration and unit transitions")
        left, right = st.columns(2)
        los = csv(out, "los_histogram")
        if not los.empty:
            for container, kind in ((left, "hospital"), (right, "icu")):
                chart = los_histogram_chart(los, kind)
                if chart is not None:
                    container.altair_chart(chart, width="stretch")
            st.caption(LOS_HISTOGRAM_NOTE)
        flows = csv(out, "transfer_flows")
        hours = csv(out, "admissions_by_hour")
        left, right = st.columns(2)
        if not flows.empty:
            left.altair_chart(alt.Chart(flows).mark_rect().encode(
                x=alt.X("TO_UNIT:N", title="to"), y=alt.Y("FROM_UNIT:N", title="from"),
                color=alt.Color("N:Q", scale=alt.Scale(range=["#E8DED0", "#477E9E"]), title="transfers"),
                tooltip=["FROM_UNIT", "TO_UNIT", "N"],
            ).properties(title="Recorded transfers between units", height=300), width="stretch")
        if not hours.empty:
            types = list(hours.groupby("ADMISSION_TYPE").N.sum().sort_values(ascending=False).index[:4])
            right.altair_chart(alt.Chart(hours[hours.ADMISSION_TYPE.isin(types)]).mark_line(point=True, strokeWidth=2).encode(
                x=alt.X("HOUR:O", title="hour of admission"), y=alt.Y("N:Q", title="admissions"),
                color=alt.Color("ADMISSION_TYPE:N", scale=alt.Scale(domain=types, range=SERIES[:len(types)]), title=None),
                tooltip=["ADMISSION_TYPE", "HOUR", "N"],
            ).properties(title="Admissions by hour and type", height=300), width="stretch")
        with st.expander("Stay duration by admission type"):
            los_by_type = csv(out, "los_by_admission_type")
            st.caption(LOS_BY_ADMISSION_TYPE_NOTE)
            st.dataframe(label_los_by_admission_type(los_by_type), width="stretch", hide_index=True)

    with tabs[2]:
        st.markdown("#### Recorded medication demand")
        demand = csv(out, "medication_demand")
        if demand.empty:
            st.info("Medication-demand outputs are not available for this run.")
        else:
            st.altair_chart(bar(demand.head(15), "DRUG_DAYS:Q", "DRUG:N", "Medication demand (drug-days)",
                                tooltip=["DRUG", "DRUG_DAYS", "N_PRESCRIPTIONS", "N_ADMISSIONS"]), width="stretch")
            st.caption("Drug-days add recorded order duration; they are not confirmed administrations or purchasing quantities.")
            st.dataframe(demand, width="stretch", hide_index=True)

"""Cached loaders for the tables the new pages read (all produced by the pipeline's 'simulator' and 'disease' stages)."""
import pandas as pd
import streamlit as st

import engine
from ui import read_pq


def simulator_ready(PQ) -> bool:
    return (PQ / "simulator" / "adm_sim").exists()


@st.cache_data(show_spinner="Preparing cohort tables…")
def cohort(pq: str) -> pd.DataFrame:
    """One row per admission with model inputs and pathway stages (see engine.prepare)."""
    return engine.prepare(read_pq(f"{pq}/simulator/adm_sim"), read_pq(f"{pq}/simulator/lab24"))


@st.cache_data(show_spinner=False)
def lab24(pq: str) -> pd.DataFrame:
    return read_pq(f"{pq}/simulator/lab24")


@st.cache_data(show_spinner=False)
def lab_reference(pq: str) -> pd.DataFrame:
    ref = read_pq(f"{pq}/simulator/lab_reference")
    if ref.empty:
        return ref
    pct = ref.NORMAL_PCT.apply(lambda a: list(a) if a is not None and len(a) == 3 else [None] * 3)
    ref["NORMAL_LO"], ref["NORMAL_MED"], ref["NORMAL_HI"] = (pct.str[0], pct.str[1], pct.str[2])
    ref["ABNORMAL_MED"] = ref.ABNORMAL_MEDIAN.apply(lambda a: a[0] if a is not None and len(a) else None)
    ref["ABNORMAL_SHARE"] = ref.N_ABNORMAL / ref.N_RESULTS
    return ref.set_index("ITEMID")


@st.cache_data(show_spinner=False)
def drugs(pq: str) -> pd.DataFrame:
    return read_pq(f"{pq}/disease/admission_drugs", ["HADM_ID", "DRUG", "N_ORDERS", "FIRST_DAY", "ORDER_DAYS"])


@st.cache_data(show_spinner=False)
def procedures(pq: str) -> pd.DataFrame:
    return read_pq(f"{pq}/disease/admission_procedures", ["HADM_ID", "PROC_CODE", "PROC_TITLE", "PROC_CHAPTER"])


@st.cache_data(show_spinner=False)
def admission_labs(pq: str) -> pd.DataFrame:
    return read_pq(f"{pq}/disease/admission_labs", ["HADM_ID", "ITEMID", "LAB", "N_TESTS", "N_ABNORMAL"])


@st.cache_data(show_spinner=False)
def care_units(pq: str) -> pd.DataFrame:
    return read_pq(f"{pq}/features/features_full", ["HADM_ID", "CARE_UNIT_PATH_RAW"])


def require_simulator(PQ):
    if not simulator_ready(PQ):
        st.error("The simulator tables are missing for this cohort. Run: "
                 "`python run_pipeline.py --data ... --out outputs/<run> --stage simulator`")
        st.stop()

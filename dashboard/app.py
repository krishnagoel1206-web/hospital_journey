"""Hospital Journey Intelligence - Streamlit application.

Reads only the pipeline outputs (Parquet + metrics) from an outputs/<run> folder:
    streamlit run dashboard/app.py
    streamlit run dashboard/app.py -- --out outputs/extended
"""
import sys
from pathlib import Path

import streamlit as st

_HERE = Path(__file__).resolve().parent
for p in (str(_HERE), str(_HERE.parent)):
    if p not in sys.path:
        sys.path.insert(0, p)

st.set_page_config(page_title="Hospital Journey Intelligence", page_icon="🩺", layout="wide", initial_sidebar_state="auto")

import ui  # noqa: E402
from ui import ROOT, cli_out, cohort_name, is_synthetic, read_pq, runs  # noqa: E402

ui.apply_theme()

TITLES = {
    "Overview": ("Hospital Journey Overview", "See how patients move through the hospital, and start with the question you want answered.",
                 "It shows at a glance who the patients are, how long they stay and how often they do not survive."),
    "Explore Disease Pathways": ("Explore Disease Pathways", "Explore how patients with different diseases move through hospital admission, investigations, treatment, and discharge.",
                                 "Seeing the common routes and where they branch shows which steps go with longer stays or different outcomes."),
    "Patient Journey Simulator": ("Patient Journey Simulator", "Describe a patient and their laboratory results to see a likely pathway, hospital stay, treatments and mortality risk.",
                                  "It turns recorded history into an easy-to-read picture of what a stay may involve."),
    "Patient Journey Reconstruction": ("Patient Journey Reconstruction", "Open one recorded admission and follow its laboratory values, medications, procedures and ICU stay in time order.",
                                       "It shows exactly what the data says happened, so every result can be checked."),
    "Clinical Outcomes & Risk": ("Clinical Outcomes & Risk", "Compare laboratory tests, medications, procedures, length of stay and mortality across diseases and patient groups.",
                                 "It shows which patient groups stay longest or face the highest observed risk."),
    "Diagnosis Profiles": ("Diagnosis Profiles", "Look up any recorded diagnosis and see its patients, stays, outcomes and related records.",
                           "It gives a quick, complete profile of one condition."),
    "Treatment Patterns": ("Treatment Patterns", "See which medications and procedures are recorded most often for a diagnosis, and how they compare.",
                           "It shows how conditions are usually treated in this hospital."),
    "Operations & Resources": ("Operations & Resources", "See how busy the ICU is, how long patients stay and how patients move between units.",
                               "It helps judge demand on beds and medication supplies."),
    "Outcome Models": ("Outcome Models", "See how the 24-hour in-hospital mortality model was built and how well it performs.",
                       "It shows how far the model can be relied on."),
    "Data & Methods": ("Data & Methods", "Data source, validation checks and limitations.", None),
}

# ----------------------------------------------------------------------------- sidebar
available = runs()
if not available:
    st.error("No pipeline outputs found under outputs/. Run `python run_pipeline.py --data ... --out outputs/<name>` first.")
    st.stop()
default = Path(cli_out()).name if cli_out() else ("extended" if "extended" in available else available[0])
ui.render_brand()
_wanted = st.query_params.get("page")                      # deep link: ?page=Patient%20Journey%20Simulator
if _wanted in ui.ALL_PAGES and "view" not in st.session_state:
    st.session_state["view"] = _wanted
view = ui.render_navigation()

if len(available) > 1:
    st.sidebar.markdown('<div class="nav-group">Cohort</div>', unsafe_allow_html=True)
    run = st.sidebar.selectbox("Cohort", available, index=available.index(default) if default in available else 0, label_visibility="collapsed",
                               format_func=lambda v: cohort_name(v, is_synthetic(ROOT / "outputs" / v)), key="cohort")
else:
    run = available[0]
OUT = ROOT / "outputs" / run
PQ = OUT / "parquet"
generated = is_synthetic(OUT)

full = read_pq(str(PQ / "integrated" / "admission_level"))
if full.empty:
    st.error("Pipeline outputs are incomplete: integrated/admission_level is missing. Run the pipeline through the 'integrate' stage.")
    st.stop()
full = full.rename(columns={})
ui.render_sidebar_footer(run, generated, len(full))

title, subtitle, why = TITLES[view]
ui.page_header(title, subtitle, why)

# ----------------------------------------------------------------------------- routing
if view == "Overview":
    import page_overview
    page_overview.render(PQ, OUT, run, generated, full)
elif view == "Explore Disease Pathways":
    import page_pathways
    page_pathways.render(PQ, OUT, run, generated)
elif view == "Patient Journey Simulator":
    import page_simulator
    page_simulator.render(PQ, OUT, run, generated)
elif view == "Patient Journey Reconstruction":
    import loaders
    import page_reconstruction
    loaders.require_simulator(PQ)
    page_reconstruction.render(PQ, OUT, run, generated, loaders.cohort(str(PQ)))
elif view == "Clinical Outcomes & Risk":
    import page_outcomes
    page_outcomes.render(PQ, OUT, run, generated)
elif view in ("Diagnosis Profiles", "Treatment Patterns"):
    import disease_pages
    ff = read_pq(str(PQ / "features" / "features_full"))
    disease_pages.render("Disease Intelligence" if view == "Diagnosis Profiles" else view, PQ, ff)
elif view == "Operations & Resources":
    import resources_page
    resources_page.render(OUT, PQ, read_pq(str(PQ / "features" / "features_full")))
elif view == "Outcome Models":
    import model_page
    model_page.render(OUT, PQ, read_pq(str(PQ / "features" / "features_full")))
elif view == "Data & Methods":
    import methods_page
    methods_page.render(OUT, PQ)

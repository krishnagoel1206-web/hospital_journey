"""Laboratory reference ranges and disease-specific decision thresholds.

Two different things are kept apart on purpose:

* REFERENCE_RANGES - the usual adult reference interval for a test (what a laboratory calls "normal").
  Typical textbook values; individual laboratories differ slightly.  Some depend on sex or age.
* DISEASE_THRESHOLDS - an established clinical criterion that uses the test for ONE disease (for example the
  lactate cut-off in sepsis guidelines).  It is not the same as the reference range.

Where no reliable absolute value exists (assay-specific, needs a baseline, or needs a calculated score) the entry
says so and no number is shown.  Nothing in this file is derived from the cohort; the cohort only supplies the
observed values that are compared against it.
"""
import numpy as np
import pandas as pd

# item -> (display name, unit expected in the data, what the test measures)
TESTS = {
    50813: ("Lactate", "mmol/L", "lactic acid in the blood, made when tissues do not get enough oxygen"),
    51301: ("White blood cells", "K/uL", "the number of infection-fighting cells in the blood"),
    50912: ("Creatinine", "mg/dL", "a waste product cleared by the kidneys; it rises when kidney function falls"),
    51265: ("Platelet count", "K/uL", "the cell fragments that help blood clot"),
    51222: ("Hemoglobin", "g/dL", "the protein in red cells that carries oxygen"),
    50983: ("Sodium", "mEq/L", "the main salt in the blood, which controls water balance"),
    50971: ("Potassium", "mEq/L", "a mineral needed for normal heart rhythm and muscle function"),
    51006: ("Urea nitrogen (BUN)", "mg/dL", "a waste product of protein breakdown cleared by the kidneys"),
    50882: ("Bicarbonate", "mEq/L", "the blood's main buffer against acidity"),
    50931: ("Glucose", "mg/dL", "the sugar level in the blood"),
    51003: ("Troponin T", "ng/mL", "a protein released into the blood when heart muscle is injured"),
    50885: ("Bilirubin, total", "mg/dL", "a pigment made when red cells break down and cleared by the liver"),
    50862: ("Albumin", "g/dL", "the main protein made by the liver"),
    50820: ("pH (blood gas)", "units", "how acidic or alkaline the blood is"),
    51237: ("INR (clotting)", "", "how long the blood takes to clot compared with normal"),
    50963: ("NT-proBNP", "pg/mL", "a hormone released when the heart is under strain"),
    51221: ("Hematocrit", "%", "the share of the blood volume made up of red cells"),
    50818: ("pCO2 (blood gas)", "mm Hg", "carbon dioxide in the blood, showing how well the lungs clear it"),
    50821: ("pO2 (blood gas)", "mm Hg", "oxygen dissolved in arterial blood, showing how well the lungs oxygenate"),
    50893: ("Calcium, total", "mg/dL", "calcium in the blood, important for muscles, nerves and the heart"),
    50960: ("Magnesium", "mg/dL", "a mineral that helps control heart rhythm and muscle function"),
}

# item -> dict(lo, hi) or dict(M=(lo,hi), F=(lo,hi)) or dict(hi_by_age=[(max_age, hi), ...]);  None => no reliable range
REFERENCE_RANGES = {
    50813: dict(lo=0.5, hi=2.0), 51301: dict(lo=4.5, hi=11.0), 51265: dict(lo=150, hi=400),
    50912: dict(M=(0.7, 1.3), F=(0.6, 1.1)), 51222: dict(M=(13.5, 17.5), F=(12.0, 15.5)),
    50983: dict(lo=135, hi=145), 50971: dict(lo=3.5, hi=5.0), 51006: dict(lo=7, hi=20), 50882: dict(lo=22, hi=29),
    50931: dict(lo=70, hi=140, note="random (non-fasting) glucose"), 50885: dict(lo=0.1, hi=1.2), 50862: dict(lo=3.5, hi=5.0),
    50820: dict(lo=7.35, hi=7.45), 51237: dict(lo=0.8, hi=1.2, note="for patients not taking anticoagulants"),
    51221: dict(M=(41, 50), F=(36, 44)), 50818: dict(lo=35, hi=45), 50821: dict(lo=80, hi=100),
    50893: dict(lo=8.6, hi=10.2), 50960: dict(lo=1.7, hi=2.2),
    50963: dict(lo=0, hi_by_age=[(75, 125), (200, 450)], note="upper limit rises with age"),
    51003: None,
}
REFERENCE_UNAVAILABLE = {
    51003: "Troponin cut-offs are specific to each laboratory's assay (the 99th percentile of that assay), so no single value applies.",
}

# (disease, item) -> dict(rules=[(op, value), ...], label, source)   rules are OR-ed;  or dict(age_rules=...), or dict(unavailable=reason)
DISEASE_THRESHOLDS = {
    ("Sepsis", 50813): dict(rules=[(">", 2.0)], label="above 2 mmol/L", source="Sepsis-3 / Surviving Sepsis Campaign"),
    ("Sepsis", 51301): dict(rules=[("<", 4.0), (">", 12.0)], label="below 4 or above 12 K/uL", source="SIRS criteria"),
    ("Sepsis", 51265): dict(rules=[("<", 100.0)], label="below 100 K/uL", source="SOFA score (coagulation, 2+ points)"),
    ("Sepsis", 50885): dict(rules=[(">=", 2.0)], label="2.0 mg/dL or higher", source="SOFA score (liver, 2+ points)"),
    ("Sepsis", 50912): dict(rules=[(">=", 2.0)], label="2.0 mg/dL or higher", source="SOFA score (kidney, 2+ points)"),
    ("Pneumonia", 51006): dict(rules=[(">=", 30.0)], label="30 mg/dL or higher", source="Pneumonia Severity Index"),
    ("Pneumonia", 50983): dict(rules=[("<", 130.0)], label="below 130 mEq/L", source="Pneumonia Severity Index"),
    ("Pneumonia", 50820): dict(rules=[("<", 7.35)], label="below 7.35", source="Pneumonia Severity Index"),
    ("Pneumonia", 50821): dict(rules=[("<", 60.0)], label="below 60 mm Hg", source="Pneumonia Severity Index"),
    ("Heart failure", 50963): dict(age_rules=[(50, 450), (75, 900), (200, 1800)], label="above 450 (under 50 y), 900 (50–75 y) or 1,800 pg/mL (over 75 y)",
                                   source="Age-stratified NT-proBNP cut-offs for acute heart failure (ICON)"),
    ("Myocardial infarction", 51003): dict(unavailable="Diagnosis uses the 99th percentile of the laboratory's own troponin assay, which differs between assays."),
    ("Acute kidney injury", 50912): dict(unavailable="KDIGO defines kidney injury by a rise of 0.3 mg/dL within 48 hours or 1.5 times the baseline, so it needs an earlier value; no single cut-off exists."),
    ("Stroke", 50931): dict(rules=[("<", 50.0)], label="below 50 mg/dL", source="AHA/ASA stroke guideline (low sugar can mimic stroke)"),
    ("Stroke", 51265): dict(rules=[("<", 100.0)], label="below 100 K/uL", source="AHA/ASA thrombolysis eligibility"),
    ("Stroke", 51237): dict(rules=[(">", 1.7)], label="above 1.7", source="AHA/ASA thrombolysis eligibility"),
    ("COPD", 50820): dict(rules=[("<", 7.35)], label="below 7.35", source="GOLD (exacerbation with acidosis)"),
    ("COPD", 50818): dict(rules=[(">", 50.0)], label="above 50 mm Hg", source="GOLD (hypercapnic respiratory failure)"),
    ("Acute respiratory failure", 50821): dict(rules=[("<", 60.0)], label="below 60 mm Hg", source="Standard definition of hypoxaemic respiratory failure"),
    ("Acute respiratory failure", 50818): dict(rules=[(">", 50.0)], label="above 50 mm Hg", source="Standard definition of hypercapnic respiratory failure"),
    ("Acute respiratory failure", 50820): dict(rules=[("<", 7.35)], label="below 7.35", source="Standard definition of acute hypercapnic failure"),
    ("GI hemorrhage", 51222): dict(rules=[("<", 7.0)], label="below 7 g/dL", source="Restrictive transfusion threshold (AABB and GI bleeding guidelines)"),
    ("Cirrhosis", 50885): dict(rules=[(">", 3.0)], label="above 3 mg/dL", source="Child-Pugh score (3 points)"),
    ("Cirrhosis", 50862): dict(rules=[("<", 2.8)], label="below 2.8 g/dL", source="Child-Pugh score (3 points)"),
    ("Cirrhosis", 51237): dict(rules=[(">", 2.3)], label="above 2.3", source="Child-Pugh score (3 points)"),
    ("Diabetes mellitus", 50931): dict(rules=[(">", 250.0)], label="above 250 mg/dL", source="ADA criteria for diabetic ketoacidosis"),
    ("Diabetes mellitus", 50820): dict(rules=[("<", 7.30)], label="below 7.30", source="ADA criteria for diabetic ketoacidosis"),
    ("Diabetes mellitus", 50882): dict(rules=[("<", 18.0)], label="below 18 mEq/L", source="ADA criteria for diabetic ketoacidosis"),
    ("Chronic kidney disease", 50912): dict(unavailable="Kidney disease stages use eGFR, which is calculated from creatinine together with age and sex, so creatinine alone has no stage cut-off."),
    ("Chronic kidney disease", 50882): dict(rules=[("<", 22.0)], label="below 22 mEq/L", source="KDIGO CKD guideline (metabolic acidosis)"),
}

_OPS = {">": np.greater, ">=": np.greater_equal, "<": np.less, "<=": np.less_equal}


def reference_range(item: int, sex: str = "M", age: float = 65.0):
    """(low, high, note) for one person, or None when no reliable range exists."""
    r = REFERENCE_RANGES.get(item)
    if not r:
        return None
    if "M" in r:
        lo, hi = r["M" if sex == "M" else "F"]
        return lo, hi, "differs by sex"
    if "hi_by_age" in r:
        hi = next(h for m, h in r["hi_by_age"] if age < m)
        return r["lo"], hi, r.get("note", "")
    return r["lo"], r["hi"], r.get("note", "")


def range_text(item: int, sex: str | None = None) -> str:
    """Printable range; shows both sexes when the range depends on sex."""
    r = REFERENCE_RANGES.get(item)
    unit = TESTS.get(item, ("", "", ""))[1]
    if not r:
        return "not available"
    if "M" in r:
        if sex in ("M", "F"):
            lo, hi = r[sex]
            return f"{lo:g}–{hi:g} {unit}".strip()
        return f"men {r['M'][0]:g}–{r['M'][1]:g} · women {r['F'][0]:g}–{r['F'][1]:g} {unit}".strip()
    if "hi_by_age" in r:
        return f"below {r['hi_by_age'][0][1]:g} (under 75 y) · below {r['hi_by_age'][1][1]:g} (75+ y) {unit}".strip()
    return f"{r['lo']:g}–{r['hi']:g} {unit}".strip()


def classify_values(item: int, values: pd.Series, sex: pd.Series, age: pd.Series) -> pd.DataFrame:
    """Compare each value with the reference range for that person.  Columns: STATUS (Normal/Abnormal/Unavailable), DIRECTION (high/low/'')."""
    v = pd.to_numeric(values, errors="coerce").to_numpy(float)
    out = pd.DataFrame({"STATUS": "Unavailable", "DIRECTION": ""}, index=values.index)
    r = REFERENCE_RANGES.get(item)
    if not r:
        return out
    lo = np.full(len(v), np.nan)
    hi = np.full(len(v), np.nan)
    if "M" in r:
        male = (sex.to_numpy() == "M")
        lo = np.where(male, r["M"][0], r["F"][0])
        hi = np.where(male, r["M"][1], r["F"][1])
    elif "hi_by_age" in r:
        a = age.to_numpy(float)
        lo[:] = r["lo"]
        hi = np.where(a < r["hi_by_age"][0][0], r["hi_by_age"][0][1], r["hi_by_age"][1][1])
    else:
        lo[:], hi[:] = r["lo"], r["hi"]
    ok = ~np.isnan(v)
    high, low = ok & (v > hi), ok & (v < lo)
    out.loc[ok, "STATUS"] = np.where(high[ok] | low[ok], "Abnormal", "Normal")
    out.loc[high, "DIRECTION"] = "high"
    out.loc[low, "DIRECTION"] = "low"
    return out


def threshold_flags(disease: str, item: int, values: pd.Series, age: pd.Series):
    """Boolean Series 'meets the disease-specific criterion' plus the threshold entry; (None, entry) when unavailable or undefined."""
    t = DISEASE_THRESHOLDS.get((disease, item))
    if t is None or "unavailable" in t:
        return None, t
    v = pd.to_numeric(values, errors="coerce")
    if "age_rules" in t:
        a = age.to_numpy(float)
        cut = np.select([a < m for m, _ in t["age_rules"][:-1]], [c for _, c in t["age_rules"][:-1]], default=t["age_rules"][-1][1])
        return pd.Series(v.to_numpy() > cut, index=values.index) & v.notna(), t
    flag = np.zeros(len(v), bool)
    for op, x in t["rules"]:
        flag |= _OPS[op](v.to_numpy(), x)
    return pd.Series(flag, index=values.index) & v.notna(), t

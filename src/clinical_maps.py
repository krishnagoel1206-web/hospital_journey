"""Clinical groupings shared by the pipeline (Spark SQL) and the dashboard (pandas).

Everything here is a *grouping of codes that exist in MIMIC-III* (ICD-9-CM diagnosis / procedure codes and
lab ITEMIDs from D_LABITEMS). No clinical values, reference ranges or probabilities are defined here:
reference ranges and all rates are computed from the data.

A disease group counts for an admission when any of its ICD-9 codes is recorded for that admission
(any position).  ICD-9 codes are assigned at discharge, so they describe the whole stay.
"""
import re

# ----------------------------------------------------------------------------- disease groups
# regex on the ICD-9 code as stored in MIMIC-III (no decimal point)
DISEASE_GROUPS = {
    "Sepsis": r"^(038|99591|99592|78552)",
    "Pneumonia": r"^48[0-6]",
    "Heart failure": r"^428",
    "Myocardial infarction": r"^410",
    "Acute kidney injury": r"^584",
    "Stroke": r"^43[1-4]",
    "COPD": r"^49[126]",
    "Acute respiratory failure": r"^5188",
    "Diabetes mellitus": r"^250",
    "GI hemorrhage": r"^578",
    "Cirrhosis": r"^571",
    "Chronic kidney disease": r"^585",
    "Atrial fibrillation": r"^42731",
    "Hypertension": r"^401",
}
# groups offered as comorbidities in the simulator (chronic conditions)
COMORBIDITIES = ["Heart failure", "Diabetes mellitus", "Chronic kidney disease", "COPD", "Atrial fibrillation",
                 "Hypertension", "Cirrhosis"]
# groups offered as the main disease (acute presentations first)
PRIMARY_DISEASES = ["Sepsis", "Pneumonia", "Heart failure", "Myocardial infarction", "Acute kidney injury",
                    "Stroke", "COPD", "Acute respiratory failure", "GI hemorrhage", "Cirrhosis",
                    "Diabetes mellitus", "Chronic kidney disease", "Atrial fibrillation"]

# ICD-9-CM volume 3 (procedures): codes 01-86 are operations; 87-99 are diagnostic / therapeutic /
# supportive procedures (imaging, transfusion, ventilation, ...).  "Surgery" below means 01-86.
SURGERY_PROC_REGEX = r"^(0[1-9]|[1-7][0-9]|8[0-6])"
# ICD-9-CM 996-999: complications of surgical and medical care, not elsewhere classified.
COMPLICATION_DX_REGEX = r"^99[6-9]"

# ----------------------------------------------------------------------------- laboratory tests
# name, why it is ordered (general clinical context, not derived from this data)
LABS = {
    50813: ("Lactate", "Raised lactate signals poor tissue perfusion; it is used to judge how sick a patient with infection or shock is."),
    51301: ("White blood cells", "Counts infection-fighting cells; very high or low values suggest infection or a serious immune response."),
    50912: ("Creatinine", "Shows how well the kidneys are filtering the blood."),
    51265: ("Platelet count", "Platelets help blood clot; a low count can signal severe infection, liver disease or bleeding risk."),
    51222: ("Hemoglobin", "Measures oxygen-carrying capacity; low values suggest anaemia or blood loss."),
    50983: ("Sodium", "Salt balance in the blood; abnormal values affect the brain and heart and guide fluid treatment."),
    50971: ("Potassium", "Abnormal potassium can cause dangerous heart rhythm problems."),
    51006: ("Urea nitrogen (BUN)", "A waste product cleared by the kidneys; rises with kidney problems and dehydration."),
    50882: ("Bicarbonate", "Reflects the body's acid-base balance."),
    50931: ("Glucose", "Blood sugar; guides treatment of diabetes and stress hyperglycaemia."),
    51003: ("Troponin T", "A protein released when heart muscle is damaged; used to detect a heart attack."),
    50885: ("Bilirubin, total", "A liver-processed pigment; raised values suggest liver or bile-duct disease."),
    50862: ("Albumin", "A liver-made protein; low values reflect liver disease or poor nutrition."),
    50820: ("pH (blood gas)", "Acidity of the blood; abnormal values indicate breathing or metabolic problems."),
    51237: ("INR (clotting)", "Measures how long blood takes to clot; raised in liver disease or with anticoagulants."),
    50963: ("NT-proBNP", "A hormone released when the heart is strained; raised in heart failure."),
    51221: ("Hematocrit", "Share of blood made up of red cells; falls with bleeding or anaemia."),
    50893: ("Calcium, total", "Calcium affects muscles, nerves and the heart; it is often abnormal in kidney disease."),
    50960: ("Magnesium", "Low magnesium can trigger heart rhythm problems and often accompanies potassium disturbances."),
    50818: ("pCO2 (blood gas)", "Carbon dioxide level; reflects how well the lungs are clearing CO2."),
    50821: ("pO2 (blood gas)", "Oxygen level in arterial blood; reflects how well the lungs are oxygenating."),
}
# tests shown for each disease group in the simulator (the first entries are shown first)
DISEASE_LABS = {
    "Sepsis": [50813, 51301, 50912, 51265, 50885],
    "Pneumonia": [51301, 50820, 50821, 51006, 50983],
    "Heart failure": [50963, 50912, 50983, 50971, 51006],
    "Myocardial infarction": [51003, 50912, 50971, 51222, 50931],
    "Acute kidney injury": [50912, 51006, 50971, 50882, 50983],
    "Stroke": [50931, 51265, 51237, 50983, 51222],
    "COPD": [50820, 50818, 51301, 50882, 50983],
    "Acute respiratory failure": [50820, 50821, 50818, 50813, 51301],
    "GI hemorrhage": [51222, 51221, 51265, 51237, 51006],
    "Cirrhosis": [50885, 50862, 51237, 51265, 50912],
    "Diabetes mellitus": [50931, 50971, 50882, 50912, 50820],
    "Chronic kidney disease": [50912, 50971, 51222, 50882, 50893],
    "Atrial fibrillation": [50971, 50960, 50912, 50983, 51003],
}
# every ITEMID the simulator uses (model indicators + display)
SIM_LAB_IDS = sorted({i for v in DISEASE_LABS.values() for i in v} | set(LABS))


def sql_in(codes):
    return ", ".join(str(int(c)) for c in codes)


def disease_of(code: str):
    """Disease groups matching one ICD-9 code (pandas side)."""
    return [g for g, rx in DISEASE_GROUPS.items() if re.match(rx, code or "")]

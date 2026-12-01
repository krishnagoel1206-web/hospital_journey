"""Calculation engine for the Disease Pathway Explorer and the Patient Journey Simulator.

No Streamlit here, so everything can be unit-tested.  Nothing is hard-coded clinically: every number returned is
either a count / rate / median computed from the admissions table, or the output of a statistical model that is
fitted on that table when the page opens:

* mortality, ICU admission  - ridge-regularised logistic regression (IRLS), Wald 95% intervals on the logit scale
* hospital LOS, ICU LOS     - ordinary least squares on log(days); the prediction is the median stay and the
                              spread comes from the empirical quantiles of the residuals
* pathways                  - the most common observed combination of admission type, first-24 h labs, treatment,
                              level of care and outcome among admissions that match the scenario

The models describe ASSOCIATIONS in observational, retrospective data.  They are not causal effects.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

try:                                    # shared with the pipeline
    from src.clinical_maps import (COMORBIDITIES, DISEASE_GROUPS, DISEASE_LABS, LABS, PRIMARY_DISEASES)
except ImportError:                     # dashboard started from another working directory
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from src.clinical_maps import (COMORBIDITIES, DISEASE_GROUPS, DISEASE_LABS, LABS, PRIMARY_DISEASES)


def slug(name: str) -> str:
    return "D_" + re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_").upper()


MIN_GROUP_ADMISSIONS = 30        # a disease needs at least this many admissions to be offered
MIN_MATCH = 15                   # fewer matching admissions than this -> widen the match and say so
ICU_TIMING = ["No ICU stay", "ICU within 24 h", "ICU after 24 h"]


# ----------------------------------------------------------------------------- data preparation
def disease_counts(adm: pd.DataFrame) -> pd.Series:
    return pd.Series({g: int(adm[slug(g)].sum()) for g in DISEASE_GROUPS if slug(g) in adm.columns})


def available_diseases(adm: pd.DataFrame, minimum: int = MIN_GROUP_ADMISSIONS, pool=None) -> list[str]:
    c = disease_counts(adm)
    return [g for g in (pool or PRIMARY_DISEASES) if c.get(g, 0) >= minimum]


def prepare(adm: pd.DataFrame, lab24: pd.DataFrame) -> pd.DataFrame:
    """One row per admission with model inputs and pathway stages."""
    df = adm.copy()
    if len(lab24):
        piv = lab24.assign(ABN=(lab24.N_ABNORMAL > 0).astype(int), TESTED=1).pivot_table(
            index="HADM_ID", columns="ITEMID", values=["ABN", "TESTED"], aggfunc="max", fill_value=0)
        piv.columns = [f"{a}_{int(b)}" for a, b in piv.columns]
        df = df.merge(piv, left_on="HADM_ID", right_index=True, how="left")
    for i in LABS:
        for p in ("ABN", "TESTED"):
            col = f"{p}_{i}"
            if col not in df:
                df[col] = 0
            df[col] = df[col].fillna(0).astype(int)
    df["MALE"] = (df.GENDER == "M").astype(int)
    df["EMERGENCY"] = (df.ADMISSION_TYPE == "EMERGENCY").astype(int)
    df["URGENT"] = (df.ADMISSION_TYPE == "URGENT").astype(int)
    df["AGE"] = df.AGE.fillna(df.AGE.median())
    df["AGE10"] = (df.AGE - 65.0) / 10.0
    df["ICU_LATE"] = ((df.HAS_ICU == 1) & (df.HOURS_TO_ICU.fillna(0) > 24)).astype(int)
    df["ICU_TIMING"] = np.where(df.HAS_ICU == 0, ICU_TIMING[0],
                                np.where(df.HOURS_TO_ICU.fillna(0) <= 24, ICU_TIMING[1], ICU_TIMING[2]))
    loc = df.DISCHARGE_LOCATION.fillna("").str.upper()
    df["OUTCOME"] = np.where(df.DIED == 1, "Died in hospital",
                             np.where(loc.str.startswith("HOME"), "Discharged home", "Discharged to facility / other"))
    df["PATH_ADMISSION"] = df.ADMISSION_TYPE.str.title()
    df["PATH_LABS"] = df.LAB24_STATUS.map(LAB_STAGE)
    df["PATH_TREATMENT"] = np.where(df.HAS_SURGERY == 1, "Surgical procedure", "Medical management")
    df["PATH_CARE"] = df.ICU_TIMING.replace({"No ICU stay": "Ward only"})
    df["PATH_OUTCOME"] = df.OUTCOME
    df["ICU_DAYS_IF_ICU"] = np.where(df.HAS_ICU == 1, df.ICU_LOS_DAYS, np.nan)
    return df


LAB_STAGE = {"normal": "Key labs normal", "abnormal": "Key labs abnormal", "no labs": "Key labs not tested"}
PATH_STAGES = ["PATH_ADMISSION", "PATH_LABS", "PATH_TREATMENT", "PATH_CARE"]   # outcome is reported per pathway, not part of it


def disease_frame(df: pd.DataFrame, disease: str) -> pd.DataFrame:
    """Admissions with the disease.  Lab status is judged on the disease's own key panel (first 24 h): 'abnormal' when any
    panel test was flagged abnormal, 'normal' when at least one was tested and none was abnormal, else 'no labs'."""
    sub = df[df[slug(disease)] == 1].copy()
    panel = DISEASE_LABS.get(disease, [])
    if panel:
        tested = sum(sub[f"TESTED_{i}"] for i in panel)
        abn = sum(sub[f"ABN_{i}"] for i in panel)
        sub["LAB24_STATUS"] = np.where(tested == 0, "no labs", np.where(abn > 0, "abnormal", "normal"))
        sub["PATH_LABS"] = sub.LAB24_STATUS.map(LAB_STAGE)
    return sub


# ----------------------------------------------------------------------------- pathways
def pathway_table(sub: pd.DataFrame, stages=PATH_STAGES, top: int | None = None) -> pd.DataFrame:
    """Group admissions by their full stage sequence; one row per distinct pathway."""
    if sub.empty:
        return pd.DataFrame()
    g = sub.groupby(stages, observed=True, dropna=False)
    t = g.agg(ADMISSIONS=("HADM_ID", "size"), PATIENTS=("SUBJECT_ID", "nunique"),
              MEAN_HOSP_LOS=("HOSP_LOS_DAYS", "mean"), MEDIAN_HOSP_LOS=("HOSP_LOS_DAYS", "median"),
              ICU_ADMISSIONS=("HAS_ICU", "sum"), MEAN_ICU_LOS=("ICU_DAYS_IF_ICU", "mean"),
              DEATHS=("DIED", "sum")).reset_index()
    o = sub.groupby(stages + ["OUTCOME"], observed=True).size().unstack("OUTCOME", fill_value=0)
    for c in ("Discharged home", "Discharged to facility / other", "Died in hospital"):
        if c not in o:
            o[c] = 0
    t = t.merge(o[["Discharged home", "Discharged to facility / other", "Died in hospital"]].reset_index(), on=stages, how="left")
    t["SHARE"] = t.ADMISSIONS / len(sub)
    t["MORTALITY"] = t.DEATHS / t.ADMISSIONS
    t = t.sort_values("ADMISSIONS", ascending=False).reset_index(drop=True)
    t.insert(0, "RANK", np.arange(1, len(t) + 1))
    t["PATHWAY"] = t[stages].agg(" → ".join, axis=1)
    return t.head(top) if top else t


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def summarise(sub: pd.DataFrame) -> dict:
    """Headline statistics for a set of admissions (the denominators are always returned)."""
    n = len(sub)
    if n == 0:
        return {"n": 0}
    icu = sub[sub.HAS_ICU == 1]
    d = int(sub.DIED.sum())
    lo, hi = wilson(d, n)
    return {"n": n, "patients": int(sub.SUBJECT_ID.nunique()),
            "los_mean": float(sub.HOSP_LOS_DAYS.mean()), "los_median": float(sub.HOSP_LOS_DAYS.median()),
            "los_q1": float(sub.HOSP_LOS_DAYS.quantile(.25)), "los_q3": float(sub.HOSP_LOS_DAYS.quantile(.75)),
            "icu_n": len(icu), "icu_rate": len(icu) / n,
            "icu_los_mean": float(icu.ICU_LOS_DAYS.mean()) if len(icu) else float("nan"),
            "icu_los_median": float(icu.ICU_LOS_DAYS.median()) if len(icu) else float("nan"),
            "deaths": d, "mortality": d / n, "mortality_lo": lo, "mortality_hi": hi}


COMPARISONS = {
    "Key lab results": ("LAB24_STATUS", {"normal": "Key labs all normal", "abnormal": "At least one key lab abnormal"}),
    "Surgery": ("HAS_SURGERY", {0: "No surgical procedure", 1: "Surgical procedure recorded"}),
    "ICU admission": ("HAS_ICU", {0: "Ward only", 1: "ICU stay recorded"}),
    "Complications": ("HAS_COMPLICATION", {0: "No complication code", 1: "Complication code recorded (ICD-9 996-999)"}),
}


def compare(sub: pd.DataFrame, key: str) -> pd.DataFrame:
    col, labels = COMPARISONS[key]
    rows = []
    for v, lab in labels.items():
        s = sub[sub[col] == v]
        r = {"GROUP": lab, **summarise(s)}
        rows.append(r)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- statistical models
def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35, 35)))


@dataclass
class Logit:
    names: list
    beta: np.ndarray
    cov: np.ndarray
    n: int
    events: int

    def predict(self, x: dict) -> tuple[float, float, float]:
        v = np.array([1.0] + [float(x.get(k, 0.0)) for k in self.names])
        eta = float(v @ self.beta)
        se = float(np.sqrt(max(v @ self.cov @ v, 0.0)))
        return _sigmoid(eta), _sigmoid(eta - 1.96 * se), _sigmoid(eta + 1.96 * se)


def fit_logit(df: pd.DataFrame, features: list[str], target: str, ridge: float = 1.0, iters: int = 60) -> Logit:
    X = np.column_stack([np.ones(len(df))] + [df[f].to_numpy(float) for f in features])
    y = df[target].to_numpy(float)
    pen = np.eye(X.shape[1]) * ridge
    pen[0, 0] = 0.0                                        # intercept not penalised
    beta = np.zeros(X.shape[1])
    beta[0] = math.log(max(y.mean(), 1e-6) / max(1 - y.mean(), 1e-6))
    for _ in range(iters):
        p = _sigmoid(X @ beta)
        w = np.clip(p * (1 - p), 1e-9, None)
        H = X.T @ (X * w[:, None]) + pen
        g = X.T @ (y - p) - pen @ beta
        step = np.linalg.solve(H, g)
        beta = beta + step
        if np.max(np.abs(step)) < 1e-7:
            break
    p = _sigmoid(X @ beta)
    w = np.clip(p * (1 - p), 1e-9, None)
    cov = np.linalg.inv(X.T @ (X * w[:, None]) + pen)
    return Logit(list(features), beta, cov, len(df), int(y.sum()))


@dataclass
class LogLinear:
    names: list
    beta: np.ndarray
    resid_q: dict
    n: int
    r2: float

    def predict(self, x: dict) -> tuple[float, float, float]:
        v = np.array([1.0] + [float(x.get(k, 0.0)) for k in self.names])
        eta = float(v @ self.beta)
        return (math.exp(eta + self.resid_q[0.5]), math.exp(eta + self.resid_q[0.25]), math.exp(eta + self.resid_q[0.75]))


def fit_loglinear(df: pd.DataFrame, features: list[str], target: str, ridge: float = 1.0) -> LogLinear:
    d = df[df[target] > 0]
    X = np.column_stack([np.ones(len(d))] + [d[f].to_numpy(float) for f in features])
    y = np.log(d[target].to_numpy(float).clip(min=1 / 24))        # stays shorter than one hour count as one hour
    pen = np.eye(X.shape[1]) * ridge
    pen[0, 0] = 0.0
    beta = np.linalg.solve(X.T @ X + pen, X.T @ y)
    res = y - X @ beta
    ss = float(((y - y.mean()) ** 2).sum())
    r2 = 1 - float((res ** 2).sum()) / ss if ss > 0 else 0.0
    q = {k: float(np.quantile(res, k)) for k in (0.25, 0.5, 0.75)}
    return LogLinear(list(features), beta, q, len(d), r2)


@dataclass
class Scenario:
    disease: str
    age: float = 65.0
    sex: str = "M"
    admission_type: str = "EMERGENCY"
    comorbidities: list = field(default_factory=list)
    labs: dict = field(default_factory=dict)       # ITEMID -> True when abnormal
    surgery: bool = False
    complication: bool = False
    icu: bool = False

    def replace(self, **kw) -> "Scenario":
        d = dict(self.__dict__)
        d.update(kw)
        return Scenario(**d)


class SimulatorModels:
    """Fits the outcome models for one disease's lab panel."""

    ICU_ALWAYS = 0.97        # when this share of admissions has an ICU stay, ICU vs no-ICU cannot be compared

    def __init__(self, df: pd.DataFrame, disease: str):
        self.disease = disease
        self.panel = list(DISEASE_LABS.get(disease, []))
        self.groups = [g for g in DISEASE_GROUPS if slug(g) in df.columns and df[slug(g)].sum() >= 10]
        self.group_cols = [slug(g) for g in self.groups]
        self.lab_cols = [f"ABN_{i}" for i in self.panel]
        self.icu_rate = float(df.HAS_ICU.mean())
        self.icu_always = self.icu_rate >= self.ICU_ALWAYS
        # when (nearly) everyone has an ICU stay the informative contrast is how late it began, not whether it happened
        self.icu_feature = "ICU_LATE" if self.icu_always else "HAS_ICU"
        self.icu_label = "ICU entry later than 24 h (versus within 24 h)" if self.icu_always else "ICU admission"
        base = ["AGE10", "MALE", "EMERGENCY", "URGENT"] + self.group_cols + self.lab_cols
        ext = ["HAS_SURGERY", "HAS_COMPLICATION"]
        d = df
        self.mort = fit_logit(d, base + ext, "DIED")
        self.mort_icu = fit_logit(d, base + ext + [self.icu_feature], "DIED")
        self.icu = None if self.icu_always else fit_logit(d, base + ext, "HAS_ICU")
        self.icu_obs = (int(d.HAS_ICU.sum()), len(d))
        self.los = fit_loglinear(d, base + ext, "HOSP_LOS_DAYS")
        self.icu_los = fit_loglinear(d[d.HAS_ICU == 1], base + ext, "ICU_LOS_DAYS")
        self.n = len(d)

    def features(self, s: Scenario) -> dict:
        x = {"AGE10": (s.age - 65.0) / 10.0, "MALE": float(s.sex == "M"),
             "EMERGENCY": float(s.admission_type == "EMERGENCY"), "URGENT": float(s.admission_type == "URGENT"),
             "HAS_SURGERY": float(s.surgery), "HAS_COMPLICATION": float(s.complication), self.icu_feature: float(s.icu)}
        for g in [s.disease, *s.comorbidities]:
            x[slug(g)] = 1.0
        for i in self.panel:
            x[f"ABN_{i}"] = float(bool(s.labs.get(i, False)))
        return x

    def estimate(self, s: Scenario) -> dict:
        x = self.features(s)
        m, mlo, mhi = self.mort.predict(x)
        m_i, mlo_i, mhi_i = self.mort_icu.predict(x)
        if self.icu is not None:
            pi, pilo, pihi = self.icu.predict(x)
        else:                                            # nearly every admission has an ICU stay: report the observed share
            k, n = self.icu_obs
            pi = k / n
            pilo, pihi = wilson(k, n)
        los, l1, l3 = self.los.predict(x)
        il, i1, i3 = self.icu_los.predict(x)
        return {"mortality": m, "mortality_lo": mlo, "mortality_hi": mhi,
                "mortality_with_icu": m_i, "mortality_with_icu_lo": mlo_i, "mortality_with_icu_hi": mhi_i,
                "icu_probability": pi, "icu_probability_lo": pilo, "icu_probability_hi": pihi,
                "los": los, "los_q1": l1, "los_q3": l3, "icu_los": il, "icu_los_q1": i1, "icu_los_q3": i3}

    def mortality(self, s: Scenario) -> tuple[float, float, float]:
        """Mortality used in the scenario table (includes the ICU term so it can be compared)."""
        return self.mort_icu.predict(self.features(s))


def mortality_scenarios(models: SimulatorModels, s: Scenario) -> pd.DataFrame:
    """One-factor-at-a-time comparison against a baseline built from the user's demographics and disease."""
    base = s.replace(labs={}, surgery=False, complication=False, icu=False)
    all_abn = {i: True for i in models.panel}
    older = lambda yrs: base.replace(age=min(base.age + yrs, 95))
    rows = [("Baseline: normal first-24 h labs, no ICU, no surgery, no complication", base),
            ("Abnormal results on every listed test", base.replace(labs=all_abn)),
            (models.icu_label, base.replace(icu=True)),
            ("Surgical procedure", base.replace(surgery=True)),
            ("Complication", base.replace(complication=True)),
            ("Age + 10 years", older(10)),
            ("Age + 20 years", older(20)),
            ("Your scenario", s)]
    out = []
    for label, sc in rows:
        p, lo, hi = models.mortality(sc)
        out.append({"SCENARIO": label, "RISK": p, "LO": lo, "HI": hi})
    t = pd.DataFrame(out)
    t["VS_BASELINE"] = t.RISK - t.RISK.iloc[0]
    return t


def los_scenarios(models: SimulatorModels, s: Scenario) -> pd.DataFrame:
    base = s.replace(labs={}, surgery=False, complication=False)
    all_abn = {i: True for i in models.panel}
    rows = [("Baseline: normal labs, no surgery, no complication", base),
            ("Abnormal results on every listed test", base.replace(labs=all_abn)),
            ("Surgical procedure", base.replace(surgery=True)),
            ("Complication", base.replace(complication=True)),
            ("Age + 10 years", base.replace(age=min(base.age + 10, 95))),
            ("Your scenario", s)]
    out = []
    for label, sc in rows:
        e = models.estimate(sc)
        out.append({"SCENARIO": label, "HOSPITAL_LOS": e["los"], "HOSPITAL_Q1": e["los_q1"], "HOSPITAL_Q3": e["los_q3"],
                    "ICU_PROB": e["icu_probability"], "ICU_LOS": e["icu_los"]})
    return pd.DataFrame(out)


# ----------------------------------------------------------------------------- scenario matching
def scenario_filter(df: pd.DataFrame, s: Scenario) -> tuple[pd.DataFrame, list[str]]:
    """Admissions with the same disease and the same lab / surgery / complication status.

    Filters are relaxed in a fixed order when fewer than MIN_MATCH admissions remain; the notes list what was
    relaxed so the page can say so."""
    notes = []
    sub = disease_frame(df, s.disease)
    lab_state = "abnormal" if any(s.labs.get(i) for i in DISEASE_LABS.get(s.disease, [])) else "normal"
    steps = [("first-24 h lab status", lambda d: d[d.LAB24_STATUS == lab_state]),
             ("surgery status", lambda d: d[d.HAS_SURGERY == int(s.surgery)]),
             ("complication status", lambda d: d[d.HAS_COMPLICATION == int(s.complication)]),
             ("admission type", lambda d: d[d.ADMISSION_TYPE == s.admission_type]),
             ("age band (±15 years)", lambda d: d[(d.AGE - s.age).abs() <= 15])]
    cur = sub
    for name, f in steps:
        nxt = f(cur)
        if len(nxt) >= MIN_MATCH:
            cur = nxt
        else:
            notes.append(name)
    return cur, notes

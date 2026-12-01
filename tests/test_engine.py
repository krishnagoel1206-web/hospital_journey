"""Unit tests for dashboard/engine.py.   Run:  python -m unittest discover -s tests -v"""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "dashboard"))

import engine  # noqa: E402
from src.clinical_maps import DISEASE_GROUPS, DISEASE_LABS, LABS, SIM_LAB_IDS  # noqa: E402


def make_cohort(n=4000, seed=1, all_icu=False):
    """Synthetic admissions with a KNOWN relationship: an abnormal sepsis lab raises the log-odds of death by 1.2."""
    rng = np.random.default_rng(seed)
    age = rng.uniform(20, 90, n)
    sepsis = rng.random(n) < 0.4
    lactate_abn = (rng.random(n) < 0.5) & sepsis
    logit = -3.0 + 0.03 * (age - 65) + 1.2 * lactate_abn
    died = rng.random(n) < 1 / (1 + np.exp(-logit))
    icu = np.ones(n, bool) if all_icu else rng.random(n) < 0.6
    rng.random(n)
    los = np.exp(1.5 + 0.4 * lactate_abn + rng.normal(0, 0.5, n))
    adm = pd.DataFrame({
        "HADM_ID": np.arange(n), "SUBJECT_ID": np.arange(n), "AGE": age, "GENDER": rng.choice(["M", "F"], n),
        "ADMISSION_TYPE": rng.choice(["EMERGENCY", "ELECTIVE", "URGENT"], n), "DISCHARGE_LOCATION": np.where(died, "DEAD/EXPIRED", "HOME"),
        "DIED": died.astype(int), "HOSP_LOS_DAYS": los, "ICU_LOS_DAYS": np.where(icu, los * 0.3, 0.0), "HAS_ICU": icu.astype(int),
        "N_ICU_STAYS": icu.astype(int), "FIRST_ICU_UNIT": "MICU", "HOURS_TO_ICU": np.where(icu, rng.uniform(0, 60, n), np.nan),
        "N_SURGICAL_PROCEDURES": 0, "HAS_SURGERY": rng.integers(0, 2, n), "HAS_COMPLICATION": rng.integers(0, 2, n),
        "LAB24_N_RESULTS": 5, "LAB24_N_ABNORMAL": lactate_abn.astype(int), "LAB24_N_TESTS": 3,
        "LAB24_STATUS": np.where(lactate_abn, "abnormal", "normal"), "FIRST_LAB_HOURS": rng.uniform(0, 5, n), "FIRST_RX_DAY": rng.integers(0, 3, n)})
    for g in DISEASE_GROUPS:
        adm[engine.slug(g)] = 0
    adm[engine.slug("Sepsis")] = sepsis.astype(int)
    lab24 = pd.DataFrame({"HADM_ID": np.where(sepsis | True)[0], "ITEMID": 50813, "N_RESULTS": 1, "N_ABNORMAL": lactate_abn.astype(int),
                          "FIRST_VALUE": 2.0, "FIRST_ABNORMAL": lactate_abn.astype(int), "FIRST_HOURS": 1.0})
    return engine.prepare(adm, lab24)


class EngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = make_cohort()

    def test_logit_recovers_known_effect(self):
        m = engine.fit_logit(self.df, ["AGE10", "ABN_50813"], "DIED", ridge=0.1)
        coef = dict(zip(m.names, m.beta[1:]))
        self.assertAlmostEqual(coef["ABN_50813"], 1.2, delta=0.25)
        self.assertAlmostEqual(coef["AGE10"], 0.3, delta=0.12)

    def test_probabilities_and_intervals_are_ordered(self):
        m = engine.SimulatorModels(self.df, "Sepsis")
        s = engine.Scenario(disease="Sepsis", age=70)
        p, lo, hi = m.mortality(s)
        self.assertTrue(0 <= lo <= p <= hi <= 1)

    def test_abnormal_lab_raises_estimated_mortality_and_stay(self):
        m = engine.SimulatorModels(self.df, "Sepsis")
        s = engine.Scenario(disease="Sepsis", age=65)
        a = m.estimate(s)
        b = m.estimate(s.replace(labs={50813: True}))
        self.assertGreater(b["mortality"], a["mortality"] * 1.8)
        self.assertGreater(b["los"], a["los"] * 1.2)

    def test_older_age_does_not_lower_risk(self):
        m = engine.SimulatorModels(self.df, "Sepsis")
        t = engine.mortality_scenarios(m, engine.Scenario(disease="Sepsis", age=60))
        base = t.RISK.iloc[0]
        self.assertGreaterEqual(t[t.SCENARIO == "Age + 20 years"].RISK.iloc[0], base)
        self.assertEqual(t.SCENARIO.iloc[-1], "Your scenario")

    def test_los_quantiles_ordered(self):
        m = engine.SimulatorModels(self.df, "Sepsis")
        e = m.estimate(engine.Scenario(disease="Sepsis"))
        self.assertLess(e["los_q1"], e["los"])
        self.assertLess(e["los"], e["los_q3"])
        self.assertGreater(e["icu_los"], 0)

    def test_pathway_table_counts_every_admission_once(self):
        sub = engine.disease_frame(self.df, "Sepsis")
        pt = engine.pathway_table(sub)
        self.assertEqual(int(pt.ADMISSIONS.sum()), len(sub))
        self.assertAlmostEqual(float(pt.SHARE.sum()), 1.0)
        self.assertEqual(int(pt.DEATHS.sum()), int(sub.DIED.sum()))
        self.assertTrue((pt.ADMISSIONS.diff().dropna() <= 0).all())     # ranked by frequency

    def test_scenario_filter_matches_lab_state_and_relaxes_when_small(self):
        s = engine.Scenario(disease="Sepsis", age=65, admission_type="EMERGENCY", labs={50813: True})
        sub, relaxed = engine.scenario_filter(self.df, s)
        self.assertTrue((sub.LAB24_STATUS == "abnormal").all())
        tiny = self.df.assign(HAS_SURGERY=0)
        sub2, relaxed2 = engine.scenario_filter(tiny, s.replace(surgery=True))
        self.assertIn("surgery status", relaxed2)
        self.assertGreaterEqual(len(sub2), engine.MIN_GROUP_ADMISSIONS)

    def test_icu_always_switches_to_late_icu_contrast(self):
        all_icu = make_cohort(all_icu=True)
        m = engine.SimulatorModels(all_icu, "Sepsis")
        self.assertTrue(m.icu_always)
        self.assertEqual(m.icu_feature, "ICU_LATE")
        self.assertIsNone(m.icu)

    def test_wilson_interval(self):
        lo, hi = engine.wilson(10, 100)
        self.assertLess(lo, 0.10)
        self.assertGreater(hi, 0.10)
        self.assertTrue(np.isnan(engine.wilson(0, 0)[0]))

    def test_every_disease_lab_has_a_definition(self):
        for d, ids in DISEASE_LABS.items():
            self.assertIn(d, DISEASE_GROUPS)
            for i in ids:
                self.assertIn(i, LABS, f"{d}: lab {i} missing from LABS")
                self.assertIn(i, SIM_LAB_IDS)


if __name__ == "__main__":
    unittest.main()

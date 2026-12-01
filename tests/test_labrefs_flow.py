"""Tests for dashboard/labrefs.py (lab classification) and the pathway flow in dashboard/page_pathways.py.
Run:  python -m unittest discover -s tests -v"""
import sys
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "dashboard"))

import engine  # noqa: E402
import labrefs  # noqa: E402
from test_engine import make_cohort  # noqa: E402


def cls(item, values, sex="M", age=60):
    v = pd.Series(values, dtype=float)
    return labrefs.classify_values(item, v, pd.Series([sex] * len(v)), pd.Series([age] * len(v)))


class LabReferenceTests(unittest.TestCase):
    def test_lactate_range_edges(self):
        r = cls(50813, [0.4, 0.5, 2.0, 2.1])
        self.assertEqual(list(r.STATUS), ["Abnormal", "Normal", "Normal", "Abnormal"])
        self.assertEqual(list(r.DIRECTION), ["low", "", "", "high"])

    def test_creatinine_depends_on_sex(self):
        self.assertEqual(cls(50912, [1.2], sex="M").STATUS[0], "Normal")
        self.assertEqual(cls(50912, [1.2], sex="F").STATUS[0], "Abnormal")

    def test_hemoglobin_depends_on_sex(self):
        self.assertEqual(cls(51222, [13.0], sex="F").STATUS[0], "Normal")
        self.assertEqual(cls(51222, [13.0], sex="M").STATUS[0], "Abnormal")

    def test_ntprobnp_upper_limit_rises_with_age(self):
        self.assertEqual(cls(50963, [300], age=60).STATUS[0], "Abnormal")
        self.assertEqual(cls(50963, [300], age=80).STATUS[0], "Normal")

    def test_missing_values_and_missing_ranges_are_not_guessed(self):
        self.assertEqual(cls(50813, [float("nan")]).STATUS[0], "Unavailable")
        self.assertEqual(cls(51003, [0.5]).STATUS[0], "Unavailable")       # troponin: assay specific
        self.assertIn(51003, labrefs.REFERENCE_UNAVAILABLE)

    def test_sepsis_lactate_threshold_is_strictly_above_two(self):
        f, t = labrefs.threshold_flags("Sepsis", 50813, pd.Series([1.9, 2.0, 2.01, 4.0]), pd.Series([60] * 4))
        self.assertEqual(list(f), [False, False, True, True])
        self.assertIn("Sepsis-3", t["source"])

    def test_sepsis_wbc_is_two_sided(self):
        f, _ = labrefs.threshold_flags("Sepsis", 51301, pd.Series([3.9, 4.0, 12.0, 12.1]), pd.Series([60] * 4))
        self.assertEqual(list(f), [True, False, False, True])

    def test_heart_failure_cutoff_is_age_stratified(self):
        f, _ = labrefs.threshold_flags("Heart failure", 50963, pd.Series([500, 500, 500, 2000]), pd.Series([40, 60, 80, 80]))
        self.assertEqual(list(f), [True, False, False, True])

    def test_unavailable_thresholds_return_no_flags_and_a_reason(self):
        for disease, item in (("Acute kidney injury", 50912), ("Myocardial infarction", 51003), ("Chronic kidney disease", 50912)):
            f, t = labrefs.threshold_flags(disease, item, pd.Series([1.0]), pd.Series([60]))
            self.assertIsNone(f)
            self.assertTrue(t["unavailable"])

    def test_every_threshold_refers_to_a_known_test_and_source(self):
        for (disease, item), t in labrefs.DISEASE_THRESHOLDS.items():
            self.assertIn(item, labrefs.TESTS)
            self.assertTrue("source" in t or "unavailable" in t)


class FlowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls_):
        import page_pathways
        cls_.pp = page_pathways
        cls_.sub = engine.disease_frame(make_cohort(), "Sepsis")

    def test_each_column_accounts_for_every_admission(self):
        nodes, edges = self.pp.build_flow(self.sub)
        n = len(self.sub)
        for c in range(len(self.pp.COLS)):
            self.assertEqual(sum(v["n"] for k, v in nodes.items() if k[0] == c), n, f"column {c}")

    def test_edges_conserve_flow(self):
        nodes, edges = self.pp.build_flow(self.sub)
        for k, v in nodes.items():
            if k[0] < len(self.pp.COLS) - 1:
                out = sum(e for (a, b), e in edges.items() if a == k)
                self.assertEqual(out, v["n"], f"outflow of {k}")
            if k[0] > 0:
                inflow = sum(e for (a, b), e in edges.items() if b == k)
                self.assertEqual(inflow, v["n"], f"inflow of {k}")

    def test_figure_builds_with_one_hover_per_node(self):
        nodes, edges = self.pp.build_flow(self.sub)
        fig, keys = self.pp.flow_figure(nodes, edges)
        self.assertEqual(len(keys), len(nodes))
        self.assertEqual(len(fig.data[-1].hovertext), len(nodes))

    def test_understanding_text_mentions_the_top_route(self):
        nodes, _ = self.pp.build_flow(self.sub)
        pt = engine.pathway_table(self.sub)
        text = " ".join(self.pp.understanding(nodes, self.sub, pt, "Sepsis"))
        self.assertIn(pt.iloc[0].PATHWAY, text)


if __name__ == "__main__":
    unittest.main()

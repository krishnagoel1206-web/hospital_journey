"""Tests for tools/validate_dates.py using tiny hand-made CSV datasets.  Run: python -m unittest discover -s tests"""
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import validate_dates  # noqa: E402


def write(folder, adm_dis="2010-01-05 10:00:00", lab_time="2010-01-03 12:00:00", icu_out="2010-01-04 10:00:00", rx_subject=1):
    d = Path(folder)
    (d / "PATIENTS.csv").write_text("subject_id,dob,dod\n1,1950-01-01 00:00:00,\n")
    (d / "ADMISSIONS.csv").write_text("subject_id,hadm_id,admittime,dischtime,deathtime,edregtime,edouttime,hospital_expire_flag\n"
                                      f"1,10,2010-01-02 08:00:00,{adm_dis},,,,0\n")
    (d / "ICUSTAYS.csv").write_text(f"subject_id,hadm_id,icustay_id,intime,outtime\n1,10,100,2010-01-02 12:00:00,{icu_out}\n")
    (d / "TRANSFERS.csv").write_text("subject_id,hadm_id,icustay_id,intime,outtime,eventtype\n1,10,100,2010-01-02 12:00:00,2010-01-03 12:00:00,transfer\n")
    (d / "LABEVENTS.csv").write_text(f"subject_id,hadm_id,charttime\n1,10,{lab_time}\n")
    (d / "PRESCRIPTIONS.csv").write_text(f"subject_id,hadm_id,startdate,enddate\n{rx_subject},10,2010-01-02 00:00:00,2010-01-03 00:00:00\n")
    (d / "DIAGNOSES_ICD.csv").write_text("subject_id,hadm_id\n1,10\n")
    (d / "PROCEDURES_ICD.csv").write_text("subject_id,hadm_id\n1,10\n")


class ValidatorTests(unittest.TestCase):
    def run_v(self, **kw):
        with tempfile.TemporaryDirectory() as t:
            write(t, **kw)
            return validate_dates.main(["--csv", t, "--start", "2000-01-01", "--end", "2016-12-31"])

    def test_clean_dataset_passes(self):
        self.assertEqual(self.run_v(), 0)

    def test_lab_before_admission_fails(self):
        self.assertEqual(self.run_v(lab_time="2010-01-01 12:00:00"), 1)

    def test_discharge_before_admission_fails(self):
        self.assertEqual(self.run_v(adm_dis="2010-01-01 10:00:00"), 1)

    def test_icu_after_discharge_fails(self):
        self.assertEqual(self.run_v(icu_out="2010-01-09 10:00:00"), 1)

    def test_wrong_patient_id_fails(self):
        self.assertEqual(self.run_v(rx_subject=2), 1)

    def test_date_outside_window_fails(self):
        self.assertEqual(self.run_v(lab_time="2017-01-01 00:00:00", adm_dis="2017-01-05 10:00:00", icu_out="2017-01-03 00:00:00"), 1)


if __name__ == "__main__":
    unittest.main()

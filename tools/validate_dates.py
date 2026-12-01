"""Validate dates, chronology and ID consistency of a MIMIC-III-schema dataset.

    python tools/validate_dates.py --csv "C:/path/to/synthetic_mimic_v3"
    python tools/validate_dates.py --parquet outputs/extended/parquet/clean
    options:  --start 2000-01-01 --end 2016-12-31 --lab-tolerance-hours 0 --json report.json

Exit code 0 only when every check has zero violations.  Checks:
  1  minimum / maximum of every clinical timestamp column
  2  records outside the permitted window
  3  discharge before admission
  4  lab results outside their admission (charted before admission or after discharge)
  5  medication orders outside their admission, and end before start
  6  ICU stays outside the admission, ICU out before ICU in, transfers outside the admission
  7  procedures (ICD-9 procedure rows carry no timestamp; they are placed at discharge, which must be inside the window)
  8  patient / admission / ICU-stay IDs consistent across tables
Birth dates are not clinical events and are not checked against the window.
"""
import argparse
import gzip
import json
import sys
from pathlib import Path

import pandas as pd

CLINICAL = {"PATIENTS": ["DOD", "DOD_HOSP", "DOD_SSN"], "ADMISSIONS": ["ADMITTIME", "DISCHTIME", "DEATHTIME", "EDREGTIME", "EDOUTTIME"],
            "ICUSTAYS": ["INTIME", "OUTTIME"], "TRANSFERS": ["INTIME", "OUTTIME"], "LABEVENTS": ["CHARTTIME"],
            "PRESCRIPTIONS": ["STARTDATE", "ENDDATE"], "CHARTEVENTS": ["CHARTTIME", "STORETIME"]}
KEYS = {"PATIENTS": ["SUBJECT_ID"], "ADMISSIONS": ["SUBJECT_ID", "HADM_ID"], "ICUSTAYS": ["SUBJECT_ID", "HADM_ID", "ICUSTAY_ID"],
        "TRANSFERS": ["SUBJECT_ID", "HADM_ID", "ICUSTAY_ID"], "LABEVENTS": ["SUBJECT_ID", "HADM_ID"], "PRESCRIPTIONS": ["SUBJECT_ID", "HADM_ID"],
        "DIAGNOSES_ICD": ["SUBJECT_ID", "HADM_ID"], "PROCEDURES_ICD": ["SUBJECT_ID", "HADM_ID"]}


class Source:
    def __init__(self, csv=None, parquet=None):
        self.csv, self.parquet = csv, parquet

    def has(self, table):
        if self.parquet:
            return (Path(self.parquet) / table).exists()
        return self._csv_path(table) is not None

    def _csv_path(self, table):
        for p in Path(self.csv).rglob("*"):
            if p.is_file() and p.name.lower() in (table.lower() + ".csv", table.lower() + ".csv.gz"):
                return p
        return None

    def chunks(self, table, cols):
        wanted = [c for c in cols]
        if self.parquet:
            import pyarrow.dataset as ds
            d = ds.dataset(str(Path(self.parquet) / table), format="parquet")
            have = [c for c in wanted if c in d.schema.names]
            for b in d.to_batches(columns=have, batch_size=2_000_000):
                yield b.to_pandas()
            return
        p = self._csv_path(table)
        opener = gzip.open if p.suffix == ".gz" else open
        with opener(p, "rt", encoding="utf-8") as f:
            header = f.readline().strip().split(",")
        upper = {h.upper(): h for h in header}
        use = [upper[c] for c in wanted if c in upper]
        ts = [upper[c] for c in wanted if c in upper and c in sum(CLINICAL.values(), []) + ["DOB"]]
        for ch in pd.read_csv(p, usecols=use, chunksize=2_000_000, parse_dates=ts, low_memory=False):
            ch.columns = [c.upper() for c in ch.columns]
            yield ch

    def frame(self, table, cols):
        parts = list(self.chunks(table, cols))
        return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=cols)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--csv")
    g.add_argument("--parquet")
    ap.add_argument("--start", default="2000-01-01")
    ap.add_argument("--end", default="2016-12-31")
    ap.add_argument("--lab-tolerance-hours", type=float, default=0.0, help="allow labs this long before admission (ED labs in real MIMIC-III)")
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    src = Source(a.csv, a.parquet)
    lo, hi = pd.Timestamp(a.start), pd.Timestamp(a.end) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
    rows, ranges = [], {}

    def rec(group, name, violations, total, note=""):
        rows.append({"check": f"{group}: {name}", "violations": int(violations), "of": int(total), "note": note})

    # ---- 1 + 2: ranges
    for t, cols in CLINICAL.items():
        if not src.has(t):
            continue
        mn, mx, out, tot = {}, {}, {}, 0
        for ch in src.chunks(t, cols):
            tot += len(ch)
            for c in [c for c in cols if c in ch.columns]:
                s = ch[c].dropna()
                if s.empty:
                    continue
                mn[c] = min(mn.get(c, s.min()), s.min())
                mx[c] = max(mx.get(c, s.max()), s.max())
                out[c] = out.get(c, 0) + int(((s < lo) | (s > hi)).sum())
        for c in mn:
            ranges[f"{t}.{c}"] = {"min": str(mn[c]), "max": str(mx[c]), "outside_window": out[c]}
            rec("date range", f"{t}.{c} within {a.start}..{a.end}", out[c], tot, f"min {mn[c]} · max {mx[c]}")

    # ---- admissions
    adm = src.frame("ADMISSIONS", ["SUBJECT_ID", "HADM_ID", "ADMITTIME", "DISCHTIME", "DEATHTIME", "EDREGTIME", "EDOUTTIME", "HOSPITAL_EXPIRE_FLAG"])
    rec("admissions", "discharge not before admission", (adm.DISCHTIME < adm.ADMITTIME).sum(), len(adm))
    rec("admissions", "HADM_ID unique", adm.HADM_ID.duplicated().sum(), len(adm))
    if "DEATHTIME" in adm:
        dd = adm[adm.DEATHTIME.notna()]
        rec("admissions", "death time inside the admission", ((dd.DEATHTIME < dd.ADMITTIME) | (dd.DEATHTIME > dd.DISCHTIME + pd.Timedelta(minutes=1))).sum(), len(dd))
    ed = adm[adm.EDREGTIME.notna() & adm.EDOUTTIME.notna()] if "EDREGTIME" in adm else adm.iloc[0:0]
    rec("admissions", "ED registration not after ED exit", (ed.EDOUTTIME < ed.EDREGTIME).sum(), len(ed))
    span = adm.set_index("HADM_ID")[["SUBJECT_ID", "ADMITTIME", "DISCHTIME"]]

    # ---- patients
    pat = src.frame("PATIENTS", ["SUBJECT_ID", "DOD"])
    rec("ids", "every admission has a patient", (~adm.SUBJECT_ID.isin(pat.SUBJECT_ID)).sum(), len(adm))
    last = adm.groupby("SUBJECT_ID").DISCHTIME.max()
    d = pat.dropna(subset=["DOD"]).set_index("SUBJECT_ID").join(last, how="inner")
    rec("patients", "date of death not before the last discharge (minus 1 day for date-only deaths)", (d.DOD < d.DISCHTIME.dt.normalize()).sum(), len(d))

    # ---- labs
    bad_lo = bad_hi = bad_id = n = orphan = 0
    for ch in src.chunks("LABEVENTS", ["SUBJECT_ID", "HADM_ID", "CHARTTIME"]):
        ch = ch.dropna(subset=["HADM_ID"])
        n += len(ch)
        m = ch.merge(span, left_on="HADM_ID", right_index=True, how="left", suffixes=("", "_A"))
        orphan += int(m.ADMITTIME.isna().sum())
        bad_id += int((m.SUBJECT_ID != m.SUBJECT_ID_A).sum() - m.ADMITTIME.isna().sum())
        bad_lo += int((m.CHARTTIME < m.ADMITTIME - pd.Timedelta(hours=a.lab_tolerance_hours)).sum())
        bad_hi += int((m.CHARTTIME > m.DISCHTIME).sum())
    rec("labs", f"not charted before admission (tolerance {a.lab_tolerance_hours:g} h)", bad_lo, n)
    rec("labs", "not charted after discharge", bad_hi, n)
    rec("ids", "lab rows carry the admission's patient ID", bad_id, n)
    rec("ids", "lab rows belong to an existing admission", orphan, n)

    # ---- medications
    rx = src.frame("PRESCRIPTIONS", ["SUBJECT_ID", "HADM_ID", "STARTDATE", "ENDDATE"])
    m = rx.merge(span, left_on="HADM_ID", right_index=True, how="left", suffixes=("", "_A"))
    rec("medications", "order starts on or after the admission date", (m.STARTDATE < m.ADMITTIME.dt.normalize()).sum(), len(m))
    rec("medications", "order starts before discharge", (m.STARTDATE > m.DISCHTIME).sum(), len(m))
    e = m.dropna(subset=["ENDDATE"])
    rec("medications", "order ends on or after it starts", (e.ENDDATE < e.STARTDATE).sum(), len(e))
    rec("medications", "order ends by the discharge date", (e.ENDDATE > e.DISCHTIME.dt.normalize()).sum(), len(e))
    rec("ids", "medication rows carry the admission's patient ID", ((m.SUBJECT_ID != m.SUBJECT_ID_A) & m.ADMITTIME.notna()).sum(), len(m))
    rec("ids", "medication rows belong to an existing admission", m.ADMITTIME.isna().sum(), len(m))

    # ---- ICU
    icu = src.frame("ICUSTAYS", ["SUBJECT_ID", "HADM_ID", "ICUSTAY_ID", "INTIME", "OUTTIME"])
    m = icu.merge(span, left_on="HADM_ID", right_index=True, how="left", suffixes=("", "_A"))
    rec("ICU", "ICU stay starts inside the admission", ((m.INTIME < m.ADMITTIME) | (m.INTIME > m.DISCHTIME)).sum(), len(m))
    o = m.dropna(subset=["OUTTIME"])
    rec("ICU", "ICU stay ends after it starts", (o.OUTTIME < o.INTIME).sum(), len(o))
    rec("ICU", "ICU stay ends by discharge", (o.OUTTIME > o.DISCHTIME).sum(), len(o))
    rec("ids", "ICU stays carry the admission's patient ID", ((m.SUBJECT_ID != m.SUBJECT_ID_A) & m.ADMITTIME.notna()).sum(), len(m))
    rec("ids", "ICUSTAY_ID unique", icu.ICUSTAY_ID.duplicated().sum(), len(icu))
    if src.has("TRANSFERS"):
        tr = src.frame("TRANSFERS", ["SUBJECT_ID", "HADM_ID", "ICUSTAY_ID", "INTIME", "OUTTIME", "EVENTTYPE"])
        m = tr.merge(span, left_on="HADM_ID", right_index=True, how="left", suffixes=("", "_A"))
        rec("transfers", "movement starts inside the admission", ((m.INTIME < m.ADMITTIME) | (m.INTIME > m.DISCHTIME)).sum(), len(m))
        o = m.dropna(subset=["OUTTIME"])
        rec("transfers", "movement ends after it starts", (o.OUTTIME < o.INTIME).sum(), len(o))
        rec("transfers", "movement ends by discharge", (o.OUTTIME > o.DISCHTIME).sum(), len(o))
        rec("ids", "transfers carry the admission's patient ID", ((m.SUBJECT_ID != m.SUBJECT_ID_A) & m.ADMITTIME.notna()).sum(), len(m))
        t2 = tr.dropna(subset=["ICUSTAY_ID"]).merge(icu[["ICUSTAY_ID", "HADM_ID"]], on="ICUSTAY_ID", how="left", suffixes=("", "_I"))
        rec("ids", "transfer ICU stays exist and belong to the same admission", (t2.HADM_ID_I.isna() | (t2.HADM_ID != t2.HADM_ID_I)).sum(), len(t2))

    # ---- diagnoses and procedures (no timestamps)
    for t in ("DIAGNOSES_ICD", "PROCEDURES_ICD"):
        if src.has(t):
            x = src.frame(t, ["SUBJECT_ID", "HADM_ID"])
            m = x.merge(span, left_on="HADM_ID", right_index=True, how="left", suffixes=("", "_A"))
            rec("ids", f"{t} rows carry the admission's patient ID", ((m.SUBJECT_ID != m.SUBJECT_ID_A) & m.ADMITTIME.notna()).sum(), len(m))
            rec("ids", f"{t} rows belong to an existing admission", m.ADMITTIME.isna().sum(), len(m))
    rec("procedures", "discharge (the time procedures are placed at) inside the window", ((adm.DISCHTIME < lo) | (adm.DISCHTIME > hi)).sum(), len(adm),
        "ICD-9 procedure rows have no timestamp in MIMIC-III")

    rep = pd.DataFrame(rows)
    total_bad = int(rep.violations.sum())
    pd.set_option("display.width", 200, "display.max_colwidth", 90)
    print(rep.to_string(index=False))
    print(f"\n{'PASS' if total_bad == 0 else 'FAIL'}: {total_bad:,} violations across {len(rep)} checks; "
          f"overall minimum {min(pd.Timestamp(v['min']) for v in ranges.values())} · maximum {max(pd.Timestamp(v['max']) for v in ranges.values())}")
    if a.json:
        Path(a.json).write_text(json.dumps({"window": [a.start, a.end], "ranges": ranges, "checks": rows, "violations": total_bad}, indent=2))
    return 0 if total_bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

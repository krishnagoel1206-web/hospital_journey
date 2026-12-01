#!/usr/bin/env python3
"""
synth_mimic.py - generate a SYNTHETIC dataset with the MIMIC-III schema, at any scale,
by learning from the open MIMIC-III demo CSVs.

    python synth_mimic.py --demo /path/to/mimic-iii-demo --out ./synthetic_mimic --patients 46520
    python synth_mimic.py --demo ... --out ... --patients 46520 --with-chartevents   # tens of GB

How it works
  * PATIENTS / ADMISSIONS / ICUSTAYS / TRANSFERS are simulated: new IDs, new timelines
    (dates in 2100-2200 like MIMIC), with a hidden per-admission "severity" that drives
    length of stay, ICU time, lab volume, abnormal-lab share, medication volume and death.
  * Event tables (LABEVENTS, PRESCRIPTIONS, DIAGNOSES_ICD, PROCEDURES_ICD, CHARTEVENTS)
    are built by resampling demo rows (so item ids, units, drug names, codes stay coherent),
    re-keyed to the synthetic stays, re-timed, and with numeric values jittered.
  * Dictionary tables (D_*.csv, CAREGIVERS) are copied unchanged.

The output is synthetic. It is for pipeline / scalability work, not clinical conclusions.
Requires: python 3.9+, numpy, pandas.
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

NAT = np.iinfo(np.int64).min
DAY = 86400
YEAR = int(365.2425 * DAY)
EPOCH_2100 = int(np.datetime64("2100-01-01", "s").astype(np.int64))   # kept for reference (old date window)
EPOCH_START = EPOCH_2100                                              # set from --start in main()
EPOCH_END = EPOCH_2100                                                # set from --end in main()

TRANSFER_COLS = ["ROW_ID", "SUBJECT_ID", "HADM_ID", "ICUSTAY_ID", "DBSOURCE", "EVENTTYPE",
                 "PREV_CAREUNIT", "CURR_CAREUNIT", "PREV_WARDID", "CURR_WARDID",
                 "INTIME", "OUTTIME", "LOS"]


# ----------------------------------------------------------------------------- helpers
def find_table(demo: Path, name: str):
    for p in sorted(demo.rglob("*")):
        if p.is_file() and p.name.lower() in (name.lower() + ".csv", name.lower() + ".csv.gz"):
            return p
    return None


def to_secs(series) -> np.ndarray:
    """string timestamps -> int64 seconds since epoch (NAT for missing)."""
    dt = pd.to_datetime(pd.Series(series), errors="coerce", format="mixed")
    return dt.to_numpy().astype("datetime64[s]").astype(np.int64)


def fmt_time(secs: np.ndarray) -> np.ndarray:
    """int64 seconds -> object array of 'YYYY-MM-DD HH:MM:SS' (NaN for NAT)."""
    secs = np.asarray(secs, dtype=np.int64)
    mask = secs == NAT
    s = np.datetime_as_string(np.where(mask, 0, secs).astype("datetime64[s]"), unit="s")
    s = s.astype("U19")
    s.view("U1").reshape(len(s), 19)[:, 10] = " "
    out = s.astype(object)
    out[mask] = np.nan
    return out


def nullable_int(values, mask=None):
    values = np.asarray(values)
    if mask is None:
        mask = np.zeros(len(values), dtype=bool)
    return pd.arrays.IntegerArray(np.where(mask, 0, values).astype(np.int64), np.asarray(mask))


def num(arr) -> np.ndarray:
    return pd.to_numeric(pd.Series(arr), errors="coerce").to_numpy(dtype=float)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def calibrate(lin, eligible, target):
    """intercept b so that mean(eligible * sigmoid(lin + b)) == target."""
    lo, hi = -30.0, 30.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if (eligible * sigmoid(lin + mid)).mean() < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def batches(counts, max_rows):
    """yield (start, end) slices of parents so each slice has <= ~max_rows child rows."""
    start, acc = 0, 0
    for i, c in enumerate(counts):
        if acc + c > max_rows and i > start:
            yield start, i
            start, acc = i, 0
        acc += c
    if start < len(counts):
        yield start, len(counts)


class Table:
    """A demo table: original header + object arrays keyed by UPPERCASE column name."""

    def __init__(self, path: Path):
        df = pd.read_csv(path, dtype=str, low_memory=False)
        self.header = list(df.columns)
        self.upper = [c.strip().upper() for c in self.header]
        self.n = len(df)
        self.col = {u: np.array(df[c].to_numpy(dtype=object), dtype=object) for u, c in zip(self.upper, self.header)}
        for u in self.upper:  # normalise missing values to NaN
            a = self.col[u]
            a[pd.isna(a)] = np.nan

    def has(self, c):
        return c in self.col

    def take(self, idx, skip=()):
        return {u: self.col[u][idx] for u in self.upper if u not in skip}


class Writer:
    def __init__(self, out: Path, dirty: float, rng):
        self.out, self.dirty, self.rng = out, dirty, rng
        self.rows, self.files = {}, {}

    def write(self, name, table_or_cols, cols, n, dup=False, null_cols=()):
        """cols: dict UPPER->array. Column order / header case follow the demo file."""
        if n == 0:
            return
        if isinstance(table_or_cols, Table):
            upper, header = table_or_cols.upper, table_or_cols.header
        else:
            upper, header = table_or_cols, table_or_cols
        done = self.rows.get(name, 0)
        cols = dict(cols)
        if "ROW_ID" in upper:
            cols["ROW_ID"] = np.arange(done + 1, done + n + 1)
        df = pd.DataFrame({h: cols.get(u, np.full(n, np.nan, dtype=object))
                           for u, h in zip(upper, header)})
        if self.dirty > 0:
            for u in null_cols:  # veracity: knock out some values
                if u in upper:
                    h = header[upper.index(u)]
                    df.loc[self.rng.random(n) < self.dirty, h] = np.nan
            if dup:  # veracity: exact duplicate rows
                k = self.rng.binomial(n, self.dirty)
                if k:
                    df = pd.concat([df, df.iloc[self.rng.integers(0, n, k)]], ignore_index=True)
        path = self.out / f"{name}.csv"
        df.to_csv(path, mode="a" if done else "w", header=not done, index=False)
        self.rows[name] = done + n
        self.files[name] = self.files.get(name, 0) + len(df)


# ----------------------------------------------------------------------------- demo model
class Demo:
    def __init__(self, demo_dir: Path, want_chart: bool):
        self.t = {}
        names = ["PATIENTS", "ADMISSIONS", "ICUSTAYS", "TRANSFERS", "DIAGNOSES_ICD",
                 "PROCEDURES_ICD", "LABEVENTS", "PRESCRIPTIONS", "D_ICD_DIAGNOSES",
                 "D_ICD_PROCEDURES"] + (["CHARTEVENTS"] if want_chart else [])
        for nm in names:
            p = find_table(demo_dir, nm)
            if p is not None:
                self.t[nm] = Table(p)
                print(f"  loaded {nm:<18} {self.t[nm].n:>9,} rows")
        for req in ("PATIENTS", "ADMISSIONS", "ICUSTAYS"):
            if req not in self.t:
                sys.exit(f"ERROR: {req}.csv not found under {demo_dir} - it is required.")

        pat, adm, icu = self.t["PATIENTS"], self.t["ADMISSIONS"], self.t["ICUSTAYS"]
        a_subj, a_hadm = num(adm.col["SUBJECT_ID"]), num(adm.col["HADM_ID"])
        a_in, a_out = to_secs(adm.col["ADMITTIME"]), to_secs(adm.col["DISCHTIME"])
        self.adm_los = np.clip((a_out - a_in) / DAY, 0.08, 300)
        self.adm_per_pat = pd.Series(a_subj).value_counts().to_numpy()
        self.adm_died = (num(adm.col["HOSPITAL_EXPIRE_FLAG"]) == 1) if adm.has("HOSPITAL_EXPIRE_FLAG") \
            else np.zeros(adm.n, bool)
        if adm.has("DISCHARGE_LOCATION"):
            dl = adm.col["DISCHARGE_LOCATION"][~self.adm_died]
            dl = dl[[isinstance(x, str) and "DEAD" not in x.upper() for x in dl]]
            self.surv_disch = dl if len(dl) else np.array(["HOME"], dtype=object)

        # age at first admission (MIMIC shifts >89 year olds to ~300)
        first = pd.Series(a_in).groupby(a_subj).min()
        dob = pd.Series(to_secs(pat.col["DOB"]), index=num(pat.col["SUBJECT_ID"]))
        age = ((first - dob.reindex(first.index)) / YEAR).dropna().to_numpy()
        age = age[age >= 0]
        self.ages = np.where(age > 120, 91.0, age) if len(age) else np.array([65.0])

        # ICU
        i_hadm = num(icu.col["HADM_ID"])
        i_in, i_out = to_secs(icu.col["INTIME"]), to_secs(icu.col["OUTTIME"])
        los = (i_out - i_in) / DAY
        self.icu_los = np.clip(los[(i_in != NAT) & (i_out != NAT)], 0.02, 150)
        self.icu_per_adm = pd.Series(i_hadm).value_counts().reindex(a_hadm).fillna(0).to_numpy().astype(int)
        self.ward_ids = np.array([20, 30, 40, 50], dtype=float)
        if "TRANSFERS" in self.t and self.t["TRANSFERS"].has("CURR_WARDID"):
            w = num(self.t["TRANSFERS"].col["CURR_WARDID"])
            if np.isfinite(w).any():
                self.ward_ids = w[np.isfinite(w)]

        los_by_hadm = pd.Series(self.adm_los, index=a_hadm)
        los_by_hadm = los_by_hadm[~los_by_hadm.index.duplicated()]

        def per_adm_counts(name):
            h = pd.Series(num(self.t[name].col["HADM_ID"])).dropna()
            return h.value_counts().reindex(los_by_hadm.index).fillna(0)

        # per-admission counts / per-day rates for the event tables
        for nm in ("DIAGNOSES_ICD", "PROCEDURES_ICD"):
            if nm in self.t:
                setattr(self, nm + "_n", per_adm_counts(nm).to_numpy())
        for nm in ("LABEVENTS", "PRESCRIPTIONS"):
            if nm in self.t:
                c = per_adm_counts(nm)
                rate = (c / los_by_hadm.clip(lower=0.25)).to_numpy()
                # rescale so the average rows per admission matches the demo
                rate = rate * (c.mean() / max(rate.mean() * los_by_hadm.mean(), 1e-9))
                setattr(self, nm + "_rate", rate)
        if "LABEVENTS" in self.t:
            lab = self.t["LABEVENTS"]
            flag = lab.col["FLAG"] if lab.has("FLAG") else np.full(lab.n, np.nan, dtype=object)
            is_abn = np.array([isinstance(x, str) and x.strip().lower() == "abnormal" for x in flag])
            self.lab_abn, self.lab_norm = np.flatnonzero(is_abn), np.flatnonzero(~is_abn)
            self.lab_abn_rate = float(np.clip(is_abn.mean(), 0.02, 0.9))
        if "CHARTEVENTS" in self.t:
            ce = self.t["CHARTEVENTS"]
            c = pd.Series(num(ce.col["ICUSTAY_ID"])).dropna().value_counts()
            ilos = pd.Series(np.clip(los, 0.05, None), index=num(icu.col["ICUSTAY_ID"]))
            c = c.reindex(ilos.index).fillna(0)
            rate = (c / ilos).dropna().to_numpy()
            if len(rate) and rate.mean() > 0:
                rate = rate * (c.mean() / (rate.mean() * np.nanmean(ilos)))
            self.chart_rate = rate if len(rate) else np.array([1000.0])
        for nm in ("LABEVENTS", "CHARTEVENTS"):
            if nm in self.t and self.t[nm].has("VALUENUM"):
                vn = num(self.t[nm].col["VALUENUM"])
                setattr(self, nm + "_vn", vn)
                setattr(self, nm + "_int", np.isfinite(vn) & (np.round(vn) == vn))


def jitter_values(rng, cols, vn_pool, int_pool, idx, sd=0.03):
    """jitter VALUENUM (and the matching VALUE text) of resampled rows."""
    vn, isint = vn_pool[idx], int_pool[idx]
    ok = np.isfinite(vn)
    new = np.where(ok, vn * rng.normal(1.0, sd, len(idx)), 0.0)
    txt = np.where(isint, np.round(new).astype(np.int64).astype(str), np.round(new, 2).astype(str)).astype(object)
    cols["VALUENUM"] = np.where(ok, txt, np.nan)
    if "VALUE" in cols:
        cols["VALUE"] = np.where(ok, txt, cols["VALUE"])


# ----------------------------------------------------------------------------- generation
def generate_chunk(rng, D, W, P, ids, args):
    t = D.t
    pat_t, adm_t, icu_t = t["PATIENTS"], t["ADMISSIONS"], t["ICUSTAYS"]

    # ---------------- patients & admissions
    subj = ids["subject"] + np.arange(P)
    ids["subject"] += P
    nadm = rng.choice(D.adm_per_pat, P)
    A = int(nadm.sum())
    first_ix = np.r_[0, np.cumsum(nadm)[:-1]]
    pat_of = np.repeat(np.arange(P), nadm)
    seq = np.arange(A) - first_ix[pat_of]
    is_last = seq == nadm[pat_of] - 1
    hadm = ids["hadm"] + np.arange(A)
    ids["hadm"] += A

    age0 = rng.choice(D.ages, P)
    age0 = np.where(age0 >= 18, np.clip(age0 + rng.normal(0, 2.5, P), 18, 96), age0)
    sev = 0.85 * rng.normal(size=A) + 0.4 * rng.normal(size=P)[pat_of]  # hidden severity

    los = rng.choice(D.adm_los, A) * np.exp(0.35 * sev) * rng.lognormal(0, 0.25, A)
    los_s = (np.clip(los, 0.08, 250) * DAY).astype(np.int64)
    gap = np.where(seq == 0, 0, (rng.exponential(200, A) + 1) * DAY).astype(np.int64)
    step = gap + np.where(seq == 0, 0, np.r_[0, los_s[:-1]])
    cum = np.cumsum(step)
    # Dates: every patient's whole timeline (first admission .. last discharge .. later death) must lie inside
    # [EPOCH_START, EPOCH_END].  The random draw is the same as before; it is now used as a fraction of the room
    # left after the patient's own chain of admissions, so each chain fits by construction.  All other random
    # numbers (and all clinical content) are unchanged.
    rel = cum - cum[first_ix][pat_of]
    chain = np.maximum.reduceat(rel + los_s, first_ix)               # seconds from first admission to last discharge
    room = (EPOCH_END - EPOCH_START) - chain
    if (room < 0).any():
        raise ValueError(f"{int((room < 0).sum())} patients have a care chain longer than the date window; widen --start/--end")
    u = rng.integers(0, 100 * YEAR, P) / (100 * YEAR)
    first_admit = EPOCH_START + (u * room).astype(np.int64)
    admit = first_admit[pat_of] + (cum - cum[first_ix][pat_of])
    admit -= admit % 60
    disch = admit + los_s
    disch -= disch % 60
    los_d = (disch - admit) / DAY
    age = age0[pat_of] + (admit - first_admit[pat_of]) / YEAR

    base = rng.integers(0, adm_t.n, A)
    a = adm_t.take(base)
    emerg = np.zeros(A)
    if adm_t.has("ADMISSION_TYPE"):
        emerg = np.array([x == "EMERGENCY" for x in a["ADMISSION_TYPE"]], dtype=float)
    lin = 1.15 * sev + 0.035 * (age - 65) + 0.5 * emerg
    died = (rng.random(A) < sigmoid(lin + calibrate(lin, is_last, args.mortality))) & is_last

    a.update(SUBJECT_ID=subj[pat_of], HADM_ID=hadm, ADMITTIME=fmt_time(admit), DISCHTIME=fmt_time(disch),
             DEATHTIME=fmt_time(np.where(died, disch, NAT)), HOSPITAL_EXPIRE_FLAG=died.astype(int))
    if adm_t.has("DISCHARGE_LOCATION"):
        a["DISCHARGE_LOCATION"] = np.where(died, "DEAD/EXPIRED", rng.choice(D.surv_disch, A))
    if adm_t.has("EDREGTIME"):
        has_ed = np.array([isinstance(x, str) for x in a["EDREGTIME"]])
        edreg = admit - rng.integers(30, 600, A) * 60
        a["EDREGTIME"] = fmt_time(np.where(has_ed, edreg, NAT))
        if adm_t.has("EDOUTTIME"):
            a["EDOUTTIME"] = fmt_time(np.where(has_ed, admit + rng.integers(10, 300, A) * 60, NAT))
    W.write("ADMISSIONS", adm_t, a, A, null_cols=("MARITAL_STATUS", "RELIGION", "LANGUAGE"))

    p = pat_t.take(rng.integers(0, pat_t.n, P))
    dob = first_admit - (age0 * YEAR).astype(np.int64)
    dob = np.where(age0 >= 90, first_admit - 300 * YEAR, dob)
    dob -= dob % DAY
    last_ix = first_ix + nadm - 1
    died_hosp = died[last_ix]
    last_age = age[last_ix]
    later = ~died_hosp & (rng.random(P) < np.clip(0.15 + 0.006 * (last_age - 60), 0.02, 0.6))
    dod = np.where(died_hosp, disch[last_ix],
                   np.where(later, disch[last_ix] + (rng.exponential(400, P) * DAY).astype(np.int64), NAT))
    dod = np.where(dod == NAT, NAT, dod - dod % DAY)
    dod = np.where((dod != NAT) & (dod > EPOCH_END), NAT, dod)       # a later death outside the window is simply not recorded
    p.update(SUBJECT_ID=subj, DOB=fmt_time(dob), DOD=fmt_time(dod),
             DOD_HOSP=fmt_time(np.where(died_hosp | (rng.random(P) < 0.5), dod, NAT)),
             DOD_SSN=fmt_time(np.where(rng.random(P) < 0.7, dod, NAT)),
             EXPIRE_FLAG=(dod != NAT).astype(int))
    W.write("PATIENTS", pat_t, p, P)

    # ---------------- ICU stays
    nicu = rng.choice(D.icu_per_adm, A)
    I = int(nicu.sum())
    adm_of = np.repeat(np.arange(A), nicu)
    ifirst = np.r_[0, np.cumsum(nicu)[:-1]]
    k = np.arange(I) - ifirst[adm_of]
    seg = (los_s / np.maximum(nicu, 1))[adm_of]
    i_in = (admit[adm_of] + k * seg + rng.uniform(0, 0.15, I) * seg).astype(np.int64)
    ilos = rng.choice(D.icu_los, I) * np.exp(0.4 * sev[adm_of]) * rng.lognormal(0, 0.25, I) * DAY
    i_out = i_in + np.maximum(np.minimum(ilos, 0.8 * seg), 600).astype(np.int64)
    last_stay = k == nicu[adm_of] - 1
    i_out = np.where(last_stay & died[adm_of] & (rng.random(I) < 0.7), disch[adm_of], i_out)
    i_out = np.minimum(i_out, disch[adm_of])
    i_in = np.minimum(i_in, i_out - 60)
    icu_id = ids["icu"] + np.arange(I)
    ids["icu"] += I
    ic = icu_t.take(rng.integers(0, icu_t.n, I))
    ic.update(SUBJECT_ID=subj[pat_of][adm_of], HADM_ID=hadm[adm_of], ICUSTAY_ID=icu_id,
              INTIME=fmt_time(i_in), OUTTIME=fmt_time(i_out), LOS=np.round((i_out - i_in) / DAY, 4))
    W.write("ICUSTAYS", icu_t, ic, I)
    first_icu = np.where(nicu > 0, icu_id[np.minimum(ifirst, max(I - 1, 0))] if I else 0, -1)

    # ---------------- transfers (admit -> [ward] -> ICU -> ward ... -> discharge)
    if "TRANSFERS" in t:
        nan_o = lambda n: np.full(n, np.nan, dtype=object)
        cu = ic.get("FIRST_CAREUNIT", nan_o(I))
        wd = num(ic.get("FIRST_WARDID", nan_o(I)))
        db = ic.get("DBSOURCE", nan_o(I))
        nxt = np.where(last_stay, disch[adm_of], np.r_[i_in[1:], 0])
        parts = [pd.DataFrame({"a": adm_of, "tin": i_in, "tout": i_out, "unit": cu, "ward": wd,
                               "icu": icu_id.astype(float), "kind": 1})]
        post = nxt - i_out > 60
        parts.append(pd.DataFrame({"a": adm_of[post], "tin": i_out[post], "tout": nxt[post], "unit": np.nan,
                                   "ward": rng.choice(D.ward_ids, int(post.sum())), "icu": np.nan, "kind": 1}))
        pre_in = np.where(nicu > 0, i_in[np.minimum(ifirst, max(I - 1, 0))] if I else disch, disch)
        pre = pre_in - admit > 60
        parts.append(pd.DataFrame({"a": np.flatnonzero(pre), "tin": admit[pre], "tout": pre_in[pre], "unit": np.nan,
                                   "ward": rng.choice(D.ward_ids, int(pre.sum())), "icu": np.nan, "kind": 1}))
        parts.append(pd.DataFrame({"a": np.arange(A), "tin": disch, "tout": NAT, "unit": np.nan,
                                   "ward": np.nan, "icu": np.nan, "kind": 2}))
        tr = pd.concat(parts, ignore_index=True).astype({"unit": object})
        tr = tr.sort_values(["a", "tin", "kind"], kind="stable").reset_index(drop=True)
        g = tr.groupby("a", sort=False)
        firstrow = g.cumcount() == 0
        ai = tr["a"].to_numpy()
        tin, tout = tr["tin"].to_numpy(), tr["tout"].to_numpy()
        db_adm = np.full(A, "metavision", dtype=object)
        if I:
            db_adm[adm_of] = db
        wardcol = lambda s: nullable_int(s.fillna(0).to_numpy(), s.isna().to_numpy())
        cols = {"SUBJECT_ID": subj[pat_of][ai], "HADM_ID": hadm[ai], "ICUSTAY_ID": wardcol(tr["icu"]),
                "DBSOURCE": db_adm[ai],
                "EVENTTYPE": np.where(tr["kind"] == 2, "discharge", np.where(firstrow, "admit", "transfer")),
                "PREV_CAREUNIT": g["unit"].shift().to_numpy(dtype=object),
                "CURR_CAREUNIT": tr["unit"].to_numpy(dtype=object),
                "PREV_WARDID": wardcol(g["ward"].shift()), "CURR_WARDID": wardcol(tr["ward"]),
                "INTIME": fmt_time(tin), "OUTTIME": fmt_time(tout),
                "LOS": np.where(tout == NAT, np.nan, np.round((tout - tin) / 3600, 2))}
        W.write("TRANSFERS", t["TRANSFERS"], cols, len(tr))

    adm_subj = subj[pat_of]

    # ---------------- ICD diagnoses / procedures
    for nm, dname, lo in (("DIAGNOSES_ICD", "D_ICD_DIAGNOSES", 1), ("PROCEDURES_ICD", "D_ICD_PROCEDURES", 0)):
        if nm not in t:
            continue
        T = t[nm]
        cnt = np.clip(np.round(rng.choice(getattr(D, nm + "_n"), A) * np.exp(0.15 * sev)), lo, 39).astype(int)
        rep = np.repeat(np.arange(A), cnt)
        n = len(rep)
        code = T.col["ICD9_CODE"][rng.integers(0, T.n, n)]
        if dname in t and t[dname].has("ICD9_CODE"):  # long tail from the dictionary
            tail = rng.random(n) < 0.08
            code = np.where(tail, t[dname].col["ICD9_CODE"][rng.integers(0, t[dname].n, n)], code)
        df = pd.DataFrame({"a": rep, "c": code}).drop_duplicates()
        ai = df["a"].to_numpy()
        cols = {"SUBJECT_ID": adm_subj[ai], "HADM_ID": hadm[ai],
                "SEQ_NUM": df.groupby("a").cumcount().to_numpy() + 1, "ICD9_CODE": df["c"].to_numpy(dtype=object)}
        W.write(nm, T, cols, len(df))

    # ---------------- lab events
    if "LABEVENTS" in t:
        T = t["LABEVENTS"]
        lam = rng.choice(D.LABEVENTS_rate, A) * los_d * np.exp(0.25 * sev)
        cnt = np.minimum(rng.poisson(lam), 30000)
        w = cnt / max(cnt.mean(), 1e-9)  # keep the overall abnormal share equal to the demo's
        p_abn = sigmoid(0.9 * sev + calibrate(0.9 * sev, w, D.lab_abn_rate))
        for s, e in batches(cnt, args.batch_rows):
            rep = np.repeat(np.arange(s, e), cnt[s:e])
            n = len(rep)
            if n == 0:
                continue
            abn = rng.random(n) < p_abn[rep]
            if len(D.lab_abn) == 0 or len(D.lab_norm) == 0:
                idx = rng.integers(0, T.n, n)
            else:
                idx = np.where(abn, D.lab_abn[rng.integers(0, len(D.lab_abn), n)],
                               D.lab_norm[rng.integers(0, len(D.lab_norm), n)])
            cols = T.take(idx)
            ct = admit[rep] + (rng.random(n) * los_s[rep]).astype(np.int64)
            cols.update(SUBJECT_ID=adm_subj[rep], HADM_ID=hadm[rep], CHARTTIME=fmt_time(ct - ct % 60))
            if hasattr(D, "LABEVENTS_vn"):
                jitter_values(rng, cols, D.LABEVENTS_vn, D.LABEVENTS_int, idx)
            W.write("LABEVENTS", T, cols, n, dup=True, null_cols=("VALUEUOM",))

    # ---------------- prescriptions
    if "PRESCRIPTIONS" in t:
        T = t["PRESCRIPTIONS"]
        cnt = np.minimum(rng.poisson(rng.choice(D.PRESCRIPTIONS_rate, A) * los_d * np.exp(0.2 * sev)), 5000)
        for s, e in batches(cnt, args.batch_rows):
            rep = np.repeat(np.arange(s, e), cnt[s:e])
            n = len(rep)
            if n == 0:
                continue
            cols = T.take(rng.integers(0, T.n, n))
            st = admit[rep] + (rng.random(n) * los_s[rep]).astype(np.int64)
            st -= st % DAY
            dd = disch[rep] - disch[rep] % DAY
            en = np.maximum(np.minimum(st + rng.integers(0, 7, n) * DAY, dd), st)
            no_icu = (first_icu[rep] < 0) | (rng.random(n) < 0.4)
            cols.update(SUBJECT_ID=adm_subj[rep], HADM_ID=hadm[rep], STARTDATE=fmt_time(st), ENDDATE=fmt_time(en),
                        ICUSTAY_ID=nullable_int(first_icu[rep], no_icu))
            W.write("PRESCRIPTIONS", T, cols, n, dup=True)

    # ---------------- chart events (optional, the high-volume table)
    if "CHARTEVENTS" in t and I:
        T = t["CHARTEVENTS"]
        cnt = np.minimum(rng.poisson(rng.choice(D.chart_rate, I) * (i_out - i_in) / DAY), 200000)
        for s, e in batches(cnt, args.batch_rows):
            rep = np.repeat(np.arange(s, e), cnt[s:e])
            n = len(rep)
            if n == 0:
                continue
            idx = rng.integers(0, T.n, n)
            cols = T.take(idx)
            ct = i_in[rep] + (rng.random(n) * (i_out - i_in)[rep]).astype(np.int64)
            ct -= ct % 60
            cols.update(SUBJECT_ID=adm_subj[adm_of][rep], HADM_ID=hadm[adm_of][rep], ICUSTAY_ID=icu_id[rep],
                        CHARTTIME=fmt_time(ct), STORETIME=fmt_time(ct + rng.integers(1, 120, n) * 60))
            if hasattr(D, "CHARTEVENTS_vn"):
                jitter_values(rng, cols, D.CHARTEVENTS_vn, D.CHARTEVENTS_int, idx)
            W.write("CHARTEVENTS", T, cols, n, dup=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--demo", required=True, help="folder with the MIMIC-III demo CSVs")
    ap.add_argument("--out", required=True, help="output folder (created; existing CSVs are overwritten)")
    ap.add_argument("--patients", type=int, default=46520, help="patients to generate (real MIMIC-III: 46,520)")
    ap.add_argument("--mortality", type=float, default=0.11, help="in-hospital death rate per admission")
    ap.add_argument("--with-chartevents", action="store_true", help="also generate CHARTEVENTS (very large)")
    ap.add_argument("--dirty", type=float, default=0.005, help="share of duplicate rows / blanked values (0 = clean)")
    ap.add_argument("--chunk", type=int, default=1000, help="patients per chunk (memory control)")
    ap.add_argument("--batch-rows", type=int, default=1_000_000, help="max event rows held in memory")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--start", default="2000-01-01", help="earliest date any record may have (inclusive)")
    ap.add_argument("--end", default="2016-12-31", help="latest date any record may have (inclusive)")
    args = ap.parse_args()
    global EPOCH_START, EPOCH_END
    # two days of margin at each end so ED registration times (before admission) and date-only prescriptions stay inside
    EPOCH_START = int(np.datetime64(args.start, "s").astype(np.int64)) + 2 * DAY
    EPOCH_END = int(np.datetime64(args.end, "s").astype(np.int64)) + DAY - 2 * DAY

    demo, out = Path(args.demo), Path(args.out)
    if not demo.is_dir():
        sys.exit(f"ERROR: demo folder not found: {demo}")
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    print("Reading demo tables ...")
    D = Demo(demo, args.with_chartevents)
    W = Writer(out, args.dirty, rng)
    big = args.patients > 60000
    ids = {"subject": 1, "hadm": 10_000_000 if big else 100_000, "icu": 50_000_000 if big else 200_000}

    t0, done = time.time(), 0
    while done < args.patients:
        P = min(args.chunk, args.patients - done)
        generate_chunk(rng, D, W, P, ids, args)
        done += P
        el = time.time() - t0
        print(f"  {done:>9,}/{args.patients:,} patients  {el:6.0f}s elapsed  "
              f"~{el / done * (args.patients - done):6.0f}s left", flush=True)

    copied = []
    for p in sorted(demo.rglob("*")):  # dictionaries are reference data: copy as-is
        if p.is_file() and (p.name.upper().startswith("D_") or p.name.upper().startswith("CAREGIVERS")):
            shutil.copy(p, out / p.name)
            copied.append(p.name)
    size = sum(f.stat().st_size for f in out.glob("*.csv"))
    manifest = {"synthetic": True, "note": "Synthetic data in the MIMIC-III schema. Not real patients.",
                "patients": args.patients, "seed": args.seed, "target_mortality": args.mortality,
                "rows_written": W.files, "dictionaries_copied": copied, "total_bytes": size}
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=2))
    print(f"\nDone in {time.time() - t0:.0f}s - {size / 1e9:.2f} GB in {out}")
    for k, v in W.files.items():
        print(f"  {k:<16} {v:>14,} rows")


if __name__ == "__main__":
    main()

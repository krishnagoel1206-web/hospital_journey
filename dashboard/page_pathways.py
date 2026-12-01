"""Explore Disease Pathways: a node-based flow of how admissions with one disease move through the hospital.

Every node is a stage reached by some of the admissions; arrows show how many continued to the next stage.  All counts are
taken from the cohort.  Hover a node for a short summary, click it (or pick it in the selector) for details.
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import engine
import groupstay
import labrefs
import loaders
from src.clinical_maps import DISEASE_LABS, LABS
from ui import COLORS, dname, data_basis, fmt_days, fmt_pct, insight, kpi_cards, section, short, style_fig

COLS = [("Admission", None), ("Admission route", "PATH_ADMISSION"), ("Key laboratory results", "PATH_LABS"),
        ("Treatment", "PATH_TREATMENT"), ("Level of care", "PATH_CARE"), ("Discharge outcome", "OUTCOME")]
ROOT_LABEL = "Hospital admission"
NODE_COLOR = {"Key labs normal": COLORS["green"], "Key labs abnormal": COLORS["amber"], "Key labs not tested": COLORS["slate"],
              "Ward only": COLORS["blue"], "ICU within 24 h": COLORS["red"], "ICU after 24 h": "#D98B80",
              "Surgical procedure": COLORS["violet"], "Medical management": COLORS["teal"],
              "Died in hospital": COLORS["red"], "Discharged home": COLORS["green"], "Discharged to facility / other": COLORS["blue"],
              ROOT_LABEL: COLORS["bronze"]}
NODE_W, NODE_H = 0.86, 0.74
SHORT_LABEL = {"Discharged to facility / other": "To facility / other", "Discharged home": "Discharged home", "Key labs not tested": "Labs not tested"}


def _lc(text):
    return text.lower().replace("icu", "ICU")


def _rgba(h, a):
    h = h.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{a})"


# ----------------------------------------------------------------------------- flow construction
def _metrics(g: pd.DataFrame, total: int) -> dict:
    icu = g[g.HAS_ICU == 1]
    return {"n": len(g), "share": len(g) / total, "los": float(g.HOSP_LOS_DAYS.median()), "los_mean": float(g.HOSP_LOS_DAYS.mean()),
            "icu_rate": float(g.HAS_ICU.mean()), "mort": float(g.DIED.mean()), "deaths": int(g.DIED.sum()),
            "first_lab_h": float(g.FIRST_LAB_HOURS.median()) if g.FIRST_LAB_HOURS.notna().any() else np.nan,
            "to_icu_h": float(icu.HOURS_TO_ICU.median()) if len(icu) else np.nan,
            "icu_los": float(icu.ICU_LOS_DAYS.median()) if len(icu) else np.nan}


def build_flow(sub: pd.DataFrame):
    total = len(sub)
    nodes = {(0, ROOT_LABEL): _metrics(sub, total)}
    for c in range(1, len(COLS)):
        for label, g in sub.groupby(COLS[c][1], observed=True):
            nodes[(c, label)] = _metrics(g, total)
    edges = {((0, ROOT_LABEL), (1, l)): m["n"] for (c, l), m in nodes.items() if c == 1}
    for c in range(1, len(COLS) - 1):
        for (a, b), g in sub.groupby([COLS[c][1], COLS[c + 1][1]], observed=True):
            edges[((c, a), (c + 1, b))] = len(g)
    return nodes, edges


def _layout(nodes, vertical=False):
    pos = {}
    for c in range(len(COLS)):
        keys = sorted([k for k in nodes if k[0] == c], key=lambda k: -nodes[k]["n"])
        for i, k in enumerate(keys):
            if vertical:
                pos[k] = ((i - (len(keys) - 1) / 2) * 1.22, -c * 1.12)
            else:
                pos[k] = (float(c), ((len(keys) - 1) / 2 - i) * 1.18)
    return pos


def _next_steps(key, edges, nodes, k=2):
    out = sorted([(b, v) for (a, b), v in edges.items() if a == key], key=lambda t: -t[1])[:k]
    return [(b[1], v / nodes[key]["n"]) for b, v in out]


def _node_line(c, m):
    if c == 2 and not np.isnan(m["first_lab_h"]):
        return f"first lab ~{max(m['first_lab_h'], 0):.0f} h"
    if c == 4 and not np.isnan(m["to_icu_h"]):
        return f"ICU at ~{m['to_icu_h']:.0f} h"
    return f"typical stay {m['los']:.1f} d"


def flow_figure(nodes, edges, vertical=False):
    pos = _layout(nodes, vertical)
    total = nodes[(0, ROOT_LABEL)]["n"]
    keys = list(nodes)
    rows = max(sum(1 for k in nodes if k[0] == c) for c in range(len(COLS)))
    w, h = (0.98, 0.66) if vertical else (NODE_W, NODE_H)
    fig = go.Figure()
    for (a, b), v in edges.items():                       # arrows first so the boxes sit on top
        share = v / total
        if share < 0.012:
            continue
        (x0, y0), (x1, y1) = pos[a], pos[b]
        if vertical:
            sx, sy, ex, ey = x0, y0 - h / 2 - 0.01, x1, y1 + h / 2 + 0.01
        else:
            sx, sy, ex, ey = x0 + w / 2 + 0.01, y0, x1 - w / 2 - 0.01, y1
        fig.add_annotation(x=ex, y=ey, ax=sx, ay=sy, xref="x", yref="y", axref="x", ayref="y", showarrow=True, arrowhead=2, arrowsize=1.1,
                           arrowwidth=1 + 6 * share, arrowcolor=_rgba(COLORS["bronze"], 0.5))
        if share >= 0.06:
            fig.add_annotation(x=(sx + ex) / 2 + (0.05 if vertical else 0.02), y=(sy + ey) / 2 + (0 if vertical else 0.07), text=f"{share:.0%}", showarrow=False,
                               font=dict(size=10, color=COLORS["bronze_dark"]), bgcolor="rgba(255,252,247,.85)")
    for k in keys:
        x, y = pos[k]
        color = NODE_COLOR.get(k[1], COLORS["teal"])
        m = nodes[k]
        fig.add_shape(type="rect", x0=x - w / 2, x1=x + w / 2, y0=y - h / 2, y1=y + h / 2, xref="x", yref="y",
                      fillcolor=_rgba(color, 0.14), line=dict(color=color, width=1.5), layer="above")
        fig.add_annotation(x=x, y=y, xref="x", yref="y", showarrow=False, align="center", font=dict(size=10 if vertical else 11, color=COLORS["ink"]),
                           text=f"<b>{SHORT_LABEL.get(k[1], k[1])}</b><br>{m['n']:,} · {m['share']:.0%}<br><span style='font-size:9px;color:#7B6F63'>{_node_line(k[0], m)}</span>")
    hover = []
    for k in keys:
        m = nodes[k]
        nxt = ", ".join(f"{n} {p:.0%}" for n, p in _next_steps(k, edges, nodes)) or "end of the journey"
        hover.append(f"<b>{k[1]}</b><br>{m['n']:,} admissions ({m['share']:.0%})<br>Average stay {m['los_mean']:.1f} days<br>Next: {nxt}")
    fig.add_trace(go.Scatter(x=[pos[k][0] for k in keys], y=[pos[k][1] for k in keys], mode="markers",
                             marker=dict(symbol="square", size=60 if vertical else 84, color="rgba(0,0,0,0.001)"), hovertext=hover, hoverinfo="text", showlegend=False))
    if vertical:
        for c, (title, _) in enumerate(COLS):
            fig.add_annotation(x=-2.05, y=-c * 1.12 + 0.46, text=title.upper(), showarrow=False, xanchor="left", font=dict(size=9, color=COLORS["muted"]), xref="x", yref="y")
        fig.update_xaxes(visible=False, range=[-2.1, 2.1], fixedrange=True)
        fig.update_yaxes(visible=False, range=[-(len(COLS) - 1) * 1.12 - 0.55, 0.85], fixedrange=True)
        fig.update_layout(dragmode=False)
        return style_fig(fig, int(len(COLS) * 118 + 40), legend=False), keys
    ytop = (rows - 1) / 2 * 1.18 + NODE_H / 2 + 0.55
    for c, (title, _) in enumerate(COLS):
        fig.add_annotation(x=c, y=ytop, text=title.upper(), showarrow=False, font=dict(size=10, color=COLORS["muted"]), xref="x", yref="y")
    fig.update_xaxes(visible=False, range=[-0.6, len(COLS) - 0.4], fixedrange=True)
    fig.update_yaxes(visible=False, range=[-ytop + 0.45, ytop + 0.25], fixedrange=True)
    fig.update_layout(dragmode=False)
    return style_fig(fig, int(150 * rows + 120), legend=False), keys


# ----------------------------------------------------------------------------- node detail
def _node_detail(key, nodes, edges, sub, D, P):
    c, label = key
    m = nodes[key]
    mask = np.ones(len(sub), bool) if c == 0 else (sub[COLS[c][1]] == label).to_numpy()
    g = sub[mask]
    with st.container(border=True):
        st.markdown(f"#### {label}")
        st.caption(f"Stage: {COLS[c][0]}")
        a = st.columns(5)
        a[0].metric("Admissions reaching it", f"{m['n']:,}", f"{m['share']:.0%} of all", delta_color="off")
        a[1].metric("Median stay", fmt_days(m["los"]), f"average {m['los_mean']:.1f} days", delta_color="off")
        a[2].metric("ICU stay (ICU patients)", fmt_days(m["icu_los"]) if not np.isnan(m["icu_los"]) else "none", f"{m['icu_rate']:.0%} had ICU care", delta_color="off")
        a[3].metric("In-hospital deaths", fmt_pct(m["mort"]), f"{m['deaths']:,} of {m['n']:,}", delta_color="off")
        a[4].metric("Time to first lab", f"{max(m['first_lab_h'], 0):.0f} h" if not np.isnan(m["first_lab_h"]) else "n/a", "median", delta_color="off")
        nxt = _next_steps(key, edges, nodes, k=4)
        b1, b2, b3 = st.columns(3)
        b1.markdown("**What happens next**")
        b1.markdown("\n".join(f"- {n} · {p:.0%}" for n, p in nxt) or "- This is the end of the journey.")
        h = g.HADM_ID
        meds = D[D.HADM_ID.isin(h)].groupby("DRUG").HADM_ID.nunique().sort_values(ascending=False).head(4)
        procs = P[P.HADM_ID.isin(h)].groupby("PROC_TITLE").HADM_ID.nunique().sort_values(ascending=False).head(4)
        b2.markdown("**Common medications**")
        b2.markdown("\n".join(f"- {k} · {v / len(g):.0%}" for k, v in meds.items()) or "- none recorded")
        b3.markdown("**Common procedures**")
        b3.markdown("\n".join(f"- {k} · {v / len(g):.0%}" for k, v in procs.items()) or "- none recorded")


# ----------------------------------------------------------------------------- interpretation
def understanding(nodes, sub, pt, disease):
    total = len(sub)
    top = pt.iloc[0]
    pts = [f"The most common route is <b>{top.PATHWAY}</b>, followed by {top.SHARE:.0%} of the {total:,} admissions with {dname(disease)}."]
    dom = []
    for c in range(1, 5):
        ks = sorted([k for k in nodes if k[0] == c], key=lambda k: -nodes[k]["n"])
        if ks:
            dom.append(f"{nodes[ks[0]]['share']:.0%} {_lc(ks[0][1])}")
    pts.append("Most patients pass through the same stages: " + ", ".join(dom) + ".")
    branch = []
    for c, name in ((2, "laboratory results"), (3, "treatment"), (4, "level of care")):
        ks = [k for k in nodes if k[0] == c and nodes[k]["n"] >= 0.05 * total]
        if len(ks) > 1:
            branch.append(f"{name} ({' / '.join(_lc(k[1]) for k in sorted(ks, key=lambda k: -nodes[k]['n']))})")
    if branch:
        pts.append("The pathway branches at " + "; ".join(branch) + ".")
    cand = [(k, v) for k, v in nodes.items() if 2 <= k[0] <= 4 and v["n"] >= 30]
    if len(cand) >= 2:
        hi = max(cand, key=lambda kv: kv[1]["los"])
        lo = min(cand, key=lambda kv: kv[1]["los"])
        if hi[1]["los"] - lo[1]["los"] >= 0.5:
            pts.append(f"Longer stays are associated with <b>{_lc(hi[0][1])}</b> (median {hi[1]['los']:.1f} days, {hi[1]['n']:,} admissions) "
                       f"than with <b>{_lc(lo[0][1])}</b> ({lo[1]['los']:.1f} days, {lo[1]['n']:,} admissions).")
        mh = max(cand, key=lambda kv: kv[1]["mort"])
        ml = min(cand, key=lambda kv: kv[1]["mort"])
        if mh[1]["mort"] - ml[1]["mort"] >= 0.01:
            pts.append(f"Observed in-hospital mortality was highest among admissions with <b>{_lc(mh[0][1])}</b> ({mh[1]['mort']:.1%}, n={mh[1]['n']:,}) "
                       f"and lowest with <b>{_lc(ml[0][1])}</b> ({ml[1]['mort']:.1%}, n={ml[1]['n']:,}).")
    return pts


# ----------------------------------------------------------------------------- disease-specific labs
def _lab_table(sub, disease, L24):
    l = L24[L24.HADM_ID.isin(sub.HADM_ID)].merge(sub[["HADM_ID", "MALE", "AGE", "DIED", "HOSP_LOS_DAYS"]], on="HADM_ID")
    rows, detail = [], {}
    for i in DISEASE_LABS[disease]:
        t = l[(l.ITEMID == i) & l.FIRST_VALUE.notna()].reset_index(drop=True)
        if len(t) < 20:
            continue
        sex = pd.Series(np.where(t.MALE == 1, "M", "F"))
        cls = labrefs.classify_values(i, t.FIRST_VALUE, sex, t.AGE)
        out = cls.STATUS == "Abnormal"
        flags, thr = labrefs.threshold_flags(disease, i, t.FIRST_VALUE, t.AGE)
        name, unit, _ = labrefs.TESTS[i]
        has_ref = labrefs.REFERENCE_RANGES.get(i) is not None
        share_out = float(out.mean())
        if not has_ref:
            status = "No range available"
        else:
            hi_share, lo_share = float((cls.DIRECTION == "high").mean()), float((cls.DIRECTION == "low").mean())
            status = ("Mostly abnormal (" + ("high" if hi_share >= lo_share else "low") + ")") if share_out >= 0.5 else "Mostly within range"
        if thr is None:
            thr_text = "None applied · usual range used"
        elif "unavailable" in thr:
            thr_text = "Not available · " + thr["unavailable"].split(".")[0]
        else:
            thr_text = f"{thr['label']} ({thr['source']})"
        rows.append({"Laboratory test": name, "Typical value": f"{float(t.FIRST_VALUE.median()):.3g} {unit}".strip(), "Usual adult range": labrefs.range_text(i),
                     "Outside usual range": share_out if has_ref else np.nan, "Typical result": status, "Disease-specific threshold": thr_text, "_item": i})
        detail[i] = dict(t=t.assign(OUT=out.to_numpy(), DIR=cls.DIRECTION.to_numpy(), FLAG=(flags.to_numpy() if flags is not None else np.nan)), thr=thr)
    return pd.DataFrame(rows), detail


def lab_section(sub, disease, L24):
    section(f"Which laboratory tests matter for {dname(disease)}, and what counts as abnormal?",
            "Typical first-24-hour results among these admissions, set against the usual adult reference range and, where one exists, the disease-specific clinical threshold.")
    table, detail = _lab_table(sub, disease, L24)
    if table.empty:
        st.info("Too few results for this disease's tests to summarise.")
        return
    st.dataframe(table.drop(columns="_item"), hide_index=True, width="stretch", column_config={
        "Outside usual range": st.column_config.NumberColumn(format="percent", help="Share of admissions whose first result in the first 24 h was outside the usual adult range (sex- and age-specific where the range depends on them)."),
        "Disease-specific threshold": st.column_config.TextColumn(width="large"), "Usual adult range": st.column_config.TextColumn(width="small"),
        "Typical result": st.column_config.TextColumn(width="small")})
    st.caption("Usual ranges are standard adult reference values (laboratories differ slightly). A disease-specific threshold is a published clinical criterion and is not the same as the usual range. "
               "Where no reliable absolute value exists, none is shown.")
    pick = st.selectbox("Explain a test", list(table["Laboratory test"]), key="pw_lab_pick")
    i = int(table[table["Laboratory test"] == pick]._item.iloc[0])
    d = detail[i]
    t = d["t"]
    name, unit, measures = labrefs.TESTS[i]
    with st.container(border=True):
        st.markdown(f"**{name}** measures {measures}.")
        st.markdown(f"**Why it is done in {dname(disease)}:** {LABS[i][1]}")
        if labrefs.REFERENCE_RANGES.get(i):
            hi, lo = (t.DIR == "high").mean(), (t.DIR == "low").mean()
            st.markdown(f"**Direction:** among {len(t):,} admissions with a result, {hi:.0%} were above and {lo:.0%} below the usual range ({labrefs.range_text(i)}).")
            a, b = t[~t.OUT], t[t.OUT]
            if len(a) >= 10 and len(b) >= 10:
                st.markdown(f"**Outcomes observed:** admissions with a result outside the range had in-hospital mortality of **{b.DIED.mean():.1%}** (n={len(b):,}) versus **{a.DIED.mean():.1%}** (n={len(a):,}) "
                            f"inside it, and a median stay of {b.HOSP_LOS_DAYS.median():.1f} versus {a.HOSP_LOS_DAYS.median():.1f} days.")
        else:
            st.markdown("**Usual range:** " + labrefs.REFERENCE_UNAVAILABLE.get(i, "not available."))
        thr = d["thr"]
        if thr is not None and "unavailable" in thr:
            st.markdown("**Disease-specific threshold:** not available. " + thr["unavailable"])
        elif thr is not None:
            fl = t.FLAG.astype(bool)
            f, nf = t[fl], t[~fl]
            line = f"**Disease-specific threshold:** {thr['label']} ({thr['source']}). {len(f) / len(t):.0%} of admissions met it."
            if len(f) >= 10 and len(nf) >= 10:
                line += f" Mortality was {f.DIED.mean():.1%} (n={len(f):,}) when met and {nf.DIED.mean():.1%} (n={len(nf):,}) when not."
            st.markdown(line)
        else:
            st.markdown("**Disease-specific threshold:** none applied; the usual adult range is used.")


# ----------------------------------------------------------------------------- comparison
def _prevalence_diff(table, key, hadm_a, hadm_b, k=6):
    na, nb = max(len(hadm_a), 1), max(len(hadm_b), 1)
    a = table[table.HADM_ID.isin(hadm_a)].groupby(key).HADM_ID.nunique() / na
    b = table[table.HADM_ID.isin(hadm_b)].groupby(key).HADM_ID.nunique() / nb
    t = pd.concat([a.rename("A"), b.rename("B")], axis=1).fillna(0)
    t["DIFF"] = t.B - t.A
    t = t[(t.A + t.B) >= 0.05]
    return t.reindex(t.DIFF.abs().sort_values(ascending=False).index).head(k)


def _comparison(sub, D, P):
    section("How do patient groups with this disease compare?",
            "Split the admissions by one characteristic and compare how long each group stayed in hospital.")
    key = st.radio("Compare by", list(engine.COMPARISONS), horizontal=True, key="pw_compare")
    col, labels = engine.COMPARISONS[key]
    d = sub[sub.LAB24_STATUS != "no labs"] if col == "LAB24_STATUS" else sub
    groups = {lab: d[d[col] == v] for v, lab in labels.items()}
    groupstay.render(groups, f"pw_{key}", f"Does hospital stay differ by {key.lower()}?", colors=[COLORS["green"], COLORS["amber"]])
    t = engine.compare(d, key)
    t = t[t.n > 0]
    if len(t) >= 2:
        a, b = t.iloc[0], t.iloc[1]
        insight("What this shows", [
            f"Admissions with <b>{a.GROUP.lower()}</b> stayed a median of {a.los_median:.1f} days (n={int(a.n):,}) compared with {b.los_median:.1f} days for <b>{b.GROUP.lower()}</b> (n={int(b.n):,}).",
            f"Observed in-hospital mortality was {a.mortality:.1%} versus {b.mortality:.1%}"
            + ("" if a.icu_rate >= 0.97 and b.icu_rate >= 0.97 else f", and ICU care was recorded for {a.icu_rate:.0%} versus {b.icu_rate:.0%}") + "."])
    ha = d[d[col] == list(labels)[0]].HADM_ID
    hb = d[d[col] == list(labels)[1]].HADM_ID
    with st.expander("Which medications and procedures differ between these groups?"):
        cc = st.columns(2)
        names = [lab[:28] for lab in labels.values()]
        for c, (title, table, k) in zip(cc, (("Medications", D, "DRUG"), ("Procedures", P, "PROC_TITLE"))):
            diff = _prevalence_diff(table, k, ha, hb)
            c.markdown(f"**{title}** (share of admissions in each group)")
            if diff.empty:
                c.caption("No clear differences.")
            else:
                c.dataframe(diff.reset_index().rename(columns={k: title[:-1], "A": names[0], "B": names[1], "DIFF": "Difference"}), hide_index=True, width="stretch",
                            column_config={names[0]: st.column_config.NumberColumn(format="percent"), names[1]: st.column_config.NumberColumn(format="percent"),
                                           "Difference": st.column_config.NumberColumn(format="percent")})


def _care_unit_chart(sub, PQ):
    cu = loaders.care_units(str(PQ))
    d = sub[["HADM_ID", "DIED", "HOSP_LOS_DAYS"]].merge(cu, on="HADM_ID", how="left")
    g = d.groupby("CARE_UNIT_PATH_RAW").agg(N=("HADM_ID", "size"), MORT=("DIED", "mean"), LOS=("HOSP_LOS_DAYS", "median")).sort_values("N", ascending=False).head(10).reset_index()
    g["SHORT"] = g.CARE_UNIT_PATH_RAW.fillna("WARD").map(lambda s: short(s.replace(" > ", " › "), 30))
    fig = go.Figure(go.Bar(x=g.N, y=g.SHORT, orientation="h", marker_color=COLORS["blue"],
                           customdata=np.stack([g.CARE_UNIT_PATH_RAW.fillna("WARD"), g.MORT, g.LOS], axis=-1),
                           hovertemplate="<b>%{customdata[0]}</b><br>%{x:,} admissions · mortality %{customdata[1]:.1%}<extra></extra>"))
    fig.update_yaxes(autorange="reversed", title=None)
    fig.update_xaxes(title="Admissions")
    fig.update_layout(title="Which units do patients with this disease pass through?")
    return style_fig(fig, max(260, 34 * len(g) + 90), legend=False)


# ----------------------------------------------------------------------------- page
def render(PQ, OUT, run, generated):
    loaders.require_simulator(PQ)
    df = loaders.cohort(str(PQ))
    minimum = engine.MIN_GROUP_ADMISSIONS if len(df) > 2000 else 8
    diseases = engine.available_diseases(df, minimum)
    counts = engine.disease_counts(df)
    c1, c2 = st.columns([2.4, 1])
    disease = c1.selectbox("Choose a disease", diseases, format_func=lambda g: f"{g}  ·  {int(counts[g]):,} admissions", key="pw_disease",
                           help="A disease is a group of ICD-9 diagnosis codes; an admission counts when any of them is recorded.")
    with c2:
        st.write("")
        data_basis(OUT, run, generated)
    sub = engine.disease_frame(df, disease)
    s, base = engine.summarise(sub), engine.summarise(df)
    kpi_cards([
        ("Admissions", f"{s['n']:,}", f"{s['patients']:,} patients"),
        ("Typical hospital stay", fmt_days(s["los_median"]), f"whole cohort {base['los_median']:.1f} days", "blue"),
        ("Typical ICU stay", fmt_days(s["icu_los_median"]), f"{s['icu_rate']:.0%} had ICU care", "amber"),
        ("In-hospital mortality", fmt_pct(s["mortality"]), f"{s['deaths']:,} of {s['n']:,}", "red"),
    ])
    D, P = loaders.drugs(str(PQ)), loaders.procedures(str(PQ))
    nodes, edges = build_flow(sub)

    section(f"What route do patients with {dname(disease)} take through the hospital?",
            "Each box is a stage with the number and share of admissions that reached it. Arrows show where patients went next; thicker arrows mean more patients.")
    vertical = st.radio("Diagram layout", ["Left to right", "Top to bottom"], horizontal=True, key="pw_orient",
                        help="Use top to bottom on narrow screens such as tablets and phones.") == "Top to bottom"
    fig, keys = flow_figure(nodes, edges, vertical)
    ev = st.plotly_chart(fig, width="stretch", on_select="rerun", selection_mode="points", key="pw_flow", config={"displayModeBar": False})
    selected = None
    pts = (ev.selection.get("points") if ev and ev.selection else None) or []
    if pts:
        idx = pts[0].get("point_index", pts[0].get("point_number"))
        if idx is not None and 0 <= idx < len(keys):
            selected = keys[idx]
    st.caption("Hover a box for a short summary. Click it, or choose a stage below, to see details.")
    names = {f"{COLS[c][0]} · {l}": (c, l) for (c, l) in nodes}
    choice = st.selectbox("Inspect a stage", ["—"] + list(names), key="pw_stage")
    if selected is None and choice != "—":
        selected = names[choice]
    if selected is not None:
        _node_detail(selected, nodes, edges, sub, D, P)

    pt = engine.pathway_table(sub)
    section("Understanding this pathway")
    insight("In plain language", understanding(nodes, sub, pt, disease))
    with st.expander(f"See the {min(len(pt), 10)} most common complete routes"):
        tbl = pt.head(10)[["RANK", "PATHWAY", "ADMISSIONS", "SHARE", "MEDIAN_HOSP_LOS", "MORTALITY"]].rename(columns={
            "RANK": "Rank", "PATHWAY": "Route", "ADMISSIONS": "Admissions", "SHARE": "Share", "MEDIAN_HOSP_LOS": "Median stay (days)", "MORTALITY": "Mortality"})
        st.dataframe(tbl, hide_index=True, width="stretch", column_config={
            "Share": st.column_config.NumberColumn(format="percent"), "Mortality": st.column_config.NumberColumn(format="percent"),
            "Median stay (days)": st.column_config.NumberColumn(format="%.1f"), "Route": st.column_config.TextColumn(width="large")})

    lab_section(sub, disease, loaders.lab24(str(PQ)))
    _comparison(sub, D, P)
    with st.expander("Which care units did these patients pass through?"):
        st.plotly_chart(_care_unit_chart(sub, PQ), width="stretch")
        st.caption("WARD = general ward; other codes are intensive-care types (MICU medical, SICU surgical, CCU coronary, CSRU cardiac surgery, TSICU trauma). Hover a bar for the full path.")

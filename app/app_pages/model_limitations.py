"""Model & limitations (UAT C-42 to C-54): a header with a one-sentence summary and the 5-step pipeline, then five
tabs. Each fact is shown in one place and every number names its source.

- Header (C-42): blue summary box with a "?" on LightGBM (texts.TERM_HELP["lightgbm"]); the step captions are in
  static/images/model_pipeline.svg (UT-76 checks them against the data).
- Overview: three key findings (ui/findings.py, C-44: led by LightGBM, the app's model; the pre-registered nested
  headline in a dashed box marked "not the app's model") and the model card in five boxes (C-45). The "How to read
  the results" box is gone (C-43).
- Validation: "Did calibration help? One row per well group" (charts.calibration_dots, C-46), "Exact numbers and
  statistics" (the two tests side by side and the model comparison, C-50); the F-4 card with B · Rolling and the
  trailing mean under "Added later" (C-47) and "How F-4 was tested"; the reliability flag card (inside green,
  outside striped orange, C-48) and "How the flag is defined". The R² / rolling expander is gone (C-49).
- Inputs: one table sorted by importance (C-51), exact values in "Exact values for reviewers".
- Limitations (C-52): Model, Data, Use, three cards each, a coloured "→" action where it matters and a "More"
  button with the extra numbers (the R² explanation and its PDF; the chronological-safety text, C-17).
- Technical: the reproducibility card (C-53) and the glossary as an app → thesis mapping table, no numbers (C-54).

Where the numbers come from (none is typed in this file):
- validation, F-4 and contributions: app/static/validation_snapshot.json (pkg.snapshot, MD5-checked at startup);
  the headline nested result, the R² and the rolling numbers through ui/findings.numbers (snapshot,
  results_v3/modelling/rolling/rolling_summary.json, nested_full.csv)
- model card and freeze date: results_v3/package/adaptation_config.json (pkg.config, "frozen_on"); the rolling window
  and its grid: rolling_config.json (pkg.rolling)
- ranges: training_ranges_v3.json (pkg.ranges), app_features_v3.json (valid ranges), medians from the model's
  fitted imputer (pkg.medians)."""
import html
import itertools

import pandas as pd
import streamlit as st

from core import charts, features, loading, texts, validation
from ui import common, findings, home_style, model_style as ms, page_art, predict_style as ps

pkg = common.package()
NBH = texts.NBH
snap = pkg.snapshot
f4 = snap["f4"]
lgb = snap["lightgbm"]
lgb_m, lgb_h = lgb["macro"], lgb["calibration_helped"]
n_fam = lgb_h["of"]
ins, out = f4["inside"], f4["outside"]
cfg, hp = pkg.config, pkg.config["hyperparameters"]
f2 = common.f2
K = pkg.K
N = findings.numbers(snap)  # the result numbers (snapshot + rolling summary + nested R²)
R2, ROLL, W_ROLL = N["r2"], N["roll"], pkg.rolling["window_m"]
F4R = N["roll_f4"]  # F-4 rolling / trailing mean (rolling_summary.json "f4"), always together
HEAD, HEAD_P, HEAD_H = N["headline"], N["headline_p"], N["headline_helped"]
sg = lambda v: findings.signed(v) if v is not None else "–"  # noqa: E731 - signed R2
R2_PDF = findings.R2_PDF
esc = html.escape
sig = lambda p: "not significant" if p >= 0.05 else "significant"  # noqa: E731
RANK = sorted(snap["contributions"]["mean_abs"].items(), key=lambda kv: -kv[1])  # inputs by importance


def implied_ranges(g5):
    """The valid range IMPLIED for each derived input by the valid
    ranges of its source inputs (app_features_v3.json through validation.valid_ranges), with the app's own formula
    (features.engineer: WOB × RPM, 2π × RPM × torque / 60, SPP × flow / 60000) at every corner of those ranges."""
    src = ("wob", "rpm", "torque", "flow", "spp")
    eng = features.engineer(pd.DataFrame(list(itertools.product(*(g5[c] for c in src))), columns=list(src)))
    return {f: (float(eng[f].min()), float(eng[f].max())) for f in features.ENGINEERED}


def implied_bar(f, lo, hi):
    """The range bar of a derived input, drawn like common.range_bar(labels=False) (same classes, so the same sizes)
    on the implied range lo-hi, in grey (a calculated input); no value is checked."""
    r, span = pkg.ranges[f], (hi - lo) or 1.0

    def pos(v):
        return max(0.0, min(1.0, (v - lo) / span)) * 100

    t1, t2, m = pos(r["p1"]), pos(r["p99"]), pos(pkg.medians[f])
    a, b = texts.range_bounds(f, lo, hi)
    u = texts.FEATURE_UNITS.get(f, "")
    label = (f"{texts.feature_label(f)}: implied valid range {a} – {b} {u}, typical "
             f"{common.typical_text(f, pkg.ranges, unit=False)} {u}. Typical value (median) "
             f"{common.rnum(pkg.medians[f], f)} {u}.")
    return (f'<div class="rop-rbar" role="img" aria-label="{esc(label)}"><span class="rop-rbar-track"></span>'
            f'<span class="rop-rbar-typ" style="left:{t1:.1f}%;width:{max(t2 - t1, 1.0):.1f}%;'
            f'background:{charts.input_tint(f)}"></span><span class="rop-rbar-med" style="left:{m:.1f}%;'
            f'background:{charts.why_color(f)}"></span></div>')


@st.cache_data(show_spinner=False)
def r2_pdf():
    """The per-well R2 investigation (docs/analysis/model_validity_investigation.pdf), for the download button;
    None when the file is not there."""
    p = loading.PROJECT_DIR / R2_PDF
    return p.read_bytes() if p.exists() else None


def hbars(rows, vmax):
    """HTML bars on one shared scale: rows = [(label, value, CSS background)]; the value at the right."""
    return '<div class="ml-hb">' + "".join(
        f'<span class="l">{lab}</span><span class="trk"><span class="bar" style="width:{100 * v / vmax:.1f}%;'
        f'background:{bg}"></span></span><span class="v">{f2(v)}</span>' for lab, v, bg in rows) + "</div>"


def box(title, body, cls=""):
    return f'<div class="ml-box {cls}"><p class="ml-k">{title}</p>{body}</div>'


def chips(items, cls=""):
    return f'<div class="ml-chips {cls}">' + "".join(f'<span class="ml-chip">{c}</span>' for c in items) + "</div>"


st.html(ps.CSS)          # Predict well: hero, cards
st.html(home_style.CSS)  # Home: key-finding cards
st.html(ms.CSS)
st.html(page_art.CSS)  # the page illustration in the header

# ------------------------------------------------------------------ header (C-42)
with st.container(key="pw_hero"):  # header card: text, summary, then the 5-step pipeline across the card
    with st.container(key="pa_text"):
        st.title("Model & limitations")
        st.markdown('<p class="pw-lead">What the model is, how it was tested, and where it is less reliable.</p>',
                    unsafe_allow_html=True)
        q = esc(texts.TERM_HELP["lightgbm"])
        st.markdown(
            f'<p class="ml-summary"><b>{texts.MODEL_NAME}</b> <span class="ml-q" tabindex="0" role="note" '
            f'title="{q}" aria-label="{q}">?</span> learns <b>ROP</b> from <b>{len(pkg.features)} drilling inputs</b> '
            '(WOB, RPM, torque, flow…) using wells from the <b>Volve field</b>, then is tested once on '
            f'<b>F{NBH}4, a well it never saw</b>.</p>', unsafe_allow_html=True)
    with st.container(key="pa_art_wide"):
        page_art.hero_art("model_limitations", wide=True)  # data -> features -> nested -> final -> locked test

with st.container(key="ml_tabs"):
    t_over, t_val, t_inp, t_lim, t_tech = st.tabs(["Overview", "Validation", "Inputs", "Limitations", "Technical"])

# ------------------------------------------------------------------ 1. overview (C-43, C-44, C-45)
with t_over:
    st.markdown('<h2 class="hm-h2">Key findings</h2>', unsafe_allow_html=True)
    st.markdown(findings.findings_html(snap, K, W_ROLL), unsafe_allow_html=True)

    with st.container(key="pwc_ml_model"):
        st.markdown(f'<div class="ml-cardhead"><p class="pw-card-t">Model card</p><span class="ml-fixed">'
                    f'{esc("F" + texts.fixed_on(cfg["frozen_on"])[1:])} · no changes after that date</span></div>',
                    unsafe_allow_html=True)
        lo, hi = cfg["adaptation"]["b_clip"]
        fams = texts.family_order(cfg["trained_on_families"])
        grid = sorted(float(w) for w in pkg.rolling.get("final_lowo_macro_MAE", {}))
        m_box = box("Model", f'<p class="ml-bt">{cfg["model_type"]}</p><p class="ml-bs">Gradient-boosted trees: many '
                    'small decision trees, each one correcting the errors of the ones before it.</p>'
                    + chips([f'<b>{hp["num_leaves"]}</b> leaves per tree', f'learning rate <b>{hp["learning_rate"]}</b>',
                             f'at least <b>{hp["min_child_samples"]}</b> rows per leaf']))
        t_box = box("Trained on", f'<p class="ml-bt">{common.thousands(cfg["trained_rows"])} rows <small>from '
                    f'{len(fams)} well groups</small></p>'
                    + chips(fams, "fam") + f'<p class="ml-lock"><span class="ml-chip lock">🔒 F{NBH}4</span> test '
                    'well, not used in training</p>')
        meas = [f for f in features.MEASURED if f in pkg.features]
        calc = [f for f in features.ENGINEERED if f in pkg.features]
        i_box = box(f"{len(pkg.features)} inputs → ROP (m/h)",
                    f'<p class="ml-bs">Measured ({len(meas)})</p>'
                    + chips([esc(texts.feature_name(f)) for f in meas])
                    + f'<p class="ml-bs">Calculated from them ({len(calc)})</p>'
                    + chips([esc(texts.feature_name(f)) for f in calc], "calc"), "wide")
        a_box = box("Calibration (A)", f'<p class="ml-bt">Calibrated = <span class="ml-fa">a + b × model</span></p>'
                    f'<p class="ml-bs">A straight-line correction, fitted on the first {K:g} m of each new well.</p>'
                    + chips([f"uses the first <b>{K:g} m</b>", f"b limited to <b>{lo:g}–{hi:g}</b>",
                             "fitted <b>once</b>"]))
        b_box = box(f"Rolling recalibration (B) · {texts.ADDED_LATER.split(' (')[0].lower()}",
                    f'<p class="ml-bt">Rolling = <span class="ml-fb">model + its error over the last {W_ROLL:g} m</span>'
                    f'</p><p class="ml-bs">At every metre, the model is shifted by its average error over the '
                    f'{W_ROLL:g} m just drilled above the bit. Nothing below the bit is used.</p>'
                    + chips([f"uses the last <b>{W_ROLL:g} m</b>", "updated <b>every metre</b>"]
                            + ([f"{W_ROLL:g} m chosen from {' / '.join(f'{w:g}' for w in grid)} m"] if grid else [])))
        st.markdown(f'<div class="ml-mgrid">{m_box}{t_box}{i_box}{a_box}{b_box}</div>', unsafe_allow_html=True,
                    help="Technical input names, in the model's order: " + ", ".join(pkg.features))

# ------------------------------------------------------------------ 2. validation (C-46 to C-50)
with t_val:
    with st.container(key="pwc_ml_families"):
        named = charts.helped_families(lgb["families"])
        st.markdown('<p class="pw-card-t">Did calibration help? One row per well group</p>'
                    f'<p class="ml-lead">Deployed LightGBM. Each of the {n_fam} well groups was left out in turn and '
                    'predicted by a model trained without it.</p>'
                    f'<div class="ml-vrow"><span class="ml-pill">Calibration helped in <b>{lgb_h["n"]} of {n_fam}</b> '
                    f'groups ({esc(", ".join(named)) if named else "none"})</span><span class="ml-avg">Average error: '
                    f'LightGBM <b>{f2(lgb_m["zero_shot"])}</b> · A · Calibrated <b>{f2(lgb_m["adapted"])}</b> · '
                    f'Baseline <b>{f2(lgb_m["early_mean"])}</b> m/h</span></div>'
                    + charts.calibration_legend_html(), unsafe_allow_html=True)
        st.vega_lite_chart(charts.calibration_dots(lgb["families"]), theme=None, width="stretch",
                           key="ml_family_chart")
        st.markdown('<p class="ml-note">These numbers are for the deployed LightGBM. The Key findings use the nested '
                    'procedure (model type chosen again for each group), so their numbers differ slightly.</p>',
                    unsafe_allow_html=True)
        with st.expander("Exact numbers and statistics", key="ml_stats"):
            pt = N["per_type"]
            lp = N["lgb_p"]
            t2 = ('<table class="ml-tbl ml-cmp"><thead><tr><th></th><th>Deployed LightGBM<br><small>this page</small>'
                  '</th><th>Nested procedure<br><small>Key findings</small></th></tr></thead><tbody>'
                  f'<tr><td>Error before → after (m/h)</td><td class="m">{f2(lgb_m["zero_shot"])} → <b class="up">'
                  f'{f2(lgb_m["adapted"])}</b></td><td class="m">{f2(HEAD["zero_shot"])} → <b class="up">'
                  f'{f2(HEAD["adapted"])}</b></td></tr>'
                  f'<tr><td>Groups where it helped</td><td><b>{lgb_h["n"]}</b> of {n_fam}</td><td><b>{HEAD_H["n"]}</b>'
                  f' of {HEAD_H["of"]}</td></tr>'
                  f'<tr><td>Wilcoxon p</td><td>p = {lp:.2f} · {sig(lp)}</td><td>p = {HEAD_P:.3f} · {sig(HEAD_P)}'
                  '</td></tr></tbody></table>')
            names = {"Dummy": "Training average", "Random Forest": "Random Forest", "Ridge": "Ridge",
                     "LightGBM": "LightGBM"}
            best = min(pt, key=pt.get)
            cmp_rows = [(esc(names.get(k, k)) + (" ✓" if k == best else ""), v,
                         charts.ERROR_BAR["zero_shot"]["fill"] if k == "LightGBM" else "#B8C2D0")
                        for k, v in sorted(pt.items(), key=lambda kv: -kv[1])]
            st.markdown(
                '<div class="ml-2col"><div><p class="ml-sub">Calibration (A): two ways of testing</p>' + t2
                + '<p class="ml-note">Nested procedure = model type chosen again in each group (the pre-registered '
                  'headline). Both say the same: on average, calibration did not help.</p></div>'
                f'<div><p class="ml-sub">Model comparison <small>(type fixed in every group)</small></p>'
                + hbars(cmp_rows, max(pt.values())) + f'<p class="ml-note">Average error (m/h) on the {n_fam} '
                'left-out groups, lower is better. Each model type was kept fixed in all folds and scored on the '
                'same depths.</p></div></div>', unsafe_allow_html=True)

    v1, v2 = st.columns(2, gap="medium")
    with v1:
        with st.container(key="pwc_ml_f4"):
            st.markdown(f'<p class="pw-card-t">Test well F{NBH}4</p><p class="ml-lead">Never seen by the model, '
                        f'tested once on {f4["n_eval"]} depths. Average error (m/h), lower is better.</p>',
                        unsafe_allow_html=True)
            main = [(texts.SERIES[k], f4[k], charts.ERROR_BAR[k]["fill"]) for k in ("zero_shot", "adapted",
                                                                                     "early_mean")]
            later = ([(texts.NAME_ROLL, F4R["rolling"], charts.ERROR_BAR["rolling"]["fill"]),
                      ("Trailing mean", F4R["trailing"], charts.ERROR_BAR["trailing_mean"]["fill"])] if F4R else [])
            vmax = max(v for _, v, _ in main + later)
            st.markdown(hbars(main, vmax)
                        + (f'<p class="ml-later">{esc(texts.ADDED_LATER.replace(" (", " · ").rstrip(")"))}</p>'
                           + hbars(later, vmax) + f'<p class="ml-note">{esc(texts.ROLLING_HONEST)}</p>'
                           if later else ""), unsafe_allow_html=True)
            with st.expander(f"How F{NBH}4 was tested", key="ml_f4_details"):
                lo, hi = cfg["adaptation"]["b_clip"]
                capped = f4["b"] in (lo, hi) and f4["b_fitted"] != f4["b"]  # b was limited to lo-hi
                st.markdown(
                    '<p class="ml-sub">Never used for</p>'
                    + chips(["training", "tuning", "model selection", "calibration settings"])
                    + '<p class="ml-note">Evaluated once.</p><dl class="ml-facts">'
                    f'<dt>Scored depths</dt><dd><b>{f4["n_eval"]}</b>, below the first {K:g} m</dd>'
                    f'<dt>A on F{NBH}4</dt><dd><span class="ml-mono">a = {f4["a"]:.2f} · b = {f4["b"]:.2f}</span>'
                    + (f'<br><span class="ml-warn">b hit its limit (fitted {f4["b_fitted"]:.2f}, capped at '
                       f'{f4["b"]:g})</span>' if capped else "")
                    + f'</dd></dl><p class="ml-note">{esc(texts.F4_SENTENCE)}</p>', unsafe_allow_html=True)
    with v2:
        with st.container(key="pwc_ml_flag"):
            st.markdown('<p class="pw-card-t">Why the reliability flag matters</p>'
                        f'<p class="ml-lead">Test well F{NBH}4. Average error of LightGBM (m/h).</p>',
                        unsafe_allow_html=True)
            stripe = (f"repeating-linear-gradient(135deg, {charts.OUTSIDE_COLOR} 0 6px, "
                      f"{charts.OUTSIDE_COLOR}B3 6px 10px)")
            st.markdown(
                hbars([(f'All inputs in the typical range <small>({texts.count(ins["n"], "depth")})</small>',
                        ins["mae"], charts.RELI_INSIDE),
                       (f'At least one input outside <small>({texts.count(out["n"], "depth")})</small>', out["mae"],
                        stripe)], out["mae"])
                + f'<div class="ml-ratio"><p class="n">{N["ratio"]:.1f}× larger error</p><p class="s">where at '
                  'least one input is outside the typical range. One well: an indication, not an error bound.</p>'
                  '</div>', unsafe_allow_html=True)
            with st.expander("How the flag is defined", key="ml_flag_details"):
                st.markdown(
                    '<dl class="ml-facts">'
                    f'<dt class="out">▲ Out</dt><dd>{esc(texts.TERM_HELP["out"])}</dd>'
                    f'<dt>● Fill</dt><dd>{esc(texts.TERM_HELP["fill"])}</dd>'
                    '<dt>Read it as</dt><dd>A warning sign, not an exact error size. It comes from one well.</dd>'
                    '</dl>', unsafe_allow_html=True)

# ------------------------------------------------------------------ 3. inputs (C-51)
with t_inp:
    with st.container(key="pwc_ml_ranges"):
        c = snap["contributions"]
        st.markdown(f'<p class="pw-card-t">The {len(pkg.features)} inputs</p><p class="ml-lead">Sorted by how much '
                    f'LightGBM relies on each one. Ranges come from the {common.thousands(cfg["trained_rows"])} '
                    'training rows.</p>'
                    '<div class="ml-rkey"><b>Range bar</b><span><i class="ln"></i>valid range: outside is rejected'
                    '</span><span><i class="bd"></i>typical range: seen in training, outside = less reliable</span>'
                    '<span><i class="dt"></i>typical value: fills a missing input</span></div>',
                    unsafe_allow_html=True, help=texts.RANGE_VALID_HELP + " " + texts.RANGE_TYPICAL_HELP)
        g5 = validation.valid_ranges(pkg.app_features)
        IMPLIED = implied_ranges(g5)  # display only, for the 3 derived inputs
        units = {f: texts.UNITS.get(f) or texts.FEATURE_UNITS.get(f, "") for f in pkg.features}
        top = RANK[0][1]
        trs = []
        for f, v in RANK:
            col = charts.why_color(f)
            name = (f'<span class="ml-idot" style="background:{col}"></span><b>{esc(texts.feature_name(f))}</b> '
                    f'<span class="u">({esc(units[f])})</span>')
            if f in g5:
                bar = common.range_bar(f, g5, pkg.ranges, None, "ok", median=pkg.medians[f], labels=False)
                valid_html = esc(common.valid_text(f, g5, unit=False))
            else:  # the 3 derived inputs have no valid range: the range their source inputs imply, the formula
                lo, hi = IMPLIED[f]
                a_lo, a_hi = texts.range_bounds(f, lo, hi)
                bar = implied_bar(f, lo, hi)
                name += f'<span class="ml-derived">derived: {esc(texts.DERIVED_FORMULA[f])}</span>'
                valid_html = f'<span class="ml-implied">implied {esc(a_lo)} – {esc(a_hi)}</span>'
            exact = f"Exact p1 {pkg.ranges[f]['p1']:.6g}, exact p99 {pkg.ranges[f]['p99']:.6g} {units[f]}."
            trs.append(f'<tr><td class="nm">{name}</td><td class="eff"><span class="ml-eb" style="width:'
                       f'{100 * v / top:.0f}%;background:{col}"></span><span class="v">{f2(v)}</span></td>'
                       f'<td class="bar">{bar}</td><td class="m" title="{esc(exact)}">'
                       f'{esc(common.typical_text(f, pkg.ranges, unit=False))}</td><td class="m">{valid_html}</td>'
                       f'<td class="m">{esc(common.rnum(pkg.medians[f], f))}</td></tr>')
        st.markdown('<div class="ml-rwrap"><table class="ml-tbl ml-rtbl"><thead><tr><th>Input (unit)</th>'
                    '<th>Effect on prediction<br><small>average, m/h</small></th><th>Range</th><th>Typical</th>'
                    '<th>Valid</th><th>Typical value</th></tr></thead><tbody>' + "".join(trs)
                    + '</tbody></table></div>'
                    '<p class="ml-foot"><b>Effect on prediction</b> describes the model, not drilling physics.</p>'
                    '<p class="ml-foot"><b>Derived inputs</b> have no valid range of their own: the app checks their '
                    'source inputs. The range shown is implied by them.</p>'
                    '<p class="ml-foot"><b>Typical range</b> = 1st–99th percentile of training, rounded inward. Hover '
                    'a value for the exact number.</p>', unsafe_allow_html=True)
        with st.expander("Exact values for reviewers (p1 / p99, model column names, SHAP method)", key="ml_exact"):
            st.markdown(f"Effect on prediction: mean absolute TreeSHAP contribution (LightGBM `pred_contrib`) of the "
                        f"fixed final model over its {c['rows']} training rows ({len(c['families'])} well groups); "
                        "not a validation result. Typical range: the exact 1st and 99th percentiles of the training "
                        "rows, used by the reliability flag; typical value: the training median, read from the "
                        "model's fitted imputer.")
            st.markdown('<table class="ml-tbl ml-xtbl"><thead><tr><th>Input</th><th>Model name</th><th>Exact p1</th>'
                        '<th>Exact p99</th><th>Effect (m/h)</th></tr></thead><tbody>' + "".join(
                            f'<tr><td>{esc(texts.feature_label(f))}</td><td class="md5">{esc(f)}</td>'
                            f'<td>{pkg.ranges[f]["p1"]:.6g} {esc(units[f])}</td>'
                            f'<td>{pkg.ranges[f]["p99"]:.6g} {esc(units[f])}</td><td>{v:.4f}</td></tr>'
                            for f, v in RANK) + "</tbody></table>", unsafe_allow_html=True)

# ------------------------------------------------------------------ 4. limitations (C-52, C-17)
with t_lim:
    st.markdown('<h2 class="hm-h2">Limitations</h2><p class="ml-lead">What the tool cannot do, and what to do about it. '
                'Most important first.</p>', unsafe_allow_html=True)
    most = "most" if out["n"] > ins["n"] else "some"
    top_f = RANK[0][0]
    roll_txt = (f"Added later, not in the main results. A simple {W_ROLL:g} m average of measured ROP, without the "
                f"model, does about as well ({f2(ROLL['trailing'])} vs {f2(ROLL['rolling'])} m/h)." if ROLL else
                f"Added later, not in the main results. A simple {W_ROLL:g} m average of measured ROP, without the "
                "model, does about as well.")
    roll_more = ((f"B · Rolling vs the trailing mean, same {ROLL['n']} groups: {f2(ROLL['rolling'])} vs "
                  f"{f2(ROLL['trailing'])} m/h (mean per-well R² {sg(R2 and R2['rolling'])} vs "
                  f"{sg(R2 and R2['trailing'])}); rolling better in {ROLL['better']} of {ROLL['n']} wells, Wilcoxon "
                  f"p = {ROLL['p']:.2f}, {sig(ROLL['p'])}. ") if ROLL else "") + (
        (f"On the test well F{NBH}4 (same {texts.count(F4R['n'], 'depth')} below the first {K:g} m): B · Rolling "
         f"{f2(F4R['rolling'])} m/h, trailing mean {f2(F4R['trailing'])} m/h. ") if F4R else "") + (
        "Both need the measured ROP while drilling; the gain comes from that ROP, not from the model.")
    SECTIONS = [
        ("Model", "how far the predictions can be trusted", home_style.AMBER, "#FBF0DC", [
            ("Cannot predict beyond what it saw",
             f"Tree models cannot go past the values they learned from. On the test well F{NBH}4, {most} scored "
             "depths had at least one input outside the typical range.", "Trust depths flagged Out less.",
             f"Test well F{NBH}4: average error {f2(ins['mae'])} m/h where all inputs were in the typical range, "
             f"{f2(out['mae'])} m/h where at least one was outside ({N['ratio']:.1f}× larger). One well: a warning "
             "sign, not an exact error size.", None),
            ("Gets the trend right, not the level",
             "It follows where ROP goes up and down, but each new well is shifted by a fixed amount. That is why "
             "calibration was tried.", None,
             f"LightGBM, same {n_fam} groups: mean per-well R² {sg(R2 and R2['zero_shot'])} (below 0 = worse than the "
             f"well's own average ROP); pooled over all wells R² {sg(R2 and R2['pooled'])}, so the wells are ranked "
             f"correctly. Nested procedure: mean per-well R² {sg(N['r2_nested'])}. When ROP is averaged over 10–30 m "
             "the within-well correlation rises while the per-well R² falls: the level offset, not the trend shape, "
             f"is the main cause. Full investigation: {R2_PDF}.", "pdf"),
            ("Calibration did not help on average",
             f"Adjusting with the first {K:g} m helped in only {HEAD_H['n']} of {HEAD_H['of']} well groups. On "
             f"average the error went up ({f2(HEAD['zero_shot'])} → {f2(HEAD['adapted'])} m/h).",
             "Use the model prediction as the default.",
             f"{texts.calibration_headline(snap, K)} {texts.calibration_sentence(lgb, K)}", None),
        ]),
        ("Data", "what the model learned from", home_style.BLUE, "#E7EEF6", [
            (f"Only {n_fam} well groups and 1 test well",
             f"Every cross-well number rests on {n_fam} well groups, and F{NBH}4 is a single test well.",
             "Read the numbers as indications, not guarantees.",
             f"Each of the {n_fam} groups was left out in turn (nested validation); F{NBH}4 was evaluated once, after "
             "the model was fixed.", None),
            # the 200 m/h cap: f4_locked_test_v3.json "cap_note" (G5 cap, CLEANING_REPORT.md)
            ("Very high ROP removed",
             f"F{NBH}4 ROP above 200 m/h was removed by a limit set before testing. F{NBH}9 covers its section only "
             "to the end of its log.", None,
             "The 200 m/h cap was declared before the test, with the other cleaning rules.", None),
            ("Some inputs are approximate",
             "RPM is bit RPM (motor wells), mud density is partly filled, and hook load is only checked for being "
             "plausible.", None,
             "Mud density gaps were filled by a rule declared before modelling (rule M); hook load has no reference "
             "to check it against, so only its plausibility is checked.", None),
        ]),
        ("Use", "where and how to use the tool", home_style.GREEN, "#E3F1EA", [
            ("Volve, 17½-inch section, offline",
             "No rig connection and no retraining. The output is a prediction, not a recommendation for drilling "
             "parameters.", None, texts.SCOPE_TEXT, None),
            ("Two inputs may contain future information",
             "Inclination can come from the next survey station below, and mud density from later reports."
             + (f" {texts.feature_name(top_f).capitalize()} is also the input the model relies on most."
                if top_f in ("inclination", "mud_density") else ""),
             "Enter values as they were known at each depth.", texts.CHRONOLOGY_HELP, None),
            ("Rolling (B) needs measured ROP", roll_txt, None, roll_more, None),
        ]),
    ]
    for si, (sec, sub, c, tint, cards) in enumerate(SECTIONS, 1):
        with st.container(key=f"pwc_ml_lim_{sec.lower()}"):
            st.markdown(f'<div class="ml-head" style="--c:{c};--t:{tint}"><span class="num">{si}</span>'
                        f'<span class="t">{sec}</span><span class="s">{sub}</span></div>', unsafe_allow_html=True)
            cols = st.columns(3, gap="small")
            for ci, (col, (title, text, act, more, extra)) in enumerate(zip(cols, cards)):
                with col:
                    with st.container(key=f"ml_lc_{sec.lower()}_{ci}"):
                        st.markdown(f'<div class="ml-lcard" style="--c:{c}"><p class="t">{esc(title)}</p>'
                                    f'<p class="s">{esc(text)}</p>'
                                    + (f'<p class="a">→ {esc(act)}</p>' if act else "") + '</div>',
                                    unsafe_allow_html=True)
                        with st.popover("More", key=f"ml_more_{sec.lower()}_{ci}"):
                            st.markdown(f'<p class="ml-more">{esc(more)}</p>', unsafe_allow_html=True)
                            if extra == "pdf":
                                data = r2_pdf()
                                if data is not None:
                                    st.download_button("Open the R² investigation (PDF)", data,
                                                       file_name="model_validity_investigation.pdf",
                                                       mime="application/pdf", icon=":material/description:",
                                                       key="ml_r2_pdf")

# ------------------------------------------------------------------ 5. technical (C-53, C-54)
with t_tech:
    files = dict(pkg.md5s)
    files["validation_snapshot.json"] = common.loading.md5(common.loading.SNAPSHOT_JSON)
    e1, e2 = st.columns([1.6, 1], gap="medium")
    with e1:
        with st.container(key="pwc_ml_files"):
            st.markdown(f'<p class="ml-k">Reproducibility</p><p class="ml-okbig">✓ All {len(pkg.md5s)} model files '
                        'match the manifest</p><p class="ml-lead">Checked every time the app starts. If one file '
                        'changes, the app stops instead of giving different results.</p>'
                        + chips([f'Model <b>{esc(cfg["model_type"])} v3</b>',
                                 f'{esc(texts.fixed_on(cfg["frozen_on"]))}',
                                 'manifest&nbsp;<span class="ml-mono">app/package_manifest.json</span>']),
                        unsafe_allow_html=True)
            with st.expander("Show file hashes (MD5)", key="ml_md5"):
                st.markdown('<table class="ml-tbl"><thead><tr><th>File</th><th>MD5</th><th>Check</th></tr></thead>'
                            '<tbody>' + "".join(f'<tr><td>{esc(k)}</td><td class="md5">{esc(v)}</td>'
                                                '<td><span class="ml-chip ok">passed</span></td></tr>'
                                                for k, v in files.items()) + "</tbody></table>",
                            unsafe_allow_html=True)
    with e2:
        with st.container(key="pwc_ml_env"):
            st.markdown('<p class="ml-k">Environment</p><p class="ml-lead">Library versions the results were produced '
                        'with.</p><dl class="ml-vers">' + "".join(
                            f'<dt>{esc(k)}</dt><dd>{esc(str(v))}</dd>' for k, v in cfg["versions"].items())
                        + "</dl>", unsafe_allow_html=True)
    with st.container(key="pwc_ml_glossary"):
        sw = lambda k: (f'<span class="ml-gsw" style="background:{charts.ERROR_BAR[k]["fill"]}"></span>')  # noqa: E731
        GLOSSARY = [
            ("Predictions", [
                (sw("zero_shot") + esc(texts.NAME_ZS), "model prediction (zero-shot)",
                 "Trained on other wells only; has not seen this well."),
                (sw("adapted") + esc(texts.NAME_CAL), "calibrated prediction (adapted)",
                 f"a + b × model, fitted once on the first {K:g} m of the well."),
                (sw("rolling") + esc(texts.NAME_ROLL), "rolling recalibration (post-freeze)",
                 f"Model plus its average error over the last {W_ROLL:g} m drilled; updated every metre."),
                (sw("trailing_mean") + "Trailing mean", "trailing mean of measured ROP",
                 f"Average measured ROP of the last {W_ROLL:g} m, no model. Reference for B."),
                (sw("early_mean") + "Baseline", "simple baseline (early-mean)",
                 f"Average measured ROP of the first {K:g} m, used for every depth."),
            ]),
            ("Testing", [
                (f"{n_fam} well groups", f"well families (n = {n_fam})", "Sets of related wellbores, each left out in turn."),
                ("Nested procedure", "pre-registered nested procedure",
                 "Model type chosen again in each group. The headline result."),
                ("Deployed LightGBM", "per-type nested result (LightGBM)",
                 "The model this app uses, tested on the same left-out groups."),
                ("Model comparison", "per-type comparison", "Each model type kept fixed in every group, same depths."),
                (f"Test well F{NBH}4", "locked test well", "Never used for training or tuning; evaluated once."),
                ("Scored depths", f"evaluation rows (d0 + {K:g} m)", f"Depths at least {K:g} m below the first depth."),
                ("Added later", "post-freeze extension", "Added after the model was fixed; not in the main results."),
            ]),
            ("Inputs and measures", [
                ("Typical range", "training range [p1, p99]", "Values seen in training. Outside = accepted, less reliable."),
                ("Valid range", "valid range", "Physically possible values. Outside = rejected."),
                ("Outside typical range · Out", "out-of-range flag",
                 "At least one input, or a mix of inputs, outside the typical range."),
                ("Filled · Fill", "imputed value", "A missing input replaced by its training median."),
                ("Average error", "MAE (m/h)", "Mean absolute error. The main measure; lower is better."),
                ("Gets the trend, not the level", "negative per-well R²",
                 "Below 0: worse than the well's own average ROP. See the R² investigation (PDF)."),
            ]),
        ]
        st.markdown('<p class="pw-card-t">Glossary: app name → thesis term</p><p class="ml-lead">Use this to find each '
                    'app word in the thesis. Results and numbers are on the other tabs.</p>' + "".join(
                        f'<p class="ml-k">{g}</p><table class="ml-tbl ml-gl"><thead><tr><th>In the app</th>'
                        '<th>In the thesis</th><th>Meaning</th></tr></thead><tbody>' + "".join(
                            f'<tr><td class="a">{a}</td><td class="th">{esc(b)}</td><td>{esc(m)}</td></tr>'
                            for a, b, m in rows) + "</tbody></table>" for g, rows in GLOSSARY),
                    unsafe_allow_html=True)

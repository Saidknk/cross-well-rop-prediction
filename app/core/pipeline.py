"""One run of the app core for the pages: validate -> features -> predict -> adapt ->
reliability, plus the derived tables for charts, exports and history. Streamlit-free; pages only cache and
render these results (no duplicate logic in pages)."""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import adaptation, charts, explain, export, features, history, loading, reliability, texts, timing, validation
from .constants import BETTER_TOL, K_M, SHOWN_PCT

APP_VERSION = "sprint4-pages-1"


@dataclass
class WellRun:
    validation: object
    data: pd.DataFrame = None          # accepted rows (target units, sorted)
    X: pd.DataFrame = None             # model frame (12 features)
    zero_shot: np.ndarray = None
    adapt: object = None               # adaptation.AdaptResult
    flags: pd.DataFrame = None
    result: pd.DataFrame = None        # data + predictions + flags, for charts / CSV / table
    summary: dict = field(default_factory=dict)
    summary_eval: dict = field(default_factory=dict)
    n_filled_by_col: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.result is not None


def apply_mapping(raw: pd.DataFrame, mapping: dict[str, str | None]) -> pd.DataFrame:
    """mapping: {template column: file column or None}. Returns a frame with template column names."""
    return pd.DataFrame({t: raw[f] for t, f in mapping.items() if f is not None and f in raw.columns})


def run_well(frame: pd.DataFrame, pkg: loading.Package, units: dict | None = None, bin_1m: bool = False) -> WellRun:
    """frame: template-named columns (text or numbers). Never raises for bad user data: problems are in
    run.validation (rejected rows, blocking messages)."""
    with timing.step("compute: validate rows"):
        v = validation.validate(frame, pkg.app_features, units=units, bin_1m=bin_1m)
    run = WellRun(validation=v)
    if not v.ok:
        return run
    data = v.data
    with timing.step("compute: model prediction"):
        X = features.build_model_frame(data, pkg.features)
        p = features.predict(pkg.model, X, pkg.features)
    with timing.step("compute: calibration"):
        a = adaptation.run(data["depth_m"], data["rop"], p, pkg.method, pkg.K)
        if a.has_actual and adaptation.ends_before_full_window(data["depth_m"], pkg.K):
            a = adaptation.short_well(a, pkg.K)  # not calibrated, as on Replay (no a, b shown or logged)
    with timing.step("compute: out-of-range flags"):
        filled = features.filled_columns(data)
        fl = reliability.flags(X, pkg.ranges, filled)
    res = data.copy()
    res["zero_shot"] = p
    res["adapted"] = a.adapted if a.adapted is not None else np.nan
    if a.has_actual and pkg.rolling:
        with timing.step("compute: rolling recalibration"):
            res["rolling"], res["trailing_mean"] = adaptation.rolling_and_trailing(
                data["depth_m"], data["rop"], p, pkg.rolling["window_m"], pkg.rolling["min_rows"],
                pkg.rolling["gap_m"])
    else:
        res["rolling"] = np.nan
        res["trailing_mean"] = np.nan
    res["is_early"] = a.early
    res["is_eval"] = a.eval
    res = pd.concat([res, fl], axis=1)
    run.data, run.X, run.zero_shot, run.adapt, run.flags, run.result = data, X, p, a, fl, res
    run.summary = reliability.summary(fl)
    run.summary_eval = reliability.summary(fl, a.eval)
    run.n_filled_by_col = {c: int(data[c].isna().sum()) for c in features.MEASURED[1:]}
    return run


def contributions(run: WellRun, pkg: loading.Package) -> tuple[pd.DataFrame, list[str]]:
    """pred_contrib for every row of the run (only when the Why panel / contributions track is opened)."""
    with timing.step("compute: SHAP (pred_contrib)"):
        c = explain.contributions(pkg.model, run.X, pkg.features)
    return c, explain.top_features_overall(c)


def with_contributions(result: pd.DataFrame, contrib: pd.DataFrame, top: list[str],
                       X: pd.DataFrame | None = None) -> pd.DataFrame:
    """c_<f>: the contribution of each top feature. x_<f>: that feature's model input value (the hover
    tooltip "value → effect"; NaN = filled by the model's imputer), when the model frame X is given."""
    out = result.copy()
    for f in top:
        out[f"c_{f}"] = contrib[f].to_numpy()
        if X is not None and f in X.columns:
            assert len(X) == len(out)
            out[f"x_{f}"] = X[f].to_numpy(float)
    return out


def chart_spec_job(run: WellRun, pkg: loading.Package, preset: str = "standard", contrib: pd.DataFrame | None = None,
                   top: list[str] | None = None, bit_depth: float | None = None,
                   interactive: bool = True, fit_width: float | None = None, inputs: bool = True, why: tuple[str,
                   bool] | None = None, rolling: bool = False, legend: bool = True) -> tuple[tuple, dict]:
    """The exact arguments of charts.build_track_view for chart_spec, as plain picklable data (so the
    same build can run in a worker process, ui.common.prefetch_spec). why: (show, smooth) of the Why track
    (display only); None = all top 3, smoothed."""
    res = with_contributions(run.result, contrib, top, run.X) if contrib is not None else run.result
    a = run.adapt
    show, smooth = why if why else (charts.WHY_ALL, True)
    return ((res, a.d0, pkg.K, pkg.ranges, pkg.medians),
            dict(preset=preset, early_mean_value=a.early_mean_value,
                 contrib_features=top if contrib is not None else None, bit_depth=bit_depth,
                 interactive=interactive, fit_width=fit_width, inputs=inputs, why_show=show, why_smooth=smooth,
                 rolling=rolling, legend=legend))


def build_chart_job(job: tuple[tuple, dict]) -> dict:
    args, kwargs = job
    with timing.step("compute: build chart spec"):
        return charts.build_track_view(*args, **kwargs)


def chart_spec(run: WellRun, pkg: loading.Package, preset: str = "standard", contrib: pd.DataFrame | None = None,
               top: list[str] | None = None, bit_depth: float | None = None,
               interactive: bool = True, fit_width: float | None = None, inputs: bool = True, why: tuple[str,
               bool] | None = None, rolling: bool = False, legend: bool = True) -> dict:
    """Vega-Lite spec dict of the track view; fit_width: page column width when it is narrower. legend=False: the
    Predict well ROP page (its key row and guide are HTML, UAT C-10)."""
    return build_chart_job(chart_spec_job(run, pkg, preset, contrib, top, bit_depth, interactive, fit_width, inputs,
                                          why, rolling, legend))


def export_chart(run: WellRun, pkg: loading.Package, contrib: pd.DataFrame | None = None,
                 top: list[str] | None = None, rolling: bool = False) -> dict:
    """Wide preset, no hover layers. Why track: all top 3, 10 m average (the defaults).
    rolling: the rolling recalibration and trailing mean on the ROP track, as on the page."""
    res = with_contributions(run.result, contrib, top, run.X) if contrib is not None else run.result
    a = run.adapt
    return charts.build_track_view(res, a.d0, pkg.K, pkg.ranges, pkg.medians, preset="wide",
                                   early_mean_value=a.early_mean_value,
                                   contrib_features=top if contrib is not None else None, interactive=False,
                                   rolling=rolling)


def kpis(run: WellRun, mask: np.ndarray | None = None) -> dict:
    """Numbers for the KPI strip. mask restricts the metric rows (Replay: above the bit)."""
    a = run.adapt
    y = run.result["rop"].to_numpy(float)
    m = a.eval & ~np.isnan(y)
    if mask is not None:
        m = m & mask
    out = dict(n_eval=int(m.sum()))
    if m.any():
        out["zero_shot"] = adaptation.metrics(y[m], run.zero_shot[m])
        if a.used:
            out["adapted"] = adaptation.metrics(y[m], a.adapted[m])
        if a.early_mean_pred is not None:
            out["early_mean"] = adaptation.metrics(y[m], a.early_mean_pred[m])
        for col in ("rolling", "trailing_mean"):  # + the model-free trailing mean (same window, rule)
            if col in run.result:
                v = run.result[col].to_numpy(float)
                if not np.isnan(v[m]).any():
                    out[col] = adaptation.metrics(y[m], v[m])
    s = reliability.summary(run.flags, mask)
    out["pct_inside"], out["pct_filled"], out["top_outside"] = s["pct_inside"], s["pct_filled"], s["top_outside"]
    return out


def rolling_card(run: WellRun, k: dict, pkg: loading.Package) -> dict | None:
    """The content of Predict well's card "Rolling recalibration (while drilling)", from the
    same run and kpis as the error tiles; None when the well has no actual ROP (the card is not shown) or the
    package has no rolling configuration. The rolling recalibration and the trailing mean always come together,
    with the honest caveat (texts.ROLLING_HONEST)."""
    a = run.adapt
    if not a.has_actual or not pkg.rolling or "rolling" not in run.result:
        return None
    cfg = pkg.rolling
    w = float(cfg["window_m"])
    res = run.result
    scored = np.asarray(a.eval, bool) & res["rop"].notna().to_numpy()
    p = np.asarray(run.zero_shot, float)
    rl, tm = res["rolling"].to_numpy(float), res["trailing_mean"].to_numpy(float)
    fallback = int((scored & (rl == p) & (tm == p)).sum())  # fewer than min_rows drilled depths in the window
    return dict(title=texts.ROLLING_CARD_TITLE, window=w, gap=float(cfg["gap_m"]), min_rows=int(cfg["min_rows"]),
                lines=[s.format(w=w) for s in texts.ROLLING_CARD_LINES], caveat=texts.ROLLING_HONEST,
                rolling=k.get("rolling"), trailing=k.get("trailing_mean"), model=k.get("zero_shot"),
                n_eval=int(k.get("n_eval", 0)), n_fallback=fallback, selected_by=cfg.get("selected_by"),
                lowo=cfg.get("final_lowo_macro_MAE", {}))


# The predictions in the order they compete for "best" (pipeline.best_prediction, Predict well headline)
BEST_ORDER = ("zero_shot", "adapted", "early_mean", "rolling", "trailing_mean")


def best_prediction(mae: dict[str, float | None], tol: float = BETTER_TOL) -> str | None:
    """Key of the most accurate of the SHOWN predictions (mae: {key: MAE or None}). A prediction later in BEST_ORDER
    counts as better only when its error is more than tol m/h below every earlier one, so near-ties go to the
    earlier one (for model / calibrated / baseline this is exactly the earlier rule of the summary and headline).
    None when no error is known."""
    best, seen = None, []
    for key in BEST_ORDER:
        v = mae.get(key)
        if v is None:
            continue
        if best is None or v < min(seen) - tol:
            best = key
        seen.append(v)
    return best


def n_rejected(run: WellRun) -> int:
    """X-5: the file rows rejected as Not valid (each row once, however many of its values failed)."""
    return len({r.row for r in run.validation.rejected})


def summary_sentences(zs: float | None, ad: float | None, em: float | None, calibrated: bool, status: str,
                      pct_inside: float | None, pct_filled: float | None, has_actual: bool, scope: str,
                      no_eval_text: str, rl: float | None = None, tm: float | None = None, rl_r2: float | None = None,
                      tm_r2: float | None = None, accepted: int | None = None, rejected: int = 0) -> list[str]:
    """Result summary card: plain sentences from the run values. zs / ad / em are the
    average errors (MAE, m/h) on the scored depths or None; scope names the scored depths ("Below 410 m").
    Never says that calibration helped when its error is not lower. rl / tm (rolling recalibration and
    trailing mean of the measured ROP, with their R2) are optional; when either is shown, the best prediction is
    named among ALL shown predictions (best_prediction), and the sentence on the trailing mean follows."""
    out = []
    if not has_actual:
        out.append("This file has no actual ROP, so the error of the predictions cannot be measured and no "
                   f"calibration was made; the chart shows the {texts.NAME_ZS} prediction only.")
    elif zs is None:
        out.append(no_eval_text)
    else:
        out.append(f"{scope}, the {texts.NAME_ZS} prediction was off by {zs:.1f} m/h on average.")
        if calibrated and ad is not None:
            if ad < zs - BETTER_TOL:
                out.append(f"{texts.NAME_CAL} (calibrating with the first {K_M:g} m) reduced this to {ad:.1f} m/h.")
            elif ad > zs + BETTER_TOL:
                out.append(f"{texts.NAME_CAL} (calibrating with the first {K_M:g} m) did not help: the error rose to "
                           f"{ad:.1f} m/h.")
            else:
                out.append(f"{texts.NAME_CAL} (calibrating with the first {K_M:g} m) left it about the same "
                           f"({ad:.1f} m/h).")
        elif not calibrated:
            reason = status.split(": ", 1)[-1] if status.startswith("Not calibrated") else status
            out.append(f"No calibration was made: {reason}.")
        if rl is None and tm is None:  # the three pre-registered predictions only: wording unchanged
            if em is not None:
                best = min(x for x in (zs, ad if calibrated else None) if x is not None)
                if em < best - BETTER_TOL:
                    out.append(f"The {texts.NAME_BASE[:1].lower() + texts.NAME_BASE[1:]} did best at {em:.1f} m/h.")
                else:
                    out.append(f"The {texts.NAME_BASE[:1].lower() + texts.NAME_BASE[1:]} was off by {em:.1f} m/h.")
        else:  # rolling / trailing mean shown -> the best is chosen among all shown predictions
            if em is not None:
                out.append(f"The {texts.NAME_BASE[:1].lower() + texts.NAME_BASE[1:]} was off by {em:.1f} m/h.")
            if rl is not None:
                out.append(texts.ROLLING_SENTENCE.format(
                    verb="reduced the error to" if rl < zs - BETTER_TOL else "gave an average error of", mae=rl,
                    r2=f" (R\u00b2 {rl_r2:.2f})" if rl_r2 is not None else ""))
            if tm is not None:
                out.append(texts.TRAILING_SENTENCE.format(
                    mae=tm, r2=f" (R\u00b2 {tm_r2:.2f})" if tm_r2 is not None else ""))
            key = best_prediction(dict(zero_shot=zs, adapted=ad if calibrated else None, early_mean=em, rolling=rl,
                                       trailing_mean=tm))
            vals = dict(zero_shot=zs, adapted=ad, early_mean=em, rolling=rl, trailing_mean=tm)
            out.append(texts.BEST_SENTENCE.format(name=texts.BEST_NAME[key], mae=vals[key]))
            if rl is not None and tm is not None:
                out.append(texts.ROLLING_CAVEAT)
    if pct_inside is not None:
        outside, filled = 100.0 - pct_inside, pct_filled or 0.0
        # X-5: with rejected rows, name the accepted depths the percentages are of, and the rejected rows
        of_d = f"{texts.accepted_depths(accepted)}" if rejected and accepted is not None else "of depths"
        all_d = (f"All {texts.count(accepted, 'accepted depth')}" if rejected and accepted is not None
                 else "All depths")
        if outside >= SHOWN_PCT and filled >= SHOWN_PCT:
            out.append(f"{outside:.1f} % {of_d} had inputs {texts.NAME_OUTSIDE.lower()} and {filled:.1f} % had a "
                       "missing value filled - treat those predictions with caution.")
        elif outside >= SHOWN_PCT:
            out.append(f"{outside:.1f} % {of_d} had inputs {texts.NAME_OUTSIDE.lower()} - treat those predictions "
                       "with caution.")
        elif filled >= SHOWN_PCT:
            out.append(f"{all_d} had inputs inside the typical range; {filled:.1f} % had a missing value filled "
                       "with the typical training value.")
        else:
            out.append(f"{all_d} had inputs inside the typical range.")
        if rejected:
            c = texts.rejected_clause(rejected)
            out.append(f"{c[:1].upper()}{c[1:]} and not predicted.")
    return out


def run_summary(run: WellRun, k: dict, K: float) -> list[str]:
    """Summary sentences for a whole-well run (Predict well, run report)."""
    a = run.adapt
    mae = {x: k[x]["MAE"] for x in BEST_ORDER if x in k}
    r2 = {x: k[x]["R2"] for x in ("rolling", "trailing_mean") if x in k}
    return summary_sentences(mae.get("zero_shot"), mae.get("adapted"), mae.get("early_mean"), a.used,
                             a.status_text(), k["pct_inside"], k["pct_filled"], a.has_actual,
                             scope=f"Below {a.d0 + K:.0f} m",
                             no_eval_text=texts.ADAPT_STATUS["no_eval"] + ", so the predictions cannot be scored.",
                             rl=mae.get("rolling"), tm=mae.get("trailing_mean"), rl_r2=r2.get("rolling"),
                             tm_r2=r2.get("trailing_mean"), accepted=len(run.result), rejected=n_rejected(run))


def history_record(run: WellRun, pkg: loading.Package, session_id: str, input_mode: str, file_name: str | None = None,
                   file_md5: str | None = None, units: dict | None = None, k: dict | None = None) -> dict:
    a, v = run.adapt, run.validation
    k = k or kpis(run)
    rec = dict(session_id=session_id, timestamp_utc=history.now_utc(), input_mode=input_mode, file_name=file_name,
               file_md5=file_md5, unit_choices=json.dumps(units) if units else None, binned=int(v.binned),
               rows_before_binning=v.rows_before_binning, rows_total=v.rows_total,
               rows_rejected=n_rejected(run), rows_predicted=len(run.result),
               d0_m=a.d0, n_early=a.n_early, n_eval=a.n_eval, model_md5=pkg.md5s["final_model.joblib"],
               config_md5=pkg.md5s["adaptation_config.json"], ranges_md5=pkg.md5s["training_ranges_v3.json"],
               app_version=APP_VERSION, adaptation_used=int(a.used), adaptation_rule=a.rule, a=a.a, b=a.b,
               b_unclipped=a.b_unclipped, b_clipped=int(a.b_clipped) if a.used else None,
               pct_rows_inside=k["pct_inside"], pct_rows_filled=k["pct_filled"])
    # + The rolling recalibration and the trailing mean (same scored depths) and their window, so History shows all
    # five predictions; NULL when the well could not be scored
    for key in BEST_ORDER:
        if key in k:
            rec[f"mae_{key}"], rec[f"rmse_{key}"], rec[f"r2_{key}"] = k[key]["MAE"], k[key]["RMSE"], k[key]["R2"]
    if ("rolling" in k or "trailing_mean" in k) and pkg.rolling:
        rec["rolling_window_m"] = float(pkg.rolling["window_m"])
    return rec


def report_context(run: WellRun, pkg: loading.Package, input_mode: str, file_name: str | None = None,
                   file_md5: str | None = None, units: dict | None = None, is_demo: bool = False) -> dict:
    a, v, k = run.adapt, run.validation, kpis(run)
    names = {x: texts.SERIES[x] for x in BEST_ORDER}  # plain names + trailing mean
    clip = a.clipped_text()
    return dict(timestamp_utc=history.now_utc(), input_mode=texts.INPUT_MODE.get(input_mode, input_mode),
                model_id=texts.model_id(pkg.config["frozen_on"]),
                file_name=file_name, file_md5=file_md5,
                unit_choices=json.dumps(units) if units else None, is_demo=is_demo,
                binned=(texts.bin_done(v.rows_before_binning, len(run.result)) if v.binned else "no"),
                counts={"Rows in file": v.rows_total, "Rows rejected": n_rejected(run),
                        "Depths predicted": len(run.result),
                        f"Early depths with actual ROP (first {K_M:g} m)": a.n_early,
                        f"Scored depths (below the first {K_M:g} m)": a.n_eval},
                md5s=pkg.md5s, versions=pkg.config["versions"],
                # The calibration result in the run report = the headline nested result (as on Home), from the checked
                # snapshot
                calibration_note=texts.calibration_headline(pkg.snapshot or loading.verify_snapshot(), pkg.K),
                metrics={names[x]: k[x] for x in BEST_ORDER if x in k},
                summary=run_summary(run, k, pkg.K),
                # No repeated words ("Calibration | a = …", "b limited | to 1.5; fitted 1.551")
                adaptation={"Calibration": a.status_text().removeprefix("Calibration: "),
                            "b limited": clip.removeprefix("b limited ") if clip else "no"},
                reliability={"Depths inside the typical range (%)": f"{k['pct_inside']:.1f}",
                             "Depths with a value filled (%)": f"{k['pct_filled']:.1f}",
                             "Inputs most often outside": ", ".join(texts.feature_name(f) for f in k["top_outside"])
                             or "-",
                             f"{texts.COMBO_PREFIX} (each input typical, not together)":  # X-7: the app's name
                             combination_text(run, pkg)})


def combination_text(run: WellRun, pkg: loading.Package) -> str:
    """Each derived feature that was an unusual combination, with its formula, typical
    range (rounded inward) and number of depths, e.g. 'WOB × RPM, typical 28.6 – 2938.8 t·rev/min: 12 depths'."""
    out = []
    for f, n in reliability.combination_counts(run.flags).items():
        lo, hi = texts.range_bounds(f, pkg.ranges[f]["p1"], pkg.ranges[f]["p99"])
        name, formula = texts.feature_name(f), texts.DERIVED_FORMULA[f]
        lhs = name if name == formula else f"{name} = {formula}"
        out.append(f"{lhs}, typical {lo} – {hi} {texts.FEATURE_UNITS[f]}: {n} depth{'s' if n != 1 else ''}")
    return "; ".join(out) or "-"


def exports(run: WellRun, pkg: loading.Package, report_ctx: dict, contrib: pd.DataFrame | None = None,
            top: list[str] | None = None, rolling: bool = False) -> dict:
    """CSV bytes, SVG text, PNG bytes and the HTML report."""
    ch = export_chart(run, pkg, contrib, top, rolling=rolling)
    svg = export.chart_svg(ch)
    return dict(csv=export.predictions_csv(run.result), svg=svg, png=export.chart_png(ch),
                html=export.html_report(report_ctx, svg, why=contrib is not None))


def export_one(kind: str, run: WellRun, pkg: loading.Package, report_ctx: dict, contrib: pd.DataFrame | None = None,
               top: list[str] | None = None, chart: dict | None = None, rolling: bool = False) -> bytes | str:
    """One file of exports (speed: a download builds only its own file; the CSV needs no chart).
    chart: the export_chart spec when already built (the SVG, PNG and HTML report share it). Same bytes as
    exports[kind] (UT-45)."""
    if kind == "csv":
        return export.predictions_csv(run.result)
    ch = chart if chart is not None else export_chart(run, pkg, contrib, top, rolling=rolling)
    if kind == "svg":
        return export.chart_svg(ch)
    if kind == "png":
        return export.chart_png(ch)
    if kind == "html":
        return export.html_report(report_ctx, export.chart_svg(ch), why=contrib is not None)
    raise ValueError(kind)


def single_point(values: dict[str, float | None], pkg: loading.Package) -> dict:
    """values: {measured input: number or None}. Required values: depth, WOB, RPM, flow.
    Returns dict(errors, prediction, flags row, contributions row)."""
    frame = pd.DataFrame([{c: ("" if values.get(c) is None else str(values[c])) for c in features.MEASURED}])
    v = validation.validate(frame, pkg.app_features)
    if not v.ok:
        return dict(errors=v.rejected, blocking=v.blocking)
    X = features.build_model_frame(v.data, pkg.features)
    p = float(features.predict(pkg.model, X, pkg.features)[0])
    fl = reliability.flags(X, pkg.ranges, features.filled_columns(v.data)).iloc[0]
    c = explain.contributions(pkg.model, X, pkg.features).iloc[0]
    return dict(errors=[], blocking=[], prediction=p, flags=fl, contrib=c, data=v.data.iloc[0])

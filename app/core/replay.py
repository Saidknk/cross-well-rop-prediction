"""Replay data, computed once per well. Streamlit-free.

payload(run, pkg) turns one finished pipeline run (the same run Predict well shows) into plain JSON lists for the
browser player (ui/replay_player.py): per depth the inputs, actual ROP, the model prediction, the calibrated
prediction (scored depths only, as charts.prepare), the Out / Fill flags, plus a, b and the chart constants from
core.charts (colours, dashes, opacities, domains, ticks). Nothing is fitted or predicted here.

Why one full-well run is enough: the calibration (a, b) uses only the depths d0 .. d0 + K, and it is switched on
only once the bit has passed d0 + K. From then on all of those depths are above the bit, so adaptation.replay gives
the same a, b and calibrated values as the full run (UT-19). Before that, the player draws no calibrated line and
no baseline and shows a, b as not yet available.

Scores above the bit: running sums over the depths in depth order. With n = number of depths above the bit
(depth < bit) the average errors are sum[n-1] / count[n-1] over the scored depths (depth >= d0 + EVAL_FROM, actual
ROP known) and the share inside the typical range is inside[n-1] / n over all depths above the bit - the same rows
as pipeline.kpis(run, mask=depth < bit). metrics_at is this calculation in Python; the player's JavaScript does
the same lookup (UT-42 checks it against pipeline.kpis)."""
from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from . import adaptation, charts, pipeline, texts

if TYPE_CHECKING:  # type hints only
    from .loading import Package
    from .pipeline import WellRun

STEP_M = 10.0          # step back / forward (m)
SPEEDS = [0.5, 1, 2, 5, 10]
SPEED_DEFAULT = 2
M_PER_S = 20.0         # 1x = 20 m of bit travel per second


def _list(a, nd=None):
    """NaN -> None; optional rounding for drawing-only values (keeps the JSON small)."""
    out = []
    for v in np.asarray(a, dtype=float):
        if math.isnan(v):
            out.append(None)
        else:
            out.append(round(float(v), nd) if nd is not None else float(v))
    return out


def tick_increment(start: float, stop: float, count: int) -> float:
    """d3-array tickIncrement (Vega's nice / ticks for the ROP axis)."""
    step = (stop - start) / max(0, count)
    power = math.floor(math.log10(step))
    error = step / 10 ** power
    factor = 10 if error >= math.sqrt(50) else 5 if error >= math.sqrt(10) else 2 if error >= math.sqrt(2) else 1
    return factor * 10 ** power if power >= 0 else -(10 ** -power) / factor


def nice(lo: float, hi: float, count: int) -> tuple[float, float, float]:
    """d3 linear scale .nice(count): (lo, hi, step)."""
    prev = None
    step = 0
    for _ in range(10):
        step = tick_increment(lo, hi, count)
        if step == prev:
            break
        if step > 0:
            lo, hi = math.floor(lo / step) * step, math.ceil(hi / step) * step
        elif step < 0:
            lo, hi = math.ceil(lo * step) / step, math.floor(hi * step) / step
        else:
            break
        prev = step
    return float(lo), float(hi), step


def _ticks(lo, hi, step):
    if step <= 0:
        return [lo, hi]
    n = int(round((hi - lo) / step))
    return [round(lo + i * step, 10) for i in range(n + 1)]


def _mark(m):
    """A Vega line spec of charts.legend_groups as the HTML legend's line sample (colour, width, dash, opacity)."""
    out = dict(color=m["color"], width=m.get("strokeWidth", 1))
    if m.get("strokeDash"):
        out["dash"] = list(m["strokeDash"])
    if m.get("strokeOpacity") is not None:
        out["opacity"] = m["strokeOpacity"]
    if m.get("strokeCap"):  # the round trailing-mean dots (C-11)
        out["cap"] = m["strokeCap"]
    return out


def _legend(t, K, d0, show_em):
    """The grouped legend of Predict well (charts.legend_groups: same groups, labels and line
    samples) plus the Replay group, as data for the player's HTML legend. The "While drilling" group (rolling
    recalibration and trailing mean, always together) carries when="rolling": the player shows it only while its
    toggle "Show rolling and trailing mean" is on."""
    out = []
    for key, head, items in charts.legend_groups(t, show_em, d0, K, replay=True, rolling=True):
        out.append(dict(key=key, title=head, when="rolling" if key == "rolling" else None,
                        items=[dict(kind=kind, label=label, marks=[_mark(m) for m in marks or []],
                                    long=kind == "rangeband") for kind, label, marks in items]))
    return out


# UAT C-31 / C-32: the four ways to watch the replay and the series each one shows (chart lines, colour key and the rows
# of the score table). "Model only" = actual + LightGBM; A adds the calibrated line and the baseline (both start
# once the bit passes d0 + K); B adds the rolling recalibration and the trailing mean (always together).
METHODS = [("model", "Model only"), ("a", texts.METHOD_A), ("b", f"{texts.METHOD_B} (rolling)"),
           ("both", "Compare A and B")]
METHOD_SERIES = {"model": ("actual", "zs"), "a": ("actual", "zs", "ad", "em"), "b": ("actual", "zs", "rl", "tm"),
                 "both": ("actual", "zs", "ad", "em", "rl", "tm")}


def default_method(p: dict) -> str:
    """Compare A and B when the well has the rolling recalibration, else A."""
    return "both" if p["has_rl"] else "a"


def payload(run: WellRun, pkg: Package) -> dict:
    """Everything the browser player needs for one well, from one finished run (see the module docstring)."""
    t = charts.TOKENS["light"]
    a, res, K = run.adapt, run.result, pkg.K
    df = charts.prepare(res)
    depth = res["depth_m"].to_numpy(float)
    y = res["rop"].to_numpy(float)
    zs = np.asarray(run.zero_shot, dtype=float)
    ad_plot = df["adapted_plot"].to_numpy(float) if a.used else np.full(len(res), np.nan)
    dmin, dmax = float(depth.min()), float(depth.max() + 1)
    start = a.d0 + K
    ab = charts.a_band(a.d0, K, dmax)  # X-3b: A's calibration band, the same definition as the Predict well chart
    # running sums over the scored depths above the bit (pipeline.kpis rows), in depth order
    scored = np.asarray(a.eval, bool) & ~np.isnan(y)
    yz = np.where(scored, y, 0.0)

    def run_sum(pred):
        return np.cumsum(np.where(scored, np.abs(yz - np.where(scored, pred, 0.0)), 0.0))
    # The rolling recalibration and the trailing mean of the measured ROP, the SAME values as Predict well (run.result,
    # adaptation.rolling_and_trailing: window = the drilled depths in [d - 30 m, d), so a value at a depth above the bit
    # uses only depths above the bit); drawn and scored on the scored depths only
    rl_ok = bool(a.has_actual and "rolling" in res and "trailing_mean" in res and res["rolling"].notna().any()
                 and res["trailing_mean"].notna().any())
    ev_rows = np.asarray(a.eval, bool)
    rl = np.where(ev_rows, res["rolling"].to_numpy(float), np.nan) if rl_ok else np.full(len(res), np.nan)
    tm = np.where(ev_rows, res["trailing_mean"].to_numpy(float), np.nan) if rl_ok else np.full(len(res), np.nan)
    cum = dict(n=np.cumsum(scored).astype(int).tolist(), zs=run_sum(zs).tolist(),
               inside=np.cumsum(res["inside_training_range"].to_numpy(bool)).astype(int).tolist(),
               ad=run_sum(np.asarray(a.adapted, float)).tolist() if a.used else None,
               em=run_sum(np.asarray(a.early_mean_pred, float)).tolist() if a.early_mean_pred is not None else None,
               rl=run_sum(res["rolling"].to_numpy(float)).tolist() if rl_ok else None,
               tm=run_sum(res["trailing_mean"].to_numpy(float)).tolist() if rl_ok else None)
    out_mask = res["outside_features"].map(len).to_numpy() > 0
    fill_mask = res["filled_inputs"].map(len).to_numpy() > 0
    show_em = a.has_actual and a.early_mean_value is not None
    rop_lo, rop_hi = charts._domain(df["rop"], df["zero_shot"], df["adapted_plot"],
                                    [a.early_mean_value if a.early_mean_value is not None else np.nan], rl, tm,
                                    zero=True)  # + rolling / trailing mean, never clipped
    rop_lo, rop_hi, rop_step = nice(rop_lo, rop_hi, 4)
    ov_lo, ov_hi = charts._domain(zs, zero=True)
    ov_lo, ov_hi, _ = nice(ov_lo, ov_hi, 10)
    w_in = charts.PRESETS["standard"]["input"]
    inputs = []
    for col, name, unit in charts.INPUT_TRACKS:
        rng = pkg.ranges[col]
        dom = charts._domain(df[col], [rng["p1"], rng["p99"]], pad=0.05)
        ticks = charts._ticks(dom, w_in, charts.TICK_FORMAT[col])
        c_line, c_text = charts.VAR_COLORS[col]  # each input its own colour, as on Predict well
        miss = res[col].isna().to_numpy()
        inputs.append(dict(col=col, name=texts.LABELS[col], unit=unit, color=c_line, text=c_text,
                           title=["", name, unit], title_narrow=charts.TITLE_WORDS.get(col, ["", name]) + [unit],
                           dom=[float(dom[0]), float(dom[1])], p1=float(rng["p1"]), p99=float(rng["p99"]),
                           ticks=[[float(v), charts._tick_text(v, charts.TICK_FORMAT[col])] for v in ticks],
                           v=_list(res[col], 5), median=_list([pkg.medians.get(col, np.nan)])[0],
                           filled=[int(i) for i in np.flatnonzero(miss)], dec=texts.RANGE_DEC.get(col, 2)))
    b_note = a.clipped_text() if a.used and a.b_clipped else ""
    return dict(
        d=_list(depth), rop=_list(y, 4), zs=_list(zs, 4), ad=_list(ad_plot, 4), rl=_list(rl, 4), tm=_list(tm, 4),
        has_rl=rl_ok, rl_line=dict(color=charts.ROLLING_LINE["color"], width=charts.ROLLING_LINE["strokeWidth"]),
        tm_line=dict(color=charts.TRAILING_LINE["color"], width=charts.TRAILING_LINE["strokeWidth"],
                     dash=list(charts.TRAILING_LINE["strokeDash"]), cap=charts.TRAILING_LINE["strokeCap"]),
        caveat=texts.ROLLING_HONEST,
        # UAT C-4: the term help of each prediction row (hover); B and the trailing mean keep the caveat after it
        tips={"zs": texts.TERM_HELP["zero_shot"], "ad": texts.TERM_HELP["calibrated"],
              "rl": texts.TERM_HELP["rolling"], "tm": texts.TERM_HELP["trailing_mean"]},
        inside=res["inside_training_range"].astype(int).tolist(), flag=res["reliability_flag"].tolist(),
        out=[[float(s), float(e)] for s, e in charts._merge_spans(depth, out_mask)],
        fill=[[float(s), float(e)] for s, e in charts._merge_spans(depth, fill_mask)],
        inputs=inputs, cum=cum, d0=float(a.d0), K=float(K), start=float(start), eval_from=float(adaptation.EVAL_FROM),
        dmin=dmin, dmax=dmax, d_first=dmin, d_last=dmax, used=bool(a.used),
        a=a.a if a.used else None, b=a.b if a.used else None, b_note=b_note,
        not_used_text=None if a.used else a.status_text(),
        em_value=a.early_mean_value if show_em else None, has_em=cum["em"] is not None,
        rop_dom=[rop_lo, rop_hi], rop_ticks=_ticks(rop_lo, rop_hi, rop_step), ov_dom=[ov_lo, ov_hi],
        grid=list(range(int(math.ceil(dmin / 100) * 100), int(dmax) + 1, 100)),
        tokens=t, dash=dict(zs=charts.DASH_ZS, em=charts.DASH_EM, ev=charts.DASH_EVAL), zs_width=charts.ZS_WIDTH, input_width=charts.INPUT_LINE_WIDTH,
        below=charts.BELOW_BIT_OPACITY, range_opacity=charts.RANGE_BAND_OPACITY, hatch_px=charts.HATCH_PX,
        preset=charts.PRESETS["standard"], spacing=charts.SPACING, narrow_title=charts.NARROW_TITLE,
        legend=_legend(t, K, a.d0, show_em),
        labels=dict(zs=texts.SERIES_SHORT["zero_shot"], ad=texts.SERIES_SHORT["adapted"],
                    em=texts.SERIES_SHORT["early_mean"], kpi_zs=texts.NAME_ZS,  # C-7 names
                    kpi_ad=texts.NAME_CAL, kpi_em=texts.NAME_BASE, kpi_rl=texts.NAME_ROLL,
                    kpi_tm=f"Trailing mean (last {texts.WINDOW_M:g} m, no model)",
                    rl=texts.TRACK_SERIES["rolling"], tm=texts.TRACK_SERIES["trailing_mean"],
                    toggle=texts.ROLLING_TOGGLE),
        band_ticks=ab["ticks"], band_end=ab["end"], band_opacity=ab["opacity"], band_tick_px=ab["tick_px"],
        band_char_px=charts.A_BAND_CHAR_PX,
        rejected=pipeline.n_rejected(run),  # X-5: file rows rejected as Not valid (never drilled in the replay)
        step_m=STEP_M, speeds=SPEEDS, speed=SPEED_DEFAULT, m_per_s=M_PER_S,
        methods=[dict(key=k, label=lab) for k, lab in METHODS], method_series=METHOD_SERIES,
        window_m=float((pkg.rolling or {}).get("window_m", texts.WINDOW_M)),
        texts=dict(mark=f"{start:.0f} m · A switches on" + (", B starts" if rl_ok else ""),
                   a_band=ab["label"], a_band_short=ab["short"],  # X-3b: charts.a_band
                   relof_one=texts.accepted_depths(1) + " drilled", relof_many=texts.accepted_depths(2) + " drilled",
                   rejected=texts.rejected_box(pipeline.n_rejected(run)),
                   b_band=f"B uses these {float((pkg.rolling or {}).get('window_m', texts.WINDOW_M)):g} m",
                   kpi_tm=texts.NAME_TM, actual="Actual ROP"))


# ------------------------------------------------------------------ the player's calculations, in Python
def n_above(p: dict, bit: float) -> int:
    """Number of depths above the bit (depth < bit); depths are sorted."""
    return int(np.searchsorted(np.asarray(p["d"], float), bit, side="left"))


def calibration_on(p: dict, bit: float) -> bool:
    return bit >= p["start"]


def metrics_at(p: dict, bit: float) -> dict:
    """Average errors and % inside the typical range at a bit depth, exactly as the player computes them
    (running sums at row n - 1). None where nothing is scored yet."""
    n = n_above(p, bit)
    out = dict(n=n, n_eval=0, zs=None, ad=None, em=None, rl=None, tm=None, pct_inside=None)
    if n == 0:
        return out
    out["pct_inside"] = 100.0 * p["cum"]["inside"][n - 1] / n
    c = p["cum"]["n"][n - 1]
    out["n_eval"] = c
    if c == 0:
        return out
    out["zs"] = p["cum"]["zs"][n - 1] / c
    on = calibration_on(p, bit)
    if p["cum"]["ad"] is not None and on:
        out["ad"] = p["cum"]["ad"][n - 1] / c
    if p["cum"]["em"] is not None and on:
        out["em"] = p["cum"]["em"][n - 1] / c
    for s in ("rl", "tm"):  # rolling and trailing mean, same scored depths above the bit
        if p["cum"].get(s) is not None:
            out[s] = p["cum"][s][n - 1] / c
    return out


BEST_KEYS = ("zs", "ad", "em", "rl", "tm")


def best_at(m: dict, method: str = "both") -> str | None:
    """The "✓ Best so far" row of the player: the lowest average error among the rows the chosen method shows
    (METHOD_SERIES), only when at least two are known (as the player's JavaScript)."""
    known = {s: m[s] for s in BEST_KEYS if m.get(s) is not None and s in METHOD_SERIES[method]}
    return min(known, key=known.get) if len(known) > 1 else None


def rolling_above_bit(p: dict, bit: float) -> tuple[list, list]:
    """(rolling, trailing mean) as the player draws them at a bit depth: the payload values on the depths above the
    bit (depth < bit), None below it and on the depths that are not scored."""
    n = n_above(p, bit)
    return ([v if i < n else None for i, v in enumerate(p["rl"])],
            [v if i < n else None for i, v in enumerate(p["tm"])])

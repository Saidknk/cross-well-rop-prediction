"""Exports: predictions CSV with flags, the track chart as PNG / SVG
rendered offline by vl-convert with the bundled IBM Plex fonts, and a self-contained one-page HTML report."""
from __future__ import annotations

import html
import io

import pandas as pd

from . import texts
from .constants import K_M
from .loading import FONTS_DIR

VL_VERSION = "6.4"  # Vega-Lite bundled in vl-convert-python 1.9.0.post1, = Altair 6.3 schema v6.4.1
PNG_SCALE = 2
# UAT C-21: the column names match the app's names, with units; values rounded to CSV_DECIMALS
# X-7: the current names (LightGBM (zero-shot), A · Calibrated, B · Rolling), no "model prediction" / "calibrated
# prediction (adapted)" any more
CSV_RENAME = {"rop": "rop_actual_m_h", "zero_shot": "lightgbm_zero_shot_m_h", "adapted": "a_calibrated_m_h",
              "rolling": "b_rolling_m_h", "trailing_mean": "trailing_mean_m_h"}
CSV_COLUMNS = ["depth_m", "wob", "rpm", "torque", "flow", "spp", "mud_density", "hook_load", "inclination",
               "filled_inputs", "rop_actual_m_h", "lightgbm_zero_shot_m_h", "a_calibrated_m_h", "b_rolling_m_h",
               "trailing_mean_m_h", "is_early", "is_eval",
               "inside_training_range", "outside_features", "reliability_flag"]
CSV_DECIMALS = 2
_fonts_registered = False


# X-7: the History CSV header in the current names; the database columns themselves are unchanged (schema and
# migration of history.db stay as they are), only the downloaded file is renamed
_HIST_SERIES = {"zero_shot": "lightgbm", "adapted": "a_calibrated", "early_mean": "baseline", "rolling": "b_rolling"}
HISTORY_CSV_RENAME = {"adaptation_used": "calibration_used", "adaptation_rule": "calibration_rule",
                      "zero_shot_single": "lightgbm_single_m_h", "rolling_window_m": "b_rolling_window_m",
                      **{f"{m}_{k}": f"{m}_{v}" for k, v in _HIST_SERIES.items() for m in ("mae", "rmse", "r2")}}


def history_csv(runs: pd.DataFrame) -> bytes:
    """X-7: the History "Download CSV": every column of the runs, headers in the current names."""
    return runs.rename(columns=HISTORY_CSV_RENAME).to_csv(index=False).encode("utf-8") if len(runs) else b""


def _register_fonts():
    global _fonts_registered
    if not _fonts_registered:
        import vl_convert as vlc
        vlc.register_font_directory(str(FONTS_DIR))
        _fonts_registered = True


def predictions_csv(result: pd.DataFrame) -> bytes:
    """result: DataFrame with the columns (rop as actual ROP). Lists are written as '; '-joined text; the column names
    follow CSV_RENAME and every float is rounded to CSV_DECIMALS (the file only - the app computes with full values)."""
    df = result.rename(columns=CSV_RENAME).copy()
    for c in ("filled_inputs", "outside_features"):
        if c in df:
            df[c] = df[c].map(lambda v: "; ".join(v) if isinstance(v, (list, tuple)) else ("" if v is None else v))
    for c in CSV_COLUMNS:
        if c not in df:
            df[c] = pd.NA
    out = df[CSV_COLUMNS].copy()
    for c in out.columns:
        if pd.api.types.is_float_dtype(out[c]):
            out[c] = out[c].round(CSV_DECIMALS)
    buf = io.StringIO()
    out.to_csv(buf, index=False, lineterminator="\n")
    return buf.getvalue().encode("utf-8")


def _spec(chart):
    return chart if isinstance(chart, dict) else chart.to_dict()


def chart_svg(chart: dict | object) -> str:
    """chart: a Vega-Lite spec dict (core.charts) or an Altair chart."""
    import vl_convert as vlc
    _register_fonts()
    return vlc.vegalite_to_svg(_spec(chart), vl_version=VL_VERSION, allowed_base_urls=[])


def chart_png(chart: dict | object, scale: float = PNG_SCALE) -> bytes:
    import vl_convert as vlc
    _register_fonts()
    return vlc.vegalite_to_png(_spec(chart), vl_version=VL_VERSION, scale=scale, allowed_base_urls=[])


def _row(k, v):
    return f"<tr><th>{html.escape(str(k))}</th><td>{html.escape(str(v))}</td></tr>"


def html_report(ctx: dict, svg: str, why: bool = False) -> str:
    """ctx keys: timestamp_utc, input_mode, file_name, file_md5, unit_choices, counts (dict), md5s (dict),
    versions (dict), metrics (dict name -> MAE/RMSE/R2/n), adaptation (dict), reliability (dict), binned (text),
    is_demo (bool). why: the chart has the Why track (adds WHY_TRACK_NOTE under it). Self-contained: inline CSS, inline SVG, system fonts, no external reference."""
    m_rows = "".join(
        f"<tr><td>{html.escape(n)}</td><td class='num'>{v['MAE']:.2f}</td><td class='num'>{v['RMSE']:.2f}</td>"
        f"<td class='num'>{v['R2']:.2f}</td></tr>" for n, v in ctx.get("metrics", {}).items())
    metrics_html = (f"<table><tr><th>Prediction</th><th>Average error, MAE (m/h)</th><th>RMSE (m/h)</th>"
                    f"<th>R2</th></tr>{m_rows}</table><p class='note'>{html.escape(texts.MAE_HELP)} "
                    f"{html.escape(texts.R2_HELP)}</p>") if m_rows else \
        f"<p>No errors: the actual ROP of the scored depths (below the first {K_M:g} m) is needed.</p>"
    summary = "".join(f"<p>{html.escape(x)}</p>" for x in ctx.get("summary", []))
    a = ctx.get("adaptation", {})
    rel = ctx.get("reliability", {})
    why_note = f"<p class='note'>{html.escape(texts.WHY_TRACK_NOTE)}</p>" if why else ""
    f4 = f"<p class='note'><b>{html.escape(texts.F4_SENTENCE)}</b></p>" if ctx.get("is_demo") else ""
    body = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>ROP run report</title>
<style>
body{{font-family:"Segoe UI",system-ui,Arial,sans-serif;font-size:14px;line-height:20px;color:#1A1A1A;
background:#FFFFFF;max-width:1024px;margin:24px auto;padding:0 16px}}
h1{{font-size:24px;line-height:32px;font-weight:600;margin:0 0 8px}}h2{{font-size:16px;line-height:24px;
font-weight:600;margin:24px 0 8px}}table{{border-collapse:collapse;margin:8px 0}}th,td{{text-align:left;
padding:4px 16px 4px 0;border-bottom:1px solid #D9D9D9;vertical-align:top}}th{{font-weight:600}}
.num{{text-align:right;font-family:Consolas,ui-monospace,monospace}}.note{{color:#4D4D4D;font-size:12px;
line-height:16px}}svg{{max-width:100%;height:auto}}@media print{{body{{margin:0}}}}
</style></head><body>
<h1>ROP prediction run report</h1>
<p class="note">{html.escape(texts.APP_NAME)} · {html.escape(ctx.get('model_id') or 'LightGBM v3')} · {html.escape(ctx['timestamp_utc'])}</p>
{f4}
{'<h2>Summary</h2>' + summary if summary else ''}
<h2>Inputs</h2><table>
{_row('Input mode', ctx['input_mode'])}{_row('File', ctx.get('file_name') or '-')}
{_row('File MD5', ctx.get('file_md5') or '-')}{_row('Units', ctx.get('unit_choices') or 'as in the template')}
{_row('Binned to 1 m medians', ctx.get('binned', 'no'))}
{''.join(_row(k, v) for k, v in ctx.get('counts', {}).items())}</table>
<h2>Model package</h2><table>
{''.join(_row(k, v) for k, v in ctx.get('md5s', {}).items())}
{''.join(_row(k, v) for k, v in ctx.get('versions', {}).items())}</table>
<h2>Average error on the scored depths (below the first {K_M:g} m)</h2>{metrics_html}
<h2>A · Calibration</h2><table>{''.join(_row(k, v) for k, v in a.items())}</table>
<p class="note">{html.escape(texts.CALIB_HELP)} {html.escape(ctx.get('calibration_note', ''))}
{html.escape(texts.ADAPTATION_F4_HELP)}</p>
<h2>Reliability (inputs inside the typical range)</h2><table>{''.join(_row(k, v) for k, v in rel.items())}</table>
<p class="note">{html.escape(texts.RELIABILITY_HELP)}</p>
<h2>Track view</h2>{svg}{why_note}
<h2>Limitations</h2><p class="note">{html.escape(texts.SCOPE_TEXT)}</p>
<p class="note">{html.escape(texts.CHRONOLOGY_HELP)}</p>
</body></html>"""
    return body

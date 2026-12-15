"""Replay player: one Streamlit components v2 element (built into Streamlit 1.65, no
package, no file served from outside) holding the player bar, the status at the bit, the track chart and the scores
above the bit. All playback runs in the browser (requestAnimationFrame) from the payload of core.replay, computed
once per well; Streamlit reruns only when the well changes (state "well") and once when the bit reaches the end of
the well (trigger "ended"), so the page writes its one history row.

Chart: drawn on a canvas with the track-view constants of core.charts sent in the payload (series colours and
dashes, halo, calibration-window band, scoring-start rule, typical-range bands, Out hatching / Fill dots, lighter
below the bit, bit rule and label), so it looks like the Vega-Lite track view it replaces on this page.
Palette and card look of the page around it: ui/home_style.py (Home / Predict well)."""
import streamlit as st

from core import replay
from ui import chart_guide
from ui.home_style import AMBER, BLUE, CARD, GREEN, GREY, NAVY, ACCENT
from core.charts import ERROR_BAR, RELI_INSIDE, TOKENS, error_bar_border

OUT_HATCH = TOKENS["light"]["out_hatch"]

_ROW_CSS = "\n".join(f'.rp-row[data-s="{s}"] .bar {{ background: {ERROR_BAR[k]["fill"]}; border: {error_bar_border(k)}; '
                      'box-sizing: border-box; }'
                      for s, k in (("zs", "zero_shot"), ("ad", "adapted"), ("em", "early_mean"), ("rl", "rolling"),
                                   ("tm", "trailing_mean")))

SHADOW = "0 0 0 1px #E4E7EC, 0 1px 2px rgba(16, 24, 40, .05)"


@st.cache_data(show_spinner=False, max_entries=16)
def cached_payload(key, units_t, bin_1m, _run, _pkg):
    """One payload per well and choices (same key as common.cached_run), plus the colour key of each method (UAT
    C-32: the chart guide's key row with only the lines of the chosen method)."""
    p = replay.payload(_run, _pkg)
    p["keys"] = {k: chart_guide.key_spans(s + ("out",)) for k, s in replay.METHOD_SERIES.items()}
    p["guide"] = chart_guide.guide_html(_pkg.K, p["start"], p["has_rl"], replay=True)
    return p


CSS = f"""
.rp-root {{ --navy: {NAVY}; --accent: {ACCENT}; --green: {GREEN}; --amber: {AMBER}; --blue: {BLUE}; --grey: {GREY};
  --card: {CARD}; --shadow: {SHADOW}; font-family: "IBM Plex Sans", "Segoe UI", system-ui, Arial, sans-serif;
  color: var(--navy); font-size: 15px; line-height: 22px; display: flex; flex-direction: column; gap: 16px; }}
.rp-root *, .rp-root *::before, .rp-root *::after {{ box-sizing: border-box; }}
.rp-root p, .rp-root h3, .rp-root h4 {{ margin: 0; padding: 0; }}
.rp-card {{ background: var(--card); border-radius: 14px; box-shadow: var(--shadow); padding: 18px 22px; }}
.rp-lbl {{ font-size: 13px; line-height: 18px; font-weight: 600; color: var(--grey); }}

/* ---------- player bar */
.rp-bar {{ display: flex; flex-wrap: wrap; align-items: flex-end; gap: 14px 18px; }}
/* The select takes the width of its longest option (full "Last uploaded well: <file>"), capped at
   460 px / the bar width; a longer name still shows in full in the tooltip (title) */
.rp-well {{ display: flex; flex-direction: column; gap: 4px; min-width: 180px; flex: 0 1 auto; max-width: 100%; }}
.rp-sel {{ font: inherit; font-size: 15px; color: var(--navy); background: #FFFFFF; border: 1.5px solid #C9CED8;
  border-radius: 10px; padding: 8px 34px 8px 12px; min-height: 42px; width: auto; max-width: min(460px, 100%);
  text-overflow: ellipsis; cursor: pointer;
  appearance: none; background-image: linear-gradient(45deg, transparent 50%, {NAVY} 50%),
  linear-gradient(135deg, {NAVY} 50%, transparent 50%); background-position: calc(100% - 18px) 18px,
  calc(100% - 13px) 18px; background-size: 5px 5px; background-repeat: no-repeat; }}
.rp-sel:hover {{ border-color: var(--navy); }}
.rp-btns {{ display: flex; align-items: center; gap: 6px; padding: 6px; background: #EEF2F6; border-radius: 999px; }}
.rp-b {{ font: inherit; font-size: 15px; font-weight: 600; color: var(--navy); background: #FFFFFF; border: none;
  border-radius: 999px; min-height: 40px; padding: 0 12px; display: inline-flex; align-items: center; gap: 6px;
  cursor: pointer; box-shadow: 0 1px 2px rgba(23, 35, 61, .10); transition: background .15s ease, transform .1s ease; }}
.rp-b:hover {{ background: #E9ECF1; }}
.rp-b:active {{ transform: scale(.97); }}
.rp-b svg {{ flex: none; }}
.rp-b.rp-ico {{ padding: 0; width: 40px; justify-content: center; }}
.rp-play {{ width: 56px; height: 56px; min-height: 56px; padding: 0; justify-content: center; background: var(--accent);
  color: #FFFFFF; box-shadow: 0 2px 10px rgba(31, 58, 95, .35); margin: 0 4px; }}
.rp-play:hover {{ background: #16304F; }}
.rp-speed {{ display: flex; flex-direction: column; gap: 4px; }}
.rp-seg {{ display: inline-flex; background: #EEF2F6; border-radius: 10px; padding: 3px; gap: 2px; }}
.rp-seg button {{ font: inherit; font-size: 15px; font-weight: 600; color: var(--grey); background: transparent;
  border: none; border-radius: 8px; min-height: 34px; padding: 0 11px; cursor: pointer; }}
.rp-seg button:hover {{ color: var(--navy); background: rgba(255, 255, 255, .6); }}
.rp-seg button[aria-pressed="true"] {{ background: #FFFFFF; color: var(--navy); box-shadow: 0 1px 3px rgba(23, 35, 61, .14); }}
.rp-switch {{ display: inline-flex; align-items: center; gap: 10px; cursor: pointer; font-size: 15px; color: var(--navy);
  user-select: none; }}
.rp-copts {{ display: flex; flex-wrap: wrap; align-items: center; gap: 10px 20px; }}
.rp-switch input {{ position: absolute; opacity: 0; width: 1px; height: 1px; }}
.rp-switch .rp-track {{ position: relative; width: 40px; height: 22px; border-radius: 11px; background: #C9CED8;
  transition: background .15s ease; flex: none; }}
.rp-switch .rp-track::after {{ content: ""; position: absolute; top: 3px; left: 3px; width: 16px; height: 16px;
  border-radius: 50%; background: #FFFFFF; transition: transform .15s ease; box-shadow: 0 1px 2px rgba(0, 0, 0, .2); }}
.rp-switch input:checked + .rp-track {{ background: var(--navy); }}
.rp-switch input:checked + .rp-track::after {{ transform: translateX(18px); }}
.rp-switch input:focus-visible + .rp-track {{ outline: 2px solid var(--navy); outline-offset: 2px; }}

/* ---------- UAT C-31: "Watch the replay with" - one choice drives the chart, the key and the score rows */
.rp-method {{ display: flex; flex-direction: column; gap: 6px; margin-top: 14px; }}
.rp-mbtns {{ display: flex; flex-wrap: wrap; gap: 8px; }}
.rp-mbtns button {{ font: inherit; font-size: 14px; font-weight: 600; color: var(--navy); background: #FFFFFF;
  border: 1.5px solid #C9CED8; border-radius: 10px; min-height: 38px; padding: 0 14px; cursor: pointer; }}
.rp-mbtns button:hover {{ border-color: var(--navy); }}
.rp-mbtns button[aria-pressed="true"] {{ background: #E9EEF5; border-color: var(--navy); box-shadow: inset 0 0 0 1px var(--navy); }}
.rp-mbtns button:disabled {{ color: #8A93A3; border-color: #E4E7EC; cursor: not-allowed; }}

/* ---------- scrubber */
.rp-scrub {{ position: relative; margin: 18px 0 0; padding-top: 22px; }}
.rp-range {{ width: 100%; margin: 0; height: 28px; background: transparent; cursor: pointer; -webkit-appearance: none; appearance: none; }}
.rp-range::-webkit-slider-runnable-track {{ height: 8px; border-radius: 4px;
  background: linear-gradient(to right, var(--accent) 0 var(--p, 0%), #DDE3EA var(--p, 0%) 100%); }}
.rp-range::-moz-range-track {{ height: 8px; border-radius: 4px; background: #DDE3EA; }}
.rp-range::-moz-range-progress {{ height: 8px; border-radius: 4px; background: var(--accent); }}
.rp-range::-webkit-slider-thumb {{ -webkit-appearance: none; width: 22px; height: 22px; margin-top: -7px; border-radius: 50%;
  background: #FFFFFF; border: 3px solid var(--accent); box-shadow: 0 1px 4px rgba(23, 35, 61, .25); }}
.rp-range::-moz-range-thumb {{ width: 16px; height: 16px; border-radius: 50%; background: #FFFFFF; border: 3px solid var(--accent); }}
.rp-mark {{ position: absolute; top: 0; transform: translateX(-1px); pointer-events: none; }}
.rp-mark::after {{ content: ""; position: absolute; left: 0; top: 20px; width: 2px; height: 22px; background: var(--green); }}
.rp-mark span {{ position: absolute; left: 0; top: 0; transform: translateX(-50%); white-space: nowrap; font-size: 13px;
  line-height: 18px; font-weight: 600; color: var(--green); }}
.rp-ends {{ display: flex; justify-content: space-between; font-size: 13px; line-height: 18px; color: var(--grey);
  font-family: "IBM Plex Mono", Consolas, monospace; }}
.rp-keys {{ margin-top: 8px !important; font-size: 15px; color: var(--grey); }}
.rp-keys kbd {{ font-family: "IBM Plex Mono", Consolas, monospace; font-size: 13px; padding: 1px 6px; border-radius: 5px;
  background: #EEF2F6; border: 1px solid #DDE3EA; color: var(--navy); }}

/* ---------- UAT C-33: one wide card - the bit (left) and the score table (right) */
.rp-status {{ display: grid; grid-template-columns: 260px minmax(0, 1fr); gap: 12px 32px; align-items: start;
  border-left: 5px solid var(--accent); }}
.rp-small {{ font-size: 13px; line-height: 18px; color: var(--grey); }}
.rp-bitbox {{ display: flex; flex-direction: column; gap: 6px; }}
.rp-bitval {{ font-size: 44px; line-height: 52px; font-weight: 600; color: var(--navy); white-space: nowrap;
  font-variant-numeric: tabular-nums; }}
.rp-bitval small {{ font-size: 20px; font-weight: 400; color: var(--grey); }}
.rp-chips {{ display: flex; flex-wrap: wrap; gap: 6px; }}
.rp-chip {{ display: inline-flex; align-items: center; gap: 6px; padding: 3px 12px; border-radius: 999px; font-size: 13px;
  line-height: 20px; font-weight: 600; background: #ECEEF1; color: var(--navy); transition: background .3s ease, color .3s ease; }}
.rp-chip::before {{ content: ""; width: 8px; height: 8px; border-radius: 50%; background: currentColor; }}
.rp-chip.on {{ background: #E3EFE8; color: var(--green); }}
.rp-chip.warn {{ background: #FBF0DC; color: #8A5A0B; }}
.rp-chip.off {{ background: #ECEEF1; color: #4A5263; }}
/* Reliability chip - inside dark slate, outside grey (never green / amber) */
.rp-chip.in {{ background: #ECEEF1; color: #3B4558; }}
.rp-chip.out {{ background: #ECEEF1; color: {OUT_HATCH}; }}
.rp-relbox {{ margin-top: 8px; padding-top: 10px; border-top: 1px solid #E4E7EC; }}
.rp-ab {{ font-size: 13px; color: var(--grey); text-align: right; }}
.rp-ab b {{ color: var(--blue); font-variant-numeric: tabular-nums; }}

/* ---------- chart + scores */
.rp-chartcard {{ position: relative; padding: 16px 16px 10px; min-width: 0; }}
.rp-chead {{ display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 8px 16px; margin: 0 6px 8px; }}
.rp-chead h3 {{ font-size: 18px; line-height: 26px; font-weight: 600; color: var(--navy); }}
.rp-guide {{ margin: 0 6px 10px; }}
.rp-cwrap {{ position: relative; overflow-x: auto; overflow-y: hidden; }}
.rp-canvas {{ display: block; }}
.rp-tip {{ position: absolute; left: 0; top: 0; z-index: 5; pointer-events: none; background: #FFFFFF; border: 1px solid #C9CED8;
  border-radius: 8px; box-shadow: 0 4px 14px rgba(23, 35, 61, .16); padding: 8px 10px; font-size: 12px; line-height: 17px;
  color: #1A1A1A; width: max-content; max-width: 320px; }}
.rp-tip table {{ border-collapse: collapse; width: 100%; }}
.rp-tip td {{ padding: 0 0 0 12px; font-family: "IBM Plex Mono", Consolas, monospace; text-align: right; white-space: nowrap;
  vertical-align: top; }}
.rp-tip td.k {{ padding: 0; font-family: "IBM Plex Sans", "Segoe UI", sans-serif; text-align: left; color: #4D4D4D;
  white-space: normal; }}
.rp-tip .rel {{ margin-top: 6px; padding-top: 6px; border-top: 1px solid #E4E7EC; white-space: normal; }}
.rp-tip .rel .k {{ color: #4D4D4D; }}
.rp-tip .rel b {{ display: block; font-weight: 600; }}
.rp-tip .rel b.in {{ color: var(--navy); }}
.rp-tip .rel b.out {{ color: #8A5A0B; }}
.rp-tip .rel span {{ display: block; color: #3B4558; overflow-wrap: anywhere; }}
.rp-toast {{ position: absolute; top: 60px; right: 48px; z-index: 4; display: flex; align-items: center; gap: 8px;
  padding: 10px 16px; border-radius: 12px; background: var(--green); color: #FFFFFF; font-size: 15px; font-weight: 600;
  box-shadow: 0 6px 20px rgba(44, 122, 91, .35); opacity: 0; transform: translateY(-8px); pointer-events: none;
  transition: opacity .3s ease, transform .3s ease; }}
.rp-toast.show {{ opacity: 1; transform: none; }}

.rp-metrics {{ min-width: 0; }}
.rp-thead, .rp-row {{ display: grid; grid-template-columns: minmax(170px, 1.3fr) 118px minmax(0, 2fr); gap: 4px 14px;
  align-items: center; }}
.rp-thead {{ font-size: 12px; line-height: 18px; font-weight: 600; letter-spacing: .05em; text-transform: uppercase;
  color: var(--grey); padding-bottom: 6px; border-bottom: 1px solid #E4E7EC; }}
.rp-thead i {{ font-style: normal; text-transform: none; letter-spacing: 0; font-weight: 400; }}
.rp-rows {{ display: flex; flex-direction: column; gap: 4px; padding: 6px 0; }}
.rp-row[hidden] {{ display: none; }}
.rp-row .rl {{ display: flex; align-items: center; gap: 8px; font-size: 14px; color: var(--navy); min-width: 0; }}
.rp-row .rl .sw {{ flex: none; display: inline-block; width: 16px; height: 0; border-top: 3px solid #1A1A1A; }}
.rp-row .now {{ font-family: "IBM Plex Mono", Consolas, monospace; font-size: 14px; font-variant-numeric: tabular-nums; }}
.rp-row .rb {{ display: flex; flex-wrap: nowrap; align-items: center; gap: 8px; min-height: 24px; min-width: 0; }}
.rp-row .bart {{ flex: 1 1 auto; height: 12px; border-radius: 6px; background: #EEF1F5; overflow: hidden; min-width: 40px; }}
.rp-row .bar {{ display: block; height: 100%; border-radius: 6px; background: #B8C2D0; width: 0;
  transition: width .25s ease-out, background-color .3s ease; }}
.rp-row .val {{ flex: none; min-width: 48px; text-align: right; font-family: "IBM Plex Mono", Consolas, monospace;
  font-size: 14px; white-space: nowrap; font-variant-numeric: tabular-nums; }}
.rp-row[data-s="y"] .rb {{ font-size: 13px; color: var(--grey); }}
/* Each bar solid in its prediction's ROP track colour (charts.ERROR_BAR); the lowest error gets only the
   "✓ Best so far" label, never a different fill */
{_ROW_CSS}
.rp-row.is-na .bar {{ border: 0; }}
.rp-row.is-best .rl, .rp-row.is-best .val {{ font-weight: 600; }}
.rp-row .best {{ flex: none; white-space: nowrap; display: none; font-size: 12px; font-weight: 600; color: #FFFFFF; background: var(--navy);
  border-radius: 999px; padding: 1px 9px; }}
.rp-row.is-best .best {{ display: inline-block; }}
.rp-row.is-na .val {{ color: #8A93A3; }}
.rp-foot {{ display: flex; flex-wrap: wrap; justify-content: space-between; gap: 4px 16px; padding-top: 6px;
  border-top: 1px solid #E4E7EC; }}
.rp-wait {{ font-size: 13px; color: var(--navy); }}
.rp-note {{ font-size: 13px; color: var(--grey); }}
.rp-rel {{ display: flex; height: 12px; border-radius: 4px; overflow: hidden; background: #ECEEF1; margin: 6px 0 4px; }}
.rp-rel .in {{ background: {RELI_INSIDE}; width: 0; transition: width .25s ease-out; }}
.rp-rel .out {{ background: {OUT_HATCH}; width: 0; transition: width .25s ease-out; }}
.rp-relleg {{ font-size: 13px; color: var(--grey); }}
.rp-relleg b {{ color: var(--navy); font-variant-numeric: tabular-nums; }}
.rp-relof {{ font-size: 13px; color: var(--grey); margin: 2px 0 0; }}  /* X-5 */

.rp-root button:focus-visible, .rp-root select:focus-visible, .rp-range:focus-visible {{ outline: 2px solid var(--navy); outline-offset: 2px; }}
@media (max-width: 1100px) {{ .rp-status {{ grid-template-columns: minmax(0, 1fr); }} }}
@media (max-width: 700px) {{
  .rp-status {{ grid-template-columns: minmax(0, 1fr); }}
  .rp-b .tx {{ display: none; }}
}}
@media (prefers-reduced-motion: reduce) {{
  .rp-row .bar, .rp-rel .in, .rp-rel .out, .rp-toast, .rp-chip, .rp-b {{ transition: none; }}
}}
@media (forced-colors: active) {{
  .rp-card, .rp-chip, .rp-b {{ border: 1px solid CanvasText; }}
}}
"""

_ICON = ('<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true" '
         'focusable="false">{p}</svg>')
ICONS = dict(
    first=_ICON.format(s=18, p='<path d="M6 5h2v14H6zM20 5v14L9 12z"/>'),
    back=_ICON.format(s=16, p='<path d="M17 5v14L6 12z"/>'),
    play=_ICON.format(s=26, p='<path d="M8 5v14l11-7z"/>'),
    pause=_ICON.format(s=26, p='<path d="M7 5h4v14H7zM13 5h4v14h-4z"/>'),
    fwd=_ICON.format(s=16, p='<path d="M7 5v14l11-7z"/>'),
    last=_ICON.format(s=18, p='<path d="M16 5h2v14h-2zM4 5v14l11-7z"/>'),
)

HTML = f"""<div class="rp-root" data-testid="rp-player">
<section class="rp-card rp-player" aria-label="Replay player">
  <div class="rp-bar">
    <label class="rp-well"><span class="rp-lbl">Choose a well</span><select class="rp-sel" aria-label="Choose a well"></select></label>
    <div class="rp-btns" role="group" aria-label="Playback">
      <button type="button" class="rp-b" data-act="first" aria-label="First depth" title="First depth (Home)">{ICONS["first"]}<span class="tx">First</span></button>
      <button type="button" class="rp-b" data-act="back" aria-label="Step back" title="Step back 10 m (←)">{ICONS["back"]}<span class="tx">Step back</span></button>
      <button type="button" class="rp-b rp-play" data-act="play" aria-label="Play" title="Play / pause (Space)">{ICONS["play"]}</button>
      <button type="button" class="rp-b" data-act="fwd" aria-label="Step forward" title="Step forward 10 m (→)"><span class="tx">Step forward</span>{ICONS["fwd"]}</button>
      <button type="button" class="rp-b" data-act="last" aria-label="Last depth" title="Last depth (End)"><span class="tx">Last</span>{ICONS["last"]}</button>
    </div>
    <div class="rp-speed"><span class="rp-lbl" id="rp-speed-l">Speed</span><div class="rp-seg rp-speeds" role="group" aria-labelledby="rp-speed-l"></div></div>
  </div>
  <div class="rp-method"><span class="rp-lbl" id="rp-method-l">Watch the replay with</span><div class="rp-mbtns" role="group" aria-labelledby="rp-method-l"></div></div>
  <div class="rp-scrub">
    <div class="rp-mark"><span></span></div>
    <input type="range" class="rp-range" aria-label="Bit depth (m)" step="any">
    <div class="rp-ends"><span class="lo"></span><span class="hi"></span></div>
  </div>
  <p class="rp-keys">Keyboard: <kbd>Space</kbd> play / pause · <kbd>←</kbd> <kbd>→</kbd> step 10 m · <kbd>Home</kbd> / <kbd>End</kbd> first / last depth</p>
</section>
<section class="rp-card rp-status" aria-label="At the bit">
  <div class="rp-bitbox">
    <span class="rp-small">Bit depth</span>
    <span class="rp-bitval"><b class="rp-bitnum">–</b> <small>m</small></span>
    <div class="rp-chips"><span class="rp-chip off rp-cal">Calibration off</span><span class="rp-chip rp-relchip">–</span></div>
    <div class="rp-relbox"><span class="rp-small">Drilled depths with all inputs in the typical range</span>
      <div class="rp-rel" role="img" aria-label="Share of drilled depths inside the typical range"><span class="in"></span><span class="out"></span></div>
      <p class="rp-relleg"><b class="pin">–</b> % inside · <b class="pout">–</b> % outside</p>
      <p class="rp-relof"></p><p class="pw-rejbox rp-rejbox" hidden></p></div>
  </div>
  <div class="rp-metrics">
    <div class="rp-thead"><span>Prediction</span><span class="rp-nowh">Now at – m</span><span>Average error so far <i>(lower is better)</i></span></div>
    <div class="rp-rows">
      <div class="rp-row is-na" data-s="y"><span class="rl"><i class="sw"></i><span class="n"></span></span><span class="now">–</span><span class="rb"><span class="bart"><span class="bar"></span></span><span class="val">–</span><span class="best">✓ Best so far</span></span></div>
      <div class="rp-row is-na" data-s="zs"><span class="rl"><i class="sw"></i><span class="n"></span></span><span class="now">–</span><span class="rb"><span class="bart"><span class="bar"></span></span><span class="val">–</span><span class="best">✓ Best so far</span></span></div>
      <div class="rp-row is-na" data-s="ad"><span class="rl"><i class="sw"></i><span class="n"></span></span><span class="now">–</span><span class="rb"><span class="bart"><span class="bar"></span></span><span class="val">–</span><span class="best">✓ Best so far</span></span></div>
      <div class="rp-row is-na" data-s="rl"><span class="rl"><i class="sw"></i><span class="n"></span></span><span class="now">–</span><span class="rb"><span class="bart"><span class="bar"></span></span><span class="val">–</span><span class="best">✓ Best so far</span></span></div>
      <div class="rp-row is-na" data-s="tm"><span class="rl"><i class="sw"></i><span class="n"></span></span><span class="now">–</span><span class="rb"><span class="bart"><span class="bar"></span></span><span class="val">–</span><span class="best">✓ Best so far</span></span></div>
      <div class="rp-row is-na" data-s="em"><span class="rl"><i class="sw"></i><span class="n"></span></span><span class="now">–</span><span class="rb"><span class="bart"><span class="bar"></span></span><span class="val">–</span><span class="best">✓ Best so far</span></span></div>
    </div>
    <div class="rp-foot"><p class="rp-note"></p><p class="rp-wait"></p><p class="rp-ab"></p></div>
  </div>
</section>
<section class="rp-card rp-chartcard" aria-label="ROP prediction vs depth">
  <div class="rp-chead"><h3>ROP prediction vs depth</h3>
    <div class="rp-copts"><label class="rp-switch"><input type="checkbox" role="switch" class="rp-inp"><span class="rp-track"></span><span>Show all drilling inputs</span></label>
    <div class="rp-seg rp-view" role="group" aria-label="Chart view"><button type="button" data-view="well" aria-pressed="true">Whole well</button><button type="button" data-view="follow" aria-pressed="false">Follow the bit</button></div></div></div>
  <div class="rp-guide"></div>
  <div class="rp-cwrap"><canvas class="rp-canvas" role="img" aria-label="Track chart: inputs and ROP against depth, with the bit"></canvas><div class="rp-toast" role="status" aria-live="polite"></div></div>
  <div class="rp-tip" hidden></div>
</section>
</div>"""

JS = r"""
const SANS = '"IBM Plex Sans", "Segoe UI", system-ui, Arial, sans-serif';
const MONO = '"IBM Plex Mono", Consolas, ui-monospace, "Courier New", monospace';
const f2 = v => (v === null || v === undefined || !isFinite(v)) ? '–' : v.toFixed(2);
const f1 = v => (v === null || v === undefined || !isFinite(v)) ? '–' : v.toFixed(1);
const f0 = v => Math.round(v).toFixed(0);
function bisectLeft(a, x) { let lo = 0, hi = a.length; while (lo < hi) { const m = (lo + hi) >> 1; if (a[m] < x) lo = m + 1; else hi = m; } return lo; }
function bisectRight(a, x) { let lo = 0, hi = a.length; while (lo < hi) { const m = (lo + hi) >> 1; if (a[m] <= x) lo = m + 1; else hi = m; } return lo; }
const reduced = () => window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
const esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));

function createPlayer(host) {
  host.querySelectorAll('.rp-root').forEach(n => n.remove());
  const tpl = document.createElement('div');
  tpl.innerHTML = host._rpHTML;
  const root = tpl.firstElementChild;
  host.appendChild(root);
  const $ = s => root.querySelector(s);
  const S = { root, bit: 0, playing: false, speed: 2, inputs: false, rolling: false, showA: true, method: null, follow: false,
              onAt: -1e9, wasOn: false, scrolled: false, endedSent: false, raf: 0, last: 0, D: null, id: null, hover: null,
              toastT: 0, staticKey: '', cache: {} };
  S.el = { sel: $('.rp-sel'), play: $('[data-act="play"]'), speeds: $('.rp-speeds'), inp: $('.rp-inp'), range: $('.rp-range'),
    mark: $('.rp-mark'), markL: $('.rp-mark span'), lo: $('.rp-ends .lo'), hi: $('.rp-ends .hi'), bitnum: $('.rp-bitnum'),
    cal: $('.rp-cal'), rel: $('.rp-relchip'), ab: $('.rp-ab'), guide: $('.rp-guide'), canvas: $('.rp-canvas'),
    wrap: $('.rp-cwrap'), tip: $('.rp-tip'), toast: $('.rp-toast'), card: $('.rp-chartcard'), status: $('.rp-status'),
    view: $('.rp-view'), mbtns: $('.rp-mbtns'), nowh: $('.rp-nowh'), rows: [...root.querySelectorAll('.rp-row')],
    wait: $('.rp-wait'), note: $('.rp-note'), relIn: $('.rp-rel .in'), relOut: $('.rp-rel .out'),
    pinL: $('.rp-relleg .pin'), poutL: $('.rp-relleg .pout'), relof: $('.rp-relof'), rejbox: $('.rp-rejbox') };
  S.row = s => S.el.rows.find(r => r.dataset.s === s);
  S.ctx = S.el.canvas.getContext('2d');
  S.scan = document.createElement('canvas');
  S.sctx = S.scan.getContext('2d');
  S.txt = new Map();
  const setText = (el, s) => { if (S.txt.get(el) !== s) { S.txt.set(el, s); el.textContent = s; } };
  S.setText = setText;

  // ---------------------------------------------------------------- controls
  root.querySelector('.rp-btns').addEventListener('click', e => {
    const b = e.target.closest('button'); if (!b) return;
    act(S, b.dataset.act);
  });
  S.el.speeds.addEventListener('click', e => {
    const b = e.target.closest('button'); if (!b) return;
    S.speed = parseFloat(b.dataset.v); paintSpeeds(S);
  });
  S.el.view.addEventListener('click', e => {
    const b = e.target.closest('button'); if (!b) return;
    S.follow = b.dataset.view === 'follow';
    S.el.view.querySelectorAll('button').forEach(x => x.setAttribute('aria-pressed', String(x === b)));
    S.staticKey = ''; requestDraw(S);
  });
  S.el.inp.addEventListener('change', () => { S.inputs = S.el.inp.checked; root.classList.toggle('rp-wide', S.inputs); layout(S); requestDraw(S); });
  // UAT C-31: one choice of method drives the chart lines, the colour key and the score rows
  S.el.mbtns.addEventListener('click', e => {
    const b = e.target.closest('button'); if (!b || b.disabled) return;
    S.method = b.dataset.m; paintMethod(S); update(S); requestDraw(S);
  });
  S.el.range.addEventListener('input', () => { setBit(S, parseFloat(S.el.range.value)); });
  S.el.range.addEventListener('pointerdown', () => { if (S.playing) pause(S); });
  S.el.sel.addEventListener('change', () => { pause(S); S.el.sel.title = S.el.sel.value; S.setState && S.setState('well', S.el.sel.value); });
  // keyboard: Space / arrows / Home / End anywhere on the page, except while typing in a field
  S.onKey = e => {
    if (!root.isConnected) { document.removeEventListener('keydown', S.onKey); return; }
    if (e.altKey || e.ctrlKey || e.metaKey) return;
    const t = e.target, tag = (t && t.tagName) || '';
    const ours = root.contains(t);
    if (!ours && (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || (t && t.isContentEditable))) return;
    if (ours && tag === 'SELECT') return;
    const k = e.key;
    let a = null;
    if (k === ' ' || k === 'Spacebar') a = 'play';
    else if (k === 'ArrowLeft') a = 'back';
    else if (k === 'ArrowRight') a = 'fwd';
    else if (k === 'Home') a = 'first';
    else if (k === 'End') a = 'last';
    if (!a) return;
    if (!ours && t && t.closest && t.closest('[role="dialog"], [data-testid="stSidebar"]')) return;
    if (a === 'play' && ours && tag === 'INPUT' && t.type === 'checkbox') return;  // Space toggles the switch
    e.preventDefault();
    if (!e.repeat || a !== 'play') act(S, a);
  };
  // Space on a focused button would also click it on key up: Space is play / pause everywhere
  S.onKeyUp = e => {
    if (!root.isConnected) { document.removeEventListener('keyup', S.onKeyUp); return; }
    if ((e.key === ' ' || e.key === 'Spacebar') && root.contains(e.target) && e.target.tagName === 'BUTTON') e.preventDefault();
  };
  document.addEventListener('keydown', S.onKey);
  document.addEventListener('keyup', S.onKeyUp);
  // hover: crosshair and values at the nearest depth
  S.el.canvas.addEventListener('pointermove', e => { const r = S.el.canvas.getBoundingClientRect(); S.hover = { x: e.clientX - r.left, y: e.clientY - r.top, cx: e.clientX, cy: e.clientY }; requestDraw(S); });
  S.el.canvas.addEventListener('pointerleave', () => { S.hover = null; S.el.tip.hidden = true; requestDraw(S); });
  S.ro = new ResizeObserver(() => { if (!root.isConnected) { S.ro.disconnect(); return; } layout(S); requestDraw(S); });
  S.ro.observe(S.el.wrap);
  if (document.fonts && document.fonts.ready) document.fonts.ready.then(() => { S.staticKey = ''; requestDraw(S); });
  return S;
}

// the chosen method (core.replay.METHOD_SERIES): B and Compare need the rolling recalibration (actual ROP)
function paintMethod(S) {
  const D = S.D; if (!D) return;
  if (!S.method || (!D.has_rl && (S.method === 'b' || S.method === 'both'))) S.method = D.has_rl ? 'both' : 'a';
  const ser = D.method_series[S.method];
  S.rolling = ser.includes('rl') && !!D.has_rl;
  S.showA = ser.includes('ad');
  S.el.mbtns.querySelectorAll('button').forEach(b => {
    b.setAttribute('aria-pressed', String(b.dataset.m === S.method));
    b.disabled = !D.has_rl && (b.dataset.m === 'b' || b.dataset.m === 'both');
    b.title = b.disabled ? 'Needs actual ROP in the file.' : '';
  });
  const keys = S.el.guide.querySelector('.cg-keys');
  if (keys) keys.innerHTML = D.keys[S.method];
  for (const r of S.el.rows) {
    const s = r.dataset.s;
    r.hidden = !(s === 'y' || ser.includes(s)) || (s === 'ad' && !D.used) || (s === 'em' && !D.has_em)
      || ((s === 'rl' || s === 'tm') && !D.has_rl);  // rolling and trailing mean always together
  }
  S.staticKey = '';
}

function paintSpeeds(S) {
  S.el.speeds.querySelectorAll('button').forEach(b => b.setAttribute('aria-pressed', String(parseFloat(b.dataset.v) === S.speed)));
}

function load(S, D) {
  S.D = D; S.id = D.id;
  S.bit = D.d_first; S.playing = false; S.endedSent = false; S.scrolled = false; S.wasOn = D.d_first >= D.start; S.onAt = -1e9;
  S.speed = D.speed; S.staticKey = '';
  S.el.sel.innerHTML = D.wells.map(w => `<option title="${esc(w)}"${w === D.well ? ' selected' : ''}>${esc(w)}</option>`).join('');
  S.el.sel.title = D.well;  // full well name as a tooltip, also when the select is narrower than the name
  S.el.speeds.innerHTML = D.speeds.map(v => `<button type="button" data-v="${v}" aria-pressed="false">${v}×</button>`).join('');
  paintSpeeds(S);
  const r = S.el.range; r.min = D.d_first; r.max = D.d_last; r.value = D.d_first;
  const p = 100 * (D.start - D.d_first) / (D.d_last - D.d_first);
  S.el.mark.style.left = `calc(${p}% + ${(0.5 - p / 100) * 22}px)`;  // thumb-corrected position on the track
  S.el.mark.hidden = !(D.start > D.d_first && D.start < D.d_last);
  S.setText(S.el.markL, D.texts.mark);
  S.setText(S.el.lo, `${f0(D.d_first)} m`); S.setText(S.el.hi, `${f0(D.d_last)} m`);
  S.el.guide.innerHTML = D.guide;  // the chart guide of Predict well, closed (C-10, C-34)
  S.el.mbtns.innerHTML = D.methods.map(m => `<button type="button" data-m="${m.key}" aria-pressed="false">${esc(m.label)}</button>`).join('');
  const L = D.labels, T = D.tokens;
  const rowDef = { y: [D.texts.actual, `border-top-color:${T.actual};border-top-width:2px`],
    zs: [L.kpi_zs, `border-top-color:${T.zeroshot};border-top-style:dashed`],
    ad: [L.kpi_ad, `border-top-color:${T.adapted}`],
    rl: [L.kpi_rl, `border-top-color:${D.rl_line.color}`],
    tm: [D.texts.kpi_tm, `border-top-color:${D.tm_line.color};border-top-style:dotted;border-top-width:4px`],
    em: [L.kpi_em, `border-top-color:${T.earlymean};border-top-style:dotted`] };
  for (const r of S.el.rows) {
    const [lab, sw] = rowDef[r.dataset.s];
    r.querySelector('.n').textContent = lab; r.querySelector('.sw').style.cssText = sw;
  }
  // the honest caveat stays with the trailing-mean row (hover); the long paragraph is gone (C-33)
  const tips = D.tips || {};  // UAT C-4: what each prediction is, on hover
  S.row('zs').title = tips.zs || ''; S.row('ad').title = tips.ad || '';
  S.row('tm').title = ((tips.tm || '') + ' ' + D.caveat).trim(); S.row('rl').title = ((tips.rl || '') + ' ' + D.caveat).trim();
  S.row('y').querySelector('.rb').textContent = 'the measured value';
  paintMethod(S);
  S.dArr = Float64Array.from(D.d);
  layout(S); update(S, true);
}

// ---------------------------------------------------------------- playback
function act(S, a) {
  const D = S.D; if (!D) return;
  if (a === 'play') { S.playing ? pause(S) : play(S); return; }
  if (a === 'first') { pause(S); setBit(S, D.d_first); }
  else if (a === 'last') { pause(S); setBit(S, D.d_last); }
  else if (a === 'back') setBit(S, S.bit - D.step_m);
  else if (a === 'fwd') setBit(S, S.bit + D.step_m);
}
function play(S) {
  const D = S.D;
  if (S.bit >= D.d_last) setBit(S, D.d_first);  // Play at the end starts again from the top
  S.playing = true; S.last = 0; paintPlay(S); loop(S);
  // UAT C-34: on the first Play of a well, bring the bit card and the chart into view (they sat below the screen)
  if (!S.scrolled) {
    S.scrolled = true;
    const r = S.el.status.getBoundingClientRect();
    if (r.top > window.innerHeight * 0.5 || r.top < 0) S.el.status.scrollIntoView({ behavior: reduced() ? 'auto' : 'smooth', block: 'start' });
  }
}
function pause(S) { S.playing = false; paintPlay(S); }
function paintPlay(S) {
  const b = S.el.play;
  b.innerHTML = S.playing ? S.icons.pause : S.icons.play;
  b.setAttribute('aria-label', S.playing ? 'Pause' : 'Play');
}
function setBit(S, v) {
  const D = S.D;
  S.bit = Math.min(Math.max(v, D.d_first), D.d_last);
  update(S); requestDraw(S);
}
function loop(S) {
  if (S.raf) return;
  const tick = ts => {
    S.raf = 0;
    if (!S.root.isConnected) return;
    S.needDraw = false;
    if (S.playing) {
      const dt = S.last ? Math.min((ts - S.last) / 1000, 0.1) : 0;
      S.last = ts;
      const nb = Math.min(S.bit + S.D.m_per_s * S.speed * dt, S.D.d_last);
      S.bit = nb;
      if (nb >= S.D.d_last) S.playing = false, paintPlay(S);
      update(S);
    }
    draw(S);
    const fading = performance.now() - S.onAt < 320;
    if (S.playing || fading || S.needDraw) S.raf = requestAnimationFrame(tick);
  };
  S.raf = requestAnimationFrame(tick);
}
function requestDraw(S) { S.needDraw = true; loop(S); }

// ---------------------------------------------------------------- status and scores
function update(S) {
  const D = S.D, bit = S.bit, el = S.el;
  const n = bisectLeft(S.dArr, bit);
  const on = bit >= D.start;
  if (on && !S.wasOn) { S.onAt = reduced() ? -1e9 : performance.now(); if (S.showA) toast(S); }
  if (!on) S.onAt = -1e9;
  S.wasOn = on;
  // range input
  if (document.activeElement !== el.range || S.playing) el.range.value = bit;
  el.range.style.setProperty('--p', (100 * (bit - D.d_first) / (D.d_last - D.d_first)).toFixed(2) + '%');
  el.range.setAttribute('aria-valuetext', `${f0(bit)} m`);
  S.setText(el.bitnum, f0(bit));
  // calibration chip and a, b
  let calCls, calTxt, ab;
  if (!on) {
    calCls = 'rp-chip off rp-cal';
    calTxt = `Calibration off: ${Math.max(1, Math.ceil(D.start - bit))} m to go`;
    ab = `A: a, b not yet available (fitted on ${f0(D.d0)}–${f0(D.start)} m)`;
  } else if (D.used) {
    calCls = 'rp-chip on rp-cal';
    calTxt = `Calibration on since ${f0(D.start)} m`;
    ab = `A: a = <b>${f2(D.a)}</b>, b = <b>${f2(D.b)}</b>${D.b_note ? ' (' + esc(D.b_note) + ')' : ''}`;
  } else {
    calCls = 'rp-chip warn rp-cal';
    calTxt = D.not_used_text;
    ab = 'A: no calibrated prediction for this well.';
  }
  if (el.cal.className !== calCls) el.cal.className = calCls;
  S.setText(el.cal, calTxt);
  if (!S.showA) ab = '';
  if (S.abHTML !== ab) { S.abHTML = ab; el.ab.innerHTML = ab; }
  // values at the bit = the deepest drilled depth (row n - 1); before any depth is drilled, the first depth
  const i = Math.max(n - 1, 0);
  S.setText(el.nowh, `Now at ${f0(bit)} m`);
  const now = { y: n > 0 ? D.rop[i] : null, zs: D.zs[i], ad: on && D.used ? D.ad[i] : null,
    em: on && D.em_value !== null ? D.em_value : null, rl: n > 0 ? D.rl[i] : null, tm: n > 0 ? D.tm[i] : null };
  for (const row of el.rows) S.setText(row.querySelector('.now'), f2(now[row.dataset.s]));
  const ins = D.inside[i] === 1;
  const relCls = ins ? 'rp-chip in rp-relchip' : 'rp-chip out rp-relchip';
  if (el.rel.className !== relCls) el.rel.className = relCls;
  S.setText(el.rel, ins ? 'Inputs inside typical range here' : 'Inputs outside typical range here');
  // scores above the bit (core.replay.metrics_at)
  const c = n > 0 ? D.cum.n[n - 1] : 0;
  const vals = { zs: null, ad: null, em: null, rl: null, tm: null };
  if (c > 0) {
    vals.zs = D.cum.zs[n - 1] / c;
    if (D.cum.ad && on) vals.ad = D.cum.ad[n - 1] / c;
    if (D.cum.em && on) vals.em = D.cum.em[n - 1] / c;
    if (D.cum.rl) vals.rl = D.cum.rl[n - 1] / c;  // Same scored depths above the bit
    if (D.cum.tm) vals.tm = D.cum.tm[n - 1] / c;
  }
  const ser = D.method_series[S.method];  // only the rows of the chosen method (core.replay.best_at)
  for (const s of Object.keys(vals)) if (!ser.includes(s)) vals[s] = null;
  const known = Object.entries(vals).filter(([k, v]) => v !== null);
  const vmax = known.length ? Math.max(...known.map(x => x[1])) : 1;
  const best = known.length > 1 ? known.reduce((a, b) => (b[1] < a[1] ? b : a))[0] : null;
  for (const row of el.rows) {
    const s = row.dataset.s; if (s === 'y') continue;
    const v = vals[s];
    const cls = 'rp-row' + (v === null ? ' is-na' : '') + (s === best ? ' is-best' : '');
    if (row.className !== cls) row.className = cls;
    const w = v === null ? '0%' : (100 * v / vmax).toFixed(1) + '%';
    const bar = row.querySelector('.bar');
    if (bar.style.width !== w) bar.style.width = w;
    const valEl = row.querySelector('.val'), t = v === null ? '–' : f2(v);
    if (S.txt.get(valEl) !== t) { S.txt.set(valEl, t); valEl.textContent = t; }
  }
  el.wait.hidden = c > 0;
  S.setText(el.wait, `Errors are scored below ${f0(D.start)} m. Keep drilling.`);
  S.setText(el.note, c > 0 ? `Errors on ${c} scored depths between ${f0(D.start)} m and the bit.` : '');
  el.note.hidden = c === 0;
  const pin = n > 0 ? 100 * D.cum.inside[n - 1] / n : null;
  S.setText(el.pinL, f1(pin)); S.setText(el.poutL, pin === null ? '–' : f1(100 - pin));
  // X-5: what the percentage is of (the accepted depths above the bit), and the rows never predicted
  S.setText(el.relof, n > 0 ? (n === 1 ? D.texts.relof_one : D.texts.relof_many).replace(/\d+/, String(n)) : '');
  el.rejbox.hidden = !D.rejected; if (D.rejected) S.setText(el.rejbox, D.texts.rejected);
  const wi = pin === null ? '0%' : pin.toFixed(2) + '%', wo = pin === null ? '0%' : (100 - pin).toFixed(2) + '%';
  if (el.relIn.style.width !== wi) el.relIn.style.width = wi;
  if (el.relOut.style.width !== wo) el.relOut.style.width = wo;
  // the end of the well: tell the page once (one history row)
  const atEnd = bit >= D.d_last ? '1' : '0';
  if (document.documentElement.dataset.rpAtEnd !== atEnd) document.documentElement.dataset.rpAtEnd = atEnd;
  if (bit >= D.d_last) {
    if (!S.endedSent) { S.endedSent = true; S.setTrigger && S.setTrigger('ended', D.id); }
  } else S.endedSent = false;
}
function toast(S) {
  const D = S.D, el = S.el.toast;
  el.textContent = D.used ? `Calibration on: a = ${f2(D.a)}, b = ${f2(D.b)}` : D.not_used_text;
  el.classList.add('show');
  clearTimeout(S.toastT);
  S.toastT = setTimeout(() => el.classList.remove('show'), 2600);
}

// ---------------------------------------------------------------- chart layout
function layout(S) {
  const D = S.D; if (!D) return;
  const P = D.preset, sp = D.spacing;
  const avail = Math.max(320, Math.floor(S.el.wrap.clientWidth));
  const nIn = S.inputs ? D.inputs.length : 0;
  const wIn = P.input;
  const fixed = 8 + P.brush + sp + P.axis + sp + nIn * (wIn + sp) + sp + P.rel + 8;
  const wRop = Math.max(S.inputs ? 216 : 140, avail - fixed);
  const tracks = [];
  let x = 8;
  tracks.push({ kind: 'ov', x, w: P.brush }); x += P.brush + sp;
  tracks.push({ kind: 'axis', x, w: P.axis }); x += P.axis + sp;
  for (let k = 0; k < nIn; k++) { tracks.push({ kind: 'in', x, w: wIn, inp: D.inputs[k] }); x += wIn + sp; }
  tracks.push({ kind: 'rop', x, w: wRop }); x += wRop + sp;
  tracks.push({ kind: 'rel', x, w: P.rel }); x += P.rel + 8;
  const L = { W: x, top: 52, H: P.height, tracks };
  L.Ht = L.top + L.H + 40;
  L.rop = tracks.find(t => t.kind === 'rop');
  S.L = L;
  const dpr = window.devicePixelRatio || 1;
  for (const c of [S.el.canvas, S.scan]) { c.width = Math.round(L.W * dpr); c.height = Math.round(L.Ht * dpr); }
  S.el.canvas.style.width = L.W + 'px'; S.el.canvas.style.height = L.Ht + 'px';
  S.dpr = dpr; S.staticKey = '';
}
function domain(S) {
  const D = S.D;
  if (!S.follow) return [D.dmin, D.dmax];
  const span = Math.min(300, D.dmax - D.dmin);
  let lo = S.bit - span / 2;
  lo = Math.min(Math.max(lo, D.dmin), D.dmax - span);
  return [lo, lo + span];
}

// ---------------------------------------------------------------- drawing
function line(ctx, x1, y1, x2, y2) { ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke(); }
// a series as one path, broken at missing values; rows i0..i1 (inclusive); pre / post: extra [value, depth] points
function series(ctx, vals, d, i0, i1, sx, Y, pre, post) {
  ctx.beginPath();
  let pen = false;
  if (pre) { ctx.moveTo(sx(pre[0]), Y(pre[1])); pen = true; }
  for (let i = i0; i <= i1; i++) {
    const v = vals[i];
    if (v === null || v === undefined) { pen = false; continue; }
    const px = sx(v), py = Y(d[i]);
    if (pen) ctx.lineTo(px, py); else { ctx.moveTo(px, py); pen = true; }
  }
  if (post && pen) ctx.lineTo(sx(post[0]), Y(post[1]));
  ctx.stroke();
}
function lerpAt(vals, d, bit) {  // value at the bit between the two neighbouring depths (both known), or null
  const j = bisectRight(d, bit);
  if (j <= 0 || j >= d.length) return null;
  const a = vals[j - 1], b = vals[j];
  if (a === null || b === null) return null;
  const t = (bit - d[j - 1]) / (d[j] - d[j - 1]);
  return a + (b - a) * t;
}

function drawStatic(S, dom) {
  const D = S.D, L = S.L, T = D.tokens, ctx = S.sctx;
  ctx.setTransform(S.dpr, 0, 0, S.dpr, 0, 0);
  ctx.clearRect(0, 0, L.W, L.Ht);
  ctx.fillStyle = T.bg_plot; ctx.fillRect(0, 0, L.W, L.Ht);
  const top = L.top, H = L.H, bot = top + H;
  const Y = d => top + (d - dom[0]) / (dom[1] - dom[0]) * H;
  const grid = [];
  for (let g = Math.ceil(dom[0] / 100) * 100; g <= dom[1]; g += 100) grid.push(g);
  const title = (lines, x, color) => {
    ctx.font = `400 12px ${SANS}`; ctx.fillStyle = color || T.text2; ctx.textAlign = 'left'; ctx.textBaseline = 'alphabetic';
    lines.forEach((s, k) => { if (s) ctx.fillText(s, x, top - 6 - (lines.length - 1 - k) * 14); });
  };
  const xAxis = (tr, ticks, sx, ttl) => {
    ctx.strokeStyle = T.border; ctx.lineWidth = 1;
    line(ctx, tr.x, bot + 0.5, tr.x + tr.w, bot + 0.5);
    ctx.font = `400 12px ${MONO}`; ctx.fillStyle = T.text2; ctx.textBaseline = 'top';
    ticks.forEach(([v, s], k) => {
      const px = Math.round(sx(v)) + 0.5;
      line(ctx, px, bot, px, bot + 4);
      ctx.textAlign = (k === 0 && px - tr.x < 6) ? 'left' : (k === ticks.length - 1 && tr.x + tr.w - px < 6) ? 'right' : 'center';
      ctx.fillText(s, px, bot + 6);
    });
    if (ttl) { ctx.font = `400 12px ${SANS}`; ctx.textAlign = 'center'; ctx.fillText(ttl, tr.x + tr.w / 2, bot + 22); }
  };
  const hGrid = tr => { ctx.strokeStyle = T.rule; ctx.lineWidth = 1; grid.forEach(g => { const y = Math.round(Y(g)) + 0.5; line(ctx, tr.x, y, tr.x + tr.w, y); }); };
  const vGrid = (tr, ticks, sx) => { ctx.strokeStyle = T.rule; ctx.lineWidth = 1; ticks.forEach(([v]) => { const px = Math.round(sx(v)) + 0.5; line(ctx, px, top, px, bot); }); };
  const band = (tr, label) => {  // A's calibration window d0 .. d0 + K, only while A is shown (C-32)
    if (!S.showA) return;
    const y1 = Y(D.band_ticks[0]), y2 = Y(D.band_end);  // X-3b: charts.a_band, as on Predict well
    ctx.fillStyle = T.adapted; ctx.globalAlpha = D.band_opacity; ctx.fillRect(tr.x, y1, tr.w, y2 - y1); ctx.globalAlpha = 1;
    if (label && y2 - y1 > 16) {
      ctx.font = `600 11px ${SANS}`; ctx.fillStyle = T.adapted; ctx.textAlign = 'right'; ctx.textBaseline = 'bottom';
      // charts.a_band_label: the same fit rule as Predict well; a white halo, so it stays readable over a line
      const at = D.texts.a_band.length * D.band_char_px <= tr.w - 12 ? D.texts.a_band : D.texts.a_band_short;
      ctx.strokeStyle = '#FFFFFF'; ctx.lineWidth = 3; ctx.lineJoin = 'round'; ctx.strokeText(at, tr.x + tr.w - 6, y2 - 4);
      ctx.fillText(at, tr.x + tr.w - 6, y2 - 4);
    }
  };
  for (const tr of L.tracks) {
    ctx.save();
    if (tr.kind === 'ov') {
      title(['Overview', 'model', 'ROP'], tr.x);
      ctx.beginPath(); ctx.rect(tr.x, top, tr.w, H); ctx.clip();
      // the overview is always the whole well
      const Yw = d => top + (d - D.dmin) / (D.dmax - D.dmin) * H;
      const sx = v => tr.x + (v - D.ov_dom[0]) / (D.ov_dom[1] - D.ov_dom[0]) * tr.w;
      ctx.strokeStyle = T.zeroshot; ctx.lineWidth = 1;  // the overview shows the model ROP
      series(ctx, D.zs, D.d, 0, D.d.length - 1, sx, Yw);
    } else if (tr.kind === 'axis') {
      title(['', 'Depth', '(m)'], tr.x);
      ctx.font = `400 12px ${MONO}`; ctx.fillStyle = T.text2; ctx.textAlign = 'left'; ctx.textBaseline = 'middle';
      // X-3: ticks at A's calibration band (start and end) while the band is shown; a grid label that would
      // overlap one of them is left out
      const bt = S.showA ? D.band_ticks.filter(v => v >= dom[0] && v <= dom[1]) : [];
      grid.forEach(g => { if (!bt.some(v => Math.abs(Y(v) - Y(g)) < D.band_tick_px)) ctx.fillText(String(g), tr.x + 5, Y(g)); });
      ctx.font = `600 12px ${MONO}`; ctx.fillStyle = T.adapted; ctx.strokeStyle = T.adapted; ctx.lineWidth = 1;
      bt.forEach(v => { const y = Math.round(Y(v)) + 0.5; line(ctx, tr.x + tr.w - 6, y, tr.x + tr.w, y);
                        ctx.fillText(String(v), tr.x + 5, Y(v)); });
    } else if (tr.kind === 'in') {
      const I = tr.inp, sx = v => tr.x + (v - I.dom[0]) / (I.dom[1] - I.dom[0]) * tr.w;
      title(tr.w < D.narrow_title ? I.title_narrow : I.title, tr.x, I.text);
      xAxis(tr, I.ticks, sx);
      ctx.beginPath(); ctx.rect(tr.x, top, tr.w, H); ctx.clip();
      hGrid(tr); vGrid(tr, I.ticks, sx);
      ctx.fillStyle = I.color; ctx.globalAlpha = D.range_opacity;
      const x1 = sx(I.p1), x2 = sx(I.p99); ctx.fillRect(x1, top, x2 - x1, H); ctx.globalAlpha = 1;
      band(tr);
    } else if (tr.kind === 'rop') {
      const sx = v => tr.x + (v - D.rop_dom[0]) / (D.rop_dom[1] - D.rop_dom[0]) * tr.w;
      const ticks = D.rop_ticks.map(v => [v, String(v)]);
      title(['', 'ROP', 'm/h'], tr.x);
      xAxis(tr, ticks, sx, 'ROP (m/h)');
      ctx.beginPath(); ctx.rect(tr.x, top, tr.w, H); ctx.clip();
      hGrid(tr); vGrid(tr, ticks, sx); band(tr, true);
      ctx.strokeStyle = T.evalstart; ctx.lineWidth = 1; ctx.setLineDash(D.dash.ev);
      const ye = Y(D.d0 + D.K); line(ctx, tr.x, ye, tr.x + tr.w, ye); ctx.setLineDash([]);
    } else if (tr.kind === 'rel') {
      title(['', 'Out', 'Fill'], tr.x);
      ctx.beginPath(); ctx.rect(tr.x, top, tr.w, H); ctx.clip();
      hGrid(tr);
      const step = D.hatch_px * (dom[1] - dom[0]) / H, half = tr.w / 2;
      ctx.strokeStyle = T.out_hatch; ctx.lineWidth = 1;  // Orange hatching (Outside typical range), as on Predict well
      for (const [s, e] of D.out) {
        if (e < dom[0] || s > dom[1]) continue;
        ctx.strokeRect(tr.x + 0.5, Y(s) + 0.5, half - 1, Math.max(0, Y(e) - Y(s) - 1));
        ctx.beginPath();
        for (let y = s; y < e; y += step) { ctx.moveTo(tr.x, Y(y)); ctx.lineTo(tr.x + half, Y(Math.min(y + step, e))); }
        ctx.stroke();
      }
      ctx.fillStyle = T.filled;
      for (const [s, e] of D.fill) {
        if (e < dom[0] || s > dom[1]) continue;
        let any = false;
        for (let y = s + step / 2; y < e; y += step) { ctx.beginPath(); ctx.arc(tr.x + tr.w * 0.75, Y(y), 1.7, 0, 2 * Math.PI); ctx.fill(); any = true; }
        if (!any) { ctx.beginPath(); ctx.arc(tr.x + tr.w * 0.75, Y((s + e) / 2), 1.7, 0, 2 * Math.PI); ctx.fill(); }
      }
    }
    ctx.restore();
  }
}

function draw(S) {
  const D = S.D, L = S.L; if (!D || !L) return;
  const T = D.tokens, ctx = S.ctx, bit = S.bit, d = S.dArr;
  const dom = domain(S);
  const key = `${L.W}|${S.inputs}|${S.method}|${dom[0].toFixed(3)}|${dom[1].toFixed(3)}`;
  if (S.staticKey !== key) { drawStatic(S, dom); S.staticKey = key; }
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.clearRect(0, 0, S.el.canvas.width, S.el.canvas.height);
  ctx.drawImage(S.scan, 0, 0);
  ctx.setTransform(S.dpr, 0, 0, S.dpr, 0, 0);
  const top = L.top, H = L.H;
  const Y = v => top + (v - dom[0]) / (dom[1] - dom[0]) * H;
  const n = bisectLeft(d, bit);             // rows above the bit: 0 .. n - 1
  const iA = bisectRight(d, bit) - 1;       // last row with depth <= bit
  const iB = bisectLeft(d, bit);            // first row with depth >= bit
  const v0 = Math.max(0, bisectLeft(d, dom[0]) - 1), v1 = Math.min(d.length - 1, bisectRight(d, dom[1]));
  const on = bit >= D.start;
  const fade = reduced() ? 1 : Math.min(1, Math.max(0, (performance.now() - S.onAt) / 300));
  hoverRow(S, dom);
  for (const tr of L.tracks) {
    if (tr.kind === 'ov') {
      if (S.follow) {  // the shown depth window on the overview strip
        const Yw = v => top + (v - D.dmin) / (D.dmax - D.dmin) * H;
        ctx.fillStyle = T.brush_fill; ctx.globalAlpha = T.brush_opacity;
        ctx.fillRect(tr.x, Yw(dom[0]), tr.w, Yw(dom[1]) - Yw(dom[0])); ctx.globalAlpha = 1;
        ctx.strokeStyle = T.brush_stroke; ctx.lineWidth = 1; ctx.strokeRect(tr.x + 0.5, Yw(dom[0]) + 0.5, tr.w - 1, Yw(dom[1]) - Yw(dom[0]) - 1);
      }
      continue;
    }
    if (tr.kind !== 'in' && tr.kind !== 'rop') continue;
    ctx.save(); ctx.beginPath(); ctx.rect(tr.x, top, tr.w, H); ctx.clip();
    if (tr.kind === 'in') {
      const I = tr.inp, sx = v => tr.x + (v - I.dom[0]) / (I.dom[1] - I.dom[0]) * tr.w;
      const hi = Math.min(n - 1, v1);
      ctx.strokeStyle = I.color; ctx.lineWidth = D.input_width;
      if (hi >= v0) series(ctx, I.v, d, v0, hi, sx, Y);
      ctx.lineWidth = 1;
      for (const i of I.filled) { if (i >= n) break; if (i < v0 || i > v1) continue; ctx.beginPath(); ctx.arc(sx(I.median), Y(d[i]), 2.25, 0, 2 * Math.PI); ctx.stroke(); }
      ctx.strokeStyle = T.evalstart; ctx.setLineDash(D.dash.ev);
      const ye = Y(D.d0 + D.K); line(ctx, tr.x, ye, tr.x + tr.w, ye); ctx.setLineDash([]);
    } else {
      const sx = v => tr.x + (v - D.rop_dom[0]) / (D.rop_dom[1] - D.rop_dom[0]) * tr.w;
      // actual ROP: above the bit only
      const hi = Math.min(n - 1, v1);
      ctx.strokeStyle = T.actual; ctx.lineWidth = 1;
      if (hi >= v0) series(ctx, D.rop, d, v0, hi, sx, Y);
      // a prediction: full opacity above the bit, lighter below it, joined at the bit
      const pred = (vals, marks, alpha) => {
        const vb = lerpAt(vals, d, bit), pt = vb === null ? null : [vb, bit];
        const a0 = Math.max(v0, 0), a1 = Math.min(iA, v1), b0 = Math.max(iB, v0), b1 = v1;
        for (const [part, op] of [['above', 1], ['below', D.below]]) {
          for (const m of marks) {
            ctx.strokeStyle = m.color; ctx.lineWidth = m.width; ctx.setLineDash(m.dash || []); ctx.lineCap = 'butt';
            ctx.globalAlpha = op * alpha;
            if (part === 'above' && a1 >= a0) series(ctx, vals, d, a0, a1, sx, Y, null, pt);
            if (part === 'below' && b1 >= b0) series(ctx, vals, d, b0, b1, sx, Y, pt, null);
          }
        }
        ctx.globalAlpha = 1; ctx.setLineDash([]);
      };
      // UAT C-32: B's window, the last W m just above the bit, moving down with it
      if (S.rolling && D.has_rl && bit > D.dmin) {
        const yT = Y(Math.max(bit - D.window_m, D.dmin)), yB = Y(bit);
        ctx.fillStyle = D.rl_line.color; ctx.globalAlpha = 0.16; ctx.fillRect(tr.x, yT, tr.w, yB - yT); ctx.globalAlpha = 1;
        ctx.font = `600 11px ${SANS}`; ctx.fillStyle = '#00684B'; ctx.textAlign = 'right'; ctx.textBaseline = 'bottom';
        ctx.fillText(D.texts.b_band, tr.x + tr.w - 6, yT - 3);
      }
      pred(D.zs, [{ color: T.zeroshot, width: D.zs_width, dash: D.dash.zs }], 1);
      if (S.showA && on && D.used) pred(D.ad, [{ color: T.adapted, width: 2 }], fade);
      if (S.showA && on && D.em_value !== null) {  // simple baseline from d0 + K down
        ctx.strokeStyle = T.earlymean; ctx.lineWidth = 1.5; ctx.setLineDash(D.dash.em); ctx.globalAlpha = fade;
        const x = sx(D.em_value); line(ctx, x, Y(D.start), x, Y(D.dmax));
        ctx.setLineDash([]); ctx.globalAlpha = 1;
      }
      // Rolling recalibration and trailing mean, both, only on the scored depths ABOVE the bit (rows
      // 0 .. n - 1, depth < bit; D.rl / D.tm are null on the other depths); nothing below the bit
      const hiRl = Math.min(n - 1, v1);
      if (S.rolling && D.has_rl && hiRl >= v0) {
        ctx.strokeStyle = D.rl_line.color; ctx.lineWidth = D.rl_line.width; ctx.setLineDash([]);
        series(ctx, D.rl, d, v0, hiRl, sx, Y);
        ctx.strokeStyle = D.tm_line.color; ctx.lineWidth = D.tm_line.width; ctx.setLineDash(D.tm_line.dash);
        ctx.lineCap = D.tm_line.cap || 'butt';  // round dots (C-11)
        series(ctx, D.tm, d, v0, hiRl, sx, Y);
        ctx.setLineDash([]); ctx.lineCap = 'butt';
      }
    }
    // the hover crosshair and the bit
    if (S.hoverRow !== undefined && S.hoverRow !== null) {
      ctx.strokeStyle = T.crosshair; ctx.lineWidth = 1; const yh = Math.round(Y(d[S.hoverRow])) + 0.5; line(ctx, tr.x, yh, tr.x + tr.w, yh);
    }
    ctx.strokeStyle = T.bitline; ctx.lineWidth = 2; const yb = Y(bit); line(ctx, tr.x, yb, tr.x + tr.w, yb);
    ctx.restore();
  }
  // bit label at the right of the ROP track
  const R = L.rop, yb = Y(bit);
  ctx.font = `600 12px ${SANS}`; ctx.fillStyle = T.text; ctx.textAlign = 'right'; ctx.textBaseline = 'bottom';
  ctx.fillStyle = 'rgba(255,255,255,0.85)';
  const lab = `Bit ${f0(bit)} m`, tw = ctx.measureText(lab).width;
  ctx.fillRect(R.x + R.w - 4 - tw - 3, yb - 2 - 15, tw + 6, 15);
  ctx.fillStyle = T.text; ctx.fillText(lab, R.x + R.w - 4, yb - 2);
  hoverTip(S);
}

function hoverRow(S, dom) {  // the depth row under the pointer (inputs and ROP tracks), or null
  const L = S.L, h = S.hover, d = S.dArr;
  S.hoverRow = null;
  if (!h || h.y < L.top || h.y > L.top + L.H) return;
  if (!L.tracks.some(t => (t.kind === 'in' || t.kind === 'rop') && h.x >= t.x && h.x <= t.x + t.w)) return;
  const dep = dom[0] + (h.y - L.top) / L.H * (dom[1] - dom[0]);
  let j = bisectLeft(d, dep); if (j >= d.length) j = d.length - 1;
  if (j > 0 && Math.abs(d[j - 1] - dep) < Math.abs(d[j] - dep)) j -= 1;
  S.hoverRow = j;
}

function hoverTip(S) {
  const D = S.D, L = S.L, h = S.hover, tip = S.el.tip, d = S.dArr, j = S.hoverRow;
  if (j === null || j === undefined) { tip.hidden = true; return; }
  const above = d[j] < S.bit, on = S.bit >= D.start;
  const u = (v, unit) => v === '–' ? '–' : `${v} ${unit}`;
  const rows = [['Depth', `${f0(d[j])} m`]];
  for (const I of D.inputs) rows.push([I.name, above && I.v[j] !== null ? `${I.v[j].toFixed(2)} ${I.unit}` : '–', I.text]);
  rows.push(['Actual ROP', above ? u(f2(D.rop[j]), 'm/h') : '–']);
  rows.push([D.labels.kpi_zs, u(f2(D.zs[j]), 'm/h')]);
  const cal = on && D.used && D.ad[j] !== null;
  if (S.showA) rows.push([D.labels.kpi_ad, cal ? u(f2(D.ad[j]), 'm/h') : '–']);
  // X-7: the Baseline row where its line is drawn (A shown, bit past d0 + K, from d0 + K down)
  if (S.showA && on && D.em_value !== null) rows.push([D.labels.kpi_em, d[j] >= D.start ? u(f2(D.em_value), 'm/h') : '–']);
  if (S.rolling && D.has_rl) {  // Drilled depths only
    rows.push([D.labels.kpi_rl, above && D.rl[j] !== null ? u(f2(D.rl[j]), 'm/h') : '–']);
    rows.push([D.texts.kpi_tm, above && D.tm[j] !== null ? u(f2(D.tm[j]), 'm/h') : '–']);
  }
  // reliability: short status first, then the details (inputs outside, filled values, unusual combinations)
  const ins = D.inside[j] === 1;
  const parts = String(D.flag[j] || '').split('; ').map(x => x.replace(/^Outside typical range: /, ''))
    .filter(x => x && x !== 'Inside the typical range');
  let rel = `<div class="rel"><span class="k">Reliability</span><b class="${ins ? 'in' : 'out'}">${ins ? 'Inside typical range' : 'Outside typical range'}</b>`
    + parts.map(x => `<span>${esc(x)}</span>`).join('') + '</div>';
  const note = S.showA && !cal && d[j] < D.start ? `<div class="rel"><span>Calibration applies below the first ${D.K} m.</span></div>` : '';
  tip.innerHTML = '<table>' + rows.map(([k, v, c]) => `<tr><td class="k"${c ? ` style="color:${c}"` : ''}>${esc(k)}</td><td>${esc(v)}</td></tr>`).join('') + '</table>' + note + rel;
  tip.hidden = false;
  // keep the whole tooltip inside the chart card and the window: left of the cursor near the right edge, above it
  // near the bottom
  const card = S.el.card.getBoundingClientRect(), tw = tip.offsetWidth, th = tip.offsetHeight;
  const px = h.cx - card.left, py = h.cy - card.top;
  const right = Math.min(card.width, window.innerWidth - card.left) - 4;
  const bottom = Math.min(card.height, window.innerHeight - card.top) - 4, topMin = Math.max(4, 4 - card.top);
  let x = px + 16; if (x + tw > right) x = px - tw - 16;
  x = Math.max(4, Math.min(x, right - tw));
  let y = py + 12; if (y + th > bottom) y = py - th - 12;
  y = Math.max(topMin, Math.min(y, bottom - th));
  tip.style.transform = `translate(${Math.round(x)}px, ${Math.round(y)}px)`;
}

export default function (component) {
  const { parentElement, data, setStateValue, setTriggerValue } = component;
  const host = parentElement;
  host._rpHTML = data.html;
  let S = host._rp;
  if (!S || !host.contains(S.root)) {
    const keep = S ? { inputs: S.inputs, follow: S.follow, method: S.method } : null;
    S = host._rp = createPlayer(host);
    S.icons = data.icons;
    if (keep) { S.inputs = keep.inputs; S.follow = keep.follow; S.method = keep.method; }
  }
  S.icons = data.icons;
  S.setState = setStateValue; S.setTrigger = setTriggerValue;
  if (S.id !== data.p.id) {
    const keepIn = S.inputs;
    load(S, data.p);
    S.inputs = keepIn; S.el.inp.checked = keepIn; S.root.classList.toggle('rp-wide', keepIn);
    layout(S); paintPlay(S); requestDraw(S);
  }
}
""".replace("{OUT_HATCH}", OUT_HATCH)  # the Outside-typical-range orange (core.charts.OUTSIDE_COLOR)

_component = st.components.v2.component("rop_replay_player", html="<div></div>", css=CSS, js=JS,
                                        isolate_styles=False)


def player(payload, wells, well, run_id, key="rp_player"):
    """Mount the player. Returns the component result: state "well" (the well picked in the player) and trigger
    "ended" (the run id, once, when the bit reaches the end of the well)."""
    p = dict(payload, wells=list(wells), well=well, id=run_id)
    with st.container(key="rp_player_box"):
        return _component(key=key, data={"p": p, "html": HTML, "icons": {"play": ICONS["play"], "pause": ICONS["pause"]}},
                          default={"well": well}, on_well_change=lambda: None, on_ended_change=lambda: None)

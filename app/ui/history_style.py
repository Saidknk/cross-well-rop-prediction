"""History page styling only. Injected by app_pages/history.py after the Predict well
CSS (ui/predict_style.py), whose hero, cards and "Which prediction was closest?" bars this page reuses as they are.
Class names use the "hs-" prefix and container keys "hs_". No "<" inside the style text (UT-37 / UT-43)."""
from ui.home_style import AMBER, BLUE, CARD, GREEN, GREY, NAVY, ACCENT
from ui.predict_style import SHADOW

TYPE_COLOR = {"predict": BLUE, "single": GREY, "replay": GREEN}
TYPE_TINT = {"predict": "#E7EEF6", "single": "#ECEEF1", "replay": "#E3EFE8"}
TYPE_TEXT = {"predict": "#24578B", "single": "#3B4558", "replay": "#22634A"}

_chips = "\n".join(
    f".hs-type.{t} {{ background: {TYPE_TINT[t]}; color: {TYPE_TEXT[t]}; }} .hs-type.{t}::before {{ background: {TYPE_COLOR[t]}; }}"
    for t in TYPE_COLOR)
# filter pills: All, Predict well, Single point, Replay (in this order) get a coloured dot
_pills = "\n".join(
    f'.st-key-hs_filter [data-testid="stButtonGroup"] button:nth-of-type({i + 2})::before {{ background: {TYPE_COLOR[t]}; }}'
    for i, t in enumerate(("predict", "single", "replay")))

CSS = f"""<style>
/* ---------- hero: Predict well's pw_hero card, buttons on the right */
.st-key-hs_actions {{ gap: 10px !important; flex-wrap: wrap !important; margin-top: 12px; }}
.st-key-hs_actions button {{ padding: 0 18px !important; white-space: nowrap; }}
.st-key-hs_actions button {{ border-radius: 10px !important; min-height: 42px; background: #FFFFFF !important; }}
.st-key-hs_actions button p {{ font-size: 15px !important; font-weight: 600 !important; }}
.st-key-hs_dl button {{ border: 1.5px solid {NAVY} !important; color: {NAVY} !important; }}
.st-key-hs_dl button:hover {{ background: {NAVY} !important; }}
.st-key-hs_dl button:hover p, .st-key-hs_dl button:hover [data-testid="stIconMaterial"] {{ color: #FFFFFF !important; }}
.st-key-hs_del button {{ border: 1.5px solid {ACCENT} !important; color: {ACCENT} !important; }}  /* Navy, no red */
.st-key-hs_del button p, .st-key-hs_del button [data-testid="stIconMaterial"] {{ color: {ACCENT} !important; }}
.st-key-hs_del button:hover {{ background: #EAF0F7 !important; }}
.st-key-hs_del button:disabled {{ opacity: .45; }}

/* ---------- overview strip */
.hs-stats {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)) minmax(0, 1.6fr); gap: 16px; margin: 6px 0 4px; }}
.hs-stat {{ background: {CARD}; border-radius: 14px; box-shadow: {SHADOW}; padding: 16px 18px; min-width: 0; }}
.hs-stat .k {{ font-size: 13px; line-height: 18px; font-weight: 600; letter-spacing: .05em; text-transform: uppercase; color: {GREY}; }}
.hs-stat .v {{ display: block; font-size: 26px; line-height: 34px; font-weight: 600; color: {NAVY}; margin: 4px 0 2px; }}
.hs-stat .v small {{ font-size: 16px; font-weight: 400; color: {GREY}; }}
.hs-stat .s {{ display: block; font-size: 15px; line-height: 22px; color: {GREY}; }}
.hs-stat .v.t {{ font-size: 20px; line-height: 28px; }}
.hs-stat .row {{ display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px; }}
.hs-stat.ok {{ border-top: 4px solid {GREEN}; }}
.hs-stat.warn {{ border-top: 4px solid {AMBER}; }}
.hs-ok {{ color: {GREEN}; font-size: 18px; line-height: 26px; font-weight: 600; margin: 6px 0 2px; }}
.hs-warn {{ color: #8A5A0B; font-size: 18px; line-height: 26px; font-weight: 600; margin: 6px 0 2px; }}

/* ---------- chips and pills */
.hs-type {{ display: inline-flex; align-items: center; gap: 6px; padding: 2px 10px; border-radius: 999px; font-size: 14px;
  line-height: 20px; font-weight: 600; white-space: nowrap; }}
.hs-type::before {{ content: ""; width: 8px; height: 8px; border-radius: 50%; }}
{_chips}
.hs-pill {{ display: inline-flex; align-items: center; gap: 4px; padding: 2px 10px; border-radius: 999px; font-size: 14px;
  line-height: 20px; font-weight: 600; white-space: nowrap; }}
.hs-pill.ok {{ background: #E3EFE8; color: {GREEN}; }}
.hs-pill.warn {{ background: #FBF0DC; color: #8A5A0B; }}
.hs-pill.rej {{ background: #FDECEA; color: #C62828; border: 1px solid rgba(198, 40, 40, .25); }}  /* X-5: rows rejected as Not valid */
.hs-pill.grey {{ background: #ECEEF1; color: #4A5263; }}

/* ---------- filter bar */
.st-key-hs_filters {{ background: {CARD}; border-radius: 14px; box-shadow: {SHADOW}; padding: 12px 18px !important; margin-top: 8px; }}
.st-key-hs_filter [data-testid="stButtonGroup"] button {{ border-radius: 999px !important; min-height: 36px; }}
.st-key-hs_filter [data-testid="stButtonGroup"] button p {{ font-size: 15px !important; font-weight: 600; }}
.st-key-hs_filter [data-testid="stButtonGroup"] button::before {{ content: ""; width: 8px; height: 8px; border-radius: 50%;
  margin-right: 6px; background: transparent; }}
.st-key-hs_filter [data-testid="stButtonGroup"] button:nth-of-type(1)::before {{ display: none; }}
{_pills}
/* one line of filter chips on wide screens; they wrap only below 1100 px */
@media (min-width: 1100px) {{
  .st-key-hs_filter [data-testid="stButtonGroup"], .st-key-hs_filter [data-testid="stButtonGroup"] > div {{ flex-wrap: nowrap !important; }}
  .st-key-hs_filter [data-testid="stButtonGroup"] button {{ white-space: nowrap; flex: none; }}
}}

/* ---------- run cards */
[class*="st-key-hsrun_"] {{ background: {CARD}; border-radius: 14px; box-shadow: {SHADOW}; padding: 12px 16px 16px !important;
  border: 2px solid transparent; transition: border-color .15s ease, box-shadow .15s ease; }}
[class*="st-key-hsrun_"]:hover {{ box-shadow: 0 0 0 1px #E4E7EC, 0 4px 10px rgba(23, 35, 61, .10), 0 12px 28px rgba(23, 35, 61, .08); }}
[class*="st-key-hsrun_"][class*="_sel"] {{ border-color: {ACCENT}; background: #F5F8FC; }}
/* The range badge on its own row, fully inside the card (16 px card padding below it) */
.hs-pillrow {{ display: flex; flex-wrap: wrap; align-items: center; gap: 6px; margin: 2px 0 8px !important; padding: 0 0 2px; }}
.hs-num {{ font-size: 17px; line-height: 24px; font-weight: 600; color: {NAVY}; font-variant-numeric: tabular-nums; }}
.hs-when {{ font-size: 15px; line-height: 20px; color: {NAVY}; white-space: nowrap; }}
.hs-sess {{ font-size: 13px; line-height: 18px; color: {GREY}; }}
.hs-file {{ font-size: 15px; line-height: 22px; font-weight: 600; color: {NAVY}; overflow-wrap: anywhere; margin: 0 0 2px !important; }}
.hs-errs {{ display: flex; flex-wrap: wrap; align-items: baseline; gap: 2px 0; font-size: 15px; line-height: 24px; color: {NAVY}; margin: 0 0 4px !important; }}
.hs-errs > span {{ white-space: nowrap; }}
/* "Model 41.67 m/h · Calibrated 37.76 m/h · Baseline 32.64 m/h": a separator before every value, clipped at the start
   of each line (the wrapper hides what lies left of it), so a wrapped line never starts with "·" */
.hs-errw {{ overflow: hidden; }}
.hs-errs {{ column-gap: 0; margin-left: -20px !important; }}
.hs-errs > span {{ position: relative; margin-left: 20px; }}
.hs-errs > span::before {{ content: "·"; position: absolute; left: -13px; color: #8A93A3; }}
.hs-errs b {{ font-variant-numeric: tabular-nums; }}
.hs-errs .u {{ color: {GREY}; font-size: 14px; padding-left: 3px; }}
.hs-errs .na {{ color: {GREY}; }}
.hs-big {{ display: block; font-size: 24px; line-height: 32px; font-weight: 600; color: {NAVY}; margin: 0 0 4px !important; font-variant-numeric: tabular-nums; }}
.hs-big small {{ font-size: 15px; font-weight: 400; color: {GREY}; }}
[class*="st-key-hsview_"] {{ align-items: flex-end; }}
[class*="st-key-hsview_"] button, [class*="st-key-hsview_"] button p {{ white-space: nowrap; }}
.st-key-hs_filters input {{ font-size: 15px !important; }}
/* the error bars of Predict well, stacked (label above the bar) in the narrower details panel */
.st-key-pwc_hs_detail [class*="st-key-pwerr_"] [data-testid="stMetric"] > div {{ grid-template-columns: minmax(0, 1fr); row-gap: 2px; }}
[class*="st-key-hsview_"] button p {{ font-size: 15px !important; font-weight: 600 !important; color: {BLUE} !important; }}
/* X-4: Sort by / Rank by / Show above the run list (they wrap on a narrow list column) */
.st-key-hs_sort {{ flex-wrap: wrap; row-gap: 8px; margin-bottom: 4px; }}
.hs-shown {{ margin: 4px 0 0; }}

/* ---------- run details panel (Predict well card look via pwc_ key) */
.hs-dhead {{ display: flex; flex-wrap: wrap; align-items: center; gap: 6px 10px; margin: 0 0 4px !important; }}
.hs-dhead .hs-num {{ font-size: 22px; line-height: 30px; }}
.hs-dsub {{ font-size: 15px !important; color: {GREY}; margin: 0 0 12px !important; }}
.hs-sec {{ font-size: 16px !important; line-height: 24px !important; font-weight: 600; color: {NAVY}; margin: 14px 0 6px !important; }}
.hs-mt {{ width: 100%; border-collapse: collapse; font-size: 15px; color: {NAVY}; margin: 2px 0 6px; }}
.hs-mt th {{ font-size: 13px; font-weight: 600; color: {GREY}; text-align: right; padding: 6px 8px; border-bottom: 1px solid #DDE3EA; }}
.hs-mt th:first-child, .hs-mt td:first-child {{ text-align: left; }}
.hs-mt td {{ padding: 7px 8px; text-align: right; border-bottom: 1px solid #EDF0F4; font-variant-numeric: tabular-nums; }}
.hs-mt td.best {{ color: {NAVY}; font-weight: 700; background: #ECEEF1; }}
.st-key-pwc_hs_detail {{ position: sticky; top: 72px; }}
.hs-empty-t {{ font-size: 20px !important; line-height: 28px !important; font-weight: 600; color: {NAVY}; margin: 0 0 4px !important; }}
.st-key-hs_empty_links a {{ border-radius: 10px !important; background: {ACCENT}; padding: 6px 14px; }}
.st-key-hs_empty_links a p, .st-key-hs_empty_links a span {{ color: #FFFFFF !important; font-weight: 600 !important; }}
/* ---------- five predictions, no overlapping or cut-off text */
/* run card: one header line (run, type, time, session) that wraps cleanly, then the file and the values */
.hs-top {{ display: flex; flex-wrap: wrap; align-items: center; gap: 4px 10px; margin: 0 0 6px !important; }}
.hs-top .hs-when {{ white-space: nowrap; }}
.hs-top .hs-sess {{ white-space: nowrap; }}
[class*="st-key-hsrun_"] [data-testid="stColumn"] {{ min-width: 0; }}
[class*="st-key-hsview_"] button {{ padding-left: 4px !important; padding-right: 4px !important; }}
/* reproducible card: the repeated values, one per chip-like item, wrapping */
.hs-repv {{ display: flex; flex-wrap: wrap; gap: 2px 14px; margin-top: 4px; font-size: 15px; line-height: 22px; color: {NAVY}; }}
.hs-repv > span {{ white-space: nowrap; }}
.hs-repv b {{ font-variant-numeric: tabular-nums; }}
.hs-repv .u {{ color: {GREY}; font-size: 14px; }}
/* filter bar: type pills | search */
.st-key-hs_search {{ min-width: 0; }}
.st-key-hs_search input::placeholder {{ text-overflow: clip; }}
/* UAT C-36: "Show: This session | All sessions" above the cards */
.st-key-hs_scope {{ gap: 12px !important; margin: 4px 0 -4px; }}
.st-key-hs_scope label p {{ white-space: nowrap; font-size: 15px !important; }}
.hs-scope-note {{ margin: 0 !important; font-size: 13.5px !important; color: {GREY}; }}
/* UAT C-39: five small error boxes in a well run card, the best one green with ✓ */
.hs-errh {{ margin: 2px 0 4px !important; font-size: 12.5px !important; line-height: 18px !important; color: {GREY}; }}
.hs-boxes {{ display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 4px; margin-bottom: 6px; }}
.hs-box {{ display: flex; flex-direction: column; padding: 3px 6px; border-radius: 8px; background: #F3F5F8;
  border: 1px solid #E4E7EC; min-width: 0; }}
.hs-box .n {{ font-size: 11.5px; line-height: 16px; color: {GREY}; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
.hs-box b {{ font-family: "IBM Plex Mono", Consolas, monospace; font-size: 13px; line-height: 20px; color: {NAVY};
  white-space: nowrap;
  font-variant-numeric: tabular-nums; }}
.hs-box.best {{ background: #E3EFE8; border-color: {GREEN}; }}
.hs-box.best .n {{ color: #1F5A42; font-weight: 600; }}
/* UAT C-37 / C-38: the one reliability badge and the inputs table of a single point */
.hs-badge {{ margin: 6px 0 10px !important; padding: 8px 12px; border-radius: 8px; font-size: 14px !important;
  line-height: 20px !important; }}
.hs-badge.warn {{ background: #FBF0DC; color: #6B4508; border-left: 4px solid #B26B00; }}
.hs-badge.ok {{ background: #E3EFE8; color: #1F5A42; }}
.hs-badge.grey {{ background: #ECEEF1; color: #3B4558; }}
.hs-in td.r, .hs-in th.r {{ text-align: right; font-family: "IBM Plex Mono", Consolas, monospace; white-space: nowrap; }}
.hs-in tr.out td {{ background: #FBF0DC; color: #6B4508; font-weight: 600; }}
/* details panel: shorter bars, so the value and "✓ Best" always fit beside the longest bar */
.st-key-pwc_hs_detail [class*="st-key-pwerr_"] [data-testid="stMetricValue"]::before {{ width: calc(var(--w, 0%) * 0.45); }}
.st-key-pwc_hs_detail [class*="st-key-pwerr_"][class*="_na"] [data-testid="stMetricValue"] p {{ color: {GREY} !important;
  font-size: 15px !important; font-weight: 400; }}
.hs-mt td:first-child {{ white-space: nowrap; }}
.hs-mt td.na {{ text-align: left; color: {GREY}; font-style: italic; }}
.hs-data {{ margin: 4px 0 8px !important; }}
.hs-errs .na {{ font-style: italic; }}
@media (max-width: 1100px) {{ .hs-stats {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
  .st-key-pwc_hs_detail {{ position: static; }}
  /* list and details stacked: the details of the selected run first, then the list */
  [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"] .st-key-pwc_hs_detail) {{ flex-wrap: wrap !important; }}
  [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"] .st-key-pwc_hs_detail) > [data-testid="stColumn"] {{
    flex: 1 1 100% !important; width: 100% !important; min-width: 100% !important; }}
  [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"] .st-key-pwc_hs_detail) > [data-testid="stColumn"]:has(.st-key-pwc_hs_detail) {{
    order: -1; }}
  /* filter bar: pills, then the search, each across the bar */
  .st-key-hs_filters [data-testid="stHorizontalBlock"] {{ flex-wrap: wrap !important; }}
  .st-key-hs_filters [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {{ flex: 1 1 100% !important;
    width: 100% !important; min-width: 100% !important; }} }}
@media (max-width: 640px) {{ .hs-stats {{ grid-template-columns: minmax(0, 1fr); }} }}
@media (prefers-reduced-motion: reduce) {{ [class*="st-key-hsrun_"] {{ transition: none; }} }}
@media (forced-colors: active) {{ [class*="st-key-hsrun_"], .hs-stat, .hs-type, .hs-pill {{ border: 1px solid CanvasText; }} }}
</style>"""

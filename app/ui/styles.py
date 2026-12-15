"""Colours and CSS of the shared Streamlit layer (the pages and tests import it through
ui.common): the UI palette, the sidebar page icons
and colours, the KPI colours, the tooltip colours, the page CSS (inject_css) and the field outlines."""
import sys

sys.dont_write_bytecode = True  # never write bytecode next to scripts_v3

import streamlit as st  # noqa: E402

from core import charts, loading  # noqa: E402


# ------------------------------------------------------------------ CSS (minimal)
# ------------------------------------------------------------------ tokens
# Desk analysis tool: one brand accent, white cards on a light page, semantic red / amber for errors and warnings. The
# chart colours (series, input variables, Out strip) are unchanged. Contrast pairs: E2E_REPORT.
UI = dict(accent="#1F3A5F", accent_tint="#EAF0F7", page="#F5F7FA", card="#FFFFFF", card_border="#E4E7EC",
          text="#1A1A1A", text2="#4D4D4D", error="#C62828", error_text="#B71C1C",
          error_bg="#FDECEA", amber="#B26A00", amber_text="#9A5B00", amber_bg="#FFF4E0", stale_bg="#F1F3F5",
          tint="#F0F3F7")  # cool scheme - page #F5F7FA, card border #E4E7EC, tint = table headers

# One Material Symbol per page, used in the sidebar (app.py) and wherever a card links to the page (Home "What you can
# do" and "Recent runs"), so a page has the same icon everywhere.
PAGE_ICONS = {"home": "home", "predict_well": "query_stats", "single_point": "pin_drop", "replay": "timeline",
              "history": "manage_history", "model_limitations": "fact_check"}


def page_material(page):
    """The page's icon in Streamlit's ":material/name:" form (st.Page)."""
    return f":material/{PAGE_ICONS[page]}:"


def page_icon(page, size=24):
    """The page's icon as inline HTML: the same Material Symbol from the font Streamlit bundles (no download)."""
    return f'<span class="rop-msym" aria-hidden="true" style="font-size:{size}px">{PAGE_ICONS[page]}</span>'


def _primary_color():
    """The app's primary colour, read from app/.streamlit/config.toml ([theme] primaryColor)."""
    import tomllib
    cfg = tomllib.loads((loading.APP_DIR / ".streamlit" / "config.toml").read_text(encoding="utf-8"))
    return cfg["theme"]["primaryColor"]


def _tint(hex_color, alpha):
    """hex_color at alpha over white, as a hex colour (the active page background)."""
    c = [int(hex_color[i:i + 2], 16) for i in (1, 3, 5)]
    return "#%02X%02X%02X" % tuple(round(255 + alpha * (x - 255)) for x in c)


# sidebar page list: inactive pages slate (7.7:1 on white, 7.0:1 on hover), the active page in the primary colour
# (9.8:1 on its 9 % tint) with a 3 px bar of it on the left edge; hover = light grey background only
SIDEBAR = dict(primary=_primary_color(), slate="#475467", hover="#F2F4F7")
SIDEBAR["active_bg"] = _tint(SIDEBAR["primary"], 0.09)
# KPI tile left border = series identity (not a grade): model, calibrated, baseline, data / calibration tiles
KPI_COLOR = {"zs": charts.TOKENS["light"]["zeroshot"], "ad": charts.TOKENS["light"]["adapted"],
             "em": charts.TOKENS["light"]["earlymean"], "data": UI["accent"]}


# Each input row of the hover tooltip (rows 2-9, charts.INPUT_TRACKS order) in its input's text colour; the Input effect
# rows are coloured per page by tooltip_colors
TOOLTIP_CSS = "\n".join(
    f"#vg-tooltip-element tr:nth-child({i + 2}) td.key {{ color: {charts.VAR_COLORS[c][1]}; }}"
    for i, (c, _, _) in enumerate(charts.INPUT_TRACKS))


def tooltip_colors(top, show=None, scope=""):
    """The Why-track rows of the hover tooltip (rows 14-16) coloured. in the colours of the
    Why track's lines (All top 3); one input shown: one row, in the text colour. the selection is made
    in the chart, so the rule tells the cases apart itself: the rows are coloured only when the tooltip ends with
    all 3 Why rows (row 14 is then the 3rd from last). each row in its input's own colour
    (charts.why_text_color), as in the input tracks and the Why lines."""
    feats = list(top or [])[:3]
    if not feats:
        return
    n = len(feats)
    # scope: a selector of <html> the rules apply under (Predict well: while a SHAP view is shown)
    rules = [f"{scope} #vg-tooltip-element tr:nth-child({14 + i}):nth-last-child({n - i}) td.key "
             f"{{ color: {charts.why_text_color(f, feats)}; }}" for i, f in enumerate(feats)] if n >= 2 else []

    if rules:
        st.html("<style>" + "\n".join(rules) + "</style>")


def inject_css():
    """Items 1-4 plus the step-6 fixes (text KPI value, caption colour, forced colours) and the
    step-9 summary card and numbered section titles. Light theme only."""
    ring, text2 = UI["accent"], UI["text2"]  # focus ring in the accent
    mono = '"IBM Plex Mono", Consolas, ui-monospace, "Courier New", monospace'
    sans = '"IBM Plex Sans", "Segoe UI", system-ui, Arial, sans-serif'
    from ui import skeleton  # the skeleton rules, for the chart placeholders

    st.html(f"""<style>{skeleton.RULES}
:focus-visible {{ outline: 2px solid {ring} !important; outline-offset: 2px !important; }}
[data-testid="stMetricValue"] {{ font-family: {mono}; font-variant-numeric: tabular-nums; }}
[class*="st-key-kpi_"][class*="_txt"] [data-testid="stMetricValue"] {{ font-family: {sans}; font-weight: 600;
  font-size: 18px; line-height: 32px; }}
[data-testid="stTable"] td {{ font-variant-numeric: tabular-nums; }}
.num {{ font-family: {mono}; font-variant-numeric: tabular-nums; text-align: right; }}
[data-testid="stCaptionContainer"] {{ opacity: 1 !important; }}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] * {{ color: {text2} !important; }}
/* Visual refresh - white cards, section badges */
[data-testid="stApp"] {{ background: {UI["page"]}; }}
[class*="st-key-card_"] {{ background: {UI["card"]} !important; border: 1px solid {UI["card_border"]} !important;
  border-radius: 8px !important; box-shadow: 0 1px 2px rgba(16, 24, 40, 0.05);
  padding: 16px 20px !important; }}
[data-testid="stMain"] h1 {{ font-size: 28px; line-height: 36px; }}
[data-testid="stMain"] h1::after {{ content: ""; display: block; width: 48px; height: 3px; margin-top: 8px;
  background: {UI["accent"]}; border-radius: 2px; }}
h3.rop-section {{ font-size: 20px; line-height: 28px; font-weight: 600; margin: 28px 0 0; padding: 0;
  display: flex; align-items: center; gap: 10px; color: {UI["text"]}; }}
h3.rop-section .rop-num {{ display: inline-flex; align-items: center; justify-content: center; flex: 0 0 auto;
  width: 28px; height: 28px; border-radius: 50%; background: {UI["accent"]}; color: #FFFFFF; font-size: 15px;
  font-weight: 600; }}
h3.rop-section [data-testid="stHeaderActionElements"], h3.rop-section > a {{ display: none !important; }}
/* sidebar: warm background, navy logotype, one status card,
   grouped page list with the orange active item, a footer pinned at the bottom; transparent top bar */
[data-testid="stSidebar"] {{ background: #FFFFFF !important;
  border-right: 1px solid #E4E7EC !important; }}
[data-testid="stSidebar"] > div, [data-testid="stSidebarContent"] {{ background: transparent !important; }}
[data-testid="stSidebarLogo"] {{ height: 48px !important; max-width: 100% !important; }}
[data-testid="stSidebarHeader"] {{ padding-top: 18px !important; }}
[data-testid="stSidebarCollapseButton"] button, [data-testid="stExpandSidebarButton"] {{ border-radius: 10px !important;
  color: {SIDEBAR["slate"]} !important; }}
[data-testid="stSidebarCollapseButton"] button:hover, [data-testid="stExpandSidebarButton"]:hover {{
  background: {SIDEBAR["hover"]} !important; color: {SIDEBAR["slate"]} !important; }}
/* Inactive pages slate (icon and text); hover = light grey background only; the active
   page in the primary colour on a 9 % tint of it, a 3 px bar of it on the left edge, text semibold (the medium
   weight available: the bundled IBM Plex Sans has 400 and 600); icons 20 px, centred on the text line */
[data-testid="stSidebarNavLink"] {{ min-height: 40px; padding: 8px 12px !important; gap: 12px; background: transparent;
  border-radius: 8px !important; align-items: center; transition: background .15s ease; }}
[data-testid="stSidebarNavLink"] p, [data-testid="stSidebarNavLink"] span {{ font-size: 15px !important;
  line-height: 22px !important; font-weight: 400; color: {SIDEBAR["slate"]} !important; }}
[data-testid="stSidebarNavLink"] [data-testid="stIconMaterial"] {{ font-size: 20px !important; width: 20px; height: 20px;
  line-height: 20px !important; display: inline-flex; align-items: center; justify-content: center; flex: none;
  color: {SIDEBAR["slate"]} !important; }}
[data-testid="stSidebarNavLink"]:not([aria-current="page"]):hover {{ background: {SIDEBAR["hover"]} !important; }}
[data-testid="stSidebarNavLink"][aria-current="page"] {{ background: {SIDEBAR["active_bg"]} !important;
  box-shadow: inset 3px 0 0 {SIDEBAR["primary"]}; border-radius: 0 8px 8px 0 !important; }}
[data-testid="stSidebarNavLink"][aria-current="page"] p, [data-testid="stSidebarNavLink"][aria-current="page"] span,
[data-testid="stSidebarNavLink"][aria-current="page"] [data-testid="stIconMaterial"] {{ color: {SIDEBAR["primary"]} !important;
  font-weight: 600; }}
[data-testid="stSidebarNavLink"]:focus-visible {{ outline: 2px solid {SIDEBAR["primary"]} !important; outline-offset: 1px !important; }}
/* a page's icon inside the page (ui.common.page_icon): the same Material Symbol as in the sidebar */
.rop-msym {{ font-family: "Material Symbols Rounded"; font-weight: 400; font-style: normal; line-height: 1;
  letter-spacing: normal; text-transform: none; white-space: nowrap; direction: ltr; display: inline-block;
  font-feature-settings: "liga"; -webkit-font-smoothing: antialiased; user-select: none; }}
[data-testid="stSidebarNavLinkContainer"] {{ margin: 2px 0; }}
[data-testid="stNavSectionHeader"] {{ margin: 22px 0 6px !important; padding: 0 12px; }}
[data-testid="stNavSectionHeader"] p, [data-testid="stNavSectionHeader"] span {{ font-size: 12px !important;
  line-height: 16px !important; font-weight: 600 !important; letter-spacing: 0.08em; text-transform: uppercase;
  color: {SIDEBAR["slate"]} !important; }}
/* order: logo, status card, page list, footer at the bottom (the user content box is dissolved so its two
   containers can be placed on either side of the page list) */
[data-testid="stSidebarContent"] {{ display: flex; flex-direction: column; min-height: 100%; }}
[data-testid="stSidebarHeader"] {{ order: 0; }}
[data-testid="stSidebarUserContent"], [data-testid="stSidebarUserContent"] > div,
[data-testid="stSidebarUserContent"] > div > [data-testid="stVerticalBlock"],
[data-testid="stSidebarUserContent"] > div > [data-testid="stVerticalBlock"] > [data-testid="stLayoutWrapper"] {{
  display: contents !important; }}
.st-key-side_status {{ order: 1; flex: none !important; padding: 0 0 14px !important; gap: 0 !important; }}
[data-testid="stSidebarNav"] {{ order: 2; flex: none; }}
[data-testid="stSidebarNavSeparator"] {{ display: none !important; }}
.st-key-side_footer {{ order: 3; flex: none !important; margin-top: auto !important; padding: 18px 0 18px !important;
  gap: 0 !important; }}
.st-key-side_status [data-testid="stElementContainer"], .st-key-side_footer [data-testid="stElementContainer"] {{
  width: 100% !important; }}
/* the collapse button sits in the header corner, so the logotype gets the full sidebar width */
[data-testid="stSidebarHeader"] {{ position: relative; }}
[data-testid="stSidebarCollapseButton"] {{ position: absolute; top: 6px; right: 6px; }}
.st-key-side_status, .st-key-side_status [data-testid="stMarkdownContainer"] {{ height: auto !important; overflow: visible; }}
.rop-side-status {{ display: flex; align-items: flex-start; gap: 10px; margin: 0; padding: 12px 14px; background: #FFFFFF;
  border-radius: 12px; box-shadow: 0 0 0 1px #E4E7EC, 0 1px 2px rgba(16, 24, 40, .05); }}
.rop-side-status .rop-dot {{ flex: none; width: 10px; height: 10px; border-radius: 50%; margin-top: 6px; background: #2C7A5B;
  box-shadow: 0 0 0 3px #E3EFE8; }}
.rop-side-status.err .rop-dot {{ background: #C62828; box-shadow: 0 0 0 3px #FDECEA; }}
.rop-side-status p {{ margin: 0 !important; }}
.rop-side-status p.rop-side-t {{ font-size: 15px !important; line-height: 22px !important; font-weight: 600; color: #17233D; }}
.rop-side-status.err p.rop-side-t {{ color: #8E1B1B; }}
.rop-side-status p.rop-side-s {{ font-size: 14px !important; line-height: 20px !important; color: #525B6B; }}
.rop-side-status p.rop-side-s span {{ white-space: nowrap; }}
.rop-side-foot {{ border-top: 1px solid #E4E7EC; padding-top: 12px; }}
.rop-side-foot p {{ margin: 0 0 2px !important; font-size: 14px !important; line-height: 20px !important; color: #17233D; }}
.rop-side-foot span {{ white-space: nowrap; }}
.rop-side-foot p.rop-side-foot-s {{ margin-top: 4px !important; font-size: 14px !important; color: #6B7280; }}
/* top bar: transparent on the page background; the menu and the open-sidebar button stay reachable */
[data-testid="stHeader"] {{ background: transparent !important; box-shadow: none !important; }}
[data-testid="stMain"] .block-container {{ padding-top: 2.25rem !important; }}
@media (forced-colors: active) {{ .rop-side-status {{ border: 1px solid CanvasText; }} }}
/* KPI tiles - 32 px numbers, label above in secondary text, 4 px left border = series identity */
[class*="st-key-kpi_"] {{ border-left: 4px solid {UI["text2"]}; padding-left: 12px; }}
[class*="st-key-kpi_zs_"] {{ border-left-color: {KPI_COLOR["zs"]}; }}
[class*="st-key-kpi_ad_"] {{ border-left-color: {KPI_COLOR["ad"]}; }}
[class*="st-key-kpi_em_"] {{ border-left-color: {KPI_COLOR["em"]}; }}
[class*="st-key-kpi_data_"] {{ border-left-color: {KPI_COLOR["data"]}; }}
[data-testid="stMetricLabel"], [data-testid="stMetricLabel"] * {{ color: {UI["text2"]} !important; }}
[data-testid="stMetricValue"] {{ line-height: 40px; }}
/* Summary card - accent left border on an accent tint, so it is read first */
[class*="st-key-summary_card"] {{ background: {UI["accent_tint"]}; border: 1px solid {UI["card_border"]};
  border-left: 4px solid {UI["accent"]}; border-radius: 8px; padding: 14px 18px; }}
[class*="st-key-summary_card"] p {{ font-size: 15px; line-height: 22px; }}
/* Visible validation - red = must fix, amber = allowed but outside training, accent = hint */
.rop-msg {{ font-size: 13px; line-height: 18px; margin: 2px 0 10px; }}
.rop-msg-err {{ color: {UI["error"]}; }}
/* X-5: rejected rows - red text in the summary, a red line in a light-red box under a reliability bar */
.pw-rej {{ color: {UI["error"]}; }}
.pw-rejbox {{ color: {UI["error"]}; background: {UI["error_bg"]}; border: 1px solid rgba(198, 40, 40, .25); border-radius: 6px;
  padding: 6px 10px; margin: 8px 0 4px; font-size: 13px; line-height: 18px; font-weight: 600; }}
.pw-relof {{ color: {UI["text2"]}; font-size: 13px; margin: -6px 0 8px; }}
.rop-msg-warn {{ color: {UI["amber_text"]}; }}
.rop-msg-req {{ color: {UI["accent"]}; }}
.rop-msg-note {{ color: {UI["text2"]}; }}  /* Neutral note, e.g. an empty field filled by the model */
.rop-msg-ok {{ color: {UI["accent"]}; font-size: 14px; }}
/* The status line under a Single point field is always reserved, so every field has the same height */
.rop-msg-none {{ visibility: hidden; }}
.rop-errsum {{ background: {UI["error_bg"]}; border: 1px solid {UI["error"]}; border-left: 4px solid {UI["error"]};
  border-radius: 6px; padding: 10px 14px; color: {UI["error_text"]}; font-size: 14px; line-height: 20px; }}
.rop-errsum strong {{ color: {UI["error_text"]}; }}
.rop-errsum ul {{ margin: 4px 0 0; padding-left: 20px; }}
.rop-errsum a {{ color: {UI["error_text"]}; text-decoration: underline; cursor: pointer; }}
/* One amber box above Predict for unusual combinations of typical inputs (not blocking) */
.rop-combo {{ background: {UI["amber_bg"]}; border: 1px solid {UI["amber"]}; border-left: 4px solid {UI["amber"]};
  border-radius: 6px; padding: 10px 14px; color: {UI["text"]}; font-size: 14px; line-height: 20px; margin: 4px 0 10px; }}
.rop-combo p {{ margin: 0 0 4px; }}
.rop-combo strong {{ color: {UI["amber_text"]}; }}
/* The Vega tooltip element is a child of the page body; when a chart is removed (page
   change) while its tooltip shows, it stays on screen. Show it only while a chart is hovered, and never in print. */
body:not(:has([data-testid="stVegaLiteChart"]:hover)) #vg-tooltip-element {{ visibility: hidden !important; }}
@media print {{ #vg-tooltip-element, .vg-tooltip {{ display: none !important; }} }}
/* The Model & limitations "17.18 vs 60.58" tile needs 24 px to stay on one line */
/* "17.18 vs 60.58 m/h" stays on one line - its size follows the tile width (container query) */
.st-key-kpi_data_ml_2 {{ container-type: inline-size; }}
.st-key-kpi_data_ml_2 [data-testid="stMetricValue"], .st-key-kpi_data_ml_2 [data-testid="stMetricValue"] * {{
  font-size: clamp(13px, 8.4cqi, 24px) !important; white-space: nowrap !important; }}
/* Compact table (html_table) - fits the column, wraps, vertical scroll past ~12 rows */
.rop-tbl-wrap {{ max-height: 460px; overflow-y: auto; overflow-x: hidden; border: 1px solid {UI["card_border"]};
  border-radius: 6px; background: {UI["card"]}; }}
.rop-tbl {{ width: 100%; border-collapse: collapse; font-size: 12px; line-height: 16px; color: {UI["text"]}; }}
.rop-tbl th {{ position: sticky; top: 0; background: {UI["tint"]}; color: {UI["text2"]}; font-weight: 600;
  text-align: left; vertical-align: bottom; padding: 6px 4px; border-bottom: 1px solid {UI["card_border"]}; }}
.rop-tbl td {{ padding: 5px 4px; border-bottom: 1px solid #EDF0F3; vertical-align: top; overflow-wrap: anywhere; }}
.rop-tbl .r {{ text-align: right; font-variant-numeric: tabular-nums; }}
.rop-tbl td.r {{ font-family: {mono}; overflow-wrap: normal; }}
.rop-tbl tr.sel td {{ background: {UI["accent_tint"]}; }}
.rop-tbl .rop-tip {{ border-bottom: 1px dotted {UI["text2"]}; cursor: help; }}
.rop-stale-label {{ color: {UI["text"]}; font-size: 14px; }}
/* Range bar under each Single point field; Streamlit's "Press Enter to apply" hint hidden (values
   apply on blur / Tab as well) */
.rop-rbar {{ position: relative; height: 16px; margin: 2px 8px 4px 6px; }}
.rop-rbar-track {{ position: absolute; left: 0; right: 0; top: 7px; height: 2px; background: #7A8594; }}
.rop-rbar-typ {{ position: absolute; top: 4px; height: 8px; border-radius: 2px; }}
.rop-rbar-open {{ position: absolute; right: -8px; top: -1px; font-size: 12px; line-height: 16px; color: #7A8594; }}
.rop-rbar-mk {{ position: absolute; top: 0; transform: translateX(-50%); font-size: 13px; line-height: 16px;
  font-weight: 600; text-shadow: 0 0 2px #FFFFFF, 0 0 2px #FFFFFF, 0 0 2px #FFFFFF; }}
.rop-rbar-ok {{ top: 2px; width: 12px; height: 12px; border-radius: 50%; background: {UI["accent"]};
  box-shadow: 0 0 0 2px #FFFFFF; }}
.rop-rbar-warn {{ color: {UI["amber"]}; }}
/* Labelled variant (Model & limitations) - median label above, valid min / max below */
.rop-rbar-lab {{ margin: 16px 8px 16px 6px; }}
.rop-rbar-med {{ position: absolute; top: 3px; width: 10px; height: 10px; border-radius: 50%;
  transform: translateX(-50%); background: {UI["text"]}; box-shadow: 0 0 0 2px #FFFFFF; }}
.rop-rbar-medlab {{ position: absolute; top: -16px; font-family: {mono}; font-size: 11px; line-height: 14px;
  color: {UI["text"]}; white-space: nowrap; }}
.rop-rbar-end {{ position: absolute; top: 17px; font-family: {mono}; font-size: 11px; line-height: 14px;
  color: {UI["text2"]}; white-space: nowrap; }}
.rop-rbar-err {{ color: {UI["error"]}; }}
[data-testid="InputInstructions"] {{ display: none !important; }}
.st-key-sp_stale {{ filter: grayscale(1); }}
.st-key-sp_stale [class*="st-key-card_"], .st-key-sp_stale [class*="st-key-summary_card"] {{
  background: {UI["stale_bg"]} !important; border-style: dashed !important; box-shadow: none !important; }}
/* Hover tooltip - each input's label in its variable colour (rows 2-9 follow
   charts.INPUT_TRACKS; the Why rows are coloured per page by tooltip_colors) */
{TOOLTIP_CSS}
/* No label or value is cut with an ellipsis - tile labels and values, button and
   segment labels wrap onto a second line instead */
[data-testid="stMetricLabel"] [data-testid="stMarkdownContainer"], [data-testid="stMetricLabel"] p,
[data-testid="stMetricValue"], [data-testid="stMetricValue"] *,
[data-testid^="stBaseButton"] [data-testid="stMarkdownContainer"], [data-testid^="stBaseButton"] p,
[data-testid="stButtonGroup"] button [data-testid="stMarkdownContainer"], [data-testid="stButtonGroup"] button p,
.stMarkdownBadge {{
  white-space: normal !important; overflow: visible !important; text-overflow: clip !important;
  overflow-wrap: break-word; }}
[data-testid^="stBaseButton"] {{ height: auto; min-height: 40px; }}
[class*="st-key-kpi_text"] [data-testid="stMetricValue"] * {{ white-space: pre-line !important; }}
[class*="st-key-kpi_text"] [data-testid="stMetricValue"] {{ font-size: 16px; line-height: 24px; }}
/* Narrower side margins below 1366 px, so the track view keeps its widths longer */
@media (max-width: 1365.98px) {{
  [data-testid="stMainBlockContainer"] {{ padding-left: 1.5rem; padding-right: 1.5rem; }}
}}
/* Section 5 - the calibration panel goes under the Why chart below 1280 px (60/40 above) */
@media (max-width: 1279.98px) {{
  .st-key-why_row [data-testid="stHorizontalBlock"] {{ flex-direction: column; }}
  .st-key-why_row [data-testid="stColumn"] {{ width: 100% !important; flex: 1 1 100% !important; }}
  .st-key-sp_layout > [data-testid="stLayoutWrapper"] > [data-testid="stHorizontalBlock"] {{ flex-direction: column; }}
  .st-key-sp_layout > [data-testid="stLayoutWrapper"] > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {{
    width: 100% !important; flex: 1 1 100% !important; }}
}}
/* The track view scrolls inside its own area when it cannot fit; it is never cut */
[class*="st-key-track_view"] {{ overflow-x: auto; overflow-y: hidden; }}
[class*="st-key-sensor_"] {{ height: 0; min-height: 0; margin: 0; overflow: hidden; }}
/* Print stylesheet. The Run report (HTML) stays the recommended print output (caption in section 6) */
@media print {{
  [data-testid="stSidebar"], [data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stDecoration"],
  [data-testid="stButton"], [data-testid="stDownloadButton"], [data-testid="stButtonGroup"],
  [data-testid="stFileUploader"], [data-testid="stExpander"], [class*="st-key-sensor_"],
  [data-testid="stTooltipIcon"] {{ display: none !important; }}
  [data-testid="stMainBlockContainer"] {{ padding: 0 !important; max-width: 100% !important; }}
  [class*="st-key-track_view"] {{ overflow: visible !important; }}
  [class*="st-key-track_view"] canvas {{ max-width: 100% !important; height: auto !important; }}
  [data-testid="stVerticalBlockBorderWrapper"], [data-testid="stVerticalBlock"] > div:has(> [data-testid="stMetric"]),
  [class*="st-key-summary_card"], [data-testid="stVegaLiteChart"], [data-testid="stHorizontalBlock"] {{
    break-inside: avoid; }}
  h3 {{ break-after: avoid; }}
  [data-stale] {{ opacity: 1 !important; }}
  /* Every chart scales to its card on paper (the canvas keeps its screen size otherwise) */
  [data-testid="stVegaLiteChart"], [data-testid="stVegaLiteChart"] > div {{ max-width: 100% !important; }}
  [data-testid="stVegaLiteChart"] canvas, [data-testid="stVegaLiteChart"] svg {{ max-width: 100% !important;
    height: auto !important; }}
  [class*="st-key-card_"] {{ box-shadow: none !important; }}
}}
/* Every Streamlit control that takes the theme's primary colour is drawn in the app accent (navy)
   explicitly, so no control falls back to Streamlit's default red - whatever theme the viewer picked in the menu
   (config.toml primaryColor is the same navy) */
[data-testid="stCheckbox"] label:has(input[role="switch"]:checked) > div:first-of-type {{
  background-color: {UI["accent"]} !important; }}
[data-testid="stCheckbox"] label:has(input:not([role="switch"]):checked) > div:first-of-type {{
  background-color: {UI["accent"]} !important; border-color: {UI["accent"]} !important; }}
[data-testid="stRadioOption"]:has(input:checked) > div > div:first-child {{
  background-color: {UI["accent"]} !important; border-color: {UI["accent"]} !important; }}
[data-testid="stButtonGroup"] button[aria-checked="true"] {{ border-color: {UI["accent"]} !important;
  background-color: {UI["accent_tint"]} !important; color: {UI["accent"]} !important; }}
[data-testid="stButtonGroup"] button[aria-checked="true"] * {{ color: {UI["accent"]} !important; }}
[data-testid="stButtonGroup"] button:hover {{ border-color: {UI["accent"]} !important; }}
[data-testid="stBaseButton-primary"] {{ background-color: {UI["accent"]} !important; border-color: {UI["accent"]} !important; }}
[data-testid="stBaseButton-secondary"]:hover, [data-testid="stDownloadButton"] button:hover,
[data-testid="stBaseButton-tertiary"]:hover {{ border-color: {UI["accent"]} !important; color: {UI["accent"]} !important; }}
[data-testid="stSlider"] [role="slider"] {{ background-color: {UI["accent"]} !important; }}
[data-testid="stTab"][aria-selected="true"], [data-testid="stTab"][aria-selected="true"] *,
[data-testid="stTab"]:hover, [data-testid="stTab"]:hover * {{ color: {UI["accent"]} !important; }}
[data-testid="stTabs"] .react-aria-SelectionIndicator {{ background-color: {UI["accent"]} !important;
  color: {UI["accent"]} !important; }}
[data-baseweb="input"]:focus-within, [data-baseweb="select"] > div:focus-within, [data-baseweb="textarea"]:focus-within {{
  border-color: {UI["accent"]} !important; }}
[data-testid="stFileUploaderDropzone"]:hover {{ border-color: {UI["accent"]} !important; }}
@media (forced-colors: active) {{
  /* radio: label > span(input) + div > div(circle) > div(dot); toggle: label > span(input) + div(track) > div */
  [data-testid="stRadioOption"] > div > div:first-child {{ forced-color-adjust: none;
    border: 2px solid CanvasText !important; background: Canvas !important; }}
  [data-testid="stRadioOption"]:has(input:checked) > div > div:first-child {{
    border: 5px solid Highlight !important; background: Canvas !important; }}
  [data-testid="stCheckbox"] label > div:first-of-type {{ forced-color-adjust: none;
    border: 2px solid CanvasText !important; background: Canvas !important; }}
  [data-testid="stCheckbox"] label > div:first-of-type > div {{ forced-color-adjust: none;
    background: CanvasText !important; }}
  [data-testid="stCheckbox"] label:has(input:checked) > div:first-of-type {{ background: Highlight !important; }}
  /* Selected segment of a segmented control (Standard / Wide) */
  [data-testid="stButtonGroup"] button[aria-checked="true"] {{ forced-color-adjust: none;
    background: Highlight !important; color: HighlightText !important; border: 2px solid Highlight !important; }}
  [data-testid="stButtonGroup"] button[aria-checked="true"] * {{ color: HighlightText !important; }}
}}
</style>""")


def field_styles(states):
    """Red / amber border on the inputs of invalid / outside-training fields. states: {widget key: "err" | "warn"}.
    The widget key's class (st-key-...) is on the field's element container."""
    col = {"err": UI["error"], "warn": UI["amber"], "combo": UI["amber"]}
    # "combo": a thin amber outline only, on the inputs of an unusual combination
    rules = [f'.st-key-{k} [data-testid="stTextInputRootElement"], .st-key-{k} [data-testid="stSelectbox"] [role="group"] '
             f'{{ border-color: {col[s]} !important; '
             + ("" if s == "combo" else f"box-shadow: inset 0 0 0 1px {col[s]} !important; ") + "}"
             for k, s in states.items() if s in col]
    if rules:
        st.html("<style>" + "\n".join(rules) + "</style>")

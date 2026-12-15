"""Model & limitations page styling only. Injected by app_pages/model_limitations.py after
the Predict well CSS (hero, cards: ui/predict_style.py) and the Home CSS (key-finding cards: ui/home_style.py), which
this page reuses as they are. Class names use the "ml-" prefix and container keys "ml_". No "<" in the style text.

The SHAP bars and the ranges table show each input in its identity colour from the
one input palette (core/charts.py INPUT_COLORS; set inline by the page and ui/common.range_bar), as on Predict well.
The ranges table is light: valid range = a thin light-grey line (RANGE_LINE), typical range = a rounded band in a
light tint of the input's colour, typical value = a dot in its full colour with a white ring."""
from ui.home_style import BLUE, CARD, GREEN, GREY, NAVY, ACCENT
from ui.predict_style import SHADOW

RANGE_LINE = "#E4E7EC"    # the valid-range line of the ranges table (2 px, light grey)
RANGE_OPEN = "#98A2B3"    # the arrow of an open-ended valid range (depth)

_SVG = ('<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
        'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false">{p}</svg>')
ICONS = {
    "trend": '<path d="M3 17l6-6 4 4 8-8"/><path d="M14 7h7v7"/>',
    "alert": '<path d="M10.3 3.9 1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z"/>'
             '<path d="M12 9v4"/><path d="M12 17h.01"/>',
    "gauge": '<path d="M12 14l4-4"/><path d="M3.3 19a10 10 0 1 1 17.4 0"/>',
    "adjust": '<path d="M4 6h16M4 12h16M4 18h16"/><circle cx="9" cy="6" r="2" fill="currentColor"/>'
              '<circle cx="15" cy="12" r="2" fill="currentColor"/><circle cx="8" cy="18" r="2" fill="currentColor"/>',
    "list": '<path d="M9 6h11M9 12h11M9 18h11"/><path d="M4 6h.01M4 12h.01M4 18h.01"/>',
    "scope": '<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="4"/>',
    "clock": '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>',
    "check": '<path d="M20 6 9 17l-5-5"/>',
    "data": '<ellipse cx="12" cy="5" rx="8" ry="3"/><path d="M4 5v14c0 1.7 3.6 3 8 3s8-1.3 8-3V5"/>'
            '<path d="M4 12c0 1.7 3.6 3 8 3s8-1.3 8-3"/>',
}


def icon(name, size=22):
    return _SVG.format(s=size, p=ICONS[name])


CSS = f"""<style>
/* ---------- tabs (Streamlit 1.65: role="tablist" / role="tab", aria-selected) */
.st-key-ml_tabs [role="tablist"] {{ gap: 6px; background: {CARD}; border-radius: 14px; box-shadow: {SHADOW}; border: none !important;
  padding: 6px !important; margin: 4px 0 18px; width: fit-content; max-width: 100%; flex-wrap: wrap; }}
.st-key-ml_tabs [role="tablist"]::before, .st-key-ml_tabs [role="tablist"]::after {{ display: none !important; }}
.st-key-ml_tabs [role="tab"] {{ border-radius: 10px; padding: 8px 18px !important; height: auto; border: none !important;
  box-shadow: none !important; background: transparent; }}
.st-key-ml_tabs [role="tab"]:hover {{ background: #EEF2F6; }}
.st-key-ml_tabs [role="tab"] p {{ font-size: 16px !important; font-weight: 600; color: {GREY}; }}
.st-key-ml_tabs [role="tab"][aria-selected="true"] {{ background: {ACCENT}; }}
.st-key-ml_tabs [role="tab"][aria-selected="true"] p {{ color: #FFFFFF !important; }}
.st-key-ml_tabs [role="tab"]::after, .st-key-ml_tabs [role="tab"]::before {{ display: none !important; }}

/* ---------- header (C-42): the summary sentence in a light-blue box, "?" on LightGBM */
.ml-summary {{ margin: 12px 0 0 !important; padding: 10px 14px; border-radius: 10px; background: #EEF4FB;
  border: 1px solid #D6E3F3; font-size: 15px !important; line-height: 23px !important; color: {NAVY}; }}
.ml-q {{ display: inline-flex; align-items: center; justify-content: center; width: 16px; height: 16px; border-radius: 50%;
  border: 1px solid {GREY}; color: {GREY}; font-size: 11px; line-height: 1; font-weight: 600; cursor: help; vertical-align: 1px; }}
.ml-q:focus-visible {{ outline: 2px solid {ACCENT}; outline-offset: 2px; }}

/* ---------- overview (C-44): three findings, the first wider */
.st-key-ml_tabs .hm-h2 {{ margin-top: 4px !important; }}
.hm-findings.three {{ grid-template-columns: minmax(0, 1.45fr) minmax(0, 1fr) minmax(0, 1fr) !important; gap: 16px !important; }}
.hm-findings.three .hm-find {{ grid-column: span 1 !important; padding: 20px 18px 18px !important; }}
.hm-findings.three .hm-find-u {{ font-size: 15px; font-weight: 400; }}
.hm-find-chip {{ display: inline-block; width: max-content; margin: 0 0 6px; padding: 2px 10px; border-radius: 999px;
  background: #FBF0DC; color: #6B4508; font-size: 12.5px; line-height: 18px; font-weight: 600; }}
.hm-find-cal {{ margin: 12px 0 0; padding: 10px 12px; border-radius: 10px; background: #F3F5F8; }}
.hm-find-cal.up {{ background: #FDECEA; }}
.hm-find-cal .t, .hm-find-pre .t {{ margin: 0 !important; font-size: 13px !important; line-height: 18px !important; font-weight: 600; color: {NAVY}; }}
.hm-find-pre .t {{ font-size: 11.5px !important; letter-spacing: .05em; text-transform: uppercase; color: {GREY}; }}
.hm-find-cal .n {{ margin: 2px 0 !important; font-size: 24px !important; line-height: 30px !important; font-weight: 600; color: #B3261E; }}
.hm-find-cal .n span {{ font-size: 14px; }}
.hm-find-cal .s, .hm-find-pre .s {{ margin: 0 !important; font-size: 13px !important; line-height: 19px !important; color: {GREY}; }}
.hm-find-pre {{ margin: 10px 0 0; padding: 10px 12px; border-radius: 10px; border: 1px dashed #B8C2D0; }}
.hm-find-pre b {{ color: {NAVY}; }}
@media (max-width: 1100px) {{ .hm-findings.three {{ grid-template-columns: minmax(0, 1fr) !important; }} }}

/* ---------- model card (C-45): five boxes */
.ml-cardhead {{ display: flex; flex-wrap: wrap; align-items: baseline; justify-content: space-between; gap: 4px 12px; }}
.ml-fixed {{ font-size: 13px; color: {GREY}; }}
.ml-mgrid {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; margin-top: 8px; }}
.ml-box {{ border: 1px solid #E4E7EC; border-radius: 12px; padding: 12px 14px; min-width: 0; }}
.ml-box:nth-child(3) {{ grid-column: 1 / -1; }}
.ml-k {{ margin: 0 0 4px !important; font-size: 12px !important; line-height: 18px !important; font-weight: 600;
  letter-spacing: .05em; text-transform: uppercase; color: {GREY}; }}
.ml-bt {{ margin: 0 0 4px !important; font-size: 18px !important; line-height: 26px !important; font-weight: 600; color: {NAVY}; }}
.ml-bt small {{ font-size: 14px; font-weight: 400; color: {GREY}; }}
.ml-bs {{ margin: 0 0 6px !important; font-size: 14px !important; line-height: 21px !important; color: {GREY}; }}
.ml-fa {{ color: {BLUE}; }}
.ml-fb {{ color: #00805C; }}
.ml-chips {{ display: flex; flex-wrap: wrap; gap: 6px; margin: 4px 0 8px !important; }}
.ml-chip {{ display: inline-flex; align-items: center; padding: 2px 10px; border-radius: 999px; font-size: 13px; line-height: 20px;
  font-weight: 400; background: #EEF2F6; color: {NAVY}; white-space: nowrap; }}
.ml-chip b {{ font-weight: 600; margin: 0 3px; }}
.ml-chips.fam .ml-chip {{ background: #E7EEF6; color: {BLUE}; font-weight: 600; }}
.ml-chips.calc .ml-chip {{ background: transparent; border: 1px dashed #B8C2D0; }}
.ml-chip.lock {{ background: #FBF0DC; color: #6B4508; font-weight: 600; border: 1px solid #C98A1B; }}
.ml-lock {{ margin: 0 !important; font-size: 14px !important; color: {GREY}; }}
.ml-chip.ok {{ background: #E3EFE8; color: {GREEN}; font-weight: 600; }}
.ml-chip.ok::before {{ content: "✓"; margin-right: 5px; }}
.ml-facts {{ display: grid; grid-template-columns: max-content minmax(0, 1fr); gap: 8px 18px; margin: 8px 0 0 !important; }}
.ml-facts dt {{ font-size: 14px; line-height: 21px; font-weight: 600; color: {NAVY}; }}
.ml-facts dt.out {{ color: #8A5A0B; }}
.ml-facts dd {{ margin: 0; font-size: 14px; line-height: 21px; color: {NAVY}; }}
.ml-mono {{ font-family: "IBM Plex Mono", Consolas, monospace; font-size: 13.5px; }}
.ml-warn {{ font-size: 13.5px; color: #8A5A0B; }}
@media (max-width: 900px) {{ .ml-mgrid {{ grid-template-columns: minmax(0, 1fr); }} }}

/* ---------- validation */
.ml-lead {{ font-size: 15px !important; line-height: 23px !important; color: {NAVY}; margin: 2px 0 10px !important; }}
/* Legend line of the family chart, sub-headings in expanders, expanders inside a card */
.ml-note {{ font-size: 13px !important; line-height: 18px !important; color: {GREY}; margin: 6px 0 0 !important; }}
.ml-note b {{ font-weight: 700; color: {NAVY}; }}
.ml-sub {{ font-size: 16px !important; line-height: 24px !important; font-weight: 600; color: {NAVY}; margin: 6px 0 4px !important; }}
[class*="st-key-pwc_ml_"] [data-testid="stExpander"] details {{ border: 1px solid #E4E7EC !important; box-shadow: none !important; }}

/* Validation (C-46 to C-50): pill + averages above the dot chart, its legend, HTML bars on one scale */
.ml-vrow {{ display: flex; flex-wrap: wrap; align-items: center; gap: 6px 16px; margin: 0 0 8px; }}
.ml-pill {{ padding: 4px 12px; border-radius: 8px; background: #EEF2F6; font-size: 14px; color: {NAVY}; }}
.ml-pill b {{ color: {GREEN}; }}
.ml-avg {{ font-size: 14px; color: {NAVY}; }}
.ml-dlegend {{ display: flex; flex-wrap: wrap; gap: 4px 16px; padding: 6px 12px; border-radius: 8px; background: #F3F5F8;
  font-size: 13px; color: {NAVY}; margin-bottom: 4px; }}
.ml-dlegend > span {{ display: inline-flex; align-items: center; gap: 6px; }}
.ml-dot {{ width: 10px; height: 10px; border-radius: 50%; display: inline-block; }}
.ml-dl {{ width: 18px; height: 3px; display: inline-block; }}
.ml-tk {{ width: 2px; height: 12px; display: inline-block; }}
.ml-2col {{ display: grid; grid-template-columns: minmax(0, 1.2fr) minmax(0, 1fr); gap: 24px; }}
.ml-cmp td, .ml-cmp th {{ font-size: 14px; }}
.ml-cmp td.m {{ font-family: "IBM Plex Mono", Consolas, monospace; font-size: 13.5px; white-space: nowrap; }}
.ml-cmp b.up {{ color: #B3261E; }}
.ml-hb {{ display: grid; grid-template-columns: 12.5em minmax(0, 1fr) 3.6em; gap: 8px 10px;
  align-items: center; margin: 6px 0; font-size: 14px; color: {NAVY}; }}
.ml-hb .l small {{ color: {GREY}; }}
.ml-hb .trk {{ height: 16px; background: #F3F5F8; border-radius: 3px; overflow: hidden; }}
.ml-hb .bar {{ display: block; height: 100%; border-radius: 3px; }}
.ml-hb .v {{ font-family: "IBM Plex Mono", Consolas, monospace; font-size: 13.5px; text-align: right; }}
.ml-later {{ margin: 10px 0 0 !important; padding-top: 8px; border-top: 1px solid #E4E7EC; font-size: 12px !important;
  font-weight: 600; letter-spacing: .05em; text-transform: uppercase; color: #00805C; }}
.ml-ratio {{ margin: 10px 0 4px; padding: 10px 14px; border-radius: 10px; background: #FBF0DC; }}
.ml-ratio .n {{ margin: 0 !important; font-size: 20px !important; line-height: 28px !important; font-weight: 600; color: #8A5A0B; }}
.ml-ratio .s {{ margin: 0 !important; font-size: 13.5px !important; line-height: 20px !important; color: #6B4508; }}
@media (max-width: 900px) {{ .ml-2col {{ grid-template-columns: minmax(0, 1fr); }} }}

/* ---------- inputs (C-51): one table; key above, three lines below */
.ml-rkey {{ display: flex; flex-wrap: wrap; align-items: center; gap: 4px 18px; padding: 6px 12px; border-radius: 8px;
  background: #F3F5F8; font-size: 13px; color: {NAVY}; margin: 0 0 8px; }}
.ml-rkey b {{ font-size: 12px; letter-spacing: .05em; text-transform: uppercase; color: {GREY}; }}
.ml-rkey span {{ display: inline-flex; align-items: center; gap: 6px; }}
.ml-rkey i {{ display: inline-block; }}
.ml-rkey i.ln {{ width: 22px; height: 2px; background: #98A2B3; }}
.ml-rkey i.bd {{ width: 22px; height: 6px; border-radius: 3px; background: #D5DAE1; }}
.ml-rkey i.dt {{ width: 9px; height: 9px; border-radius: 50%; background: {NAVY}; }}
.ml-idot {{ display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 7px; }}
.ml-rtbl td.nm b {{ font-weight: 600; }}
.ml-rtbl td.nm .u {{ color: {GREY}; font-size: 13px; }}
.ml-rtbl td.nm .ml-derived {{ display: block; margin-left: 16px; font-size: 12px; }}
.ml-rtbl td.eff {{ width: 18%; min-width: 130px; }}
.ml-eb {{ display: inline-block; height: 12px; border-radius: 2px; vertical-align: middle; max-width: calc(100% - 46px); }}
.ml-rtbl td.eff .v {{ margin-left: 6px; font-family: "IBM Plex Mono", Consolas, monospace; font-size: 13px; }}
.ml-rtbl td.m {{ font-family: "IBM Plex Mono", Consolas, monospace; font-size: 13px; }}
.ml-foot {{ margin: 2px 0 !important; font-size: 13px !important; line-height: 19px !important; color: {GREY}; }}
.ml-foot b {{ color: {NAVY}; }}

/* ---------- inputs: the ranges table: light-grey valid line, typical band in a tint of the input's
   colour, typical value = 10 px dot in its full colour with a 2 px white ring (colours inline, charts.INPUT_COLORS) */
.ml-rwrap {{ width: 100%; }}
.ml-rtbl td, .ml-rtbl th {{ white-space: nowrap; }}
.ml-rtbl td {{ font-variant-numeric: tabular-nums; padding: 9px 10px; }}
.ml-rtbl td.bar {{ width: 34%; min-width: 150px; }}
.ml-rtbl .rop-rbar {{ margin: 0 10px 0 4px; }}
.ml-rtbl .rop-rbar-track {{ top: 7px; height: 2px; background: {RANGE_LINE}; }}
.ml-rtbl .rop-rbar-typ {{ top: 5px; height: 6px; border-radius: 3px; }}
.ml-rtbl .rop-rbar-med {{ top: 3px; width: 10px; height: 10px; box-shadow: 0 0 0 2px #FFFFFF; }}
.ml-rtbl .rop-rbar-open {{ color: {RANGE_OPEN}; }}
.ml-derived {{ font-size: 14px; color: {GREY}; }}
/* Derived inputs: the implied valid range muted */
.ml-implied {{ color: {GREY}; white-space: nowrap; }}
.ml-xtbl {{ font-size: 14px; margin-top: 6px; }}
.ml-xtbl td {{ padding: 5px 10px; }}

/* ---------- limitations (C-52): numbered sections, three cards each, "→" action, "More" popover */
.ml-head {{ display: flex; align-items: baseline; gap: 10px; margin: 0 0 8px !important; }}
.ml-head .num {{ display: inline-flex; align-items: center; justify-content: center; width: 26px; height: 26px; border-radius: 8px;
  background: var(--t); color: var(--c); font-weight: 600; font-size: 14px; flex: none; }}
.ml-head span.t {{ font-size: 18px; line-height: 26px; font-weight: 600; color: {NAVY}; }}
.ml-head span.s {{ font-size: 13.5px; color: {GREY}; }}
[class*="st-key-ml_lc_"] {{ border: 1px solid #E4E7EC; border-radius: 12px; padding: 12px 14px; height: 100%; gap: 6px !important; }}
.ml-lcard {{ border-top: 3px solid var(--c); margin: -12px -14px 0; padding: 10px 14px 20px; border-radius: 12px 12px 0 0; }}
.ml-lcard .t {{ margin: 0 0 4px !important; font-size: 15px !important; line-height: 22px !important; font-weight: 600; color: {NAVY}; }}
.ml-lcard .s {{ margin: 0 !important; font-size: 14px !important; line-height: 21px !important; color: {GREY}; }}
.ml-lcard .a {{ margin: 6px 0 0 !important; font-size: 14px !important; line-height: 21px !important; font-weight: 600; color: var(--c); }}
[class*="st-key-ml_lc_"] [data-testid="stPopover"] button {{ min-height: 30px; padding: 2px 12px; }}
.ml-more {{ font-size: 14px !important; line-height: 21px !important; color: {NAVY}; max-width: 32em; margin: 0 !important; }}

/* ---------- technical */
.ml-tbl {{ width: 100%; border-collapse: collapse; font-size: 15px; color: {NAVY}; }}
.ml-tbl th {{ text-align: left; font-size: 13px; font-weight: 600; color: {GREY}; padding: 6px 10px; border-bottom: 1px solid #DDE3EA; }}
.ml-tbl td {{ padding: 8px 10px; border-bottom: 1px solid #EDF0F4; vertical-align: middle; }}
.ml-tbl td.md5 {{ font-family: "IBM Plex Mono", Consolas, monospace; font-size: 13px; overflow-wrap: anywhere; }}
/* C-53: the reproducibility message, the library list; C-54: the glossary mapping tables */
.st-key-pwc_ml_files {{ border-top: 4px solid {GREEN} !important; }}
.ml-okbig {{ margin: 0 0 4px !important; font-size: 20px !important; line-height: 28px !important; font-weight: 600; color: {GREEN}; }}
.ml-vers {{ display: grid; grid-template-columns: max-content minmax(0, 1fr); gap: 2px 28px; margin: 0 !important; font-size: 14px; color: {NAVY}; }}
.ml-vers dd {{ margin: 0; font-family: "IBM Plex Mono", Consolas, monospace; font-size: 13.5px; }}
.ml-gl {{ margin: 0 0 14px; }}
.ml-gl td {{ font-size: 14px; }}
.ml-gl td.a {{ width: 24%; font-weight: 600; white-space: nowrap; }}
.ml-gl td.th {{ width: 26%; font-family: "IBM Plex Mono", Consolas, monospace; font-size: 13px; color: {GREY}; }}
.ml-gsw {{ display: inline-block; width: 14px; height: 3px; margin-right: 8px; vertical-align: middle; }}
@media (max-width: 1100px) {{ .ml-rtbl td, .ml-rtbl th {{ white-space: normal; }} .ml-rtbl td.bar {{ min-width: 110px; }} }}
@media (max-width: 640px) {{ .ml-facts {{ grid-template-columns: minmax(0, 1fr); }} .ml-gl td.a {{ white-space: normal; }} }}
@media (forced-colors: active) {{ .ml-chip, .ml-head .num {{ border: 1px solid CanvasText; }} }}
</style>"""

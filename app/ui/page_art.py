"""Page illustrations: one original flat SVG per page in the page header card, at the right
of the title and description (below them on a narrow screen), about 160 px high, plus the "no saved runs" empty
states of History and Home. The drawings are app/static/images/*.svg (made by the project, in the style and palette
of hero_rig.svg); they are inlined, so nothing is fetched. Not in the MD5 manifest: the app does not need them to
start, and a missing file only leaves the header without its picture.

Layout: the page puts its header content in a container keyed "pa_text" and calls hero_art in a container keyed
"pa_art"; CSS (sent once by the page) turns the header card into a grid of the two. Model & limitations uses the
wide variant (the 5-step pipeline across the card, under the title)."""
import re
from functools import lru_cache
from pathlib import Path

import streamlit as st

IMAGES = Path(__file__).resolve().parents[1] / "static" / "images"
ART = {"predict_well": "calibration_vs_rolling.svg", "single_point": "single_point_bit.svg",
       "replay": "replay_drilling.svg", "history": "history_logbook.svg", "model_limitations": "model_pipeline.svg"}
EMPTY_RUNS = "No saved runs yet. Run Predict well ROP or Single point and your runs will appear here."


@lru_cache(maxsize=None)
def svg(name):
    """The drawing as one line of inline SVG: comments dropped, whitespace between tags removed (a blank or indented
    line would end the HTML block in Markdown), and a fallback size on the element (never wider than its box)."""
    s = (IMAGES / name).read_text(encoding="utf-8")
    s = re.sub(r"<!--.*?-->", "", s, flags=re.S)
    s = re.sub(r"\s*\n\s*", " ", re.sub(r">\s+<", "><", s)).strip()
    return s.replace(' role="img"', ' role="img" style="display:block;max-width:100%;height:auto"', 1)


def hero_art(page, wide=False):
    """The page's illustration in its header (call inside the container keyed "pa_art" or "pa_art_wide")."""
    try:
        art = svg(ART[page])
    except OSError:  # a missing drawing must not break the page
        return
    st.markdown(f'<div class="pa-art{" wide" if wide else ""}" data-art="{ART[page]}">{art}</div>',
                unsafe_allow_html=True)


def logbook(cls="pa-logbook"):
    try:
        return f'<div class="{cls}">{svg(ART["history"])}</div>'
    except OSError:
        return ""


CSS = """<style>
/* header card = text | illustration, both centred vertically; below each other on a narrow screen */
.st-key-pw_hero:has(.st-key-pa_art), .st-key-rp_hero:has(.st-key-pa_art) { display: grid !important;
  grid-template-columns: minmax(0, 1fr) auto; column-gap: 28px; row-gap: 12px; align-items: center; }
.st-key-pa_text, .st-key-pa_art { min-width: 0; }
.st-key-pw_hero > *, .st-key-rp_hero > * { min-width: 0; }
.pa-art svg { display: block; height: 160px !important; width: auto !important; max-width: 100%; border-radius: 12px; }
.pa-art.wide svg { width: 100% !important; height: auto !important; max-height: 140px; }
.st-key-pa_art_wide { margin-top: 4px; }
/* empty states: History (large) and Home (small) */
.st-key-pwc_hs_empty { align-items: center; text-align: center; padding: 28px 20px !important; }
.pa-logbook svg { display: block; height: 180px !important; width: auto !important; max-width: 100%; margin: 0 auto; }
.pa-empty-t { font-size: 20px !important; line-height: 28px !important; font-weight: 600; color: #17233D; margin: 12px 0 4px !important;
  text-align: center; }
.pa-empty-d { font-size: 15px !important; line-height: 22px !important; color: #525B6B; margin: 0 auto 6px !important; max-width: 34em;
  text-align: center; }
.st-key-hs_empty_go button, .st-key-hm_empty_go button { background: #1F3A5F !important; border-color: #1F3A5F !important;
  border-radius: 10px !important; min-height: 42px; }
.st-key-hs_empty_go button p, .st-key-hm_empty_go button p { color: #FFFFFF !important; font-size: 15px !important; font-weight: 600 !important; }
.hm-runs .pa-logbook-s svg { display: block; height: 64px !important; width: auto !important; }
@media screen and (max-width: 900px) {
  .st-key-pw_hero:has(.st-key-pa_art), .st-key-rp_hero:has(.st-key-pa_art) { grid-template-columns: minmax(0, 1fr); }
  .pa-art svg { height: 140px !important; }
}
@media print {
  .pa-art svg { height: 120px !important; }
  .pa-art.wide svg { height: auto !important; max-height: 110px; }
}
</style>"""

"""Replay page styling only. Injected by app_pages/replay.py, so the rules exist only
while that page is on screen. Palette and card look are the Home / Predict well ones (ui/home_style.py,
ui/predict_style.py). Container keys use the "rp_" prefix; the player's own rules are in ui/replay_player.py."""
from ui.home_style import GREEN, NAVY, ACCENT, PAGE
from ui.predict_style import SHADOW

CSS = f"""<style>
[data-testid="stApp"] {{ background: {PAGE} !important; }}
[data-testid="stMain"] .block-container {{ max-width: 1280px; }}
[data-testid="stMain"] [data-testid="stMarkdownContainer"] p, [data-testid="stMain"] li {{ font-size: 15px; line-height: 23px; }}

/* ---------- hero */
.st-key-rp_hero {{ background: linear-gradient(135deg, #FFFFFF 0%, #F0F4F8 100%); border-radius: 16px;
  padding: 28px 32px 24px !important; box-shadow: {SHADOW}; }}
.st-key-rp_hero h1 {{ font-size: 36px !important; line-height: 44px !important; color: {NAVY} !important; padding-bottom: 0 !important; }}
.st-key-rp_hero h1::after {{ background: {ACCENT} !important; width: 56px !important; }}
.st-key-rp_hero h1 [data-testid="stHeaderActionElements"] {{ display: none !important; }}
.rp-lead {{ font-size: 19px !important; line-height: 28px !important; color: {NAVY}; margin: 4px 0 14px !important; }}
.rp-offline {{ display: inline-flex; align-items: center; gap: 8px; padding: 5px 14px; border-radius: 999px;
  background: #ECEEF1; color: #3B4558; font-size: 15px; line-height: 20px; font-weight: 600; }}
.rp-offline svg {{ flex: none; }}

/* ---------- end of the well */
.st-key-rp_end {{ background: #E8F3EC; border-left: 5px solid {GREEN}; border-radius: 14px; padding: 16px 22px !important;
  box-shadow: {SHADOW}; }}
/* shown only while the bit is at the last depth (the player sets data-rp-at-end on the root element) */
html:not([data-rp-at-end="1"]) .st-key-rp_end {{ display: none !important; }}
.rp-end-t {{ font-size: 18px !important; line-height: 26px !important; font-weight: 600; color: #1F5A42; margin: 0 !important; }}
.st-key-rp_end [data-testid="stDownloadButton"] button, .st-key-rp_end [data-testid="stPageLink"] a {{ border-radius: 10px !important;
  min-height: 40px; }}
.st-key-rp_end [data-testid="stDownloadButton"] button {{ background: {GREEN} !important; border-color: {GREEN} !important; }}
.st-key-rp_end [data-testid="stDownloadButton"] button p, .st-key-rp_end [data-testid="stDownloadButton"] button span {{
  color: #FFFFFF !important; font-weight: 600 !important; font-size: 15px !important; }}
.st-key-rp_end [data-testid="stPageLink"] a {{ background: #FFFFFF; border: 1.5px solid {GREEN}; padding: 6px 16px; }}
.st-key-rp_end [data-testid="stPageLink"] a p, .st-key-rp_end [data-testid="stPageLink"] a span {{ color: #1F5A42 !important;
  font-weight: 600 !important; font-size: 15px !important; }}
@media (max-width: 900px) {{ .st-key-rp_hero {{ padding: 22px 18px 18px !important; }} }}
</style>"""

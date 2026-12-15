"""Home page styling only (landing page). Injected by app_pages/home.py, so
these rules exist only while Home is on screen. Class names use the "hm-" prefix and container keys "hm_", so nothing
here touches the shared rules in ui/common.inject_css or any other page.

The narrow-screen rules apply to the screen only ("screen and (max-width: ...)"), so a printed or saved
PDF keeps the wide layout (hero side by side, findings in rows, the 5-step flow across) instead of one long column
with large empty gaps at the page breaks; the print rules below remove the shadows and keep each card on one page.
The hero is ONE card - a two-cell grid (text, illustration; the illustration below the text
on a narrow screen); a finding card stacks icon + label, title, number, caption, text; every
section uses the full content width and the same spacing (SECTION_GAP above each section)."""

# The app accent (step numbers, selected cards, buttons, stepper, active page) is the navy of the Streamlit theme
# (primaryColor #1F3A5F); orange is not a UI colour (it means "model prediction")
NAVY, ACCENT, GREEN, AMBER, BLUE = "#17233D", "#1F3A5F", "#2C7A5B", "#C98A1B", "#2E6DAD"
PAGE, CARD, GREY = "#F5F7FA", "#FFFFFF", "#525B6B"  # GREY on white: 6.6:1
# Home "About" page (UAT C-55 / C-2), the section-2 meanings (UT-52 checks they equal core.charts):
# OUTSIDE = the "Outside typical range" orange (charts.OUTSIDE_COLOR); ABLUE = the A · Calibrated line
# (charts.TOKENS adapted); BGREEN = the B · Rolling green #009E73 darkened so white text on it is >= 4.5:1;
# WORSE = the one red of the app (charts.NOT_VALID_COLOR), here for the honest "did not help" caveat (text, no control)
OUTSIDE, ABLUE, BGREEN, WORSE = "#D55E00", "#0072B2", "#00805C", "#C62828"
SHADOW = "0 0 0 1px #E4E7EC, 0 1px 2px rgba(16, 24, 40, .05)"  # a 1 px #E4E7EC border (as a ring: no layout change) and a very soft shadow
SECTION_GAP = 24  # px above each section, on top of Streamlit's 16 px gap between blocks (40 px in all)
NUMBER_PX = 34  # the main number of a finding card: the size of the large values on Predict well ("37.5 %")

CSS = f"""<style>
[data-testid="stApp"] {{ background: {PAGE} !important; }}
[data-testid="stMain"] .block-container {{ max-width: 1180px; padding-bottom: 40px !important; }}

/* ---------- hero: ONE card across the content width - title, subtitle and button left, the illustration right, both
   centred vertically (a grid of the two keyed containers hm_text / hm_art) */
.st-key-hm_hero {{ display: grid !important; grid-template-columns: minmax(0, 1.2fr) minmax(0, 1fr); column-gap: 40px;
  row-gap: 20px; align-items: center; width: 100%; box-sizing: border-box; overflow: hidden;
  background: linear-gradient(135deg, #FFFFFF 0%, #F0F4F8 100%);
  border-radius: 18px; padding: 32px 36px !important; box-shadow: {SHADOW}; margin-top: 4px; }}
.st-key-hm_hero > * {{ min-width: 0; width: auto !important; }}
.st-key-hm_text, .st-key-hm_art {{ min-width: 0; }}
.st-key-hm_hero h1 {{ font-size: 40px !important; line-height: 48px !important; color: {NAVY} !important;
  letter-spacing: -0.01em; padding-bottom: 0 !important; }}
.st-key-hm_hero h1::after {{ background: {ACCENT} !important; width: 56px !important; }}
.st-key-hm_hero h1 [data-testid="stHeaderActionElements"] {{ display: none !important; }}
.hm-lead {{ font-size: 19px !important; line-height: 29px !important; color: {NAVY} !important; margin: 8px 0 22px !important;
  max-width: 30em; }}
.st-key-hm_cta button {{ background: {ACCENT} !important; border-color: {ACCENT} !important; color: #FFFFFF !important;
  border-radius: 10px !important; padding: 10px 26px !important; min-height: 46px; box-shadow: 0 2px 8px rgba(31, 58, 95, .28);
  transition: background .15s ease, transform .15s ease, box-shadow .15s ease; }}
.st-key-hm_cta button p {{ font-size: 16px !important; font-weight: 600 !important; color: #FFFFFF !important; }}
.st-key-hm_cta button:hover {{ background: #16304F !important; border-color: #16304F !important; transform: translateY(-1px);
  box-shadow: 0 6px 16px rgba(31, 58, 95, .32); }}
.hm-art {{ width: 100%; max-width: 520px; margin: 0 auto; }}
.hm-art svg {{ display: block; width: 100% !important; height: auto; aspect-ratio: 4 / 3; border-radius: 14px;
  box-shadow: 0 1px 3px rgba(23, 35, 61, .10), 0 10px 28px rgba(23, 35, 61, .10); }}

/* ---------- section headings */
h2.hm-h2 {{ font-size: 22px; line-height: 30px; font-weight: 600; color: {NAVY}; margin: {SECTION_GAP}px 0 0; padding: 0; }}
h2.hm-h2 [data-testid="stHeaderActionElements"], h2.hm-h2 > a {{ display: none !important; }}
/* Streamlit pulls the block after a Markdown block up by 1rem (16 px); the sections drawn in Markdown give it
   back, so the space between ALL sections is the same */
.hm-findings {{ margin-bottom: 16px !important; }}

/* ---------- key findings: 3 + 2 cards (6-column grid; the 2 of the second row are half the width each, so no
   empty cell); the cards of a row stretch to equal height */
.hm-findings {{ display: grid; grid-template-columns: repeat(6, minmax(0, 1fr)); align-items: stretch; gap: 18px;
  margin: 0; padding: 0; }}
.hm-flow li {{ margin: 0 !important; }}
.hm-flow li::marker {{ content: none; }}
.hm-find {{ grid-column: span 2; display: flex; flex-direction: column; min-width: 0; background: {CARD}; border-radius: 14px;
  padding: 20px 22px 20px; border-top: 4px solid var(--c); box-shadow: {SHADOW}; }}
.hm-find:nth-child(n+4) {{ grid-column: span 3; }}
.hm-find-top {{ display: flex; align-items: center; gap: 10px; margin-bottom: 12px; }}
.hm-ico {{ display: inline-flex; align-items: center; justify-content: center; width: 40px; height: 40px; flex: none;
  border-radius: 50%; background: var(--t); color: var(--c); }}
.hm-tag {{ font-size: 12px; font-weight: 600; letter-spacing: .05em; text-transform: uppercase; color: var(--tc); }}
.hm-find-h {{ display: block; width: 100%; font-size: 18px !important; line-height: 25px !important; font-weight: 600 !important;
  color: {NAVY} !important; margin: 0 0 8px !important; }}
.hm-find-n {{ font-size: {NUMBER_PX}px !important; line-height: 40px !important; font-weight: 600 !important; color: var(--c) !important;
  font-variant-numeric: tabular-nums; letter-spacing: -0.01em; margin: 0 0 2px !important; }}
.hm-find-u {{ font-size: 17px; font-weight: 600; color: {GREY}; }}
.hm-find-k {{ font-size: 13px !important; line-height: 19px !important; color: {GREY} !important; margin: 0 0 10px !important; }}

.hm-find-s {{ font-size: 15px !important; line-height: 22px !important; color: {NAVY} !important; margin: 0 !important; }}
/* Scope labels - the scope line keeps .hm-find-k; a closed "Details" line at the card bottom */
.hm-find-k[title] {{ cursor: help; }}
.hm-find-d {{ margin: auto 0 0 !important; padding-top: 10px; }}
.hm-find-d summary {{ cursor: pointer; width: max-content; font-size: 13px; line-height: 19px; font-weight: 600;
  color: {GREY}; }}
.hm-find-d summary:hover {{ color: {NAVY}; }}
.hm-find-d summary:focus-visible {{ outline: 2px solid {ACCENT}; outline-offset: 2px; border-radius: 3px; }}
.hm-find-d p {{ font-size: 13px !important; line-height: 19px !important; color: {GREY} !important; margin: 4px 0 0 !important; }}

/* ---------- how it works: 5 steps across (wide), down (narrow screen) */
.hm-flow {{ display: flex; align-items: stretch; gap: 0; margin: 0 !important; padding: 0 !important; list-style: none; }}
.hm-step {{ flex: 1 1 0; min-width: 0; text-align: center; padding: 2px 6px !important; }}
.hm-step .hm-ico {{ width: 50px; height: 50px; margin: 0 auto 10px; background: var(--c); color: #FFFFFF;
  box-shadow: 0 4px 12px rgba(23, 35, 61, .15); }}
.hm-step-n {{ font-size: 12px !important; font-weight: 600 !important; color: {GREY} !important; letter-spacing: .05em; margin: 0 0 2px !important; }}
.hm-step-t {{ font-size: 16px !important; line-height: 22px !important; font-weight: 600 !important; color: {NAVY} !important; margin: 0 !important; }}
.hm-step-d {{ font-size: 14px !important; line-height: 20px !important; color: {NAVY} !important; margin: 0 auto !important; max-width: 14em; }}
.hm-arrow {{ flex: none; align-self: flex-start; margin-top: 14px; color: #8A93A3; }}

/* ---------- what you can do: the whole card is the page link (its ::after covers the card); equal heights; the
   full link text always shows (it wraps instead of being cut) */
.st-key-hm_nav [data-testid="stHorizontalBlock"] {{ align-items: stretch; }}
.st-key-hm_nav [data-testid="stColumn"] {{ display: flex; flex-direction: column; }}
.st-key-hm_nav [data-testid="stColumn"] > [data-testid="stVerticalBlock"] {{ flex: 1 1 auto; height: 100%; }}
.st-key-hm_nav [data-testid="stColumn"] > [data-testid="stVerticalBlock"] > [data-testid="stLayoutWrapper"] {{ flex: 1 1 auto; height: 100%; }}
[class*="st-key-hm_nav_"] {{ position: relative; height: 100%; background: {CARD}; border-radius: 14px;
  padding: 20px 20px 16px !important; gap: 6px !important; box-shadow: {SHADOW};
  transition: transform .15s ease, box-shadow .15s ease; }}
[class*="st-key-hm_nav_"]:hover, [class*="st-key-hm_nav_"]:focus-within {{ transform: translateY(-3px);
  box-shadow: 0 0 0 1px #E4E7EC, 0 4px 10px rgba(23, 35, 61, .10), 0 12px 28px rgba(23, 35, 61, .10); }}
[class*="st-key-hm_nav_"] [data-testid="stElementContainer"], [class*="st-key-hm_nav_"] [data-testid="stPageLink"],
[class*="st-key-hm_nav_"] [data-testid="stPageLink"] > div {{ position: static !important; }}
[class*="st-key-hm_nav_"] [data-testid="stPageLink-NavLink"] {{ position: static !important; background: none !important;
  padding: 2px 0 !important; margin-top: auto; width: auto !important; max-width: 100% !important; height: auto !important; }}
[class*="st-key-hm_nav_"] [data-testid="stPageLink-NavLink"] * {{ white-space: normal !important; overflow: visible !important;
  text-overflow: clip !important; max-width: none !important; }}
[class*="st-key-hm_nav_"] [data-testid="stPageLink-NavLink"]::after {{ content: ""; position: absolute; inset: 0;
  border-radius: 14px; z-index: 1; }}
[class*="st-key-hm_nav_"] [data-testid="stPageLink-NavLink"] p {{ color: {ACCENT} !important; font-size: 15px !important;
  line-height: 21px !important; font-weight: 600 !important; text-decoration: none !important; }}
[class*="st-key-hm_nav_"]:hover [data-testid="stPageLink-NavLink"] p {{ text-decoration: underline !important; }}
[class*="st-key-hm_nav_"] [data-testid="stElementContainer"]:has([data-testid="stPageLink"]) {{ margin-top: auto; }}
.hm-nav-ico {{ display: inline-flex; align-items: center; justify-content: center; width: 44px; height: 44px;
  border-radius: 12px; background: #EAF0F7; color: {ACCENT}; margin-bottom: 8px; }}
.hm-nav-t {{ font-size: 17px !important; line-height: 24px !important; font-weight: 600 !important; color: {NAVY} !important; margin: 0 0 4px !important; }}
.hm-nav-d {{ font-size: 15px !important; line-height: 22px !important; color: {GREY} !important; margin: 0 !important; }}

/* ---------- recent runs */
.st-key-hm_runs {{ background: {CARD}; border-radius: 14px; padding: 18px 24px !important; margin-top: {SECTION_GAP}px;
  box-shadow: {SHADOW}; }}
.hm-runs {{ display: flex; align-items: center; gap: 16px; }}
.hm-runs .hm-ico {{ width: 48px; height: 48px; background: #E7EEF6; color: {BLUE}; }}
.hm-runs-t {{ font-size: 18px !important; line-height: 26px !important; font-weight: 600 !important; color: {NAVY} !important; margin: 0 !important; }}
.hm-runs-d {{ font-size: 15px !important; line-height: 22px !important; color: {GREY} !important; margin: 2px 0 0 !important; }}
.hm-runs-d b {{ color: {NAVY}; font-variant-numeric: tabular-nums; }}
.st-key-hm_runs_go button {{ border-radius: 10px !important; border: 1.5px solid {NAVY} !important; color: {NAVY} !important;
  background: #FFFFFF !important; min-height: 42px; }}
.st-key-hm_runs_go button p {{ font-size: 15px !important; font-weight: 600 !important; }}
.st-key-hm_runs_go button:hover {{ background: {NAVY} !important; }}
.st-key-hm_runs_go button:hover p {{ color: #FFFFFF !important; }}



/* ---------- hero (C-55): two buttons side by side, a small "research tool" line under them */
.st-key-hm_cta {{ gap: 10px !important; flex-wrap: wrap; }}
.st-key-hm_cta [data-testid="stDownloadButton"] button {{ border-radius: 10px !important; min-height: 46px;
  border: 1.5px solid #C9D1DC !important; background: #FFFFFF !important; color: {NAVY} !important; padding: 10px 18px !important; }}
.st-key-hm_cta [data-testid="stDownloadButton"] button p {{ font-size: 15px !important; font-weight: 600 !important; color: {NAVY} !important; }}
.st-key-hm_cta [data-testid="stDownloadButton"] button:hover {{ border-color: {NAVY} !important; }}
.hm-small {{ font-size: 13px !important; line-height: 19px !important; color: {GREY} !important; margin: 12px 0 0 !important; }}

/* ---------- what to expect (C-55): three equal cards, a coloured top line, a chip, one large number */
.st-key-hm_expect_head {{ justify-content: space-between; margin-top: {SECTION_GAP}px; }}
.st-key-hm_expect_head h2.hm-h2 {{ margin: 0 !important; }}
.st-key-hm_full [data-testid="stPageLink-NavLink"] {{ background: none !important; padding: 0 !important; }}
.st-key-hm_full [data-testid="stPageLink-NavLink"] p {{ color: {BLUE} !important; font-size: 14px !important; font-weight: 600 !important; }}
.hm-expect {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 18px; align-items: stretch;
  margin: 0 0 16px !important; }}
.hm-exp {{ background: {CARD}; border-radius: 14px; padding: 18px 20px; border-top: 4px solid var(--c); box-shadow: {SHADOW};
  min-width: 0; }}
.hm-chip {{ display: inline-block; font-size: 12px; line-height: 18px; font-weight: 600; color: var(--c, {NAVY});
  background: var(--t, #EEF2F6); border-radius: 999px; padding: 1px 10px; }}
.hm-chip.plain {{ background: #FFFFFF; color: {GREY}; border: 1px solid #D5DBE3; }}
.hm-exp-n {{ font-size: {NUMBER_PX}px !important; line-height: 40px !important; font-weight: 700 !important; color: var(--c) !important;
  font-variant-numeric: tabular-nums; margin: 12px 0 0 !important; }}
.hm-exp-k {{ font-size: 13px !important; line-height: 19px !important; color: {GREY} !important; margin: 0 0 10px !important; }}
.hm-exp-s {{ font-size: 14px !important; line-height: 21px !important; color: {NAVY} !important; margin: 0 !important; }}

/* ---------- how it works (C-2): Upload → Predict → Check, a divider, then A and B as two separate boxes */
.hm-how {{ background: {CARD}; border-radius: 16px; padding: 22px 22px 18px; box-shadow: {SHADOW}; margin-bottom: 16px !important; }}
.hm-divider {{ display: flex; align-items: center; gap: 12px; margin: 18px 0 14px !important; font-size: 12px !important;
  font-weight: 600 !important; letter-spacing: .05em; text-transform: uppercase; color: {GREY} !important; }}
.hm-divider::before, .hm-divider::after {{ content: ""; flex: 1 1 auto; border-top: 1px solid #D9DEE5; }}
.hm-divider span {{ flex: none; max-width: 80%; text-align: center; }}
.hm-ab {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 16px; }}
.hm-abox {{ border-radius: 12px; padding: 14px 16px; border: 1px solid #D6E2EF; background: #F3F7FC; min-width: 0; }}
.hm-abox.b {{ border-color: #CFE7DD; background: #F1F8F5; }}
.hm-abox-t {{ display: flex; align-items: center; gap: 8px; font-size: 16px !important; font-weight: 600 !important;
  color: {NAVY} !important; margin: 0 0 8px !important; }}
.hm-badge {{ display: inline-flex; align-items: center; justify-content: center; width: 26px; height: 26px; border-radius: 50%;
  font-size: 13px; font-weight: 700; color: #FFFFFF; background: {ABLUE}; }}
.hm-abox.b .hm-badge {{ background: {BGREEN}; }}
.hm-later {{ font-size: 11px; font-weight: 600; letter-spacing: .04em; text-transform: uppercase; color: {GREY};
  border: 1px solid #C9D1DC; border-radius: 999px; padding: 0 8px; margin-left: 4px; }}
.hm-chips {{ display: flex; flex-wrap: wrap; gap: 6px; margin: 0 0 8px !important; }}
.hm-abox.a .hm-chip:not(.plain) {{ --c: {ABLUE}; --t: #DCE9F6; }}
.hm-abox.b .hm-chip:not(.plain) {{ --c: #00694D; --t: #D7EEE5; }}
.hm-abox-d {{ font-size: 14px !important; line-height: 21px !important; color: {NAVY} !important; margin: 0 0 6px !important; }}
.hm-abox-c {{ font-size: 14px !important; line-height: 21px !important; color: {NAVY} !important; margin: 0 !important; }}
.hm-abox-c.bad, .hm-abox-c.bad b {{ color: {WORSE} !important; }}
.hm-ab-note {{ text-align: center; font-size: 14px !important; color: {GREY} !important; margin: 12px 0 0 !important; }}

/* ---------- medium and narrow screens (screen only: print keeps the wide layout) */
@media screen and (max-width: 1100px) {{
  .st-key-hm_hero {{ grid-template-columns: minmax(0, 1fr); }}
  .hm-findings {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
  .hm-expect {{ grid-template-columns: minmax(0, 1fr); }}
  .hm-find, .hm-find:nth-child(n+4) {{ grid-column: span 1; }}
  .hm-find:last-child {{ grid-column: span 2; }}
  .hm-find-n {{ font-size: 26px !important; line-height: 34px !important; }}
  .st-key-hm_nav [data-testid="stHorizontalBlock"] {{ flex-wrap: wrap; row-gap: 16px; }}
  .st-key-hm_nav [data-testid="stColumn"] {{ flex: 1 1 calc(50% - 16px) !important; min-width: calc(50% - 16px) !important; }}
}}
@media screen and (max-width: 900px) {{
  .hm-flow {{ flex-direction: column; align-items: center; gap: 2px; }}
  .hm-step {{ max-width: 360px; }}
  .hm-arrow {{ transform: rotate(90deg); margin: 0; align-self: center; }}
  .hm-ab {{ grid-template-columns: minmax(0, 1fr); }}
  .st-key-hm_hero {{ padding: 24px 20px !important; }}
  .st-key-hm_hero h1 {{ font-size: 32px !important; line-height: 40px !important; }}
}}
@media screen and (max-width: 640px) {{
  .hm-findings {{ grid-template-columns: minmax(0, 1fr); }}
  .hm-find, .hm-find:nth-child(n+4), .hm-find:last-child {{ grid-column: span 1; }}
}}

/* ---------- print / save as PDF: the wide layout, no shadows, compact, no card split across pages */
@media print {{
  [data-testid="stMain"] .block-container {{ padding-bottom: 0 !important; }}
  .st-key-hm_hero {{ background: #FFFFFF !important; box-shadow: none !important; border: 1px solid #D5DBE3;
    padding: 18px 22px !important; break-inside: avoid; grid-template-columns: minmax(0, 1.2fr) minmax(0, 1fr); }}
  .st-key-hm_runs {{ margin-top: 12px; }}
  .st-key-hm_hero h1 {{ font-size: 30px !important; line-height: 36px !important; }}
  .hm-lead {{ font-size: 15px !important; line-height: 22px !important; }}
  .hm-art svg {{ box-shadow: none; }}
  h2.hm-h2 {{ margin-top: 10px; break-after: avoid; }}
  .hm-findings {{ gap: 10px; }}
  .hm-find, .hm-step, [class*="st-key-hm_nav_"], .st-key-hm_runs, .hm-exp, .hm-how {{ break-inside: avoid; box-shadow: none !important; }}
  .hm-find, [class*="st-key-hm_nav_"], .st-key-hm_runs {{ border: 1px solid #D5DBE3; }}
  .hm-find {{ padding: 12px 14px !important; }}
  .hm-find-n {{ font-size: 24px !important; line-height: 30px !important; }}
  .hm-step .hm-ico {{ width: 38px; height: 38px; margin-bottom: 6px; }}
  .hm-step-d {{ font-size: 12px !important; line-height: 17px !important; }}
  .hm-arrow {{ margin-top: 8px; }}
}}
@media (prefers-reduced-motion: reduce) {{
  [class*="st-key-hm_nav_"], .st-key-hm_cta button {{ transition: none; }}
  [class*="st-key-hm_nav_"]:hover, [class*="st-key-hm_nav_"]:focus-within, .st-key-hm_cta button:hover {{ transform: none; }}
}}
@media (forced-colors: active) {{
  .hm-find, [class*="st-key-hm_nav_"], .st-key-hm_runs {{ border: 1px solid CanvasText; }}
}}
</style>"""

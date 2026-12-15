"""Single point page styling only. The page also injects ui/predict_style.CSS (hero, cards,
chips, section look shared with Predict well); these rules add what only Single point needs. Prefix "sp-" and
container keys "sp_"."""
from ui.home_style import AMBER, BLUE, GREEN, GREY, NAVY, ACCENT

CSS = f"""<style>
/* hero line */
.st-key-pw_hero .sp-lead {{ font-size: 19px !important; line-height: 28px !important; color: {NAVY}; margin: 4px 0 0 !important; }}

/* UAT C-24: the orange values line under the inputs (accepted, less reliable) */
.sp-warnsum {{ margin: 6px 0 8px !important; padding: 8px 12px; border-radius: 8px; background: #FFF4E0;
  border-left: 4px solid #B26B00; font-size: 14px !important; line-height: 20px !important; color: #5C3B00; }}

/* example / clear buttons */
.st-key-sp_tools {{ margin: 4px 0 4px; }}
.st-key-sp_example button, .st-key-sp_clear button {{ border-radius: 10px !important; min-height: 40px; }}
.st-key-sp_example button {{ border: 1.5px solid {NAVY} !important; color: {NAVY} !important; background: #FFFFFF !important; }}
.st-key-sp_example button p {{ font-size: 15px !important; font-weight: 600 !important; }}
.st-key-sp_example button:hover {{ background: {NAVY} !important; }}
.st-key-sp_example button:hover p, .st-key-sp_example button:hover [data-testid="stIconMaterial"] {{ color: #FFFFFF !important; }}
.st-key-sp_clear button {{ border: none !important; background: transparent !important; }}
.st-key-sp_clear button p {{ font-size: 15px !important; color: {GREY} !important; text-decoration: underline; text-underline-offset: 3px; }}

/* input groups */
.sp-group {{ font-size: 13px !important; line-height: 18px !important; font-weight: 600; letter-spacing: .06em;
  text-transform: uppercase; color: {GREY}; margin: 6px 0 4px !important; }}
.st-key-sp_optional [data-testid="stExpander"] details {{ box-shadow: none !important; border: 1px solid #E4E7EC !important; }}
.st-key-sp_optional [data-testid="stExpander"] summary p {{ font-size: 13px !important; font-weight: 600 !important;
  letter-spacing: .06em; text-transform: uppercase; color: {GREY} !important; }}
.sp-legend {{ display: flex; flex-wrap: wrap; gap: 4px 16px; font-size: 15px; line-height: 22px; color: {NAVY}; margin: 0 !important; }}
.sp-legend .dot {{ display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 6px; vertical-align: 0; }}
.sp-in-dot {{ display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 7px; vertical-align: 0; }}
.sp-typ {{ font-size: 15px !important; line-height: 20px !important; color: {GREY}; margin: 2px 0 0 !important; }}
.sp-typ.warn {{ color: #8A5A0B; }}

/* Predict button: orange, full card width, like the Home button */
.st-key-sp_predict button {{ background: {ACCENT} !important; border-color: {ACCENT} !important; border-radius: 10px !important;
  min-height: 48px; box-shadow: 0 2px 8px rgba(31, 58, 95, .28); }}
.st-key-sp_predict button p, .st-key-sp_predict button [data-testid="stIconMaterial"] {{ color: #FFFFFF !important;
  font-size: 17px !important; font-weight: 600 !important; }}
.st-key-sp_predict button:hover:not(:disabled) {{ background: #16304F !important; border-color: #16304F !important; }}
.st-key-sp_predict button:disabled {{ background: #A9B4C2 !important; border-color: #A9B4C2 !important; box-shadow: none; }}

/* result card */
.st-key-kpi_zs_sp_0 {{ border-left: none !important; padding-left: 0 !important; }}
.st-key-kpi_zs_sp_0 [data-testid="stMetricValue"] p, .st-key-kpi_zs_sp_0 [data-testid="stMetricValue"] {{
  font-size: 44px !important; line-height: 52px !important; color: {NAVY} !important; font-weight: 600; }}
.sp-status {{ margin: 6px 0 8px !important; }}
.sp-status .pw-chip {{ font-size: 15px; }}
.sp-out {{ display: flex; flex-wrap: wrap; align-items: center; gap: 6px; margin: 4px 0 0 !important; font-size: 15px; color: {NAVY}; }}
.sp-out .pw-chip {{ font-size: 14px; padding: 4px 12px; }}

/* calibration callout: the whole container is the soft info box, the page link sits inside it */
.st-key-sp_calib {{ background: #EAF1F8; border-left: 4px solid {BLUE}; border-radius: 12px; padding: 14px 18px 10px !important;
  gap: 2px !important; }}
.st-key-sp_calib [data-testid="stMarkdownContainer"], .st-key-sp_calib [data-testid="stElementContainer"] {{
  margin-bottom: 0 !important; height: auto !important; }}
.sp-note {{ display: flex; gap: 12px; align-items: flex-start; margin: 0 !important; }}
.sp-note svg {{ flex: none; color: {BLUE}; margin-top: 2px; }}
.sp-note span {{ font-size: 15px; line-height: 23px; color: {NAVY}; }}
.st-key-sp_calib [data-testid="stPageLink"] {{ padding-left: 32px; }}
.st-key-sp_calib [data-testid="stPageLink-NavLink"] {{ padding: 2px 0 !important; background: none !important; }}
.st-key-sp_calib [data-testid="stPageLink-NavLink"] p {{ color: {ACCENT} !important; font-size: 15px !important; font-weight: 600 !important; }}
.st-key-sp_calib [data-testid="stPageLink-NavLink"]:hover p {{ text-decoration: underline; }}
</style>"""

DOT = {"err": "#C62828", "warn": AMBER, "ok": GREEN}

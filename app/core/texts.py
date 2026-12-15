"""Every UI string and fixed help text in one place.

Numbers in the fixed texts come from results_v3/RESULTS_SUMMARY_v3.md.
Plain-language labels; the thesis term stays in brackets or in the help text, so
every label can be traced to the thesis. UT-20 scans this file for the banned words. Non-breaking hyphen U+2011
(‑) is used in UI labels."""
from __future__ import annotations

import math

from .constants import F4, K_M, ROLLING_VS_TRAILING, WINDOW_M

NBH = "‑"  # non-breaking hyphen


# Well-family order of every per-family chart, table and list (the thesis figures' order): the motor wells drilled
# shallow, then the rotary-steerable (RSS) wells drilled deep, then the locked test well.
FAMILY_GROUPS = (("Motor, shallow", ("F-7", "F-9")),
                 ("RSS, deep", ("F-1", "F-10", "F-11", "F-12", "F-14", "F-15")),
                 ("Locked test", ("F-4",)))
FAMILY_ORDER = tuple(f for _, fs in FAMILY_GROUPS for f in fs)


def family_order(names) -> list[str]:
    """names in FAMILY_ORDER; a name not in it keeps its place after the known ones."""
    names = list(names)
    rank = {f: i for i, f in enumerate(FAMILY_ORDER)}
    return sorted(names, key=lambda f: (rank.get(f, len(rank)), names.index(f)))

APP_NAME = "Cross-well ROP prediction"
MODEL_READY = "Model ready"
# ---- One set of names across the whole app (UAT changes report, section 2). Every page, chart, export and History
# reads these; the thesis term is in the glossary of Model & limitations (C-54).
MODEL_NAME = "LightGBM"
NAME_ZS = f"LightGBM (zero{NBH}shot)"                 # was "Model prediction (zero-shot)"; orange, dashed
NAME_CAL = "A · Calibrated"                            # was "Calibrated prediction (adapted)"; blue
NAME_ROLL = "B · Rolling"                              # was "Rolling recalibration"; green, solid
NAME_TM = "Trailing mean (no model)"                   # purple dots
NAME_BASE = f"Baseline (mean of first {K_M:g} m)"      # was "Simple baseline (early-mean)"; grey, dotted
NAME_OUTSIDE = "Outside typical range"                 # was "Unusual inputs" / "Inputs outside the typical range"; orange
NAME_INSIDE = "Inside typical range"                   # green
NAME_NOT_VALID = "Not valid"                           # red: impossible value, must be fixed
ADDED_LATER = "Added later (not in main results)"      # was "post-freeze extension"
GROUPS = "well groups"                                 # was "well families"
METHOD_A, METHOD_B = "A · Calibrate once", "B · Track while drilling"
PAGE_PREDICT = "Predict well ROP"                      # was "Predict well" (C-1)


def fixed_on(date: str) -> str:
    """'fixed on <day> <Mon> <year>' from adaptation_config.json "frozen_on" (an ISO date), the one source of the
    date (it replaces the word 'frozen'). An unreadable date is shown as given."""
    import datetime
    try:
        d = datetime.date.fromisoformat(str(date))
        return f"fixed on {d.day} {d:%b %Y}"
    except ValueError:
        return f"fixed on {date}"


def model_id(frozen_on: str) -> str:
    """'LightGBM v3, fixed on <date>' (Model & limitations and the run report). the date is
    passed in from adaptation_config.json "frozen_on" (pkg.config), the one source of the date; the sidebar
    reads the same key."""
    return f"LightGBM v3, {fixed_on(frozen_on)}"


def _sig(p):
    return "not significant" if p >= 0.05 else "significant"


def calibration_headline(snap: dict, K: float) -> str:
    """The calibration result of the headline (pre-registered nested procedure, model type chosen in
    each fold), as on Home and Model & limitations: snapshot "macro", "wilcoxon" and "calibration_helped". Used on
    Predict well, in the run report and on the Limitations tab. K = the calibration window (pkg.K)."""
    h, m, w = snap["calibration_helped"], snap["macro"], snap["wilcoxon"]
    return (f"The {K:g} m adjustment does not always help. In the pre-registered nested procedure it lowered the "
            f"error in only {h['n']} of {h['of']} {GROUPS}; on average it was worse ({m['zero_shot']:.2f} → "
            f"{m['adapted']:.2f} m/h; Wilcoxon p = {w['p']:.3f}, {_sig(w['p'])}).")


def calibration_sentence(lgb: dict, K: float) -> str:
    """The calibration result of the deployed model type (LightGBM, per-type nested results; snapshot
    "lightgbm", its Wilcoxon p computed when the snapshot was made), labelled "deployed
    LightGBM" and shown on the Validation tab of Model & limitations only (the headline is calibration_headline).
    K = the calibration window (pkg.K)."""
    h, m, w = lgb["calibration_helped"], lgb["macro"], lgb["wilcoxon"]
    return (f"The {K:g} m adjustment does not always help. For the deployed LightGBM, it lowered the error in "
            f"{h['n']} of "
            f"{h['of']} {GROUPS} ({', '.join(family_order(h['families']))}) and raised it in {h['of'] - h['n']}; on average "
            f"it was worse ({m['zero_shot']:.2f} → {m['adapted']:.2f} m/h; Wilcoxon p = {w['p']:.2f}, "
            f"{_sig(w['p'])}).")


def calibration_short(lgb: dict) -> str:
    """Shorter form of calibration_sentence for small cards (the families are named next to it);
    labelled "deployed LightGBM"."""
    h, m, w = lgb["calibration_helped"], lgb["macro"], lgb["wilcoxon"]
    return (f"For the deployed LightGBM it lowered the error in {h['n']} of {h['of']} and raised it in "
            f"{h['of'] - h['n']}; on "
            f"average worse ({m['zero_shot']:.2f} → {m['adapted']:.2f} m/h; Wilcoxon p = {w['p']:.2f}, "
            f"{_sig(w['p'])}).")


# kept verbatim: fixed thesis statement (standing rule), already plain English
F4_SENTENCE = ("F-4: held-out well unseen by the final model - never used for training, hyperparameter tuning, "
               "model selection or adaptation settings; evaluated once.")

# series names: plain words first, the thesis term in brackets
SERIES = {
    "actual": "Actual ROP",
    "zero_shot": NAME_ZS,
    "adapted": NAME_CAL,
    "early_mean": NAME_BASE,
    "rolling": NAME_ROLL,
    "trailing_mean": NAME_TM,
}
SERIES_SHORT = {"actual": "Actual", "zero_shot": "LightGBM", "adapted": "A · Calib.", "early_mean": "Baseline",
                "rolling": "B · Rolling", "trailing_mean": "Trailing"}
SERIES_HELP = {
    "zero_shot": "The LightGBM model trained on other wells only; it has not seen this well (zero-shot).",
    "adapted": (f"A · Calibrated: the model corrected once with the actual ROP of this well's first {K_M:g} m "
                "(Calibrated = a + b × model)."),
    "early_mean": f"The average actual ROP of this well's first {K_M:g} m, used for every depth (no model).",
    "rolling": (f"B · Rolling: the model corrected at every depth by its average error over the last {WINDOW_M:g} m "
                "already drilled (rolling recalibration). It does not use the correction from A."),
    "trailing_mean": (f"The average actual ROP of the last {WINDOW_M:g} m already drilled, used for the next depth; "
                      "no model. "
                      "The reference for the rolling recalibration."),
}
# C-4: a "?" (help=) next to each term the first time it appears on a page. Plain words, one or two sentences
TERM_HELP = {
    "calibrated": (f"{NAME_CAL}: the {MODEL_NAME} prediction corrected once with the actual ROP of this well's first "
                   f"{K_M:g} m (calibrated = a + b × prediction), then used for every deeper depth."),
    "zero_shot": (f"Zero{NBH}shot: the {MODEL_NAME} prediction straight from the model, which was trained only on other "
                  "wells. Nothing from this well is used."),
    "out": ("At least one input, or a mix of inputs, is outside the range seen in training. Trust the prediction less "
            "here."),
    "fill": ("An input was empty in the file and was filled with its typical training value. Trust the prediction "
             "less here."),
    "shap": ("SHAP (input effects): how much each input pushed the model's prediction up or down at a depth, computed "
             "from the model itself (TreeSHAP). It explains the model, not drilling physics."),
    "rolling": (f"{NAME_ROLL} (rolling recalibration): at every depth the {MODEL_NAME} prediction is shifted by its "
                f"average error over the last {WINDOW_M:g} m already drilled. Nothing below the bit is used."),
    "trailing_mean": (f"{NAME_TM}: the average measured ROP over the last {WINDOW_M:g} m already drilled, used as the "
                      "prediction for the next depth. A reference that uses no model."),
    "lightgbm": ("A model made of many small decision trees. Each new tree corrects the errors of the trees before "
                 "it."),
}
# Predict well toggle "Show rolling and trailing mean" (off by default): both series on the ROP track of the depth chart
# and its file exports, always together, on the scored depths; their legend entries
ROLLING_TOGGLE = "Show rolling and trailing mean"
# UAT C-12 (T4): the caption under that switch; the report's "rolling recalibration (green)" in the section-2 name
ROLLING_TOGGLE_CAPTION = (f"Adds two while-drilling corrections: {NAME_ROLL} (green) and the trailing mean "
                          "(purple dots, no model).")
TRACK_SERIES = {"rolling": NAME_ROLL, "trailing_mean": NAME_TM}
# Summary sentences when the rolling recalibration and the trailing mean are shown (pipeline.summary_sentences)
ROLLING_SENTENCE = (f"{NAME_ROLL} (the model recalibrated at every depth with the last {WINDOW_M:g} m already "
                    "drilled) {verb} {mae:.1f} m/h{r2}.")
TRAILING_SENTENCE = (f"The trailing mean of the measured ROP over the same last {WINDOW_M:g} m (no model) "
                     "was off by {mae:.1f} m/h{r2}.")
BEST_SENTENCE = "Lowest average error on this well: {name} ({mae:.1f} m/h)."
BEST_NAME = {"zero_shot": NAME_ZS, "adapted": NAME_CAL, "early_mean": f"the baseline (mean of first {K_M:g} m)",
             "rolling": NAME_ROLL, "trailing_mean": "the trailing mean (no model)"}
# One honest caveat, shown wherever the rolling recalibration and the trailing mean are shown (always together):
# summary, error tiles, chart, the rolling card, Replay. Numbers: results_v3/modelling/rolling/ rolling_summary.json
# (macro MAE trailing mean vs rolling and the paired Wilcoxon p over the 8 folds, read by core.constants; no number is
# typed here)
def _rolling_numbers() -> str:
    r = ROLLING_VS_TRAILING
    if not r:
        return ""
    return f"tested on {r['n']} folds: {r['trailing']:.2f} vs {r['rolling']:.2f} m/h; the difference is not " \
           f"significant, p = {r['p']:.2f}" if r["p"] >= 0.05 else \
           f"tested on {r['n']} folds: {r['trailing']:.2f} vs {r['rolling']:.2f} m/h, p = {r['p']:.2f}"


ROLLING_HONEST = (f"Without the model, a simple average of the last {WINDOW_M:g} m of measured ROP does about as well "
                  "as rolling recalibration" + (f" ({_rolling_numbers()})." if _rolling_numbers() else "."))
ROLLING_CAVEAT = "The rolling gain comes from the measured ROP. " + ROLLING_HONEST
# The grouped chart legend (charts.legend_groups: Predict well, its exports and Replay)
LEGEND = {"actual": "Actual ROP", "zero_shot": NAME_ZS,
          "adapted": NAME_CAL,
          "early_mean": NAME_BASE,
          "window": "Calibration window (first {K:g} m)", "scoring": "Scoring starts ({d:.0f} m)",
          "range": ("Typical range band (1st\u201399th percentile of training; a line outside the band is outside the "
                    "typical range)"),
          "below_bit": "Lighter line below the bit = not drilled yet", "out": f"Out = {NAME_OUTSIDE.lower()}",
          "fill": "Fill = a missing value was filled"}
# Predict well card "Rolling recalibration (while drilling)" (pipeline.rolling_card)
ROLLING_CARD_TITLE = f"{METHOD_B} (rolling)"
ROLLING_CARD_LINES = (
    "At every depth the model is shifted by its average error over the {w:g} m already drilled above; nothing below "
    "the bit is used.",
    "The {w:g} m window was chosen in the nested validation.",
    "It was added later for predicting the next metre while drilling; it is not in the main (pre-registered) "
    "results.")
# Single point info box
SINGLE_POINT_INFO = ("Calibration and rolling need ROP already measured in the well, so they can't be used for a "
                     f"single depth. Use {PAGE_PREDICT} or Replay for them.")
# Decimals of a value SHOWN in a Single point field (Load example); one rule per unit. The model still receives the
# exact value (app_pages/single_point.py keeps it while the field shows the rounded text).
VALUE_DEC = {"depth_m": 0, "wob": 2, "rpm": 0, "torque": 2, "flow": 0, "spp": 0, "mud_density": 2, "hook_load": 1,
             "inclination": 2}


def display_value(v: object, c: str) -> str:
    """A field value as shown: VALUE_DEC decimals of its unit, e.g. 4.73148 t -> '4.73', 189.0 rev/min -> '189',
    999.4000234 kN -> '999.4'. Text that is not a number is returned unchanged (stripped)."""
    s = str(v).strip()
    try:
        x = float(s)
    except ValueError:
        return s
    if not math.isfinite(x):
        return s
    return f"{x:.{VALUE_DEC.get(c, 2)}f}"
MAE_HELP = f"Mean absolute error on the depths below the first {K_M:g} m; lower is better."
SCORED = f"scored depths (below the first {K_M:g} m)"

# The F-4 numbers of the reliability texts come from the validation snapshot (core.constants.F4), never typed
_fi, _fo = (F4 or {}).get("inside", {}), (F4 or {}).get("outside", {})
_RELI_NUM = bool(_fi.get("mae") and _fo.get("mae"))
RELIABILITY_HELP = (
    (f"On the test well F-4 the LightGBM prediction was off by {_fi['mae']:.2f} m/h on average (MAE) at the "
     f"{_fi['n']} scored depths where all inputs were inside the typical range, and by {_fo['mae']:.2f} m/h at the "
     f"{_fo['n']} scored depths where at least one input was outside it ({_fo['mae'] / _fi['mae']:.1f} times more). "
     if _RELI_NUM else "") +
    "This is one well, so read the flag as a warning sign, not as an exact "
    "error size. A filled value means an input was missing and the model used the typical (median) training "
    "value; treat that prediction as less reliable.")
FLAG_INSIDE = NAME_INSIDE
FLAG_OUTSIDE = NAME_OUTSIDE + ": {features}"
FLAG_FILLED = "Value filled (less reliable): {features}"

# The former fixed ADAPTATION_HELP text (full nested numbers) is replaced by calibration_sentence
ADAPTATION_F4_HELP = (
    (f"On the test well F-4, A · Calibrated lowered the average error from {F4['zero_shot']:.2f} to "
     f"{F4['adapted']:.2f} m/h, but the baseline (the average actual ROP of the first {K_M:g} m) did better at "
     f"{F4['early_mean']:.2f} m/h.") if F4 else "")
CHRONOLOGY_HELP = (
    f"No look-ahead (chronological safety): calibration uses only the actual ROP of the first {K_M:g} m. Two "
    "inputs can hold information recorded deeper in a well: inclination, taken from the next survey station "
    "below, and mud density, sometimes filled from later or daily-report values. In the training data this "
    "affected 166 bins (up "
    "to 33.0 m) for inclination and 2156 filled mud-density values. Enter values as they were known at each depth.")
CALIB_HELP = (f"Calibrated = a + b × LightGBM prediction, fitted on the first {K_M:g} m. b is limited to 0.5-1.5 by "
              "design.")

ADAPT_STATUS = {
    "none": "Not calibrated: {n} early depths with actual ROP (5 needed)",
    "shift": "Calibration: shift only, {n} early depths (10 needed for a slope)",
    "shift_var0": "Calibration: shift only (the early model predictions do not vary)",
    "linear": "Calibration: a = {a:.3f}, b = {b:.3f}",
    "no_eval": f"No scored depths: the well ends less than {K_M:g} m below its first depth",
    "no_actual": "Not calibrated: no actual ROP in the file",
    # Same as Replay ("a, b: not yet available") when the well ends before d0 + K
    "short_well": "Not calibrated: the well ends before {end:.0f} m (the first {K:g} m are not complete)",
    "waiting": "waiting, {n:.0f} of " f"{K_M:g} m drilled",
}
CLIPPED = "b limited to {bound:g}; fitted {fitted:.3f}"
# One range vocabulary on every page
RANGE_VALID_HELP = "Valid range: physically possible values; a value outside it is rejected."
RANGE_TYPICAL_HELP = ("Typical range: values the model saw in training (1st\u201399th percentile); a value outside it "
                      "is accepted but the prediction is less reliable.")
RANGE_FIELD_HELP = ("Valid = physically possible (outside is rejected). Typical = what the model saw in training "
                    "(outside is accepted, less reliable).")
# Input mode in the Run report
INPUT_MODE = {"demo_f4": f"Demo: test well F{NBH}4", "csv": "CSV file", "manual": "Single point", "replay": "Replay"}

R2_HELP = ("R2 below 0 means the prediction is worse than predicting the well's own average ROP. With a narrow ROP "
           "range a constant offset is enough to make R2 negative, so the average error (MAE, m/h) is the main "
           "measure.")

CONTRIB_HELP = ("Each bar shows how much an input pushed this model's number up or down (m/h). The bars describe "
                "the model, not drilling physics: a long bar means the model relied on that input, not that "
                "changing it on the rig would change ROP by that amount.")
CONTRIB_FILLED = "(filled)"

REPLAY_BANNER = "Offline simulation of recorded data, not a rig connection"

INPUT_CONTRACT = ("Input: 1 m bins of on-bottom drilling data, as in training. Rows recorded with the bit off "
                  "bottom must be removed before upload; the app does not filter them.")
BIN_BUTTON = "Bin to 1 m medians (same rule as training)"
BIN_HELP = "Combines rows into 1 m depth steps using the median of each step, as was done for the training data."


def count(n: int, one: str, many: str | None = None) -> str:
    """A count and its noun, singular for exactly 1: count(1, "run") -> "1 run", count(2, "run") -> "2 runs",
    count(1, "entry", "entries") -> "1 entry" (no more "1 runs")."""
    return f"{n} {one if n == 1 else (many or one + 's')}"


def accepted_depths(n: int) -> str:
    """X-5: the denominator of the "% inside the typical range": "of the 394 accepted depths"."""
    return f"of the {count(n, 'accepted depth')}"


def rejected_clause(n: int) -> str:
    """X-5: "6 rows were rejected as not valid" (summary sentence; red on the page)."""
    return f"{count(n, 'row')} {'was' if n == 1 else 'were'} rejected as not valid"


def rejected_box(n: int) -> str:
    """X-5: the red line under the reliability bar: "✕ 6 rows rejected (not valid) and not predicted"."""
    return f"\u2715 {count(n, 'row')} rejected (not valid) and not predicted"


def bin_done(n: int, m: int) -> str:
    """The binning notice: "Binned: 1 300 rows → 957 bins" (singular for exactly 1)."""
    return f"Binned: {count(n, 'row')} → {count(m, 'bin')}"


BIN_INCLINATION_NOTE = ("Inclination in training came from survey stations; for an uploaded file the bin value is "
                        "the median of your values in that bin.")
SPACING_WIDE = ("Spacing above 1 m: the early-segment row thresholds of 5 and 10 cover more depth than in "
                "training.")
SORTED_NOTICE = "Rows sorted by depth."

# validation message pattern
MSG_ROW = 'Row {row} (depth {depth} m), column {label}: value "{value}" {reason}. Valid range: {lo} \u2013 {hi} {unit}.'
REASON_NOT_NUMERIC = "is not a number"
REASON_RANGE = "is outside the valid range"
REASON_MISSING = "is missing (required)"
MSG_MISSING_COLUMN = "Required column not mapped: {label}. Map it to run the prediction."
MSG_DUPLICATES = ("Duplicate depths: {depths}. Bin the file to 1 m medians (same rule as training) or remove the "
                  "duplicates.")
MSG_NO_ROWS = "No valid rows to predict."

LABELS = {
    "depth_m": "Measured depth", "wob": "Weight on bit", "rpm": "Bit RPM", "torque": "Surface torque",
    "flow": "Flow rate in", "spp": "Standpipe pressure", "mud_density": "Mud density in", "hook_load": "Hook load",
    "inclination": "Inclination", "rop": "Actual ROP",
}
UNITS = {
    "depth_m": "m MD", "wob": "t", "rpm": "rev/min", "torque": "kN.m", "flow": "L/min", "spp": "kPa",
    "mud_density": "g/cm3", "hook_load": "kN", "inclination": "deg", "rop": "m/h",
}
# the 12 model features in plain words (Why panel, contributions track, tooltips, flags)
FEATURE_NAMES = {
    "depth_m": "Depth", "wob": "Weight on bit", "rpm": "Bit RPM", "torque": "Surface torque", "spp":
    "Standpipe pressure", "flow": "Flow rate", "mud_density": "Mud density", "hook_load": "Hook load",
    "inclination": "Inclination", "wob_x_rpm": "WOB × RPM", "rotary_power_kW": "Rotary power",
    "hydraulic_power_kW": "Hydraulic power",
}
FEATURE_UNITS = {
    "depth_m": "m", "wob": "t", "rpm": "rev/min", "torque": "kN.m", "spp": "kPa", "flow": "L/min",
    "mud_density": "g/cm3", "hook_load": "kN", "inclination": "deg", "wob_x_rpm": "t·rev/min",
    "rotary_power_kW": "kW", "hydraulic_power_kW": "kW",
}


# Under the track view (page and run report), only when the Why track is on
WHY_TRACK_NOTE = "Input effect track: the 3 inputs that moved the LightGBM prediction most along this well (TreeSHAP)."


def feature_name(f: str) -> str:
    return FEATURE_NAMES.get(f, f.replace("_", " "))


def feature_label(f: str) -> str:
    """Plain feature name with its unit, e.g. 'Weight on bit (t)'."""
    u = FEATURE_UNITS.get(f)
    return f"{feature_name(f)} ({u})" if u else feature_name(f)


SCOPE_TEXT = (
    "No connection to a rig or any data stream: Replay is an offline simulation of recorded data. No retraining "
    "in the app. Valid only for the Volve 17.5 in hole section and the conditions of the 8 training well groups; no "
    "other fields, hole sizes or sections. The output is a prediction, not a drilling parameter recommendation.")

BANNED_WORDS = ["live", "real-time", "blind", "guaranteed", "powerful", "seamless", "cutting-edge", "AI-powered",
                "revolutionary", "smart", "instant"]


# Displayed range bounds. Decimals per quantity (the 3 engineered features are not in and use 1). Bounds are rounded
# INWARD - lower up, upper down - so a value typed as shown inside a displayed range is inside the exact range; the flag
# and the validation still compare with the exact values.
RANGE_DEC = {"depth_m": 0, "wob": 2, "rpm": 0, "torque": 2, "flow": 0, "spp": 0, "mud_density": 2, "hook_load": 0,
             "inclination": 1, "rop": 2, "wob_x_rpm": 1, "rotary_power_kW": 1, "hydraulic_power_kW": 1}


def range_step(c: str) -> float:
    return 10.0 ** -RANGE_DEC.get(c, 2)


def _inward(v, c, up):
    """Tightest number at the display decimals that is >= v (up) or <= v (down), checked on the printed text,
    so float noise (1.03 * 100 = 103.00000000000001) cannot push it a step too far or leave it outside."""
    d = RANGE_DEC.get(c, 2)
    k = math.floor(v * 10 ** d) - 1 if up else math.ceil(v * 10 ** d) + 1

    def ok(k):
        x = float(f"{k / 10 ** d:.{d}f}")
        return x >= v if up else x <= v
    while not ok(k):
        k += 1 if up else -1
    return f"{k / 10 ** d:.{d}f}"


def range_bound(v: float, c: str, lower: bool) -> float | None:
    """One displayed bound: lower rounded up, upper rounded down (an infinite bound is returned as None)."""
    if math.isinf(v):
        return None
    return _inward(float(v), c, up=lower)


def range_bounds(c: str, lo: float, hi: float) -> tuple[float | None, float | None]:
    """(lower, upper) as displayed; upper None for an open range (e.g. depth >= 0)."""
    return range_bound(lo, c, True), range_bound(hi, c, False)



# Derived features (the 3 engineered model inputs) explained with their formula
DERIVED_FORMULA = {"wob_x_rpm": "WOB × RPM", "rotary_power_kW": "2π × RPM × torque / 60",
                   "hydraulic_power_kW": "SPP × flow / 60000"}
INPUT_SHORT = {"wob": "WOB", "rpm": "RPM", "torque": "torque", "spp": "SPP", "flow": "flow"}
COMBO_PREFIX = f"{NAME_OUTSIDE} (combination)"
COMBO_CLOSE = ("The model rarely saw {this}. You can still predict; the result will be less reliable.")
FLAG_COMBINATION = "a combination outside the typical range: {items}"
FLAG_COMBINATION_ONLY = f"{NAME_OUTSIDE} (combination): " + "{items}"

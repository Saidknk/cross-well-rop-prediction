"""The key findings of the Overview tab of Model & limitations (UAT C-44: three cards - Strength led by the deployed
LightGBM, While drilling (added later), Test well F-4); the card style is Home's (ui/home_style.py: .hm-find).

Where the numbers come from (none is typed here):
- app/static/validation_snapshot.json (pkg.snapshot, MD5-checked at startup): the nested result of the
  headline procedure ("macro" zero-shot / adapted / early-mean MAE and its "wilcoxon" p), the nested MAE per model
  type ("per_type": LightGBM = the deployed type, Ridge, Dummy = the training mean), the deployed type's calibration
  result ("lightgbm": before / after, families helped, Wilcoxon p) and the F-4 test ("f4": error, inside / outside
  the training range)
- results_v3/modelling/rolling/rolling_summary.json (pipeline; frozen MD5 checked by UT-57; read only):
  the per-well and pooled R2 of the zero-shot model, and the rolling recalibration vs trailing-mean MAE / R2 with
  the paired Wilcoxon p (G = 0)
- the windows: pkg.K (adaptation_config.json) and pkg.rolling["window_m"] (rolling_config.json)

Every result number names its source: the scope line under each number and the "Details" line (the five scopes of
docs/analysis/results_registry.md are SCOPES below; UT-93 checks them against the registry). The R² finding moved to
the Limitations tab (UAT C-52) and the "How to read the results" box was removed (C-43)."""
import csv
import json
from pathlib import Path

import streamlit as st

from core import loading
from ui import home_style

ROLLING_SUMMARY = loading.PROJECT_DIR / "results_v3" / "modelling" / "rolling" / "rolling_summary.json"
NESTED_FULL = loading.PROJECT_DIR / "results_v3" / "modelling" / "nested_full.csv"  # the headline nested procedure
# The five result scopes (docs/analysis/results_registry.md): key -> (short label shown with a number, name used in
# sentences, plain-English definition for "How to read the results" and the glossary)
SCOPES = {
    "A": ("Nested procedure · 8 unseen families", "Nested procedure",
          "the pre-registered headline; each of the 8 well families was left out in turn, and the model type was "
          "chosen again inside every fold."),
    "B": ("Deployed LightGBM · 8 folds", "Deployed LightGBM",
          "the model this app uses, tested on the same 8 left-out families."),
    "C": ("Model comparison · type fixed per fold", "Model comparison",
          "each model type kept fixed in all 8 folds and scored on the same depths."),
    "D": ("Locked test well F‑4 · evaluated once", "Locked test well F‑4",
          "the frozen model on one well it never saw, evaluated once."),
    "E": ("Post-freeze extension · uses measured ROP", "Post-freeze extension",
          "added after the model was frozen, outside the pre-registered evaluation; it needs the measured ROP while "
          "drilling."),
}
R2_PDF = "docs/analysis/model_validity_investigation.pdf"  # the per-well R2 investigation (relative to the project)
NBH = "‑"  # no-break hyphen (F-4 stays on one line)
G, A, B, ACC = home_style.GREEN, home_style.AMBER, home_style.BLUE, home_style.ACCENT

_SVG = ('<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
        'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false">{p}</svg>')
ICONS = {
    "trend": '<path d="M3 17l6-6 4 4 8-8"/><path d="M14 7h7v7"/>',
    "alert": '<path d="M10.3 3.9 1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z"/>'
             '<path d="M12 9v4"/><path d="M12 17h.01"/>',
    "rank": '<path d="M3 21h18"/><path d="M6 21V11"/><path d="M12 21V5"/><path d="M18 21v-7"/>',
    "upload": '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><path d="M17 8l-5-5-5 5"/><path d="M12 3v12"/>',
    "predict": '<path d="M5 3v18"/><path d="M5 21h14"/><path d="M13 4c-3 2 3 4 0 6s3 4 0 6c-1.5 1.2-.5 2.4 0 3"/>',
    "adjust": '<path d="M4 6h16M4 12h16M4 18h16"/><circle cx="9" cy="6" r="2" fill="currentColor"/>'
              '<circle cx="15" cy="12" r="2" fill="currentColor"/><circle cx="8" cy="18" r="2" fill="currentColor"/>',
    "track": '<path d="M3 12h4l3-7 4 14 3-7h4"/>',
    "flag": '<path d="M4 22V4"/><path d="M4 4h12l-2 4 2 4H4"/>',
    "point": '<circle cx="12" cy="12" r="7"/><circle cx="12" cy="12" r="1.5" fill="currentColor"/>'
             '<path d="M12 2v3M12 19v3M2 12h3M19 12h3"/>',
    "replay": '<circle cx="12" cy="12" r="9"/><path d="M10 8.5v7l6-3.5z"/>',
    "book": '<path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20V3H6.5A2.5 2.5 0 0 0 4 5.5z"/><path d="M4 19.5A2.5 2.5 0 0 0 '
            '6.5 22H20v-5"/>',
    "history": '<path d="M3 12a9 9 0 1 0 3-6.7L3 8"/><path d="M3 3v5h5"/><path d="M12 7v5l3 2"/>',
    "info": '<circle cx="12" cy="12" r="10"/><path d="M12 16v-4"/><path d="M12 8h.01"/>',
    "arrow": '<path d="M5 12h14"/><path d="m13 6 6 6-6 6"/>',
}


def icon(name, size=22):
    return _SVG.format(s=size, p=ICONS[name])


def f2(v):
    return "–" if v is None else f"{v:.2f}"


def signed(v):
    return f"{v:+.2f}".replace("-", "−")


@st.cache_data(show_spinner=False)
def rolling_summary(path=str(ROLLING_SUMMARY)):
    return json.loads(Path(path).read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def nested_r2(path=str(NESTED_FULL)):
    """Mean per-well R2 of the model prediction in the headline nested procedure (model type chosen per
    fold): the mean of nested_full.csv zero_shot_R2 over the 8 outer families (registry row A6); None if absent."""
    try:
        with open(path, encoding="utf-8", newline="") as fh:
            vals = [float(r["zero_shot_R2"]) for r in csv.DictReader(fh)]
        return sum(vals) / len(vals) if vals else None
    except Exception:  # noqa: BLE001
        return None


def numbers(snap):
    """The result numbers of the findings, from the snapshot and the step-16 summary (None where the summary is not
    there: Home and Model & limitations must open without it)."""
    try:
        rs = rolling_summary()
        zs, wt = rs["macro"]["zero_shot"], rs["wilcoxon_rolling_vs_trailing_mean"]["G=0"]
        r2 = dict(zero_shot=zs["R2"], pooled=zs["R2_pooled"], rolling=rs["macro"]["rolling"]["R2"],
                  trailing=rs["macro"]["trailing_mean"]["R2"])
        roll = dict(rolling=wt["MAE"]["rolling_macro"], trailing=wt["MAE"]["trailing_macro"], p=wt["MAE"]["p"],
                    better=wt["MAE"]["n_rolling_better"], n=wt["n"])
        # The F-4 rolling recalibration and trailing mean (same scored depths as the locked test), shown only in the
        # rolling details of Model & limitations; always together
        f4r = rs["f4"]
        roll_f4 = dict(rolling=f4r["rolling_MAE"], trailing=f4r["trailing_mean_MAE"], n=f4r["n_eval"])
    except Exception:  # noqa: BLE001
        r2 = roll = roll_f4 = None
    lgb, f4 = snap["lightgbm"], snap["f4"]
    return dict(headline=snap["macro"], headline_p=snap["wilcoxon"]["p"], per_type=snap["per_type"],
                headline_helped=snap["calibration_helped"], r2_nested=nested_r2(),
                lgb=lgb["macro"], lgb_p=lgb["wilcoxon"]["p"], helped=lgb["calibration_helped"], f4=f4,
                ratio=f4["outside"]["mae"] / f4["inside"]["mae"], r2=r2, roll=roll, roll_f4=roll_f4)


def _sig(p):
    return "not significant" if p >= 0.05 else "significant"


def cards(snap, K, W):
    """UAT C-44: the three key findings of the Overview tab, each number with "m/h average error" under it:
    Strength (wide, led by the deployed LightGBM - the app's model - with its calibration result in a red box and the
    pre-registered nested headline in a dashed box marked "not the app's model"), While drilling (B · Rolling, added
    later, always with the trailing mean) and the test well F-4. Returns (accent, tint, tag colour, icon, tag, title,
    main number, scope line, sentence, details, extra HTML) per card."""
    n = numbers(snap)
    macro, pt, f4, roll, hh = n["headline"], n["per_type"], n["f4"], n["roll"], n["headline_helped"]
    lgb, lh, lp = n["lgb"], n["helped"], n["lgb_p"]
    worse = lgb["adapted"] > lgb["zero_shot"]
    red = (f'<div class="hm-find-cal{" up" if worse else ""}"><p class="t">LightGBM with early calibration (first '
           f'{K:g}\u00a0m)</p><p class="n">{f2(lgb["adapted"])}<span> m/h · {"worse ↑" if worse else "better ↓"}'
           f'</span></p><p class="s">Helped in only {lh["n"]} of {lh["of"]} groups. The difference is '
           f'{_sig(lp)}.</p></div>'
           '<div class="hm-find-pre"><p class="t">Pre-registered headline · not the app\'s model</p><p class="s">'
           f'Nested procedure (model type chosen again for each group): <b>{f2(macro["zero_shot"])} m/h</b>, and '
           f'<b>{f2(macro["adapted"])} m/h</b> with calibration (helped in {hh["n"]} of {hh["of"]}).</p></div>')
    return [
        (G, "#E3F1EA", G, "trend", "Strength", "Learns from other wells", f2(lgb["zero_shot"]),
         f"On {lh['of']} well groups never used in training",
         f"Beats always predicting the training mean ({f2(pt['Dummy'])} m/h) and the first-{K:g}\u00a0m mean "
         f"({f2(lgb['early_mean'])} m/h).",
         f"LightGBM, each of the {lh['of']} well groups left out in turn (Wilcoxon p = {lp:.2f} for the "
         f"calibration). Training mean: model comparison, type fixed in every group. Nested procedure: Wilcoxon "
         f"p = {n['headline_p']:.3f}.",
         '<span class="hm-find-chip">LightGBM · the model this app uses</span>', red),
        (ACC, "#E6ECF3", "#1F7A55", "track", "Added later · not in main results", "While drilling (B · rolling)",
         f2(roll["rolling"]) if roll else "–", "Uses the ROP already measured above the bit",
         (f"The gain comes from the measured ROP: a simple {W:g}\u00a0m average without the model does about as well "
          f"({f2(roll['trailing'])} m/h, p = {roll['p']:.2f}, {_sig(roll['p'])}).") if roll else
         "The gain comes from the measured ROP: a simple average without the model does about as well.",
         (f"Added after the model was fixed, outside the pre-registered evaluation: B · Rolling and the trailing mean "
          f"(last {W:g} m), next metre, same {roll['n']} groups; rolling better in {roll['better']} of "
          f"{roll['n']}.") if roll else "", "", ""),
        (A, "#FBF0DC", "#8A5A0B", "alert", f"Test well F{NBH}4", "One unseen well", f2(f4["zero_shot"]),
         f"F{NBH}4, never seen by the model, tested once",
         f"The error is {n['ratio']:.1f}× higher where inputs are outside the training range, and the app flags "
         "those depths.",
         f"Evaluated once on {f4['n_eval']} scored depths: {f2(f4['inside']['mae'])} m/h inside vs "
         f"{f2(f4['outside']['mae'])} m/h outside the training range.", "", ""),
    ]


def finding(c, t, tc, ic, tag, title, num, cap, sentence, details="", chip="", extra=""):
    """One card, top to bottom: icon + category label, the title, an optional chip, the main number with "m/h
    average error" (UAT C-44), the scope line, the sentence, optional boxes, and a closed "Details" line."""
    return (f'<div class="hm-find" role="listitem" style="--c:{c};--t:{t};--tc:{tc}"><div class="hm-find-top">'
            f'<span class="hm-ico">{icon(ic)}</span><span class="hm-tag">{tag}</span></div>'
            f'<p class="hm-find-h">{title}</p>{chip}'
            f'<p class="hm-find-n">{num}<span class="hm-find-u"> m/h average error</span></p>'
            f'<p class="hm-find-k">{cap}</p><p class="hm-find-s">{sentence}</p>{extra}'
            + (f'<details class="hm-find-d"><summary>Details</summary><p>{details}</p></details>' if details else "")
            + '</div>')


def findings_html(snap, K, W):
    """The three cards (the first one wider); the page must send home_style.CSS."""
    return ('<div class="hm-findings three" role="list">' + "".join(finding(*c) for c in cards(snap, K, W))
            + "</div>")

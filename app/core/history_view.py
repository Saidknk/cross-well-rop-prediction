"""History page helpers. Streamlit-free and read-only: everything comes from the rows
of core.history.read_runs; nothing is written, deleted or recomputed here.

- run types: Predict well (input modes csv and demo_f4), Single point (manual), Replay (replay)
- reproducibility: runs of the same file (file MD5) with the same model fingerprint (model, adaptation config and
  training ranges MD5s) and the same choices (units, 1 m binning) must have identical errors
- headline: the bold sentence of Predict well (app_pages/predict_well.py, headline), from the stored values;
  UT-43 checks that both give the same sentence
- all five predictions, as on Predict well: model, calibrated, baseline, rolling
  recalibration and trailing mean of the measured ROP. Runs saved before this version have no rolling / trailing
  values (NULL): they are "not recorded", never a number."""
from __future__ import annotations

from collections import Counter, defaultdict

from . import texts
from .constants import BETTER_TOL, SHOWN_PCT, UNUSUAL_PCT

TYPE = {"csv": "predict", "demo_f4": "predict", "manual": "single", "replay": "replay"}
TYPE_LABEL = {"predict": texts.PAGE_PREDICT, "single": "Single point", "replay": "Replay"}
TYPES = ["predict", "single", "replay"]
SERIES_KEYS = ("zero_shot", "adapted", "early_mean", "rolling", "trailing_mean")  # = pipeline.BEST_ORDER
LATE_KEYS = ("rolling", "trailing_mean")  # saved only
MAE = tuple(f"mae_{k}" for k in SERIES_KEYS)
NOT_RECORDED = "not recorded"
FINGERPRINT = ("file_md5", "model_md5", "config_md5", "ranges_md5", "unit_choices", "binned")


def run_type(row: dict) -> str:
    return TYPE.get(row["input_mode"], "predict")


def type_counts(rows: list[dict]) -> dict[str, int]:
    c = Counter(run_type(r) for r in rows)
    return {t: c.get(t, 0) for t in TYPES}


def newest_first(rows: list[dict]) -> list[dict]:
    return sorted(rows, key=lambda x: (x["timestamp_utc"], x["id"]), reverse=True)


def sort_runs(rows: list[dict], by: str = "newest", key: str = "zero_shot") -> list[dict]:
    """X-4: the History run list in the chosen order (the rows are already the ones in scope and filter).
    newest - newest first (timestamp, then run number), as before;
    error  - the runs with a stored average error for `key` (errors(): calibrated only when it was made), lowest
             first; then every run without one (single points, unscored runs, a prediction not recorded),
             newest first;
    file   - by file name (A-Z, case ignored); runs without a file name (single points) after them, newest first.
    Ties keep the newest first. Nothing is recomputed: only the stored values are compared."""
    rows = newest_first(rows)  # the date order, and the order of ties (sorted() is stable)
    if by == "error":
        ranked = [r for r in rows if key in errors(r)]
        return sorted(ranked, key=lambda r: errors(r)[key]) + [r for r in rows if key not in errors(r)]
    if by == "file":
        named = [r for r in rows if (r.get("file_name") or "").strip()]
        return (sorted(named, key=lambda r: r["file_name"].strip().lower())
                + [r for r in rows if not (r.get("file_name") or "").strip()])
    return rows


def late_recorded(row: dict) -> bool:
    """True when the run was saved with the rolling / trailing-mean columns (a scored well since)."""
    return row.get("rolling_window_m") is not None or any(row.get(f"mae_{k}") is not None for k in LATE_KEYS)


def not_recorded(row: dict, key: str) -> bool:
    """True for the rolling / trailing mean of a scored run saved before they were stored: shown as "not recorded"."""
    return key in LATE_KEYS and row.get("mae_zero_shot") is not None and not late_recorded(row)


def errors(row: dict) -> dict[str, float]:
    """{key: stored average error} of the predictions shown for this run (calibrated only when it was made)."""
    vals = {k: row.get(f"mae_{k}") for k in SERIES_KEYS}
    if not row.get("adaptation_used"):
        vals["adapted"] = None
    return {k: v for k, v in vals.items() if v is not None}


def best_series(row: dict) -> str | None:
    """Key of the lowest stored average error among all five predictions (the "✓ Best" mark, as the tiles of
    Predict well), or None with fewer than two."""
    vals = errors(row)
    return min(vals, key=vals.get) if len(vals) > 1 else None


def sp_outside(point: dict, ranges: dict) -> tuple[list[str], bool]:
    """A saved single point (history.read_point): (the typed inputs outside their typical range, whether a value
    derived from the inputs - WOB × RPM, rotary or hydraulic power - is outside too). Same rule as the page
    (reliability: typical range = training [p1, p99]); nothing is predicted here."""
    import numpy as np
    import pandas as pd

    from . import features, reliability
    vals = {c: point.get(c) for c in features.MEASURED}
    typed = [c for c in features.MEASURED if vals[c] is not None and c in ranges
             and not reliability._inside(float(vals[c]), ranges[c])]
    row = {c: (np.nan if vals[c] is None else float(vals[c])) for c in features.MEASURED}
    der = features.engineer(pd.DataFrame([row])).iloc[0]
    derived = any(not np.isnan(der[f]) and f in ranges and not reliability._inside(float(der[f]), ranges[f])
                  for f in reliability.DERIVED)
    return typed, derived


def outside_badge(typed: list[str], derived: bool, short: bool = False) -> str:
    """UAT C-38: the one name, "Outside typical range", naming the inputs. short: the list card
    ("Outside typical range · Weight on bit"); else the details badge with "Trust this prediction less"."""
    names = ", ".join(texts.feature_name(c) for c in typed)
    if short:
        return f"{texts.NAME_OUTSIDE} · " + (names or "values derived from the inputs")
    if names:
        extra = f" (and values derived from {'it' if len(typed) == 1 else 'them'})" if derived else ""
        return f"{texts.NAME_OUTSIDE}: {names}{extra}. Trust this prediction less."
    return f"{texts.NAME_OUTSIDE}: values derived from the inputs (an unusual combination). Trust this prediction less."


def reproducibility(rows: list[dict]) -> dict:
    """Groups of well runs (Predict well and Replay) with the same file, model fingerprint and choices.
    Returns dict(groups = number of groups with two or more runs, runs = runs in those groups, ok = True when every
    such group has identical errors, differ = [[run ids], ...] of the groups whose errors differ, example = the
    errors of the largest group)."""
    groups = defaultdict(list)
    for r in rows:
        if run_type(r) != "single" and r.get("file_md5"):
            groups[tuple(r.get(c) for c in FINGERPRINT)].append(r)
    rep = {k: g for k, g in groups.items() if len(g) > 1}

    def value(r, c):
        v = r.get(c)
        return None if v is None else round(float(v), 9)

    def differs(g):
        """The three first errors must match in every run; the rolling / trailing mean only among the runs that
        recorded them (a run saved before has none, which is not a difference)."""
        for c in MAE:
            late = c.removeprefix("mae_") in LATE_KEYS
            vals = {value(r, c) for r in g if not late or late_recorded(r)}
            if len(vals) > 1:
                return True
        return False
    differ = [sorted(int(r["id"]) for r in g) for g in rep.values() if differs(g)]
    largest = max(rep.values(), key=lambda g: (len(g), sum(late_recorded(r) for r in g))) if rep else None
    example = None
    if largest is not None:  # each error repeated in two or more runs of the group (the newest run's value)
        rec = sorted(largest, key=lambda r: (late_recorded(r), r.get("timestamp_utc") or "", r["id"]))[-1]
        errs = {}
        for k in SERIES_KEYS:
            n = sum(1 for r in largest if r.get(f"mae_{k}") is not None)
            if rec.get(f"mae_{k}") is not None and n > 1 and (k != "adapted" or rec.get("adaptation_used")):
                errs[k] = rec[f"mae_{k}"]
        example = dict(file=largest[0].get("file_name"), n=len(largest), errors=errs)
    return dict(groups=len(rep), runs=sum(len(g) for g in rep.values()), ok=not differ, differ=differ,
                example=example)


def headline(zs: float | None, ad: float | None, em: float | None, used: bool, has_actual: bool, pct_inside: float,
             K: float, rl: float | None = None, tm: float | None = None, accepted: int | None = None,
             rejected: int = 0) -> str:
    """Predict well's headline sentence (same rules and tolerances), from stored values. rl / tm (the
    rolling recalibration and the trailing mean) compete as on Predict well: a later prediction is better only when
    more than 0.05 m/h below every earlier one (pipeline.best_prediction)."""
    mae = {k: v for k, v in (("zero_shot", zs), ("adapted", ad), ("early_mean", em), ("rolling", rl),
                             ("trailing_mean", tm)) if v is not None}
    if not mae:
        return ("The predictions cannot be checked here: this file has no actual ROP." if not has_actual else
                f"The predictions cannot be scored: the well has no depths below the first {K:g} m.")
    zs, ad, em = mae.get("zero_shot"), mae.get("adapted") if used else None, mae.get("early_mean")
    order = ((texts.NAME_ZS, zs), (texts.NAME_CAL, ad), (texts.BEST_NAME["early_mean"], em),
             (texts.NAME_ROLL, mae.get("rolling")), (texts.BEST_NAME["trailing_mean"], mae.get("trailing_mean")))
    who, seen = None, []
    for name, v in order:
        if v is None:
            continue
        if who is None or v < min(seen) - BETTER_TOL:
            who = name
        seen.append(v)
    s1 = f"On this well, {who} was most accurate."
    outside = 100.0 - pct_inside
    unusual = outside > UNUSUAL_PCT
    inputs = (f"most depths had inputs {texts.NAME_OUTSIDE.lower()}" if unusual else (
        f"some depths had inputs {texts.NAME_OUTSIDE.lower()}" if outside >= SHOWN_PCT else
        "all depths had inputs inside the typical range"))
    if rejected and accepted is not None:  # X-5: name the accepted depths, and the rejected rows (red on the page)
        acc = texts.count(accepted, "accepted depth")
        inputs = (f"most of the {acc} had inputs {texts.NAME_OUTSIDE.lower()}" if unusual else (
            f"some of the {acc} had inputs {texts.NAME_OUTSIDE.lower()}" if outside >= SHOWN_PCT else
            f"all {acc} had inputs inside the typical range")) + "; " + texts.rejected_clause(rejected)
    if ad is None:
        return f"{s1} No calibration was made, and {inputs}."
    if ad < zs - BETTER_TOL:
        cal, good = "Calibration helped", True
    elif ad > zs + BETTER_TOL:
        cal, good = "Calibration did not help", False
    else:
        cal, good = "Calibration changed little", None
    joint = "but" if (good is True and outside >= SHOWN_PCT) or (good is False and outside < SHOWN_PCT) else "and"
    return f"{s1} {cal}, {joint} {inputs}."


def matches(row: dict, query: str | None) -> bool:
    """Search: a file name part, or a run number ("12", "#12", "run 12")."""
    q = (query or "").strip().lower()
    if not q:
        return True
    num = q.removeprefix("run").strip().lstrip("#").strip()
    if num.isdigit() and int(num) == int(row["id"]):
        return True
    return q in (row.get("file_name") or "").lower()

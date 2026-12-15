"""Reliability indication: per row and feature inside / outside the training [p1, p99] of
training_ranges_v3.json, and filled optional inputs. The flag warns; it never changes a prediction."""
from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd

from . import features, texts

# Each engineered feature (features.engineer) and the inputs it is made of. A derived feature outside its typical
# range while all of its inputs are inside theirs is an "unusual combination".
DERIVED = {"wob_x_rpm": ("wob", "rpm"), "rotary_power_kW": ("rpm", "torque"), "hydraulic_power_kW": ("spp", "flow")}


def flags(X: pd.DataFrame, ranges: dict, filled: pd.Series | list) -> pd.DataFrame:
    """X: model frame (12 features; NaN where an input is missing and will be filled). filled: per-row list of
    filled input names. A filled (NaN) value is not judged against the range: it is reported as filled."""
    feats = list(X.columns)
    lo = np.array([ranges[f]["p1"] for f in feats])
    hi = np.array([ranges[f]["p99"] for f in feats])
    v = X.to_numpy(float)
    out = (v < lo) | (v > hi)  # NaN compares False -> not outside
    outside = [[feats[j] for j in np.where(out[i])[0]] for i in range(len(X))]
    filled = list(filled)
    # Which outside features are unusual combinations, and their explanation in the flag text
    rows = X.to_dict("records")
    unusual = [[f for f in o if f in DERIVED and _inputs_typical(f, r, ranges)] for o, r in zip(outside, rows)]
    df = pd.DataFrame({"outside_features": outside, "filled_inputs": filled, "unusual_combinations": unusual},
                      index=X.index)
    df["inside_training_range"] = df["outside_features"].map(len) == 0
    df["reliability_flag"] = [_flag_text(o, f, u, r, ranges) for o, f, u, r in zip(outside, filled, unusual, rows)]
    return df


def _words(names):
    return ", ".join(texts.feature_name(n) for n in names)  # plain feature names


def _flag_text(outside, filled, unusual=(), row=None, ranges=None):
    parts = []
    named = [f for f in outside if f not in unusual]
    combo = "; ".join(explain_derived(f, row, ranges)["short"] for f in unusual)
    if named:
        parts.append(texts.FLAG_OUTSIDE.format(features=_words(named))
                     + (", and an " + texts.FLAG_COMBINATION.format(items=combo) if combo else ""))
    elif combo:
        parts.append(texts.FLAG_COMBINATION_ONLY.format(items=combo))
    if filled:
        parts.append(texts.FLAG_FILLED.format(features=_words(filled)))
    return "; ".join(parts) if parts else texts.FLAG_INSIDE


def summary(fl: pd.DataFrame, mask: np.ndarray | None = None) -> dict:
    """% rows inside (all 12 features), % rows with >= 1 filled input, the 3 features most often outside."""
    f = fl if mask is None else fl[mask]
    n = len(f)
    if n == 0:
        return dict(n=0, pct_inside=None, pct_filled=None, top_outside=[])
    cnt = Counter(x for lst in f["outside_features"] for x in lst)
    return dict(n=n, n_outside=int((~f["inside_training_range"]).sum()),
                pct_inside=100.0 * float(f["inside_training_range"].mean()),
                pct_filled=100.0 * float((f["filled_inputs"].map(len) > 0).mean()),
                top_outside=[k for k, _ in cnt.most_common(3)])


# ------------------------------------------------------------------ derived features
def _inside(v, r):
    return v is not None and not np.isnan(v) and r["p1"] <= v <= r["p99"]


def _inputs_typical(f, row, ranges):
    return all(_inside(row.get(c), ranges[c]) for c in DERIVED[f])


def _num(v, c, as_typed):
    """An input value: as typed (Single point) or at the decimals of (well rows, like the tooltip)."""
    return f"{v:.6g}" if as_typed else f"{v:.{texts.RANGE_DEC.get(c, 2)}f}"


def _position(v, r):
    """Where an input sits in its own typical range: low end / middle / high end (thirds), or below / above it."""
    if v < r["p1"]:
        return "below its typical range"
    if v > r["p99"]:
        return "above its typical range"
    x = (v - r["p1"]) / ((r["p99"] - r["p1"]) or 1.0)
    return "at the low end" if x < 1 / 3 else ("at the high end" if x > 2 / 3 else "in the middle")


def _positions_text(f, row, ranges):
    a, b = DERIVED[f]
    pa, pb = _position(row[a], ranges[a]), _position(row[b], ranges[b])
    na, nb = texts.INPUT_SHORT[a], texts.INPUT_SHORT[b]
    if pa == pb and pa.startswith(("at ", "in ")):
        return f"both {na} and {nb} are {pa} of their ranges"
    def one(n, p):
        return f"{n} is {p}" + (" of its range" if p.startswith(("at ", "in ")) else "")
    return f"{one(na, pa)}, {one(nb, pb)}"


def explain_derived(f: str, row: dict | pd.Series, ranges: dict, as_typed: bool = False) -> dict:
    """One derived feature outside its typical range, in plain words with its formula and the real values:
    'WOB × RPM = 0.21 × 71 = 14.9 t·rev/min is below its typical range 28.6 – 2938.8 t·rev/min (both WOB and RPM
    are at the low end of their ranges)'. row: {feature: value} in model units. Ranges are the displayed ones
    (rounded inward); the value gets more decimals if needed, so it never prints equal to a bound."""
    r, v = ranges[f], float(row[f])
    side = "below" if v < r["p1"] else "above"
    lo_s, hi_s = texts.range_bounds(f, r["p1"], r["p99"])
    d = texts.RANGE_DEC.get(f, 2)
    while d < 6 and (float(f"{v:.{d}f}") >= float(lo_s) if side == "below" else float(f"{v:.{d}f}") <= float(hi_s)):
        d += 1
    a, b = DERIVED[f]
    xa, xb = _num(row[a], a, as_typed), _num(row[b], b, as_typed)
    calc = {"wob_x_rpm": f"{xa} × {xb}", "rotary_power_kW": f"2π × {xa} × {xb} / 60",
            "hydraulic_power_kW": f"{xa} × {xb} / 60000"}[f]
    name = texts.feature_name(f)
    lhs = name if name == texts.DERIVED_FORMULA[f] else f"{name} = {texts.DERIVED_FORMULA[f]}"
    unit = texts.FEATURE_UNITS[f]
    rng = f"{lo_s} – {hi_s} {unit}"
    head = f"{lhs} = {calc} = {v:.{d}f} {unit}"
    return dict(feature=f, side=side, inputs=(a, b),
                text=f"{head} is {side} its typical range {rng} ({_positions_text(f, row, ranges)})",
                short=f"{head}, {side} its typical range {rng}")


def precheck(values: dict[str, float | None], ranges: dict) -> dict:
    """Single point, before Predict: values = {measured input: number or None (empty / not valid)} in
    model units. Returns the typed inputs outside their typical range, and the unusual combinations: derived
    features outside their typical range whose inputs are all present and inside theirs (frozen formulas of
    features.engineer)."""
    values = {c: (None if v is None or np.isnan(float(v)) else float(v)) for c, v in values.items()}
    out_fields = [c for c, v in values.items() if v is not None and c in ranges and not _inside(v, ranges[c])]
    row = {c: (np.nan if values.get(c) is None else float(values[c])) for c in features.MEASURED}
    row.update(features.engineer(pd.DataFrame([row])).iloc[0][list(DERIVED)].to_dict())
    combos = [explain_derived(f, row, ranges, as_typed=True) for f in DERIVED
              if not np.isnan(row[f]) and not _inside(row[f], ranges[f]) and _inputs_typical(f, row, ranges)]
    return dict(fields_outside=out_fields, combinations=combos)


def combination_counts(fl: pd.DataFrame) -> dict[str, int]:
    """{derived feature: number of rows where it is an unusual combination} (run report)."""
    cnt = Counter(x for lst in fl.get("unusual_combinations", pd.Series([], dtype=object)) for x in lst)
    return {f: cnt[f] for f in DERIVED if cnt[f]}

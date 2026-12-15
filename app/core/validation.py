"""Input validation V-1..V-11, unit conversion (s.6a) and optional 1 m binning.

- Unit factors are read from scripts_v3/config_v3.py (no new numbers).
- G5 ranges come from app_features_v3.json (= config_v3.G5_RANGES_V3); actual ROP from config_v3.G5_RANGES.
- Binning imports scripts_v3/b09_clean.py bin_rows unchanged. Its module global VARS is set once, here, to
  rop + the 9 measured inputs: the same redirection pattern 09_clean_v3.py uses for hook_load.
Rejected rows never reach the model (IR 3.5.1 "shall not accept or pass to the model")."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import texts
from .features import MEASURED, REQUIRED_COLUMNS, REQUIRED_VALUES, TARGET
from .loading import ensure_scripts_path

ensure_scripts_path()
import b09_clean as M9  # noqa: E402  (frozen pipeline module, imported unchanged)
import config_v3 as C  # noqa: E402

TEMPLATE_COLUMNS = ["depth_m", "wob", "rpm", "torque", "flow", "spp", "mud_density", "hook_load", "inclination",
                    "rop"]
BIN_VARS = ["rop"] + MEASURED[1:]
M9.VARS = list(BIN_VARS)  # set once at import, identical for every session

# source unit -> factor to the target unit, all from config_v3 (a)
UNIT_OPTIONS = {
    "depth_m": {"m": 1.0},
    "wob": {"t": C.UNIT_LABEL_FACTOR["wob"]["t"], "kN": C.ALLOWED_CORRECTIONS["kN->t"]["factor"]},
    "rpm": {"rev/min": C.UNIT_LABEL_FACTOR["rpm"]["rpm"]},
    "torque": {"kN.m": C.UNIT_LABEL_FACTOR["torque"]["kN.m"], "N.m": C.UNIT_LABEL_FACTOR["torque"]["N.m"],
               "kft.lbf": C.ALLOWED_CORRECTIONS["kft.lbf->kN.m"]["factor"]},
    "flow": {"L/min": C.UNIT_LABEL_FACTOR["flow"]["L/min"], "m3/s": C.UNIT_LABEL_FACTOR["flow"]["m3/s"]},
    "spp": {"kPa": C.UNIT_LABEL_FACTOR["spp"]["kPa"], "Pa": C.UNIT_LABEL_FACTOR["spp"]["Pa"],
            "psi": C.ALLOWED_CORRECTIONS["psi->kPa"]["factor"], "bar": C.ALLOWED_CORRECTIONS["bar->kPa"]["factor"]},
    "mud_density": {"g/cm3": C.UNIT_LABEL_FACTOR["mud_density"]["g/cm3"], "sg": C.DDR_UNIT_FACTOR["sg"],
                    "kg/m3": C.UNIT_LABEL_FACTOR["mud_density"]["kg/m3"],
                    "ppg": C.ALLOWED_CORRECTIONS["ppg->g/cm3"]["factor"]},
    "hook_load": {"kN": 1.0},
    "inclination": {"deg": 1.0},
    "rop": {"m/h": C.UNIT_LABEL_FACTOR["rop"]["m/h"]},
}
DEFAULT_UNITS = {c: next(iter(u)) for c, u in UNIT_OPTIONS.items()}


def valid_ranges(app_features: dict) -> dict[str, tuple[float, float]]:
    """G5 ranges per column: inputs from app_features_v3.json, actual ROP from config_v3.G5_RANGES."""
    rng = {f["name"]: tuple(f["valid_range"]) for f in app_features["features"] if "valid_range" in f}
    rng["rop"] = tuple(C.G5_RANGES["rop"])
    rng["depth_m"] = (0.0, math.inf)  # numeric and >= 0; no G5 range is defined for depth
    return rng


@dataclass
class Rejection:
    row: int
    depth: object
    column: str
    value: str
    reason: str
    message: str


@dataclass
class ValidationResult:
    data: pd.DataFrame = None                   # accepted rows, numeric, target units, sorted by depth
    rejected: list = field(default_factory=list)
    blocking: list = field(default_factory=list)  # messages that stop the run
    notices: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    rows_total: int = 0
    binned: bool = False
    rows_before_binning: int = None
    offer_binning: bool = False
    median_spacing: float = None

    @property
    def ok(self) -> bool:
        return not self.blocking and self.data is not None and len(self.data) > 0


def _message(row, depth, col, value, reason, rng):
    lo, hi = rng.get(col, (None, None))
    if lo is not None:  # bounds rounded inward at the decimals of
        lo, hi = texts.range_bounds(col, lo, hi)
        hi = "no upper limit" if hi is None else hi
    return texts.MSG_ROW.format(row=row, depth=depth, label=texts.LABELS.get(col, col), value=value, reason=reason,
                                lo=lo if lo is not None else "-", hi=hi if hi is not None else "-",
                                unit=texts.UNITS.get(col, ""))


def convert_units(df: pd.DataFrame, units: dict[str, str] | None) -> pd.DataFrame:
    """Multiply numeric columns by the factor of the chosen source unit (before validation, a)."""
    out = df.copy()
    for col, unit in (units or {}).items():
        if col in out.columns:
            factor = UNIT_OPTIONS[col][unit]
            out[col] = out[col] * factor
    return out


def bin_to_1m(df: pd.DataFrame) -> pd.DataFrame:
    """1 m median bins with the training rule: b09_clean.bin_rows (depth_m = floor(depth), median per bin and
    variable of the values present). No on-bottom filter and no other cleaning step."""
    rows = []
    for rec in df.to_dict("records"):
        r = {"depth_md": float(rec["depth_m"])}
        for v in BIN_VARS:
            x = rec.get(v, np.nan)
            r[v] = None if x is None or (isinstance(x, float) and math.isnan(x)) else float(x)
        rows.append(r)
    bins = M9.bin_rows(rows)
    out = pd.DataFrame([{"depth_m": b, **{v: (np.nan if m[v] is None else m[v]) for v in BIN_VARS}}
                        for b, m in sorted(bins.items())])
    return out[["depth_m"] + BIN_VARS]


def column_status(values: pd.Series, col: str, unit: str | None, g5: dict, ranges: dict) -> dict:
    """X-2: row check of one mapped file column on the mapping step, before the run, with the rules of validate()
    and reliability.flags (nothing is computed differently): values as read (text), converted to the model's unit
    with the chosen source unit; per row:
      empty    - no value (rejected when col is in REQUIRED_VALUES, otherwise left to the model's fill rule);
      invalid  - a required value missing, a non-numeric value, or a number outside the valid (G5) range, inclusive;
      outside  - a valid number outside the typical range [p1, p99] (model inputs only; None for a column without one).
    Counts are over the file's rows (before any 1 m binning)."""
    text = values.astype("string")
    present = (text.notna() & (text.str.strip() != "")).fillna(False).to_numpy(bool)
    num = pd.to_numeric(values, errors="coerce").astype(float).to_numpy()
    num = num * UNIT_OPTIONS[col][unit or DEFAULT_UNITS[col]]
    lo, hi = g5.get(col, (-math.inf, math.inf))
    numeric = present & ~np.isnan(num)
    with np.errstate(invalid="ignore"):
        in_valid = numeric & (num >= lo) & (num <= hi)
    empty = ~present
    invalid = (present & ~in_valid) | (empty if col in REQUIRED_VALUES else np.zeros(len(num), bool))
    outside = None
    if col in ranges:
        r = ranges[col]
        with np.errstate(invalid="ignore"):
            outside = int((in_valid & ~((num >= r["p1"]) & (num <= r["p99"]))).sum())
    return dict(rows=int(len(num)), empty=int(empty.sum()), invalid=int(invalid.sum()), outside=outside,
                filled=col not in REQUIRED_VALUES and col != "rop")


def median_spacing(depths: np.ndarray | pd.Series) -> float | None:
    d = np.sort(np.asarray(depths, dtype=float))
    return float(np.median(np.diff(d))) if len(d) > 1 else None


def validate(raw: pd.DataFrame, app_features: dict, units: dict[str, str] | None = None,
             bin_1m: bool = False) -> ValidationResult:
    """raw: DataFrame with template column names (mapping already applied), values as read (text or numbers).
    Returns a ValidationResult. Row numbers are 1-based data rows of the file (header excluded)."""
    res = ValidationResult(rows_total=len(raw))
    rng = valid_ranges(app_features)
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in raw.columns]  # V-3 columns (torque included)
    if missing_cols:
        res.blocking += [texts.MSG_MISSING_COLUMN.format(label=texts.LABELS[c]) for c in missing_cols]
        return res
    cols = [c for c in TEMPLATE_COLUMNS if c in raw.columns]
    text = raw[cols].astype("string")
    num = raw[cols].apply(pd.to_numeric, errors="coerce").astype(float)
    num = convert_units(num, units)
    bad_rows = set()
    # The cell values as plain lists, read once per column; the same values and checks as text[c].iloc[i] /
    # num[c].iloc[i] (pd.NA for an empty text cell, float NaN for a non-numeric one), without one pandas lookup per
    # cell (about 20 000 for the F-4 demo, most of the run time)
    text_l = {c: text[c].tolist() for c in cols}
    num_l = {c: num[c].tolist() for c in cols}
    for i in range(len(raw)):
        row_no = i + 1
        depth_txt = text_l["depth_m"][i]
        depth_show = depth_txt if pd.notna(depth_txt) else "-"
        for c in cols:
            t, v = text_l[c][i], num_l[c][i]
            present = pd.notna(t) and str(t).strip() != ""
            if not present:
                if c in REQUIRED_VALUES:  # V-3 values; an empty torque stays NaN and is flagged
                    res.rejected.append(Rejection(row_no, depth_show, c, "", texts.REASON_MISSING,
                                                  _message(row_no, depth_show, c, "", texts.REASON_MISSING, rng)))
                    bad_rows.add(i)
                continue
            if math.isnan(v):  # V-1 non-numeric
                res.rejected.append(Rejection(row_no, depth_show, c, str(t), texts.REASON_NOT_NUMERIC,
                                              _message(row_no, depth_show, c, t, texts.REASON_NOT_NUMERIC, rng)))
                bad_rows.add(i)
                continue
            lo, hi = rng.get(c, (-math.inf, math.inf))
            if not (lo <= v <= hi):  # V-2 G5 range (inclusive), in target units
                res.rejected.append(Rejection(row_no, depth_show, c, str(t), texts.REASON_RANGE,
                                              _message(row_no, depth_show, c, t, texts.REASON_RANGE, rng)))
                bad_rows.add(i)
    keep = [i for i in range(len(raw)) if i not in bad_rows]
    data = num.iloc[keep].reset_index(drop=True)
    for c in TEMPLATE_COLUMNS:
        if c not in data.columns:
            data[c] = np.nan
    data = data[TEMPLATE_COLUMNS]
    if bin_1m and len(data):
        res.rows_before_binning = len(data)
        data = bin_to_1m(data)
        res.binned = True
        res.notices.append(texts.bin_done(res.rows_before_binning, len(data)))
    if len(data) == 0:  # V-8
        res.blocking.append(texts.MSG_NO_ROWS)
        return res
    dup = data["depth_m"][data["depth_m"].duplicated(keep=False)]
    sp = median_spacing(data["depth_m"])
    res.median_spacing = sp
    if len(dup):  # V-6
        res.offer_binning = True
        res.blocking.append(texts.MSG_DUPLICATES.format(depths=", ".join(f"{d:g}" for d in sorted(set(dup)))))
        return res
    if not data["depth_m"].is_monotonic_increasing:  # V-7
        data = data.sort_values("depth_m", kind="stable").reset_index(drop=True)
        res.notices.append(texts.SORTED_NOTICE)
    if sp is not None and sp < 1.0:  # V-10
        res.offer_binning = True
    elif sp is not None and sp > 1.0:
        res.warnings.append(texts.SPACING_WIDE)
    res.data = data
    return res


__all__ = ["validate", "bin_to_1m", "convert_units", "UNIT_OPTIONS", "DEFAULT_UNITS", "valid_ranges",
           "TEMPLATE_COLUMNS", "TARGET"]

"""Model input table in the frozen column order; the 3 engineered features (item 5, V-4/V-5).

Formulas from app_features_v3.json, written with the same operation order as scripts_v3/11_verify_freeze_v3.py
engineer, so rebuilt features equal the dataset."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

MEASURED = ["depth_m", "wob", "rpm", "torque", "spp", "flow", "mud_density", "hook_load", "inclination"]
REQUIRED_COLUMNS = ["depth_m", "wob", "rpm", "torque", "flow"]  # must be mapped / present (V-3)
REQUIRED_VALUES = ["depth_m", "wob", "rpm", "flow"]             # a row missing one is rejected (V-3)
# torque: required column, but an empty value is filled by the imputer and flagged, as in training
OPTIONAL = ["spp", "mud_density", "hook_load", "inclination"]
TARGET = "rop"
ENGINEERED = ["wob_x_rpm", "rotary_power_kW", "hydraulic_power_kW"]


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with the 3 engineered features. A NaN input gives a NaN feature, as in training."""
    out = df.copy()
    out["wob_x_rpm"] = out["wob"] * out["rpm"]
    out["rotary_power_kW"] = 2 * math.pi * out["rpm"] * out["torque"] / 60
    out["hydraulic_power_kW"] = out["spp"] * out["flow"] / 60000
    return out


def build_model_frame(df: pd.DataFrame, feature_order: list[str]) -> pd.DataFrame:
    """DataFrame with exactly the frozen 12 columns in the frozen order (missing optional inputs stay NaN)."""
    work = df.copy()
    for col in MEASURED:
        if col not in work.columns:
            work[col] = np.nan
    work = engineer(work)
    X = work[list(feature_order)].astype(float)
    assert_model_frame(X, feature_order)
    return X


def assert_model_frame(X: pd.DataFrame, feature_order: list[str]) -> None:
    """V-4 / V-5 guard: never a numpy array, always named columns in the frozen order."""
    assert isinstance(X, pd.DataFrame), "model input must be a DataFrame with named columns (V-4)"
    assert list(X.columns) == list(feature_order), "model input columns differ from the model's fixed order (V-5)"


def predict(model: object, X: pd.DataFrame, feature_order: list[str]) -> np.ndarray:
    assert_model_frame(X, feature_order)
    return np.asarray(model.predict(X), dtype=float)


def filled_columns(df: pd.DataFrame) -> pd.Series:
    """Per row: the measured inputs that are missing and will be filled by the imputer.
    After validation only optional inputs can be missing; the check covers all 8 so nothing is filled silently."""
    cols = MEASURED[1:]
    miss = pd.DataFrame({c: (df[c].isna() if c in df.columns else pd.Series(True, index=df.index)) for c in cols})
    return miss.apply(lambda r: [c for c in cols if r[c]], axis=1)

"""'Why this prediction': LightGBM's built-in pred_contrib.

The fitted imputer and scaler are applied first (final_model[:-1]); they act on each column separately, so
contribution i belongs to input column i. The 12 contributions + the expected value sum to the zero-shot
prediction (UT-16). Contributions describe the model, not the physics (texts.CONTRIB_HELP)."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from .features import assert_model_frame

# TreeSHAP rows are computed independently, so more threads give bit-identical values (UT-45 checks
# np.array_equal with 1 thread); 4 threads cut the F-4 demo from about 2.7 s to 0.9 s. Only this call uses them;
# the model's own predictions keep its frozen n_jobs.
CONTRIB_THREADS = max(1, min(4, os.cpu_count() or 1))


def contributions(model: object, X: pd.DataFrame, feature_order: list[str],
                  num_threads: int | None = None) -> pd.DataFrame:
    assert_model_frame(X, feature_order)
    Xt = model[:-1].transform(X)
    c = model[-1].predict(Xt, pred_contrib=True, num_threads=num_threads or CONTRIB_THREADS)
    return pd.DataFrame(np.asarray(c, dtype=float), columns=list(feature_order) + ["expected_value"],
                        index=X.index)


def top_contributions(row: pd.Series, k: int = 5) -> tuple[list[tuple[str, float]], float, float]:
    """row: one row of contributions(). Returns [(feature, value)] top k by |value|, then others and baseline."""
    feats = row.drop("expected_value")
    order = feats.abs().sort_values(ascending=False).index
    top = [(f, float(feats[f])) for f in order[:k]]
    others = float(feats[order[k:]].sum())
    return top, others, float(row["expected_value"])


def top_features_overall(contrib: pd.DataFrame, k: int = 3) -> list[str]:
    """The k features with the largest mean absolute contribution over the well (contributions track)."""
    return list(contrib.drop(columns="expected_value").abs().mean().sort_values(ascending=False).index[:k])

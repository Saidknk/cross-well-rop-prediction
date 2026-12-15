"""Thin wrapper around the frozen adaptation code (item 4).

adapt_wellbore and metrics are imported from scripts_v3/m12_nested_lowo.py, never copied. Early rows are
depth < d0 + K with a valid actual ROP; evaluation rows are depth >= d0 + EVAL_FROM. The unclipped slope b is
computed with the formula of 14_f4_locked_test_v3.py for display only; predictions always come from
adapt_wellbore."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import texts
from .loading import ensure_scripts_path

ensure_scripts_path()
import m12_nested_lowo as m12  # noqa: E402  (frozen modelling core, imported unchanged)

adapt_wellbore = m12.adapt_wellbore
metrics = m12.metrics
EVAL_FROM = m12.EVAL_FROM


@dataclass
class AdaptResult:
    d0: float
    early: np.ndarray
    eval: np.ndarray
    n_early: int
    n_eval: int
    has_actual: bool
    adapted: np.ndarray = None
    early_mean_pred: np.ndarray = None
    early_mean_value: float = None
    info: dict = field(default_factory=dict)
    rule: str = "no_actual"
    a: float = None
    b: float = None
    b_unclipped: float = None
    b_clipped: bool = False
    metrics: dict = field(default_factory=dict)
    K: float = None                    # set only for rule "short_well" (status text)

    @property
    def used(self) -> bool:
        return self.rule in ("shift", "shift_var0", "linear")

    def status_text(self) -> str:
        if self.rule == "none":
            return texts.ADAPT_STATUS["none"].format(n=self.n_early)
        if self.rule == "shift":
            return texts.ADAPT_STATUS["shift"].format(n=self.n_early)
        if self.rule in ("shift_var0", "no_actual"):
            return texts.ADAPT_STATUS[self.rule]
        if self.rule == "short_well":
            return texts.ADAPT_STATUS["short_well"].format(end=self.d0 + self.K, K=self.K)
        return texts.ADAPT_STATUS["linear"].format(a=self.a, b=self.b)

    def clipped_text(self) -> str:
        if not self.b_clipped:
            return ""
        bound = max(m12.B_CLIP) if self.b_unclipped > max(m12.B_CLIP) else min(m12.B_CLIP)
        return texts.CLIPPED.format(bound=bound, fitted=self.b_unclipped)


def _unclipped_b(p_e, y_e):
    vp = float(np.var(p_e))
    if vp == 0:
        return None
    return float(np.mean((p_e - p_e.mean()) * (y_e - y_e.mean())) / vp)


def run(depth: np.ndarray, y: np.ndarray | None, p: np.ndarray, method: str, K: float) -> AdaptResult:
    """depth, y (actual ROP, NaN where missing), p (zero-shot) for one wellbore, any order of rows."""
    depth = np.asarray(depth, dtype=float)
    p = np.asarray(p, dtype=float)
    y = np.full_like(p, np.nan) if y is None else np.asarray(y, dtype=float)
    d0 = float(depth.min())
    has_y = ~np.isnan(y)
    early = (depth < d0 + K) & has_y
    ev = depth >= d0 + EVAL_FROM
    r = AdaptResult(d0=d0, early=early, eval=ev, n_early=int(early.sum()), n_eval=int(ev.sum()),
                    has_actual=bool(has_y.any()))
    if not r.has_actual:
        return r
    r.adapted, r.info = adapt_wellbore(y, p, early, method)
    # below N_MIN_ADAPT early rows adapt_wellbore returns the zero-shot copy for every method, so there is no
    # early-mean reference to show
    if r.n_early >= m12.N_MIN_ADAPT:
        r.early_mean_pred, info_e = adapt_wellbore(y, p, early, "early_mean")
        r.early_mean_value = info_e.get("early_mean")
    flag = r.info.get("flag", "")
    if r.n_early < m12.N_MIN_ADAPT:
        r.rule = "none"
    elif method == "linear":
        r.a, r.b = r.info["a"], r.info["b"]
        if flag:
            r.rule = "shift" if r.n_early < m12.N_MIN_SLOPE else "shift_var0"
        else:
            r.rule = "linear"
            r.b_unclipped = _unclipped_b(p[early], y[early])
            r.b_clipped = r.b_unclipped is not None and r.b_unclipped != r.b
    else:
        r.rule = "shift"
    m = ev & has_y
    if m.any():
        r.metrics["zero_shot"] = metrics(y[m], p[m])
        r.metrics["adapted"] = metrics(y[m], r.adapted[m])
        if r.early_mean_pred is not None:
            r.metrics["early_mean"] = metrics(y[m], r.early_mean_pred[m])
        r.metrics["n"] = int(m.sum())
    return r


def ends_before_full_window(depth: np.ndarray, K: float) -> bool:
    """True when the well ends before d0 + K: the first K m are not complete (no scored depths)."""
    depth = np.asarray(depth, dtype=float)
    return bool(depth.max() < depth.min() + K)


def short_well(r: AdaptResult, K: float) -> AdaptResult:
    """App rule, applied by pipeline.run_well after run: a well that ends before d0 + K is not
    calibrated, as on Replay, where a and b are fitted only once the bit has passed d0 + K. The calibration code
    (run, adapt_wellbore) is unchanged; its fit on the incomplete window is dropped: no a, b, no calibrated
    prediction and no early-mean baseline."""
    return AdaptResult(d0=r.d0, early=r.early, eval=r.eval, n_early=r.n_early, n_eval=r.n_eval,
                       has_actual=r.has_actual, rule="short_well", K=float(K))


def replay(depth: np.ndarray, y: np.ndarray, p: np.ndarray, method: str, K: float,
           bit_depth: float) -> tuple[AdaptResult | None, np.ndarray]:
    """Replay state at a bit depth (UT-19): actual ROP is known only above the bit; the
    adaptation switches on once the bit has passed d0 + K. Returns (AdaptResult or None, above-bit mask)."""
    depth = np.asarray(depth, dtype=float)
    y = np.asarray(y, dtype=float)
    above = depth < bit_depth
    d0 = float(depth.min())
    if bit_depth < d0 + K:
        return None, above
    y_known = np.where(above, y, np.nan)
    return run(depth, y_known, p, method, K), above


def rolling_and_trailing(depth: np.ndarray, y: np.ndarray, p: np.ndarray, window: float, min_rows: int = 5,
                         gap: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Rolling recalibration and its model-free reference, as scripts_v3/16_rolling_recalibration_v3.py. Window =
    the drilled depths in [d - gap - window, d - gap) with actual ROP: strictly above d, so no look-ahead.
    rolling(d) = max(p(d) + mean(y - p), 0); trailing mean(d) = mean(y) over the same window, without the model.
    Fewer than min_rows depths in the window: both fall back to the zero-shot prediction p(d), as the pipeline
    step (a NaN there would hide the KPI)."""
    depth = np.asarray(depth, dtype=float)
    p = np.asarray(p, dtype=float)
    y = np.full_like(p, np.nan) if y is None else np.asarray(y, dtype=float)
    roll, trail = p.copy(), p.copy()
    ok = ~np.isnan(y)
    for i in range(len(p)):
        m = ok & (depth < depth[i] - gap) & (depth >= depth[i] - gap - window)
        if m.sum() >= min_rows:
            roll[i] = max(p[i] + float(np.mean(y[m] - p[m])), 0.0)
            trail[i] = float(np.mean(y[m]))
    return roll, trail


def rolling(depth: np.ndarray, y: np.ndarray, p: np.ndarray, window: float, min_rows: int = 5,
            gap: float = 0.0) -> np.ndarray:
    """The model prediction re-centred on its mean error over the last `window` m drilled (rolling_and_trailing)."""
    return rolling_and_trailing(depth, y, p, window, min_rows, gap)[0]


def trailing_mean(depth: np.ndarray, y: np.ndarray, p: np.ndarray, window: float, min_rows: int = 5,
                  gap: float = 0.0) -> np.ndarray:
    """The mean actual ROP over the last `window` m drilled, without the model (same window and rule)."""
    return rolling_and_trailing(depth, y, p, window, min_rows, gap)[1]

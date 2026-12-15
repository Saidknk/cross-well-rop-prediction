"""Named constants shared by the pages and the core (code tidy-up; values unchanged).

- The decision tolerances of the summary, the headline and the error tiles.
- The calibration window K (adaptation_config.json "adaptation" / "K_m") and the rolling window W
  (rolling_config.json "window_m"), read from the packaged configuration in results_v3/package (read only), so a text
  can never disagree with the package. core.loading still checks these files by MD5 before the model is used; the
  fallback values apply only when the files cannot be read, and the app then shows its package error page."""
from __future__ import annotations

import json

from .loading import PACKAGE_DIR

BETTER_TOL = 0.05   # m/h: a prediction counts as better only when its MAE is more than this below (near-ties: earlier)
SHOWN_PCT = 0.05    # %: the smallest share that shows as 0.1 % with one decimal ("some depths ...")
UNUSUAL_PCT = 50    # %: more than this share of depths outside the typical range = "most depths had inputs outside typical range"

_FALLBACK = {"K_m": 150, "window_m": 30}  # only when the package files cannot be read (see the module docstring)


def _config(file: str, *keys: str) -> float:
    try:
        value = json.loads((PACKAGE_DIR / file).read_text(encoding="utf-8"))
        for key in keys:
            value = value[key]
        return value
    except (OSError, ValueError, KeyError, TypeError):
        return _FALLBACK[keys[-1]]


K_M = _config("adaptation_config.json", "adaptation", "K_m")   # calibration window: the first K m of a well
WINDOW_M = _config("rolling_config.json", "window_m")          # rolling recalibration / trailing mean window (m)


def _rolling_vs_trailing() -> dict | None:
    """The macro MAE of B · Rolling vs the trailing mean over the 8 outer folds and its paired Wilcoxon p (G = 0),
    read from results_v3/modelling/rolling/rolling_summary.json (step-16 output, read only), so no text types these
    numbers; None when the file cannot be read (the texts then leave the numbers out)."""
    from .loading import PROJECT_DIR
    try:
        rs = json.loads((PROJECT_DIR / "results_v3" / "modelling" / "rolling" / "rolling_summary.json")
                        .read_text(encoding="utf-8"))
        w = rs["wilcoxon_rolling_vs_trailing_mean"]["G=0"]
        return dict(rolling=float(w["MAE"]["rolling_macro"]), trailing=float(w["MAE"]["trailing_macro"]),
                    p=float(w["MAE"]["p"]), n=int(w["n"]))
    except (OSError, ValueError, KeyError, TypeError):
        return None


ROLLING_VS_TRAILING = _rolling_vs_trailing()


def _f4_snapshot() -> dict | None:
    """The locked-test F-4 block of app/static/validation_snapshot.json (MD5-checked at startup by core.loading), for
    the fixed help texts (reliability flag: MAE inside / outside the typical range; F-4 errors); None when unreadable."""
    from .loading import SNAPSHOT_JSON
    try:
        return json.loads(SNAPSHOT_JSON.read_text(encoding="utf-8"))["f4"]
    except (OSError, ValueError, KeyError, TypeError):
        return None


F4 = _f4_snapshot()

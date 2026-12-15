"""Copied from the one-off check of v3 step 9 (paths v2 -> v3 only).
READ-ONLY gate check (user, V3_SPEC step 9): 15/9-F-12 THKD vs HKLD on the 1 m bins where both exist.
Same path as v3 steps 5-6: stream labels and exclusions of scripts_v3/b08 (imported), label-based kN, then the
scripts_v3/b09 cleaning functions (section clip, row-level on-bottom, G5 0-5000 kN, 1 m medians, bin-level
on-bottom). Writes nothing; prints the numbers."""
import csv
import importlib
import statistics as st
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config_v3 as C  # noqa: E402

M8 = importlib.import_module("b08_convert_correct")
M9 = importlib.import_module("b09_clean")
WB = "15/9-F-12"


class _View:
    G5_RANGES = dict(C.G5_RANGES_V3, thkd=(0.0, 5000.0), hkld=(0.0, 5000.0))

    def __getattr__(self, n):
        return getattr(C, n)


def main():
    units3 = {(r["wellbore"], r["log"], r["mnemonic"]): (r["unit"], r["curveDescription"])
              for r in csv.DictReader(open(C.EXTRACTED3 / "units.csv", encoding="utf-8"))}
    units = M8.X.load_units()
    logs, series07 = M8.X.load_logs(units)
    best = M8.best_from_crosscheck()
    cfg = C.WELLBORES[WB]
    lg = next(l_ for l_ in logs if l_["wellbore"] == WB)
    rows = list(csv.DictReader(open(C.EXTRACTED3 / f"{C.safe_name(WB)}__{C.safe_name(lg['log'])}.csv", encoding="utf-8")))
    labels = M8.label_rows(rows, lg["cands"], lg["names"])
    src = {v: best[(WB, v)] for v in M8.VARS}
    f_ = {m: C.HOOKLOAD_TO_KN[units3[(WB, lg["log"], m)][0]] for m in ("THKD", "HKLD")}
    out = []
    for r, lab in zip(rows, labels):
        if lab in M8.EXCLUDED_LABELS:
            continue
        row = {"depth_md": float(r["depth_md"])}
        for v in M8.VARS:
            s = src[v]
            row[v] = None
            if s and s[0] == lg["short"] and s[2] == lab and r.get(s[1], "") != "":
                fac = C.UNIT_LABEL_FACTOR[v][units[(WB, lg["log"], s[1])]]
                for k in M8.CORRECTIONS:
                    if k["wellbore"] == WB and k["variable"] == v and s[1] in k["mnemonics"]:
                        fac *= C.ALLOWED_CORRECTIONS[k["allowed"]]["factor"]
                row[v] = float(r[s[1]]) * fac
        row["thkd"] = float(r["THKD"]) * f_["THKD"] if r.get("THKD", "") != "" else None
        row["hkld"] = float(r["HKLD"]) * f_["HKLD"] if r.get("HKLD", "") != "" else None
        if any(row[k] is not None for k in M8.VARS + ["thkd", "hkld"]):
            out.append(row)
    M9.VARS = list(M8.VARS) + ["thkd", "hkld"]
    M9.C = _View()
    top, bot = cfg["top_md"], cfg["bottom_md"]
    rows_ = [r for r in out if top <= r["depth_md"] <= bot]
    rows_ = [r for r in rows_ if not M9.off_bottom(r)]
    rows_ = M9.range_filter(rows_)
    kept = M9.bin_on_bottom(M9.bin_rows(rows_))
    both = [(m["thkd"], m["hkld"]) for m in kept.values() if m["thkd"] is not None and m["hkld"] is not None]
    t = np.array([a for a, _ in both])
    h = np.array([b for _, b in both])
    d, q = t - h, t / h
    rel = np.abs(d) / h
    print("units / descriptions:", {m: units3[(WB, lg["log"], m)] for m in ("THKD", "HKLD")})
    print("kept bins", len(kept), "bins with THKD", sum(m["thkd"] is not None for m in kept.values()),
          "with HKLD", sum(m["hkld"] is not None for m in kept.values()), "both", len(both))
    print(f"median THKD {np.median(t):.1f} kN, median HKLD {np.median(h):.1f} kN")
    print(f"THKD-HKLD median {np.median(d):+.1f} kN, IQR {np.percentile(d, 75) - np.percentile(d, 25):.1f} "
          f"({np.percentile(d, 25):+.1f} .. {np.percentile(d, 75):+.1f})")
    print(f"THKD/HKLD median {np.median(q):.4f}, IQR {np.percentile(q, 75) - np.percentile(q, 25):.4f} "
          f"({np.percentile(q, 25):.4f} .. {np.percentile(q, 75):.4f})")
    print(f"Pearson {stats.pearsonr(t, h).statistic:.4f}, Spearman {stats.spearmanr(t, h).statistic:.4f}")
    print(f"median |THKD-HKLD|/HKLD = {100 * np.median(rel):.2f} %  ->  {'PASS' if np.median(rel) <= 0.03 else 'STOP'}")
    print(f"depth range of common bins: {min(b for b, m in kept.items() if m['thkd'] is not None and m['hkld'] is not None)}"
          f"-{max(b for b, m in kept.items() if m['thkd'] is not None and m['hkld'] is not None)} m")


if __name__ == "__main__":
    main()

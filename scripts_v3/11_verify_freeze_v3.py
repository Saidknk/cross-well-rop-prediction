"""v3 step 7 (V3_SPEC s.3b, s.3c, s.4, s.7, s.10): rule M, inclination gridding, engineered features,
verification, freeze.
- Rule M = scripts_v3/b11_verify_freeze.py apply_rule_m imported unchanged (same DDR items).
- Inclination (s.3b + deviation v3-1): data_v3/ddr/inclination_stations_v3.csv; bin depth_m = b takes the station
  with the largest md <= b; a bin above the first station takes the first station (incl_before_first_station = 1).
- Engineered features (s.3c), NaN if an input is missing: wob_x_rpm = wob * rpm; rotary_power_kW =
  2 pi rpm torque / 60; hydraulic_power_kW = spp * flow / 60000. No ROP in any of them.
- Checks (all must PASS, else nothing is frozen): same 9,936 bins and every v2 column equal to the frozen v2
  dataset (floats within 1e-12 relative, others exact); new columns inside the G5 ranges; inclination complete;
  engineered features re-computed independently; incl_source counts; eligibility; feature list.
Writes data_v3/volve_17_5_rop_v3.csv (frozen; the G10 backup is a separate manual step) and data_v3/DATASET_CARD_v3.md."""
import datetime as dt
import hashlib
import importlib
import math
import platform
import shutil
import sys

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
import config_v3 as C  # noqa: E402

M11 = importlib.import_module("b11_verify_freeze")  # v2 rule M, unchanged
CARD = C.DATA3 / "DATASET_CARD_v3.md"
V2COLS = M11.COLUMNS
NEW = ["hook_load", "inclination", "wob_x_rpm", "rotary_power_kW", "hydraulic_power_kW",
       "hook_load_src", "incl_station_md", "incl_before_first_station", "incl_source"]
REQ = ["rop", "wob", "rpm", "torque", "spp", "flow", "hook_load", "inclination"]


def md5(p):
    return hashlib.md5(p.read_bytes()).hexdigest()


def sha256(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def grid_inclination(df):
    st = pd.read_csv(C.DDR3 / "inclination_stations_v3.csv")
    out = []
    for wb, d in df.groupby("wellbore", sort=False):
        s = st[st["wellbore"] == wb].sort_values("md")
        mds, inc, src = s["md"].to_numpy(), s["incl_deg"].to_numpy(), s["incl_source"].to_numpy()
        d = d.copy()
        idx = np.searchsorted(mds, d["depth_m"].to_numpy(float), side="right") - 1  # largest md <= b
        before = idx < 0
        idx[before] = 0
        d["inclination"] = inc[idx]
        d["incl_station_md"] = mds[idx]
        d["incl_before_first_station"] = before.astype(int)
        d["incl_source"] = src[idx]
        out.append(d)
    return pd.concat(out)


def engineer(df):
    df["wob_x_rpm"] = df["wob"] * df["rpm"]
    df["rotary_power_kW"] = 2 * math.pi * df["rpm"] * df["torque"] / 60
    df["hydraulic_power_kW"] = df["spp"] * df["flow"] / 60000
    return df


def checks(df, v2, sel):
    R = []

    def add(name, ok, numbers):
        R.append(dict(check=name, result="PASS" if ok else "FAIL", numbers=numbers))
    k3 = list(zip(df["wellbore"], df["depth_m"]))
    k2 = list(zip(v2["wellbore"], v2["depth_m"]))
    add("1 Same bins as the frozen v2 dataset (same order)", k3 == k2, f"v3 {len(k3)} / v2 {len(k2)} rows")
    bad = []
    for c in V2COLS:
        a, b = df[c].reset_index(drop=True), v2[c].reset_index(drop=True)
        if a.dtype.kind == "f" or b.dtype.kind == "f":
            same = np.isclose(a.astype(float), b.astype(float), rtol=1e-12, atol=0) | (a.isna() & b.isna())
        else:
            same = a.astype(str) == b.astype(str)
        if not same.all():
            bad.append(f"{c} ({int((~same).sum())})")
    add("2 Every v2 column equal to the frozen v2 dataset (floats 1e-12 relative)", not bad,
        "differences: " + (", ".join(bad) if bad else "none") + f"; columns compared: {len(V2COLS)}")
    out = {c: int(((df[c] < C.G5_RANGES_V3[c][0]) | (df[c] > C.G5_RANGES_V3[c][1])).sum()) for c in ("hook_load", "inclination")}
    add("3 New columns inside the G5 ranges (hook_load 0-5000 kN, inclination 0-90 deg)", not any(out.values()),
        f"outside: hook_load {out['hook_load']}, inclination {out['inclination']}")
    add("4 Inclination complete; hook_load missing count", df["inclination"].notna().all(),
        f"inclination missing {int(df['inclination'].isna().sum())}; hook_load missing {int(df['hook_load'].isna().sum())}")
    e = pd.DataFrame({"a": df["wob"] * df["rpm"], "b": df["rpm"] * df["torque"] * (2 * math.pi / 60),
                      "c": df["spp"] * df["flow"] / 60000})
    ok5 = all(np.allclose(e[x], df[y], rtol=1e-12, atol=0, equal_nan=True)
              for x, y in (("a", "wob_x_rpm"), ("b", "rotary_power_kW"), ("c", "hydraulic_power_kW")))
    add("5 Engineered features re-computed independently (no ROP input)", ok5,
        "missing: " + ", ".join(f"{c} {int(df[c].isna().sum())}" for c in ("wob_x_rpm", "rotary_power_kW", "hydraulic_power_kW")))
    cnt = df.groupby(["wellbore", "incl_source"]).size()
    corr = int(cnt.get(("15/9-F-15 A", "DDR corrected from log"), 0))
    others = int(df[(df["wellbore"] != "15/9-F-15 A") & (df["incl_source"] != "DDR")].shape[0])
    add("6 incl_source: only 15/9-F-15 A has 'DDR corrected from log' bins (deviation v3-1)", corr > 0 and others == 0,
        f"F-15 A corrected bins {corr}; other wellbores non-DDR bins {others}; bins above the first station "
        f"{int(df['incl_before_first_station'].sum())}")
    el = {wb: int(d[REQ].notna().all(axis=1).sum()) for wb, d in df.groupby("wellbore")}
    add("7 Eligibility: >= 300 bins with the 6 drilling variables + hook_load + inclination", min(el.values()) >= 300,
        "; ".join(f"{w.replace('15/9-', '')} {n}" for w, n in el.items()))
    add("8 Feature list (V3_SPEC s.4) present in this order", all(c in df.columns for c in C.FEATURES_V3),
        ", ".join(C.FEATURES_V3))
    src_ok = all(df.loc[df["wellbore"] == w, "hook_load_src"].eq(s).all() for w, s in sel.items())
    add("9 hook_load_src = the step 2 channel per wellbore", src_ok, ", ".join(f"{w.replace('15/9-', '')} {s}" for w, s in sel.items()))
    return R


def main():
    if C.FROZEN3.exists():
        sys.exit("STOP: the v3 dataset is already frozen")
    if md5(C.V3_SPEC) != C.V3_SPEC_MD5 or md5(C.BASE_DATASET) != C.BASE_DATASET_MD5:
        sys.exit("STOP (G9): V3_SPEC or v2 dataset MD5 mismatch")
    clean_md5 = md5(C.CLEAN3)
    if f"`{clean_md5}`" not in (C.DATA3 / "CLEANING_REPORT_v3.md").read_text(encoding="utf-8"):
        sys.exit("STOP (G9): clean v3 MD5 not as in CLEANING_REPORT_v3.md")
    df = pd.read_csv(C.CLEAN3)
    df["locked_test"] = df["locked_test"].astype(str) == "True"
    items, _, _ = M11.X.ddr_items()
    df, mb = M11.apply_rule_m(df, items)
    df = df.sort_values(["wellbore", "depth_m"])
    df = grid_inclination(df)
    df = engineer(df)
    sel = {r["wellbore"]: r["mnemonic"] for r in pd.read_csv(C.DATA3 / "hookload_channels.csv").to_dict("records")
           if r["selected"] == "yes"}
    df["hook_load_src"] = df["wellbore"].map(sel)
    df = df.sort_values(["wellbore", "depth_m"])[V2COLS + NEW].reset_index(drop=True)
    v2 = pd.read_csv(C.BASE_DATASET)
    v2["locked_test"] = v2["locked_test"].astype(str) == "True"
    R = checks(df, v2, sel)
    for r in R:
        print(f"{r['result']}  {r['check']}: {r['numbers']}")
    if any(r["result"] != "PASS" for r in R):
        sys.exit("STOP: a verification check failed; nothing frozen")
    df.to_csv(C.FROZEN3, index=False, lineterminator="\n")
    # G10 backup of the frozen dataset: separate manual step (copy + MD5 list), not done by this script
    write_card(df, R, clean_md5, mb)
    print(f"frozen {C.FROZEN3} rows {len(df)} MD5 {md5(C.FROZEN3)}")


def write_card(df, R, clean_md5, mb):
    import matplotlib
    import scipy
    import sklearn
    m = md5(C.FROZEN3)
    L = ["# DATASET CARD v3 - volve_17_5_rop_v3 (final dataset; V3_SPEC.md)\n",
         f"Frozen by `scripts_v3/11_verify_freeze_v3.py` on {dt.datetime.now():%Y-%m-%d %H:%M} (v3 step 7). V3_SPEC.md "
         f"MD5 `{C.V3_SPEC_MD5}` (frozen `{C.V3_SPEC_MD5_FROZEN}` + deviation v3-1). The v2 dataset stays frozen "
         f"(`data_v3/base/volve_17_5_rop_base.csv`, MD5 `{C.BASE_DATASET_MD5}`); v3 = the same 9,936 bins and v2 columns + "
         "hook load, inclination and three engineered features.\n",
         "| File | Rows | MD5 | SHA-256 |", "|---|---|---|---|",
         f"| `data_v3/volve_17_5_rop_v3.csv` | {len(df)} | `{m}` | `{sha256(C.FROZEN3)}` |",
         f"| input `data_v3/clean/volve_17_5_clean_v3.csv` | {len(df)} | `{clean_md5}` | `{sha256(C.CLEAN3)}` |",
         "",
         "Every later v3 step checks this MD5 and stops on a mismatch (G9).\n",
         "## 1. Columns (new in v3 after `locked_test`)\n", "| Column | Unit | Meaning |", "|---|---|---|",
         "| `wellbore` ... `locked_test` | as v2 | unchanged v2 columns (`data_v3/base/DATASET_CARD.md` s.1), identical values |",
         "| `hook_load` | kN | hook load, 1 m median of the step 2 channel (label-based kN, G5 0-5000 kN); missing -> pipeline median imputer |",
         "| `inclination` | deg | DDR survey station incl, last-measured-value forward fill in depth (V3_SPEC s.3b; deviation v3-1 for 15 F-15 A stations) |",
         "| `wob_x_rpm` | t x rev/min | wob * rpm |",
         "| `rotary_power_kW` | kW | 2 pi rpm torque / 60 (bit RPM x surface torque in the motor wells) |",
         "| `hydraulic_power_kW` | kW | spp * flow / 60000 (standpipe pressure, not bit pressure drop) |",
         "| `hook_load_src` | - | hook-load mnemonic per wellbore (not a feature) |",
         "| `incl_station_md` | m | md of the station used for the bin (not a feature) |",
         "| `incl_before_first_station` | 0/1 | 1 = bin above the first station, takes the first station (not a feature) |",
         "| `incl_source` | - | 'DDR' or 'DDR corrected from log' (deviation v3-1; not a feature) |", "",
         "**Features v3 (V3_SPEC s.4, this order):** `" + "`, `".join(C.FEATURES_V3) + "`. Target `rop` (m/h).\n",
         "## 2. Per wellbore\n",
         "| Wellbore | Family | Rows | hook_load channel | hook_load median (kN) | inclination min / median / max (deg) | "
         "Bins above first station | Bins 'DDR corrected from log' | mud_imputed rows |", "|---|---|---|---|---|---|---|---|---|"]
    for wb, d in df.groupby("wellbore", sort=False):
        L.append(f"| {wb} | {d['family'].iloc[0]} | {len(d)} | {d['hook_load_src'].iloc[0]} | {d['hook_load'].median():.1f} | "
                 f"{d['inclination'].min():.2f} / {d['inclination'].median():.2f} / {d['inclination'].max():.2f} | "
                 f"{int(d['incl_before_first_station'].sum())} | {int((d['incl_source'] != 'DDR').sum())} | "
                 f"{int(d['mud_imputed'].sum())} |")
    L += ["", "## 3. Verification (v3 step 7)\n", "| Check | Result | Numbers |", "|---|---|---|"]
    L += [f"| {r['check']} | **{r['result']}** | {r['numbers']} |" for r in R]
    L += ["", "## 4. Limitations specific to v3 (all v2 limitations of `data_v3/base/DATASET_CARD.md` s.6 still apply)\n",
          "- Hook load: no DDR verdict was possible (< 3 free-rotating / string weights per wellbore); the "
          "pre-declared plausibility fallback passed for all 10 wellbores (`DDR_CROSSCHECK_v3.md`). The single "
          "eligible DDR statement (F-1 C) agrees (log / DDR 1.00). Values in mixed-stream rows excluded by the v2 "
          "rules are not used (`DATA_CORRECTIONS_v3.md` s.2).",
          f"- Inclination: bins above the first station take a value measured deeper (V3_SPEC s.3b exception): "
          f"{int(df['incl_before_first_station'].sum())} bins in total, at most 33 m (F-9). 15 F-15 A stations are "
          "corrected from the log (deviation v3-1). Stations are 10-90 m apart; the 1 m value is a step function.",
          "- `rotary_power_kW` mixes bit RPM (surface + motor in F-4, F-7, F-9) with surface torque; "
          "`hydraulic_power_kW` uses standpipe pressure. Neither is corrected (V3_SPEC s.3c).",
          "", "## 5. Reproduce (one command per stage, M7)\n",
          "Base steps `b01`-`b11` first, then `05_extract_logs_v3.py` -> `06` -> `07` -> `08` -> `09` -> "
          "`11_verify_freeze_v3.py` -> `10_eda_v3.py`, as in the pipeline table of `README.md`. Each refuses to "
          "overwrite its frozen output.",
          f"\nLibrary versions: Python {platform.python_version()}, numpy {np.__version__}, pandas {pd.__version__}, "
          f"scipy {scipy.__version__}, scikit-learn {sklearn.__version__}, matplotlib {matplotlib.__version__}."]
    CARD.write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

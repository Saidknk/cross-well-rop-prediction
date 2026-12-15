"""v3 configuration (V3_SPEC.md), self-contained: the former v2 configuration entries (copied unchanged, only the
data folder renamed to data_v3/base) followed by the v3 additions."""
import os
from pathlib import Path

# SUBMISSION COPY: RAW_ROOT and ROOT were C:\fypw\data_raw and C:\fypw; now relative to this copy
_COPY_ROOT = Path(__file__).resolve().parents[1]
RAW_ROOT = _COPY_ROOT / "data_raw"  # raw inputs (WITSML zip, DDR folder), read in place
# project root for the specs and every output; FYPW_OUT_ROOT is set only by the reproducibility proof
ROOT = Path(os.environ.get("FYPW_OUT_ROOT", str(_COPY_ROOT)))
ZIP = RAW_ROOT / "Volve_WITSML Realtime drilling data (2).zip"
ZIP_PREFIX = "WITSML Realtime drilling data/"
DDR_DIR = RAW_ROOT / "Volve_Well_technical_data (3)" / "Well_technical_data" / "Daily Drilling Report - XML Version"
DATA = ROOT / "data_v3" / "base"  # base chain: the former v2 data steps (7 variables), regenerated
EXTRACTED = DATA / "extracted"
DDR_OUT = DATA / "ddr"
COVERAGE_CHECK = DATA / "COVERAGE_CHECK.md"
EXTRACTION_REPORT = DATA / "EXTRACTION_REPORT.md"

NS = {"w": "http://www.witsml.org/schemas/1series"}
DDR_HOLE_IN = 17.5  # only DDR reports with statusInfo/diaHole == this are extracted
WINDOW_M = 20.0  # log rows kept in [section top - WINDOW_M, section bottom + WINDOW_M]
BIN_M = 1.0  # depth bin used for bins% coverage (same definition as script 03)
LOG_NULL = "-999.25"  # written as empty, as is each curve's header nullValue
TIME_MNEMONICS = ("TIME", "DATETIME", "DTIME", "TIME_DT")  # ISO time column, if a log has one

# variable -> vendor -> candidate mnemonics. Raw names only: no unit conversion here
# (that is step 1.4; known label errors are K1-K7 in PLAN.md).
MNEMONICS = {
    "rop": {"slb": ["ROP", "ROP5", "GS_ROP"], "bhi": ["ROP_AVG"]},
    "wob": {"slb": ["SWOB", "GS_SWOB"], "bhi": ["WOB_AVG"]},
    "rpm": {"slb": ["RPM", "GS_RPM"], "bhi": ["SURF_RPM"]},
    "torque": {"slb": ["TQA", "GS_TQA"], "bhi": ["TORQUE_AVG"]},
    "spp": {"slb": ["SPPA", "GS_SPPA"], "bhi": ["PUMP_AVG"]},
    "flow": {"slb": ["TFLO", "GS_TFLO"], "bhi": ["FLOWIN"]},
    "mud_density": {"slb": ["MWTI", "GS_MWTI", "GS_MDOA"], "bhi": ["MWIN"]},
}
CANDIDATES = [m for v in MNEMONICS.values() for ms in v.values() for m in ms]
VARIABLE_OF = {m: var for var, v in MNEMONICS.items() for ms in v.values() for m in ms}

# Eligible wellbores (PLAN 1.2, expected list). "logs": folder inside ZIP_PREFIX
# (<well folder>/<wellbore idx>/log/<index folder>/<log idx>) -> expected log name,
# checked against each chunk header. "ddr_prefix": DDR XML file name prefix.
WELLBORES = {
    "15/9-F-1": dict(family="F-1", top_md=1358.0, bottom_md=2605.0, vendor="bhi", ddr_prefix="15_9_F_1",
                     logs={"Norway-Statoil-NO 15_$47$_9-F-1 C/4/log/2/20": "DrillDepth"}),
    "15/9-F-1 C": dict(family="F-1", top_md=1364.0, bottom_md=2514.0, vendor="bhi", ddr_prefix="15_9_F_1_C",
                       logs={"Norway-Statoil-NO 15_$47$_9-F-1 C/2/log/2/46": "DrillDepth"}),
    "15/9-F-4": dict(family="F-4", top_md=260.0, bottom_md=1360.0, vendor="slb", ddr_prefix="15_9_F_4",
                     logs={"Norway-StatoilHydro-15_$47$_9-F-4/2/log/2/2":
                           "Real Time MWD/LWD data - 17.5in. section - MD Log"}),
    "15/9-F-7": dict(family="F-7", top_md=210.0, bottom_md=915.0, vendor="slb", ddr_prefix="15_9_F_7",
                     logs={"Norway-Statoil-15_$47$_9-F-7/1/log/2/2":
                           "Real Time MWD/LWD Mudlog Data - 17.5 in. section - MD Log"}),
    # K6: F-9 A logs are a 2009 12.25 in sidetrack and are never used for F-9.
    "15/9-F-9": dict(family="F-9", top_md=226.0, bottom_md=919.0, vendor="slb", ddr_prefix="15_9_F_9",
                     logs={"Norway-StatoilHydro-15_$47$_9-F-9/1/log/2/1":
                           "17.5 in section Combined SLB and Geoservices Data - MD Log"}),
    # K5: drilling channels from the 12.25 in log, GS_MWTI from the 17.5 in log.
    "15/9-F-10": dict(family="F-10", top_md=1403.0, bottom_md=2616.0, vendor="slb", ddr_prefix="15_9_F_10",
                      logs={"Norway-StatoilHydro-15_$47$_9-F-10/1/log/1/6": "12.25 in. Section - MD Log",
                            "Norway-StatoilHydro-15_$47$_9-F-10/1/log/1/1": "17.5 in. Section - MD Log"}),
    "15/9-F-11 T2": dict(family="F-11", top_md=1368.0, bottom_md=2577.0, vendor="bhi", ddr_prefix="15_9_F_11_T2",
                         logs={"Norway-Statoil-NO 15_$47$_9-F-11/1/log/1/3": "DrillDepth"}),
    "15/9-F-12": dict(family="F-12", top_md=1372.0, bottom_md=2572.5, vendor="slb", ddr_prefix="15_9_F_12",
                      logs={"Norway-Statoil-15_$47$_9-F-12/1/log/1/3":
                            "Real Time MWD/LWD Mudlog data - 17.5in. section - MD Log"}),
    "15/9-F-14": dict(family="F-14", top_md=1086.0, bottom_md=2284.0, vendor="slb", ddr_prefix="15_9_F_14",
                      logs={"Norway-StatoilHydro-15_$47$_9-F-14/1/log/1/3": "17 1/2in Section. - MD Log"}),
    "15/9-F-15 A": dict(family="F-15", top_md=1381.0, bottom_md=2591.0, vendor="slb", ddr_prefix="15_9_F_15_A",
                        logs={"Norway-StatoilHydro-15_$47$_9-F-15/1/log/1/1": "17.5in Section - MD Log"}),
}
LOCKED_FAMILY = "F-4"  # G8: post-hoc stress test, never used for any decision

# Step 1.4: label-based unit conversion to the target units. A log value is converted
# ONLY from the unit label written in its XML header (units.csv): value * factor.
TARGET_UNITS = {"rop": "m/h", "wob": "t", "rpm": "rev/min", "torque": "kN.m", "spp": "kPa",
                "flow": "L/min", "mud_density": "g/cm3"}
UNIT_LABEL_FACTOR = {  # variable -> {unit label as written: factor to the target unit}
    "rop": {"m/h": 1.0, "m/s": 3600.0},
    "wob": {"t": 1.0, "kkgf": 1.0, "N": 1 / 9806.65},
    "rpm": {"rpm": 1.0, "c/s": 60.0},
    "torque": {"kN.m": 1.0, "N.m": 1 / 1000},
    "spp": {"kPa": 1.0, "Pa": 1 / 1000},
    "flow": {"L/min": 1.0, "m3/s": 60000.0},
    "mud_density": {"g/cm3": 1.0, "kg/m3": 1 / 1000},
}
# The ONLY correction factors step 1.4b may apply to a mislabelled channel (true unit ->
# target unit), each one only with DDR evidence (G2). No other factor is allowed.
ALLOWED_CORRECTIONS = {
    "psi->kPa": dict(variable="spp", factor=6.894757),
    "kft.lbf->kN.m": dict(variable="torque", factor=1.355818),
    "ppg->g/cm3": dict(variable="mud_density", factor=1 / 8.345),
    "kN->t": dict(variable="wob", factor=1 / 9.80665),
    "bar->kPa": dict(variable="spp", factor=100.0),
}
# Step 1.5, G5: physical ranges in target units (inclusive). A value outside -> empty (value level).
G5_RANGES = {"rop": (0.0, 200.0), "wob": (0.0, 50.0), "rpm": (0.0, 300.0), "torque": (0.0, 80.0),
             "spp": (0.0, 50000.0), "flow": (0.0, 7000.0), "mud_density": (0.8, 2.5)}
ON_BOTTOM_VARS = ("rop", "wob", "rpm")  # PLAN 1.5: on-bottom = WOB > 0, RPM > 0, ROP > 0
ELIGIBLE_MIN_BINS = 300  # PLAN 1.2: 1 m bins with non-null rop, wob, rpm, torque, spp, flow
ELIGIBLE_VARS = ("rop", "wob", "rpm", "torque", "spp", "flow")
LOG_END_MD = {"15/9-F-9": 633.536}  # PLAN 1.2: F-9 kept with its partial section (log ends here)

# DDR comment units (as written) -> factor to the target unit; used for DDR reference values.
DDR_UNIT_FACTOR = {"lpm": 1.0, "l/min": 1.0, "bar": 100.0, "psi": 6.894757, "rpm": 1.0, "knm": 1.0,
                   "mt": 1.0, "t": 1.0, "ton": 1.0, "kn": 1 / 9.80665, "m/hr": 1.0, "sg": 1.0}


def safe_name(s):
    """'15/9-F-1 C' -> '15_9-F-1_C'; 'Real Time MWD/LWD data - 17.5in.' -> 'Real_Time_MWD_LWD_data_-_17.5in.'"""
    out = "".join(c if c.isalnum() or c in "-." else "_" for c in s.strip())
    while "__" in out:
        out = out.replace("__", "_")
    return out.strip("_")


def extracted_csv(wellbore, log_name):
    return EXTRACTED / f"{safe_name(wellbore)}__{safe_name(log_name)}.csv"


def log_chunks(names, folder):
    """Chunk paths of one log in the zip namelist, sorted by (chunk set, chunk) numerically."""
    pre = ZIP_PREFIX + folder + "/"
    out = []
    for n in names:
        if n.startswith(pre) and n.endswith(".xml"):
            parts = n[len(pre):-4].split("/")
            if len(parts) == 2 and all(p.isdigit() for p in parts):
                out.append(((int(parts[0]), int(parts[1])), n))
    return [n for _, n in sorted(out)]


# ---------------- v3 additions (V3_SPEC.md)

V3_SPEC = ROOT / "V3_SPEC.md"
V3_SPEC_MD5_FROZEN = "7be6bb165c58e7225b3b06a01a477cb7"  # as frozen 2026-10-21 (steps 1-3 ran on this)
V3_SPEC_MD5_DEV1 = "e6db2f65f91ffc12046942b8166e9532"  # + deviation v3-1 (steps 4-8 ran on this)
V3_SPEC_MD5_GATE = "785a79955039baaa37331af9768c5b37"  # + step 9 gate note (steps 10-11 ran on this)
V3_SPEC_MD5_F4NOTES = "701ab941ad17df9d5c74df976306971f"  # + F-4 notes (a), (b), step-12 skip (steps 13-14, proof)
V3_SPEC_MD5 = "44587f2a0b341e297d4ccc38d790173b"  # + cleanup note 2026-10-22 (current; checked by every script)
# every version of V3_SPEC.md in order (D7); a result file records the version it ran on (archive/spec/ copies)
V3_SPEC_MD5_HISTORY = (V3_SPEC_MD5_FROZEN, V3_SPEC_MD5_DEV1, V3_SPEC_MD5_GATE, V3_SPEC_MD5_F4NOTES, V3_SPEC_MD5)
F4_LABEL = ("F-4: held-out well unseen by the final model - never used for training, hyperparameter tuning, "
            "model selection or adaptation settings; evaluated once.")  # V3_SPEC s.12 note (a)
V3_DATASET_MD5 = "fb223b181139cfb1b533302e229ee9e3"  # frozen v3 dataset (DATASET_CARD_v3.md)
# deviation v3-1 (V3_SPEC s.12): F-15 A DDR stations of these reports -> incl replaced by the log INCL_CONT_RT
INCL_CORRECTED_REPORTS = {"15/9-F-15 A": ("15_9_F_15_A_2008_12_14.xml", "15_9_F_15_A_2008_12_15.xml")}
DATA_CORRECTIONS3 = None  # set below (needs DATA3)
DATA3 = ROOT / "data_v3"
RESULTS3 = ROOT / "results_v3"
EXTRACTED3 = DATA3 / "extracted"
DATA_CORRECTIONS3 = DATA3 / "DATA_CORRECTIONS_v3.md"
CONVERTED3 = DATA3 / "converted"
CLEAN3 = DATA3 / "clean" / "volve_17_5_clean_v3.csv"
FROZEN3 = DATA3 / "volve_17_5_rop_v3.csv"
DDR3 = DATA3 / "ddr"
# base dataset = the 12 v2 columns of the v3 dataset, byte-identical to the former v2 dataset
BASE_DATASET = DATA / "volve_17_5_rop_base.csv"
BASE_DATASET_MD5 = "1bfb27ec4550804532eef8e333d7aa99"

# s.3a hook load: candidates in priority order, tried in the log that supplies the other drilling channels
HOOKLOAD_PRIORITY = {"bhi": ["HKLD_AVG", "GS_HKLD", "THKD"], "slb": ["HKLD", "GS_HKLD", "THKD"]}
HOOKLOAD_CANDIDATES = ["HKLD_AVG", "HKLD", "GS_HKLD", "THKD"]  # extracted in addition to the v2 candidates
HOOKLOAD_MIN_COVERAGE = 80.0  # % of 1 m bins of the used section
HOOKLOAD_TO_KN = {"kkgf": 9.80665, "t": 9.80665, "tonne": 9.80665, "N": 0.001, "kN": 1.0}  # label-based only
# K5 (DATA_CORRECTIONS.md): F-10 drilling channels come from the 12.25 in log; all other wellbores have one log
DRILLING_LOG = {"15/9-F-10": "12.25 in. Section - MD Log"}

# s.3b inclination: DDR surveyStation of the 17.5 in reports
INCL_TO_DEG = {"dega": 1.0, "deg": 1.0, "rad": 57.29577951308232}
INCL_STOP_DEG = 5.0  # s.3b STOP rule: median |DDR - log| at the station depths
INCL_MATCH_WINDOW_M = 1.0  # log value at a station = median of the channel within +/- 1 m of the station md
# continuous inclination channels considered for the log-vs-DDR comparison (report / STOP rule only)
INCL_LOG_CHANNELS = ["INCL_CONT_RT", "INNM", "INNX", "INNXS", "INRX", "PDINCL", "CRS_CNINC", "GYRO_CINC", "INCB"]

G5_RANGES_V3 = dict(G5_RANGES, hook_load=(0.0, 5000.0), inclination=(0.0, 90.0))  # s.3a, s.3b
FEATURES_V3 = ["depth_m", "wob", "rpm", "torque", "spp", "flow", "mud_density", "hook_load", "inclination",
               "wob_x_rpm", "rotary_power_kW", "hydraulic_power_kW"]  # s.4, exact order


def used_bottom(wb):
    return min(WELLBORES[wb]["bottom_md"], LOG_END_MD.get(wb, float("inf")))


def drilling_log(wb):
    logs = list(WELLBORES[wb]["logs"].values())
    return DRILLING_LOG.get(wb, logs[0])

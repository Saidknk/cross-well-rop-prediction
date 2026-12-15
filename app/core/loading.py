"""Package loading with MD5, cross-reference, version and constant checks.

Only results_v3/package/ is read for the model. Expected MD5s come from app/package_manifest.json (NFR-6).
Any failed check raises PackageError / VersionError; the app then shows the full-page error."""
from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import dataclass, field
from importlib import metadata
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = APP_DIR.parent
PACKAGE_DIR = PROJECT_DIR / "results_v3" / "package"
SCRIPTS_DIR = PROJECT_DIR / "scripts_v3"
MANIFEST = APP_DIR / "package_manifest.json"
FONTS_DIR = APP_DIR / "static" / "fonts"
DEMO_CSV = APP_DIR / "sample_data" / "f4_demo.csv"
TEMPLATE_CSV = APP_DIR / "sample_data" / "rop_input_template.csv"
SNAPSHOT_JSON = APP_DIR / "static" / "validation_snapshot.json"  # frozen validation numbers

VERSION_PACKAGES = {"numpy": "numpy", "pandas": "pandas", "scikit-learn": "scikit-learn",
                    "lightgbm": "lightgbm", "joblib": "joblib"}


class PackageError(Exception):
    """A package file is missing or differs from the manifest (names the file and both MD5s)."""

    def __init__(self, file, expected, found, detail=""):
        self.file, self.expected, self.found = file, expected, found
        super().__init__(f"{file}: expected MD5 {expected}, found {found}" + (f" ({detail})" if detail else ""))


class VersionError(Exception):
    """An installed library version differs from the frozen versions (pickle compatibility)."""


def md5(path: str | Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_scripts_path() -> None:
    """Put scripts_v3/ on sys.path so the frozen modules are imported, never copied (item 4).
    Bytecode writing is switched off first, so importing never creates scripts_v3/__pycache__."""
    sys.dont_write_bytecode = True
    p = str(SCRIPTS_DIR)
    if p not in sys.path:
        sys.path.insert(0, p)


def load_manifest(path: str | Path = MANIFEST) -> dict:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def verify_package(package_dir: str | Path = PACKAGE_DIR, manifest: dict | None = None) -> dict[str, str]:
    """Check every package file against the manifest, then the cross-references inside the JSON files.
    Returns {file name: MD5}. Raises PackageError on the first problem."""
    manifest = manifest or load_manifest()
    package_dir = Path(package_dir)
    found = {}
    for name, expected in manifest["package_files"].items():
        p = package_dir / name
        if not p.exists():
            raise PackageError(name, expected, "missing")
        found[name] = md5(p)
        if found[name] != expected:
            raise PackageError(name, expected, found[name])
    cfg = _read_json(package_dir / "adaptation_config.json")
    feats = _read_json(package_dir / "app_features_v3.json")
    model_md5 = manifest["package_files"]["final_model.joblib"]
    for name, doc in (("adaptation_config.json", cfg), ("app_features_v3.json", feats)):
        if doc.get("model_md5") != model_md5:
            raise PackageError(name, model_md5, doc.get("model_md5"), "model_md5 field")
    for name in ("adaptation_config.json", "app_features_v3.json", "training_ranges_v3.json", "rolling_config.json"):
        if name not in manifest["package_files"]:
            continue
        doc = _read_json(package_dir / name)
        if doc.get("dataset_md5") != manifest["dataset_md5"]:
            raise PackageError(name, manifest["dataset_md5"], doc.get("dataset_md5"), "dataset_md5 field")
    return found


def verify_demo(manifest: dict | None = None, path: str | Path = DEMO_CSV) -> str:
    manifest = manifest or load_manifest()
    expected = manifest["demo"]["md5"]
    found = md5(path) if Path(path).exists() else "missing"
    if found != expected:
        raise PackageError(manifest["demo"]["path"], expected, found)
    return found


def verify_snapshot(manifest: dict | None = None, path: str | Path = SNAPSHOT_JSON) -> dict:
    """The frozen validation snapshot of the Model & limitations page, checked against the
    manifest like the package files; returns its content."""
    manifest = manifest or load_manifest()
    expected = manifest["validation_snapshot"]["md5"]
    found = md5(path) if Path(path).exists() else "missing"
    if found != expected:
        raise PackageError(manifest["validation_snapshot"]["path"], expected, found)
    return _read_json(path)


def check_versions(cfg: dict) -> None:
    """Installed numpy / pandas / scikit-learn / lightgbm / joblib must equal adaptation_config.json versions."""
    bad = []
    for key, dist in VERSION_PACKAGES.items():
        want = cfg["versions"][key]
        have = metadata.version(dist)
        if have != want:
            bad.append(f"{key} {have} (the model needs {want})")  # X-7: no "frozen" in the app's words
    if bad:
        raise VersionError("Installed versions differ from the versions the model was fixed with: " + "; ".join(bad))


def check_adaptation_constants(cfg: dict) -> dict[str, tuple]:
    """The imported m12 constants must equal adaptation_config.json (item 4)."""
    ensure_scripts_path()
    import m12_nested_lowo as m12
    a = cfg["adaptation"]
    checks = {
        "B_CLIP": (tuple(m12.B_CLIP), tuple(a["b_clip"])),
        "N_MIN_ADAPT": (m12.N_MIN_ADAPT, a["min_early_rows_for_adaptation"]),
        "N_MIN_SLOPE": (m12.N_MIN_SLOPE, a["min_early_rows_for_slope"]),
        "method": (a["method"], "linear"),
        "K_m": (a["K_m"], 150),
        "EVAL_FROM": (m12.EVAL_FROM, 150),
    }
    bad = {k: v for k, v in checks.items() if v[0] != v[1]}
    if bad:
        raise PackageError("adaptation_config.json", "constants equal to m12_nested_lowo", str(bad))
    return checks


@dataclass
class Package:
    model: object
    config: dict
    features: list
    app_features: dict
    ranges: dict
    md5s: dict
    medians: dict = field(default_factory=dict)
    snapshot: dict = field(default_factory=dict)  # validation_snapshot.json, set after verify_snapshot
    rolling: dict = field(default_factory=dict)

    @property
    def method(self) -> str:
        return self.config["adaptation"]["method"]

    @property
    def K(self) -> int:
        return int(self.config["adaptation"]["K_m"])


def load_package(package_dir: str | Path = PACKAGE_DIR, manifest: dict | None = None) -> Package:
    """Verify, then load the frozen package. Medians for filling come from the model's fitted imputer
    (item 6); nothing is written to the package folder."""
    manifest = manifest or load_manifest()
    md5s = verify_package(package_dir, manifest)
    package_dir = Path(package_dir)
    cfg = _read_json(package_dir / "adaptation_config.json")
    check_versions(cfg)
    check_adaptation_constants(cfg)
    import joblib
    model = joblib.load(package_dir / "final_model.joblib")
    features = list(cfg["features"])
    app_features = _read_json(package_dir / "app_features_v3.json")
    if [f["name"] for f in app_features["features"]] != features:
        raise PackageError("app_features_v3.json", "feature order of adaptation_config.json", "different order")
    ranges = _read_json(package_dir / "training_ranges_v3.json")["features"]
    stats = model[0].statistics_
    medians = {f: float(v) for f, v in zip(features, stats)}
    rolling = _read_json(package_dir / "rolling_config.json") if "rolling_config.json" in md5s else {}
    return Package(model=model, config=cfg, features=features, app_features=app_features, ranges=ranges,
                   md5s=md5s, medians=medians, rolling=rolling)


def _read_json(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)

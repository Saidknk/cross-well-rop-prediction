"""Prediction history in SQLite (FR-6, NFR-5). No personal data: no user name, account,
IP address or browser data; session_id is a random UUID4 per Streamlit session. Parameterised queries only."""
from __future__ import annotations

import os
import sqlite3
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .loading import APP_DIR

# ROP_APP_HISTORY_DB points the history at another file (e.g. a temp database for end-to-end tests)
DB_PATH = Path(os.environ.get("ROP_APP_HISTORY_DB", APP_DIR / "data" / "history.db"))

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id         TEXT    NOT NULL,
    timestamp_utc      TEXT    NOT NULL,
    input_mode         TEXT    NOT NULL CHECK (input_mode IN ('csv','manual','demo_f4','replay')),
    file_name          TEXT,
    file_md5           TEXT,
    unit_choices       TEXT,
    binned             INTEGER NOT NULL DEFAULT 0 CHECK (binned IN (0,1)),
    rows_before_binning INTEGER,
    rows_total         INTEGER NOT NULL,
    rows_rejected      INTEGER NOT NULL,
    rows_predicted     INTEGER NOT NULL,
    d0_m               REAL,
    n_early            INTEGER,
    n_eval             INTEGER,
    model_md5          TEXT    NOT NULL,
    config_md5         TEXT    NOT NULL,
    ranges_md5         TEXT    NOT NULL,
    app_version        TEXT    NOT NULL,
    adaptation_used    INTEGER NOT NULL CHECK (adaptation_used IN (0,1)),
    adaptation_rule    TEXT,
    a                  REAL,
    b                  REAL,
    b_unclipped        REAL,
    b_clipped          INTEGER CHECK (b_clipped IN (0,1)),
    mae_zero_shot      REAL,  rmse_zero_shot  REAL,  r2_zero_shot  REAL,
    mae_adapted        REAL,  rmse_adapted    REAL,  r2_adapted    REAL,
    mae_early_mean     REAL,  rmse_early_mean REAL,  r2_early_mean REAL,
    pct_rows_inside    REAL    NOT NULL,
    pct_rows_filled    REAL    NOT NULL,
    zero_shot_single   REAL,
    mae_rolling        REAL,  rmse_rolling       REAL,  r2_rolling       REAL,
    mae_trailing_mean  REAL,  rmse_trailing_mean REAL,  r2_trailing_mean REAL,
    rolling_window_m   REAL
);
CREATE TABLE IF NOT EXISTS single_points (
    run_id       INTEGER PRIMARY KEY REFERENCES runs(id),
    depth_m REAL, wob REAL, rpm REAL, torque REAL, flow REAL,
    spp REAL, mud_density REAL, hook_load REAL, inclination REAL,
    filled_inputs TEXT
);
CREATE INDEX IF NOT EXISTS ix_runs_session ON runs(session_id, timestamp_utc);
"""

RUN_COLUMNS = ["session_id", "timestamp_utc", "input_mode", "file_name", "file_md5", "unit_choices", "binned",
               "rows_before_binning", "rows_total", "rows_rejected", "rows_predicted", "d0_m", "n_early", "n_eval",
               "model_md5", "config_md5", "ranges_md5", "app_version", "adaptation_used", "adaptation_rule", "a",
               "b", "b_unclipped", "b_clipped", "mae_zero_shot", "rmse_zero_shot", "r2_zero_shot", "mae_adapted",
               "rmse_adapted", "r2_adapted", "mae_early_mean", "rmse_early_mean", "r2_early_mean",
               "pct_rows_inside", "pct_rows_filled", "zero_shot_single"] + [
    # The rolling recalibration and the trailing mean of the measured ROP (same scored depths as the other errors)
    # and their window. Added to older databases by connect; NULL for older runs.
    "mae_rolling", "rmse_rolling", "r2_rolling", "mae_trailing_mean", "rmse_trailing_mean", "r2_trailing_mean",
    "rolling_window_m"]
ADDED_COLUMNS = {c: "REAL" for c in RUN_COLUMNS[RUN_COLUMNS.index("zero_shot_single") + 1:]}
POINT_COLUMNS = ["depth_m", "wob", "rpm", "torque", "flow", "spp", "mud_density", "hook_load", "inclination",
                 "filled_inputs"]


def new_session_id() -> str:
    return str(uuid.uuid4())


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def local_time(ts_utc: str, tz_name: str | None = None, offset_min: int | None = None) -> str:
    """'2026-10-26T01:42:00Z' -> '26 Oct 2026, 09:42' in the viewer's timezone: the
    browser's IANA zone if known, else its UTC offset (minutes as JavaScript getTimezoneOffset: UTC - local), else
    the computer's local time. The stored timestamp stays UTC."""
    from zoneinfo import ZoneInfo
    t = datetime.strptime(ts_utc, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    try:
        loc = t.astimezone(ZoneInfo(tz_name)) if tz_name else None
    except Exception:  # noqa: BLE001 - an unknown zone name falls back to the offset
        loc = None
    if loc is None:
        loc = t.astimezone(timezone(timedelta(minutes=-offset_min))) if offset_min is not None else t.astimezone()
    return f"{loc.day} {loc:%b %Y, %H:%M}"


def connect(path: str | Path | None = None) -> sqlite3.Connection:
    path = DB_PATH if path is None else path  # read at call time, so tests can redirect DB_PATH
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    migrate(conn)
    return conn


def migrate(conn: sqlite3.Connection) -> list[str]:
    """Backward compatible schema update: a database made by an earlier version of the app has no
    rolling / trailing-mean columns; they are added (NULL = not recorded for the older runs). Nothing else changes,
    no row is rewritten. Returns the columns added."""
    have = set(columns(conn))
    added = [c for c in ADDED_COLUMNS if c not in have]
    if added:
        with conn:
            for c in added:  # the names come from ADDED_COLUMNS above, never from input
                conn.execute(f"ALTER TABLE runs ADD COLUMN {c} {ADDED_COLUMNS[c]}")
    return added


def write_run(conn: sqlite3.Connection, run: dict, point: dict | None = None) -> int:
    unknown = set(run) - set(RUN_COLUMNS)
    if unknown:
        raise ValueError(f"unknown history columns: {sorted(unknown)}")
    cols = [c for c in RUN_COLUMNS if c in run]
    with conn:
        cur = conn.execute(f"INSERT INTO runs ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
                           [run[c] for c in cols])
        run_id = cur.lastrowid
        if point is not None:
            pcols = [c for c in POINT_COLUMNS if c in point]
            conn.execute(f"INSERT INTO single_points (run_id, {', '.join(pcols)}) "
                         f"VALUES (?, {', '.join('?' * len(pcols))})", [run_id] + [point[c] for c in pcols])
    return run_id


def read_runs(conn: sqlite3.Connection, session_id: str | None = None) -> list[dict]:
    if session_id is None:
        rows = conn.execute("SELECT * FROM runs ORDER BY timestamp_utc, id").fetchall()
    else:
        rows = conn.execute("SELECT * FROM runs WHERE session_id = ? ORDER BY timestamp_utc, id",
                            (session_id,)).fetchall()
    return [dict(r) for r in rows]


def read_point(conn: sqlite3.Connection, run_id: int) -> dict | None:
    r = conn.execute("SELECT * FROM single_points WHERE run_id = ?", (run_id,)).fetchone()
    return dict(r) if r else None


def delete_session(conn: sqlite3.Connection, session_id: str) -> int:
    with conn:
        ids = [r[0] for r in conn.execute("SELECT id FROM runs WHERE session_id = ?", (session_id,))]
        conn.executemany("DELETE FROM single_points WHERE run_id = ?", [(i,) for i in ids])
        conn.execute("DELETE FROM runs WHERE session_id = ?", (session_id,))
    return len(ids)


def columns(conn: sqlite3.Connection, table: str = "runs") -> list[str]:
    return [r[1] for r in conn.execute(f"PRAGMA table_info({table})")]

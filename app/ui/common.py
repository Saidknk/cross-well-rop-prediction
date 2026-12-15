"""Shared Streamlit layer: package cache, run caches, header strip, KPI strip, badges and
the minimal CSS. All computation is delegated to app/core (pipeline, charts, export, history).

The code is in four modules, unchanged: ui/state.py (caches, session, warm-up),
ui/styles.py (colours and CSS), ui/widgets.py (layout pieces and browser components) and ui/readouts.py (numbers,
KPI strip, input ranges, badges). This file re-exports every name the module had, so `from ui import common`
and every common.<name> work."""
# ruff: noqa: F401  (this module only re-exports names)
import sys

sys.dont_write_bytecode = True  # never write bytecode next to scripts_v3

import contextlib  # noqa: E402
import functools  # noqa: E402
import hashlib  # noqa: E402
import html  # noqa: E402
import io  # noqa: E402
import threading  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from core import charts, export, features, history, loading, pipeline, texts, timing, validation  # noqa: E402
from core.constants import K_M  # noqa: E402
from ui.state import (  # noqa: E402
    _load_package, package, package_error, session_id, file_md5, cached_run, cached_contrib, _CONTRIB,
    _CONTRIB_KEEP, _store_contrib, _AVG_BARS, avg_bars, contrib_for, contrib_ready,
    cached_spec, cached_exports, cached_export_chart, cached_export, cached_read, cached_col_status, demo_bytes, template_bytes,
    read_csv_bytes, write_history, read_history, delete_history, _demo_run, _warm_demo, warm_flag,
    demo_flag, drawn_flag, rendered_flag, start_warmup, _spec_id, _READY, _READY_KEEP, arrow_datasets,
    _send_copy, ready_view, view_spec)
from ui.styles import (  # noqa: E402
    UI, PAGE_ICONS, page_material, page_icon, _primary_color, _tint, SIDEBAR, KPI_COLOR, TOOLTIP_CSS,
    tooltip_colors, inject_css, field_styles)
from ui.widgets import (  # noqa: E402
    NOT_MAPPED, _WIDTH_JS, _width_sensor, _SWITCH_JS, _view_switch, view_switch, SKELETON_DELAY, skeleton,
    _WHY_GUESS, track_geometry, _legend_rows, column_fit, fit_for, new_run, card, section, summary_card,
    package_error_page, html_table, msg, _ERRSUM_JS, _error_summary, error_summary, sidebar_status, anchor,
    scroll_to)
from ui.readouts import (  # noqa: E402
    NBH, f2, f1, f3, thousands, words, kpi_strip, KPI_HELP, KPI_LABEL, calibration_text, well_kpis, RANGE_DEC, rnum,
    _bounds_text, valid_text, typical_text, range_hint, map_status, map_summary, headline_html, rejected_box, range_bar, combo_box, combo_names, flag_badges,
    why_items)


__all__ = ["package", "package_error", "session_id", "section", "summary_card", "kpi_strip", "flag_badges",
           "card", "new_run", "msg", "field_styles", "error_summary", "UI",
           "cached_run", "cached_contrib", "cached_spec", "cached_exports", "write_history", "read_history",
           "delete_history", "NOT_MAPPED", "features", "validation", "export"]

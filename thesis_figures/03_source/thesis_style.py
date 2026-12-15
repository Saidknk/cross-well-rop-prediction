"""thesis_style: the ONE design system for every main-text thesis figure.

Sizes      full width 16.0 cm or half width 7.8 cm; heights from HEIGHTS only (5.5 / 7.5 / 10 / 12.5 cm).
Export     PNG 300 dpi + vector PDF with embedded TrueType fonts (pdf.fonttype 42), exact size (no bbox cropping).
Type       one family (IBM Plex Sans if installed, else DejaVu Sans): ticks 9 pt, axis labels 9.5 pt, legend 9 pt,
           other text 9 pt, panel letters 10 pt bold at the top-left of each panel (flush with the panel's outer left
           edge, 6 pt above the axes), no titles, sentence case, units in parentheses.
Axes       left + bottom spines 0.6 pt #444444, outward ticks 3 pt, grid #E6E6E6 on the value axis only, behind data.
Colour     well families = the Okabe-Ito family colours of E1-E14 (b10b_eda_figures.py); F-4 grey + '////' hatch,
           always last, labelled 'F-4 (locked test)'; result colours fixed below; neutrals fixed below;
           heatmaps: ONE sequential map (share / %), ONE diverging map (correlation / signed difference, centred 0).
Order      motor/shallow F-7, F-9 | RSS/deep F-1, F-10, F-11, F-12, F-14, F-15 | F-4, same thin separators, same
           group labels on every figure.
Legend     frameless, one row centred below the axes ('outside lower center'); direct labels where possible.
Labels     value labels 9 pt, offset 2.5 pt from the mark they label (value_label); overlap is checked by thesis_qa.
Rolling    rolling recalibration only together with the trailing mean, and marked 'post-freeze extension' as the
           last, italic entry of the legend row (post_freeze)."""
import hashlib
import re
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, to_hex, to_rgb  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parent  # 03_source
CM = 1 / 2.54
WIDTHS = {"full": 16.0, "half": 7.8}
HEIGHTS = {"S": 5.5, "M": 7.5, "L": 10.0, "XL": 12.5}
DPI = 300
FS_TICK, FS_LABEL, FS_LEGEND, FS_TEXT, FS_LETTER = 9.0, 9.5, 9.0, 9.0, 10.0
LETTER_DY = 6.0       # pt above the axes top
VALUE_OFFSET = 2.5    # pt between a value label and its mark
LW_AXIS, LW_SEP, LW_MARK = 0.6, 0.6, 0.5


def _font():
    names = {f.name for f in font_manager.fontManager.ttflist}
    return "IBM Plex Sans" if "IBM Plex Sans" in names else "DejaVu Sans"


FONT = _font()

# ------------------------------------------------------------------ colours (the ONLY colours allowed)
TEXT, AXIS, GRID, WHITE = "#1A1A1A", "#444444", "#E6E6E6", "#FFFFFF"
NEUTRAL = "#BDBDBD"                                   # neutral fill (non-family category)
OKABE = ["#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7", "#000000"]
LOCKED = "F-4"
_NUMERIC = ["F-1", "F-7", "F-9", "F-10", "F-11", "F-12", "F-14", "F-15"]   # numeric order -> Okabe-Ito order
FAMILY = dict(zip(_NUMERIC, OKABE))
FAMILY[LOCKED] = "#999999"
HATCH_F4 = "////"
ACTUAL, ZERO_SHOT, CALIBRATED, BASELINE = "#1A1A1A", "#D08000", "#0072B2", "#767676"
ROLLING, TRAILING = "#009E73", "#5E3C99"
HATCH_BASELINE = "...."      # baseline bars: grey + dots (greyscale-distinct from calibrated)
HATCH_OUTSIDE = "xxxx"       # outside the typical training range
HATCH_NOT_SCORED = "...."    # first 150 m (calibration window, not scored)
SEQ = LinearSegmentedColormap.from_list("thesis_share", ["#F2F2F2", "#0B2545"])        # share / percentage
DIV = LinearSegmentedColormap.from_list("thesis_signed", ["#5E3C99", "#FFFFFF", "#B35806"])  # signed, centred 0
CMAPS = {"thesis_share": SEQ, "thesis_signed": DIV}
for _c in CMAPS.values():
    matplotlib.colormaps.register(_c, force=True)
PALETTE = {TEXT, AXIS, GRID, WHITE, NEUTRAL, *FAMILY.values(), ACTUAL, ZERO_SHOT, CALIBRATED, BASELINE, ROLLING,
           TRAILING, "#F2F2F2", "#0B2545", "#5E3C99", "#B35806"}
PALETTE = {c.upper() for c in PALETTE}

GROUPS = [("motor,\nshallow", ["F-7", "F-9"]),
          ("RSS,\ndeep", ["F-1", "F-10", "F-11", "F-12", "F-14", "F-15"]),
          ("locked\ntest", [LOCKED])]
ORDER = [f for _, fs in GROUPS for f in fs]
SEL = [f for f in ORDER if f != LOCKED]
GROUP_OF = {f: g for g, fs in GROUPS for f in fs}

plt.rcParams.update({
    "font.family": FONT, "font.size": FS_TEXT, "axes.labelsize": FS_LABEL, "axes.titlesize": FS_LABEL,
    "xtick.labelsize": FS_TICK, "ytick.labelsize": FS_TICK, "legend.fontsize": FS_LEGEND,
    "legend.title_fontsize": FS_LEGEND, "text.color": TEXT, "axes.labelcolor": TEXT, "axes.edgecolor": AXIS,
    "axes.linewidth": LW_AXIS, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
    "axes.axisbelow": True, "axes.facecolor": WHITE, "figure.facecolor": WHITE, "savefig.facecolor": WHITE,
    "axes.prop_cycle": matplotlib.cycler(color=[ZERO_SHOT, CALIBRATED, BASELINE, ROLLING, TRAILING, ACTUAL]),
    "xtick.direction": "out", "ytick.direction": "out", "xtick.major.size": 3, "ytick.major.size": 3,
    "xtick.major.width": LW_AXIS, "ytick.major.width": LW_AXIS, "xtick.color": AXIS, "ytick.color": AXIS,
    "xtick.labelcolor": TEXT, "ytick.labelcolor": TEXT, "xtick.minor.visible": False, "ytick.minor.visible": False,
    "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
    "legend.frameon": False, "legend.handlelength": 1.6, "legend.handletextpad": 0.5,
    "legend.columnspacing": 1.0, "legend.borderaxespad": 0.2, "legend.borderpad": 0.2,
    "lines.linewidth": 1.2, "patch.linewidth": LW_MARK, "patch.edgecolor": AXIS, "hatch.linewidth": 0.6,
    "hatch.color": AXIS, "image.cmap": "thesis_share",
    "boxplot.flierprops.markeredgecolor": AXIS,
    "figure.constrained_layout.h_pad": 4 / 72, "figure.constrained_layout.w_pad": 4 / 72,
    "figure.constrained_layout.hspace": 0.03, "figure.constrained_layout.wspace": 0.03,
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "savefig.dpi": DPI,
})


def flab(f, xaxis=False):
    if f == LOCKED:
        return "F-4\n(locked\ntest)" if xaxis else "F-4 (locked test)"
    return f


# ------------------------------------------------------------------ figure + registry
def new_fig(width="full", height="M", nrows=1, ncols=1, **kw):
    fig, axes = plt.subplots(nrows, ncols, figsize=(WIDTHS[width] * CM, HEIGHTS[height] * CM),
                             layout="constrained", **kw)
    fig._ts = dict(series={}, targets={}, family=[], letters=[], bg=set(), heatmaps=[], numbers_ok=None)
    return fig, axes


def value_axis(ax, which="y"):
    ax.grid(axis=which, color=GRID, lw=0.6, zorder=0)
    from matplotlib.ticker import MaxNLocator
    (ax.xaxis if which == "x" else ax.yaxis).set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 5, 10]))
    ax.set_axisbelow(True)


def heat_axes(ax):
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)


def bg(fig, *artists):
    """background artists (bands, heatmap images, zero lines): text may sit on them."""
    for a in artists:
        fig._ts["bg"].add(a)
    return artists[0] if len(artists) == 1 else artists


def series(fig, ax, name, color, hatch=None, ls=None, marker=None):
    """register a series that must stay distinguishable (colour-blind + greyscale checks)."""
    fig._ts["series"].setdefault(ax, []).append(dict(name=name, color=color, hatch=hatch, ls=ls, marker=marker))


def _boundaries(fams):
    """indices i where a new family group starts (fams = family per position, None = not a family)."""
    out = []
    for i in range(1, len(fams)):
        a, b = fams[i - 1], fams[i]
        if a is None or b is None:
            if a != b:
                out.append(i)
        elif GROUP_OF[a] != GROUP_OF[b]:
            out.append(i)
    return out


def family_axis(fig, ax, which, fams, labels=None, groups=True, ticks=True, group_offset=3.0, xaxis_f4=True,
                positions=None):
    """categorical family axis: tick labels, thin group separators, group labels (x: above axes, y: right).
    fams: family of each position (None for a non-family position such as 'macro'); positions default 0..n-1."""
    n = len(fams)
    pos = list(range(n)) if positions is None else list(positions)
    if labels is None:
        labels = [flab(f, xaxis=(which == "x" and xaxis_f4)) if f else "" for f in fams]
    if ticks:
        (ax.set_xticks if which == "x" else ax.set_yticks)(pos, labels)
    seps = []
    for i in _boundaries(fams):
        c = (pos[i - 1] + pos[i]) / 2
        seps.append((ax.axvline if which == "x" else ax.axhline)(c, color=AXIS, lw=LW_SEP, zorder=1.5))
    bg(fig, *seps) if seps else None
    if groups:
        for gname, gf in GROUPS:
            idx = [pos[i] for i, f in enumerate(fams) if f in gf]
            if not idx:
                continue
            mid = (min(idx) + max(idx)) / 2
            if which == "x":
                ax.annotate(gname, xy=(mid, 1), xycoords=ax.get_xaxis_transform(), xytext=(0, group_offset),
                            textcoords="offset points", ha="center", va="bottom", color=AXIS, fontsize=FS_TEXT,
                            linespacing=1.0)
            else:
                ax.annotate(gname, xy=(1, mid), xycoords=ax.get_yaxis_transform(), xytext=(group_offset + 3, 0),
                            textcoords="offset points", ha="left", va="center", color=AXIS, fontsize=FS_TEXT,
                            linespacing=1.0)
    fig._ts["family"].append(dict(ax=ax, which=which, fams=[f for f in fams if f], labels=labels, fams_all=fams))
    return seps


def _seq_l(color):
    r, g, b = to_rgb(color)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def boxes(fig, ax, data, fams, positions, horizontal=False, widths=0.6):
    bp = ax.boxplot(data, positions=positions, widths=widths, patch_artist=True,
                    orientation="horizontal" if horizontal else "vertical", showfliers=True,
                    flierprops=dict(marker=".", ms=2.0, mfc=AXIS, mec="none", alpha=0.45),
                    medianprops=dict(color=TEXT, lw=1.2), whiskerprops=dict(lw=0.7, color=AXIS),
                    capprops=dict(lw=0.7, color=AXIS))
    for b, med, f in zip(bp["boxes"], bp["medians"], fams):
        b.set_facecolor(FAMILY[f])
        b.set_edgecolor(AXIS)
        b.set_linewidth(LW_MARK)
        if f == LOCKED:
            b.set_hatch(HATCH_F4)
        if _seq_l(FAMILY[f]) < 0.25:
            med.set_color(WHITE)
    return bp


def minus(text):
    """typographic minus for negative numbers (not for ranges such as 0.75-1.33)."""
    return re.sub(r"(?<![\w.])-(?=\d)", "\u2212", text)


def value_label(fig, ax, x, y, text, targets=(), where="top", color=None, **kw):
    """value label at a fixed 2.5 pt offset from (x, y): where = top | bottom | right | left."""
    off = {"top": (0, VALUE_OFFSET), "bottom": (0, -VALUE_OFFSET), "right": (VALUE_OFFSET, 0),
           "left": (-VALUE_OFFSET, 0)}[where]
    ha = {"top": "center", "bottom": "center", "right": "left", "left": "right"}[where]
    va = {"top": "bottom", "bottom": "top", "right": "center", "left": "center"}[where]
    kw.setdefault("ha", ha)
    kw.setdefault("va", va)
    t = ax.annotate(minus(text), xy=(x, y), xytext=off, textcoords="offset points", fontsize=FS_TEXT,
                    color=color or TEXT, **kw)
    fig._ts["targets"][t] = list(targets)
    return t


def cell_text(fig, ax, x, y, text, value, cmap, norm, im, bold=False):
    rgb = cmap(norm(value))[:3]
    t = ax.text(x, y, minus(text), ha="center", va="center", fontsize=FS_TEXT, fontweight="bold" if bold else "normal",
                color=WHITE if _seq_l(rgb) < 0.45 else TEXT)
    fig._ts["targets"][t] = [im]
    return t


def colorbar(fig, ax, im, label, ticks=None):
    cb = fig.colorbar(im, ax=ax, location="right", fraction=0.05, pad=0.03, aspect=22, ticks=ticks)
    cb.outline.set_edgecolor(AXIS)
    cb.outline.set_linewidth(LW_AXIS)
    cb.ax.tick_params(length=3, width=LW_AXIS, color=AXIS, labelsize=FS_TICK, labelcolor=TEXT)
    cb.set_label(label, fontsize=FS_LABEL, color=TEXT)
    fig._ts["heatmaps"].append(dict(ax=ax, im=im, cb=cb))
    bg(fig, im)
    return cb


def legend_below(fig, handles, note=None, ncol=None):
    """the legend row: frameless, centred below the axes; note (post-freeze) is the last, italic entry."""
    hs = list(handles)
    if note:
        hs.append(Line2D([], [], ls="none", marker=None, label=note))
    leg = fig.legend(handles=hs, loc="outside lower center", ncol=ncol or len(hs), frameon=False)
    if note:
        leg.get_texts()[-1].set_style("italic")
    return leg


def post_freeze(panels=None):
    return "post-freeze extension" + (f": panel {panels}" if panels else "")


def panel_letters(fig, axes):
    for i, ax in enumerate(axes):
        t = ax.annotate(f"({chr(97 + i)})", xy=(0, 1), xycoords="axes fraction", xytext=(0, LETTER_DY),
                        textcoords="offset points", ha="left", va="bottom", fontsize=FS_LETTER, fontweight="bold")
        fig._ts["letters"].append([ax, t])


def finalize(fig):
    """run the layout, freeze it, then put each panel letter flush with its panel's outer left edge."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    W, H = fig.bbox.width, fig.bbox.height
    places = []
    for ax, t in fig._ts["letters"]:
        t.set_visible(False)
        left = ax.get_tightbbox(r).x0
        t.set_visible(True)
        top = ax.get_window_extent(r).y1 + LETTER_DY * fig.dpi / 72
        places.append((left, top))
    fig.set_layout_engine("none")
    for (ax, t), (left, top) in zip(fig._ts["letters"], places):
        txt = t.get_text()
        t.remove()
        nt = fig.text(max(left, 1) / W, top / H, txt, ha="left", va="bottom", fontsize=FS_LETTER, fontweight="bold")
        fig._ts["letters"][fig._ts["letters"].index([ax, t])] = [ax, nt]
    fig.canvas.draw()
    return fig


def save(fig, name, outdir):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    w, h = (v * 2.54 for v in fig.get_size_inches())
    assert any(abs(w - x) < 1e-6 for x in WIDTHS.values()), f"{name}: width {w:.2f} cm"
    assert any(abs(h - x) < 1e-6 for x in HEIGHTS.values()), f"{name}: height {h:.2f} cm"
    paths = [outdir / f"{name}.png", outdir / f"{name}.pdf"]
    fig.savefig(paths[0], dpi=DPI, bbox_inches=None)
    fig.savefig(paths[1], bbox_inches=None)
    plt.close(fig)
    return paths


# ------------------------------------------------------------------ small helpers
def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def need_md5(p, expected):
    got = md5(p)
    if got != expected:
        raise SystemExit(f"STOP: MD5 of {p} is {got}, expected {expected}")
    return p


def load_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8").replace("NaN", "null"))


def hexc(c):
    return to_hex(c, keep_alpha=False).upper()


def check_family_source(b10b_path):
    """the family colours must equal scripts_v3/b10b_eda_figures.py (read as text)."""
    src = Path(b10b_path).read_text(encoding="utf-8")
    ok = all(c in src for c in OKABE) and 'COLOR[LOCKED] = "#999999"' in src and 'HATCH4 = "////"' in src
    return bool(ok)

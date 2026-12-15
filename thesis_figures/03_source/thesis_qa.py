"""Automatic quality checks for the main-text figures (run on the live figure after thesis_style.finalize, and on the
saved files). Each check returns (passed: bool, detail: str)."""
import itertools
import sys
from pathlib import Path

import numpy as np
from matplotlib.collections import Collection
from matplotlib.image import AxesImage
from matplotlib.legend import Legend
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.text import Text

sys.path.insert(0, str(Path(__file__).resolve().parent))
import thesis_style as S  # noqa: E402

TOL = 0.5  # px shrink before testing an overlap (rounding of glyph extents)

# ------------------------------------------------------------------ colour science
_M = {"deuteranopia": np.array([[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413],
                                [-0.011820, 0.042940, 0.968881]]),
      "protanopia": np.array([[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216],
                              [-0.003882, -0.048116, 1.051998]])}  # Machado et al. 2009, severity 1.0


def _lin(c):
    c = np.asarray(c, float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _srgb(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)


def simulate(rgb, kind):
    return _srgb(_M[kind] @ _lin(rgb)) if kind else np.asarray(rgb, float)


def lab(rgb):
    lin = _lin(rgb)
    xyz = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]]) @ lin
    xyz = xyz / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > (6 / 29) ** 3, np.cbrt(xyz), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.array([116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])])


def de2000(l1, l2):
    L1, a1, b1 = l1
    L2, a2, b2 = l2
    C1, C2 = np.hypot(a1, b1), np.hypot(a2, b2)
    Cb = (C1 + C2) / 2
    G = 0.5 * (1 - np.sqrt(Cb ** 7 / (Cb ** 7 + 25 ** 7)))
    a1p, a2p = (1 + G) * a1, (1 + G) * a2
    C1p, C2p = np.hypot(a1p, b1), np.hypot(a2p, b2)
    h1p, h2p = np.degrees(np.arctan2(b1, a1p)) % 360, np.degrees(np.arctan2(b2, a2p)) % 360
    dLp, dCp = L2 - L1, C2p - C1p
    dh = h2p - h1p
    if C1p * C2p == 0:
        dh = 0
    elif dh > 180:
        dh -= 360
    elif dh < -180:
        dh += 360
    dHp = 2 * np.sqrt(C1p * C2p) * np.sin(np.radians(dh / 2))
    Lbp, Cbp = (L1 + L2) / 2, (C1p + C2p) / 2
    if C1p * C2p == 0:
        hbp = h1p + h2p
    elif abs(h1p - h2p) <= 180:
        hbp = (h1p + h2p) / 2
    else:
        hbp = (h1p + h2p + 360) / 2 if h1p + h2p < 360 else (h1p + h2p - 360) / 2
    T = (1 - 0.17 * np.cos(np.radians(hbp - 30)) + 0.24 * np.cos(np.radians(2 * hbp))
         + 0.32 * np.cos(np.radians(3 * hbp + 6)) - 0.20 * np.cos(np.radians(4 * hbp - 63)))
    dth = 30 * np.exp(-(((hbp - 275) / 25) ** 2))
    Rc = 2 * np.sqrt(Cbp ** 7 / (Cbp ** 7 + 25 ** 7))
    Sl = 1 + 0.015 * (Lbp - 50) ** 2 / np.sqrt(20 + (Lbp - 50) ** 2)
    Sc, Sh = 1 + 0.045 * Cbp, 1 + 0.015 * Cbp * T
    Rt = -np.sin(np.radians(2 * dth)) * Rc
    return float(np.sqrt((dLp / Sl) ** 2 + (dCp / Sc) ** 2 + (dHp / Sh) ** 2 + Rt * (dCp / Sc) * (dHp / Sh)))


def rgb(c):
    from matplotlib.colors import to_rgb
    return np.array(to_rgb(c))


# ------------------------------------------------------------------ helpers
def _hidden_ticks(fig):
    """tick labels outside the view interval are never drawn: skip them."""
    out = set()
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            lo, hi = sorted(axis.get_view_interval())
            eps = (hi - lo) * 1e-9
            for tk in axis.get_major_ticks() + axis.get_minor_ticks():
                if tk.get_loc() < lo - eps or tk.get_loc() > hi + eps or not tk.get_visible():
                    out |= {tk.label1, tk.label2}
                if not tk.label1.get_visible():
                    out.add(tk.label1)
                if not tk.label2.get_visible():
                    out.add(tk.label2)
    return out


def _texts(fig):
    hidden = _hidden_ticks(fig)
    return [t for t in fig.findobj(Text)
            if t.get_visible() and t.get_text().strip() and t.get_alpha() != 0 and t not in hidden]


def _legend_of(t, legends):
    for lg in legends:
        if t in lg.get_texts():
            return lg
    return None


def _shrink(bb):
    return (bb.x0 + TOL, bb.y0 + TOL, bb.x1 - TOL, bb.y1 - TOL)


def _inter(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _seg_hits(box, p, q):
    """Liang-Barsky: does segment p-q intersect box (x0, y0, x1, y1)?"""
    x0, y0, x1, y1 = box
    dx, dy = q[0] - p[0], q[1] - p[1]
    t0, t1 = 0.0, 1.0
    for pp, qq in ((-dx, p[0] - x0), (dx, x1 - p[0]), (-dy, p[1] - y0), (dy, y1 - p[1])):
        if pp == 0:
            if qq < 0:
                return False
        else:
            t = qq / pp
            if pp < 0:
                t0 = max(t0, t)
            else:
                t1 = min(t1, t)
            if t0 > t1:
                return False
    return True


def _label(t):
    return t.get_text().replace("\n", " ")[:40]


# ------------------------------------------------------------------ checks
def check_text_size(fig):
    bad = []
    ticks = set()
    axlabels = set()
    for ax in fig.axes:
        ticks |= set(ax.get_xticklabels()) | set(ax.get_yticklabels())
        axlabels |= {ax.xaxis.label, ax.yaxis.label}
    letters = {t for _, t in fig._ts["letters"]}
    sizes = []
    for t in _texts(fig):
        s = t.get_fontsize()
        sizes.append(s)
        if s < 9:
            bad.append(f"'{_label(t)}' {s} pt")
        if t in ticks and s != S.FS_TICK:
            bad.append(f"tick '{_label(t)}' {s} pt (want 9)")
        if t in axlabels and s != S.FS_LABEL:
            bad.append(f"axis label '{_label(t)}' {s} pt (want 9.5)")
        if t in letters and (s != S.FS_LETTER or t.get_fontweight() not in ("bold", 700)):
            bad.append(f"letter '{_label(t)}' not 10 pt bold")
        rot = t.get_rotation() % 180
        if rot not in (0, 90):
            bad.append(f"'{_label(t)}' rotated {rot} deg (only 0/90 allowed)")
    return (not bad), (f"min {min(sizes):g} pt" if not bad else "; ".join(bad[:6]))


def check_overlap(fig):
    r = fig.canvas.get_renderer()
    W, H = fig.bbox.width, fig.bbox.height
    texts = _texts(fig)
    legends = [lg for lg in fig.findobj(Legend)]
    boxes = {t: _shrink(t.get_window_extent(r)) for t in texts}
    bad = []
    # text vs text
    for a, b in itertools.combinations(texts, 2):
        if _inter(boxes[a], boxes[b]):
            bad.append(f"text '{_label(a)}' x '{_label(b)}'")
    # legend vs foreign text, legend vs axes area
    for lg in legends:
        lb = _shrink(lg.get_window_extent(r))
        own = set(lg.get_texts())
        for t in texts:
            if t not in own and _inter(lb, boxes[t]):
                bad.append(f"legend x text '{_label(t)}'")
        for ax in fig.axes:
            if ax.get_label() == "<colorbar>":
                continue
            if _inter(lb, _shrink(ax.bbox)):
                bad.append("legend over an axes area")
        if lb[0] < -TOL or lb[1] < -TOL or lb[2] > W + TOL or lb[3] > H + TOL:
            bad.append("legend clipped at the figure edge")
    # in-axes text vs data marks it does not label
    tg = fig._ts["targets"]
    bgs = fig._ts["bg"]
    for ax in fig.axes:
        own_texts = [t for t in texts if t.axes is ax]
        if not own_texts:
            continue
        marks = []
        for p in ax.patches:
            if p in bgs or not p.get_visible() or p is ax.patch:
                continue
            marks.append(("patch", p))
        for ln in ax.lines:
            if ln in bgs or not ln.get_visible():
                continue
            marks.append(("line", ln))
        for c in ax.collections:
            if c in bgs or not c.get_visible():
                continue
            marks.append(("coll", c))
        for t in own_texts:
            box = boxes[t]
            allowed = set(tg.get(t, []))
            for kind, m in marks:
                if m in allowed:
                    continue
                if kind == "patch":
                    if _inter(box, _shrink(m.get_window_extent(r))):
                        bad.append(f"text '{_label(t)}' x bar/patch")
                        break
                elif kind == "line":
                    xy = m.get_transform().transform(np.column_stack(m.get_data()).astype(float))
                    xy = xy[np.isfinite(xy).all(1)]
                    hit = False
                    if m.get_marker() not in (None, "None", "", " ") and len(xy):
                        ms = m.get_markersize() * fig.dpi / 72 / 2
                        mb = (box[0] - ms, box[1] - ms, box[2] + ms, box[3] + ms)
                        hit = bool(((xy[:, 0] > mb[0]) & (xy[:, 0] < mb[2]) & (xy[:, 1] > mb[1])
                                    & (xy[:, 1] < mb[3])).any())
                    if not hit and m.get_linestyle() not in ("None", "", " "):
                        hit = any(_seg_hits(box, xy[i], xy[i + 1]) for i in range(len(xy) - 1))
                    if hit:
                        bad.append(f"text '{_label(t)}' x line '{m.get_label()}'")
                        break
                else:
                    try:
                        offs = m.get_offsets()
                        if len(offs):
                            xy = m.get_offset_transform().transform(offs)
                            if ((xy[:, 0] > box[0]) & (xy[:, 0] < box[2]) & (xy[:, 1] > box[1])
                                    & (xy[:, 1] < box[3])).any():
                                bad.append(f"text '{_label(t)}' x points")
                                break
                    except Exception:  # noqa: BLE001
                        pass
    # value labels / cell texts must stay inside their own axes
    for t in fig._ts["targets"]:
        if t in boxes and t.axes is not None:
            ab = t.axes.bbox
            b = boxes[t]
            if b[0] < ab.x0 - TOL or b[2] > ab.x1 + TOL or b[1] < ab.y0 - TOL or b[3] > ab.y1 + TOL:
                bad.append(f"label '{_label(t)}' outside its axes")
    # clipping at the figure edge
    for t in texts:
        b = t.get_window_extent(r)
        if b.x0 < -TOL or b.y0 < -TOL or b.x1 > W + TOL or b.y1 > H + TOL:
            bad.append(f"text '{_label(t)}' clipped at the figure edge")
    for ax in fig.axes:
        b = ax.get_tightbbox(r)
        if b.x0 < -TOL or b.y0 < -TOL or b.x1 > W + TOL or b.y1 > H + TOL:
            bad.append("axes decorations clipped at the figure edge")
    bad = list(dict.fromkeys(bad))
    return (not bad), ("none" if not bad else "; ".join(bad[:8]) + (f" (+{len(bad) - 8})" if len(bad) > 8 else ""))


def _colours_of(a):
    cs = []
    if isinstance(a, Text):
        cs.append(a.get_color())
        bp = a.get_bbox_patch()
        if bp is not None:
            cs += [bp.get_facecolor(), bp.get_edgecolor()]
    elif isinstance(a, Line2D):
        if a.get_linestyle() not in ("None", "", " "):
            cs.append(a.get_color())
        if a.get_marker() not in (None, "None", "", " "):
            cs += [a.get_markerfacecolor(), a.get_markeredgecolor()]
    elif isinstance(a, Patch):
        if a.get_fill():
            cs.append(a.get_facecolor())
        if a.get_linewidth() > 0:
            cs.append(a.get_edgecolor())
        if a.get_hatch():
            cs.append(a.get_hatchcolor() if hasattr(a, "get_hatchcolor") else a._hatch_color)
    elif isinstance(a, Collection) and a.get_array() is None:
        cs += list(a.get_facecolor()) + list(a.get_edgecolor())
    return cs


def check_colours(fig):
    found, other, cmaps = set(), set(), set()
    for a in fig.findobj():
        if not getattr(a, "get_visible", lambda: True)():
            continue
        if isinstance(a, (AxesImage,)) or (isinstance(a, Collection) and a.get_array() is not None):
            cmaps.add(a.get_cmap().name)
            continue
        for c in _colours_of(a):
            arr = np.asarray(c, float).ravel() if not isinstance(c, str) else None
            if isinstance(c, str):
                if c.lower() == "none":
                    continue
            elif arr.size == 4 and arr[3] == 0:
                continue
            h = S.hexc(c)
            found.add(h)
            if h not in S.PALETTE:
                other.add(h)
    badmaps = cmaps - set(S.CMAPS)
    ok = not other and not badmaps
    det = f"{len(found)} colours, all from the style module" if ok else \
        f"other colours: {sorted(other)}; other colour maps: {sorted(badmaps)}"
    if cmaps:
        det += f"; maps: {', '.join(sorted(cmaps))}"
    return ok, det


def _encoding(s):
    return (s.get("hatch") or "", s.get("ls") or "-", s.get("marker") or "")


def check_cvd(fig):
    worst, bad, notes = None, [], []
    for ax, ser in fig._ts["series"].items():
        for a, b in itertools.combinations(ser, 2):
            other_enc = _encoding(a) != _encoding(b)
            for kind in ("deuteranopia", "protanopia"):
                d = de2000(lab(simulate(rgb(a["color"]), kind)), lab(simulate(rgb(b["color"]), kind)))
                if d < 10 and not other_enc:
                    bad.append(f"{a['name']} vs {b['name']} ({kind}) dE {d:.1f}")
                if d < 10 and other_enc:
                    notes.append(f"{a['name']} vs {b['name']}: dE {d:.1f}, kept apart by hatch/line/marker")
                if not other_enc:
                    worst = d if worst is None else min(worst, d)
    for hm in fig._ts["heatmaps"]:
        cm = hm["im"].get_cmap()
        lo, hi = cm(0.0)[:3], cm(1.0)[:3]
        for kind in ("deuteranopia", "protanopia"):
            d = de2000(lab(simulate(np.array(lo), kind)), lab(simulate(np.array(hi), kind)))
            if d < 10:
                bad.append(f"colour map {cm.name} ends ({kind}) dE {d:.1f}")
            if cm.name == "thesis_signed":
                mid = cm(0.5)[:3]
                for end in (lo, hi):
                    d2 = de2000(lab(simulate(np.array(mid), kind)), lab(simulate(np.array(end), kind)))
                    if d2 < 10:
                        bad.append(f"diverging map centre vs end ({kind}) dE {d2:.1f}")
    if not fig._ts["series"] and not fig._ts["heatmaps"]:
        return True, "no colour-only series (categories labelled on the axis)"
    det = "min dE2000 " + (f"{worst:.1f}" if worst is not None else "n/a") + " (colour-coded pairs)"
    if fig._ts["heatmaps"]:
        det += "; colour-map ends distinct"
    if notes:
        det += "; " + "; ".join(dict.fromkeys(notes))
    return (not bad), (det if not bad else "; ".join(bad))


def check_greyscale(fig):
    bad, worst = [], None
    for ax, ser in fig._ts["series"].items():
        for a, b in itertools.combinations(ser, 2):
            dl = abs(lab(rgb(a["color"]))[0] - lab(rgb(b["color"]))[0])
            if _encoding(a) == _encoding(b):
                worst = dl if worst is None else min(worst, dl)
                if dl < 10:
                    bad.append(f"{a['name']} vs {b['name']} dL* {dl:.1f}")
    for hm in fig._ts["heatmaps"]:
        cm = hm["im"].get_cmap()
        L = [lab(np.array(cm(v)[:3]))[0] for v in np.linspace(0, 1, 11)]
        if cm.name == "thesis_share" and not all(np.diff(L) < 0):
            bad.append("sequential map lightness not monotonic")
    if not fig._ts["series"] and not fig._ts["heatmaps"]:
        return True, "no colour-only series"
    det = ("min dL* " + (f"{worst:.1f}" if worst is not None else "n/a (hatch/line encoded)")
           + ("; sequential map monotonic in lightness; cells carry their values" if fig._ts["heatmaps"] else ""))
    return (not bad), (det if not bad else "; ".join(bad))


def check_family(fig):
    regs = fig._ts["family"]
    if not regs:
        return True, "no family axis"
    bad = []
    for reg in regs:
        fams = list(dict.fromkeys(reg["fams"]))
        want = [f for f in S.ORDER if f in fams]
        if fams != want:
            bad.append(f"order {fams}")
        for f, lab_ in zip(reg["fams_all"], reg["labels"]):
            if f == S.LOCKED and lab_ and lab_.replace("\n", " ") != "F-4 (locked test)":
                bad.append(f"F-4 label '{lab_}'")
    f4 = S.hexc(S.FAMILY[S.LOCKED])
    for p in fig.findobj(Patch):
        if p.get_fill() and isinstance(p, (Rectangle,)) or p.__class__.__name__ == "PathPatch":
            if p.get_fill() and S.hexc(p.get_facecolor()) == f4 and p.get_hatch() != S.HATCH_F4:
                bad.append("F-4 area without hatch")
                break
    return (not bad), ("order + F-4 label/hatch as specified" if not bad else "; ".join(bad))


def check_files(png, pdf, width_cm, height_cm):
    from PIL import Image
    from pypdf import PdfReader
    bad = []
    with Image.open(png) as im:
        dpi = im.info.get("dpi", (0, 0))
        if round(dpi[0]) != 300 or round(dpi[1]) != 300:
            bad.append(f"PNG dpi {dpi}")
        want = (round(width_cm / 2.54 * 300), round(height_cm / 2.54 * 300))
        if abs(im.size[0] - want[0]) > 1 or abs(im.size[1] - want[1]) > 1:
            bad.append(f"PNG size {im.size} != {want}")
    rd = PdfReader(str(pdf))
    fonts = {}
    for page in rd.pages:
        res = page.get("/Resources") or {}
        fd = res.get("/Font") or {}
        stack = [fd[k].get_object() for k in fd]
        xo = res.get("/XObject") or {}
        for k in xo:
            o = xo[k].get_object()
            r2 = o.get("/Resources") or {}
            f2 = r2.get("/Font") or {}
            stack += [f2[k2].get_object() for k2 in f2]
        for f in stack:
            name = str(f.get("/BaseFont"))
            sub = str(f.get("/Subtype"))
            if sub == "/Type3":
                fonts[name] = "Type3 (not embedded TrueType)"
                continue
            desc = []
            if "/DescendantFonts" in f:
                for d in f["/DescendantFonts"]:
                    desc.append(d.get_object().get("/FontDescriptor"))
            else:
                desc.append(f.get("/FontDescriptor"))
            emb = any(d is not None and any(k in d.get_object() for k in ("/FontFile", "/FontFile2", "/FontFile3"))
                      for d in desc)
            fonts[name] = "embedded" if emb else "NOT embedded"
    if any(v != "embedded" for v in fonts.values()):
        bad.append(f"fonts {fonts}")
    if not fonts:
        bad.append("no fonts in PDF")
    return (not bad), ("PNG 300 dpi, PDF fonts embedded: " + ", ".join(sorted({k.lstrip('/').split('+')[-1]
                                                                              for k in fonts}))
                       if not bad else "; ".join(bad))


LIVE_CHECKS = [("text size", check_text_size), ("overlap / clipping", check_overlap), ("colours", check_colours),
               ("colour-blind", check_cvd), ("greyscale", check_greyscale), ("family order / F-4", check_family)]


def run_live(fig):
    return {name: fn(fig) for name, fn in LIVE_CHECKS}

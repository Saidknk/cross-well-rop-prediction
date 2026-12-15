"""preview_main_text.pdf: A4, 2.5 cm margins, every main-text figure at its real thesis size (its own vector PDF placed
1:1), a grey placeholder caption box under it, as many figures per page as fit (two where they fit).
03_source version: Figure 1..16 = Fig01..Fig16. Usage: python make_preview.py <figure folder> <out pdf>"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from pypdf import PdfReader, PdfWriter, Transformation  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import thesis_style as S  # noqa: E402

MAIN = Path(sys.argv[1])
OUT = Path(sys.argv[2])
TMP = OUT.with_name("_preview_base.pdf")
PT = 72 / 2.54
PW, PH, M = 21.0, 29.7, 2.5                 # cm
CAP_GAP, CAP_H, AFTER = 0.4, 1.3, 1.0       # cm
EDA = ["Fig01_wells_overview", "Fig02_cleaning_steps", "Fig03_rop_by_family", "Fig04_missing_values",
       "Fig05_spearman_correlations", "Fig06_early_vs_rest_rop", "Fig07_spearman_by_family", "Fig08_out_of_range"]
RES = ["Fig09_model_comparison", "Fig10_per_family_calibration", "Fig11_f4_locked_test", "Fig12_reliability_flag",
       "Fig13_r2_per_well_vs_pooled", "Fig14_smoothing", "Fig15_rolling_vs_trailing", "Fig16_rolling_tracks"]

# layout: (page, name, x_cm, top_cm, w_cm, h_cm, figure number, chapter)
items, page, y = [], 0, M
for chap, names in (("Data / EDA chapter", EDA), ("Results / Discussion chapter", RES)):
    if items:
        page, y = page + 1, M
    for n in names:
        r = PdfReader(str(MAIN / f"{n}.pdf")).pages[0]
        w, h = float(r.mediabox.width) / PT, float(r.mediabox.height) / PT
        need = h + CAP_GAP + CAP_H
        if y + need > PH - M + 1e-6:
            page, y = page + 1, M
        items.append((page, n, M, y, w, h, len(items) + 1, chap))
        y += need + AFTER
npages = page + 1

with PdfPages(TMP) as pdf:
    for p in range(npages):
        fig = plt.figure(figsize=(PW / 2.54, PH / 2.54))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, PW)
        ax.set_ylim(PH, 0)
        ax.axis("off")
        ax.add_patch(Rectangle((M, M), PW - 2 * M, PH - 2 * M, fill=False, ec=S.GRID, lw=0.4, ls=(0, (2, 2))))
        mine = [it for it in items if it[0] == p]
        ax.text(M, M - 0.6, f"{mine[0][7]} (main text) - preview, page {p + 1} of {npages}", fontsize=8,
                color=S.AXIS, va="bottom")
        for _, n, x, top, w, h, num, _c in mine:
            cy = top + h + CAP_GAP
            ax.add_patch(Rectangle((x, cy), PW - 2 * M, CAP_H, color=S.GRID, lw=0))
            ax.text(x + 0.25, cy + 0.45, f"Figure {num}: [caption by the author]", fontsize=10, va="center")
            ax.text(PW - M - 0.25, cy + CAP_H - 0.3, f"{n} ({w:.1f} x {h:.1f} cm)", fontsize=7.5, va="center",
                    ha="right", color=S.AXIS)
        pdf.savefig(fig)
        plt.close(fig)

wr = PdfWriter(clone_from=str(TMP))
for p in range(npages):
    pg = wr.pages[p]
    for _, n, x, top, w, h, num, _c in [it for it in items if it[0] == p]:
        fp = PdfReader(str(MAIN / f"{n}.pdf")).pages[0]
        pg.merge_transformed_page(fp, Transformation().translate(x * PT, (PH - top - h) * PT))
with open(OUT, "wb") as fh:
    wr.write(fh)
TMP.unlink()
for it in items:
    print(f"page {it[0] + 1}: Figure {it[6]} {it[1]} {it[4]:.1f} x {it[5]:.1f} cm")
print("wrote", OUT, "pages:", npages)

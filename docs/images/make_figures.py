"""Generate the figures used in README.md and docs/pipeline.md.

These figures are produced by this script, not by the notebook. They run the
notebook's own preprocessing and localization functions (copied verbatim into
_pipeline_ref.py) on six real NEU-DET validation images, one per class.

    python make_figures.py <image-dir>

The images are expected to be named <class>_*.jpg.
"""
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

import _pipeline_ref as P

CLASSES = ["crazing", "inclusion", "patches",
           "pitted_surface", "rolled-in_scale", "scratches"]

INK = "#1b1f24"
EDGE = "#2c3e50"
FILL = "#f4f6f8"
ACCENT = "#2e86de"


def find_images(img_dir):
    found = {}
    for p in sorted(Path(img_dir).glob("*.jpg")):
        for c in CLASSES:
            if p.name.lower().startswith(c.lower()):
                found.setdefault(c, p)
    return found


# ----------------------------------------------------------------- figure 1
def pipeline_diagram(out_dir):
    fig, ax = plt.subplots(figsize=(14.6, 10.8))
    ax.set_xlim(0, 14.6)
    ax.set_ylim(-0.2, 10.7)
    ax.axis("off")

    def box(x, y, w, h, title, sub=None, accent=False, fs=10.5, subfs=8.4):
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.02,rounding_size=0.08",
            linewidth=1.6, edgecolor=ACCENT if accent else EDGE,
            facecolor="#eaf2fb" if accent else FILL, zorder=2))
        cy = y + h / 2
        if sub:
            ax.text(x + w / 2, cy + 0.17, title, ha="center", va="center",
                    fontsize=fs, fontweight="bold", color=INK, zorder=3)
            ax.text(x + w / 2, cy - 0.18, sub, ha="center", va="center",
                    fontsize=subfs, color="#42525f", zorder=3, linespacing=1.35)
        else:
            ax.text(x + w / 2, cy, title, ha="center", va="center",
                    fontsize=fs, fontweight="bold", color=INK, zorder=3)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color=EDGE, lw=1.5,
                                    shrinkA=0, shrinkB=0), zorder=1)

    def elbow(pts):
        for i in range(len(pts) - 2):
            ax.plot([pts[i][0], pts[i + 1][0]], [pts[i][1], pts[i + 1][1]],
                    color=EDGE, lw=1.5, zorder=1, solid_capstyle="round")
        arrow(pts[-2][0], pts[-2][1], pts[-1][0], pts[-1][1])

    # ---------------- the preprocessing chain, two rows
    y1, y2, h, w1, w2 = 8.90, 7.50, 0.95, 2.40, 2.50
    r1 = [(0.35, w1, "Input image", "steel surface, grayscale"),
          (3.00, w1, "Grayscale", "BGR to gray, skipped if 2-D"),
          (5.65, w2, "Resize", "200 x 200, INTER_AREA")]
    r2 = [(0.35, w1, "CLAHE", "clipLimit 2.0, tiles 8 x 8"),
          (3.00, w1, "Median blur", "kernel 3"),
          (5.65, w2, "Bilateral filter", "d = 5, sigma 50 / 50")]
    for row, y in ((r1, y1), (r2, y2)):
        for x, w, t, sub in row:
            box(x, y, w, h, t, sub)
        for i in range(2):
            arrow(row[i][0] + row[i][1], y + h / 2, row[i + 1][0], y + h / 2)
    elbow([(6.90, y1), (6.90, 8.62), (1.55, 8.62), (1.55, y2 + h)])

    ax.text(3.00, 10.05, "1  Preprocessing", fontsize=12.5, fontweight="bold",
            color=ACCENT)

    # ---------------- classical branch, left column
    lx, lw = 0.35, 7.80
    arrow(6.90, y2, 6.90, 7.30)
    box(lx, 6.25, lw, 1.05, "Defect localization",
        "top-hat + black-hat (31)  ->  background subtraction (51)  ->  per-pixel max\n"
        "->  Otsu threshold, floor 30  ->  opening 3  ->  closing 7")
    box(lx, 5.10, lw, 0.80, "Contour filtering",
        "external contours, area >= 45 px, sorted largest first, up to 5 boxes")
    box(lx, 3.95, lw, 0.80, "Severity grading",
        "defect area ratio:  Minor < 15%  -  Moderate 15-35%  -  Critical >= 35%")
    box(lx, 2.75, lw, 1.00, "Feature extraction, 58 values per image",
        "LBP 28  -  GLCM 12  -  intensity and contrast 7  -  contour geometry 7  -  ORB + Canny 4")
    box(lx, 1.60, lw, 0.80, "StandardScaler", "fitted on the training split only")
    box(lx, 0.45, lw, 0.85, "SVM, RBF kernel",
        "C = 10, gamma = 0.01   -   98.15% test accuracy   -   0.036 ms per image",
        accent=True)
    cx = lx + lw / 2
    for y_top, y_bot in [(6.25, 5.90), (5.10, 4.75), (3.95, 3.75),
                         (2.75, 2.40), (1.60, 1.30)]:
        arrow(cx, y_top, cx, y_bot)

    # ---------------- deep branch, right column
    rx, rw = 8.90, 5.35
    box(rx, 6.25, rw, 1.05, "Resize 224 x 224, 3 channels",
        "raw image, INTER_CUBIC, gray replicated to RGB")
    box(rx, 4.55, rw, 1.30, "ResNet-50, two-phase fine-tuning",
        "phase 1: frozen backbone, head only, lr 1e-3\n"
        "phase 2: conv5_block3 unfrozen, lr 1e-5")
    box(rx, 3.05, rw, 0.90, "Defect class + confidence",
        "99.63% test accuracy   -   63.7 ms per image", accent=True)
    rx_c = rx + rw / 2
    arrow(rx_c, 6.25, rx_c, 5.85)
    arrow(rx_c, 4.55, rx_c, 3.95)

    # the deep branch is fed by the raw image, routed along the top
    ix = 1.55
    elbow([(ix, y1 + h), (ix, 10.45), (rx_c, 10.45), (rx_c, 7.30)])
    ax.text(rx + 0.05, 7.58, "deep branch, raw image", fontsize=8.8,
            color="#42525f", style="italic")

    fig.savefig(out_dir / "pipeline_diagram.png", dpi=170, bbox_inches="tight",
                facecolor="white")
    fig.savefig(out_dir / "pipeline_diagram.svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ----------------------------------------------------------------- figure 2
def preprocessing_figure(img_path, out_dir):
    raw = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    resized = (cv2.resize(raw, (200, 200), interpolation=cv2.INTER_AREA)
               if raw.shape != (200, 200) else raw)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(resized)
    median = cv2.medianBlur(clahe, 3)
    bilateral = cv2.bilateralFilter(median, d=5, sigmaColor=50, sigmaSpace=50)

    steps = [
        ("1. Input", "grayscale, as delivered", raw),
        ("2. Resize", "200 x 200, INTER_AREA", resized),
        ("3. CLAHE", "clipLimit 2.0, tiles 8 x 8", clahe),
        ("4. Median blur", "kernel 3", median),
        ("5. Bilateral filter", "d=5, sigma 50 / 50", bilateral),
    ]
    fig, axes = plt.subplots(1, 5, figsize=(15, 3.6))
    for ax, (title, sub, img) in zip(axes, steps):
        ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        ax.set_title(title, fontsize=11, fontweight="bold", pad=6)
        ax.set_xlabel(sub, fontsize=8.6, color="#42525f")
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_edgecolor(EDGE)
    fig.suptitle("Preprocessing stages, applied in order (crazing sample)", fontsize=13,
                 fontweight="bold", y=1.06)
    fig.savefig(out_dir / "preprocessing_stages.png", dpi=160, bbox_inches="tight",
                facecolor="white")
    plt.close(fig)


# ----------------------------------------------------------------- figure 3
def localization_figure(images, out_dir):
    fig, axes = plt.subplots(2, 3, figsize=(13, 9))
    for ax, cls in zip(axes.flat, CLASSES):
        img = cv2.imread(str(images[cls]), cv2.IMREAD_GRAYSCALE)
        res = P.localize_defect_and_severity(img)
        ax.imshow(res["annotated_rgb"])
        ax.set_title("%s\n%s, %.1f%% of the frame" % (cls, res["severity"], res["area_ratio"]),
                     fontsize=10.5, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_edgecolor(EDGE)
    fig.suptitle("Localization and severity, produced by the notebook's own parameters",
                 fontsize=13, fontweight="bold", y=0.99)
    fig.text(0.5, 0.005,
             "Boxes: contours with area >= 45 px. Severity: Minor < 15%, Moderate 15-35%, "
             "Critical >= 35% of the frame covered by the mask.",
             ha="center", fontsize=9, color="#42525f")
    fig.tight_layout(rect=[0, 0.02, 1, 0.96])
    fig.savefig(out_dir / "localization_results.png", dpi=150, bbox_inches="tight",
                facecolor="white")
    plt.close(fig)


# ----------------------------------------------------------------- figure 4
def class_grid(images, out_dir):
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.6))
    for ax, cls in zip(axes.flat, CLASSES):
        img = cv2.imread(str(images[cls]), cv2.IMREAD_GRAYSCALE)
        ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        ax.set_title(cls, fontsize=13, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_edgecolor(EDGE)
    fig.suptitle("The six NEU-DET defect classes, one validation image each",
                 fontsize=14, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_dir / "class_samples.png", dpi=150, bbox_inches="tight",
                facecolor="white")
    plt.close(fig)


def main():
    img_dir = sys.argv[1] if len(sys.argv) > 1 else "."
    out_dir = Path(__file__).resolve().parent
    images = find_images(img_dir)
    missing = [c for c in CLASSES if c not in images]
    if missing:
        raise SystemExit("missing images for: %s" % ", ".join(missing))
    pipeline_diagram(out_dir)
    preprocessing_figure(images["crazing"], out_dir)
    localization_figure(images, out_dir)
    class_grid(images, out_dir)
    for cls in CLASSES:
        img = cv2.imread(str(images[cls]), cv2.IMREAD_GRAYSCALE)
        r = P.localize_defect_and_severity(img)
        print("%-16s %-9s %6.2f%%  contours=%d" % (cls, r["severity"], r["area_ratio"],
                                                   len(r["valid_contours"])))


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Students vs Qwen3-0.6B-Base (and zip) on enwik8, for slides:

    results/students_vs_base.{png,svg,pdf}
        left:  compressed text (MB): how well each model predicts
        middle: total = compressed text + decompressor (code + model at 16 bits), log scale
        right: compression and decompression time on one H100

    python scripts/plot_students.py

Numbers: verified enwik8 round trips in results/lm_baseline.jsonl (H100); zip on an Apple M4 Pro.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "results"
QWEN, STUDENT, TTFT, ZIP = "#2f4b7c", "#e8833a", "#2a7a2a", "#9a9a9a"

# name, compressed text (B), decompressor = code + model (B), colour, compress s, decompress s
ROWS = [
    ("Qwen3-0.6B-Base (teacher)", 10_196_400, 3_737_245 + 1_192_099_840, QWEN, 4874, 4867),
    ("Student 100M", 14_959_699, 118_387 + 205_272_832, STUDENT, 902, 915),
    ("Student 50M", 14_909_868, 118_382 + 98_669_568, STUDENT, 677, 664),
    ("Student 10M", 16_301_373, 118_375 + 21_937_664, STUDENT, 516, 508),
    ("Student 5M", 17_220_178, 118_366 + 11_045_248, STUDENT, 450, 435),
    ("Student 1M", 20_707_463, 118_365 + 2_043_776, STUDENT, 426, 429),
    ("Student 1M + fine-tuning", 17_612_801, 118_365 + 2_043_776, TTFT, 520, 419),
]
ZIP_TEXT, ZIP_TOTAL = 36_445_385, 36_669_369
ZIP_COMPRESS_S, ZIP_DECOMPRESS_S = 2.95, 0.55

plt.rcParams.update({"font.family": "serif", "font.serif": ["CMU Serif", "Computer Modern Roman", "DejaVu Serif"],
                     "mathtext.fontset": "cm", "font.size": 12, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titleweight": "bold", "axes.titlesize": 14})


def r1(v: float) -> str:
    """One decimal, rounding halves up (matches the tables)."""
    return f"{int(v * 10 + 0.5) / 10:.1f}"


def main() -> None:
    names = [r[0] for r in ROWS]
    text = [r[1] / 1e6 for r in ROWS]
    total = [(r[1] + r[2]) / 1e6 for r in ROWS]
    colors = [r[3] for r in ROWS]
    y = list(range(len(ROWS)))[::-1]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(19, 5.8), sharey=True, gridspec_kw={"wspace": 0.08})

    ax1.barh(y, text, color=colors, height=0.62, zorder=3)
    for yi, v in zip(y, text):
        ax1.text(v + 0.6, yi, f"{v:.1f}", va="center", fontsize=11)
    ax1.axvline(ZIP_TEXT / 1e6, color=ZIP, ls="--", lw=1.4, zorder=2)
    ax1.text(ZIP_TEXT / 1e6 - 0.5, -0.75, f"zip {ZIP_TEXT / 1e6:.1f}", color="#666666", fontsize=10.5, ha="right")
    ax1.set_ylim(-1.0, len(ROWS) - 0.5)
    ax1.set_xlim(0, 40)
    ax1.set_yticks(y, names)
    ax1.set_xlabel("MB")
    ax1.set_title("Compressed text (prediction quality)")
    ax1.grid(axis="x", color="#e5e5e5", zorder=0)

    ax2.barh(y, total, color=colors, height=0.62, zorder=3)
    for yi, v in zip(y, total):
        ax2.text(v * 1.08, yi, f"{v:,.1f}", va="center", fontsize=11,
                 fontweight="bold" if v < ZIP_TOTAL / 1e6 else "normal")
    ax2.axvline(ZIP_TOTAL / 1e6, color=ZIP, ls="--", lw=1.4, zorder=2)
    ax2.text(ZIP_TOTAL / 1e6 * 1.06, -0.75, f"zip {ZIP_TOTAL / 1e6:.1f}", color="#666666", fontsize=10.5)
    ax2.set_xscale("log")
    ax2.set_xlim(10, 4000)
    ax2.xaxis.set_major_locator(FixedLocator([10, 30, 100, 300, 1000, 3000]))
    ax2.xaxis.set_minor_locator(NullLocator())
    ax2.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax2.set_xlabel("MB (log scale)")
    ax2.set_title("Total = compressed text + decompressor")
    ax2.grid(axis="x", color="#e5e5e5", zorder=0)

    # speed: compress (solid) and decompress (light) per row, minutes
    h = 0.32
    comp = [r[4] / 60 for r in ROWS]
    decomp = [r[5] / 60 for r in ROWS]
    ax3.barh([v + h / 2 for v in y], comp, height=h, color=colors, zorder=3, label="compress")
    ax3.barh([v - h / 2 for v in y], decomp, height=h, color=colors, alpha=0.45, zorder=3, label="decompress")
    for yi, c, d in zip(y, comp, decomp):
        ax3.text(c + 1, yi + h / 2, r1(c), va="center", fontsize=10)
        ax3.text(d + 1, yi - h / 2, r1(d), va="center", fontsize=10, color="#555555")
    ax3.text(1, -0.75, f"zip: {ZIP_COMPRESS_S:.1f} s / {ZIP_DECOMPRESS_S:.1f} s (CPU)", color="#666666", fontsize=10.5)
    ax3.set_xlim(0, 100)
    ax3.set_xlabel("minutes (H100 GPU)")
    ax3.set_title("Speed: compress / decompress")
    ax3.grid(axis="x", color="#e5e5e5", zorder=0)
    from matplotlib.patches import Patch
    ax3.legend(handles=[Patch(color="#777777", label="compress"), Patch(color="#777777", alpha=0.45, label="decompress")],
               frameon=False, loc="center right", fontsize=10.5)

    fig.suptitle("Students vs Qwen3-0.6B-Base on enwik8 (100 MB)", fontsize=15, fontweight="bold", y=1.0)
    fig.text(0.5, -0.03, "Lower is better. Decompressor = code + model at 16 bits per parameter. "
             "Bold totals beat zip. Fine-tuning: 3 epochs on the file, weights stored in it.",
             ha="center", fontsize=10, color="#555555")
    for ext in ("png", "svg", "pdf"):
        fig.savefig(OUT / f"students_vs_base.{ext}", dpi=250, bbox_inches="tight", facecolor="white")
    print("wrote results/students_vs_base.png/.svg/.pdf")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Baseline figures for enwik8 (Qwen3-0.6B-Base vs zip/unzip), for slides:

    results/baseline_enwik8_bars.{png,svg,pdf}      size | time, side by side (log scales)
    results/baseline_enwik8_tradeoff.{png,svg,pdf}  total size vs compression time (log-log)

    python scripts/plot_baseline.py

Numbers: Qwen3-0.6B-Base round trip on an H100 PCIe (results/lm_baseline.jsonl, run
20261127-101945); zip -9 / unzip timed on an Apple M4 Pro CPU. Sizes in MB (10^6 bytes);
model = parameters x 2 bytes.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator  # noqa: E402

PLAIN = FuncFormatter(lambda v, _: f"{v:,.0f}" if v >= 1 else f"{v:g}")

OUT = Path(__file__).resolve().parents[1] / "results"
ORIGINAL_MB = 100.0

METHODS = {
    "Qwen3-0.6B-Base": dict(text=10.196400, decomp=1195.837085, compress_s=4874, decompress_s=4867,
                            color="#2f4b7c", hw="H100 GPU"),
    "zip / unzip": dict(text=36.445385, decomp=0.223984, compress_s=2.95, decompress_s=0.55,
                        color="#e8833a", hw="CPU"),
}
for m in METHODS.values():
    m["total"] = m["text"] + m["decomp"]

plt.rcParams.update({"font.family": "serif", "font.serif": ["CMU Serif", "Computer Modern Roman", "DejaVu Serif"],
                     "mathtext.fontset": "cm", "font.size": 12, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titleweight": "bold", "axes.titlesize": 14})


def fmt_mb(v: float) -> str:
    return f"{v:,.0f}" if v >= 100 else f"{v:.1f}"


def fmt_time(s: float) -> str:
    return f"{s / 60:.0f} min" if s >= 60 else f"{s:.1f} s"


def save(fig, name: str) -> None:
    for ext in ("png", "svg", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=250, bbox_inches="tight", facecolor="white")
    print(f"wrote results/{name}.png/.svg/.pdf")


def bars() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [3, 2], "wspace": 0.28})
    names = list(METHODS)
    w = 0.38

    # size: compressed text, decompressor, total per method
    groups = ["Compressed\ntext", "Decompressor\n(incl. model)", "Total"]
    keys = ["text", "decomp", "total"]
    for i, n in enumerate(names):
        m = METHODS[n]
        xs = [g + (i - 0.5) * w for g in range(len(groups))]
        vals = [m[k] for k in keys]
        b = ax1.bar(xs, vals, w, color=m["color"], label=f"{n} ({m['hw']})", zorder=3)
        for rect, v in zip(b, vals):
            ax1.text(rect.get_x() + rect.get_width() / 2, v * 1.15, fmt_mb(v), ha="center", va="bottom", fontsize=11)
    ax1.set_yscale("log")
    ax1.set_ylim(0.1, 20000)
    ax1.yaxis.set_major_formatter(PLAIN)
    ax1.set_xticks(range(len(groups)), groups)
    ax1.set_ylabel("Size (MB, log scale)")
    ax1.set_title("Size on enwik8 (100 MB)")
    ax1.axhline(ORIGINAL_MB, color="#888888", ls="--", lw=1, zorder=2)
    ax1.text(-0.42, ORIGINAL_MB * 1.12, "original (100 MB)", color="#666666", fontsize=10, ha="left")
    ax1.grid(axis="y", which="major", color="#e5e5e5", zorder=0)
    q, z = METHODS["Qwen3-0.6B-Base"], METHODS["zip / unzip"]
    for g, label in ((0, f"Qwen {z['text'] / q['text']:.1f}× smaller"), (2, f"zip {q['total'] / z['total']:.0f}× smaller")):
        ax1.text(g, 5500, label, ha="center", fontsize=11, fontweight="bold", color="#333333")

    # time: compress, decompress per method
    tgroups, tkeys = ["Compress", "Decompress"], ["compress_s", "decompress_s"]
    for i, n in enumerate(names):
        m = METHODS[n]
        xs = [g + (i - 0.5) * w for g in range(len(tgroups))]
        vals = [m[k] for k in tkeys]
        b = ax2.bar(xs, vals, w, color=m["color"], zorder=3)
        for rect, v in zip(b, vals):
            ax2.text(rect.get_x() + rect.get_width() / 2, v * 1.2, fmt_time(v), ha="center", va="bottom", fontsize=11)
    ax2.set_yscale("log")
    ax2.set_ylim(0.1, 4e5)
    ax2.yaxis.set_major_locator(FixedLocator([1, 60, 3600]))
    ax2.yaxis.set_minor_locator(NullLocator())
    ax2.set_yticklabels(["1 s", "1 min", "1 h"])
    ax2.set_xticks(range(len(tgroups)), tgroups)
    ax2.set_ylabel("Time (log scale)")
    ax2.set_title("Speed on enwik8")
    ax2.grid(axis="y", which="major", color="#e5e5e5", zorder=0)
    for g, k in enumerate(tkeys):
        ax2.text(g, 2.2e4, f"zip {q[k] / z[k]:,.0f}× faster", ha="center", fontsize=11, fontweight="bold",
                 color="#333333")
    h, l = ax1.get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.06), fontsize=12)
    save(fig, "baseline_enwik8_bars")
    plt.close(fig)


def tradeoff() -> None:
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    for n, m in METHODS.items():
        ax.scatter(m["compress_s"], m["total"], s=160, color=m["color"], zorder=3, label=f"{n} ({m['hw']})")
        ax.annotate(f"{n}\n{fmt_mb(m['total'])} MB, {fmt_time(m['compress_s'])}", (m["compress_s"], m["total"]),
                    textcoords="offset points", xytext=(0, 14), ha="center", fontsize=11)
    q = METHODS["Qwen3-0.6B-Base"]
    ax.scatter(q["compress_s"], q["text"], s=140, facecolors="none", edgecolors=q["color"], lw=2, zorder=3)
    ax.annotate(f"Qwen compressed text only\n(without the model): {q['text']:.1f} MB", (q["compress_s"], q["text"]),
                textcoords="offset points", xytext=(0, -38), ha="center", fontsize=10, color=q["color"])
    ax.annotate("", xy=(q["compress_s"], q["text"] * 1.25), xytext=(q["compress_s"], q["total"] / 1.25),
                arrowprops=dict(arrowstyle="->", color=q["color"], lw=1.2, ls="--"))
    ax.text(q["compress_s"] * 1.3, 330, "model\n1,192 MB", color=q["color"], fontsize=10, va="center")
    ax.axhline(ORIGINAL_MB, color="#888888", ls="--", lw=1)
    ax.text(0.4, ORIGINAL_MB * 1.1, "original (100 MB)", color="#666666", fontsize=10)
    ax.text(0.97, 0.96, "total = compressed text + decompressor", transform=ax.transAxes, ha="right",
            fontsize=9.5, color="#666666")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.3, 3e4)
    ax.set_ylim(3, 5000)
    ax.xaxis.set_major_locator(FixedLocator([1, 60, 3600]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels(["1 s", "1 min", "1 h"])
    ax.set_xlabel("Compression time (log scale)")
    ax.set_ylabel("Total size (MB, log scale)")
    ax.yaxis.set_major_formatter(PLAIN)
    ax.set_title("Size vs speed on enwik8 (100 MB)")
    ax.text(0.03, 0.04, "better ↙", transform=ax.transAxes, fontsize=12, color="#2a7a2a", fontweight="bold")
    ax.grid(which="major", color="#e5e5e5", zorder=0)
    save(fig, "baseline_enwik8_tradeoff")
    plt.close(fig)


if __name__ == "__main__":
    bars()
    tradeoff()

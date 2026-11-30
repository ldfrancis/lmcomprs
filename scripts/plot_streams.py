#!/usr/bin/env python
"""Throughput vs number of streams, CPU and GPU (results/streams_sweep.jsonl from
scripts/bench_streams.py): results/streams_speed.{png,svg,pdf}

    python scripts/plot_streams.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
PRODUCTION_STREAMS = 1024

plt.rcParams.update({"font.family": "serif", "font.serif": ["CMU Serif", "Computer Modern Roman", "DejaVu Serif"],
                     "mathtext.fontset": "cm", "font.size": 12, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titleweight": "bold", "axes.titlesize": 14})

SERIES = [  # (model suffix, device, label, colour, marker)
    ("distill-1M-1.25Btok/final", "cuda", "1M student, H100 GPU", "#2a7a2a", "o"),
    ("Qwen3-0.6B-Base", "cuda", "Qwen3-0.6B-Base, H100 GPU (max 256: KV-cache memory)", "#2f4b7c", "s"),
    ("distill-1M-1.25Btok/final", "cpu", "1M student, M4 Pro CPU (12 threads)", "#e8833a", "^"),
]

COMMA = FuncFormatter(lambda v, _: f"{v:,.0f}" if v >= 1 else f"{v:g}")


def main() -> None:
    recs = [json.loads(line) for line in (OUT / "streams_sweep.jsonl").read_text().splitlines() if line.strip()]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.4), gridspec_kw={"wspace": 0.25})
    for suffix, dev, label, color, marker in SERIES:
        rows = sorted((r for r in recs if r["model"].endswith(suffix) and r["device"] == dev), key=lambda r: r["streams"])
        if not rows:
            continue
        k = [r["streams"] for r in rows]
        ax1.plot(k, [r["tokens_per_s"] for r in rows], marker=marker, color=color, lw=2, ms=7, label=label)
        ax2.plot(k, [r["ms_per_step"] for r in rows], marker=marker, color=color, lw=2, ms=7, label=label)
        best = max(rows, key=lambda r: r["tokens_per_s"])
        ax1.annotate(f"{best['tokens_per_s']:,.0f}", (best["streams"], best["tokens_per_s"]), textcoords="offset points",
                     xytext=(0, 9), ha="center", fontsize=10, color=color)
        ax1.annotate(f"{rows[0]['tokens_per_s']:,.0f}", (rows[0]["streams"], rows[0]["tokens_per_s"]),
                     textcoords="offset points", xytext=(10, -4), fontsize=10, color=color)

    for ax in (ax1, ax2):
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.xaxis.set_major_formatter(COMMA)
        ax.yaxis.set_major_formatter(COMMA)
        ax.set_xlabel("Streams $K$ (log scale)")
        ax.grid(which="major", color="#e5e5e5")
        ax.axvline(PRODUCTION_STREAMS, color="#999999", ls=":", lw=1.2)
    ax1.text(PRODUCTION_STREAMS * 0.9, 12, "used for\nthe students", ha="right", fontsize=9.5, color="#777777")
    ax1.set_ylabel("Tokens per second (log scale)")
    ax1.set_title("Throughput: more streams, more tokens per step")
    ax1.set_ylim(10, 1e6)
    ax1.legend(frameon=False, loc="upper left", fontsize=10.5)
    ax2.set_ylabel("Milliseconds per step (log scale)")
    ax2.set_title("Time per step")
    ax2.set_ylim(1, 1000)
    ax2.text(1.2, 16, "GPU: flat, the step costs the same\nfor 1 or 1,024 streams", fontsize=10, color="#2a7a2a")
    ax2.text(1.2, 120, "CPU: grows once the cores are busy", fontsize=10, color="#e8833a")
    fig.text(0.5, -0.04, "Each point: the real coding loop (model step, frequencies, C++ range coder) for 512 steps on "
             "enwik8 text; tokens/s = streams × steps ÷ time.", ha="center", fontsize=10, color="#555555")
    for ext in ("png", "svg", "pdf"):
        fig.savefig(OUT / f"streams_speed.{ext}", dpi=250, bbox_inches="tight", facecolor="white")
    print("wrote results/streams_speed.png/.svg/.pdf")


if __name__ == "__main__":
    main()

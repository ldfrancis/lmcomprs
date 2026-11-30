#!/usr/bin/env python
"""Time to compress enwik8 with Qwen3-0.6B-Base on one H100, by number of streams:
results/qwen_streams_speedup.{png,svg,pdf}

    python scripts/plot_qwen_streams.py

1-64 streams: estimated as enwik8's tokens / measured throughput (results/streams_sweep.jsonl,
512 steps each). 256 streams: the measured full round trip (results/lm_baseline.jsonl).
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FixedLocator, NullLocator  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "results"
N_TOKENS = 26_795_714            # enwik8 under Qwen's tokenizer
MEASURED_S = 4874                # full compression, 256 streams (run 20261127-101945)
BLUE = "#2f4b7c"

plt.rcParams.update({"font.family": "serif", "font.serif": ["CMU Serif", "Computer Modern Roman", "DejaVu Serif"],
                     "font.size": 12, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "axes.titlesize": 14})


def human(s: float) -> str:
    if s >= 86400:
        return f"{s / 86400:.1f} days"
    if s >= 2 * 3600:
        return f"{s / 3600:.1f} h"
    return f"{s / 60:.0f} min"


def main() -> None:
    recs = [json.loads(line) for line in (OUT / "streams_sweep.jsonl").read_text().splitlines() if line.strip()]
    sweep = {r["streams"]: r["tokens_per_s"] for r in recs if r["model"].endswith("Qwen3-0.6B-Base") and r["device"] == "cuda"}
    ks = [k for k in (1, 4, 16, 64) if k in sweep]
    rows = [(f"{k} stream{'s' if k > 1 else ''}", N_TOKENS / sweep[k], False) for k in ks]
    rows.append(("256 streams", MEASURED_S, True))

    fig, ax = plt.subplots(figsize=(11, 4.8))
    y = list(range(len(rows)))[::-1]
    for yi, (label, s, measured) in zip(y, rows):
        ax.barh(yi, s, height=0.6, color=BLUE, alpha=1.0 if measured else 0.35, zorder=3,
                hatch=None if measured else "//", edgecolor=BLUE)
        ax.text(s * 1.12, yi, human(s) + ("  (measured)" if measured else "  (estimated)"), va="center",
                fontsize=11.5, fontweight="bold" if measured else "normal")
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_xscale("log")
    ax.set_xlim(1000, 1e7)
    ax.xaxis.set_major_locator(FixedLocator([3600, 86400, 7 * 86400]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels(["1 hour", "1 day", "1 week"])
    ax.grid(axis="x", color="#e5e5e5", zorder=0)
    ax.set_xlabel("Time to compress enwik8 (log scale)")
    ax.set_title("Qwen3-0.6B-Base on one H100: batched streams make it practical")
    speedup = (N_TOKENS / sweep[1]) / MEASURED_S
    ax.text(MEASURED_S * 12, y[-1], f"→  ×{speedup:.0f} faster than 1 stream", va="center", fontsize=13,
            fontweight="bold", color="#2a7a2a")
    fig.text(0.5, -0.09, "Estimated: 26.8M tokens ÷ measured throughput at that stream count (short contexts, so real runs "
             "would be a bit slower). Measured: the full verified run, 81 min.\nDecompression takes the same time.",
             ha="center", fontsize=9.5, color="#555555")
    for ext in ("png", "svg", "pdf"):
        fig.savefig(OUT / f"qwen_streams_speedup.{ext}", dpi=250, bbox_inches="tight", facecolor="white")
    print("wrote results/qwen_streams_speedup.png/.svg/.pdf")


if __name__ == "__main__":
    main()

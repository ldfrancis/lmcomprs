#!/usr/bin/env python
"""Render the model-architecture table (Qwen3-0.6B-Base and the distilled students) as an
image for slides: results/architectures.{png,svg}.

    python scripts/plot_arch_table.py
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lmc.distill.shapes import SHAPES  # noqa: E402

QWEN = dict(hidden=1024, layers=28, mlp=3072, heads=16, kv=8, head_dim=128, vocab=151_936, params=596_049_920)


def row(name, hidden, layers, mlp, heads, kv, head_dim, vocab, params):
    return [name, f"{hidden:,}", str(layers), f"{mlp:,}", f"{heads} / {kv}", str(head_dim), f"{vocab:,}",
            f"{params:,}", size_16bit(params), f"{100 * vocab * hidden / params:.0f}%"]


def size_16bit(params: int) -> str:
    b = 2 * params
    return f"{b / 1e9:.2f} GB" if b >= 1e9 else f"{b / 1e6:.1f} MB" if b >= 1e7 else f"{b / 1e6:.2f} MB"


def main() -> int:
    header = ["Model", "Width", "Layers", "MLP size", "Query / KV\nheads", "Head\nsize", "Vocabulary",
              "Parameters", "Size on disk\n(16-bit)", "Embedding\nshare"]
    rows = [row("Qwen3-0.6B-Base\n(teacher)", **QWEN)]
    for name, s in SHAPES.items():
        rows.append(row(f"Student {name}", s.hidden, s.layers, s.mlp, s.heads, s.kv_heads, s.head_dim,
                        s.padded_vocab(), s.params()))

    fig, ax = plt.subplots(figsize=(14, 4.2))
    ax.axis("off")
    t = ax.table(cellText=rows, colLabels=header, loc="center", cellLoc="center", colLoc="center")
    t.auto_set_font_size(False)
    t.set_fontsize(12)
    t.scale(1, 2.3)
    for (r, c), cell in t.get_celld().items():
        cell.set_edgecolor("#cccccc")
        if r == 0:
            cell.set_facecolor("#2f4b7c")
            cell.set_text_props(color="white", weight="bold")
            cell.set_height(cell.get_height() * 1.25)
        elif r == 1:
            cell.set_facecolor("#fde9d9")
        else:
            cell.set_facecolor("#f4f6fa" if r % 2 else "white")
        if c == 0 and r > 0:
            cell.set_text_props(weight="bold")
    t.auto_set_column_width(list(range(len(header))))
    fig.text(0.5, 0.04, "All models use the Qwen3 architecture (GQA attention, RoPE, QK-norm, SwiGLU MLP, tied embeddings). "
             "Students: shared 8k vocabulary (8,192 tokens + <|endoftext|>, padded to 8,256), trained from scratch by "
             "distillation from Qwen3-0.6B-Base. Size on disk = parameters × 2 bytes (1 MB = 10^6 B).", ha="center", fontsize=9.5, color="#555555", wrap=True)
    out = ROOT / "results" / "architectures"
    out.parent.mkdir(exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(f"{out}.{ext}", dpi=250, bbox_inches="tight", facecolor="white")
    print(f"wrote {out}.png and {out}.svg")
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python
"""Compare several distill_scratch.py students in one figure (TASKS 3C).

    python scripts/plot_sweep.py results/distill-sweep-1.25Btok.svg models/distill-*-1.25Btok/log.jsonl

Panels: KD loss, CE loss, enwik8 bits per byte during training (with the teacher's
reference), and final bits per byte against model size. The format follows the output
extension (.svg / .pdf for vector graphics, .png for raster).
"""

import json
import sys
from pathlib import Path


def load(path: Path) -> dict:
    d = {"steps": {}, "evals": {}, "teacher": None, "params": None, "tokens_per_step": None}
    for line in path.read_text().splitlines():
        r = json.loads(line)
        if "teacher" in r and "config" not in r:
            d["teacher"] = r
        elif "tokens_per_step" in r:
            d["tokens_per_step"] = r["tokens_per_step"]
            d["params"] = r["student"]["params"]
        elif "eval_step" in r:
            d["evals"][r["eval_step"]] = r
        elif "step" in r:
            d["steps"][r["step"]] = r
    return d


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    matplotlib.rcParams["svg.fonttype"] = "none"
    matplotlib.rcParams["pdf.fonttype"] = 42
    import matplotlib.pyplot as plt

    out, logs = Path(sys.argv[1]), [Path(p) for p in sys.argv[2:]]
    runs = sorted(((p.parent.name, load(p)) for p in logs), key=lambda r: -r[1]["params"])
    fig, ax = plt.subplots(2, 2, figsize=(13, 8.5))
    (a1, a2), (a3, a4) = ax
    colors = plt.cm.viridis([i / max(1, len(runs) - 1) for i in range(len(runs))])
    teacher = None
    finals = []
    for (name, d), c in zip(runs, colors):
        label = f"{d['params'] / 1e6:.1f}M"
        tps = d["tokens_per_step"] / 1e6
        steps = d["steps"]
        x = [k * tps for k in steps]
        a1.plot(x, [r["kd"] for r in steps.values()], lw=1, color=c, label=label)
        a2.plot(x, [r["ce"] for r in steps.values()], lw=1, color=c, label=label)
        ev = d["evals"]
        a3.plot([k * tps for k in ev], [r["enwik8_bpb"] for r in ev.values()], marker=".", ms=4, lw=1.2, color=c, label=label)
        teacher = teacher or d["teacher"]
        last = ev[max(ev)]
        finals.append((d["params"], last))

    for a, title, ylabel in ((a1, "KD loss (KL to teacher)", "nats/token"), (a2, "CE loss (true next token)", "nats/token")):
        a.set_title(title)
        a.set_ylabel(ylabel)
        a.set_yscale("log")
        a.set_xlabel("training tokens (M)")
    if teacher and "enwik8_bpb" in teacher:
        a3.axhline(teacher["enwik8_bpb"], color="k", ls="--", lw=1, label=f"teacher 596M ({teacher['enwik8_bpb']})")
    a3.set_title("enwik8 (first 1 MB) during training")
    a3.set_ylabel("bits per byte")
    a3.set_xlabel("training tokens (M)")
    a3.set_ylim(top=min(3.0, a3.get_ylim()[1]))

    finals.sort(key=lambda f: f[0])
    p = [f[0] / 1e6 for f in finals]
    for key, label, marker in (("enwik8_bpb", "enwik8 (first 1 MB)", "o"), ("wikipedia-tail_val_bpb", "Wikipedia val", "s"),
                               ("fineweb-edu_val_bpb", "FineWeb-Edu val", "^")):
        ys = [f[1].get(key) for f in finals]
        a4.plot(p, ys, marker=marker, lw=1.2, label=label)
        if key == "enwik8_bpb":
            for xi, yi in zip(p, ys):
                a4.annotate(f"{yi:.3f}", (xi, yi), textcoords="offset points", xytext=(4, 6), fontsize=8)
    if teacher and "enwik8_bpb" in teacher:
        a4.axhline(teacher["enwik8_bpb"], color="k", ls="--", lw=1, label="teacher, enwik8")
    a4.set_xscale("log")
    a4.set_title("Final bits per byte vs. model size")
    a4.set_xlabel("parameters (M, log scale)")
    a4.set_ylabel("bits per byte")
    for a in ax.flat:
        a.grid(alpha=0.3, which="both")
        a.legend(fontsize=8)
    tokens = runs[0][1]["tokens_per_step"] * (max(runs[0][1]["steps"]) + 1) / 1e9
    fig.suptitle(f"Distillation from scratch: {len(runs)} students, {tokens:.2f}B tokens each, teacher Qwen3-0.6B-Base", fontsize=13)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    print(out)


if __name__ == "__main__":
    main()

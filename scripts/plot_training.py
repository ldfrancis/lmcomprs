#!/usr/bin/env python
"""Plot training curves from a distill_train.py log.

    python scripts/plot_training.py models/student-1B/log.jsonl results/student-1B_training.svg

The output format follows the extension: .svg or .pdf for vector graphics, .png for raster.

Panels: training losses (KD, CE), evaluation bits per byte (with the teacher's enwik8
reference), active parameters, learning rate and gradient norm. Resume points and the
switch to the compacted model are marked. When a run was resumed, the later record for a
step wins.
"""

import json
import sys
from pathlib import Path


def load(path: Path) -> dict:
    steps, evals, teacher, events = {}, {}, None, []
    tokens_per_step = None
    for line in path.read_text().splitlines():
        r = json.loads(line)
        if "teacher" in r and "config" not in r:
            teacher = r
        elif "tokens_per_step" in r:
            tokens_per_step = r["tokens_per_step"]
        elif "eval_step" in r:
            evals[r["eval_step"]] = r
        elif "step" in r:
            steps[r["step"]] = r
        elif "resumed_at_step" in r:
            events.append((r["resumed_at_step"], "resumed" + (" (+CE)" if r["config"].get("ce_weight") else "")))
        elif "compacted_at_step" in r:
            events.append((r["compacted_at_step"], "compacted"))
    return {"steps": dict(sorted(steps.items())), "evals": dict(sorted(evals.items())), "teacher": teacher,
            "events": events, "tokens_per_step": tokens_per_step}


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    matplotlib.rcParams["svg.fonttype"] = "none"   # keep text as text in SVG (editable, searchable)
    matplotlib.rcParams["pdf.fonttype"] = 42       # embed TrueType fonts in PDF
    import matplotlib.pyplot as plt

    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    d = load(src)
    tps = d["tokens_per_step"] / 1e6
    s, e = d["steps"], d["evals"]
    x = [k * tps for k in s]

    fig, ax = plt.subplots(2, 2, figsize=(13, 8.5), sharex=True)
    (a1, a2), (a3, a4) = ax

    a1.plot(x, [r["kd"] for r in s.values()], lw=0.8, label="KD (KL to teacher)")
    ce = [(k * tps, r["ce"]) for k, r in s.items() if "ce" in r]
    if ce:
        a1b = a1.twinx()
        a1b.plot(*zip(*ce), lw=0.8, color="tab:red", label="CE (true next token)")
        a1b.set_ylabel("CE (nats/token)", color="tab:red")
        a1b.legend(loc="upper right")
    a1.set_ylabel("KD (nats/token)")
    a1.set_title("Training losses")
    a1.legend(loc="upper left")

    ex = [k * tps for k in e]
    for key, label in (("enwik8_bpb", "enwik8 (first 1 MB)"), ("wikipedia_val_bpb", "Wikipedia val"),
                       ("fineweb-edu_val_bpb", "FineWeb-Edu val")):
        ys = [r.get(key) for r in e.values()]
        if any(y is not None for y in ys):
            a2.plot(ex, ys, marker=".", ms=3, lw=1, label=label)
    if d["teacher"] and "enwik8_bpb" in d["teacher"]:
        a2.axhline(d["teacher"]["enwik8_bpb"], color="k", ls="--", lw=1, label=f"teacher, enwik8 ({d['teacher']['enwik8_bpb']})")
    a2.set_ylabel("bits per byte")
    a2.set_title("Evaluation (teacher-forced, fresh 2,048-token windows)")
    a2.legend()

    a3.plot(x, [r["active_params_M"] for r in s.values()], lw=1.2)
    a3.axhline(list(s.values())[-1]["active_params_M"], color="k", ls=":", lw=1, label="final size")
    a3.set_ylabel("active parameters (M)")
    a3.set_xlabel("training tokens (M)")
    a3.set_title("Structured sparsity: active parameters")
    a3.legend()

    a4.plot(x, [r["lr"] for r in s.values()], lw=1, label="learning rate")
    a4.set_ylabel("learning rate")
    a4b = a4.twinx()
    a4b.plot(x, [r["grad_norm"] for r in s.values()], lw=0.6, color="tab:gray", alpha=0.7, label="grad norm (before clip at 1.0)")
    a4b.set_ylabel("gradient norm", color="tab:gray")
    a4.set_xlabel("training tokens (M)")
    a4.set_title("Optimisation")
    a4.legend(loc="upper left")
    a4b.legend(loc="upper right")

    for a in ax.flat:
        for step, label in d["events"]:
            a.axvline(step * tps, color="tab:purple", ls="--", lw=0.8)
            a.annotate(label, (step * tps, 1), xycoords=("data", "axes fraction"), rotation=90, va="top", ha="right",
                       fontsize=8, color="tab:purple")
        a.grid(alpha=0.3)
    fig.suptitle(f"{src.parent.name}: structured dynamic sparse training with distillation", fontsize=13)
    fig.tight_layout()
    dst.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dst, dpi=130)
    print(dst)


if __name__ == "__main__":
    main()

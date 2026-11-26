#!/usr/bin/env python
"""Distil small students trained from scratch (random init) from Qwen3-0.6B-Base (TASKS 3C).

Students sharing a vocabulary train together: the teacher runs once per batch and every
student learns from the same batch. Loss per student: KL divergence from the teacher's
next-token distribution over the student's vocabulary (renormalised) + ce_weight x
cross-entropy on the true next token. Each student gets its own optimiser, learning rate,
log, evaluations, checkpoints and output dir models/distill-<size>-<tokens>tok/.

    python scripts/distill_scratch.py --students 100M,50M --tokens 2e9
    python scripts/distill_scratch.py --students 10M,5M --tokens 2e9
    python scripts/distill_scratch.py --students 1M --tokens 2e9
"""

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lmc.distill.common import Mixture, bits_per_byte, kd_loss, lr_at, windows  # noqa: E402
from lmc.distill.shapes import SHAPES  # noqa: E402

TRAIN = ROOT / "data" / "train"


def tokens_label(n: float) -> str:
    return f"{n / 1e9:g}B" if n >= 1e9 else f"{n / 1e6:g}M"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--teacher", default="Qwen/Qwen3-0.6B-Base")
    ap.add_argument("--students", required=True, help=f"comma-separated sizes sharing a vocabulary: {', '.join(SHAPES)}")
    ap.add_argument("--corpora", default="fineweb-edu=1,wikipedia-tail=1")
    ap.add_argument("--tokens", type=float, required=True, help="training tokens per student")
    ap.add_argument("--out-root", default=str(ROOT / "models"))
    ap.add_argument("--name-suffix", default="", help="appended to each output dir name")
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--micro-batch", type=int, default=8)
    ap.add_argument("--batch-tokens", type=int, default=262144, help="tokens per optimizer step")
    ap.add_argument("--warmup-frac", type=float, default=0.01)
    ap.add_argument("--min-lr-frac", type=float, default=0.1)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--kd-temp", type=float, default=1.0)
    ap.add_argument("--ce-weight", type=float, default=0.5)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--eval-bytes", type=int, default=1_000_000)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    from lmc.datasets import CANONICAL, verify_dataset
    from lmc.tokenizer import ByteBPETokenizer

    names = [s.strip() for s in a.students.split(",")]
    shapes = {n: SHAPES[n] for n in names}
    vocabs = {s.vocab for s in shapes.values()}
    if len(vocabs) != 1:
        ap.error(f"students must share a vocabulary, got {sorted(vocabs)}")
    vocab_dir = ROOT / "models" / vocabs.pop()
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(a.seed)
    weights = {k: float(v) for k, v in (item.split("=") for item in a.corpora.split(","))}
    data_dirs = {c: TRAIN / c / vocab_dir.name for c in weights}

    # ---- tokenizers, id maps, teacher
    s_tok = ByteBPETokenizer(AutoTokenizer.from_pretrained(vocab_dir))
    t_tok = ByteBPETokenizer(AutoTokenizer.from_pretrained(a.teacher))
    teacher_ids = torch.from_numpy(np.load(vocab_dir / "teacher_ids.npy")).to(dev)
    n_base, n_vocab = s_tok.vocab_size, len(teacher_ids)
    s_start, t_start = n_base, int(teacher_ids[-1])
    s_bytes = np.array([len(b) for b in s_tok._id_to_bytes] + [0], dtype=np.int64)
    t_bytes = np.array([len(b) for b in t_tok._id_to_bytes] + [0], dtype=np.int64)
    teacher = AutoModelForCausalLM.from_pretrained(a.teacher, dtype=torch.bfloat16).to(dev).eval()
    teacher.requires_grad_(False)
    t_head = teacher.lm_head.weight[teacher_ids].detach()

    accum = max(1, a.batch_tokens // (a.micro_batch * a.seq))
    tokens_per_step = accum * a.micro_batch * a.seq
    total = max(1, int(a.tokens // tokens_per_step))
    warmup = max(1, int(a.warmup_frac * total))

    # ---- students
    students = {}
    for n, shape in shapes.items():
        if shape.vocab_size != n_base:
            ap.error(f"{n}: shape expects {shape.vocab_size} tokens, {vocab_dir.name} has {n_base}")
        out = Path(a.out_root) / f"distill-{n}-{tokens_label(a.tokens)}tok{a.name_suffix}"
        out.mkdir(parents=True, exist_ok=True)
        model = AutoModelForCausalLM.from_config(shape.config(eot_id=n_base), dtype=torch.float32).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=shape.lr, betas=(0.9, 0.95), weight_decay=a.weight_decay, fused=True)
        students[n] = {"shape": shape, "model": model, "opt": opt, "out": out, "log": (out / "log.jsonl").open("a")}
        if sum(p.numel() for p in model.parameters()) != shape.params():
            raise AssertionError(f"{n}: parameter count differs from the shape's formula")

    def emit(n: str, rec: dict) -> None:
        students[n]["log"].write(json.dumps(rec) + "\n")
        students[n]["log"].flush()
        print(n, json.dumps(rec), flush=True)

    start_step = 0
    if a.resume and all((st["out"] / "ckpt.pt").exists() for st in students.values()):
        cks = {n: torch.load(st["out"] / "ckpt.pt", map_location=dev, weights_only=False) for n, st in students.items()}
        if len({ck["step"] for ck in cks.values()}) != 1:
            raise RuntimeError("student checkpoints are from different steps")
        for n, st in students.items():
            st["model"].load_state_dict(cks[n]["model"])
            st["opt"].load_state_dict(cks[n]["opt"])
        start_step = next(iter(cks.values()))["step"] + 1

    # ---- data and evaluation sets
    train = Mixture({c: d / "train.bin" for c, d in data_dirs.items()}, weights)
    rng = np.random.default_rng(a.seed + start_step)
    eval_sets, teacher_sets = {}, {}
    for c, d in data_dirs.items():
        val = windows(np.asarray(np.memmap(d / "val.bin", dtype=np.uint16, mode="r")[: a.eval_bytes // 3]), a.seq)
        eval_sets[f"{c}_val"] = val
        teacher_sets[f"{c}_val_on_student_tokens"] = teacher_ids[torch.from_numpy(val.astype(np.int64)).to(dev)].cpu().numpy()
    if (CANONICAL / "enwik8").is_file():
        e8 = (CANONICAL / "enwik8").read_bytes()
        verify_dataset("enwik8", e8)                      # C1.1; evaluation only (C4.1)
        e8 = e8[: a.eval_bytes]
        eval_sets["enwik8"] = windows(s_tok.encode(e8), a.seq)
        teacher_sets["enwik8"] = windows(t_tok.encode(e8), a.seq)

    def logits_of(model):
        def fn(x):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return model.lm_head(model.model(input_ids=x).last_hidden_state)
        return fn

    def evaluate(n: str, step: int) -> dict:
        m = students[n]["model"]
        m.eval()
        rec = {"eval_step": step, "tokens_M": round((step + 1) * tokens_per_step / 1e6, 1)}
        for k, w in eval_sets.items():
            rec[f"{k}_bpb"] = round(bits_per_byte(logits_of(m), w, s_bytes, s_start, n_base, dev), 4)
        m.train()
        return rec

    if start_step == 0:
        ref = {"teacher": a.teacher}
        for k, w in teacher_sets.items():
            ref[f"{k}_bpb"] = round(bits_per_byte(lambda x: teacher(input_ids=x).logits, w, t_bytes, t_start,
                                                  t_tok.vocab_size, dev), 4)
        for n, st in students.items():
            emit(n, ref)
            emit(n, {"config": vars(a), "student": st["shape"].describe(), "steps": total, "warmup": warmup,
                     "tokens_per_step": tokens_per_step, "accum": accum, "vocab": str(vocab_dir),
                     "corpora": {c: str(d) for c, d in data_dirs.items()}})
    else:
        for n in students:
            emit(n, {"resumed_at_step": start_step, "config": vars(a)})

    def save(step: int) -> None:
        for st in students.values():
            tmp = st["out"] / "ckpt.pt.tmp"
            torch.save({"step": step, "model": st["model"].state_dict(), "opt": st["opt"].state_dict(), "args": vars(a)}, tmp)
            tmp.replace(st["out"] / "ckpt.pt")

    # ---- training
    for st in students.values():
        st["model"].train()
    t_last, tok_last = time.time(), 0
    for step in range(start_step, total):
        for st in students.values():
            st["lr"] = lr_at(step, total, warmup, st["shape"].lr, a.min_lr_frac)
            for g in st["opt"].param_groups:
                g["lr"] = st["lr"]
            st["kd"] = st["ce"] = 0.0
        for _ in range(accum):
            b = train.batch(rng, a.micro_batch, a.seq, dev)
            x, y = b[:, :-1], b[:, 1:]
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                t_logits = teacher.model(input_ids=teacher_ids[x]).last_hidden_state @ t_head.T
            for st in students.values():
                s_logits = logits_of(st["model"])(x)[..., :n_vocab]
                kd = kd_loss(s_logits, t_logits, a.kd_temp)
                ce = F.cross_entropy(s_logits.float().reshape(-1, n_vocab), y.reshape(-1))
                ((kd + a.ce_weight * ce) / accum).backward()
                st["kd"] += float(kd.detach()) / accum
                st["ce"] += float(ce.detach()) / accum
            del t_logits
        for st in students.values():
            st["gnorm"] = float(torch.nn.utils.clip_grad_norm_(st["model"].parameters(), 1.0))
            st["opt"].step()
            st["opt"].zero_grad(set_to_none=True)
        tok_last += tokens_per_step
        if step % 10 == 0 or step == total - 1:
            now = time.time()
            rate = round(tok_last / (now - t_last))
            for n, st in students.items():
                emit(n, {"step": step, "tokens_M": round((step + 1) * tokens_per_step / 1e6, 1), "lr": round(st["lr"], 7),
                         "kd": round(st["kd"], 4), "ce": round(st["ce"], 4), "grad_norm": round(st["gnorm"], 3),
                         "tok_per_s": rate})
            t_last, tok_last = now, 0
        if (step + 1) % a.eval_every == 0:
            for n in students:
                emit(n, evaluate(n, step))
        if (step + 1) % a.save_every == 0:
            save(step)

    # ---- final models
    corpora_stats = {c: json.loads((d / "stats.json").read_text()) if (d / "stats.json").exists() else None
                     for c, d in data_dirs.items()}
    vocab_meta = json.loads((vocab_dir / "vocab_meta.json").read_text()) if (vocab_dir / "vocab_meta.json").exists() else None
    for n, st in students.items():
        final = evaluate(n, total - 1)
        emit(n, final)
        st["model"].eval()
        small = st["model"].to(torch.bfloat16)
        final_dir = st["out"] / "final"
        small.save_pretrained(final_dir)
        for f in ("tokenizer.json", "tokenizer_config.json"):
            shutil.copy(vocab_dir / f, final_dir / f)
        check = {}
        if "enwik8" in eval_sets:
            check["enwik8_bpb_saved_bf16"] = round(bits_per_byte(lambda x: small(input_ids=x).logits, eval_sets["enwik8"],
                                                                 s_bytes, s_start, n_base, dev), 4)
        meta = {"params": sum(p.numel() for p in small.parameters()), "student": st["shape"].describe(),
                "final_eval": final, **check, "training": vars(a), "steps": total, "init": "random (from scratch)",
                "loss": f"KD + {a.ce_weight} * CE", "corpora": corpora_stats, "vocab": vocab_meta,
                "trained_on_overlapping_wikipedia": "wikipedia" in weights}   # C4.2
        (final_dir / "run_meta.json").write_text(json.dumps(meta, indent=2))   # C4.3
        emit(n, {"saved": str(final_dir), "params_M": round(meta["params"] / 1e6, 3), **check})
    return 0


if __name__ == "__main__":
    sys.exit(main())

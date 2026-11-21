#!/usr/bin/env python
"""Train a smaller student by structured dynamic sparse training (SRigL-style) with
distillation from Qwen3-0.6B-Base (TASKS 3B).

Phase 1: the student starts as the teacher (vocabulary already pruned), carries gates on
hidden channels, MLP neurons and KV groups, and is pruned gradually to the target shape
while units are also regrown, RigL-style. Phase 2 (after the masks are final): the student
is compacted to a dense Qwen3 and distillation continues on the small model, which is
much faster. The loss is the KL divergence from the teacher's next-token distribution
over the kept vocabulary, plus an optional cross-entropy term. Training sequences are
drawn from the corpora in --corpora by weight. The final model is saved with its
tokenizer, ready for `python -m lmc compress --model <out>/final`.

    python scripts/distill_train.py --vocab models/vocab-32k-sym --tokens 1e9 --out models/student-1B
"""

import argparse
import copy
import json
import math
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lmc.distill.dst import Schedule, StructuredDST  # noqa: E402
from lmc.distill.student import attach_gates, compact, count_params, slice_vocab  # noqa: E402

TRAIN = ROOT / "data" / "train"
REWARM_STEPS = 10  # learning-rate ramp after switching to the compacted model (fresh optimizer)


def lr_at(step: int, total: int, warmup: int, peak: float, min_frac: float) -> float:
    if step < warmup:
        return peak * (step + 1) / warmup
    p = (step - warmup) / max(1, total - warmup)
    return peak * (min_frac + (1 - min_frac) * 0.5 * (1 + math.cos(math.pi * min(1.0, p))))


class Mixture:
    """Random training windows drawn from several uint16 token files, by weight."""

    def __init__(self, files: dict[str, Path], weights: dict[str, float]) -> None:
        self.names = list(files)
        self.data = [np.memmap(files[n], dtype=np.uint16, mode="r") for n in self.names]
        w = np.array([weights[n] for n in self.names], dtype=np.float64)
        self.p = w / w.sum()

    def batch(self, rng: np.random.Generator, n: int, seq: int, device) -> torch.Tensor:
        rows = []
        for src in rng.choice(len(self.data), size=n, p=self.p):
            d = self.data[src]
            s = int(rng.integers(0, len(d) - seq - 1))
            rows.append(d[s:s + seq + 1].astype(np.int64))
        return torch.from_numpy(np.stack(rows)).to(device)


def kd_loss(s_logits: torch.Tensor, t_logits: torch.Tensor, temp: float) -> torch.Tensor:
    s = F.log_softmax(s_logits.float() / temp, dim=-1)
    t = F.log_softmax(t_logits.float() / temp, dim=-1)
    return (t.exp() * (t - s)).sum(-1).mean() * temp * temp


def windows(ids: np.ndarray, seq: int) -> np.ndarray:
    n = len(ids) // seq
    return ids[: n * seq].reshape(n, seq)


@torch.no_grad()
def bits_per_byte(logits_fn, wins: np.ndarray, byte_len: np.ndarray, start_id: int, n_base: int,
                  device, batch: int = 8) -> float:
    """Teacher-forced bits per byte over windows, each starting from a fresh context with the
    start token, scoring only the base vocabulary (as lmc does); separators are not scored."""
    bits = nbytes = 0.0
    for i in range(0, len(wins), batch):
        w = torch.from_numpy(wins[i:i + batch].astype(np.int64)).to(device)
        x = torch.cat([torch.full_like(w[:, :1], start_id), w[:, :-1]], dim=1)
        logp = torch.log_softmax(logits_fn(x)[..., :n_base].float(), dim=-1)
        scored = w < n_base
        tgt = torch.where(scored, w, torch.zeros_like(w))
        nll = -logp.gather(-1, tgt[..., None])[..., 0]
        bits += float((nll * scored).sum()) / math.log(2)
        nbytes += float(byte_len[w.clamp(max=len(byte_len) - 1).cpu().numpy()][scored.cpu().numpy()].sum())
    if not nbytes:
        raise ValueError("no scored tokens in the evaluation windows")
    return bits / nbytes


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--teacher", default="Qwen/Qwen3-0.6B-Base")
    ap.add_argument("--vocab", required=True, help="pruned tokenizer dir from scripts/prepare_data.py vocab")
    ap.add_argument("--corpora", default="fineweb-edu=1,wikipedia=1",
                    help="training corpora and sampling weights; token files in data/train/<corpus>/<vocab name>/")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokens", type=float, required=True, help="training tokens")
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--micro-batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--min-lr-frac", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--target-hidden", type=int, default=512)
    ap.add_argument("--target-mlp", type=int, default=1408)
    ap.add_argument("--target-kv-groups", type=int, default=2)
    ap.add_argument("--prune-end", type=float, default=0.7, help="fraction of steps when masks become final")
    ap.add_argument("--update-every", type=int, default=4, help="optimizer steps between mask updates")
    ap.add_argument("--alpha", type=float, default=0.3, help="initial RigL regrowth fraction")
    ap.add_argument("--no-compact-after-prune", action="store_true",
                    help="keep training the gated full-size model after the masks are final")
    ap.add_argument("--kd-temp", type=float, default=1.0)
    ap.add_argument("--ce-weight", type=float, default=0.0)
    ap.add_argument("--eval-every", type=int, default=25)
    ap.add_argument("--eval-bytes", type=int, default=1_000_000, help="bytes of enwik8 / val text for evaluation")
    ap.add_argument("--save-every", type=int, default=200)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    from lmc.datasets import CANONICAL, verify_dataset
    from lmc.tokenizer import ByteBPETokenizer

    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    vocab_dir = Path(a.vocab)
    weights = {k: float(v) for k, v in (item.split("=") for item in a.corpora.split(","))}
    data_dirs = {name: TRAIN / name / vocab_dir.name for name in weights}
    log = (out / "log.jsonl").open("a")

    def emit(rec: dict) -> None:
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(json.dumps(rec), flush=True)

    # ---- tokenizers and id maps
    s_tok = ByteBPETokenizer(AutoTokenizer.from_pretrained(vocab_dir))
    t_tok = ByteBPETokenizer(AutoTokenizer.from_pretrained(a.teacher))
    teacher_ids = torch.from_numpy(np.load(vocab_dir / "teacher_ids.npy")).to(dev)
    n_base, n_vocab = s_tok.vocab_size, len(teacher_ids)          # n_vocab = base + <|endoftext|>
    s_start, t_start = n_base, int(teacher_ids[-1])
    s_bytes = np.array([len(b) for b in s_tok._id_to_bytes] + [0], dtype=np.int64)
    t_bytes = np.array([len(b) for b in t_tok._id_to_bytes] + [0], dtype=np.int64)

    # ---- models
    teacher = AutoModelForCausalLM.from_pretrained(a.teacher, dtype=torch.bfloat16).to(dev).eval()
    teacher.requires_grad_(False)
    t_head = teacher.lm_head.weight[teacher_ids].detach()          # teacher logits over the kept vocabulary

    tokens_per_step = a.micro_batch * a.seq * a.accum
    total = max(1, int(a.tokens // tokens_per_step))
    sched = Schedule(start=a.warmup, end=max(a.warmup, int(a.prune_end * total)), every=a.update_every, alpha=a.alpha)
    targets = {"hidden": a.target_hidden, "mlp": a.target_mlp, "heads": a.target_kv_groups}

    def new_optimizer(model):
        return torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=a.weight_decay, fused=True)

    st = {"phase": 1, "rewarm_from": None}
    ck = torch.load(out / "ckpt.pt", map_location=dev, weights_only=False) if a.resume and (out / "ckpt.pt").exists() else None
    if ck and ck["phase"] == 2:
        cfg = AutoConfig.for_model(**ck["small_config"])
        student = AutoModelForCausalLM.from_config(cfg, dtype=torch.float32).to(dev)
        student.load_state_dict(ck["student"])
        student.tie_weights()
        gates, dst = None, None
        st.update(phase=2, rewarm_from=ck["rewarm_from"])
    else:
        student = AutoModelForCausalLM.from_pretrained(a.teacher, dtype=torch.float32).to(dev)
        slice_vocab(student, teacher_ids.cpu())
        gates = attach_gates(student)
        dst = StructuredDST(gates.tensors(), targets, sched)
        if ck:
            student.load_state_dict(ck["student"])
            with torch.no_grad():
                for k, g in gates.tensors().items():
                    g.copy_(ck["gates"][k])
            dst.load_state_dict(ck["dst"])
    opt = new_optimizer(student)
    if ck:
        opt.load_state_dict(ck["opt"])
    start_step = ck["step"] + 1 if ck else 0

    def active_params() -> int:
        if st["phase"] == 2:
            return count_params(student.config)
        cfg = copy.deepcopy(student.config)
        cfg.hidden_size = int((gates.hidden > 0.5).sum())
        cfg.intermediate_size = int((gates.mlp[0] > 0.5).sum())
        cfg.num_key_value_heads = int((gates.heads[0] > 0.5).sum())
        cfg.num_attention_heads = cfg.num_key_value_heads * gates.q_per_group
        return count_params(cfg)

    def save(step: int) -> None:
        ck = {"step": step, "phase": st["phase"], "student": student.state_dict(), "opt": opt.state_dict(), "args": vars(a)}
        if st["phase"] == 1:
            ck.update(gates={k: g.detach() for k, g in gates.tensors().items()}, dst=dst.state_dict())
        else:
            ck.update(small_config=student.config.to_dict(), rewarm_from=st["rewarm_from"])
        torch.save(ck, out / "ckpt.pt.tmp")
        (out / "ckpt.pt.tmp").replace(out / "ckpt.pt")

    # ---- data
    train = Mixture({n: d / "train.bin" for n, d in data_dirs.items()}, weights)
    rng = np.random.default_rng(a.seed + start_step)
    eval_sets, teacher_sets = {}, {}
    for name, d in data_dirs.items():
        val = windows(np.asarray(np.memmap(d / "val.bin", dtype=np.uint16, mode="r")[: a.eval_bytes // 3]), a.seq)
        eval_sets[f"{name}_val"] = val
        teacher_sets[f"{name}_val_on_student_tokens"] = teacher_ids[torch.from_numpy(val.astype(np.int64)).to(dev)].cpu().numpy()
    enwik8 = CANONICAL / "enwik8"
    if enwik8.is_file():
        e8 = enwik8.read_bytes()
        verify_dataset("enwik8", e8)                                  # C1.1; evaluation only (C4.1)
        e8 = e8[: a.eval_bytes]
        eval_sets["enwik8"] = windows(s_tok.encode(e8), a.seq)
        teacher_sets["enwik8"] = windows(t_tok.encode(e8), a.seq)

    def student_logits(x):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return student.lm_head(student.model(input_ids=x).last_hidden_state)

    def evaluate(step: int) -> dict:
        student.eval()
        rec = {"eval_step": step, "phase": st["phase"], "active_params_M": round(active_params() / 1e6, 2)}
        for name, w in eval_sets.items():
            rec[f"{name}_bpb"] = round(bits_per_byte(student_logits, w, s_bytes, s_start, n_base, dev), 4)
        student.train()
        return rec

    if start_step == 0:
        rec = {"teacher": a.teacher}
        for name, w in teacher_sets.items():
            rec[f"{name}_bpb"] = round(bits_per_byte(lambda x: teacher(input_ids=x).logits, w, t_bytes, t_start,
                                                     t_tok.vocab_size, dev), 4)
        emit(rec)
        emit({"config": vars(a), "steps": total, "tokens_per_step": tokens_per_step, "schedule": vars(sched),
              "corpora": {n: str(d) for n, d in data_dirs.items()}, "start_params_M": round(active_params() / 1e6, 2),
              "teacher_params_M": round(sum(p.numel() for p in teacher.parameters()) / 1e6, 2)})
        emit(evaluate(0))
    else:
        # Settings may change on resume (e.g. adding --ce-weight); record where and what.
        emit({"resumed_at_step": start_step, "phase": st["phase"], "config": vars(a)})

    # ---- training
    student.train()
    t_last, tok_last = time.time(), 0
    for step in range(start_step, total):
        lr = lr_at(step, total, a.warmup, a.lr, a.min_lr_frac)
        if st["rewarm_from"] is not None:
            lr *= min(1.0, (step - st["rewarm_from"] + 1) / REWARM_STEPS)
        for group in opt.param_groups:
            group["lr"] = lr
        kd_sum = ce_sum = 0.0
        for _ in range(a.accum):
            b = train.batch(rng, a.micro_batch, a.seq, dev)
            x, y = b[:, :-1], b[:, 1:]
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                t_logits = teacher.model(input_ids=teacher_ids[x]).last_hidden_state @ t_head.T
            s_logits = student_logits(x)[..., :n_vocab]
            kd = kd_loss(s_logits, t_logits, a.kd_temp)
            loss = kd
            if a.ce_weight > 0:
                ce = F.cross_entropy(s_logits.float().reshape(-1, n_vocab), y.reshape(-1))
                loss = loss + a.ce_weight * ce
                ce_sum += float(ce.detach())
            (loss / a.accum).backward()
            kd_sum += float(kd.detach())
        gnorm = torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        mask_stats = None
        if st["phase"] == 1:
            dst.accumulate()
            mask_stats = dst.step(step)
        tok_last += tokens_per_step
        if step % 5 == 0 or mask_stats or step == total - 1:
            now = time.time()
            rec = {"step": step, "phase": st["phase"], "tokens_M": round((step + 1) * tokens_per_step / 1e6, 1),
                   "lr": round(lr, 7), "kd": round(kd_sum / a.accum, 4), "grad_norm": round(float(gnorm), 3),
                   "tok_per_s": round(tok_last / (now - t_last)), "active_params_M": round(active_params() / 1e6, 2)}
            if a.ce_weight > 0:
                rec["ce"] = round(ce_sum / a.accum, 4)
            if mask_stats:
                rec["masks"] = mask_stats
            emit(rec)
            t_last, tok_last = now, 0
        if st["phase"] == 1 and step >= sched.end and not a.no_compact_after_prune:
            # Masks are final: continue on the compacted dense model (same function, much faster).
            before = evaluate(step)
            student.eval()
            small = compact(student, gates).float().train()
            del student, gates, dst, opt
            torch.cuda.empty_cache()
            student, gates, dst = small, None, None
            opt = new_optimizer(student)
            st.update(phase=2, rewarm_from=step + 1)
            after = evaluate(step)
            emit({"compacted_at_step": step, "params_M": round(active_params() / 1e6, 2),
                  "eval_before": before, "eval_after": after})
            t_last, tok_last = time.time(), 0
        if (step + 1) % a.eval_every == 0:
            emit(evaluate(step))
        if (step + 1) % a.save_every == 0:
            save(step)

    # ---- final model
    final = evaluate(total - 1)
    emit(final)
    student.eval()
    small = (compact(student, gates) if st["phase"] == 1 else student).to(torch.bfloat16)
    final_dir = out / "final"
    small.save_pretrained(final_dir)
    for f in ("tokenizer.json", "tokenizer_config.json"):
        shutil.copy(vocab_dir / f, final_dir / f)
    check = {}
    if "enwik8" in eval_sets:
        check["enwik8_bpb_saved_bf16"] = round(bits_per_byte(lambda x: small(input_ids=x).logits, eval_sets["enwik8"],
                                                             s_bytes, s_start, n_base, dev), 4)
    meta = {"params": sum(p.numel() for p in small.parameters()), "config": {k: getattr(small.config, k) for k in (
        "hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads",
        "head_dim", "vocab_size")}, "final_eval": final, **check, "training": vars(a), "steps": total,
        "corpora": {n: json.loads((d / "stats.json").read_text()) if (d / "stats.json").exists() else None
                    for n, d in data_dirs.items()},
        "vocab": json.loads((vocab_dir / "vocab_meta.json").read_text()) if (vocab_dir / "vocab_meta.json").exists() else None,
        "trained_on_wikipedia_dump": "wikipedia" in weights}  # C4.2: results must say so
    (final_dir / "run_meta.json").write_text(json.dumps(meta, indent=2))   # C4.3
    emit({"saved": str(final_dir), "params_M": round(meta["params"] / 1e6, 2), **check})
    return 0


if __name__ == "__main__":
    sys.exit(main())

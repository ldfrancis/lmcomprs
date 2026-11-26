#!/usr/bin/env python
"""Test-time fine-tuning sweep (TASKS 3D): fine-tune a model on a dataset with several
learning rates and epoch counts, and measure teacher-forced bits per byte over the whole
dataset with the bf16 weights the compressor would store. Picks settings for full round
trips (scripts/run_baseline.py --ttft-epochs ...). Appends to results/ttft_sweep.jsonl.

    python scripts/ttft_sweep.py --model models/distill-1M-1.25Btok/final --lrs 3e-4,1e-3,3e-3 --epochs 1,2,3
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lmc.datasets import CANONICAL, verify_dataset  # noqa: E402
from lmc.distill.common import bits_per_byte, windows  # noqa: E402
from lmc.ttft import TTFTConfig, finetune, pack_weights, unpack_weights  # noqa: E402

RESULTS = ROOT / "results" / "ttft_sweep.jsonl"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataset", default="enwik8")
    ap.add_argument("--lrs", default="1e-3")
    ap.add_argument("--epochs", default="1,2,3")
    ap.add_argument("--seq", type=int, default=TTFTConfig.seq)
    ap.add_argument("--batch-tokens", type=int, default=TTFTConfig.batch_tokens)
    a = ap.parse_args()

    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    from lmc.tokenizer import ByteBPETokenizer

    dev = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True
    data = (CANONICAL / a.dataset).read_bytes()
    verify_dataset(a.dataset, data)
    hf = AutoTokenizer.from_pretrained(a.model)
    tok = ByteBPETokenizer(hf)
    ids = tok.encode(data).astype(np.int64)
    start = int(hf.convert_tokens_to_ids("<|endoftext|>"))
    n_base = tok.vocab_size
    byte_len = np.array([len(b) for b in tok._id_to_bytes] + [0], dtype=np.int64)
    eval_wins = windows(ids, a.seq)

    def bpb_of(state) -> float:
        m = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(a.model), dtype=torch.bfloat16)
        if state is None:
            m = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16)
        else:
            m.load_state_dict(state, strict=False)
        m = m.to(dev).eval()
        return bits_per_byte(lambda x: m(input_ids=x).logits, eval_wins, byte_len, start, n_base, dev, batch=64)

    def emit(rec: dict) -> None:
        rec = {"model": a.model, "dataset": a.dataset, "tokens": len(ids), **rec}
        print(json.dumps(rec), flush=True)
        RESULTS.parent.mkdir(exist_ok=True)
        with RESULTS.open("a") as f:
            f.write(json.dumps(rec) + "\n")

    emit({"epochs": 0, "bpb_teacher_forced": round(bpb_of(None), 4)})
    for lr in (float(v) for v in a.lrs.split(",")):
        for ep in (float(v) for v in a.epochs.split(",")):
            cfg = TTFTConfig(epochs=ep, lr=lr, seq=a.seq, batch_tokens=a.batch_tokens)
            t = time.monotonic()
            out = finetune(a.model, ids, start, n_base, dev, cfg)
            blob = pack_weights(out["state"], torch.bfloat16)
            bpb = bpb_of(unpack_weights(blob))
            emit({"epochs": ep, "lr": lr, "bpb_teacher_forced": round(bpb, 4), "weights_bytes": len(blob),
                  "finetune_s": out["stats"]["seconds"], "total_s": round(time.monotonic() - t, 1),
                  "first_loss": round(out["stats"]["first_loss"], 4), "last_loss": round(out["stats"]["last_loss"], 4),
                  "steps": out["stats"]["steps"]})
    return 0


if __name__ == "__main__":
    sys.exit(main())

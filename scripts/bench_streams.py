#!/usr/bin/env python
"""Throughput vs number of streams (batched lockstep coding), for one model and device.

For each stream count K, enwik8's tokens are cut into K contiguous chunks and the real
encoder loop runs for --steps steps (one token per stream per step): predictor.intervals,
the batched range coder, predictor.advance. Every K runs the same number of steps, so
contexts have the same lengths and the only difference is the batch size. Appends to
results/streams_sweep.jsonl.

    python scripts/bench_streams.py --model models/distill-1M-1.25Btok/final --device cpu --dtype float32 \\
        --threads 12 --streams 1,4,16,64,256,1024
"""

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lmc import native  # noqa: E402
from lmc.datasets import CANONICAL, verify_dataset  # noqa: E402
from lmc.predictors import build_predictor, normalize_spec  # noqa: E402

RESULTS = ROOT / "results" / "streams_sweep.jsonl"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--device", required=True, choices=("cpu", "cuda", "mps"))
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--streams", default="1,4,16,64,256,1024")
    ap.add_argument("--steps", type=int, default=512, help="timed steps per stream count")
    ap.add_argument("--note", default="")
    a = ap.parse_args()

    data = (CANONICAL / "enwik8").read_bytes()
    verify_dataset("enwik8", data)
    pred = build_predictor(normalize_spec(a.model), a.ctx, a.threads, a.device, a.dtype)
    ks = [int(k) for k in a.streams.split(",")]
    need = max(ks) * a.steps
    ids = np.asarray(pred.tokenizer.encode(data[: need * 4]), dtype=np.int64)[:need]
    if len(ids) < need:
        raise SystemExit("not enough tokens for the largest stream count")
    total = 1 << pred.total_bits
    if a.device == "cuda":
        import torch
        hw = torch.cuda.get_device_name()
    else:
        hw = platform.processor() or platform.machine()

    for k in ks:
        chunk = ids[: k * a.steps].reshape(k, a.steps)
        enc = native.encoders(k)
        pred.start(k)
        if a.device == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter()
        for s in range(a.steps):
            col = chunk[:, s]
            lo, hi, _ = pred.intervals(col)
            enc.step(lo, hi, k, total)
            if s + 1 < a.steps:
                pred.advance(col)
        enc.finish()
        if a.device == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t
        rec = {"model": a.model, "device": a.device, "hardware": hw, "dtype": a.dtype, "threads": a.threads,
               "ctx": a.ctx, "streams": k, "steps": a.steps, "seconds": round(dt, 3),
               "ms_per_step": round(1000 * dt / a.steps, 3), "tokens_per_s": round(k * a.steps / dt, 1),
               "coder": native.native_status(), "note": a.note}
        print(json.dumps(rec), flush=True)
        RESULTS.parent.mkdir(exist_ok=True)
        with RESULTS.open("a") as f:
            f.write(json.dumps(rec) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

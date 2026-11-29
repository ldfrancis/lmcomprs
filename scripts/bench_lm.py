#!/usr/bin/env python
"""Benchmark an LM predictor on a prefix of enwik8 (T3A.8 / T3.7).

Verifies enwik8 (C1), compresses its first --bytes bytes in memory, decompresses
and checks the result, then logs metrics to results/lm_baseline.jsonl. The
compressed and restored files go to data/outputs/compression/enwik8/<run-id>/ (C2).

    python scripts/bench_lm.py --model Qwen/Qwen3-0.6B --bytes 100000 --ctx 1024
"""

import argparse
import bz2
import datetime
import hashlib
import json
import lzma
import platform
import resource
import subprocess
import sys
import time
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lmc import codec  # noqa: E402
from lmc.datasets import CANONICAL, OUTPUTS, ROOT, check_output_path, verify_dataset  # noqa: E402
from lmc.predictors import (DEFAULT_CTX_WINDOW, DEFAULT_DTYPE, DEFAULT_MODEL, DEFAULT_THREADS, DEVICES, DTYPES,  # noqa: E402
                            build_predictor, normalize_spec, resolve_device)

RESULTS = ROOT / "results" / "lm_baseline.jsonl"


def sh(*cmd: str) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def machine() -> dict:
    mem = sh("sysctl", "-n", "hw.memsize")
    return {"os": platform.platform(), "cpu": sh("sysctl", "-n", "machdep.cpu.brand_string") or platform.processor(),
            "ram_gb": round(int(mem) / 2**30) if mem.isdigit() else None, "python": platform.python_version()}


def peak_rss_mb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / 2**20 if sys.platform == "darwin" else rss / 2**10  # bytes on macOS, KiB on Linux


def progress(label: str):
    start = time.monotonic()

    def report(done: int, total: int) -> None:
        rate = done / max(time.monotonic() - start, 1e-9)
        eta = (total - done) / max(rate, 1e-9)
        print(f"\r  {label}: {done}/{total} tokens, {rate:.1f} tok/s, ETA {eta/60:.1f} min ",
              end="", file=sys.stderr, flush=True)
        if done == total:
            print(file=sys.stderr)
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=DEFAULT_MODEL, help="HF model id or 'order0'")
    ap.add_argument("--bytes", type=int, default=100_000, help="prefix length of enwik8 to compress")
    ap.add_argument("--ctx", type=int, default=DEFAULT_CTX_WINDOW)
    ap.add_argument("--threads", type=int, default=DEFAULT_THREADS)
    ap.add_argument("--streams", type=int, default=0, help="0 = auto")
    ap.add_argument("--device", default="auto", choices=("auto",) + DEVICES)
    ap.add_argument("--dtype", default=DEFAULT_DTYPE, choices=DTYPES)
    ap.add_argument("--softmax-dtype", default="float32", choices=("float32", "float64"))
    ap.add_argument("--skip-decompress", action="store_true", help="skip the round-trip check (faster, not exact-verified)")
    ap.add_argument("--note", default="", help="free-text note stored with the result")
    args = ap.parse_args()

    data = (CANONICAL / "enwik8").read_bytes()
    verify_dataset("enwik8", data)
    if not 0 < args.bytes <= len(data):
        ap.error("--bytes must be between 1 and 100000000")
    sample = data[: args.bytes]
    del data

    commit = sh("git", "-C", str(ROOT), "rev-parse", "--short", "HEAD") or "nocommit"
    run_id = datetime.datetime.now().strftime("%Y%m%d-%H%M%S") + f"-{commit}"
    out_dir = OUTPUTS / "enwik8" / run_id
    spec = normalize_spec(args.model)
    print(f"run {run_id}: {spec}, {len(sample):,} bytes, ctx={args.ctx}, streams={args.streams or 'auto'}, "
          f"device={args.device}, dtype={args.dtype}", file=sys.stderr)

    t = time.monotonic()
    device = resolve_device(args.device)
    pred = build_predictor(spec, args.ctx, args.threads, device, args.dtype, softmax_dtype=args.softmax_dtype)
    load_s = time.monotonic() - t

    t = time.monotonic()
    blob, st = codec.compress(sample, pred, n_streams=args.streams, progress=progress("compress"))
    comp_s = time.monotonic() - t

    out_file = out_dir / f"enwik8_prefix{len(sample)}.lmc"
    check_output_path(out_file, "enwik8")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file.write_bytes(blob)

    decomp_s = None
    if not args.skip_decompress:
        t = time.monotonic()
        restored = codec.decompress(blob, pred, progress=progress("decompress"))
        decomp_s = time.monotonic() - t
        if hashlib.sha256(restored).digest() != hashlib.sha256(sample).digest():
            print("ROUND TRIP FAILED: restored data differs from the input", file=sys.stderr)
            return 1
        (out_dir / f"enwik8_prefix{len(sample)}.restored").write_bytes(restored)

    n = len(sample)
    result = {
        "run_id": run_id, "commit": commit, "model": spec, "ctx_window": args.ctx, "threads": args.threads,
        "streams": st.n_streams, "device": device, "dtype": args.dtype,
        "bytes": n, "tokens": st.n_symbols, "bytes_per_token": round(n / max(st.n_symbols, 1), 4),
        "compressed_bytes": len(blob), "bpb": round(8 * len(blob) / n, 4),
        "payload_bpb": round(st.coded_bits / n, 4), "ideal_bpb": round(st.ideal_bits / n, 4),
        "coder_overhead_pct": round(100 * (st.coded_bits / st.ideal_bits - 1), 3) if st.ideal_bits else None,
        "round_trip_ok": None if decomp_s is None else True,
        "load_s": round(load_s, 1), "compress_s": round(comp_s, 1),
        "decompress_s": None if decomp_s is None else round(decomp_s, 1),
        "tokens_per_s": round(st.n_symbols / comp_s, 2), "peak_rss_mb": round(peak_rss_mb()),
        "baselines_bpb": {
            "gzip-9": round(8 * len(zlib.compress(sample, 9)) / n, 4),
            "bzip2-9": round(8 * len(bz2.compress(sample, 9)) / n, 4),
            "xz-9e": round(8 * len(lzma.compress(sample, preset=9 | lzma.PRESET_EXTREME)) / n, 4),
        },
        "machine": machine(), "note": args.note,
    }
    RESULTS.parent.mkdir(exist_ok=True)
    with RESULTS.open("a") as f:
        f.write(json.dumps(result) + "\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

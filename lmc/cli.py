"""Command-line interface.

    python -m lmc compress   [--model M] [--ctx N] [--streams K] [--device D] [--dtype T]
                             [--ttft-epochs E [--ttft-lr LR]] [--progress] <input> <output>
    python -m lmc decompress [--progress] <input> <output>

Exit code 0 on success, non-zero on any error (message on stderr).
"""

import argparse
import os
import sys
import tempfile
import time
from pathlib import Path

from lmc import codec
from lmc.container import FormatError
from lmc.datasets import DatasetError, check_output_path, dataset_name, verify_dataset
from lmc.predictors import (DEFAULT_CTX_WINDOW, DEFAULT_DTYPE, DEFAULT_MODEL, DEFAULT_THREADS, DEVICES, DTYPES,
                            build_predictor, normalize_spec)
from lmc.ttft import TTFTConfig

TTFT_DEFAULTS = TTFTConfig()
LOG_EVERY_S = 60  # progress line interval when stderr is not a terminal (log files)


class UsageError(Exception):
    pass


def _progress(label: str):
    start = time.monotonic()
    tty = sys.stderr.isatty()
    last = [0.0]

    def report(done: int, total: int) -> None:
        now = time.monotonic()
        elapsed = max(now - start, 1e-9)
        rate = done / elapsed
        eta = (total - done) / max(rate, 1e-9)
        msg = (f"{label}: {done}/{total} symbols ({100 * done / total:.2f}%), {rate:.1f}/s, "
               f"elapsed {elapsed / 3600:.2f} h, ETA {eta / 3600:.2f} h")
        if tty:
            print(f"\r{msg}", end="", file=sys.stderr, flush=True)
            if done == total:
                print(file=sys.stderr)
        elif done == total or now - last[0] >= LOG_EVERY_S:
            last[0] = now
            print(msg, file=sys.stderr, flush=True)
    return report


def _write_atomic(path: str, data: bytes) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".part")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp, target)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _check_paths(args) -> None:
    if Path(args.input).resolve() == Path(args.output).resolve():
        raise UsageError("input and output must be different files")


def cmd_compress(args) -> None:
    if args.sfx:
        raise UsageError("--sfx (self-extracting archive) is not implemented yet")
    if args.ctx < 4:
        raise UsageError("--ctx must be at least 4")
    if args.threads < 1:
        raise UsageError("--threads must be at least 1")
    if args.streams < 0:
        raise UsageError("--streams must be 0 (auto) or positive")
    if args.ttft_epochs < 0 or args.ttft_lr <= 0 or args.ttft_seq < 2 or args.ttft_batch_tokens < 1:
        raise UsageError("--ttft-epochs must be >= 0; --ttft-lr, --ttft-seq and --ttft-batch-tokens positive")
    _check_paths(args)
    name = dataset_name(args.input)
    check_output_path(args.output, name)
    data = Path(args.input).read_bytes()
    if name is not None:
        verify_dataset(name, data)

    spec = normalize_spec(args.model)
    if args.ttft_epochs and not spec.startswith("hf:"):
        raise UsageError("--ttft-epochs needs a Hugging Face model")
    factory = lambda: build_predictor(spec, args.ctx, args.threads, args.device, args.dtype,  # noqa: E731
                                      softmax_dtype=args.softmax_dtype)
    adapt = None
    if args.ttft_epochs:
        cfg = TTFTConfig(epochs=args.ttft_epochs, lr=args.ttft_lr, seq=args.ttft_seq,
                         batch_tokens=args.ttft_batch_tokens)
        log = (lambda m: print(m, file=sys.stderr, flush=True)) if args.progress else None
        adapt = lambda pred, ids: pred.adapt(ids, cfg, log)  # noqa: E731
    t = time.monotonic()
    blob, stats = codec.compress(data, factory, n_streams=args.streams,
                                 progress=_progress("compress") if args.progress else None, adapt=adapt)
    _write_atomic(args.output, blob)
    if args.progress:
        n = max(stats.original_len, 1)
        print(f"{stats.original_len} -> {stats.compressed_len} bytes = {8 * stats.compressed_len / n:.4f} bpb "
              f"(model {stats.ideal_bits / n:.4f} bits/byte, {stats.n_symbols} symbols, "
              f"{stats.n_streams} streams, {time.monotonic() - t:.0f}s"
              + (f", includes {stats.weights_len} bytes of fine-tuned weights" if stats.weights_len else "")
              + ")", file=sys.stderr)


def cmd_decompress(args) -> None:
    _check_paths(args)
    check_output_path(args.output)
    blob = Path(args.input).read_bytes()
    t = time.monotonic()
    data = codec.decompress(blob, progress=_progress("decompress") if args.progress else None)
    _write_atomic(args.output, data)
    if args.progress:
        print(f"restored {len(data)} bytes ({time.monotonic() - t:.0f}s), integrity check passed", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="lmc", description="LM-based lossless text compressor")
    sub = parser.add_subparsers(dest="command", required=True)

    c = sub.add_parser("compress", help="compress a file")
    c.add_argument("input")
    c.add_argument("output")
    c.add_argument("--model", default=DEFAULT_MODEL,
                   help=f"Hugging Face causal LM id, or 'order0' (default: {DEFAULT_MODEL})")
    c.add_argument("--ctx", type=int, default=DEFAULT_CTX_WINDOW,
                   help=f"context window in tokens; when full, the newest half is kept (default: {DEFAULT_CTX_WINDOW})")
    c.add_argument("--streams", type=int, default=0,
                   help=f"independent streams batched per forward pass; 0 = auto, at most {codec.MAX_AUTO_STREAMS} "
                        f"with at least {codec.MIN_AUTO_CHUNK} tokens each (default: 0)")
    c.add_argument("--device", default="auto", choices=("auto",) + DEVICES,
                   help="where the model runs; auto = cuda if available, else cpu. Decompression must use "
                        "the same device type (default: auto)")
    c.add_argument("--dtype", default=DEFAULT_DTYPE, choices=DTYPES,
                   help=f"model weight precision (default: {DEFAULT_DTYPE})")
    c.add_argument("--threads", type=int, default=DEFAULT_THREADS,
                   help=f"CPU threads; part of the format, decompression reuses it (default: {DEFAULT_THREADS})")
    c.add_argument("--softmax-dtype", default="float32", choices=("float32", "float64"),
                   help="precision of the softmax that turns model scores into coding frequencies; float32 is "
                        "faster, float64 was the default before (default: float32)")
    c.add_argument("--ttft-epochs", type=float, default=0,
                   help="test-time fine-tuning: fine-tune the model on the input for this many epochs before "
                        "coding; the fine-tuned weights are stored in the output (default: 0 = off)")
    c.add_argument("--ttft-lr", type=float, default=TTFT_DEFAULTS.lr,
                   help=f"peak fine-tuning learning rate (default: {TTFT_DEFAULTS.lr:g})")
    c.add_argument("--ttft-seq", type=int, default=TTFT_DEFAULTS.seq,
                   help=f"fine-tuning window in tokens (default: {TTFT_DEFAULTS.seq})")
    c.add_argument("--ttft-batch-tokens", type=int, default=TTFT_DEFAULTS.batch_tokens,
                   help=f"tokens per fine-tuning step (default: {TTFT_DEFAULTS.batch_tokens})")
    c.add_argument("--sfx", action="store_true", help="write a self-extracting archive (not implemented yet)")
    c.add_argument("--progress", action="store_true", help="report progress on stderr")
    c.set_defaults(func=cmd_compress)

    d = sub.add_parser("decompress", help="restore the original file")
    d.add_argument("input")
    d.add_argument("output")
    d.add_argument("--progress", action="store_true", help="report progress on stderr")
    d.set_defaults(func=cmd_decompress)

    args = parser.parse_args(argv)
    try:
        args.func(args)
    except (UsageError, FormatError, DatasetError) as e:
        print(f"lmc: error: {e}", file=sys.stderr)
        return 1
    except OSError as e:
        print(f"lmc: error: {e.strerror or e}: {e.filename or ''}".rstrip(": "), file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("lmc: interrupted", file=sys.stderr)
        return 130
    except Exception as e:  # never crash with a traceback (R7)
        print(f"lmc: error: unexpected failure: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    return 0

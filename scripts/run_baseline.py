#!/usr/bin/env python
"""Full-dataset LM baseline: compress, decompress in a separate process, verify, log.

    python scripts/run_baseline.py enwik8 --model Qwen/Qwen3-0.6B-Base --ctx 2048 --device cuda

All lmc compress options after the dataset name are passed through. Output goes to
data/outputs/compression/<dataset>/<run-id>/ (C2). The restored file must match the
dataset's size, MD5 and SHA-1 (C1, C2.3) before the round trip counts as successful.
Results are appended to results/lm_baseline.jsonl.
"""

import argparse
import datetime
import json
import os
import platform
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lmc import container, native  # noqa: E402
from lmc.datasets import CANONICAL, OUTPUTS, SPLITS, DatasetError, verify_dataset  # noqa: E402

RESULTS = ROOT / "results" / "lm_baseline.jsonl"


def sh(*cmd: str) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def machine() -> dict:
    cpu = sh("sysctl", "-n", "machdep.cpu.brand_string")
    if not cpu and Path("/proc/cpuinfo").exists():
        cpu = next((l.split(":", 1)[1].strip() for l in Path("/proc/cpuinfo").read_text().splitlines()
                    if l.startswith("model name")), "")
    ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    gpu = sh("nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader")
    return {"os": platform.platform(), "cpu": cpu, "cores": os.cpu_count(), "ram_gb": round(ram),
            "gpu": gpu or None, "python": platform.python_version()}


class GpuMonitor:
    """Polls nvidia-smi while a step runs: peak GPU memory and mean utilisation."""

    def __init__(self, interval: float = 2.0) -> None:
        self.interval, self.peak_mb, self.util = interval, 0, []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            out = sh("nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits")
            if out:
                mem, util = (int(v) for v in out.splitlines()[0].split(","))
                self.peak_mb = max(self.peak_mb, mem)
                self.util.append(util)
            self._stop.wait(self.interval)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join()

    def summary(self) -> dict | None:
        if not self.util:
            return None
        return {"peak_gpu_mem_gb": round(self.peak_mb / 1024, 1), "mean_gpu_util_pct": round(sum(self.util) / len(self.util))}


MODEL_BYTES_PER_PARAM = 2  # model size = parameters x 16 bits, not zipped


def model_dir(spec: str) -> Path | None:
    if not spec.startswith("hf:"):
        return None
    name = spec[3:]
    local = Path(name) if Path(name).is_absolute() else ROOT / name
    if local.is_dir():
        return local
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(name, local_files_only=True))


def count_params(snap: Path) -> int:
    """Parameters stored in the model's safetensors files (tied tensors are stored once)."""
    import json as _json
    import math
    import struct as _struct

    n = 0
    for f in sorted(snap.glob("*.safetensors")):
        with f.open("rb") as fh:
            header = _json.loads(fh.read(_struct.unpack("<Q", fh.read(8))[0]))
        n += sum(math.prod(v["shape"]) for k, v in header.items() if k != "__metadata__")
    return n


def decompressor_size(spec: str, work_dir: Path) -> dict:
    """What the decompressor needs besides Python/torch/transformers, split in two:
    - code: the lmc source plus the model's config and tokenizer, zipped (deflate -9);
    - model: the weights at their exact size, parameters x 16 bits (never zipped).
    The compressor is the same program, so it has the same size."""
    files = sorted((ROOT / "lmc").rglob("*.py"))
    files += sorted(p for p in (ROOT / "csrc").rglob("*") if p.is_file() and p.suffix in (".c", ".cpp", ".hpp", ".h", ".txt", ".cmake"))
    snap = model_dir(spec)
    params = 0
    if snap is not None:
        params = count_params(snap)
        files += sorted(p for p in snap.rglob("*") if p.is_file() and not p.name.startswith(".")
                        and p.name != "run_meta.json" and p.suffix not in (".safetensors", ".bin"))
    zpath = work_dir / "decompressor_code.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for p in files:
            z.write(p.resolve(), p.relative_to(ROOT) if p.is_relative_to(ROOT) else f"model/{p.relative_to(snap)}")
    code = zpath.stat().st_size
    zpath.unlink()
    return {"code_files": len(files), "code_zipped_bytes": code, "model_params": params,
            "model_bytes": params * MODEL_BYTES_PER_PARAM, "model_bytes_rule": "parameters x 16 bits, not zipped",
            "code_zip_tool": "python zipfile, deflate level 9 (SPEC, Metrics)",
            "excludes": "Python, torch, transformers and CUDA runtime libraries"}


def size_report(blob_len: int, weights_len: int, dsize: dict) -> dict:
    """Total = coded text + model + code. With test-time fine-tuning the fine-tuned weights
    sit in the compressed file; they are the model, counted once at its exact size."""
    coded = blob_len - weights_len
    return {"coded_text_bytes": coded, "ttft_weights_in_file_bytes": weights_len,
            "total_bytes": coded + dsize["model_bytes"] + dsize["code_zipped_bytes"]}


def run_step(name: str, cmd: list[str], log: Path) -> tuple[float, float, dict | None]:
    """Run one lmc command; return (wall seconds, peak RSS GB of that child, GPU summary)."""
    print(f"[{datetime.datetime.now():%F %T}] {name}: {' '.join(cmd)}", flush=True)
    t = time.monotonic()
    with log.open("w") as f, GpuMonitor() as gpu:
        proc = subprocess.Popen(cmd, stderr=f, stdout=f)
        _, status, usage = os.wait4(proc.pid, 0)
    wall = time.monotonic() - t
    rc = os.waitstatus_to_exitcode(status)
    scale = 2**30 if sys.platform == "darwin" else 2**20  # bytes on macOS, KiB on Linux
    if rc != 0:
        raise SystemExit(f"{name} failed (exit {rc}); see {log}:\n" + log.read_text()[-2000:])
    print(f"[{datetime.datetime.now():%F %T}] {name} done in {wall / 3600:.2f} h", flush=True)
    return wall, usage.ru_maxrss / scale, gpu.summary()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", help="enwik8, enwik9 or enwik9_<k>")
    ap.add_argument("--keep-restored", action="store_true", help="keep the restored file after verification")
    ap.add_argument("--note", default="")
    args, lmc_opts = ap.parse_known_args()

    source = (SPLITS if args.dataset.startswith("enwik9_") else CANONICAL) / args.dataset
    if not source.is_file():
        ap.error(f"{source} not found")
    commit = sh("git", "-C", str(ROOT), "rev-parse", "--short", "HEAD") or "nocommit"
    run_id = datetime.datetime.now().strftime("%Y%m%d-%H%M%S") + f"-{commit}"
    out_dir = OUTPUTS / args.dataset / run_id
    out_dir.mkdir(parents=True)
    compressed, restored = out_dir / f"{args.dataset}.lmc", out_dir / f"{args.dataset}.restored"
    py = [sys.executable, "-m", "lmc"]
    print(f"run {run_id}: {args.dataset}, options {' '.join(lmc_opts) or '(defaults)'}\noutput {out_dir}", flush=True)

    c_wall, c_rss, c_gpu = run_step("compress", py + ["compress", *lmc_opts, "--progress", str(source), str(compressed)],
                                    out_dir / "compress.log")
    d_wall, d_rss, d_gpu = run_step("decompress", py + ["decompress", "--progress", str(compressed), str(restored)],
                                    out_dir / "decompress.log")

    try:
        verify_dataset(args.dataset, restored.read_bytes())
        ok = True
    except DatasetError as e:
        print(f"ROUND TRIP FAILED: {e}", flush=True)
        ok = False
    if ok and not args.keep_restored:
        restored.unlink()

    blob = compressed.read_bytes()
    h, _ = container.unpack(blob)
    n = h.original_len
    dsize = decompressor_size(h.spec, out_dir)
    result = {
        "run_id": run_id, "commit": commit, "dataset": args.dataset, "round_trip_ok": ok,
        "model": h.spec, "ctx_window": h.ctx_window, "streams": h.n_streams, "device": h.device,
        "dtype": h.dtype, "total_bits": h.total_bits, "tokens": h.n_symbols,
        "original_bytes": n, "compressed_bytes": len(blob), "bpb": round(8 * (len(blob) - len(h.weights)) / n, 5),
        "decompressor": dsize, **size_report(len(blob), len(h.weights), dsize),
        "compress_s": round(c_wall), "decompress_s": round(d_wall),
        "compress_tokens_per_s": round(h.n_symbols / c_wall, 1),
        "decompress_tokens_per_s": round(h.n_symbols / d_wall, 1),
        "peak_rss_gb": {"compress": round(c_rss, 1), "decompress": round(d_rss, 1)},
        "gpu": {"compress": c_gpu, "decompress": d_gpu},
        "machine": machine(), "lmc_options": lmc_opts, "note": args.note, "range_coder": native.native_status(),
    }
    RESULTS.parent.mkdir(exist_ok=True)
    with RESULTS.open("a") as f:
        f.write(json.dumps(result) + "\n")
    print(json.dumps(result, indent=2), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

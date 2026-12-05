
# Text Compression with Language Models

## Setup
Virtual Environment Python 3.14.0

```bash
python3.14 -m venv venv
source venv/bin/activate
```

Install PyTorch (CPU version)
```bash
pip install torch torchvision
```
For GPU support, follow the instructions on the [PyTorch website](https://pytorch.org/get-started/locally/) to install the appropriate version for your CUDA setup.

Install Transformers library
```bash
pip install transformers
```

Or install the exact pinned versions. Files compressed with an LM only decompress with the same torch/transformers versions:
```bash
pip install -r requirements.txt
```

Download and verify the datasets (contract C1):
```bash
scripts/fetch_data.sh
```

### C/C++ build

The C/C++ implementation (deployment, TASKS section 4) lives in `csrc/`. So far it holds the range coder (`liblmccoder`), which the Python codec uses automatically when built (`lmc/native.py`; set `LMC_NATIVE=0` to force the pure-Python coder, `LMC_CODER_LIB` to point at another build). Both coders write identical bytes. The `lmc` executable is still a placeholder (`lmc --version`). Needs CMake ≥ 3.20 and Clang or GCC.

```bash
cmake -S csrc -B build/c          # Release by default
cmake --build build/c
ctest --test-dir build/c          # includes a check that two builds are byte-identical
```

Builds are reproducible (R5): fixed C11/C++17 standards, `-O2`, no fast-math and no FMA contraction (`-ffp-contract=off`, so floating-point results don't depend on the optimiser), build paths stripped (`-ffile-prefix-map`), and `__DATE__`/`__TIME__` rejected (`-Wdate-time -Werror`). Same compiler version and flags give the same binary in any build directory.

## Usage

### Compress and decompress

```bash
python -m lmc compress   [--model MODEL] [--ctx N] [--streams K] [--device D] [--dtype T] [--threads T]
                         [--ttft-epochs E [--ttft-lr LR]] [--progress] <input> <output>
python -m lmc decompress [--progress] <input> <output>
```

- `--model`: any Hugging Face causal LM with a byte-level BPE tokenizer (default `Qwen/Qwen3-0.6B-Base`), or `order0` for a fast LM-free model used to test the pipeline. Use base models: the chat-tuned `Qwen/Qwen3-0.6B` compresses about 15% worse.
- `--ctx`: context window in tokens (default 2048). When it fills, each stream keeps its newest half and the KV cache is rebuilt.
- `--streams`: the input is split into K independent chunks that are compressed in parallel, batched in one forward pass per step. `0` (default) picks up to 128 streams with at least 16,384 tokens each, so small inputs use a single stream.
- `--device`: `auto` (default: CUDA if available, else CPU), `cpu`, `cuda` or `mps`.
- `--dtype`: `bfloat16` (default), `float32` or `float16`. bf16 compresses as well as fp32 and is much faster on GPUs.
- `--threads`: CPU threads (default 8).
- `--softmax-dtype`: precision of the softmax that turns the model's scores into integer coding frequencies: `float32` (default) or `float64`, which is ~15–20% slower on CPU and compresses the same. Files written with either decode automatically.
- `--ttft-epochs`: test-time fine-tuning (default 0 = off). Before coding, the model is fine-tuned on the input itself for E epochs (cross-entropy, windows of `--ttft-seq` tokens, `--ttft-batch-tokens` tokens per step, peak learning rate `--ttft-lr`). The decoder can't repeat this without the input, so the fine-tuned weights (lzma-compressed safetensors in `--dtype`) are stored in the compressed file and count toward its size. `decompress` loads them instead of the model's own weights, so it needs only the model's config and tokenizer. Worth it only when the input is much larger than the model: on enwik8 with the 1M student, see TASKS 3D. Allowed on enwik by data contract C4.5.
- Exit code 0 on success, non-zero on any error, with a message on stderr.
- Output from enwik8/enwik9 must go under `data/outputs/compression/<dataset>/<run-id>/` (contract C2). The CLI refuses to write anywhere else in `data/`.
- LM-mode files decompress only on the same machine type (same GPU or CPU), with the same model, settings and library versions. The file header records all of these, and `decompress` refuses a mismatch.
- `--sfx` (self-extracting archive) is not implemented yet.

**Memory:** the KV cache needs `2 × layers × KV heads × head dim × bytes` per token per stream. For Qwen3-0.6B in bf16 that's 112 MB per stream at 1,024 tokens, so 128 streams at `--ctx 2048` use about 29 GB (fits an L40/A100, not a laptop). Reduce `--streams` or `--ctx` on smaller GPUs.

### Full-dataset baseline

```bash
python scripts/run_baseline.py enwik8 --model Qwen/Qwen3-0.6B-Base --ctx 2048 --streams 128 --device cuda
```

This compresses the dataset, decompresses it in a separate process, and checks the restored file's size, MD5 and SHA-1 against the data contract. It logs size, bpb, times, peak memory and machine info to `results/lm_baseline.jsonl`. Options after the dataset name are passed to `lmc compress`. On an L40 (128 streams, `--ctx 2048`, ~2,160 tok/s) this takes about 3.5 hours per direction for enwik8.

### Benchmark on an enwik8 prefix

```bash
python scripts/bench_lm.py --model Qwen/Qwen3-0.6B-Base --bytes 100000 --ctx 2048 --device cuda
```

This compresses the first `--bytes` bytes of enwik8, checks the round trip, and appends bpb, coder overhead, speed, peak memory and gzip/bzip2/xz baselines to `results/lm_baseline.jsonl`.

### Code layout (`lmc/`)

| Module | Role |
| --- | --- |
| `coder.py` | Integer range coder (56-bit range, works with any alphabet size) |
| `freqs.py` | Model probabilities to integer frequencies (total 2^28, minimum 1 per symbol) |
| `tokenizer.py` | Lossless byte-level BPE wrapper (no normalizer, no special tokens) |
| `predictors/` | Batched `Predictor` interface, `order0`, and `hf_causal` (any HF causal LM, quantization on the device) |
| `container.py` | File header (format v3: streams, device, dtype, embedded fine-tuned weights; v2 still read), CRCs and SHA-256 integrity checks |
| `codec.py` | `compress()` / `decompress()` over K lockstep streams, one range coder each |
| `native.py` | Batched range coders: the C++ coder (`liblmccoder`, via ctypes) when built, else the Python one |
| `ttft.py` | Test-time fine-tuning on the input, and packing of the fine-tuned weights |
| `datasets.py` | Dataset verification (C1, C3) and output-location rules (C2) |
| `cli.py` | Command-line interface |
## Reproducing the report

[REPRODUCE.md](REPRODUCE.md) maps every figure and table in the project report (`report/`) to its recorded results and the scripts that produce them, with commands to regenerate the figures (no GPU needed) or to re-run the experiments.

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest            # fast suite (~10 s): coder, format, round trips, corrupt input, CLI, data rules
python -m pytest -m lm      # model suite on CPU (needs a cached Hugging Face model)
python -m pytest -m gpu     # GPU suite (needs CUDA)
```

[TESTS.md](TESTS.md) maps each requirement (R1–R8) and data contract (C1–C3) to its tests.

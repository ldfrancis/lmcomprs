# Tasks — Text Compression Project

Derived from [SPEC.md](SPEC.md) and [DATA_CONTRACT.md](DATA_CONTRACT.md). Each task lists the requirements (R*) or data contracts (C*) it serves.

**Owner:** `author` tasks need a decision only the author can make. All other tasks, including writing tests, can be done by the agent; the author reviews them.

Status: `[ ]` todo · `[~]` in progress · `[x]` done

---

## 0. Spec and contract fixes (do first)

These are mismatches between the two documents. They need a decision before the tasks that depend on them.

- [x] **T0.1** (author) Fix C1.1: it gives size 10⁹ and enwik8's MD5 for both datasets. It should check each file against its own size and MD5 (enwik8: 10⁸ / `a1fa5ffd…`, enwik9: 10⁹ / `e206c345…`).
- [ ] **T0.2** (author) Fix C1.2–C1.3 paths: they say `data/enwik8` / `data/enwik9`, but "Allowed paths" says `data/raw/*.zip` and `data/canonical/*`.
- [ ] **T0.3** (author) Fix the contract IDs: SPEC R6 cites C1 and C3, but the output-location rule is C2 and there is no C3.
- [x] **T0.4** (author) Clarify C2 "write-only location": probably means "the only location compression output may be written to".
- [ ] **T0.5** (author) Settle C1.4 ("never used for model training") against the SPEC's "use enwik8 for tuning". Does tuning hyperparameters, building dictionaries or adapting online during compression count as training?
- [ ] **T0.6** (author) Decide whether pretrained LMs are allowed (`main.py` loads Qwen3-0.6B). Under R4 the weights must ship inside the decompressor, which adds their size to the total score. Pretrained models were probably trained on Wikipedia, which may break C1.4.
- [ ] **T0.7** (author) Set the limits: max memory, max time per direction on enwik9, and target platform (OS, CPU, whether a GPU is allowed).
- [ ] **T0.8** (author) Define the reference zip tool and settings for "size of the zipped decompressor".

## 1. Project setup

- [ ] **T1.1** Lay out the repo: `lmc/` (Python package), `csrc/` (C/C++), `data/{raw,canonical,outputs/compression}`, `scripts/`, `results/`.
- [ ] **T1.2** Extend `.gitignore` so `data/raw`, `data/canonical` and `data/outputs` are never committed. *(C1.3)*
- [x] **T1.3** Pin Python dependencies (`requirements.txt` / `pyproject.toml`). Check that torch/transformers support Python 3.14, or choose a supported version.
- [ ] **T1.4** Set up the C/C++ build (CMake or Makefile) with fixed compiler flags so builds are reproducible. *(R5)*
- [~] **T1.5** Complete the README: setup, build, usage, and how to run the tests. *(Setup, usage and tests done; C/C++ build to come with T1.4.)*

## 2. Data handling *(C1, C2, R6)*

- [x] **T2.1** Write a download script: fetch `enwik8.zip` / `enwik9.zip` into `data/raw/` and record the download date in DATA_CONTRACT.md.
- [x] **T2.2** Write an extract script: unzip into `data/canonical/` and mark the files read-only.
- [x] **T2.3** Confirm the MD5s against the source page on first download and update the contract.
- [~] **T2.4** Write a shared `verify_dataset()` (Python and C/C++) that checks exact size and MD5 and refuses to continue on a mismatch. *(C1.1, R6)*
- [~] **T2.5** Add an output-path guard: the CLI writes benchmark output only under `data/outputs/compression`. *(C2, R6)* Decide with the author how this applies to arbitrary user inputs and test fixtures.
- [~] **T2.6** Make sure nothing in the codebase opens raw/canonical files for writing. *(C1.2)* The CLI's output guard refuses them, tested in `test_datasets.py`; datasets are only ever read.
- [ ] **T2.7** Write a split script: cut verified enwik9 into `enwik9_0` … `enwik9_9` (10^8 bytes each), write `MD5SUMS`, check that `enwik9_0` matches enwik8 and that the splits joined in order match enwik9, then mark them read-only. *(C3)*
- [ ] **T2.8** Support splits in the benchmark and test tooling: verify each split against `MD5SUMS` before use. *(C3.2)*

## 3. Python prototype (development)

- [x] **T3.1** Arithmetic coder (encoder and decoder) with fixed-precision integer math, so results are deterministic across platforms. *(R1, R5)*
- [x] **T3.2** Container format: magic bytes, version, original length, CRC/hash of the original, CRC of the payload. *(R1, R7)*
- [ ] **T3.3** Baseline model: order-N context model (e.g. order-2) to check the end-to-end pipeline.
- [x] **T3.4** CLI `compress` / `decompress` with exit codes and stderr messages. *(Interface)*
- [x] **T3.5** Edge cases: empty file, 1-byte file, multi-byte UTF-8 sequences. *(R2)* Tested in `test_codec.py` and `test_cli.py`.
- [x] **T3.6** Robust decoding: validate the header, bound all allocations and loops, never hang on truncated or random input. *(R7)* Tested in `test_corrupt.py`; see TESTS.md for the forged-header gap.
- [ ] **T3.7** Text-specific models: word context, character/case context, XML and wiki-markup context (tags, `[[links]]`, tables, entities). *(Goal)*
- [ ] **T3.8** Context mixing: logistic mixing of model predictions, plus APM/SSE stages.
- [ ] **T3.9** (Depends on T0.6) LM-based model experiment: an online-trained small neural model, or a pretrained model if allowed. Measure bpb gain against cost in decompressor size, time and memory.
- [~] **T3.10** Experiment harness: run a model on enwik8 (or a prefix of it), record bpb, and log configs and results to `results/`.
- [ ] **T3.11** Ablation study: measure what each model component contributes on enwik8.

## 3A. LM baseline: pretrained LM + token-level arithmetic coding *(T3.1–T3.4, T3.9, T3.10)*

A reference baseline that measures how far a pretrained LM (Qwen3-0.6B first, smaller models later) can compress enwik8. It's an experiment, not the final compressor: see T0.6 about R4 and C1.4.

**Design decisions**
- **Swappable model:** the codec only sees a batched `Predictor` (`start(K)` / `intervals()` / `lookup()` / `advance()`), so any Hugging Face causal LM, or a test model, can be plugged in.
- **Token-level coding:** one integer-only range coder that works with any alphabet size (256 bytes or ~152k tokens). Frequencies total `2^28` and every symbol gets at least 1, so every symbol stays codable.
- **Configurable context window**, default 2048 tokens. When it fills, each stream keeps its newest half and the KV cache is rebuilt, at the same step in encoder and decoder. Measured on enwik8 (Qwen3-0.6B-Base): each doubling of the window gains ~1.4% bpb but halves GPU throughput.
- **Determinism:** same machine type and build only (same device, dtype, fixed thread count, identical call sequence in encoder and decoder). The header records the model, device, dtype, hardware and library versions, and the decoder refuses a mismatch. Verified across processes on Mac CPU and on an L40 GPU (CUDA, bf16).
- **Batched streams:** the input is split into K independent chunks advancing in lockstep, one batched forward pass per step, one range coder per stream; quantisation runs on the GPU. Qwen3-0.6B-Base on an L40, bf16, K=128, W=2048: ~1,200 tok/s (vs ~22 tok/s single-stream on a CPU).
- **Model:** use base models. `Qwen/Qwen3-0.6B-Base` is ~15% better than the chat-tuned `Qwen/Qwen3-0.6B` and ~7% better than SmolLM2-135M at equal context.
- **Lossless tokenization:** NFC normalizer off, special-token parsing off, and token→byte decoding through our own byte map. Before coding, `compress` checks `decode(encode(x)) == x`; if that fails or the input isn't UTF-8, it falls back to stored mode.
- **C++ path:** coder, quantizer, container and tokenizer are ported bit-exact, checked with golden files from the order-0 test predictor. LM inference moves to llama.cpp/ggml first, then custom kernels. LM-mode files are tied to one inference engine.

**Tasks**
- [x] **T3A.1 (M1)** `lmc/coder.py`: 64-bit integer range coder with explicit masks, alphabet-independent. *(T3.1, R1, R5)*
- [x] **T3A.2 (M1)** `lmc/freqs.py`: float probabilities → integer frequencies (total `2^28`, minimum 1) and CDF search. *(R1, R5)*
- [x] **T3A.3 (M1)** `lmc/container.py`: magic, version, mode, fingerprints, settings, lengths, payload CRC32, SHA-256 of the original. *(T3.2, R7)*
- [x] **T3A.4 (M1)** `lmc/predictors/order0.py`: adaptive order-0 model for fast, LM-free round-trip checks.
- [x] **T3A.5 (M1)** `lmc/codec.py` + `lmc/cli.py`: `compress` / `decompress` with exit codes, stderr messages and stored-mode fallback. *(T3.4, Interface, R2)*
- [x] **T3A.6 (M2)** `lmc/tokenizer.py`: lossless byte-level BPE wrapper; check round trips on enwik8, NFD text and special-token strings. *(R1, R2, R3)*
- [x] **T3A.7 (M3)** `lmc/predictors/hf_causal.py`: any HF causal LM with KV cache and sliding window; Qwen3-0.6B by default. Exact round trips on 10 KB and 100 KB of enwik8, and identical output from repeated runs. *(T3.9, R1, R5)*
- [x] **T3A.8 (M4)** `scripts/bench_lm.py`: bpb, coder overhead against ideal −log₂p, tokens/s and peak memory on enwik8 prefixes, logged to `results/` alongside gzip/xz. *(T3.10)*
- [~] **T3A.9 (M5)** Batched streams on GPU (done), context-window and model comparison on enwik8 samples (done: Qwen3-0.6B-Base, Qwen3-0.6B, SmolLM2-135M, GPT-2, OPT-125M, Pythia-70M). Still to do: a keep-fraction option (e.g. 3/4) and a full bpb vs. speed vs. model-size table.
- [ ] **T3A.10 (M6)** C++ port of coder, quantizer, container and tokenizer, bit-exact with Python on order-0 golden files; then a llama.cpp predictor. *(T4.1, T4.2, T4.5)*
- [x] **T3A.11** Test cases for M1–M3: superseded by the test suite in section 6.
- [x] **T3A.12** enwik8 baseline with Qwen3-0.6B-Base (`scripts/run_baseline.py`, W=2048, 256 streams, bf16, static cache) on an H100 PCIe: 10,196,400 bytes = 0.8157 bpb, round trip verified (C1). 1.35 h each way, 65 GB GPU. Decompressor (code + model) 950.6 MB zipped. Run 20261127-101945, in `results/lm_baseline.jsonl`.
- [ ] **T3A.13** (Depends on T3A.12) enwik9 baseline, final results only (C1). 290.3M tokens: ~14 h per direction on one H100 PCIe at W=2048.

## 4. C/C++ implementation (deployment)

- [ ] **T4.1** Port the arithmetic coder, bit-exact with the Python version. *(R1, R5)*
- [ ] **T4.2** Port the container format and integrity checks. *(R1, R7)*
- [ ] **T4.3** Port the chosen models and mixer. Avoid floating-point nondeterminism (fixed-point, or strict FP flags with no fast-math). *(R5)*
- [ ] **T4.4** `compress` / `decompress` executables with the CLI from the spec. *(Interface)*
- [ ] **T4.5** Cross-check the implementations: Python-compressed files decompress in C/C++ and the other way round, on small inputs (if formats are meant to match).
- [ ] **T4.6** Optimise memory: fit hash tables and model state within the memory limit. *(Limits)*
- [ ] **T4.7** Optimise speed: profile, and meet the per-direction time limit on enwik9. *(Limits)*
- [ ] **T4.8** Fuzz the decoder (e.g. libFuzzer/AFL) with truncated, bit-flipped and random inputs. *(R7)*

## 5. Self-extracting archive *(R8, R4, R7)*

- [ ] **T5.1** Design the SFX layout: an extractor stub with the compressed payload appended, plus a trailer giving the payload offset and checksums.
- [ ] **T5.2** Build a minimal extractor stub (decompression code only, size-optimised).
- [ ] **T5.3** `compress --sfx`: write the stub and payload, and set the executable bit.
- [ ] **T5.4** On extraction, verify the payload checksum before decoding and the output checksum after, and exit non-zero if either fails. *(R7)*
- [ ] **T5.5** Make sure SFX output is byte-identical to `decompress` output. *(R8)*
- [ ] **T5.6** Make the archive deterministic: no timestamps or build paths embedded. *(R5)*
- [ ] **T5.7** Make sure the archive reads no external files, models or network. *(R4)*

## 6. Tests (agent-written, author-reviewed; see SPEC Tests section)

- [x] **T6.1** Write [TESTS.md](TESTS.md), mapping each of R1–R8 and C1–C3 to concrete tests, with how to run them and known gaps.
- [x] **T6.2** Write the Python tests in `tests/python` (pytest): 253 tests: a fast suite (233, ~10 s), a model suite (`-m lm`, 19) and a GPU suite (`-m gpu`, 1). R8 tests are strict expected failures until `--sfx` exists. Checked against planted bugs.
- [ ] **T6.3** (author) Review the tests and [TESTS.md](TESTS.md).
- [ ] **T6.4** Run the fast suite after every change, and the `lm`/`gpu` suites before full-dataset runs. Fix the compressor when a test fails; never weaken a test without the author's approval.
- [ ] **T6.5** C/C++ tests in `tests/cc` alongside T4.x: bit-exact golden files shared with the Python coder, quantiser and container.
- [ ] **T6.6** Add limit tests (time, memory) once T0.7 sets the limits.

## 7. Benchmarking and metrics

- [ ] **T7.1** Benchmark script: compressed size, bpb, total size (compressed + zipped decompressor), archive size, compress/decompress/extract time, peak memory, and machine info. *(Metrics)*
- [ ] **T7.2** Results log: a table in `results/` per run, with the commit hash.
- [ ] **T7.3** Measure baselines with gzip, bzip2, xz, zstd -19 (and cmix/paq8 if available) on enwik8, for comparison.
- [ ] **T7.4** Run enwik8 round trips through `decompress` and the SFX, confirmed by checksum. *(Acceptance 2)*
- [ ] **T7.5** Run enwik9 for final results only, not tuning. *(Data contract classification, Acceptance 2–4)*

## 8. Acceptance

- [ ] **T8.1** All R1–R8 tests in TESTS.md pass.
- [ ] **T8.2** Round trips on enwik8 and enwik9 through both paths are exact by checksum.
- [ ] **T8.3** All metrics are recorded for both files.
- [ ] **T8.4** Every run is within the memory and time limits on the target platform.

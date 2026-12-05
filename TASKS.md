# Tasks — Text Compression Project

Derived from [SPEC.md](SPEC.md) and [DATA_CONTRACT.md](DATA_CONTRACT.md). Each task lists the requirements (R*) or data contracts (C*) it serves.

**Owner:** `author` tasks need a decision only the author can make. All other tasks, including writing tests, can be done by the agent; the author reviews them.

Status: `[ ]` todo · `[~]` in progress · `[x]` done

---

## 0. Spec and contract fixes (do first)

These are mismatches between the two documents. They need a decision before the tasks that depend on them.

- [x] **T0.1** (author) Fix C1.1: it gives size 10⁹ and enwik8's MD5 for both datasets. It should check each file against its own size and MD5 (enwik8: 10⁸ / `a1fa5ffd…`, enwik9: 10⁹ / `e206c345…`).
- [x] **T0.2** (author) Fix C1.2–C1.3 paths: they say `data/enwik8` / `data/enwik9`, but "Allowed paths" says `data/raw/*.zip` and `data/canonical/*`. *Done: C1.2 names `data/canonical/enwik9` and `data/canonical/enwik8`.*
- [x] **T0.3** (author) Fix the contract IDs: SPEC R6 cites C1 and C3, but the output-location rule is C2 and there is no C3. *Done: R6 cites C1, C2 and C3.*
- [x] **T0.4** (author) Clarify C2 "write-only location": probably means "the only location compression output may be written to".
- [x] **T0.5** (author) Settle C1.4 ("never used for model training") against the SPEC's "use enwik8 for tuning". Does tuning hyperparameters, building dictionaries or adapting online during compression count as training? *Done: C1.4 forbids only offline training (pre-training, distillation, vocabulary selection); tuning on enwik8 is allowed (C4.1); test-time fine-tuning during compression is allowed (C4.5).*
- [x] **T0.6** (author) Decide whether pretrained LMs are allowed (`main.py` loads Qwen3-0.6B). Under R4 the weights must ship inside the decompressor, which adds their size to the total score. Pretrained models were probably trained on Wikipedia, which may break C1.4. *Done: allowed as coding models and as teachers; weights count toward the total; results must name the model (SPEC, Models; C4.6).*
- [x] **T0.7** (author) Set the limits: max memory, max time per direction on enwik9, and target platform (OS, CPU, whether a GPU is allowed). *Done: 10 GB RAM + 80 GB GPU memory, 20 h per direction on enwik9, CPU with an optional GPU (SPEC, Limits).*
- [x] **T0.8** (author) Define the reference zip tool and settings for "size of the zipped decompressor". *Done: Python `zipfile`, deflate level 9, for the code part; the model is counted unzipped (SPEC, Metrics).*

## 1. Project setup

- [x] **T1.1** Lay out the repo: `lmc/` (Python package), `csrc/` (C/C++), `data/{raw,canonical,outputs/compression}`, `scripts/`, `results/`. *(`csrc/` stays empty, and so untracked by git, until T1.4.)*
- [x] **T1.2** Extend `.gitignore` so `data/raw`, `data/canonical` and `data/outputs` are never committed. *(C1.3)* *(`.gitignore` ignores all of `data/`, as well as `models/` and `results/`.)*
- [x] **T1.3** Pin Python dependencies (`requirements.txt` / `pyproject.toml`). Check that torch/transformers support Python 3.14, or choose a supported version.
- [x] **T1.4** Set up the C/C++ build (CMake or Makefile) with fixed compiler flags so builds are reproducible. *(R5)* *(`csrc/CMakeLists.txt`: C11/C++17, `-O2`, no fast-math, `-ffp-contract=off`, `-ffile-prefix-map`, `-Wdate-time -Werror`; `ctest` checks two builds in different directories are byte-identical. Verified with Apple Clang 16 on macOS arm64; GCC on Linux still to check. `csrc/src/main.c` is a placeholder until section 4.)*
- [x] **T1.5** Complete the README: setup, build, usage, and how to run the tests.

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

The model is an LM: the baseline is Qwen3-0.6B-Base (3A), and smaller models come from distillation (3B, 3C) and test-time fine-tuning (3D). Order-N context models, text-specific models and context mixing are not planned for now (author's decision).

- [x] **T3.1** Arithmetic coder (encoder and decoder) with fixed-precision integer math, so results are deterministic across platforms. *(R1, R5)*
- [x] **T3.2** Container format: magic bytes, version, original length, CRC/hash of the original, CRC of the payload. *(R1, R7)*
- [x] **T3.3** CLI `compress` / `decompress` with exit codes and stderr messages. *(Interface)*
- [x] **T3.4** Edge cases: empty file, 1-byte file, multi-byte UTF-8 sequences. *(R2)* Tested in `test_codec.py` and `test_cli.py`.
- [x] **T3.5** Robust decoding: validate the header, bound all allocations and loops, never hang on truncated or random input. *(R7)* Tested in `test_corrupt.py`; see TESTS.md for the forged-header gap.
- [x] **T3.6** LM-based model experiments: a pretrained model and smaller trained models. Measure bpb gain against cost in model size, time and memory. *Done: Qwen3-0.6B-Base baseline (3A), structured-sparse student (3B), from-scratch students 1M–100M (3C), test-time fine-tuning (3D).*
- [x] **T3.7** Experiment harness: run a model on enwik8 (or a prefix of it), record bpb, and log configs and results to `results/`. *Done: `scripts/run_baseline.py` (full round trips), `scripts/bench_lm.py` (prefixes), `scripts/ttft_sweep.py`; results in `results/*.jsonl`.*

## 3A. LM baseline: pretrained LM + token-level arithmetic coding *(T3.1–T3.3, T3.6, T3.7)*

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
- [x] **T3A.5 (M1)** `lmc/codec.py` + `lmc/cli.py`: `compress` / `decompress` with exit codes, stderr messages and stored-mode fallback. *(T3.3, Interface, R2)*
- [x] **T3A.6 (M2)** `lmc/tokenizer.py`: lossless byte-level BPE wrapper; check round trips on enwik8, NFD text and special-token strings. *(R1, R2, R3)*
- [x] **T3A.7 (M3)** `lmc/predictors/hf_causal.py`: any HF causal LM with KV cache and sliding window; Qwen3-0.6B by default. Exact round trips on 10 KB and 100 KB of enwik8, and identical output from repeated runs. *(T3.6, R1, R5)*
- [x] **T3A.8 (M4)** `scripts/bench_lm.py`: bpb, coder overhead against ideal −log₂p, tokens/s and peak memory on enwik8 prefixes, logged to `results/` alongside gzip/xz. *(T3.7)*
- [~] **T3A.9 (M5)** Batched streams on GPU (done), context-window and model comparison on enwik8 samples (done: Qwen3-0.6B-Base, Qwen3-0.6B, SmolLM2-135M, GPT-2, OPT-125M, Pythia-70M). Still to do: a keep-fraction option (e.g. 3/4) and a full bpb vs. speed vs. model-size table.
- [ ] **T3A.10 (M6)** C++ port of coder, quantizer, container and tokenizer, bit-exact with Python on order-0 golden files; then a llama.cpp predictor. *(T4.1, T4.2, T4.5)*
- [x] **T3A.11** Test cases for M1–M3: superseded by the test suite in section 6.
- [x] **T3A.12** enwik8 baseline with Qwen3-0.6B-Base (`scripts/run_baseline.py`, W=2048, 256 streams, bf16, static cache) on an H100 PCIe: 10,196,400 bytes = 0.8157 bpb, round trip verified (C1). 1.35 h each way, 65 GB GPU. Model 596,049,920 params = 1,192,099,840 B (16-bit); code, config and tokenizer 3,737,245 B zipped; total 1,206,033,485 B. Run 20261127-101945, in `results/lm_baseline.jsonl`.
- [ ] **T3A.13** (Depends on T3A.12) enwik9 baseline, final results only (C1). 290.3M tokens: ~14 h per direction on one H100 PCIe at W=2048.
- [x] **T3A.14** float32 softmax for quantisation (predictor version 4, the new default; `--softmax-dtype float64` gives version 3). Frequencies still total 2^28. Files written with the float64 softmax still decode: the decoder switches to whichever precision matches the file's fingerprint. 1M model, 3 MB of enwik8, Mac M4 Pro CPU (float32 model, 12 threads): compressed size unchanged (652,622 B both), compression 56.1 → 48.1 s, decompression 60.4 → 47.7 s (~15–20% faster).

## 3B. Smaller model: structured dynamic sparse training with distillation

Goal: a ~100M-parameter dense student, trained from Qwen3-0.6B-Base by SRigL-style dynamic structured sparsity with a distillation loss, small enough to make the total size (compressed file + decompressor) competitive, especially on enwik9.

**Design decisions**
- **Target:** 99.5M parameters, all 28 layers kept: width 512 (from 1,024), MLP 1,408 (from 3,072), 2 KV groups = 4 query + 2 KV heads (from 16 + 8), vocabulary 32,768 (from 151,643). Width-only pruning fits unit-level prune/regrow better than removing layers.
- **Units and gates:** hidden channels (global), MLP neurons and KV groups (per layer), each with a 0/1 gate. RMSNorm averages over active channels only, so the gated model equals the compacted dense model exactly (tested).
- **SRigL-style schedule:** cubic density schedule from dense to the target; every few steps drop the lowest-scoring active units and regrow the best inactive ones (cosine-decayed regrowth fraction). Scores are |dL/dgate|. Every layer keeps the same counts, so the result is a standard Qwen3 shape.
- **Loss:** KL divergence from the teacher over the kept vocabulary (renormalised), plus optional cross-entropy.
- **Vocabulary:** fixed before training (`vocab-32k-sym`): all 256 bytes, all 5,790 ASCII symbol/whitespace tokens (a data-independent rule, for wiki/XML markup), then the most frequent tokens on FineWeb-Edu + Wikipedia, each with the tokens it is merged from. On enwik8 it needs only 5.6% more tokens than the full vocabulary (the FineWeb-only 32k vocabulary needed 22% more).
- **Data:** FineWeb-Edu `sample/10BT` (Wikipedia URLs removed) and a 700 MB prefix of the 2026-11-01 Wikipedia XML dump, sampled 50/50 (C4). Models trained on the Wikipedia dump must be labelled as such (overlap with enwik).
- **Two phases:** gated full-size student while masks change; once they are final, the student is compacted and distillation continues on the dense 99M model (~2x faster, identical outputs at the switch).

**Tasks**
- [x] **T3B.1** Data contract: FineWeb-Edu as training-only data, contract C4; SPEC scope.
- [x] **T3B.2** `lmc/distill/vocab.py`: vocabulary pruning with merge closure; pruned tokenizer + student-to-teacher id map.
- [x] **T3B.3** `lmc/distill/data.py`, `scripts/prepare_data.py`: pinned download with SHA-256s, Wikipedia filter, frequency counts, uint16 token files, stats (C4.3). 2 shards: 1.49B training tokens.
- [x] **T3B.4** `lmc/distill/student.py`: gates, masked RMSNorm, vocabulary slicing, compaction to dense Qwen3.
- [x] **T3B.5** `lmc/distill/dst.py`: SRigL-style structured prune/regrow scheduler.
- [x] **T3B.6** `scripts/distill_train.py`: distillation loop with DST, evaluation (FineWeb val, enwik8 1 MB), checkpoints, compaction, export usable by `lmc --model`.
- [x] **T3B.7** Tests in `tests/python/test_distill.py` (gated = compacted, scheduler, vocabulary pruning, lmc integration).
- [x] **T3B.8** Pilot run (30M tokens, 114 steps) on the H100 PCIe: pipeline works end to end at ~19k tokens/s; 99.42M-parameter student saved and compacted exactly (masked = compacted bpb). Quality is low as expected for 30M tokens (enwik8 1.93 bpb, FineWeb val 1.44, teacher 0.80). Found and fixed: regrowth swapped back the whole inactive pool each update; now capped by the pool size (test added).
- [x] **T3B.9** Vocabulary for enwik: author chose the ASCII symbol/whitespace rule within 32,768 tokens, plus the Wikipedia dump as training data (contract updated). `scripts/prepare_data.py` handles both corpora; 1.52B FineWeb-Edu + 0.96B Wikipedia tokens prepared.
- [x] **T3B.10** 1B-token run on the H100 PCIe (`models/student-1B`): finished 2026-11-28 09:44 UTC. Loss KD only for steps 0–1199, then KD + 0.5·CE. Student: 99.42M parameters (width 512, MLP 1,408, 4/2 heads, 28 layers, 32k vocab), 199 MB in bf16. Evaluation bpb (teacher-forced, fresh 2,048-token windows): enwik8 first 1 MB 0.994 (teacher 0.801), Wikipedia val 0.887, FineWeb-Edu val 1.049. Trained on the Wikipedia dump (overlap with enwik, C4.2).
- [x] **T3B.11** enwik8 round trip with the student on the H100 PCIe (1,024 streams, ctx 2048, bf16): 12,900,944 bytes = 1.0321 bpb, round trip verified (C1). 21 min each way (~22.3k tokens/s), 71 GB GPU. Model 99,421,696 params = 198,843,392 B (16-bit); code, config and tokenizer 397,330 B zipped; total 212,141,666 B (Qwen3-0.6B-Base: 1,206,033,485 B). Trained on the Wikipedia dump (overlap with enwik). Run 20261128-143036, in `results/lm_baseline.jsonl`.
- [x] **T3B.12** Clean Wikipedia data: `student-1B` was trained on the dump's first 700 MB, which holds the oldest pages and so overlaps enwik (69% of enwik8's and 42% of enwik9's articles by title). Replaced by the two newest dump parts (page IDs 81,975,910–84,714,711, verified against Wikimedia's SHA-1s) minus 391 pages titled like enwik pages: 1.29B training tokens. `scripts/check_wiki_overlap.py`: 0 title matches and 0.007% of 8-word sequences shared with enwik8 (old prefix: 87% of pages, 1.63%). New vocabulary `vocab-32k-tail` from FineWeb-Edu + clean Wikipedia: enwik8 needs 28.31M tokens (old vocabulary 28.21M). Contract C4.2 and the dataset entry updated.
- [ ] **T3B.13** Retrain the student on clean data (`--vocab models/vocab-32k-tail --corpora fineweb-edu=1,wikipedia-tail=1`), then repeat the enwik8 round trip; compare with `student-1B` to measure the effect of the overlap.

## 3C. Smaller models: distillation from scratch

Goal: a size sweep of students trained from random initialisation by distillation from Qwen3-0.6B-Base, to find the best total size (compressed file + decompressor) on enwik8 and enwik9. Simpler and faster per token than the pruned approach (3B), and the only option for very small models.

**Design decisions**
- **Sizes and shapes** (`lmc/distill/shapes.py`, Qwen3 architecture, tied embeddings, one shared 8k vocabulary `vocab-8k-tail`): 100M (102.6M), 50M (49.3M), 10M (11.0M), 5M (5.5M), 1M (1.02M). A shared vocabulary lets all five train on the same batches; 8k is small enough for the 1M student.
- **Training:** 1.25B tokens per student (sized to finish in ≤ 12 h on one H100), KD + 0.5·CE from step 0, 262k tokens per step, cosine schedule, peak learning rate by size (3e-4 to 2e-3). Clean data: FineWeb-Edu + Wikipedia tail, 50/50 (no enwik overlap, C4.2).
- **One job:** all five students train in one process (`scripts/distill_scratch.py`); the teacher runs once per batch and each student learns from the same batch. ~31.5k tokens/s on the H100 PCIe.
- **No pruned-start comparison** for now (author's choice).

**Tasks**
- [x] **T3C.1** `lmc/distill/common.py` (shared helpers), `lmc/distill/shapes.py`, `scripts/distill_scratch.py`; tests for shapes and the KD loss.
- [x] **T3C.2** Vocabulary `vocab-8k-tail` (frequency only; the 5,790-token symbol rule does not fit) and tokenized corpora: 1.80B FineWeb-Edu + 1.42B Wikipedia tokens.
- [x] **T3C.3** Training run on the H100 PCIe: all five students, 1.25B tokens each (4,768 steps), 2026-11-28 20:10 → 2026-11-29 07:15 UTC (11.1 h). Final enwik8 bpb (first 1 MB, teacher-forced; teacher 0.801): 100M 1.157, 50M 1.154, 10M 1.256, 5M 1.327, 1M 1.603. Models in `models/distill-<size>-1.25Btok/final` on the H100. (A first three-job plan with 32k/8k/4k vocabularies, ~40 h, was stopped after 10 minutes.)
- [x] **T3C.4** enwik8 round trips on the H100 PCIe (1,024 streams, ctx 2048, bf16), all verified (C1), 2026-11-29 11:23–13:02 UTC. Coded text / model (parameters × 16 bits) / total (bytes; code, config and tokenizer add ~118,370 B zipped): 1M 20,707,463 / 2,043,776 / **22,869,604**; 5M 17,220,178 / 11,045,248 / 28,383,792; 10M 16,301,373 / 21,937,664 / 38,357,412; 50M 14,909,868 / 98,669,568 / 113,697,818; 100M 14,959,699 / 205,272,832 / 220,350,918. bpb 1.657 / 1.378 / 1.304 / 1.193 / 1.197. Speed 77k → 36k tokens/s (7–15 min per direction). Best enwik8 total: 1M. Results in `results/lm_baseline.jsonl`; curves in `results/distill-sweep-1.25Btok.svg`.
- [x] **T3C.6** CPU-only enwik8 round trip with the 1M student on a Mac M4 Pro (1,024 streams, ctx 2048, float32, 12 threads), verified (C1), 2026-11-29: compress 54.3 min (10.0k tokens/s), decompress 52.5 min (10.4k tokens/s), peak RAM 7.3 GB. Coded text 20,703,883 B (1.656 bpb), total 22,866,024 B. About 7.5× slower than the H100 GPU (~7 min per direction). A run on the H100 VM's CPU (EPYC, 28 threads, GPU hidden; ~4.6k tokens/s, ~2 h per direction) was stopped at 64% of compression to free the VM.
- [x] **T3C.7** enwik9 round trip with the 1M student on the H100 PCIe (1,024 streams, ctx 2048, bf16, float32 softmax, C++ range coder), verified (C1), 2026-11-30 22:36 → 2026-12-01 00:59 UTC. 343,861,536 tokens. Coded text 194,874,783 B (1.559 bpb) + model 2,043,776 B + code 128,029 B zipped = **total 197,046,588 B**. Compress 73.3 min (78.2k tokens/s), decompress 69.4 min (82.6k tokens/s); GPU 5 GB, ~55% busy; peak RAM 17.2 GB compressing (the whole token array in Python; above the 10 GB limit, which applies to the C/C++ version), 6.6 GB decompressing. Results in `results/lm_baseline.jsonl`.
- [ ] **T3C.5** Optional: multi-GPU (data-parallel) training for 8×H100 (~2–2.5 h per 1B tokens instead of ~12.5 h).

## 3D. Test-time fine-tuning (TTFT) of the 1M student

Goal: adapt the best-total model (1M, T3C.4) to the file being compressed. `lmc compress --ttft-epochs E` tokenizes the input, fine-tunes the pretrained model on it for E epochs, then codes the input with the fine-tuned model. Decompression uses the same fine-tuned model.

**Design decisions**
- **The fine-tuned weights travel in the compressed file** (container v3, weights section; bf16 safetensors, lzma, ~1.48 MB for the 1M model). The decoder can't fine-tune without the input, so it loads these weights instead. It needs only the model's config and tokenizer, so the pretrained weights leave the decompressor. Total = coded text + model (parameters × 16 bits; counted once, and the same as without TTFT) + zipped code, config and tokenizer.
- **Objective:** cross-entropy over the codable vocabulary, which is what coding pays for; no teacher. Windows of 2048 tokens, each starting with the start token as the coder's streams do; 1 epoch = every token is a target once. 131k tokens per step, AdamW, 5% warm-up, cosine to 10%, gradient clipping 1.0, bf16 autocast. Fine-tuning time counts as compression time.
- **Reproducibility:** only coding has to be deterministic. The encoder reloads the model from the packed weights through the decoder's code path, and the weights' hash is part of the fingerprint.
- **Data contract:** TTFT on enwik is allowed by C4.5 (author's decision); offline training on enwik stays forbidden (C1.4, C4.1).
- **Online adaptation** (encoder and decoder both update the model while coding, no stored weights) was considered and set aside: every training step would have to be bit-identical in two processes.

**Tasks**
- [x] **T3D.1** `lmc/ttft.py`, container v3 (v2 still read), `HFCausalLMPredictor.adapt()` and loading of embedded weights, `codec.compress(adapt=...)`, CLI `--ttft-epochs/--ttft-lr/--ttft-seq/--ttft-batch-tokens`, size accounting in `scripts/run_baseline.py` (model at parameters × 16 bits, counted once; `scripts/recount_totals.py` re-applies it to earlier records); tests in `tests/python/test_ttft.py`; contract C4.5.
- [x] **T3D.2** Settings sweep on enwik8 (`scripts/ttft_sweep.py`, teacher-forced bpb over the whole file; base model 1.686). Best learning rate: 3e-3 for 1–2 epochs (1.477, 1.449), 1e-2 for 3 epochs (1.426). ~25 s per epoch on the H100 PCIe. Results in `results/ttft_sweep.jsonl`.
- [x] **T3D.3** enwik8 round trips on the H100 PCIe (1,024 streams, ctx 2048, bf16), all verified (C1), 2026-11-29 14:39–15:25 UTC. Fine-tuning changes the weights' values, not the model's size, so only the coded text differs. Total = coded text + model (1,021,888 params × 2 B = 2,043,776 B) + code, config and tokenizer (118,365 B zipped). No TTFT: 20,707,463 → 22,869,604. 1 epoch, lr 3e-3: 18,224,204 → 20,386,345 (−10.9%). 2 epochs, lr 3e-3: 17,878,016 → 20,040,157 (−12.4%). 3 epochs, lr 1e-2: 17,612,801 → **19,774,942 (−13.5%)**. Compression 7.9–8.7 min (fine-tuning 31–92 s included), decompression ~7 min. Results in `results/lm_baseline.jsonl`.
- [ ] **T3D.4** Optional: more epochs (gains are still ~1.4% per extra epoch at 3), and TTFT on the 5M student (its weights are ~5× larger, so it needs a bigger gain to pay off).

## 4. C/C++ implementation (deployment)

- [x] **T4.1** Port the arithmetic coder, bit-exact with the Python version. *(R1, R5)* *(`csrc/src/rangecoder.hpp` + batched C API `coder_capi.cpp` → `liblmccoder`, used by the Python codec through `lmc/native.py` (ctypes), with the Python coder as fallback. Byte-identical output; files decode with either. Tests: ctest `rangecoder`, `tests/python/test_native.py`. Speed on the Mac M4 Pro: 59M symbols/s encode, 83M decode (Python: 1.6M), but end to end only ~2% faster on CPU: the model forward (~70%) and the float64 softmax/quantisation (~30%) dominate each step.)*
- [ ] **T4.2** Port the container format and integrity checks. *(R1, R7)*
- [ ] **T4.3** Port the chosen model (LM inference). Avoid floating-point nondeterminism (fixed-point, or strict FP flags with no fast-math). *(R5)*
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

- [ ] **T7.1** Benchmark script: compressed size, bpb, total size (coded text + model at 16 bits per parameter + zipped code), archive size, compress/decompress/extract time, peak memory, and machine info. *(Metrics)*
- [ ] **T7.2** Results log: a table in `results/` per run, with the commit hash.
- [ ] **T7.3** Measure baselines with gzip, bzip2, xz, zstd -19 (and cmix/paq8 if available) on enwik8, for comparison.
- [ ] **T7.4** Run enwik8 round trips through `decompress` and the SFX, confirmed by checksum. *(Acceptance 2)*
- [ ] **T7.5** Run enwik9 for final results only, not tuning. *(Data contract classification, Acceptance 2–4)*

## 8. Acceptance

- [ ] **T8.1** All R1–R8 tests in TESTS.md pass.
- [ ] **T8.2** Round trips on enwik8 and enwik9 through both paths are exact by checksum.
- [ ] **T8.3** All metrics are recorded for both files.
- [ ] **T8.4** Every run is within the memory and time limits on the target platform.

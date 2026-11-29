# Tests

Tests for requirements R1–R8 in [SPEC.md](SPEC.md) and data contracts C1–C3 in [DATA_CONTRACT.md](DATA_CONTRACT.md). The agent writes and maintains them, and the author reviews them (see the Tests section of the spec).

## How to run

```bash
pip install -r requirements-dev.txt     # pytest

python -m pytest                         # fast suite: ~10 s, no model, no GPU
python -m pytest -m lm                   # model suite: CPU, needs a cached HF model, ~30 s
python -m pytest -m gpu                  # GPU suite: needs CUDA and a cached HF model
python -m pytest -m ""                   # everything
```

C/C++ build (`csrc/`), with CMake's test runner:

```bash
cmake -S csrc -B build/c && cmake --build build/c && ctest --test-dir build/c
```

`ctest` runs the C++ range coder's unit tests, checks `lmc --version`, and checks that building twice in different directories gives byte-identical binaries (R5, T1.4).

- **When to run:** the fast suite after every code change; the `lm` and `gpu` suites before any full enwik8/enwik9 run.
- **No network:** tests set `HF_HUB_OFFLINE=1`. The `lm` and `gpu` tests use the first model already cached from `HuggingFaceTB/SmolLM2-135M`, `Qwen/Qwen3-0.6B-Base` or `Qwen/Qwen3-0.6B`, and are skipped if none is.
- **Dataset tests:** tests that use enwik8 verify it first (C1.1) and are skipped if `data/canonical/enwik8` is missing.
- **Expected failures:** R8 tests are marked as strict expected failures (`xfail`) until `--sfx` exists. When it works they report XPASS, which fails the run, and the markers must be removed.

## Layout

| File | Covers |
| --- | --- |
| [tests/python/conftest.py](tests/python/conftest.py) | Shared fixtures: UTF-8 edge-case inputs, CLI runner, verified enwik8 sample, cached-model lookup |
| [tests/python/test_coder.py](tests/python/test_coder.py) | Range coder and frequency quantisation |
| [tests/python/test_container.py](tests/python/test_container.py) | File format: every header field round-trips |
| [tests/python/test_codec.py](tests/python/test_codec.py) | Round trips, determinism, streams, stored-mode fallback (order-0 model) |
| [tests/python/test_corrupt.py](tests/python/test_corrupt.py) | Damaged, truncated, forged and foreign inputs |
| [tests/python/test_cli.py](tests/python/test_cli.py) | Command-line interface, exit codes, error messages |
| [tests/python/test_datasets.py](tests/python/test_datasets.py) | Dataset verification and output-location rules |
| [tests/python/test_self_contained.py](tests/python/test_self_contained.py) | What decompression reads (audited file opens and network calls) |
| [tests/python/test_lm.py](tests/python/test_lm.py) | LM path: lossless tokenizer, separate-process round trips on CPU and GPU, setting mismatches |
| [tests/python/test_sfx.py](tests/python/test_sfx.py) | Self-extracting archive (expected failures for now) |
| [tests/python/test_distill.py](tests/python/test_distill.py) | Smaller-model training (TASKS 3B): a gated model equals its compacted dense model, saved models reload, gate gradients, vocabulary slicing, prune/regrow schedule, lossless vocabulary pruning, and a compacted student used as an `lmc` model |
| [tests/python/test_ttft.py](tests/python/test_ttft.py) | Test-time fine-tuning (TASKS 3D): training windows cover every token once, weight packing, round trip with the fine-tuned weights in the file and the model's own weights removed, reproducible output, fine-tuning lowers the model's bits, damaged or mismatched weights rejected, v2 files still decode, CLI rejects `--ttft-epochs` without an LM |
| [tests/python/test_native.py](tests/python/test_native.py) | C++ range coder (T4.1): byte-identical to the Python coder over random tables, stream counts and partial final steps; streams decode with either coder; invalid intervals and zero-frequency updates rejected instead of hanging; bounded on garbage; codec files identical with either coder. Builds `liblmccoder` with CMake if it is missing |
| `tests/cc/` | C/C++ tests: added with the C++ port (T4.x, T6.5) |

## Requirements to tests

| Req. | What is checked | Tests |
| --- | --- | --- |
| **R1** Lossless | Round trips for 12 UTF-8 edge cases × 6 stream counts; all 256 one-byte files; more streams than symbols; non-UTF-8 and random data (stored mode); 60 KB of enwik8; LM round trips on CPU and GPU in separate processes; CLI round trips. Coder round trips with 2–1,000-symbol alphabets, 9–32-bit totals and minimum-frequency symbols. | `test_codec.py::test_roundtrip_text_cases`, `test_one_byte_files_all_values`, `test_more_streams_than_symbols`, `test_stream_layout_covers_every_symbol_once`, `test_non_utf8_input_still_roundtrips`, `test_enwik8_sample_roundtrip_and_compresses`; `test_cli.py::test_cli_roundtrip`; `test_lm.py::test_lm_roundtrip_across_processes_*`, `test_lm_empty_and_one_byte`; `test_coder.py` |
| **R2** Text input | Empty file, 1-byte file, newline only, 2-, 3- and 4-byte UTF-8, combining characters, CRLF and tabs, wiki markup. Empty input never loads a model. | `conftest.py::TEXT_CASES` (used by most tests); `test_codec.py::test_empty_input_is_stored_without_building_a_model` |
| **R3** No preprocessing | The LM tokenizer is lossless: no Unicode normalisation (NFD text), no special-token parsing (`<\|endoftext\|>` in the input), no whitespace cleanup; same token ids as the original tokenizer on ordinary text. The header stores the SHA-256 of the exact input. | `test_lm.py::test_tokenizer_is_lossless`, `test_tokenizer_matches_hf_on_plain_text`, `test_tokenizer_enwik8_sample_roundtrip`; `test_codec.py::test_header_records_original_hash` |
| **R4** Self-contained | Decompression runs under an audit hook: it opens nothing in `data/` and makes no network calls; with the order-0 model it opens no model files. | `test_self_contained.py` |
| **R5** Deterministic | Same input gives the same file: in one process, across processes (CLI), and for the LM on CPU and GPU. Quantisation is deterministic. | `test_codec.py::test_compression_is_deterministic`; `test_cli.py::test_cli_is_deterministic_across_processes`; `test_lm.py::test_lm_roundtrip_across_processes_*`; `test_coder.py::test_quantize_is_deterministic`; `test_lm.py::test_lm_softmax_precision_files_decode` (float32 and float64 softmax files both decode) |
| **R6** Data rules | See C1–C3 below. | `test_datasets.py` |
| **R7** Corrupt input | Every bit flip in the header and a sample in the payload; truncation at 7 points; one extra byte; random garbage; valid magic plus garbage; plain text; wrong version; forged headers with valid CRCs (stream count, precision, symbol count, mode, model name, length limit, stream table); wrong model fingerprint, name or settings; damaged, unloadable or mismatched embedded fine-tuned weights; failed integrity check. All raise a clean error quickly, and the CLI exits non-zero with `lmc: error:` and no traceback, leaving no output file. The decoder stays in range on garbage. | `test_corrupt.py`; `test_cli.py::test_cli_decompress_*`, `test_cli_rejects_bad_options`, `test_cli_usage_error_exit_code`; `test_lm.py::test_lm_rejects_different_settings`; `test_coder.py::test_decoder_never_raises_on_garbage`; `test_ttft.py::test_damaged_weights_are_rejected` |
| **R8** Self-extracting archive | Archive restores the original; output equals `decompress`; archive is deterministic; damaged archive exits with an error. **Expected failures until `--sfx` is implemented.** | `test_sfx.py`; `test_cli.py::test_cli_sfx_not_implemented_yet` (current behaviour) |
| Interface | `compress`/`decompress` with file paths; exit code 0 on success, non-zero with a stderr message on error; usage errors exit 2. | `test_cli.py` |

## Data contracts to tests

| Contract | What is checked | Tests |
| --- | --- | --- |
| **C1** Verification | enwik8/enwik9 are rejected unless size, MD5 and SHA-1 all match (wrong content, right size with wrong content); the real enwik8 passes. | `test_datasets.py::test_verify_*`; `conftest.py::enwik8_sample` |
| **C2** Output location | Inside `data/`, only `data/outputs/compression/` is writable; output from a dataset must go under `data/outputs/compression/<dataset>/`; the CLI refuses to write into `data/canonical/` or `data/raw/`, and refuses dataset output elsewhere before reading the dataset. | `test_datasets.py::test_writes_inside_data_*`, `test_dataset_output_*`, `test_cli_refuses_*` |
| **C3** Splits | Split names are recognised; a split is rejected when `MD5SUMS`/`SHA1SUMS` are missing. | `test_datasets.py::test_dataset_name`, `test_split_without_checksum_files_is_rejected` |
| **C4** Training data | Vocabulary pruning keeps all 256 bytes and is lossless on every edge-case input; the student's tokens map to the same bytes in the teacher's vocabulary. (Download, Wikipedia filter and run records are in `scripts/prepare_data.py`; not unit-tested.) | `test_distill.py::test_vocab_pruning_*` |
| **C4.5** Test-time fine-tuning | The adapted weights exist only inside the compressed file: the decoder restores the input from the file plus the model's config and tokenizer. | `test_ttft.py::test_ttft_roundtrip_without_pretrained_weights` |

## Known gaps

- **Forged headers that pass the CRC** can declare up to 2^40 symbols. Decoding stays bounded and ends in an integrity error, but it may run for a long time. R7 covers damaged files, which the CRCs catch; deliberately crafted files are out of scope.
- **R4 for the LM prototype:** the Python decompressor loads the model from the local Hugging Face cache. In the deployed C++ decompressor the weights are part of the decompressor itself. The test checks for no data files and no network only.
- **Full-dataset round trips** (acceptance criterion 2) are too slow for the test suite. They run through `scripts/run_baseline.py`, which checks the restored file against C1; results are in `results/lm_baseline.jsonl`.
- **Limits** (10 GB RAM, 80 GB GPU memory, 20 h per direction on enwik9) apply to the C/C++ implementation, which doesn't exist yet, so there are no limit tests yet.
- **C/C++ tests** come with the C++ port: bit-exact golden files shared with the Python version.

## Checking the tests themselves

Bugs were planted in the code to confirm that the suite fails:

| Planted bug | Result |
| --- | --- |
| A symbol frequency can be 0 (uncodable) | Caught |
| The integrity check after decoding is skipped | Caught |
| The decoder feeds a different padding token to finished streams | Not caught, and correctly so: padding is only fed after a stream's last symbol, so it can never affect the output |

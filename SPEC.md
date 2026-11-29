# Spec — Text Compression Project

## Goal

Build a lossless compressor for English text that gets the best possible compressed size on enwik9, using enwik8 for development.

**Focus: text compression.** The compressor is designed and tuned for natural-language text only. Modelling choices (e.g. word, character and markup context) should exploit the structure of text, and compression ratio is measured only on text. It is not a general-purpose compressor: for now, only text inputs are supported (R2), and other data types (images, audio, executables, already-compressed files) are out of scope.

## Scope

- **In scope:** enwik8 and enwik9, as defined in [DATA_CONTRACT.md](DATA_CONTRACT.md).
- **In scope, for training only:** FineWeb-Edu (`sample/10BT`) and part of the 2026-11-01 Wikipedia XML dump, used to train and distil smaller models and to choose their vocabulary. Never used to report compression results. enwik's articles are kept out of the training data (data contract C4).
- **Out of scope (for now):** the Pile and any other dataset, until it is added to the data contract.
- **Out of scope (for now):** non-text inputs. No effort is spent on detecting, modelling or round-tripping binary formats.

## Interface

A command-line tool that supports two ways of restoring the original:

1. **Compressed file + decompressor:** `compress` writes a compressed file, and `decompress` restores it.
2. **Self-extracting archive:** `compress --sfx` writes an executable that contains both the decompression code and the compressed data. Running it writes the original file, with no decompressor needed.

```text
compress   <input> <output>          # write a compressed file
decompress <input> <output>          # restore the original from a compressed file

compress --sfx <input> <archive>     # write a self-extracting archive
<archive> <output>                   # run the archive to restore the original
```

- Input, output and archive are file paths.
- Exit code 0 on success, non-zero on any error, with a message on stderr.

## Requirements

| ID | Requirement |
| --- | --- |
| R1 | **Lossless:** decompressing a compressed file, or running a self-extracting archive, reproduces the original byte for byte. |
| R2 | **Text input:** works on any UTF-8 text file, including an empty file and a 1-byte file. Non-text input (binary or non-UTF-8 data) is not supported for now, and behaviour on it is unspecified. |
| R3 | **No preprocessing:** the input is compressed exactly as given, with no changes beforehand (see the data contract's Schema field). |
| R4 | **Self-contained output:** decompression needs only the compressed file and the decompressor; extraction needs only the archive itself. Neither reads any other model, dictionary or data file, and nothing from enwik8, enwik9 or the network. |
| R5 | **Deterministic:** the same input always gives the same compressed file and the same archive. |
| R6 | **Data rules:** follow data contracts C1, C2 and C3: verify the input checksum before use (C1, C3) and write output only to `data/outputs/compression` (C2). |
| R7 | **Corrupt input:** decompressing a damaged or non-compressed file exits with an error and never crashes or hangs. A self-extracting archive checks the integrity of its compressed data and of the restored output, and exits with an error if either check fails. |
| R8 | **Self-extracting archive:** `compress --sfx` outputs a single executable file that restores the original when run, without the separate decompressor. Its output is identical to that of `decompress` on the same input. |

## Metrics

For each run on enwik8 or enwik9, record:

- **Compressed size** in bytes.
- **Bits per byte** = 8 × coded text size ÷ original size (see Total size).
- **Total size** = coded text + model + zipped code. This is the main enwik9 score, as in the Hutter Prize.
  - **Model:** the weights at their exact size, parameters × 16 bits (2 bytes per parameter), never zipped. Counted once, wherever the weights travel (in the decompressor, or in the compressed file after test-time fine-tuning).
  - **Code:** the decompressor's code plus the model's config and tokenizer, zipped with Python's `zipfile` module (`ZIP_DEFLATED`, compression level 9).
- **Archive size** = size of the self-extracting archive in bytes, for comparison with the total size.
- **Compression, decompression and extraction time**, and **peak memory**.
- The machine used (CPU, RAM, GPU, OS).

## Limits

| Limit | Value |
| --- | --- |
| Max memory | 10 GB RAM, plus 80 GB GPU memory when a GPU is used |
| Max time per direction on enwik9 | 20 hours |
| Platform | CPU, optionally with one GPU. Compression and decompression must run on the same machine type (R5). |

## Models

Pretrained language models (e.g. Qwen3-0.6B-Base) are allowed, both as the coding model and as a teacher for distillation. A coding model's weights count toward the total size (Metrics). Their training data is not ours and may include Wikipedia text, and so enwik; results that use a pretrained model, directly or as a teacher, must say so (data contract C4.6).

## Programming languages

The project uses two languages, each for a different stage:

| Stage | Language | Purpose |
| --- | --- | --- |
| Development | Python | Prototyping and experimenting with models and algorithms, where ease of change matters more than speed. |
| Deployment | C/C++ | The final compressor, decompressor and self-extracting archive, for speed and memory efficiency. |

- The C/C++ implementation is the deployed product: the metrics, limits and acceptance criteria in this spec apply to it.
- The Python implementation is a development tool and is not required to meet the time and memory limits.

## Tests

All tests live in the `tests/` folder: Python tests in `tests/python/` (pytest) and C/C++ tests in `tests/cc/`. [TESTS.md](TESTS.md) maps each requirement to its tests and explains how to run them.

- **Ownership:** the agent writes and maintains the tests, and the author reviews them. The author can add, change or remove any test at any time.
- **Changing tests:** tests may be added or made stricter at any time. A test must never be weakened, skipped or deleted to make a failing test pass: the agent fixes the compressor instead, or raises the issue with the author, who decides. Any change that loosens a test must be approved by the author and explained in TESTS.md.
- **Running tests:** the fast suite (`python -m pytest`) runs after every code change. The model and GPU suites (`-m lm`, `-m gpu`) run before any full enwik8 or enwik9 run.
- **Coverage:** the tests check requirements R1–R8 and data contracts C1–C3, as described in [TESTS.md](TESTS.md). Requirements that aren't implemented yet are tested as strict expected failures, so they report as soon as the feature works.
- **Checking the tests:** when a test is added, it should be shown to fail on a planted bug where practical, and the result recorded in TESTS.md.

## Acceptance criteria

The compressor is accepted when:

1. All tests for R1–R8 in [TESTS.md](TESTS.md) pass, with no expected failures left.
2. Round trips on enwik8 and enwik9, through both `decompress` and the self-extracting archive, reproduce the exact original files, confirmed by checksum.
3. All metrics above are recorded for both files.
4. Each run stays within the limits above.

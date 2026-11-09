# Spec — Text Compression Project

## Goal

Build a lossless compressor for English text that gets the best possible compressed size on enwik9, using enwik8 for development.

**Focus: text compression.** The compressor is designed and tuned for natural-language text only. Modelling choices (e.g. word, character and markup context) should exploit the structure of text, and compression ratio is measured only on text. It is not a general-purpose compressor: for now, only text inputs are supported (R2), and other data types (images, audio, executables, already-compressed files) are out of scope.

## Scope

- **In scope:** enwik8 and enwik9, as defined in [DATA_CONTRACT.md](DATA_CONTRACT.md).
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
| R6 | **Data rules:** follow data contracts C1 and C3, including verifying the input checksum before use and writing output only to `data/outputs/compression`. |
| R7 | **Corrupt input:** decompressing a damaged or non-compressed file exits with an error and never crashes or hangs. A self-extracting archive checks the integrity of its compressed data and of the restored output, and exits with an error if either check fails. |
| R8 | **Self-extracting archive:** `compress --sfx` outputs a single executable file that restores the original when run, without the separate decompressor. Its output is identical to that of `decompress` on the same input. |

## Metrics

For each run on enwik8 or enwik9, record:

- **Compressed size** in bytes.
- **Bits per byte** = 8 × compressed size ÷ original size.
- **Total size** = compressed size + size of the zipped decompressor. This is the main enwik9 score, as in the Hutter Prize.
- **Archive size** = size of the self-extracting archive in bytes, for comparison with the total size.
- **Compression, decompression and extraction time**, and **peak memory**.
- The machine used (CPU, RAM, OS).

## Limits

| Limit | Value |
| --- | --- |
| Max memory | *TBD* (e.g. 10 GB) |
| Max time per direction on enwik9 | *TBD* (e.g. 50 hours) |
| Platform (OS, CPU) | *TBD* |

## Programming languages

The project uses two languages, each for a different stage:

| Stage | Language | Purpose |
| --- | --- | --- |
| Development | Python | Prototyping and experimenting with models and algorithms, where ease of change matters more than speed. |
| Deployment | C/C++ | The final compressor, decompressor and self-extracting archive, for speed and memory efficiency. |

- The C/C++ implementation is the deployed product: the metrics, limits and acceptance criteria in this spec apply to it.
- The Python implementation is a development tool and is not required to meet the time and memory limits.

## Tests

All tests live in the `tests/` folder and are written by the author.

- **Ownership:** the author writes and maintains every test. Write access to `tests/` is reserved for the author only.
- **Agent restrictions:** the agent must not create, modify, rename or delete anything in `tests/`. This includes changes made to get a failing test to pass: if a test fails, the agent fixes the compressor or raises the issue with the author, and never edits the test.
- **Agent role:** the agent may read and run the tests, and may discuss them with the author. It can suggest which tests to include and how to write them, and point out gaps or mistakes in existing tests. Any suggestion is applied by the author. 
- **Coverage:** the tests check requirements R1–R8, as described in [TESTS.md](TESTS.md).

## Acceptance criteria

The compressor is accepted when:

1. R1–R8 pass in [TESTS.md](TESTS.md).
2. Round trips on enwik8 and enwik9, through both `decompress` and the self-extracting archive, reproduce the exact original files, confirmed by checksum.
3. All metrics above are recorded for both files.
4. Each run stays within the limits above.

# Data Contract — Text Compression Project

## Datasets

### enwik9

- **Provenance:**
  - **Source:** Matt Mahoney's Large Text Compression Benchmark, `http://mattmahoney.net/dc/enwik9.zip`. First 10⁹ bytes of the English Wikipedia dump `enwiki-20060303-pages-articles.xml`.
  - **Version:** Wikipedia dump of 2006-03-03. The file is frozen and never changes. Date downloaded: 2026-11-26.
  - **License:** Wikipedia text, CC BY-SA 3.0 / GFDL. Attribution and share-alike apply to any redistributed derivative.
- **Integrity:** Exact size: 1,000,000,000 bytes. MD5: `e206c3450ac99950df65bf70ef61a12d`. SHA-1: `2996e86fb978f93cca8f566cc56998923e7fe581` (both match the published values at `http://mattmahoney.net/dc/textdata.html`; downloaded file verified 2026-11-26).
- **Schema:** One unstructured byte stream: raw XML with wiki markup, mostly UTF-8. No records or fields. It's compressed as-is, with no changes.
- **Allowed paths:** `data/raw/enwik9.zip` (download) and `data/canonical/enwik9` (extracted, read-only). Never committed to git.
- **Classification:** Public. Use for final reported results only, not for tuning.
- **Prompt rule:** Short excerpts (a few KB at most) may go into AI prompts for debugging. Never paste the whole file or large chunks.

### enwik8

- **Provenance:**
  - **Source:** Same benchmark, `http://mattmahoney.net/dc/enwik8.zip`. First 10⁸ bytes of the same Wikipedia dump `enwiki-20060303-pages-articles.xml`.
  - **Version:** Wikipedia dump of 2006-03-03. The file is frozen and never changes. Date downloaded: 2026-11-26.
  - **License:** Wikipedia text, CC BY-SA 3.0 / GFDL.
- **Integrity:** Exact size: 100,000,000 bytes, identical to the first 100,000,000 bytes of enwik9. MD5: `a1fa5ffddb56f4953e226637dabbb36a`. SHA-1: `57b8363b814821dc9d47aa4d41f58733519076b2` (both match the published values at `http://mattmahoney.net/dc/textdata.html`; downloaded file verified 2026-11-26).
- **Schema:** Same as enwik9: a raw XML/wiki-markup byte stream with no structure imposed.
- **Allowed paths:** `data/raw/enwik8.zip` and `data/canonical/enwik8` (read-only). Never committed to git.
- **Classification:** Public. Use for development and tuning.
- **Prompt rule:** Short excerpts may go into AI prompts for debugging and analysis. Never paste the whole file.

### enwik9 splits (derived)

- **Provenance:** Derived from `data/canonical/enwik9` by cutting it into 10 consecutive chunks of exactly 100,000,000 bytes each, named `enwik9_0` … `enwik9_9`. `enwik9_k` holds bytes `k × 10^8` to `(k+1) × 10^8 − 1` of enwik9. The bytes are copied as-is, with no other changes. Created only after enwik9 passes C1.1.
- **Purpose:** Testing at a manageable size: correctness, speed, memory and scaling checks before running the full 1 GB file. Concatenating `enwik9_0` … `enwik9_9` in order must reproduce enwik9 exactly.
- **Integrity:** Each split is exactly 100,000,000 bytes. Its MD5 and SHA-1 are recorded in `data/canonical/enwik9_splits/MD5SUMS` and `SHA1SUMS` when the split is created. `enwik9_0` is byte-identical to enwik8, so its MD5 must be `a1fa5ffddb56f4953e226637dabbb36a` and its SHA-1 `57b8363b814821dc9d47aa4d41f58733519076b2`.
- **Schema:** Same as enwik9. Split boundaries are byte offsets, so a split may start or end in the middle of a multi-byte UTF-8 character, an XML tag or a wiki article.
- **Allowed paths:** `data/canonical/enwik9_splits/enwik9_0` … `enwik9_9`, `MD5SUMS` and `SHA1SUMS` (read-only once created). Never committed to git.
- **Classification:** Public. Same rules as enwik9: use for testing only, not for tuning. Results on splits are for testing only. Final reported results use the full enwik9 file.
- **Prompt rule:** Same as enwik9.

## Data Contracts
- Data Contract C1:
  - **Applies to:** enwik9 and enwik8
  - **Requirements:**
    1. Verify the size, MD5 and SHA-1 checksums of each file before using. All three must match:
       - enwik9: size is 10^9 bytes, MD5 is `e206c3450ac99950df65bf70ef61a12d` and SHA-1 is `2996e86fb978f93cca8f566cc56998923e7fe581`.
       - enwik8: size is 10^8 bytes, MD5 is `a1fa5ffddb56f4953e226637dabbb36a` and SHA-1 is `57b8363b814821dc9d47aa4d41f58733519076b2`.
    2. Never write to the raw file at data/enwik9 or data/enwik8.
    3. data/enwik9 and data/enwik8 must not be committed to git.
    4. enwik9 and enwik8 must never be used for model training.
    5. Follow the prompt rule for short excerpts only.

- Data Contract C2:
  - **Applies to:** All output produced from enwik8, enwik9 or the enwik9 splits: compressed files, self-extracting archives, restored (decompressed or extracted) files, and run logs.
  - **Requirements:**
    1. Write all output only under `data/outputs/compression/`. Never write anywhere else in `data/`, and never overwrite or modify `data/raw/` or `data/canonical/`.
    2. Organise output by dataset and run: `data/outputs/compression/<dataset>/<run-id>/`, where `<dataset>` is `enwik8`, `enwik9` or `enwik9_<k>`, and `<run-id>` identifies the run (e.g. a timestamp plus the short commit hash).
    3. Every restored file must be checked against the source file's size, MD5 and SHA-1 (from C1 or the split `MD5SUMS` / `SHA1SUMS`) before a round trip is reported as successful.
    4. Output is disposable: it may be deleted or regenerated at any time, and it is never used as input to compression or for model training.
    5. Output must not be committed to git.

- Data Contract C3:
  - **Applies to:** enwik9 splits (`enwik9_0` … `enwik9_9`)
  - **Requirements:**
    1. Create splits only from an enwik9 file that has passed C1.1, using a script in the repo, so the splits can be reproduced.
    2. Verify each split's size (10^8 bytes), MD5 and SHA-1 against `MD5SUMS` and `SHA1SUMS` before using it. `enwik9_0` must also match enwik8's MD5 and SHA-1.
    3. When the splits are joined in order (`enwik9_0` … `enwik9_9`), the result must be byte-identical to enwik9: 10^9 bytes with MD5 `e206c3450ac99950df65bf70ef61a12d` and SHA-1 `2996e86fb978f93cca8f566cc56998923e7fe581`. Check this when the splits are created, and the split set is invalid if the check fails.
    4. Never write to a split after it is created, and never commit splits, `MD5SUMS` or `SHA1SUMS` to git.
    5. Use splits for testing only, not for tuning or model training. Final enwik9 results are reported on the full file only.
    6. Follow the enwik9 prompt rule.

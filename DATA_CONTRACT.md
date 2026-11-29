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

### FineWeb-Edu (training only)

- **Provenance:**
  - **Source:** Hugging Face dataset `HuggingFaceFW/fineweb-edu`, subset `sample/10BT`: 14 Parquet shards, 28.5 GB, about 10B tokens of English web pages from Common Crawl, filtered for educational quality.
  - **Version:** repository revision `87f09149ef47`. Shards are downloaded at that revision, so the data cannot change underneath a run. Date downloaded: recorded in `data/raw/fineweb-edu/SHA256SUMS`.
  - **License:** ODC-By 1.0, plus the Common Crawl terms of use. Attribution applies to any redistributed derivative.
- **Integrity:** the size and SHA-256 of each downloaded shard are recorded in `data/raw/fineweb-edu/SHA256SUMS` and checked before use.
- **Schema:** Parquet rows with `text`, `url` and metadata columns. Only `text` and `url` are used: `url` for filtering (C4.2), `text` as training input.
- **Derived data:** filtered documents tokenized with the student's vocabulary and packed into fixed-length sequences, in `data/train/fineweb-edu/`. Recreated from the shards by a script in the repo.
- **Allowed paths:** `data/raw/fineweb-edu/` (downloaded shards, read-only after verification) and `data/train/fineweb-edu/` (derived). Never committed to git.
- **Classification:** Public. Use for training models and choosing their vocabulary only. Never used to report compression results.
- **Prompt rule:** short excerpts may go into AI prompts. Never paste whole shards.

### Wikipedia XML dump 2026-11-01 (training only)

- **Provenance:**
  - **Source:** Wikimedia dump of 2026-11-01, `https://dumps.wikimedia.org/enwiki/20261101/`, multistream articles dump (27.0 GB in 71 part files, each covering a range of page IDs).
  - **Used for training (corpus `wikipedia-tail`):** the two part files with the newest pages, `…multistream27.xml-p81975910p83475909.bz2` and `…multistream27.xml-p83475910p84714711.bz2` (page IDs 81,975,910–84,714,711, 795 MB). enwik's articles are among the oldest pages (lowest IDs), so these parts hold almost none of them; any page whose title matches an enwik8 or enwik9 page is removed as well (C4.2).
  - **Retired (corpus `wikipedia`):** the first 700 MB of the dump, used only to train `student-1B`. It holds the oldest pages, so it overlaps enwik heavily (69% of enwik8's articles, 42% of enwik9's, by title). Results from `student-1B` must say so.
  - **License:** CC BY-SA 4.0 and GFDL. Attribution and share-alike apply to any redistributed derivative.
- **Integrity:** part files are checked against Wikimedia's published size and SHA-1 (`dumpstatus.json`) when downloaded; their SHA-256 (and the prefix's) are recorded in `data/raw/wikipedia/SHA256SUMS` and checked before use.
- **Schema:** raw MediaWiki XML (`<page>`, `<title>`, `<revision>`, `<text>` with wiki markup), the same format as enwik8/enwik9 but a newer schema version. Each `<page>…</page>` is one document.
- **Overlap check:** `scripts/check_wiki_overlap.py` reports title matches and shared 8-word sequences with enwik8/enwik9 for each corpus; the report is kept with the training data.
- **Derived data:** documents tokenized with the student's vocabulary in `data/train/<corpus>/`, recreated by a script in the repo.
- **Allowed paths:** `data/raw/wikipedia/` (downloads, read-only after verification) and `data/train/wikipedia*/` (derived). Never committed to git.
- **Classification:** Public. Use for training models and choosing their vocabulary only. Never used to report compression results.
- **Prompt rule:** short excerpts may go into AI prompts. Never paste large parts.

## Data Contracts
- Data Contract C1:
  - **Applies to:** enwik9 and enwik8
  - **Requirements:**
    1. Verify the size, MD5 and SHA-1 checksums of each file before using. All three must match:
       - enwik9: size is 10^9 bytes, MD5 is `e206c3450ac99950df65bf70ef61a12d` and SHA-1 is `2996e86fb978f93cca8f566cc56998923e7fe581`.
       - enwik8: size is 10^8 bytes, MD5 is `a1fa5ffddb56f4953e226637dabbb36a` and SHA-1 is `57b8363b814821dc9d47aa4d41f58733519076b2`.
    2. Never write to the raw file at data/canonical/enwik9 or data/canonical/enwik8.
    3. data/* must not be committed to git.
    4. enwik9 and enwik8 must never be used for offline model training (pre-training, distillation, vocabulary selection). Test-time fine-tuning during compression is not offline training and is allowed under C4.5.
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
    5. Use splits for testing only, not for tuning or offline model training (test-time fine-tuning as part of compressing a split is allowed, C4.5). Final enwik9 results are reported on the full file only.
    6. Follow the enwik9 prompt rule.

- Data Contract C4:
  - **Applies to:** all data used to train or fit models (weights, vocabularies, any learned statistics): currently FineWeb-Edu and the Wikipedia XML dump 2026-11-01 (tail parts; the prefix is retired).
  - **Requirements:**
    1. Train only on datasets listed in this contract as training data. Never train offline on enwik8, enwik9 or the enwik9 splits, and never use them to choose a model's vocabulary (C1.4). The only exception is test-time fine-tuning (C4.5). enwik8 may be used to evaluate checkpoints (tuning), as the spec allows.
    2. Keep enwik's articles out of training. Web data (FineWeb-Edu): remove documents whose URL is on a Wikipedia domain (`wikipedia.org`). Wikipedia data: use only dump parts beyond enwik's pages, and remove every page whose title matches an enwik8 or enwik9 page. enwik8/enwik9 may be read for this filter and for overlap checks only. Any result from a model trained on overlapping Wikipedia data (the retired prefix) must say so.
    3. For each training run, record the shards used, the filter, the number of documents and tokens, and the tokenizer, so the run can be reproduced.
    4. Trained models and tokenizers are written under `models/`. Training data, derived data and models are never committed to git.
    5. Test-time fine-tuning (TTFT) is allowed on any file being compressed, enwik8, enwik9 and the splits included. TTFT is part of compression, like the online model updates of adaptive compressors, and not offline training:
        - It runs inside `lmc compress` on that file only, starting from a model trained under C4.1–C4.3. Its time counts as compression time.
        - The adapted weights are written only into that file's compressed output, where they count toward the compressed size. They are never saved under `models/`, never reused for another file, and never used as a starting point for further training.
        - Tuning TTFT settings (learning rate, epochs) on enwik8 is tuning and is allowed; enwik9 is not used for tuning (C1).
        - Results must say that TTFT was used and give its settings.
    6. Pretrained third-party models (e.g. Qwen3-0.6B-Base) may be used as coding models and as distillation teachers (SPEC, Models). Their training data is outside this contract and may include Wikipedia text overlapping enwik. Results from a pretrained model, or from a student distilled from one, must name it.

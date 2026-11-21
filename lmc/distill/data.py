"""FineWeb-Edu training data (data contract C4): download, filter, count, tokenize.

Paths: shards in data/raw/fineweb-edu/ (read-only after verification), derived token
files in data/train/fineweb-edu/<vocab>/. Tokens are stored as uint16 (vocabulary
<= 65,535), documents separated by <|endoftext|>.
"""

import datetime
import hashlib
import json
import os
import re
from collections.abc import Iterator
from pathlib import Path
from urllib.parse import urlparse

import numpy as np

REPO = "HuggingFaceFW/fineweb-edu"
REVISION = "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"
SUBSET = "sample/10BT"
N_SHARDS = 14
VAL_EVERY = 200  # every 200th document is held out for validation


def shard_name(i: int) -> str:
    return f"{SUBSET}/{i:03d}_00000.parquet"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def download(n_shards: int, raw_dir: Path) -> list[Path]:
    """Download the first n shards at the pinned revision and record size + SHA-256."""
    from huggingface_hub import hf_hub_download

    raw_dir.mkdir(parents=True, exist_ok=True)
    sums_path = raw_dir / "SHA256SUMS"
    sums = {l.split()[2]: l for l in sums_path.read_text().splitlines()} if sums_path.exists() else {}
    paths = []
    for i in range(n_shards):
        name = shard_name(i)
        path = Path(hf_hub_download(REPO, name, repo_type="dataset", revision=REVISION, local_dir=raw_dir))
        if name not in sums:
            sums[name] = f"{_sha256(path)}  {path.stat().st_size}  {name}  downloaded {datetime.date.today()}"
            os.chmod(path, 0o444)
        paths.append(path)
    sums_path.write_text("\n".join(sums[k] for k in sorted(sums)) + "\n")
    return paths


def verify(raw_dir: Path, n_shards: int) -> list[Path]:
    """Check each shard's size and SHA-256 against SHA256SUMS (data contract: integrity)."""
    sums = {l.split()[2]: l.split() for l in (raw_dir / "SHA256SUMS").read_text().splitlines()}
    paths = []
    for i in range(n_shards):
        name = shard_name(i)
        path = raw_dir / name
        digest, size = sums[name][0], int(sums[name][1])
        if not path.is_file() or path.stat().st_size != size or _sha256(path) != digest:
            raise RuntimeError(f"{path} failed verification against SHA256SUMS")
        paths.append(path)
    return paths


def is_wikipedia(url: str) -> bool:
    host = urlparse(url or "").netloc.lower().split(":")[0]
    return host == "wikipedia.org" or host.endswith(".wikipedia.org")


def iter_documents(paths: list[Path], stats: dict, batch_rows: int = 2048) -> Iterator[list[str]]:
    """Batches of document texts with Wikipedia pages removed (C4.2). Updates `stats`."""
    import pyarrow.parquet as pq

    for path in paths:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=batch_rows, columns=["text", "url"]):
            texts, urls = batch.column("text").to_pylist(), batch.column("url").to_pylist()
            keep = [t for t, u in zip(texts, urls) if not is_wikipedia(u)]
            stats["documents_read"] = stats.get("documents_read", 0) + len(texts)
            stats["documents_wikipedia_removed"] = stats.get("documents_wikipedia_removed", 0) + len(texts) - len(keep)
            yield keep


def count_tokens(backend_tokenizer, batches: Iterator[list[str]], vocab_size: int, max_tokens: int) -> np.ndarray:
    counts = np.zeros(vocab_size, dtype=np.int64)
    seen = 0
    for texts in batches:
        for enc in backend_tokenizer.encode_batch(texts, add_special_tokens=False):
            ids = np.asarray(enc.ids, dtype=np.int64)
            counts += np.bincount(ids, minlength=vocab_size)[:vocab_size]
            seen += len(ids)
        if seen >= max_tokens:
            break
    return counts


def tokenize_to_files(backend_tokenizer, batches: Iterator[list[str]], eot_id: int, out_dir: Path,
                      max_tokens: int | None, stats: dict) -> None:
    """Write train.bin / val.bin (uint16 token streams, <|endoftext|> after each document)."""
    if eot_id > np.iinfo(np.uint16).max:
        raise ValueError("vocabulary too large for uint16 token files")
    out_dir.mkdir(parents=True, exist_ok=True)
    files = {"train": (out_dir / "train.bin").open("wb"), "val": (out_dir / "val.bin").open("wb")}
    n = {"train": 0, "val": 0}
    doc = 0
    try:
        for texts in batches:
            for enc in backend_tokenizer.encode_batch(texts, add_special_tokens=False):
                split = "val" if doc % VAL_EVERY == VAL_EVERY - 1 else "train"
                arr = np.asarray(enc.ids + [eot_id], dtype=np.uint16)
                files[split].write(arr.tobytes())
                n[split] += len(arr)
                doc += 1
            if max_tokens is not None and n["train"] >= max_tokens:
                break
    finally:
        for f in files.values():
            f.close()
    stats.update({"documents_tokenized": doc, "train_tokens": n["train"], "val_tokens": n["val"]})


# ---------------- Wikipedia XML dump (prefix of the multistream file) ----------------

WIKI_DUMP = "20261101"
WIKI_FILE = f"enwiki-{WIKI_DUMP}-pages-articles-multistream.xml.bz2"
WIKI_URL = f"https://dumps.wikimedia.org/enwiki/{WIKI_DUMP}/{WIKI_FILE}"
PAGE_END = b"</page>\n"


def wiki_prefix_path(raw_dir: Path, n_bytes: int) -> Path:
    return raw_dir / f"{WIKI_FILE}.prefix-{n_bytes}"


def download_wiki(n_bytes: int, raw_dir: Path) -> Path:
    """Download the first n_bytes of the dump (HTTP range) and record size + SHA-256."""
    import urllib.request

    raw_dir.mkdir(parents=True, exist_ok=True)
    path = wiki_prefix_path(raw_dir, n_bytes)
    if not path.exists():
        part = path.with_suffix(path.suffix + ".part")
        req = urllib.request.Request(WIKI_URL, headers={"Range": f"bytes=0-{n_bytes - 1}", "User-Agent": "lmcomprs/0.1"})
        with urllib.request.urlopen(req) as r, part.open("wb") as f:
            if r.status != 206:
                raise RuntimeError(f"server ignored the range request (HTTP {r.status})")
            total = r.headers.get("Content-Range", "").rsplit("/", 1)[-1]
            for chunk in iter(lambda: r.read(1 << 22), b""):
                f.write(chunk)
        if part.stat().st_size != n_bytes:
            raise RuntimeError(f"short download: {part.stat().st_size} of {n_bytes} bytes")
        part.rename(path)
        os.chmod(path, 0o444)
        with (raw_dir / "SHA256SUMS").open("a") as f:
            f.write(f"{_sha256(path)}  {n_bytes}  {path.name}  bytes 0-{n_bytes - 1} of {total} from {WIKI_URL}"
                    f"  downloaded {datetime.date.today()}\n")
    return path


def verify_wiki(raw_dir: Path, n_bytes: int) -> Path:
    path = wiki_prefix_path(raw_dir, n_bytes)
    sums = {l.split()[2]: l.split() for l in (raw_dir / "SHA256SUMS").read_text().splitlines()}
    digest, size = sums[path.name][0], int(sums[path.name][1])
    if not path.is_file() or path.stat().st_size != size or _sha256(path) != digest:
        raise RuntimeError(f"{path} failed verification against SHA256SUMS")
    return path


def iter_bz2_streams(path: Path, chunk: int = 1 << 22) -> Iterator[bytes]:
    """Decompressed data of each complete bz2 stream in a file of concatenated streams.
    A cut-off final stream (the end of a prefix download) is dropped."""
    import bz2

    with path.open("rb") as f:
        dec, out, pending = bz2.BZ2Decompressor(), [], b""
        while True:
            data = pending or f.read(chunk)
            pending = b""
            if not data:
                return  # whatever is in `out` belongs to an unfinished stream
            out.append(dec.decompress(data))
            if dec.eof:
                yield b"".join(out)
                pending, dec, out = dec.unused_data, bz2.BZ2Decompressor(), []


def iter_wiki_pages(path: Path, stats: dict, batch_pages: int = 512) -> Iterator[list[str]]:
    """Batches of documents, one `<page>…</page>\\n` each, exactly as the bytes appear in
    the dump (the XML header before the first page is part of the first document)."""
    buf, batch = b"", []
    for block in iter_bz2_streams(path):
        buf += block
        *pages, buf = buf.split(PAGE_END)
        for p in pages:
            batch.append((p + PAGE_END).decode("utf-8"))
        stats["wiki_pages"] = stats.get("wiki_pages", 0) + len(pages)
        if len(batch) >= batch_pages:
            yield batch
            batch = []
    if batch:
        yield batch


# ---------------- Wikipedia tail: whole part files beyond enwik's pages ----------------

WIKI_BASE = f"https://dumps.wikimedia.org/enwiki/{WIKI_DUMP}"
WIKI_TAIL_PARTS = [  # the newest pages (highest page IDs); enwik's articles are among the oldest
    f"enwiki-{WIKI_DUMP}-pages-articles-multistream27.xml-p81975910p83475909.bz2",
    f"enwiki-{WIKI_DUMP}-pages-articles-multistream27.xml-p83475910p84714711.bz2",
]
_TITLE = re.compile(r"<title>(.*?)</title>")


def download_wiki_part(name: str, raw_dir: Path) -> Path:
    """Download a whole dump part, check it against Wikimedia's published size and SHA-1,
    and record its SHA-256."""
    import urllib.request

    raw_dir.mkdir(parents=True, exist_ok=True)
    path = raw_dir / name
    if path.exists():
        return path
    ua = {"User-Agent": "lmcomprs/0.1 (research; data contract C4)"}  # Wikimedia rejects requests without one
    with urllib.request.urlopen(urllib.request.Request(f"{WIKI_BASE}/dumpstatus.json", headers=ua)) as r:
        meta = json.load(r)["jobs"]["articlesmultistreamdump"]["files"][name]
    part = path.with_suffix(path.suffix + ".part")
    sha1 = hashlib.sha1()
    req = urllib.request.Request(f"{WIKI_BASE}/{name}", headers=ua)
    with urllib.request.urlopen(req) as r, part.open("wb") as f:
        for chunk in iter(lambda: r.read(1 << 22), b""):
            f.write(chunk)
            sha1.update(chunk)
    if part.stat().st_size != meta["size"] or sha1.hexdigest() != meta["sha1"]:
        part.unlink()
        raise RuntimeError(f"{name} does not match Wikimedia's published size/SHA-1")
    part.rename(path)
    os.chmod(path, 0o444)
    with (raw_dir / "SHA256SUMS").open("a") as f:
        f.write(f"{_sha256(path)}  {meta['size']}  {name}  sha1 {meta['sha1']} (verified against dumpstatus.json)"
                f"  downloaded {datetime.date.today()}\n")
    return path


def verify_wiki_file(raw_dir: Path, name: str) -> Path:
    path = raw_dir / name
    sums = {l.split()[2]: l.split() for l in (raw_dir / "SHA256SUMS").read_text().splitlines()}
    digest, size = sums[name][0], int(sums[name][1])
    if not path.is_file() or path.stat().st_size != size or _sha256(path) != digest:
        raise RuntimeError(f"{path} failed verification against SHA256SUMS")
    return path


def enwik_titles() -> set[str]:
    """Titles of all pages in enwik8 and enwik9, after verifying both (C1.1). Used only to
    keep those articles out of the training data (C4.2), never as training input."""
    from lmc.datasets import CANONICAL, verify_dataset

    titles: set[str] = set()
    for name in ("enwik8", "enwik9"):
        data = (CANONICAL / name).read_bytes()
        verify_dataset(name, data)
        titles.update(t.decode("utf-8", "replace") for t in re.findall(rb"<title>(.*?)</title>", data))
    return titles


def iter_wiki_files(paths: list[Path], stats: dict, exclude_titles: set[str], batch_pages: int = 512) -> Iterator[list[str]]:
    """Pages from complete dump files, minus any page whose title is in `exclude_titles`."""
    batch = []
    for path in paths:
        for pages in iter_wiki_pages(path, stats, batch_pages):
            for p in pages:
                m = _TITLE.search(p)
                if m and m.group(1) in exclude_titles:
                    stats["wiki_pages_excluded_enwik_title"] = stats.get("wiki_pages_excluded_enwik_title", 0) + 1
                    continue
                batch.append(p)
            if len(batch) >= batch_pages:
                yield batch
                batch = []
    if batch:
        yield batch

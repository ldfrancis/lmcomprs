#!/usr/bin/env python
"""Measure how much Wikipedia training text overlaps enwik8/enwik9 (data contract C4.2).

    python scripts/check_wiki_overlap.py --sample-mb 200

For the overlapping prefix (`wikipedia`, used by student-1B) and the tail parts
(`wikipedia-tail`), reports page-title matches and the share of 8-word sequences that also
occur in enwik8 (all of them) and enwik9 (every 10th, to bound memory). enwik is read only
for this check. The tail is checked after the title filter used for training.
"""

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lmc.datasets import CANONICAL, verify_dataset  # noqa: E402
from lmc.distill import data  # noqa: E402

N = 8
WORD = re.compile(rb"\S+")
RAW = ROOT / "data" / "raw" / "wikipedia"


def shingles(text: bytes, stride: int = 1) -> set[int]:
    words = WORD.findall(text)
    return {hash(b" ".join(words[i:i + N])) for i in range(0, len(words) - N + 1, stride)}


def enwik_shingles(name: str, stride: int, chunk: int = 50_000_000) -> set[int]:
    raw = (CANONICAL / name).read_bytes()
    verify_dataset(name, raw)
    out: set[int] = set()
    for i in range(0, len(raw), chunk):
        out |= shingles(raw[max(0, i - 400):i + chunk], stride)  # small overlap so no window is lost at chunk edges
    return out


def sample_text(batches, limit: int) -> tuple[bytes, list[str]]:
    parts, titles, size = [], [], 0
    for batch in batches:
        for page in batch:
            b = page.encode("utf-8")
            parts.append(b)
            m = re.search(r"<title>(.*?)</title>", page)
            if m:
                titles.append(m.group(1))
            size += len(b)
            if size >= limit:
                return b"".join(parts), titles
    return b"".join(parts), titles


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample-mb", type=int, default=200, help="megabytes of each corpus to check")
    ap.add_argument("--prefix-bytes", type=int, default=700_000_000)
    ap.add_argument("--out", default=None, help="write the report as JSON")
    a = ap.parse_args()

    titles = data.enwik_titles()
    e8 = enwik_shingles("enwik8", 1)
    e9 = enwik_shingles("enwik9", 10)
    report = {"n_words": N, "enwik8_shingles": len(e8), "enwik9_shingles_every_10th": len(e9), "corpora": {}}
    corpora = {}
    prefix = RAW / data.wiki_prefix_path(RAW, a.prefix_bytes).name
    if prefix.exists():
        corpora["wikipedia (prefix, student-1B)"] = lambda st: data.iter_wiki_pages(prefix, st)
    corpora["wikipedia-tail (filtered)"] = lambda st: data.iter_wiki_files(
        [data.verify_wiki_file(RAW, n) for n in data.WIKI_TAIL_PARTS], st, exclude_titles=titles)
    for name, make in corpora.items():
        stats: dict = {}
        text, page_titles = sample_text(make(stats), a.sample_mb * 1_000_000)
        s = shingles(text)
        rec = {"sample_bytes": len(text), "pages": len(page_titles),
               "pages_titled_like_enwik": sum(t in titles for t in page_titles),
               "shingles": len(s),
               "share_in_enwik8": round(len(s & e8) / len(s), 5),
               "share_in_enwik9_sample": round(len(s & e9) / len(s), 5), **stats}
        report["corpora"][name] = rec
        print(name, json.dumps(rec), flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

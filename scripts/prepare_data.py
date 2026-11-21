#!/usr/bin/env python
"""Prepare training data and the student vocabulary (data contract C4).

Corpora: FineWeb-Edu (web text, Wikipedia pages removed) and Wikipedia XML from the
2026-11-01 dump (raw XML with wiki markup, like enwik). --wiki-source tail (default) uses
whole dump parts with the newest pages, minus every page titled like an enwik8/enwik9 page,
as corpus `wikipedia-tail`; --wiki-source prefix uses the first --wiki-bytes of the dump,
which overlaps enwik's articles (corpus `wikipedia`, used by student-1B only).

    python scripts/prepare_data.py download --fineweb-shards 2
    python scripts/prepare_data.py vocab    --name vocab-32k-tail --size 32768 --symbol-rule
    python scripts/prepare_data.py tokenize --vocab models/vocab-32k-tail

`vocab` counts teacher-token frequencies on both corpora (the same number of tokens from
each by default), always keeps the ASCII symbol/whitespace tokens with --symbol-rule,
and writes a pruned tokenizer to models/<name>/. `tokenize` writes uint16 token files to
data/train/<corpus>/<vocab name>/ with stats.json (C4.3).
"""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lmc.distill import data  # noqa: E402

RAW = {"fineweb-edu": ROOT / "data" / "raw" / "fineweb-edu", "wikipedia": ROOT / "data" / "raw" / "wikipedia"}
TRAIN = ROOT / "data" / "train"
TEACHER = "Qwen/Qwen3-0.6B-Base"


def corpora(a, stats: dict) -> dict:
    """Iterators of document batches, after verification and filtering."""
    out = {}
    if a.fineweb_shards:
        out["fineweb-edu"] = lambda: data.iter_documents(data.verify(RAW["fineweb-edu"], a.fineweb_shards),
                                                         stats.setdefault("fineweb-edu", {}))
    if a.wiki_source == "prefix":
        out["wikipedia"] = lambda: data.iter_wiki_pages(data.verify_wiki(RAW["wikipedia"], a.wiki_bytes),
                                                        stats.setdefault("wikipedia", {}))
    elif a.wiki_source == "tail":
        titles = data.enwik_titles()
        out["wikipedia-tail"] = lambda: data.iter_wiki_files(
            [data.verify_wiki_file(RAW["wikipedia"], n) for n in data.WIKI_TAIL_PARTS],
            stats.setdefault("wikipedia-tail", {}), exclude_titles=titles)
    return out


def sources(a) -> dict:
    return {"fineweb-edu": {"shards": [data.shard_name(i) for i in range(a.fineweb_shards)], "revision": data.REVISION,
                            "filter": "wikipedia.org URLs removed (C4.2)"},
            "wikipedia": {"url": data.WIKI_URL, "prefix_bytes": a.wiki_bytes, "overlaps_enwik": True},
            "wikipedia-tail": {"files": data.WIKI_TAIL_PARTS, "base_url": data.WIKI_BASE,
                               "filter": "pages titled like any enwik8/enwik9 page removed (C4.2)"}}


def cmd_download(a) -> None:
    for p in data.download(a.fineweb_shards, RAW["fineweb-edu"]):
        print(f"{p.relative_to(ROOT)}  {p.stat().st_size / 1e9:.2f} GB", flush=True)
    data.verify(RAW["fineweb-edu"], a.fineweb_shards)
    if a.wiki_source == "prefix":
        p = data.download_wiki(a.wiki_bytes, RAW["wikipedia"])
        data.verify_wiki(RAW["wikipedia"], a.wiki_bytes)
        print(f"{p.relative_to(ROOT)}  {p.stat().st_size / 1e9:.2f} GB", flush=True)
    elif a.wiki_source == "tail":
        for n in data.WIKI_TAIL_PARTS:
            p = data.download_wiki_part(n, RAW["wikipedia"])
            data.verify_wiki_file(RAW["wikipedia"], n)
            print(f"{p.relative_to(ROOT)}  {p.stat().st_size / 1e9:.2f} GB", flush=True)
    print("downloads verified against SHA256SUMS")


def cmd_vocab(a) -> None:
    import numpy as np
    from transformers import AutoTokenizer

    from lmc.distill.vocab import ascii_symbol_tokens, build_pruned_spec, save_tokenizer, select_tokens
    from lmc.tokenizer import ByteBPETokenizer

    hf = AutoTokenizer.from_pretrained(a.teacher)
    tok = ByteBPETokenizer(hf)
    stats: dict = {}
    t = time.time()
    counts = np.zeros(tok.vocab_size, dtype=np.int64)
    per_corpus = {}
    for name, it in corpora(a, stats).items():
        c = data.count_tokens(tok._tok, it(), tok.vocab_size, a.count_tokens)
        per_corpus[name] = int(c.sum())
        counts += c
    spec = json.loads(hf.backend_tokenizer.to_str())
    always = ascii_symbol_tokens(spec) if a.symbol_rule else []
    kept = select_tokens(spec, counts, a.size, always_keep=always)
    out = ROOT / "models" / a.name
    save_tokenizer(build_pruned_spec(spec, kept), kept, hf.convert_tokens_to_ids("<|endoftext|>"), out)
    meta = {"teacher": a.teacher, "size": len(kept), "counted_tokens": per_corpus,
            "teacher_token_coverage": round(float(counts[kept].sum() / counts.sum()), 6),
            "symbol_rule": a.symbol_rule, "always_kept": len(always), "sources": sources(a), **stats}
    (out / "vocab_meta.json").write_text(json.dumps(meta, indent=2))
    np.save(out / "teacher_counts.npy", counts)
    print(json.dumps(meta, indent=2), f"\n{time.time() - t:.0f}s -> {out.relative_to(ROOT)}")


def cmd_tokenize(a) -> None:
    from transformers import AutoTokenizer

    from lmc.tokenizer import ByteBPETokenizer

    vocab_dir = Path(a.vocab)
    tok = ByteBPETokenizer(AutoTokenizer.from_pretrained(vocab_dir))
    all_stats: dict = {}
    for name, it in corpora(a, all_stats).items():
        batches = it()
        stats = all_stats[name]
        out = TRAIN / name / vocab_dir.name
        t = time.time()
        data.tokenize_to_files(tok._tok, batches, tok.vocab_size, out, a.max_tokens, stats)
        stats.update({"corpus": name, "tokenizer": str(vocab_dir), "vocab_size": tok.vocab_size, "eot_id": tok.vocab_size,
                      "source": sources(a)[name], "val_every": data.VAL_EVERY, "seconds": round(time.time() - t)})
        (out / "stats.json").write_text(json.dumps(stats, indent=2))
        print(json.dumps(stats, indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("download", "vocab", "tokenize"):
        p = sub.add_parser(name)
        p.add_argument("--fineweb-shards", type=int, default=2)
        p.add_argument("--wiki-source", choices=("tail", "prefix", "none"), default="tail")
        p.add_argument("--wiki-bytes", type=int, default=700_000_000, help="prefix size (--wiki-source prefix)")
        if name == "vocab":
            p.add_argument("--name", required=True)
            p.add_argument("--size", type=int, default=32768)
            p.add_argument("--count-tokens", type=int, default=150_000_000, help="tokens counted per corpus")
            p.add_argument("--symbol-rule", action="store_true", help="always keep ASCII symbol/whitespace tokens")
            p.add_argument("--teacher", default=TEACHER)
        if name == "tokenize":
            p.add_argument("--vocab", required=True)
            p.add_argument("--max-tokens", type=int, default=None)
    a = ap.parse_args()
    {"download": cmd_download, "vocab": cmd_vocab, "tokenize": cmd_tokenize}[a.cmd](a)


if __name__ == "__main__":
    main()

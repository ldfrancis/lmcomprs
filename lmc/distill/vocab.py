"""Vocabulary pruning for a byte-level BPE tokenizer.

Keeps the most frequent tokens (counted on training data), plus every token they
are merged from, recursively, plus all 256 single-byte tokens. A merge survives only
if its two parts and its result all survive. Any byte string can still be tokenized
and decoded exactly, because every byte has a token of its own.
"""

import json
from pathlib import Path

import numpy as np

from lmc.tokenizer import bytes_to_unicode

END_OF_TEXT = "<|endoftext|>"


def _merge_pairs(model: dict) -> list[tuple[str, str]]:
    return [tuple(m) if isinstance(m, list) else tuple(m.split(" ", 1)) for m in model["merges"]]


def ascii_symbol_tokens(spec: dict) -> list[int]:
    """Teacher ids of multi-byte tokens made only of ASCII punctuation and whitespace
    (markup like `[[`, `]]`, `==`, `'''`, `&quot` pieces, runs of spaces). A fixed rule that
    does not look at any data."""
    decode = {c: b for b, c in bytes_to_unicode().items()}
    out = []
    for token, i in spec["model"]["vocab"].items():
        raw = bytes(decode[c] for c in token)
        if len(raw) > 1 and all(b < 128 and not chr(b).isalnum() for b in raw):
            out.append(i)
    return sorted(out)


def select_tokens(spec: dict, counts: np.ndarray, size: int, always_keep: list[int] = ()) -> list[int]:
    """Teacher ids to keep (sorted): all single bytes, then `always_keep`, then the most
    frequent tokens, each with the tokens it is built from, until `size` tokens are kept."""
    model = spec["model"]
    vocab: dict[str, int] = model["vocab"]
    id_to_token = {i: t for t, i in vocab.items()}
    parent: dict[str, tuple[str, str]] = {}
    for a, b in _merge_pairs(model):
        parent.setdefault(a + b, (a, b))  # the first (highest-priority) merge that builds the token

    kept: set[int] = {vocab[c] for c in bytes_to_unicode().values()}
    if size < len(kept):
        raise ValueError(f"size must be at least {len(kept)} (the single-byte tokens)")

    def closure(token: str) -> list[int]:
        out, stack = [], [token]
        while stack:
            t = stack.pop()
            i = vocab[t]
            if i in kept or i in out:
                continue
            out.append(i)
            if t in parent:
                stack.extend(parent[t])
        return out

    for i in always_keep:
        needed = closure(id_to_token[int(i)])
        if len(kept) + len(needed) > size:
            raise ValueError(f"size {size} is too small for the always-kept tokens")
        kept.update(needed)
    for i in np.argsort(-counts[: len(vocab)], kind="stable"):
        if counts[i] == 0 or len(kept) >= size:
            break
        needed = closure(id_to_token[int(i)])
        if len(kept) + len(needed) <= size:
            kept.update(needed)
    return sorted(kept)


def build_pruned_spec(spec: dict, kept_ids: list[int]) -> dict:
    """Tokenizer spec with only `kept_ids` (renumbered 0..n-1 in teacher order) and
    <|endoftext|> as the only added token, with id n."""
    spec = json.loads(json.dumps(spec))
    model = spec["model"]
    old = {i: t for t, i in model["vocab"].items()}
    tokens = [old[i] for i in kept_ids]
    keep = set(tokens)
    model["vocab"] = {t: n for n, t in enumerate(tokens)}
    model["merges"] = [[a, b] for a, b in _merge_pairs(model) if a in keep and b in keep and a + b in keep]
    eot = next(a for a in spec["added_tokens"] if a["content"] == END_OF_TEXT)
    spec["added_tokens"] = [dict(eot, id=len(tokens))]
    return spec


def save_tokenizer(spec: dict, kept_ids: list[int], teacher_eot_id: int, out_dir: Path) -> None:
    """Write a Hugging Face tokenizer directory plus the student->teacher id map."""
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "tokenizer.json").write_text(json.dumps(spec, ensure_ascii=False))
    (out_dir / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "PreTrainedTokenizerFast", "eos_token": END_OF_TEXT, "pad_token": END_OF_TEXT,
        "bos_token": None, "model_max_length": 1 << 20, "clean_up_tokenization_spaces": False,
    }, indent=2))
    # student id -> teacher id; the last entry is <|endoftext|>
    np.save(out_dir / "teacher_ids.npy", np.array(list(kept_ids) + [teacher_eot_id], dtype=np.int64))

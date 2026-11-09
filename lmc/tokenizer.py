"""Lossless bytes <-> symbol-id tokenizers.

ByteBPETokenizer wraps a Hugging Face byte-level BPE tokenizer (Qwen, GPT-2,
SmolLM, Pythia, ...) and strips everything that breaks byte-exact round trips:
the Unicode normalizer, added/special tokens and the decoder's whitespace
cleanup. Token ids are mapped back to bytes through the byte-level table.
"""

import hashlib
import json

import numpy as np

NEWLINE_CHUNK_CHARS = 1 << 20  # encode long texts in ~1M-char pieces split at newlines
ENCODE_BATCH = 64              # pieces tokenized in parallel per call
DECODE_BLOCK = 1 << 20


def bytes_to_unicode() -> dict[int, str]:
    """GPT-2's byte -> printable-character table used by byte-level BPE vocabularies."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAC + 1)) + list(range(0xAE, 0xFF + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


class ByteTokenizer:
    """Identity tokenizer: one symbol per byte."""

    vocab_size = 256
    fingerprint = hashlib.sha256(b"lmc-byte-tokenizer/v1").digest()

    def encode(self, data: bytes) -> np.ndarray:
        return np.frombuffer(data, dtype=np.uint8).astype(np.int32)

    def decode(self, ids) -> bytes:
        return np.asarray(ids, dtype=np.uint8).tobytes()


class ByteBPETokenizer:
    def __init__(self, hf_tokenizer) -> None:
        spec = json.loads(hf_tokenizer.backend_tokenizer.to_str())
        model = spec["model"]
        if model.get("type") != "BPE" or model.get("byte_fallback"):
            raise ValueError("only byte-level BPE tokenizers are supported")
        spec["normalizer"] = None       # NFC would change the input bytes
        spec["added_tokens"] = []       # code '<|endoftext|>' etc. as plain text
        spec["post_processor"] = None
        spec["truncation"] = None
        spec["padding"] = None

        vocab: dict[str, int] = model["vocab"]
        if sorted(vocab.values()) != list(range(len(vocab))):
            raise ValueError("BPE vocabulary ids are not contiguous")
        self.vocab_size = len(vocab)

        byte_decoder = {c: b for b, c in bytes_to_unicode().items()}
        self._id_to_bytes: list[bytes] = [b""] * self.vocab_size
        for token, i in vocab.items():
            self._id_to_bytes[i] = bytes(byte_decoder[c] for c in token)

        from tokenizers import Tokenizer

        canonical = json.dumps(spec, sort_keys=True, ensure_ascii=False)
        self._tok = Tokenizer.from_str(canonical)
        self.fingerprint = hashlib.sha256(canonical.encode("utf-8")).digest()

    def encode(self, data: bytes) -> np.ndarray:
        """Token ids as int32. Raises UnicodeDecodeError for non-UTF-8 input (caller falls
        back to stored mode). Splitting at newlines keeps the result deterministic."""
        text = data.decode("utf-8")
        pieces: list[str] = []
        start = 0
        while start < len(text):
            end = text.find("\n", start + NEWLINE_CHUNK_CHARS)
            end = len(text) if end == -1 else end + 1
            pieces.append(text[start:end])
            start = end
        parts = [np.zeros(0, dtype=np.int32)]
        for i in range(0, len(pieces), ENCODE_BATCH):
            for enc in self._tok.encode_batch(pieces[i:i + ENCODE_BATCH], add_special_tokens=False):
                parts.append(np.asarray(enc.ids, dtype=np.int32))
        return np.concatenate(parts)

    def decode(self, ids) -> bytes:
        table = self._id_to_bytes
        ids = np.asarray(ids)
        return b"".join(b"".join(table[i] for i in ids[a:a + DECODE_BLOCK].tolist())
                        for a in range(0, len(ids), DECODE_BLOCK))

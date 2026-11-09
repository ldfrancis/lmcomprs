"""Predictor interface shared by all models."""

from typing import Protocol

import numpy as np


class Tokenizer(Protocol):
    vocab_size: int
    fingerprint: bytes

    def encode(self, data: bytes) -> np.ndarray: ...   # int32 symbol ids
    def decode(self, ids) -> bytes: ...


class Predictor(Protocol):
    """Batched next-symbol model over K independent streams advancing in lockstep.

    The encoder and decoder drive it with identical calls: start(K), then per step
    intervals(symbols) (encoder) or lookup(targets) (decoder), then advance(symbols).
    Each step's quantised frequency table (total 2^total_bits, every symbol >= 1)
    must be a pure function of the symbols fed so far, bit-identical in both.
    """

    spec: str                 # e.g. "order0" or "hf:Qwen/Qwen3-0.6B-Base"
    tokenizer: Tokenizer
    fingerprint: bytes        # changes whenever predictions could change
    total_bits: int
    ctx_window: int
    threads: int
    device: str               # "cpu", "cuda" or "mps"
    dtype: str                # "float32", "bfloat16" or "float16"

    def start(self, n_streams: int) -> None: ...

    def intervals(self, symbols: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Encoder: (cum_lo, cum_hi, model probability) of symbols[k] in stream k."""
        ...

    def lookup(self, targets: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Decoder: (symbol, cum_lo, cum_hi) with cum_lo <= targets[k] < cum_hi in stream k."""
        ...

    def advance(self, symbols: np.ndarray) -> None: ...

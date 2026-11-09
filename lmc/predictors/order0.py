"""Adaptive order-0 byte model: fast and LM-free, for testing the pipeline."""

import hashlib

import numpy as np

from lmc.freqs import DEFAULT_TOTAL_BITS, find_symbol, quantize
from lmc.tokenizer import ByteTokenizer

INCREMENT = 32
LIMIT = 1 << 16


class Order0Predictor:
    spec = "order0"
    ctx_window = 0
    threads = 0
    device = "cpu"
    dtype = "float32"

    def __init__(self, total_bits: int = DEFAULT_TOTAL_BITS) -> None:
        self.tokenizer = ByteTokenizer()
        self.total_bits = total_bits
        self.fingerprint = hashlib.sha256(f"lmc-order0/v2/{total_bits}".encode()).digest()

    def start(self, n_streams: int) -> None:
        self.counts = np.ones((n_streams, 256), dtype=np.int64)
        self._cums = None

    def _tables(self) -> list[np.ndarray]:
        if self._cums is None:
            self._cums = [quantize(c / float(c.sum()), self.total_bits) for c in self.counts]
        return self._cums

    def intervals(self, symbols):
        cums = self._tables()
        lo = np.array([c[s] for c, s in zip(cums, symbols)], dtype=np.int64)
        hi = np.array([c[s + 1] for c, s in zip(cums, symbols)], dtype=np.int64)
        p = np.array([self.counts[k, s] / self.counts[k].sum() for k, s in enumerate(symbols)])
        return lo, hi, p

    def lookup(self, targets):
        cums = self._tables()
        sym = np.array([find_symbol(c, int(t)) for c, t in zip(cums, targets)], dtype=np.int64)
        lo = np.array([c[s] for c, s in zip(cums, sym)], dtype=np.int64)
        hi = np.array([c[s + 1] for c, s in zip(cums, sym)], dtype=np.int64)
        return sym, lo, hi

    def advance(self, symbols) -> None:
        for k, s in enumerate(symbols):
            row = self.counts[k]
            row[s] += INCREMENT
            if row.sum() > LIMIT:
                self.counts[k] = (row + 1) // 2
        self._cums = None

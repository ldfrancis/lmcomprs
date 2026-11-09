"""Float probabilities -> integer frequencies for the range coder.

This is the boundary between floating point (model) and exact integer maths
(coder). Encoder and decoder must call it with bit-identical inputs.
"""

import numpy as np

DEFAULT_TOTAL_BITS = 28  # 152k tokens x min frequency 1 reserves only ~0.06% of the range


def quantize(probs: np.ndarray, total_bits: int = DEFAULT_TOTAL_BITS) -> np.ndarray:
    """Return the cumulative frequency table cum[0..V], with cum[V] == 2^total_bits.

    Every symbol gets a frequency of at least 1, so every symbol stays codable.
    """
    v = len(probs)
    total = 1 << total_bits
    budget = total - v
    if budget <= 0:
        raise ValueError(f"alphabet of {v} symbols needs more than {total_bits} frequency bits")

    p = np.asarray(probs, dtype=np.float64)
    p = np.where(np.isfinite(p) & (p > 0), p, 0.0)
    s = p.sum()
    if not s > 0:
        p = np.ones(v, dtype=np.float64)
        s = float(v)

    f = np.floor(p * (budget / s)).astype(np.int64)
    np.clip(f, 0, budget, out=f)
    # Rounding leaves a small surplus or deficit; give it to the most likely symbol.
    top = int(np.argmax(f))
    f[top] += budget - int(f.sum())
    if f[top] < 0:
        raise AssertionError("frequency quantisation failed")
    f += 1

    cum = np.zeros(v + 1, dtype=np.int64)
    np.cumsum(f, out=cum[1:])
    return cum


def find_symbol(cum: np.ndarray, target: int) -> int:
    """Index s with cum[s] <= target < cum[s+1]."""
    return int(np.searchsorted(cum, target, side="right")) - 1

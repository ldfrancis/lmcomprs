"""Range coder and frequency quantisation (building blocks of R1 and R5)."""

import math

import numpy as np
import pytest

from lmc.coder import MAX_TOTAL_BITS, RangeDecoder, RangeEncoder
from lmc.freqs import find_symbol, quantize


def _roundtrip(tables, symbols, total):
    enc = RangeEncoder()
    bits = 0.0
    for cum, s in zip(tables, symbols):
        f = int(cum[s + 1] - cum[s])
        enc.encode(int(cum[s]), f, total)
        bits += math.log2(total / f)
    out = enc.finish()
    dec = RangeDecoder(out)
    got = []
    for cum in tables:
        s = find_symbol(cum, dec.decode_target(total))
        dec.decode_update(int(cum[s]), int(cum[s + 1] - cum[s]), total)
        got.append(s)
    return got, out, bits


@pytest.mark.parametrize("total_bits", [9, 16, 24, 28, 32])
@pytest.mark.parametrize("alphabet", [2, 3, 256, 1000])
def test_coder_roundtrip_random_tables(total_bits, alphabet):
    rng = np.random.default_rng(total_bits * 1000 + alphabet)
    v = min(alphabet, (1 << total_bits) - 1)
    tables = [quantize(np.ones(v), total_bits), quantize(rng.random(v) ** 8, total_bits),
              quantize(np.r_[1.0, np.full(v - 1, 1e-12)], total_bits)]
    pick = rng.integers(len(tables), size=400)
    syms = [int(rng.integers(v)) if rng.random() < 0.5 else int(np.argmax(np.diff(tables[k]))) for k in pick]
    got, out, bits = _roundtrip([tables[k] for k in pick], syms, 1 << total_bits)
    assert got == syms
    assert len(out) <= bits / 8 + 10, "coder output should be within a few bytes of the ideal size"


def test_coder_empty_stream():
    out = RangeEncoder().finish()
    assert isinstance(out, bytes) and len(out) <= 10


def test_coder_rare_symbols_after_certain_ones():
    """Symbols with the minimum frequency (1 / 2^28) must still decode exactly."""
    total_bits = 28
    cum = quantize(np.r_[1.0, np.zeros(151_642)], total_bits)  # one near-certain token, 151,642 rare ones
    syms = [0] * 50 + [151_642, 1, 75_000] + [0] * 50
    got, _, _ = _roundtrip([cum] * len(syms), syms, 1 << total_bits)
    assert got == syms


@pytest.mark.parametrize("cum,freq,total", [(0, 0, 16), (10, 7, 16), (0, 1, 0), (0, 1, 1 << (MAX_TOTAL_BITS + 1))])
def test_coder_rejects_invalid_intervals(cum, freq, total):
    with pytest.raises(ValueError):
        RangeEncoder().encode(cum, freq, total)


def test_decoder_never_raises_on_garbage():
    rng = np.random.default_rng(0)
    cum = quantize(np.ones(256), 16)
    dec = RangeDecoder(rng.bytes(50))
    for _ in range(2000):  # reads far past the end of the input: must stay bounded and in range
        s = find_symbol(cum, dec.decode_target(1 << 16))
        assert 0 <= s < 256
        dec.decode_update(int(cum[s]), int(cum[s + 1] - cum[s]), 1 << 16)


@pytest.mark.parametrize("probs", [
    np.ones(151_643),
    np.random.default_rng(1).random(151_643) ** 20,
    np.r_[1.0, np.zeros(151_642)],
    np.full(1000, np.nan),
    np.full(1000, -1.0),
    np.r_[np.inf, np.ones(99)],
])
def test_quantize_invariants(probs):
    cum = quantize(probs, 28)
    f = np.diff(cum)
    assert cum[0] == 0 and cum[-1] == 1 << 28
    assert f.min() >= 1, "every symbol must stay codable"
    assert len(f) == len(probs)


def test_quantize_is_deterministic():
    p = np.random.default_rng(2).random(5000)
    assert np.array_equal(quantize(p, 24), quantize(p.copy(), 24))


def test_quantize_rejects_too_few_bits():
    with pytest.raises(ValueError):
        quantize(np.ones(70_000), 16)


def test_find_symbol_boundaries():
    cum = np.array([0, 3, 4, 10])
    assert [find_symbol(cum, t) for t in range(10)] == [0, 0, 0, 1, 2, 2, 2, 2, 2, 2]

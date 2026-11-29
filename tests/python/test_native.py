"""C++ range coder (csrc/, loaded by lmc.native): byte-identical to the Python coder, so
files decode with either one (R1, R5). Builds the library with CMake if it is missing."""

import shutil
import subprocess

import numpy as np
import pytest

from conftest import ROOT, TEXT_CASES
from lmc import codec, native
from lmc.freqs import find_symbol, quantize
from lmc.predictors import build_predictor


@pytest.fixture(scope="module", autouse=True)
def native_lib():
    import os

    if os.environ.get("LMC_NATIVE") == "0":
        pytest.skip("native coder disabled by LMC_NATIVE=0")
    if not native.native_available():
        if shutil.which("cmake") is None:
            pytest.skip(f"native coder not built and cmake missing: {native.native_status()}")
        for cmd in (["cmake", "-S", "csrc", "-B", "build/c"], ["cmake", "--build", "build/c", "--target", "lmccoder"]):
            subprocess.run(cmd, cwd=ROOT, check=True, capture_output=True)
        native._load_error = ""
    assert native.native_available(), native.native_status()


def _steps(seed: int, k: int, n_steps: int, total_bits: int, alphabet: int):
    """Per step: (cum_lo, cum_hi, symbols, tables, active) for K streams; the last step has fewer active."""
    rng = np.random.default_rng(seed)
    v = min(alphabet, (1 << total_bits) - 1)
    tables = [quantize(np.ones(v), total_bits), quantize(rng.random(v) ** 8, total_bits),
              quantize(np.r_[1.0, np.full(v - 1, 1e-12)], total_bits)]
    out = []
    for t in range(n_steps):
        active = k if t < n_steps - 1 else max(1, k // 3)
        tab = [tables[i] for i in rng.integers(len(tables), size=k)]
        sym = rng.integers(v, size=k)
        lo = np.array([c[s] for c, s in zip(tab, sym)], dtype=np.int64)
        hi = np.array([c[s + 1] for c, s in zip(tab, sym)], dtype=np.int64)
        out.append((lo, hi, sym, tab, active))
    return out


def _encode(steps, k, total, use_native):
    enc = native.encoders(k, use_native)
    for lo, hi, _, _, active in steps:
        enc.step(lo, hi, active, total)
    return enc.finish()


def _decode(streams, steps, total, use_native):
    dec = native.decoders(streams, use_native)
    got = []
    for _, _, _, tab, active in steps:
        t = dec.targets(active, total).copy()
        sym = np.array([find_symbol(tab[j], int(t[j])) for j in range(active)], dtype=np.int64)
        lo = np.array([tab[j][s] for j, s in enumerate(sym)], dtype=np.int64)
        hi = np.array([tab[j][s + 1] for j, s in enumerate(sym)], dtype=np.int64)
        dec.update(lo, hi, active)
        got.append(sym)
    return got


@pytest.mark.parametrize("total_bits", [9, 16, 28, 32])
@pytest.mark.parametrize("k", [1, 7, 64])
def test_native_matches_python_bytes_and_decodes_across(total_bits, k):
    steps = _steps(total_bits * 100 + k, k, 60, total_bits, 1000)
    total = 1 << total_bits
    py = _encode(steps, k, total, False)
    cc = _encode(steps, k, total, True)
    assert cc == py, "C++ and Python coders must write identical bytes"
    want = [s[2][: s[4]].tolist() for s in steps]
    for streams, use_native in ((py, True), (cc, False), (cc, True)):
        assert [g.tolist() for g in _decode(streams, steps, total, use_native)] == want


def test_native_empty_streams_match():
    assert native.encoders(3, True).finish() == native.encoders(3, False).finish()


@pytest.mark.parametrize("use_native", [True, False])
@pytest.mark.parametrize("lo,hi,total", [(0, 0, 16), (10, 17, 16), (0, 1, 0), (0, 1, 1 << 33), (5, 3, 16)])
def test_invalid_intervals_rejected(use_native, lo, hi, total):
    enc = native.encoders(2, use_native)
    with pytest.raises(ValueError):
        enc.step(np.array([0, lo]), np.array([1, hi]), 2, total)


@pytest.mark.parametrize("use_native", [True, False])
def test_zero_frequency_update_rejected_instead_of_hanging(use_native):
    dec = native.decoders([b"\x12" * 20], use_native)
    dec.targets(1, 1 << 16)
    with pytest.raises(ValueError):
        dec.update(np.array([5]), np.array([5]), 1)


def test_native_decoder_bounded_on_garbage():
    rng = np.random.default_rng(0)
    cum = quantize(np.ones(256), 16)
    dec = native.decoders([rng.bytes(50), b""], True)
    for _ in range(3000):
        t = dec.targets(2, 1 << 16)
        s = [find_symbol(cum, int(x)) for x in t]
        assert all(0 <= x < 256 for x in s)
        dec.update(np.array([cum[x] for x in s]), np.array([cum[x + 1] for x in s]), 2)


@pytest.mark.parametrize("name", ["ascii", "3-byte utf8", "wiki markup", "long run"])
@pytest.mark.parametrize("streams", [1, 5])
def test_codec_files_identical_with_either_coder(name, streams):
    data = TEXT_CASES[name]
    factory = lambda: build_predictor("order0")  # noqa: E731
    a, _ = codec.compress(data, factory, n_streams=streams, native_coder=True)
    b, _ = codec.compress(data, factory, n_streams=streams, native_coder=False)
    assert a == b
    assert codec.decompress(a, native_coder=False) == data
    assert codec.decompress(b, native_coder=True) == data

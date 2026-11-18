"""R1 lossless, R2 text input, R3 no preprocessing, R5 determinism (order-0 model: fast, no LM)."""

import hashlib
import os

import numpy as np
import pytest

from conftest import TEXT_CASES
from lmc import codec, container
from lmc.predictors.order0 import Order0Predictor

STREAMS = [1, 2, 3, 7, 64, 0]  # 0 = auto


@pytest.mark.parametrize("name", TEXT_CASES)
@pytest.mark.parametrize("streams", STREAMS)
def test_roundtrip_text_cases(name, streams):
    data = TEXT_CASES[name]
    blob, stats = codec.compress(data, Order0Predictor, n_streams=streams)
    assert codec.decompress(blob, Order0Predictor()) == data
    assert stats.original_len == len(data)


@pytest.mark.parametrize("name", TEXT_CASES)
def test_compression_is_deterministic(name):
    data = TEXT_CASES[name]
    a, _ = codec.compress(data, Order0Predictor, n_streams=3)
    b, _ = codec.compress(data, Order0Predictor, n_streams=3)
    assert a == b


def test_empty_input_is_stored_without_building_a_model():
    def factory():
        raise AssertionError("the model must not be loaded for empty input")
    blob, stats = codec.compress(b"", factory)
    assert stats.mode == container.MODE_STORED
    assert codec.decompress(blob) == b""


def test_one_byte_files_all_values():
    for b in range(256):
        data = bytes([b])
        assert codec.decompress(codec.compress(data, Order0Predictor)[0], Order0Predictor()) == data


def test_more_streams_than_symbols():
    data = b"abc"
    blob, stats = codec.compress(data, Order0Predictor, n_streams=50)
    assert stats.n_streams == 3
    assert codec.decompress(blob, Order0Predictor()) == data


@pytest.mark.parametrize("n,k", [(1, 1), (10, 3), (100, 7), (5, 5), (1000, 64)])
def test_stream_layout_covers_every_symbol_once(n, k):
    offsets, base, extra = codec._layout(n, k)
    sizes = [base + (1 if j < extra else 0) for j in range(k)]
    covered = np.concatenate([np.arange(o, o + s) for o, s in zip(offsets, sizes)])
    assert np.array_equal(covered, np.arange(n))


def test_auto_streams_bounds():
    assert codec.auto_streams(1) == 1
    assert codec.auto_streams(codec.MIN_AUTO_CHUNK * 3) == 3
    assert codec.auto_streams(10**9) == codec.MAX_AUTO_STREAMS


def test_incompressible_input_falls_back_to_stored():
    data = os.urandom(4000)
    blob, stats = codec.compress(data, Order0Predictor)
    assert stats.mode == container.MODE_STORED
    assert len(blob) - len(data) < 200, "stored mode should only add the header"
    assert codec.decompress(blob) == data


def test_non_utf8_input_still_roundtrips():
    """R2 leaves non-UTF-8 behaviour unspecified; ours is lossless (stored or coded)."""
    data = b"\xff\xfe\x00 invalid \xc0\xaf utf-8 \x80" * 50
    blob, _ = codec.compress(data, Order0Predictor)
    assert codec.decompress(blob, Order0Predictor()) == data


def test_enwik8_sample_roundtrip_and_compresses(enwik8_sample):
    data = enwik8_sample[:60_000]
    blob, stats = codec.compress(data, Order0Predictor, n_streams=4)
    assert codec.decompress(blob, Order0Predictor()) == data
    assert stats.mode == container.MODE_MODEL
    assert len(blob) < 0.7 * len(data), "order-0 should reach about 5 bits/byte on enwik8"


def test_header_records_original_hash():
    data = TEXT_CASES["ascii"]
    h, _ = container.unpack(codec.compress(data, Order0Predictor)[0])
    assert h.original_sha256 == hashlib.sha256(data).digest()
    assert h.original_len == len(data)

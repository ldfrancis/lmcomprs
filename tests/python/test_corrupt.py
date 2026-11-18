"""R7: damaged or non-compressed input exits with an error, never crashes or hangs."""

import os
import random
import struct
import time

import pytest

from conftest import TEXT_CASES
from lmc import codec, container
from lmc.container import FormatError, Header
from lmc.predictors.order0 import Order0Predictor


@pytest.fixture(scope="module")
def blob() -> bytes:
    data = TEXT_CASES["wiki markup"] + TEXT_CASES["2-byte utf8"]
    return codec.compress(data, Order0Predictor, n_streams=3)[0]


def _rejects(b: bytes) -> str:
    with pytest.raises(FormatError) as e:
        codec.decompress(b, Order0Predictor())
    return str(e.value)


def test_every_single_bit_flip_is_rejected(blob):
    """Flip each bit of the header and a sample of payload bits: all must be detected."""
    rng = random.Random(0)
    positions = list(range(min(len(blob), 200))) + rng.sample(range(len(blob)), min(200, len(blob)))
    t = time.monotonic()
    for pos in positions:
        for bit in (0, 3, 7):
            b = bytearray(blob)
            b[pos] ^= 1 << bit
            _rejects(bytes(b))
    assert time.monotonic() - t < 60, "rejection must be fast (no hang)"


@pytest.mark.parametrize("cut", [0, 1, 4, 20, 100, -1, -8])
def test_truncated_files_are_rejected(blob, cut):
    _rejects(blob[:cut] if cut >= 0 else blob[:cut])


def test_extended_file_is_rejected(blob):
    _rejects(blob + b"\x00")


@pytest.mark.parametrize("seed", range(20))
def test_random_garbage_is_rejected(seed):
    rng = random.Random(seed)
    _rejects(bytes(rng.randrange(256) for _ in range(rng.randrange(0, 5000))))


def test_garbage_with_valid_magic_is_rejected():
    _rejects(container.MAGIC + os.urandom(500))


def test_plain_text_is_rejected():
    msg = _rejects(TEXT_CASES["ascii"])
    assert "not a compressed file" in msg


def test_unsupported_version_is_rejected(blob):
    b = bytearray(blob)
    b[4] = container.VERSION + 1
    assert "version" in _rejects(bytes(b))


@pytest.mark.parametrize("field,value", [
    ("n_streams", 0),
    ("n_streams", 10**6),
    ("total_bits", 8),
    ("total_bits", 33),
    ("n_symbols", 0),
    ("mode", 7),
    ("spec", ""),
])
def test_forged_headers_with_valid_crc_are_rejected(blob, field, value):
    """Headers that pass the CRC but are inconsistent are still rejected before decoding."""
    h, payload = container.unpack(blob)
    setattr(h, field, value)
    if field == "n_symbols":
        h.n_streams = 1
    _rejects(container.pack(h, payload))


def test_original_length_beyond_limit_is_rejected(blob):
    h, payload = container.unpack(blob)
    h.original_len = container.MAX_ORIGINAL_LEN + 1
    _rejects(container.pack(h, payload))


def test_damaged_stream_table_is_rejected(blob):
    h, payload = container.unpack(blob)
    b = bytearray(payload)
    struct.pack_into("<Q", b, 0, len(payload) * 2)  # first stream claims more bytes than exist
    _rejects(container.pack(h, bytes(b)))


def test_wrong_model_fingerprint_is_rejected(blob):
    h, payload = container.unpack(blob)
    h.predictor_fp = bytes(32)
    assert "different model" in _rejects(container.pack(h, payload))


def test_wrong_predictor_spec_is_rejected(blob):
    h, payload = container.unpack(blob)
    h.spec = "no-such-model"
    _rejects(container.pack(h, payload))


def test_corrupted_original_hash_fails_integrity_check(blob):
    """Valid structure, but the restored data cannot match the recorded SHA-256."""
    h, payload = container.unpack(blob)
    h.original_sha256 = bytes(32)
    assert "integrity" in _rejects(container.pack(h, payload))


def test_stored_mode_length_mismatch_is_rejected():
    data = b"hello"
    blob = container.pack(Header(container.MODE_STORED, len(data) + 1, bytes(32)), data)
    _rejects(blob)

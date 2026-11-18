"""Container format: every field survives a pack/unpack round trip (R1, R7)."""

import hashlib

import pytest

from lmc import container
from lmc.container import FormatError, Header


def _header(**kw) -> Header:
    base = dict(mode=container.MODE_MODEL, original_len=1000, original_sha256=hashlib.sha256(b"x").digest(),
                total_bits=28, n_symbols=300, ctx_window=2048, threads=8, device="cuda", dtype="bfloat16",
                n_streams=4, spec="hf:Qwen/Qwen3-0.6B-Base", predictor_fp=b"\x01" * 32, tokenizer_fp=b"\x02" * 32)
    base.update(kw)
    return Header(**base)


@pytest.mark.parametrize("device", container.DEVICES)
@pytest.mark.parametrize("dtype", container.DTYPES)
def test_header_roundtrip(device, dtype):
    h = _header(device=device, dtype=dtype)
    streams = [b"aa", b"", b"bbbb", b"c"]
    blob = container.pack(h, container.join_streams(streams))
    h2, payload = container.unpack(blob)
    assert h2 == h
    assert container.split_streams(h2, payload) == streams


def test_stored_header_roundtrip():
    h = Header(container.MODE_STORED, 5, hashlib.sha256(b"hello").digest())
    h2, payload = container.unpack(container.pack(h, b"hello"))
    assert h2.mode == container.MODE_STORED and payload == b"hello"


def test_magic_and_version_are_first():
    blob = container.pack(_header(), container.join_streams([b""] * 4))
    assert blob[:4] == container.MAGIC and blob[4] == container.VERSION


def test_split_streams_rejects_short_table():
    with pytest.raises(FormatError):
        container.split_streams(_header(n_streams=4), b"\x00" * 10)

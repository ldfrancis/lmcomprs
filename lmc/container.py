"""Compressed file format (little-endian), version 3.

    magic "LMCZ" | version u8 | mode u8 | total_bits u8 | reserved u8
    original_len u64 | original_sha256 [32]
    n_symbols u64 | ctx_window u32 | threads u16 | device u8 | dtype u8 | n_streams u32
    spec_len u16 | spec [spec_len]
    predictor_fp [32] | tokenizer_fp [32]
    weights_len u64 | weights_crc32 u32                      (version 3 only)
    payload_len u64 | payload_crc32 u32 | header_crc32 u32 (over all preceding bytes)
    weights [weights_len] | payload [payload_len]

Mode 0 stores the input unchanged. Mode 1 is range-coded with the predictor named
by `spec`; its payload is n_streams u64 stream lengths followed by the streams.
`weights` (may be empty) are model weights adapted to this file at compression time
(test-time fine-tuning); the decoder loads them instead of the model's own weights.
Version 2 files (no weights section) are still read. Every field is validated before
decoding starts (R7).
"""

import struct
import zlib
from dataclasses import dataclass

MAGIC = b"LMCZ"
VERSION = 3
READ_VERSIONS = (2, 3)
MODE_STORED = 0
MODE_MODEL = 1
MAX_ORIGINAL_LEN = 1 << 40
MAX_SPEC_LEN = 1024
MAX_STREAMS = 1 << 16
DEVICES = ("cpu", "cuda", "mps")
DTYPES = ("float32", "bfloat16", "float16")

_HEAD = struct.Struct("<4sBBBBQ32sQIHBBIH")
_TAIL = struct.Struct("<32s32sQII")
_WEIGHTS = struct.Struct("<QI")


class FormatError(Exception):
    """The input is not a valid compressed file, or it is damaged."""


@dataclass
class Header:
    mode: int
    original_len: int
    original_sha256: bytes
    total_bits: int = 0
    n_symbols: int = 0
    ctx_window: int = 0
    threads: int = 0
    device: str = "cpu"
    dtype: str = "float32"
    n_streams: int = 0
    spec: str = ""
    predictor_fp: bytes = bytes(32)
    tokenizer_fp: bytes = bytes(32)
    weights: bytes = b""


def join_streams(streams: list[bytes]) -> bytes:
    return struct.pack(f"<{len(streams)}Q", *map(len, streams)) + b"".join(streams)


def split_streams(h: Header, payload: bytes) -> list[bytes]:
    table = 8 * h.n_streams
    if len(payload) < table:
        raise FormatError("damaged payload (stream table)")
    lengths = struct.unpack_from(f"<{h.n_streams}Q", payload)
    if sum(lengths) != len(payload) - table:
        raise FormatError("damaged payload (stream lengths)")
    streams, off = [], table
    for n in lengths:
        streams.append(payload[off:off + n])
        off += n
    return streams


def pack(h: Header, payload: bytes) -> bytes:
    spec = h.spec.encode("ascii")
    head = _HEAD.pack(MAGIC, VERSION, h.mode, h.total_bits, 0, h.original_len, h.original_sha256,
                      h.n_symbols, h.ctx_window, h.threads, DEVICES.index(h.device), DTYPES.index(h.dtype),
                      h.n_streams, len(spec))
    body = (head + spec + h.predictor_fp + h.tokenizer_fp + _WEIGHTS.pack(len(h.weights), zlib.crc32(h.weights))
            + struct.pack("<QI", len(payload), zlib.crc32(payload)))
    return body + struct.pack("<I", zlib.crc32(body)) + h.weights + payload


def unpack(blob: bytes) -> tuple[Header, bytes]:
    if len(blob) < _HEAD.size + _TAIL.size:
        raise FormatError("file is too short to be a compressed file")
    (magic, version, mode, total_bits, _reserved, original_len, original_sha256,
     n_symbols, ctx_window, threads, device, dtype, n_streams, spec_len) = _HEAD.unpack_from(blob, 0)
    if magic != MAGIC:
        raise FormatError("not a compressed file (bad magic bytes)")
    if version not in READ_VERSIONS:
        raise FormatError(f"unsupported format version {version}")
    w_size = _WEIGHTS.size if version >= 3 else 0
    if spec_len > MAX_SPEC_LEN or len(blob) < _HEAD.size + spec_len + _TAIL.size + w_size:
        raise FormatError("damaged header")

    off = _HEAD.size + spec_len
    predictor_fp, tokenizer_fp = blob[off:off + 32], blob[off + 32:off + 64]
    weights_len, weights_crc = _WEIGHTS.unpack_from(blob, off + 64) if w_size else (0, 0)
    payload_len, payload_crc, header_crc = struct.unpack_from("<QII", blob, off + 64 + w_size)
    header_end = off + _TAIL.size + w_size
    if zlib.crc32(blob[: header_end - 4]) != header_crc:
        raise FormatError("damaged header (CRC mismatch)")
    if weights_len + payload_len != len(blob) - header_end:
        raise FormatError("payload length does not match the file size (truncated or extended)")
    weights = blob[header_end:header_end + weights_len]
    if zlib.crc32(weights) != weights_crc:
        raise FormatError("damaged model weights (CRC mismatch)")
    payload = blob[header_end + weights_len:]
    if zlib.crc32(payload) != payload_crc:
        raise FormatError("damaged payload (CRC mismatch)")

    try:
        spec = blob[_HEAD.size:off].decode("ascii")
    except UnicodeDecodeError:
        raise FormatError("damaged header (predictor name)") from None
    if original_len > MAX_ORIGINAL_LEN or device >= len(DEVICES) or dtype >= len(DTYPES):
        raise FormatError("damaged header")
    if mode == MODE_STORED:
        if payload_len != original_len or weights_len:
            raise FormatError("damaged header (stored length)")
    elif mode == MODE_MODEL:
        if (not 0 < n_symbols <= original_len or not 9 <= total_bits <= 32 or not spec
                or not 0 < n_streams <= min(n_symbols, MAX_STREAMS)):
            raise FormatError("damaged header (coding parameters)")
    else:
        raise FormatError(f"unknown mode {mode}")

    h = Header(mode, original_len, original_sha256, total_bits, n_symbols, ctx_window, threads,
               DEVICES[device], DTYPES[dtype], n_streams, spec, predictor_fp, tokenizer_fp, weights)
    return h, payload

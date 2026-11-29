"""Batched range coders: K independent streams, one call per coding step.

Two implementations with byte-identical output:
- native: the C++ coder in csrc/ (liblmccoder), loaded with ctypes. Fast.
- python: lmc.coder.RangeEncoder / RangeDecoder, one per stream. Used when the library
  is not built, or when LMC_NATIVE=0.

The library is looked up at $LMC_CODER_LIB, else build/c/liblmccoder.{dylib,so,dll}
under the repo (`cmake -S csrc -B build/c && cmake --build build/c`).
"""

import ctypes
import os
import sys
from pathlib import Path

import numpy as np

from lmc.coder import RangeDecoder, RangeEncoder

ABI_VERSION = 1
_LIB_NAME = {"darwin": "liblmccoder.dylib", "win32": "lmccoder.dll"}.get(sys.platform, "liblmccoder.so")
DEFAULT_LIB = Path(__file__).resolve().parents[1] / "build" / "c" / _LIB_NAME

_i64p = np.ctypeslib.ndpointer(dtype=np.int64, flags="C_CONTIGUOUS")
_lib = None
_load_error = ""


def _load():
    global _lib, _load_error
    if _lib is not None or _load_error:
        return _lib
    if os.environ.get("LMC_NATIVE", "1") == "0":
        _load_error = "disabled by LMC_NATIVE=0"
        return None
    path = Path(os.environ.get("LMC_CODER_LIB", DEFAULT_LIB))
    if not path.is_file():
        _load_error = f"{path} not found (build it with: cmake -S csrc -B build/c && cmake --build build/c)"
        return None
    try:
        lib = ctypes.CDLL(str(path))
        if lib.lmc_coder_abi_version() != ABI_VERSION:
            _load_error = f"{path} has a different ABI version"
            return None
    except (OSError, AttributeError) as e:
        _load_error = f"cannot load {path}: {e}"
        return None
    vp, i64, u64 = ctypes.c_void_p, ctypes.c_int64, ctypes.c_uint64
    lib.lmc_enc_new.argtypes, lib.lmc_enc_new.restype = [i64], vp
    lib.lmc_enc_step.argtypes, lib.lmc_enc_step.restype = [vp, _i64p, _i64p, i64, u64], i64
    lib.lmc_enc_finish.argtypes, lib.lmc_enc_finish.restype = [vp], None
    lib.lmc_enc_size.argtypes, lib.lmc_enc_size.restype = [vp, i64], i64
    lib.lmc_enc_copy.argtypes, lib.lmc_enc_copy.restype = [vp, i64, ctypes.c_char_p], None
    lib.lmc_enc_free.argtypes, lib.lmc_enc_free.restype = [vp], None
    lib.lmc_dec_new.argtypes, lib.lmc_dec_new.restype = [i64, ctypes.POINTER(ctypes.c_char_p), _i64p], vp
    lib.lmc_dec_targets.argtypes, lib.lmc_dec_targets.restype = [vp, i64, u64, _i64p], i64
    lib.lmc_dec_update.argtypes, lib.lmc_dec_update.restype = [vp, _i64p, _i64p, i64], i64
    lib.lmc_dec_free.argtypes, lib.lmc_dec_free.restype = [vp], None
    _lib = lib
    return lib


def native_available() -> bool:
    return _load() is not None


def native_status() -> str:
    return "native (C++)" if native_available() else f"python ({_load_error})"


def _i64(a) -> np.ndarray:
    return np.ascontiguousarray(a, dtype=np.int64)


class _NativeEncoders:
    def __init__(self, lib, k: int) -> None:
        self._lib, self.k = lib, k
        self._h = lib.lmc_enc_new(k)
        if not self._h:
            raise MemoryError("cannot allocate range encoders")

    def step(self, cum_lo, cum_hi, n: int, total: int) -> None:
        lo, hi = _i64(cum_lo[:n]), _i64(cum_hi[:n])
        bad = self._lib.lmc_enc_step(self._h, lo, hi, n, total)
        if bad:
            j = bad - 1
            raise ValueError(f"bad symbol interval in stream {j}: cum={lo[j] if j < n else '?'} "
                             f"freq={hi[j] - lo[j] if j < n else '?'} total={total}")

    def finish(self) -> list[bytes]:
        lib = self._lib
        lib.lmc_enc_finish(self._h)
        out = []
        for j in range(self.k):
            buf = ctypes.create_string_buffer(lib.lmc_enc_size(self._h, j))
            lib.lmc_enc_copy(self._h, j, buf)
            out.append(buf.raw)
        return out

    def __del__(self) -> None:
        if getattr(self, "_h", None):
            self._lib.lmc_enc_free(self._h)
            self._h = None


class _NativeDecoders:
    def __init__(self, lib, streams: list[bytes]) -> None:
        self._lib = lib
        k = len(streams)
        ptrs = (ctypes.c_char_p * k)(*streams)
        self._h = lib.lmc_dec_new(k, ptrs, _i64([len(s) for s in streams]))   # copies the streams
        if not self._h:
            raise MemoryError("cannot allocate range decoders")
        self._targets = np.zeros(k, dtype=np.int64)

    def targets(self, n: int, total: int) -> np.ndarray:
        if self._lib.lmc_dec_targets(self._h, n, total, self._targets):
            raise ValueError(f"bad total {total}")
        return self._targets[:n]

    def update(self, cum_lo, cum_hi, n: int) -> None:
        if self._lib.lmc_dec_update(self._h, _i64(cum_lo[:n]), _i64(cum_hi[:n]), n):
            raise ValueError("bad symbol interval")

    def __del__(self) -> None:
        if getattr(self, "_h", None):
            self._lib.lmc_dec_free(self._h)
            self._h = None


class _PythonEncoders:
    def __init__(self, k: int) -> None:
        self._enc = [RangeEncoder() for _ in range(k)]

    def step(self, cum_lo, cum_hi, n: int, total: int) -> None:
        for j in range(n):
            self._enc[j].encode(int(cum_lo[j]), int(cum_hi[j] - cum_lo[j]), total)

    def finish(self) -> list[bytes]:
        return [e.finish() for e in self._enc]


class _PythonDecoders:
    def __init__(self, streams: list[bytes]) -> None:
        self._dec = [RangeDecoder(s) for s in streams]
        self._targets = np.zeros(len(streams), dtype=np.int64)

    def targets(self, n: int, total: int) -> np.ndarray:
        for j in range(n):
            self._targets[j] = self._dec[j].decode_target(total)
        return self._targets[:n]

    def update(self, cum_lo, cum_hi, n: int) -> None:
        for j in range(n):
            lo, freq = int(cum_lo[j]), int(cum_hi[j] - cum_lo[j])
            if freq <= 0:
                raise ValueError("bad symbol interval")   # freq 0 would never renormalise
            self._dec[j].decode_update(lo, freq, 0)


def encoders(k: int, native: bool | None = None):
    """K range encoders: step(cum_lo, cum_hi, n, total) codes one symbol in each of the first
    n streams; finish() returns the K byte strings."""
    lib = _load() if native is not False else None
    if native and lib is None:
        raise RuntimeError(f"native range coder unavailable: {_load_error}")
    return _NativeEncoders(lib, k) if lib is not None else _PythonEncoders(k)


def decoders(streams: list[bytes], native: bool | None = None):
    """Range decoders for the given streams: targets(n, total) then update(cum_lo, cum_hi, n)
    for each step, mirroring the encoders."""
    lib = _load() if native is not False else None
    if native and lib is None:
        raise RuntimeError(f"native range coder unavailable: {_load_error}")
    return _NativeDecoders(lib, streams) if lib is not None else _PythonDecoders(streams)

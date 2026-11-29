"""compress() / decompress(): predictor + range coders + container.

The token sequence is split into K contiguous chunks ("streams"), each coded
independently with its own context and range coder. All streams advance in
lockstep, one token per step, so the predictor can batch them. Chunk sizes
differ by at most one; in the last step, finished streams are fed a fixed
padding token, identically in the encoder and the decoder.
"""

import hashlib
import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from lmc import container
from lmc import native
from lmc.container import FormatError, Header
from lmc.predictors import build_predictor
from lmc.predictors.base import Predictor

Progress = Callable[[int, int], None]
Adapt = Callable[[Predictor, np.ndarray], object]
PAD = 0                           # token fed to streams that have already finished
MIN_AUTO_CHUNK = 16384            # auto mode: at least this many tokens per stream
MAX_AUTO_STREAMS = 128
PROGRESS_EVERY = 64               # steps


@dataclass
class Stats:
    mode: int
    original_len: int
    compressed_len: int
    n_symbols: int = 0
    n_streams: int = 0
    ideal_bits: float = 0.0   # -log2 of the model's probabilities, before quantisation
    coded_bits: float = 0.0   # -log2 of the quantised frequencies actually coded
    weights_len: int = 0      # bytes of adapted model weights carried in the file (TTFT)


def auto_streams(n_symbols: int, max_streams: int = MAX_AUTO_STREAMS) -> int:
    return max(1, min(max_streams, n_symbols // MIN_AUTO_CHUNK))


def _layout(n: int, k: int) -> tuple[np.ndarray, int, int]:
    """Chunk start offsets, base chunk length, and how many chunks get one extra token."""
    base, extra = divmod(n, k)
    sizes = np.full(k, base, dtype=np.int64)
    sizes[:extra] += 1
    offsets = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    return offsets, base, extra


def _stored(data: bytes, sha: bytes, stats: Stats | None = None) -> tuple[bytes, Stats]:
    blob = container.pack(Header(container.MODE_STORED, len(data), sha), data)
    s = stats or Stats(container.MODE_STORED, len(data), 0)
    s.mode, s.compressed_len = container.MODE_STORED, len(blob)
    return blob, s


def compress(data: bytes, predictor: Predictor | Callable[[], Predictor], n_streams: int = 0,
             progress: Progress | None = None, adapt: Adapt | None = None,
             native_coder: bool | None = None) -> tuple[bytes, Stats]:
    """`predictor` may be a zero-argument factory, so empty input never loads a model.
    n_streams=0 picks the number of streams automatically. native_coder: None = the C++
    range coder if built, else Python (same bytes either way); True/False forces one. `adapt(predictor, ids)`, if
    given, runs after tokenisation and before coding (test-time fine-tuning); any weights
    it leaves in `predictor.weights` are stored in the file for the decoder."""
    sha = hashlib.sha256(data).digest()
    if not data:
        return _stored(data, sha)
    if callable(predictor):
        predictor = predictor()
    tok = predictor.tokenizer

    try:
        ids = tok.encode(data)
        lossless = tok.decode(ids) == data
    except UnicodeDecodeError:
        lossless = False
    if not lossless:
        return _stored(data, sha)  # non-UTF-8 or otherwise not round-trippable: R2 fallback

    if adapt is not None:
        adapt(predictor, ids)
    weights = getattr(predictor, "weights", b"")

    n = len(ids)
    k = min(n_streams or auto_streams(n), n, container.MAX_STREAMS)
    offsets, base, extra = _layout(n, k)
    steps = base + (1 if extra else 0)
    total = 1 << predictor.total_bits
    encoders = native.encoders(k, native_coder)
    stats = Stats(container.MODE_MODEL, len(data), 0, n, k, weights_len=len(weights))
    col = np.full(k, PAD, dtype=np.int64)

    predictor.start(k)
    for t in range(steps):
        active = k if t < base else extra
        col[:active] = ids[offsets[:active] + t]
        col[active:] = PAD
        lo, hi, p = predictor.intervals(col)
        encoders.step(lo, hi, active, total)
        freq = (hi - lo)[:active]
        stats.coded_bits += float(np.sum(np.log2(total / freq)))
        pa = p[:active]
        stats.ideal_bits += float(-np.sum(np.log2(pa))) if np.all(pa > 0) else math.inf
        if t + 1 < steps:
            predictor.advance(col)   # the decoder skips the same final advance
        if progress and (t % PROGRESS_EVERY == 0 or t + 1 == steps):
            progress(min(n, (t + 1) * k), n)

    payload = container.join_streams(encoders.finish())
    if len(weights) + len(payload) >= len(data):
        return _stored(data, sha, stats)
    header = Header(container.MODE_MODEL, len(data), sha, predictor.total_bits, n, predictor.ctx_window,
                    predictor.threads, predictor.device, predictor.dtype, k, predictor.spec,
                    predictor.fingerprint, tok.fingerprint, weights)
    blob = container.pack(header, payload)
    stats.compressed_len = len(blob)
    return blob, stats


def decompress(blob: bytes, predictor: Predictor | None = None,
               progress: Progress | None = None, native_coder: bool | None = None) -> bytes:
    h, payload = container.unpack(blob)
    if h.mode == container.MODE_STORED:
        data = payload
    else:
        streams = container.split_streams(h, payload)
        if predictor is None:
            try:
                predictor = build_predictor(h.spec, h.ctx_window, h.threads, h.device, h.dtype, h.total_bits,
                                            h.weights)
            except ValueError as e:
                raise FormatError(f"cannot build predictor {h.spec!r} on {h.device}: {e}") from None
        if predictor.fingerprint != h.predictor_fp and hasattr(predictor, "accept_fingerprint"):
            predictor.accept_fingerprint(h.predictor_fp)   # e.g. files from an earlier softmax precision
        if (predictor.spec != h.spec or predictor.fingerprint != h.predictor_fp
                or predictor.tokenizer.fingerprint != h.tokenizer_fp or predictor.total_bits != h.total_bits):
            raise FormatError(f"file was compressed with a different model, settings, hardware or library "
                              f"versions than this decompressor ({h.spec}, {h.device}, {h.dtype})")

        n, k = h.n_symbols, h.n_streams
        offsets, base, extra = _layout(n, k)
        steps = base + (1 if extra else 0)
        total = 1 << h.total_bits
        decoders = native.decoders(streams, native_coder)
        ids = np.empty(n, dtype=np.int64)
        targets = np.zeros(k, dtype=np.int64)

        predictor.start(k)
        for t in range(steps):
            active = k if t < base else extra
            targets[:active] = decoders.targets(active, total)
            targets[active:] = 0
            sym, lo, hi = predictor.lookup(targets)
            try:
                decoders.update(lo, hi, active)
            except ValueError:
                raise FormatError("damaged file (model gave an invalid interval)") from None
            ids[offsets[:active] + t] = sym[:active]
            sym = sym.copy()
            sym[active:] = PAD
            if t + 1 < steps:
                predictor.advance(sym)
            if progress and (t % PROGRESS_EVERY == 0 or t + 1 == steps):
                progress(min(n, (t + 1) * k), n)
        data = predictor.tokenizer.decode(ids)

    if len(data) != h.original_len or hashlib.sha256(data).digest() != h.original_sha256:
        raise FormatError("decompressed data failed the integrity check (damaged file?)")
    return data

"""Predictor registry: build a predictor from the settings stored in the header."""

from lmc.freqs import DEFAULT_TOTAL_BITS
from lmc.predictors.base import Predictor
from lmc.predictors.hf_causal import (DEFAULT_CTX_WINDOW, DEFAULT_DTYPE, DEFAULT_MODEL, DEFAULT_THREADS,
                                      DEVICES, DTYPES, resolve_device)


def build_predictor(spec: str, ctx_window: int = DEFAULT_CTX_WINDOW, threads: int = DEFAULT_THREADS,
                    device: str = "cpu", dtype: str = DEFAULT_DTYPE,
                    total_bits: int = DEFAULT_TOTAL_BITS, weights: bytes = b"",
                    softmax_dtype: str | None = None) -> Predictor:
    if spec == "order0":
        if weights:
            raise ValueError("order0 takes no model weights")
        from lmc.predictors.order0 import Order0Predictor

        return Order0Predictor(total_bits)
    if spec.startswith("hf:"):
        from lmc.predictors.hf_causal import HFCausalLMPredictor

        return HFCausalLMPredictor(spec[3:], ctx_window=ctx_window, threads=threads,
                                   device=resolve_device(device), dtype=dtype, total_bits=total_bits,
                                   weights=weights, **({"softmax_dtype": softmax_dtype} if softmax_dtype else {}))
    raise ValueError(f"unknown predictor {spec!r}")


def normalize_spec(model: str) -> str:
    """CLI convenience: 'order0', 'hf:<id>' or a bare Hugging Face model id."""
    if model == "order0" or model.startswith("hf:"):
        return model
    return "hf:" + model


__all__ = ["DEFAULT_CTX_WINDOW", "DEFAULT_DTYPE", "DEFAULT_MODEL", "DEFAULT_THREADS", "DEVICES", "DTYPES",
           "build_predictor", "normalize_spec", "resolve_device"]

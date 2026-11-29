"""Any Hugging Face causal LM as a batched next-token predictor.

K independent streams advance in lockstep, one token per step, in a single
batched forward pass. Each stream has its own context: a start token followed
by its tokens so far. When the context exceeds ctx_window tokens, every stream
keeps its start token plus its newest ctx_window/2 - 1 tokens, and the KV cache
is rebuilt (all streams at the same step, so the batch stays rectangular).

The KV cache is preallocated (StaticCache, written in place) and attention reads
only its filled slots, which is the same for every stream. On an L40 this is
~2x faster than a growing cache and gives bit-identical probabilities.

Probabilities are quantised on the device (float32 softmax -> integer
frequencies totalling 2^total_bits, minimum 1), so only 3 integers per stream
cross to the CPU each step.

Determinism holds on the same machine, device, dtype and library versions: the
encoder and decoder make exactly the same sequence of calls, and the
fingerprint in the file header records all of these.
"""

import hashlib
import inspect
import json
import os
import platform
from pathlib import Path

import numpy as np

from lmc.freqs import DEFAULT_TOTAL_BITS
from lmc.tokenizer import ByteBPETokenizer

DEFAULT_MODEL = "Qwen/Qwen3-0.6B-Base"
DEFAULT_CTX_WINDOW = 2048
DEFAULT_THREADS = 8
DEFAULT_DTYPE = "bfloat16"
MIN_CTX_WINDOW = 4
PREDICTOR_VERSION = 4  # bump whenever a code change could alter predictions
# Softmax precision for quantisation. Version 4 uses float32 (faster); version 3 used float64
# and is still decoded: the decoder picks whichever fingerprint the file carries.
SOFTMAX_DTYPES = {"float32": 4, "float64": 3}
DEFAULT_SOFTMAX_DTYPE = "float32"
DEVICES = ("cpu", "cuda", "mps")
DTYPES = ("float32", "bfloat16", "float16")
ATTENTION = "lmc_sliced"

# Filled KV-cache slots after the current forward's update. All streams advance in lockstep,
# so this one number is exact for every stream.
_filled = [0]


def _sliced_attention(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    """Attention over only the filled part of the preallocated (static) KV cache.

    Single-token steps attend to every filled slot, so they need no mask. A rebuild fills
    an empty cache, so it uses plain causal attention. Without a mask, PyTorch can use
    its flash-attention kernel.
    """
    import torch.nn.functional as F

    n = _filled[0]
    out = F.scaled_dot_product_attention(query, key[:, :, :n], value[:, :, :n], is_causal=query.shape[2] > 1,
                                         scale=scaling, enable_gqa=True)
    return out.transpose(1, 2).contiguous(), None


def resolve_device(device: str) -> str:
    """'auto' picks CUDA when available, else CPU (MPS only when asked for explicitly)."""
    if device != "auto":
        return device
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def _model_revision(model_name: str) -> str:
    if os.path.isdir(model_name):
        return "local:" + str(Path(model_name).resolve())
    try:
        from huggingface_hub import snapshot_download

        return Path(snapshot_download(model_name, local_files_only=True)).name
    except Exception:
        return "unknown"


class HFCausalLMPredictor:
    def __init__(self, model_name: str = DEFAULT_MODEL, ctx_window: int = DEFAULT_CTX_WINDOW,
                 threads: int = DEFAULT_THREADS, device: str = "cpu", dtype: str = DEFAULT_DTYPE,
                 total_bits: int = DEFAULT_TOTAL_BITS, weights: bytes = b"",
                 softmax_dtype: str = DEFAULT_SOFTMAX_DTYPE) -> None:
        """`weights`: model weights adapted at compression time (lmc.ttft blob), loaded
        instead of the model's own weights; the model directory then only supplies the
        config and tokenizer."""
        if ctx_window < MIN_CTX_WINDOW:
            raise ValueError(f"ctx_window must be at least {MIN_CTX_WINDOW}")
        if device not in DEVICES:
            raise ValueError(f"device must be one of {DEVICES}")
        if dtype not in DTYPES:
            raise ValueError(f"dtype must be one of {DTYPES}")
        if softmax_dtype not in SOFTMAX_DTYPES:
            raise ValueError(f"softmax_dtype must be one of {tuple(SOFTMAX_DTYPES)}")
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # deterministic cuBLAS
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # less fragmentation
        import torch
        import transformers
        from transformers import AttentionInterface, AutoTokenizer, StaticCache

        if device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA is not available on this machine")
        if device == "mps" and not torch.backends.mps.is_available():
            raise ValueError("MPS is not available on this machine")
        torch.set_num_threads(threads)
        torch.use_deterministic_algorithms(True)
        self._torch = torch
        self.softmax_dtype = softmax_dtype

        self.spec = "hf:" + model_name
        self.model_name = model_name
        self.ctx_window, self.keep = ctx_window, ctx_window // 2
        self.threads, self.device, self.dtype, self.total_bits = threads, device, dtype, total_bits

        hf_tok = AutoTokenizer.from_pretrained(model_name)
        self.tokenizer = ByteBPETokenizer(hf_tok)
        self.vocab_size = self.tokenizer.vocab_size
        self._budget = (1 << total_bits) - self.vocab_size
        if self._budget <= 0:
            raise ValueError(f"{total_bits} frequency bits are too few for {self.vocab_size} tokens")
        AttentionInterface.register(ATTENTION, _sliced_attention)
        self.weights = weights
        self.model = self._load_model(weights)
        self._static_cache = StaticCache
        if self.model.config.vocab_size < self.vocab_size:
            raise ValueError("model output is smaller than the tokenizer vocabulary")
        # transformers >= 5.24 renamed `past_key_values` to `cache`
        params = inspect.signature(self.model.forward).parameters
        self._cache_arg = "cache" if "cache" in params else "past_key_values"

        start = hf_tok.convert_tokens_to_ids("<|endoftext|>")
        if not isinstance(start, int) or start == hf_tok.unk_token_id:
            start = hf_tok.bos_token_id if hf_tok.bos_token_id is not None else hf_tok.eos_token_id
        if start is None:
            raise ValueError("model has no <|endoftext|>, BOS or EOS token to start the context")
        self.start_id = int(start)

        if device == "cuda":
            hardware = f"{torch.cuda.get_device_name()} cuda={torch.version.cuda}"
        else:
            hardware = f"{platform.machine()} {platform.processor()}"
        self._meta = {
            "spec": self.spec, "revision": _model_revision(model_name),
            "ctx_window": ctx_window, "threads": threads, "device": device, "dtype": dtype,
            "hardware": hardware, "total_bits": total_bits, "start_id": self.start_id,
            "torch": torch.__version__, "transformers": transformers.__version__,
            "tokenizer": self.tokenizer.fingerprint.hex(),
        }
        self._set_fingerprint()

    def _fingerprint_for(self, softmax_dtype: str) -> bytes:
        meta = {**self._meta, "predictor_version": SOFTMAX_DTYPES[softmax_dtype]}
        if self.weights:
            meta["weights_sha256"] = hashlib.sha256(self.weights).hexdigest()
        return hashlib.sha256(json.dumps(meta, sort_keys=True).encode()).digest()

    def _set_fingerprint(self) -> None:
        self.fingerprint = self._fingerprint_for(self.softmax_dtype)

    def accept_fingerprint(self, fp: bytes) -> bool:
        """Decoder: switch to the softmax precision a file was written with, if its
        fingerprint matches one this predictor can reproduce."""
        for sd in SOFTMAX_DTYPES:
            if self._fingerprint_for(sd) == fp:
                self.softmax_dtype = sd
                self.fingerprint = fp
                return True
        return False

    def _load_model(self, weights: bytes):
        """The coding model: the model's own weights, or adapted weights from a compressed file.
        The encoder (after adapt) and the decoder both load adapted weights through this path."""
        torch = self._torch
        from transformers import AutoConfig, AutoModelForCausalLM

        dtype = getattr(torch, self.dtype)
        if not weights:
            model = AutoModelForCausalLM.from_pretrained(self.model_name, dtype=dtype)
        else:
            from lmc.ttft import unpack_weights, untied

            try:
                state = unpack_weights(weights)
            except Exception as e:
                raise ValueError(f"damaged embedded model weights ({type(e).__name__})") from None
            model = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(self.model_name), dtype=dtype)
            expected = model.state_dict()
            tied = set(expected) - set(untied(expected))
            if set(state) != set(expected) - tied or any(state[k].shape != expected[k].shape for k in state):
                raise ValueError("embedded model weights do not fit this model")
            model.load_state_dict(state, strict=False)
        model = model.to(self.device).eval()
        model.set_attn_implementation(ATTENTION)
        return model

    def adapt(self, ids: np.ndarray, cfg=None, log=None) -> dict:
        """Test-time fine-tuning: fine-tune on `ids` (the file being compressed), then code
        with the adapted weights, which the compressed file must carry (self.weights)."""
        from lmc.ttft import TTFTConfig, finetune, pack_weights

        cfg = cfg or TTFTConfig()
        result = finetune(self.model_name, ids, self.start_id, self.vocab_size, self.device, cfg, log)
        self.weights = pack_weights(result["state"], getattr(self._torch, self.dtype))
        del self.model
        if self.device == "cuda":
            self._torch.cuda.empty_cache()
        self.model = self._load_model(self.weights)
        self._set_fingerprint()
        stats = {**result["stats"], "weights_bytes": len(self.weights)}
        self.ttft_stats = stats
        return stats

    def start(self, n_streams: int) -> None:
        torch = self._torch
        self._rows = torch.arange(n_streams, device=self.device)
        self._ctx = torch.full((n_streams, 1), self.start_id, dtype=torch.long, device=self.device)
        # Preallocated KV cache, written in place: no per-step reallocation and copy.
        self._cache = self._static_cache(config=self.model.config, max_cache_len=self.ctx_window)
        self._forward(self._ctx)

    def _forward(self, ids) -> None:
        torch = self._torch
        _filled[0] = self._ctx.shape[1]
        with torch.inference_mode():
            out = self.model(input_ids=ids, **{self._cache_arg: self._cache}, use_cache=True, logits_to_keep=1)
            # Only the base BPE vocabulary is codable; special tokens get no probability.
            logits = out.logits[:, -1, : self.vocab_size]
            p = torch.softmax(logits.double() if self.softmax_dtype == "float64" else logits.float(), dim=-1)
            f = torch.floor(p * self._budget).long()
            top = f.argmax(dim=-1)
            # Rounding leaves a small surplus or deficit; the most likely symbol absorbs it.
            f[self._rows, top] += self._budget - f.sum(dim=-1)
            if int(f[self._rows, top].min()) < 0:
                raise RuntimeError("frequency quantisation failed")
            f += 1
            self._p, self._f, self._cum = p, f, torch.cumsum(f, dim=-1)

    def _to_device(self, a: np.ndarray):
        return self._torch.from_numpy(np.ascontiguousarray(a, dtype=np.int64)).to(self.device)[:, None]

    def intervals(self, symbols: np.ndarray):
        torch = self._torch
        s = self._to_device(symbols)
        with torch.inference_mode():
            hi = self._cum.gather(1, s)
            lo = hi - self._f.gather(1, s)
            p = self._p.gather(1, s)
            lohi = torch.cat([lo, hi], dim=1).cpu().numpy()
        return lohi[:, 0], lohi[:, 1], p[:, 0].cpu().numpy()

    def lookup(self, targets: np.ndarray):
        torch = self._torch
        t = self._to_device(targets)
        with torch.inference_mode():
            s = torch.searchsorted(self._cum, t, right=True).clamp_(max=self.vocab_size - 1)
            hi = self._cum.gather(1, s)
            lo = hi - self._f.gather(1, s)
            out = torch.cat([s, lo, hi], dim=1).cpu().numpy()
        return out[:, 0], out[:, 1], out[:, 2]

    def advance(self, symbols: np.ndarray) -> None:
        torch = self._torch
        s = self._to_device(symbols)
        self._ctx = torch.cat([self._ctx, s], dim=1)
        if self._ctx.shape[1] > self.ctx_window:
            self._ctx = torch.cat([self._ctx[:, :1], self._ctx[:, -(self.keep - 1):]], dim=1)
            self._p = self._f = self._cum = None
            with torch.inference_mode():
                self._cache.reset()
            self._forward(self._ctx)
        else:
            self._forward(s)

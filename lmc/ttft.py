"""Test-time fine-tuning (TTFT): adapt the model to the file being compressed.

The compressor fine-tunes a copy of the model on the file's own tokens (cross-entropy
over the codable vocabulary, exactly what coding pays for), then codes the file with
the adapted weights. The decoder cannot repeat the fine-tuning (it does not have the
file yet), so the adapted weights travel inside the compressed file: packed as
safetensors in the coding dtype, compressed with lzma. Their size counts toward the
compressed size.

One epoch = every token of the file is a training target once. The file's tokens are
cut into windows of `seq` tokens; each window is fed as [start token] + its first
seq-1 tokens, matching how the coder sees a stream (a start token, then the text).
"""

import lzma
import math
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass

import numpy as np

LZMA_PRESET = 9 | lzma.PRESET_EXTREME
Log = Callable[[str], None]


@dataclass
class TTFTConfig:
    epochs: float = 1.0           # may be fractional; 0 disables fine-tuning
    lr: float = 3e-3              # peak learning rate (linear warm-up, cosine decay to min_lr_frac)
    seq: int = 2048               # window length in tokens
    batch_tokens: int = 131072    # tokens per optimiser step
    micro_batch: int = 32         # windows per forward/backward pass
    warmup_frac: float = 0.05
    min_lr_frac: float = 0.1
    weight_decay: float = 0.0
    seed: int = 0

    def describe(self) -> dict:
        return asdict(self)


def _lr_at(step: int, total: int, warmup: int, peak: float, min_frac: float) -> float:
    if step < warmup:
        return peak * (step + 1) / warmup
    p = (step - warmup) / max(1, total - warmup)
    return peak * (min_frac + (1 - min_frac) * 0.5 * (1 + math.cos(math.pi * min(1.0, p))))


def make_windows(ids: np.ndarray, seq: int, start_id: int) -> tuple[np.ndarray, np.ndarray]:
    """Inputs [start] + chunk[:-1] and targets chunk, for consecutive chunks of `seq` tokens.
    The last chunk is padded with target -100 (ignored)."""
    n = -(-len(ids) // seq)
    y = np.full((n, seq), -100, dtype=np.int64)
    y.reshape(-1)[: len(ids)] = ids
    x = np.empty_like(y)
    x[:, 0] = start_id
    x[:, 1:] = np.where(y[:, :-1] < 0, start_id, y[:, :-1])
    return x, y


def finetune(model_name: str, ids: np.ndarray, start_id: int, vocab_size: int, device: str,
             cfg: TTFTConfig, log: Log | None = None) -> dict:
    """Fine-tune a float32 copy of the model on `ids`; return its state dict (float32, on CPU)
    and training statistics."""
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM

    torch.manual_seed(cfg.seed)
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float32,
                                                 attn_implementation="sdpa").to(device).train()
    x_all, y_all = make_windows(np.asarray(ids, dtype=np.int64), cfg.seq, start_id)
    n_win = len(x_all)
    rows = max(1, min(n_win, cfg.batch_tokens // cfg.seq))
    micro = max(1, min(rows, cfg.micro_batch))
    steps_per_epoch = -(-n_win // rows)
    total = max(1, round(cfg.epochs * steps_per_epoch))
    warmup = max(1, int(cfg.warmup_frac * total))
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, betas=(0.9, 0.95), weight_decay=cfg.weight_decay)
    rng = np.random.default_rng(cfg.seed)
    amp = device == "cuda"
    t0 = time.monotonic()

    order = np.empty(0, dtype=np.int64)
    losses = []
    for step in range(total):
        if len(order) < rows:
            order = np.concatenate([order, rng.permutation(n_win)])
        batch, order = order[:rows], order[rows:]
        lr = _lr_at(step, total, warmup, cfg.lr, cfg.min_lr_frac)
        for g in opt.param_groups:
            g["lr"] = lr
        n_tgt = int((y_all[batch] >= 0).sum())
        loss_sum = 0.0
        for i in range(0, len(batch), micro):
            sel = batch[i:i + micro]
            x = torch.from_numpy(x_all[sel]).to(device)
            y = torch.from_numpy(y_all[sel]).to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                logits = model(input_ids=x).logits[..., :vocab_size]
            loss = F.cross_entropy(logits.float().reshape(-1, vocab_size), y.reshape(-1),
                                   ignore_index=-100, reduction="sum")
            (loss / n_tgt).backward()
            loss_sum += float(loss.detach())
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        losses.append(loss_sum / n_tgt)
        if log and (step % 10 == 0 or step == total - 1):
            log(f"ttft: step {step + 1}/{total} (epoch {(step + 1) / steps_per_epoch:.2f}), lr {lr:.2e}, "
                f"loss {losses[-1]:.4f} nats/token, {time.monotonic() - t0:.0f}s")
    model.eval()
    state = {k: v.detach().cpu() for k, v in untied(model.state_dict()).items()}
    stats = {"steps": total, "steps_per_epoch": steps_per_epoch, "windows": n_win, "tokens": int(len(ids)),
             "first_loss": losses[0], "last_loss": losses[-1], "seconds": round(time.monotonic() - t0, 1),
             "config": cfg.describe()}
    return {"state": state, "stats": stats}


def untied(state: dict) -> dict:
    """Drop tensors that share storage with an earlier key (tied embeddings): safetensors
    cannot hold shared tensors, and the model re-ties them on load."""
    seen, out = set(), {}
    for k, v in state.items():
        key = (v.data_ptr(), tuple(v.shape), v.stride())
        if key not in seen:
            seen.add(key)
            out[k] = v
    return out


def pack_weights(state: dict, dtype) -> bytes:
    """State dict -> lzma-compressed safetensors in `dtype`."""
    from safetensors.torch import save

    return lzma.compress(save({k: v.to(dtype).contiguous() for k, v in state.items()}), preset=LZMA_PRESET)


def unpack_weights(blob: bytes) -> dict:
    from safetensors.torch import load

    return load(lzma.decompress(blob))

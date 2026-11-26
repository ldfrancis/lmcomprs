"""Helpers shared by the distillation training scripts."""

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def lr_at(step: int, total: int, warmup: int, peak: float, min_frac: float) -> float:
    """Linear warm-up, then cosine decay to min_frac * peak."""
    if step < warmup:
        return peak * (step + 1) / warmup
    p = (step - warmup) / max(1, total - warmup)
    return peak * (min_frac + (1 - min_frac) * 0.5 * (1 + math.cos(math.pi * min(1.0, p))))


class Mixture:
    """Random training windows drawn from several uint16 token files, by weight."""

    def __init__(self, files: dict[str, Path], weights: dict[str, float]) -> None:
        self.names = list(files)
        self.data = [np.memmap(files[n], dtype=np.uint16, mode="r") for n in self.names]
        w = np.array([weights[n] for n in self.names], dtype=np.float64)
        self.p = w / w.sum()

    def batch(self, rng: np.random.Generator, n: int, seq: int, device) -> torch.Tensor:
        rows = []
        for src in rng.choice(len(self.data), size=n, p=self.p):
            d = self.data[src]
            s = int(rng.integers(0, len(d) - seq - 1))
            rows.append(d[s:s + seq + 1].astype(np.int64))
        return torch.from_numpy(np.stack(rows)).to(device)


def kd_loss(s_logits: torch.Tensor, t_logits: torch.Tensor, temp: float) -> torch.Tensor:
    """KL(teacher || student) per token, averaged; scaled by temp^2."""
    s = F.log_softmax(s_logits.float() / temp, dim=-1)
    t = F.log_softmax(t_logits.float() / temp, dim=-1)
    return (t.exp() * (t - s)).sum(-1).mean() * temp * temp


def windows(ids: np.ndarray, seq: int) -> np.ndarray:
    n = len(ids) // seq
    return ids[: n * seq].reshape(n, seq)


@torch.no_grad()
def bits_per_byte(logits_fn, wins: np.ndarray, byte_len: np.ndarray, start_id: int, n_base: int,
                  device, batch: int = 8) -> float:
    """Teacher-forced bits per byte over windows, each starting from a fresh context with the
    start token, scoring only the base vocabulary (as lmc does); separators are not scored."""
    bits = nbytes = 0.0
    for i in range(0, len(wins), batch):
        w = torch.from_numpy(wins[i:i + batch].astype(np.int64)).to(device)
        x = torch.cat([torch.full_like(w[:, :1], start_id), w[:, :-1]], dim=1)
        logp = torch.log_softmax(logits_fn(x)[..., :n_base].float(), dim=-1)
        scored = w < n_base
        tgt = torch.where(scored, w, torch.zeros_like(w))
        nll = -logp.gather(-1, tgt[..., None])[..., 0]
        bits += float((nll * scored).sum()) / math.log(2)
        nbytes += float(byte_len[w.clamp(max=len(byte_len) - 1).cpu().numpy()][scored.cpu().numpy()].sum())
    if not nbytes:
        raise ValueError("no scored tokens in the evaluation windows")
    return bits / nbytes

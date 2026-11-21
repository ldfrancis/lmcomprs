"""SRigL-style dynamic structured sparsity: gradual prune-and-regrow of whole units.

Every `every` optimizer steps until `end`:
  1. The number of active units per group follows a cubic schedule from dense to the
     target (Zhu & Gupta): fast at first, gentle near the end.
  2. Drop the lowest-scoring active units: enough to meet the schedule, plus r more.
  3. Regrow the r highest-scoring inactive units (not those just dropped). r is a fraction
     of the active units that decays to zero with a cosine (RigL).
Scores are |dL/dgate| averaged since the last update: for active units, the estimated
loss increase if switched off; for inactive ones, the estimated change if switched on.
Each row of a gate tensor is a group with its own count, and all rows of one tensor
share the same count, so every layer ends with the same shape. After `end` the masks
are fixed.
"""

import math
from dataclasses import dataclass

import torch


@dataclass
class Schedule:
    start: int          # first optimizer step that may change masks
    end: int            # masks are final after this step
    every: int          # steps between mask updates
    alpha: float = 0.3  # initial regrowth fraction

    def progress(self, step: int) -> float:
        if step >= self.end:
            return 1.0
        return min(1.0, max(0.0, (step - self.start) / max(1, self.end - self.start)))

    def active(self, step: int, total: int, target: int) -> int:
        return round(target + (total - target) * (1.0 - self.progress(step)) ** 3)

    def regrow_fraction(self, step: int) -> float:
        return self.alpha * 0.5 * (1.0 + math.cos(math.pi * self.progress(step)))

    def is_update(self, step: int) -> bool:
        """Every `every` steps from `start`, and always at `end`, so the target is reached exactly."""
        return step == self.end or (self.start <= step < self.end and (step - self.start) % self.every == 0)


class StructuredDST:
    def __init__(self, gates: dict[str, torch.Tensor], targets: dict[str, int], schedule: Schedule) -> None:
        self.gates, self.targets, self.schedule = gates, targets, schedule
        self.scores = {k: torch.zeros_like(g, dtype=torch.float32) for k, g in gates.items()}
        self.n_scored = 0

    @torch.no_grad()
    def accumulate(self) -> None:
        """Call after backward (once per optimizer step): adds |dL/dgate| and clears the gate gradients."""
        for k, g in self.gates.items():
            if g.grad is not None:
                self.scores[k] += g.grad.detach().float().abs()
                g.grad = None
        self.n_scored += 1

    @torch.no_grad()
    def step(self, step: int) -> dict | None:
        """Update the masks if this is an update step; returns per-gate stats or None."""
        if not self.schedule.is_update(step) or self.n_scored == 0:
            return None
        frac = self.schedule.regrow_fraction(step)
        stats = {}
        for k, g in self.gates.items():
            g2 = g.data.view(-1, g.shape[-1])            # one row per group (layer), or one global row
            s2 = (self.scores[k] / self.n_scored).view(-1, g.shape[-1])
            total, target = g.shape[-1], self.targets[k]
            k_new = self.schedule.active(step, total, target)
            dropped = grown = 0
            for row, score in zip(g2, s2):
                active = torch.nonzero(row > 0.5).flatten()
                inactive = torch.nonzero(row <= 0.5).flatten()
                # RigL sizes regrowth by the active count, which assumes a large inactive pool. Starting
                # dense, the pool is small, so cap by it too; otherwise every update would regrow all of it.
                r = min(int(frac * min(k_new, len(inactive))), max(0, k_new - 1))
                n_drop = max(0, len(active) - k_new) + r
                if n_drop == 0:
                    continue
                drop = active[torch.argsort(score[active])[:n_drop]]
                grow = inactive[torch.argsort(score[inactive], descending=True)[:r]] if r else drop[:0]
                row[drop] = 0.0
                row[grow] = 1.0
                dropped += len(drop)
                grown += len(grow)
            stats[k] = {"active": int((g2[0] > 0.5).sum()), "total": total, "dropped": dropped, "regrown": grown}
        for s in self.scores.values():
            s.zero_()
        self.n_scored = 0
        return stats

    def state_dict(self) -> dict:
        return {"scores": self.scores, "n_scored": self.n_scored}

    def load_state_dict(self, state: dict) -> None:
        self.scores, self.n_scored = state["scores"], state["n_scored"]

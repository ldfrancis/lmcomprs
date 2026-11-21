"""A Qwen3 student with structured gates, and its compaction into a smaller dense Qwen3.

Removable units, each with a 0/1 gate:
  - hidden channels (shared by all layers): the width of the residual stream
  - MLP neurons, per layer
  - KV groups, per layer: one KV head plus the query heads that share it

A gated-off unit contributes exactly nothing: residual channels are zeroed at every
write, RMSNorm averages over active channels only, MLP neurons and attention heads are
zeroed before their output projection. So slicing the active units out (compact())
gives a dense model with the same outputs.

The gates are tensors with requires_grad, outside the optimizer. After backward,
|dL/dgate| is a first-order estimate of how much the loss would change if the unit
were switched off (active) or back on (inactive). The SRigL-style scheduler in dst.py
uses these scores.
"""

import copy
import types

import torch
from torch import nn


class Gates(nn.Module):
    def __init__(self, n_layers: int, hidden: int, mlp: int, kv_groups: int, q_per_group: int, head_dim: int,
                 device=None) -> None:
        super().__init__()
        self.q_per_group, self.head_dim = q_per_group, head_dim
        self.hidden = torch.ones(hidden, device=device, requires_grad=True)
        self.mlp = torch.ones(n_layers, mlp, device=device, requires_grad=True)
        self.heads = torch.ones(n_layers, kv_groups, device=device, requires_grad=True)

    def tensors(self) -> dict[str, torch.Tensor]:
        return {"hidden": self.hidden, "mlp": self.mlp, "heads": self.heads}

    def head_mask(self, layer: int) -> torch.Tensor:
        """Gate per output channel of the attention heads (before o_proj)."""
        return self.heads[layer].repeat_interleave(self.q_per_group * self.head_dim)


def _masked_rmsnorm_forward(gates: Gates):
    def forward(self, x):
        dtype = x.dtype
        g = gates.hidden.float()
        x = x.float()
        var = (x.pow(2) * g).sum(-1, keepdim=True) / g.sum().clamp(min=1.0)
        x = x * torch.rsqrt(var + self.variance_epsilon)
        return self.weight * x.to(dtype) * g.to(dtype)
    return forward


def _masked_mlp_forward(gates: Gates, layer: int):
    def forward(self, x):
        h = self.act_fn(self.gate_proj(x)) * self.up_proj(x)
        h = h * gates.mlp[layer].to(h.dtype)
        out = self.down_proj(h)
        return out * gates.hidden.to(out.dtype)
    return forward


def attach_gates(model: nn.Module) -> Gates:
    """Install gates on a Qwen3ForCausalLM in place. With all gates at 1 the model is unchanged."""
    cfg = model.config
    q_per_group = cfg.num_attention_heads // cfg.num_key_value_heads
    gates = Gates(cfg.num_hidden_layers, cfg.hidden_size, cfg.intermediate_size, cfg.num_key_value_heads,
                  q_per_group, cfg.head_dim, device=model.device)
    inner = model.model
    inner.embed_tokens.register_forward_hook(lambda m, i, out: out * gates.hidden.to(out.dtype))
    norm_forward = _masked_rmsnorm_forward(gates)
    for norm in [inner.norm] + [n for layer in inner.layers for n in (layer.input_layernorm, layer.post_attention_layernorm)]:
        norm.forward = types.MethodType(norm_forward, norm)
    for i, layer in enumerate(inner.layers):
        o_proj = layer.self_attn.o_proj
        o_proj.register_forward_pre_hook(lambda m, args, i=i: (args[0] * gates.head_mask(i).to(args[0].dtype),))
        o_proj.register_forward_hook(lambda m, args, out: out * gates.hidden.to(out.dtype))
        layer.mlp.forward = types.MethodType(_masked_mlp_forward(gates, i), layer.mlp)
    model.lmc_gates = gates
    return gates


def slice_vocab(model: nn.Module, keep_ids: torch.Tensor, pad_to: int = 64) -> None:
    """Keep only the embedding rows in `keep_ids` (new id n = old id keep_ids[n]), padded
    with zero rows to a multiple of `pad_to`. Input and output embeddings stay tied."""
    emb = model.model.embed_tokens.weight.data
    n = len(keep_ids)
    size = -(-n // pad_to) * pad_to
    new = torch.zeros(size, emb.shape[1], dtype=emb.dtype, device=emb.device)
    new[:n] = emb[keep_ids.to(emb.device)]
    model.model.embed_tokens = nn.Embedding(size, emb.shape[1], _weight=new)
    model.lm_head = nn.Linear(emb.shape[1], size, bias=False, device=emb.device, dtype=emb.dtype)
    model.config.vocab_size = size
    model.config.tie_word_embeddings = True
    # Special-token ids refer to the old vocabulary; map them to the new one (or drop them).
    old_to_new = {int(o): n for n, o in enumerate(keep_ids.tolist())}
    for cfg in (model.config, getattr(model, "generation_config", None)):
        for attr in ("bos_token_id", "eos_token_id", "pad_token_id"):
            if cfg is not None and isinstance(getattr(cfg, attr, None), int):
                setattr(cfg, attr, old_to_new.get(getattr(cfg, attr)))
    model.tie_weights()


@torch.no_grad()
def compact(model: nn.Module, gates: Gates) -> nn.Module:
    """A dense Qwen3ForCausalLM containing only the active units (uniform across layers)."""
    from transformers import AutoModelForCausalLM

    cfg = model.config
    hd, qpg = cfg.head_dim, gates.q_per_group
    hid = torch.nonzero(gates.hidden.detach() > 0.5).flatten()
    mlp = [torch.nonzero(g > 0.5).flatten() for g in gates.mlp.detach()]
    grp = [torch.nonzero(g > 0.5).flatten() for g in gates.heads.detach()]
    if len({len(m) for m in mlp}) != 1 or len({len(g) for g in grp}) != 1:
        raise ValueError("compaction needs the same number of MLP neurons and heads in every layer")

    def head_rows(groups: torch.Tensor, per_group: int) -> torch.Tensor:
        return (groups[:, None] * per_group * hd + torch.arange(per_group * hd, device=groups.device)).flatten()

    new_cfg = copy.deepcopy(cfg)
    new_cfg.hidden_size = len(hid)
    new_cfg.intermediate_size = len(mlp[0])
    new_cfg.num_key_value_heads = len(grp[0])
    new_cfg.num_attention_heads = len(grp[0]) * qpg
    new_cfg.head_dim = hd
    small = AutoModelForCausalLM.from_config(new_cfg, dtype=model.dtype).to(model.device).eval()

    src, dst = model.model, small.model
    dst.embed_tokens.weight.copy_(src.embed_tokens.weight[:, hid])
    dst.norm.weight.copy_(src.norm.weight[hid])
    for i, (a, b) in enumerate(zip(src.layers, dst.layers)):
        q_rows, kv_rows = head_rows(grp[i], qpg), head_rows(grp[i], 1)
        b.input_layernorm.weight.copy_(a.input_layernorm.weight[hid])
        b.post_attention_layernorm.weight.copy_(a.post_attention_layernorm.weight[hid])
        b.self_attn.q_proj.weight.copy_(a.self_attn.q_proj.weight[q_rows][:, hid])
        b.self_attn.k_proj.weight.copy_(a.self_attn.k_proj.weight[kv_rows][:, hid])
        b.self_attn.v_proj.weight.copy_(a.self_attn.v_proj.weight[kv_rows][:, hid])
        b.self_attn.o_proj.weight.copy_(a.self_attn.o_proj.weight[hid][:, q_rows])
        b.self_attn.q_norm.weight.copy_(a.self_attn.q_norm.weight)
        b.self_attn.k_norm.weight.copy_(a.self_attn.k_norm.weight)
        b.mlp.gate_proj.weight.copy_(a.mlp.gate_proj.weight[mlp[i]][:, hid])
        b.mlp.up_proj.weight.copy_(a.mlp.up_proj.weight[mlp[i]][:, hid])
        b.mlp.down_proj.weight.copy_(a.mlp.down_proj.weight[hid][:, mlp[i]])
    small.tie_weights()
    return small


def count_params(cfg) -> int:
    """Parameters of a dense Qwen3 with this config (tied embeddings)."""
    h, hd = cfg.hidden_size, cfg.head_dim
    attn = h * cfg.num_attention_heads * hd * 2 + 2 * h * cfg.num_key_value_heads * hd + 2 * hd
    return cfg.vocab_size * h + cfg.num_hidden_layers * (attn + 3 * h * cfg.intermediate_size + 2 * h) + h

"""Student model shapes for distillation from scratch (TASKS 3C).

Qwen3 architecture with tied embeddings. All students share one 8k vocabulary, so they
train together on the same batches with a single teacher pass per batch. 8k is small
enough for the 1M student (a 32k embedding table alone would exceed 1M parameters).
"""

from dataclasses import asdict, dataclass

PAD_TO = 64


@dataclass(frozen=True)
class Shape:
    vocab: str            # tokenizer dir name under models/
    vocab_size: int       # base tokens (without <|endoftext|>)
    hidden: int
    layers: int
    mlp: int
    heads: int
    kv_heads: int
    head_dim: int
    lr: float             # peak learning rate: smaller models tolerate larger steps

    def padded_vocab(self) -> int:
        return -(-(self.vocab_size + 1) // PAD_TO) * PAD_TO

    def params(self) -> int:
        h, hd = self.hidden, self.head_dim
        attn = 2 * h * self.heads * hd + 2 * h * self.kv_heads * hd + 2 * hd
        return self.padded_vocab() * h + self.layers * (attn + 3 * h * self.mlp + 2 * h) + h

    def config(self, eot_id: int):
        from transformers import Qwen3Config

        return Qwen3Config(vocab_size=self.padded_vocab(), hidden_size=self.hidden, num_hidden_layers=self.layers,
                           intermediate_size=self.mlp, num_attention_heads=self.heads,
                           num_key_value_heads=self.kv_heads, head_dim=self.head_dim, max_position_embeddings=4096,
                           rope_theta=1_000_000.0, tie_word_embeddings=True, bos_token_id=eot_id, eos_token_id=eot_id)

    def describe(self) -> dict:
        return {**asdict(self), "params": self.params()}


SHAPES = {
    "100M": Shape("vocab-8k-tail", 8192, 640, 22, 1792, 10, 2, 64, 3e-4),
    "50M": Shape("vocab-8k-tail", 8192, 512, 16, 1408, 8, 2, 64, 6e-4),
    "10M": Shape("vocab-8k-tail", 8192, 256, 12, 704, 4, 2, 64, 1e-3),
    "5M": Shape("vocab-8k-tail", 8192, 192, 10, 512, 3, 1, 64, 1.5e-3),
    "1M": Shape("vocab-8k-tail", 8192, 64, 10, 192, 2, 1, 32, 2e-3),
}

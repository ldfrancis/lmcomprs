"""Test-time fine-tuning (TTFT): the compressor fine-tunes the model on the input and
stores the adapted weights in the file; the decoder needs only the model's config and
tokenizer. Uses a tiny random Qwen3 and the tiny BPE from test_distill, so it runs in
the fast suite (CPU)."""

import struct
import zlib

import numpy as np
import pytest
import torch

from conftest import TEXT_CASES
from lmc import codec, container
from lmc.container import FormatError
from lmc.predictors import build_predictor
from lmc.ttft import TTFTConfig, make_windows, pack_weights, unpack_weights, untied
from test_distill import _hf, tiny_bpe  # noqa: F401  (fixture)

DATA = b"".join(TEXT_CASES[k] for k in ("ascii", "wiki markup", "2-byte utf8", "CRLF and tabs")) * 12
CFG = TTFTConfig(epochs=1, lr=1e-2, seq=64, batch_tokens=64 * 16, micro_batch=16)


@pytest.fixture(scope="module")
def model_dir(tiny_bpe, tmp_path_factory):  # noqa: F811
    from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast, Qwen3Config

    d = tmp_path_factory.mktemp("ttft_model")
    _hf(tiny_bpe, d)
    PreTrainedTokenizerFast(tokenizer_file=str(d / "tokenizer.json")).save_pretrained(d)
    n = len(tiny_bpe["model"]["vocab"]) + 1
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=-(-n // 8) * 8, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                      num_attention_heads=2, num_key_value_heads=1, head_dim=8, max_position_embeddings=256,
                      tie_word_embeddings=True)
    AutoModelForCausalLM.from_config(cfg, dtype=torch.float32).save_pretrained(d)
    return d


def _pred(model_dir, weights: bytes = b""):
    return build_predictor("hf:" + str(model_dir), ctx_window=32, threads=1, device="cpu", dtype="bfloat16",
                           weights=weights)


def _adapt(pred, ids):
    return pred.adapt(ids, CFG)


def test_windows_cover_every_token_once():
    ids = np.arange(10, 10 + 150)
    x, y = make_windows(ids, 64, start_id=7)
    assert x.shape == y.shape == (3, 64)
    assert y[y >= 0].tolist() == ids.tolist()
    assert (x[:, 0] == 7).all() and (x[:, 1:][y[:, 1:] >= 0] == y[:, :-1][y[:, 1:] >= 0]).all()


def test_weights_pack_roundtrip_drops_tied_copy():
    emb = torch.randn(10, 4)
    state = untied({"embed.weight": emb, "norm.weight": torch.ones(4), "lm_head.weight": emb})
    assert list(state) == ["embed.weight", "norm.weight"]
    back = unpack_weights(pack_weights(state, torch.bfloat16))
    assert set(back) == set(state) and back["embed.weight"].dtype == torch.bfloat16
    assert torch.equal(back["embed.weight"], emb.to(torch.bfloat16))


def test_ttft_roundtrip_without_pretrained_weights(model_dir):
    """The file carries the fine-tuned weights; the decoder rebuilds the model from the
    config and those weights alone (the pretrained weights file is moved away first)."""
    blob, stats = codec.compress(DATA, _pred(model_dir), n_streams=4, adapt=_adapt)
    h, _ = container.unpack(blob)
    assert stats.mode == container.MODE_MODEL and h.weights and stats.weights_len == len(h.weights)
    blob2, _ = codec.compress(DATA, _pred(model_dir), n_streams=4, adapt=_adapt)
    assert blob2 == blob, "R5: fine-tuning + coding is reproducible on the same machine"

    (model_dir / "model.safetensors").rename(model_dir / "away.safetensors")
    try:
        assert codec.decompress(blob) == DATA
    finally:
        (model_dir / "away.safetensors").rename(model_dir / "model.safetensors")


def test_ttft_improves_the_model(model_dir):
    _, base = codec.compress(DATA, _pred(model_dir), n_streams=4)
    _, tuned = codec.compress(DATA, _pred(model_dir), n_streams=4, adapt=_adapt)
    assert tuned.ideal_bits < 0.9 * base.ideal_bits


def _replace_weights(blob: bytes, weights: bytes) -> bytes:
    h, payload = container.unpack(blob)
    h.weights = weights
    return container.pack(h, payload)


def test_damaged_weights_are_rejected(model_dir):
    blob, _ = codec.compress(DATA, _pred(model_dir), n_streams=4, adapt=_adapt)
    h, payload = container.unpack(blob)
    start = blob.index(h.weights)
    bad = bytearray(blob)
    bad[start + len(h.weights) // 2] ^= 0x10
    with pytest.raises(FormatError, match="weights"):
        container.unpack(bytes(bad))                     # CRC
    with pytest.raises(FormatError):
        codec.decompress(_replace_weights(blob, b"not weights"))   # valid CRC, not loadable
    other = pack_weights({k: v * 0 for k, v in unpack_weights(h.weights).items()}, torch.bfloat16)
    with pytest.raises(FormatError, match="different model"):
        codec.decompress(_replace_weights(blob, other))  # loadable, but not the weights it was coded with


def test_version_2_files_still_decode():
    data = b"stored data"
    blob, _ = codec.compress(data, lambda: build_predictor("order0"))
    h, payload = container.unpack(blob)
    head = blob[: blob.index(payload) - 4 - 12 - 12]            # up to and including tokenizer_fp
    v2 = bytearray(head + struct.pack("<QI", len(payload), zlib.crc32(payload)))
    v2[4] = 2
    v2 += struct.pack("<I", zlib.crc32(bytes(v2))) + payload
    assert codec.decompress(bytes(v2)) == data


def test_cli_rejects_ttft_without_lm(cli, tmp_path):
    src = tmp_path / "in.txt"
    src.write_bytes(DATA)
    r = cli("compress", "--model", "order0", "--ttft-epochs", "1", src, tmp_path / "out.lmc")
    assert r.returncode == 1 and b"--ttft-epochs" in r.stderr

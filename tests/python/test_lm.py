"""LM path: lossless tokenizer (R3), round trips (R1), determinism across processes (R5),
setting mismatches rejected (R7). Marked `lm` (CPU) or `gpu` (CUDA)."""

import numpy as np
import pytest

from conftest import TEXT_CASES
from lmc import codec
from lmc.container import FormatError
from lmc.predictors import build_predictor


@pytest.fixture(scope="module")
def tokenizer(lm_model):
    from transformers import AutoTokenizer

    from lmc.tokenizer import ByteBPETokenizer

    hf = AutoTokenizer.from_pretrained(lm_model)
    return hf, ByteBPETokenizer(hf)


@pytest.mark.lm
@pytest.mark.parametrize("name", TEXT_CASES)
def test_tokenizer_is_lossless(tokenizer, name):
    """No normalisation, no special-token parsing, no whitespace cleanup (R3)."""
    _, tok = tokenizer
    data = TEXT_CASES[name]
    ids = tok.encode(data)
    assert ids.dtype == np.int32 and (len(ids) == 0 or ids.max() < tok.vocab_size)
    assert tok.decode(ids) == data


@pytest.mark.lm
def test_tokenizer_matches_hf_on_plain_text(tokenizer, enwik8_sample):
    hf, tok = tokenizer
    text = enwik8_sample[:50_000]
    assert tok.encode(text).tolist() == hf.encode(text.decode(), add_special_tokens=False)


@pytest.mark.lm
def test_tokenizer_rejects_non_utf8(tokenizer):
    with pytest.raises(UnicodeDecodeError):
        tokenizer[1].encode(b"\xff\xfe")


@pytest.mark.lm
def test_tokenizer_enwik8_sample_roundtrip(tokenizer, enwik8_sample):
    _, tok = tokenizer
    assert tok.decode(tok.encode(enwik8_sample)) == enwik8_sample


def _lm_roundtrip_across_processes(cli, tmp_path, model, device):
    src = tmp_path / "in.txt"
    src.write_bytes(TEXT_CASES["wiki markup"] + TEXT_CASES["3-byte utf8"])
    opts = ["--model", model, "--device", device, "--ctx", "32", "--streams", "3"]
    for name in ("a.lmc", "b.lmc"):
        r = cli("compress", *opts, src, tmp_path / name, timeout=900)
        assert r.returncode == 0, r.stderr.decode()
    assert (tmp_path / "a.lmc").read_bytes() == (tmp_path / "b.lmc").read_bytes(), "R5: same input, same file"
    r = cli("decompress", tmp_path / "a.lmc", tmp_path / "out.txt", timeout=900)
    assert r.returncode == 0, r.stderr.decode()
    assert (tmp_path / "out.txt").read_bytes() == src.read_bytes()
    assert (tmp_path / "a.lmc").stat().st_size < src.stat().st_size


@pytest.mark.lm
def test_lm_roundtrip_across_processes_cpu(cli, tmp_path, lm_model):
    """Separate processes, 3 streams, ctx 32 so the window is rebuilt many times."""
    _lm_roundtrip_across_processes(cli, tmp_path, lm_model, "cpu")


@pytest.mark.gpu
def test_lm_roundtrip_across_processes_cuda(cli, tmp_path, lm_model):
    import torch

    if not torch.cuda.is_available():
        pytest.skip("no CUDA GPU")
    _lm_roundtrip_across_processes(cli, tmp_path, lm_model, "cuda")


@pytest.mark.lm
def test_lm_rejects_different_settings(lm_model):
    data = TEXT_CASES["ascii"][:400]
    blob, _ = codec.compress(data, build_predictor("hf:" + lm_model, 32, 8, "cpu", "bfloat16"), n_streams=2)
    with pytest.raises(FormatError):
        codec.decompress(blob, build_predictor("hf:" + lm_model, 32, 8, "cpu", "float32"))
    with pytest.raises(FormatError):
        codec.decompress(blob, build_predictor("hf:" + lm_model, 64, 8, "cpu", "bfloat16"))


@pytest.mark.lm
def test_lm_empty_and_one_byte(lm_model):
    pred = build_predictor("hf:" + lm_model, 32, 8, "cpu", "bfloat16")
    for data in (b"", b"a", "é".encode()):
        blob, _ = codec.compress(data, pred)
        assert codec.decompress(blob, pred) == data


@pytest.mark.lm
def test_lm_softmax_precision_files_decode(lm_model, enwik8_sample):
    """float32 softmax is the default; files written with the float64 softmax (predictor
    version 3) still decode with a default-built decoder, which switches precision to match."""
    data = enwik8_sample[:3000]
    blobs = {}
    for sd in ("float32", "float64"):
        pred = build_predictor("hf:" + lm_model, 32, 8, "cpu", "float32", softmax_dtype=sd)
        assert pred.softmax_dtype == sd
        blobs[sd], stats = codec.compress(data, pred, n_streams=2)
        assert stats.mode == 1
    assert blobs["float32"] != blobs["float64"], "the two precisions are different formats"
    assert build_predictor("hf:" + lm_model, 32, 8, "cpu", "float32").softmax_dtype == "float32"
    for blob in blobs.values():
        assert codec.decompress(blob) == data
        assert codec.decompress(blob, build_predictor("hf:" + lm_model, 32, 8, "cpu", "float32")) == data

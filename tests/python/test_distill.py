"""Structured-sparsity distillation: gates, compaction, scheduler, vocabulary pruning.

Uses a tiny random Qwen3 and a tiny trained byte-level BPE, so it runs in the fast suite.
"""

import json

import numpy as np
import pytest
import torch

from conftest import TEXT_CASES
from lmc.distill.dst import Schedule, StructuredDST
from lmc.distill.student import attach_gates, compact, count_params, slice_vocab


def tiny_model(vocab: int = 300, seed: int = 0):
    from transformers import AutoModelForCausalLM, Qwen3Config

    torch.manual_seed(seed)
    cfg = Qwen3Config(vocab_size=vocab, hidden_size=64, intermediate_size=96, num_hidden_layers=3,
                      num_attention_heads=8, num_key_value_heads=4, head_dim=16, max_position_embeddings=256,
                      tie_word_embeddings=True)
    m = AutoModelForCausalLM.from_config(cfg, dtype=torch.float32).eval()
    for p in m.parameters():  # random RMSNorm weights too, so masking bugs can't hide behind ones
        p.data.normal_(0, 0.5 if p.ndim == 1 else 0.05)
    m.tie_weights()
    return m


def _random_uniform_masks(gates, n_hidden: int, n_mlp: int, n_groups: int, seed: int = 1):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        gates.hidden.zero_()
        gates.hidden[torch.randperm(gates.hidden.numel(), generator=g)[:n_hidden]] = 1
        for row in gates.mlp:
            row.zero_(); row[torch.randperm(row.numel(), generator=g)[:n_mlp]] = 1
        for row in gates.heads:
            row.zero_(); row[torch.randperm(row.numel(), generator=g)[:n_groups]] = 1


IDS = torch.randint(0, 300, (2, 40), generator=torch.Generator().manual_seed(3))


def test_gates_all_on_leave_model_unchanged():
    ref, m = tiny_model(), tiny_model()
    attach_gates(m)
    with torch.no_grad():
        assert torch.allclose(ref(IDS).logits, m(IDS).logits, atol=1e-5)


@pytest.mark.parametrize("n_hidden,n_mlp,n_groups", [(64, 96, 4), (32, 48, 2), (17, 5, 1), (48, 96, 3)])
def test_masked_model_equals_compacted_model(n_hidden, n_mlp, n_groups):
    m = tiny_model()
    gates = attach_gates(m)
    _random_uniform_masks(gates, n_hidden, n_mlp, n_groups)
    small = compact(m, gates)
    assert small.config.hidden_size == n_hidden and small.config.intermediate_size == n_mlp
    assert small.config.num_key_value_heads == n_groups and small.config.num_attention_heads == 2 * n_groups
    with torch.no_grad():
        assert torch.allclose(m(IDS).logits, small(IDS).logits, atol=1e-4)
    assert sum(p.numel() for p in small.parameters()) == count_params(small.config)


def test_compacted_model_saves_and_reloads(tmp_path):
    from transformers import AutoModelForCausalLM

    m = tiny_model()
    gates = attach_gates(m)
    _random_uniform_masks(gates, 32, 48, 2)
    small = compact(m, gates)
    small.save_pretrained(tmp_path)
    again = AutoModelForCausalLM.from_pretrained(tmp_path, dtype=torch.float32).eval()
    with torch.no_grad():
        assert torch.allclose(small(IDS).logits, again(IDS).logits, atol=1e-6)


def test_compaction_requires_uniform_layers():
    m = tiny_model()
    gates = attach_gates(m)
    with torch.no_grad():
        gates.mlp[0, :10] = 0  # layer 0 now has fewer MLP neurons than the others
    with pytest.raises(ValueError):
        compact(m, gates)


def test_gate_gradients_and_frozen_inactive_units():
    m = tiny_model()
    gates = attach_gates(m)
    _random_uniform_masks(gates, 48, 60, 3)
    m.train()
    out = m(IDS, labels=IDS)
    out.loss.backward()
    for g in gates.tensors().values():
        assert g.grad is not None and torch.isfinite(g.grad).all()
        assert g.grad.abs().sum() > 0
    off = torch.nonzero(gates.mlp[0] < 0.5).flatten()
    assert torch.all(m.model.layers[0].mlp.down_proj.weight.grad[:, off] == 0), "gated-off neurons get no update"


def test_slice_vocab_keeps_selected_logits():
    ref, m = tiny_model(), tiny_model()
    m.config.eos_token_id = 100
    keep = torch.tensor([0, 5, 7, 100, 299, 42])
    slice_vocab(m, keep, pad_to=8)
    assert m.config.eos_token_id == 3, "special-token ids are renumbered into the new vocabulary"
    assert m.config.vocab_size == 8 and m.lm_head.weight.data_ptr() == m.model.embed_tokens.weight.data_ptr()
    ids_new = torch.tensor([[0, 1, 2, 3, 4, 5]])
    with torch.no_grad():
        a = ref(keep[ids_new]).logits[..., keep]
        b = m(ids_new).logits[..., : len(keep)]
    assert torch.allclose(a, b, atol=1e-5)


def test_schedule_shape():
    s = Schedule(start=0, end=100, every=10, alpha=0.3)
    counts = [s.active(t, 1000, 200) for t in range(0, 101, 10)]
    assert counts[0] == 1000 and counts[-1] == 200
    assert all(a >= b for a, b in zip(counts, counts[1:])), "density only decreases"
    assert counts[1] - counts[2] > counts[-2] - counts[-1], "cubic: prunes fast early, gently late"
    assert s.regrow_fraction(0) == pytest.approx(0.3) and s.regrow_fraction(100) == pytest.approx(0.0)
    assert s.is_update(0) and s.is_update(100) and s.is_update(30) and not s.is_update(35) and not s.is_update(110)


def test_dst_reaches_uniform_targets_and_regrows():
    torch.manual_seed(0)
    gates = {"mlp": torch.ones(4, 100, requires_grad=True), "hidden": torch.ones(64, requires_grad=True)}
    dst = StructuredDST(gates, {"mlp": 30, "hidden": 16}, Schedule(start=0, end=200, every=20, alpha=0.3))
    regrown = 0
    for step in range(0, 251):
        for g in gates.values():
            g.grad = torch.rand_like(g)
        dst.accumulate()
        stats = dst.step(step)
        if stats:
            regrown += sum(s["regrown"] for s in stats.values())
            rows = (gates["mlp"] > 0.5).sum(1)
            assert len(set(rows.tolist())) == 1, "every layer keeps the same number of units"
    assert int((gates["mlp"][0] > 0.5).sum()) == 30 and int((gates["hidden"] > 0.5).sum()) == 16
    assert regrown > 0, "RigL-style regrowth happened"
    before = gates["mlp"].clone()
    for g in gates.values():
        g.grad = torch.rand_like(g)
    dst.accumulate()
    assert dst.step(260) is None and torch.equal(before, gates["mlp"]), "masks are fixed after `end`"


def test_dst_regrows_only_part_of_the_inactive_pool():
    """Dense-to-sparse: the inactive pool starts small, so regrowth must not swap all of it back."""
    gates = {"mlp": torch.ones(2, 1000, requires_grad=True)}
    dst = StructuredDST(gates, {"mlp": 100}, Schedule(start=0, end=100, every=10, alpha=0.3))
    gates["mlp"].grad = torch.rand(2, 1000)
    dst.accumulate()
    first = dst.step(0)                      # schedule still dense: nothing to do yet
    for step in (10, 20):
        gates["mlp"].grad = torch.rand(2, 1000)
        dst.accumulate()
        before_inactive = int((gates["mlp"][0] <= 0.5).sum())
        stats = dst.step(step)["mlp"]
        if before_inactive:
            assert stats["regrown"] / 2 <= 0.3 * before_inactive + 1, "regrowth capped by the inactive pool"
    assert first["mlp"]["regrown"] == 0


def test_dst_drops_lowest_scores_first():
    gates = {"mlp": torch.ones(1, 10, requires_grad=True)}
    dst = StructuredDST(gates, {"mlp": 5}, Schedule(start=0, end=0, every=1, alpha=0.0))
    gates["mlp"].grad = torch.arange(10.0).view(1, 10)  # unit i has score i
    dst.accumulate()
    dst.step(0)
    assert torch.equal(gates["mlp"][0] > 0.5, torch.arange(10) >= 5)


# ---------------- vocabulary pruning ----------------

@pytest.fixture(scope="module")
def tiny_bpe(tmp_path_factory):
    """A 700-token byte-level BPE with Qwen's pre-tokenizer, trained on the test texts."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    text = [t.decode() for t in TEXT_CASES.values() if t] * 5
    trainer = trainers.BpeTrainer(vocab_size=700, special_tokens=["<|endoftext|>"],
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tok.train_from_iterator(text, trainer)
    spec = json.loads(tok.to_str())
    # Put <|endoftext|> after the base vocabulary, as in Qwen.
    vocab = spec["model"]["vocab"]
    eot = vocab.pop("<|endoftext|>")
    spec["model"]["vocab"] = {t: (i if i < eot else i - 1) for t, i in vocab.items()}
    spec["added_tokens"] = [dict(spec["added_tokens"][0], id=len(spec["model"]["vocab"]))]
    return spec


def _hf(spec, path):
    from transformers import PreTrainedTokenizerFast

    from lmc.tokenizer import ByteBPETokenizer

    path.mkdir(parents=True, exist_ok=True)
    (path / "tokenizer.json").write_text(json.dumps(spec, ensure_ascii=False))
    return ByteBPETokenizer(PreTrainedTokenizerFast(tokenizer_file=str(path / "tokenizer.json")))


def test_vocab_pruning_is_lossless_and_consistent(tiny_bpe, tmp_path):
    from lmc.distill.vocab import build_pruned_spec, save_tokenizer, select_tokens
    from lmc.tokenizer import ByteBPETokenizer

    teacher = _hf(tiny_bpe, tmp_path / "teacher")
    counts = np.bincount(np.concatenate([teacher.encode(t) for t in TEXT_CASES.values()]),
                         minlength=teacher.vocab_size)
    kept = select_tokens(tiny_bpe, counts, 400)
    assert len(kept) <= 400 and len(kept) > 300
    spec = build_pruned_spec(tiny_bpe, kept)
    save_tokenizer(spec, kept, teacher_eot_id=teacher.vocab_size, out_dir=tmp_path / "student")

    from transformers import AutoTokenizer

    student = ByteBPETokenizer(AutoTokenizer.from_pretrained(tmp_path / "student"))
    assert student.vocab_size == len(kept)
    t_ids = np.load(tmp_path / "student" / "teacher_ids.npy")
    assert len(t_ids) == len(kept) + 1
    for name, data in TEXT_CASES.items():
        ids = student.encode(data)
        assert student.decode(ids) == data, name                     # lossless
        assert teacher.decode(t_ids[ids]) == data, name               # same bytes in the teacher's ids
    all_bytes = bytes(range(256))
    with pytest.raises(UnicodeDecodeError):
        student.encode(all_bytes)                                     # non-UTF-8 handled by stored mode


def test_vocab_pruning_keeps_all_single_bytes(tiny_bpe):
    from lmc.distill.vocab import select_tokens
    from lmc.tokenizer import bytes_to_unicode

    kept = select_tokens(tiny_bpe, np.zeros(1000), 256)
    vocab = tiny_bpe["model"]["vocab"]
    assert sorted(kept) == sorted(vocab[c] for c in bytes_to_unicode().values())
    with pytest.raises(ValueError):
        select_tokens(tiny_bpe, np.zeros(1000), 100)


def test_compacted_student_works_as_lmc_model(tiny_bpe, tmp_path):
    """The saved student directory (weights + pruned tokenizer) is a valid `lmc --model`."""
    from transformers import AutoTokenizer

    from lmc import codec
    from lmc.distill.vocab import build_pruned_spec, save_tokenizer, select_tokens
    from lmc.predictors import build_predictor
    from lmc.tokenizer import ByteBPETokenizer

    teacher_tok = _hf(tiny_bpe, tmp_path / "teacher")
    counts = np.bincount(np.concatenate([teacher_tok.encode(t) for t in TEXT_CASES.values()]),
                         minlength=teacher_tok.vocab_size)
    kept = select_tokens(tiny_bpe, counts, 400)
    out = tmp_path / "student"
    save_tokenizer(build_pruned_spec(tiny_bpe, kept), kept, teacher_tok.vocab_size, out)
    n_vocab = ByteBPETokenizer(AutoTokenizer.from_pretrained(out)).vocab_size + 1

    m = tiny_model(vocab=teacher_tok.vocab_size + 1)
    slice_vocab(m, torch.from_numpy(np.load(out / "teacher_ids.npy")), pad_to=8)
    assert m.config.vocab_size >= n_vocab
    gates = attach_gates(m)
    _random_uniform_masks(gates, 32, 48, 2)
    compact(m, gates).save_pretrained(out)

    data = TEXT_CASES["wiki markup"] + TEXT_CASES["3-byte utf8"]
    pred = build_predictor("hf:" + str(out), ctx_window=32, threads=1, device="cpu", dtype="float32")
    blob, stats = codec.compress(data, pred, n_streams=2)
    assert stats.mode == 1, "coded with the student model, not stored"
    assert codec.decompress(blob, pred) == data


def test_wiki_reader_returns_complete_pages_only(tmp_path):
    """Concatenated bz2 streams (like the multistream dump) plus a cut-off final stream."""
    import bz2

    from lmc.distill.data import iter_wiki_pages

    header = "<mediawiki>\n  <siteinfo>x</siteinfo>\n".encode()
    pages = [f"  <page>\n    <title>T{i} é</title>\n    <text>[[link]] &quot;{i}&quot;</text>\n  </page>\n".encode()
             for i in range(7)]
    streams = [bz2.compress(header), bz2.compress(b"".join(pages[:3])), bz2.compress(b"".join(pages[3:6]))]
    cut = bz2.compress(pages[6])
    path = tmp_path / "dump.bz2"
    path.write_bytes(b"".join(streams) + cut[: len(cut) // 2])
    stats: dict = {}
    docs = [d for batch in iter_wiki_pages(path, stats, batch_pages=2) for d in batch]
    assert len(docs) == 6 and stats["wiki_pages"] == 6, "the cut-off stream is dropped"
    assert docs[0].encode() == header + pages[0], "header travels with the first page"
    assert [d.encode() for d in docs[1:]] == pages[1:6]


def test_ascii_symbol_rule(tiny_bpe):
    from lmc.distill.vocab import ascii_symbol_tokens, select_tokens
    from lmc.tokenizer import bytes_to_unicode

    decode = {c: b for b, c in bytes_to_unicode().items()}
    sym = ascii_symbol_tokens(tiny_bpe)
    vocab = {i: bytes(decode[c] for c in t) for t, i in tiny_bpe["model"]["vocab"].items()}
    assert sym and all(len(vocab[i]) > 1 and not any(chr(b).isalnum() or b >= 128 for b in vocab[i]) for i in sym)
    assert any(vocab[i] == b"[[" for i in sym) or any(b"[[" in vocab[i] for i in sym)
    kept = select_tokens(tiny_bpe, np.zeros(1000), 256 + len(sym) + 20, always_keep=sym)
    assert set(sym) <= set(kept), "always-kept tokens survive even with zero counts"


def test_wiki_title_filter_removes_enwik_articles(tmp_path):
    """C4.2: pages titled like an enwik page are dropped from Wikipedia training data."""
    import bz2

    from lmc.distill.data import iter_wiki_files

    pages = [f"  <page>\n    <title>{t}</title>\n    <text>body</text>\n  </page>\n".encode()
             for t in ("Anarchism", "New article 2026", "Autism", "Another new one")]
    files = []
    for i, chunk in enumerate((pages[:2], pages[2:])):
        f = tmp_path / f"part{i}.bz2"
        f.write_bytes(bz2.compress(b"".join(chunk)))
        files.append(f)
    stats: dict = {}
    docs = [d for b in iter_wiki_files(files, stats, exclude_titles={"Anarchism", "Autism"}, batch_pages=1) for d in b]
    assert [d.split("<title>")[1].split("</title>")[0] for d in docs] == ["New article 2026", "Another new one"]
    assert stats["wiki_pages_excluded_enwik_title"] == 2 and stats["wiki_pages"] == 4


@pytest.mark.parametrize("name", ["100M", "50M", "10M", "5M", "1M"])
def test_student_shapes_build_and_match_targets(name):
    """Each preset builds a valid Qwen3 whose parameter count matches the formula and target."""
    from transformers import AutoModelForCausalLM

    from lmc.distill.shapes import SHAPES

    shape = SHAPES[name]
    m = AutoModelForCausalLM.from_config(shape.config(eot_id=shape.vocab_size), dtype=torch.float32)
    n = sum(p.numel() for p in m.parameters())
    assert n == shape.params()
    target = float(name[:-1]) * 1e6
    assert 0.9 * target <= n <= 1.2 * target
    assert m.config.vocab_size >= shape.vocab_size + 1 and m.config.tie_word_embeddings
    with torch.no_grad():
        assert m(torch.tensor([[0, 1, 2]])).logits.shape[-1] == shape.padded_vocab()


def test_kd_loss_is_zero_for_identical_distributions_and_positive_otherwise():
    from lmc.distill.common import kd_loss

    a = torch.randn(2, 5, 50)
    assert kd_loss(a, a, 1.0).abs() < 1e-6
    assert kd_loss(a, torch.randn(2, 5, 50), 1.0) > 0

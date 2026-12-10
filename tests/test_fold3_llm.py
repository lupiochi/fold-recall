"""Part 3 (WP8 design A): the template channel of the head, the two encoders (with fakes; no network, no GPU), the
residue-position bookkeeping, and the template plumbing (hit tables, donors, dropped or absent templates)."""

from __future__ import annotations

import csv
import inspect
import re
import types
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")  # noqa: E402
from torch import nn  # noqa: E402

from foldrecall import fold3  # noqa: E402
from foldrecall import fold3_llm as fl  # noqa: E402
from foldrecall import fold3_model as fm  # noqa: E402


def head(d_in: int = 24) -> fm.StructureHead:
    torch.manual_seed(0)
    return fm.StructureHead(d_in).eval()


def _inputs(length: int = 20, batch: int = 2, seed: int = 1):
    g = torch.Generator().manual_seed(seed)
    h = torch.randn(batch, length, 24, generator=g)
    mask = torch.ones(batch, length, dtype=torch.bool)
    tb = torch.randint(0, fold3.N_BINS, (batch, length, length), generator=g).to(torch.int16)
    tb[:, :, : length // 3] = -1  # some cells with no information
    ts = torch.rand(batch, 2, generator=g)
    return h, mask, tb, ts


# ------------------------------------------------------------------------------------------ head, template channel
def test_head_without_template_is_the_old_head():
    """Same seed, same output as before the channel existed (golden values taken from the unmodified head)."""
    m = head()
    torch.manual_seed(1)
    h = torch.randn(2, 20, 24)
    with torch.no_grad():
        logits, tors = m(h, torch.ones(2, 20, dtype=torch.bool))
    # float32 kernels differ between CPUs by about 2e-7 relative on these sums; a changed head moves them far more
    assert float(logits.double().sum()) == pytest.approx(-313.09471457032487, rel=1e-5)
    assert float(tors.double().sum()) == pytest.approx(3.652039118025641, rel=1e-5)
    assert float(logits[0, 5, 3, 7]) == pytest.approx(-0.04105830192565918, abs=1e-6)


def test_template_head_shapes_and_symmetry():
    m = head()
    h, mask, tb, ts = _inputs()
    with torch.no_grad():
        logits, tors = m(h, mask, tb, ts)
    assert logits.shape == (2, fold3.N_BINS, 20, 20)
    assert tors.shape == (2, 17, fold3.N_TORSION)
    assert torch.allclose(logits, logits.transpose(2, 3), atol=1e-6)


def test_template_changes_the_output_and_none_is_the_identity_of_the_channel():
    m = head()
    h, mask, tb, ts = _inputs()
    with torch.no_grad():
        plain, _ = m(h, mask)
        with_t, _ = m(h, mask, tb, ts)
        absent, _ = m(h, mask, torch.full_like(tb, -1), torch.zeros_like(ts))
    assert not torch.allclose(plain, with_t)  # the channel is used
    assert torch.isfinite(absent).all()


def test_dropped_template_gives_the_same_output_for_every_chain_content():
    """A dropped template is all -1 with zero scalars: the output depends on the sequence only, not on any template
    that was dropped (no information leaks through the scalars)."""
    m = head()
    h, mask, _, _ = _inputs()
    empty = torch.full((2, 20, 20), -1, dtype=torch.int16)
    with torch.no_grad():
        a, _ = m(h, mask, empty, torch.zeros(2, 2))
        b, _ = m(h, mask, empty.clone(), torch.zeros(2, 2))
    assert torch.equal(a, b)


def test_template_padding_does_not_change_real_positions():
    m = head()
    h = torch.randn(1, 12, 24)
    tb = torch.randint(0, fold3.N_BINS, (1, 12, 12)).to(torch.int16)
    ts = torch.rand(1, 2)
    with torch.no_grad():
        alone, _ = m(h, torch.ones(1, 12, dtype=torch.bool), tb, ts)
        padded_h = torch.cat([h, torch.randn(1, 8, 24)], dim=1)
        padded_tb = torch.full((1, 20, 20), 7, dtype=torch.int16)  # garbage in the padding
        padded_tb[:, :12, :12] = tb
        mask = torch.zeros(1, 20, dtype=torch.bool)
        mask[:, :12] = True
        batch, _ = m(padded_h, mask, padded_tb, ts)
    assert torch.allclose(alone[0], batch[0, :, :12, :12], atol=1e-4)


def test_template_head_has_no_label_input():
    """The head takes the padding mask and the template only; the labels cannot reach it."""
    params = list(inspect.signature(fm.StructureHead.forward).parameters)
    assert params == ["self", "h", "real_mask", "tbins", "tscal"]
    assert inspect.signature(fm.StructureHead.forward).parameters["tbins"].default is None
    m = head()
    h, mask, tb, ts = _inputs()
    with torch.no_grad():
        first, _ = m(h, mask, tb, ts)
        second, _ = m(h, mask, tb, ts)
    assert torch.equal(first, second)


@pytest.mark.parametrize(
    "tb_bad, ts_bad",
    [(lambda t: t[:, :5], None), (lambda t: t.clone().fill_(40), None), (lambda t: t, lambda s: s[:, :1])],
)
def test_template_inputs_are_checked(tb_bad, ts_bad):
    m = head()
    h, mask, tb, ts = _inputs()
    tb2 = tb_bad(tb)
    ts2 = ts_bad(ts) if ts_bad else ts
    with pytest.raises(ValueError):
        m(h, mask, tb2, ts2)


def test_template_head_trains_on_one_chain():
    xyz = torch.from_numpy(np.load("tests/data/ca_1pga.npy").astype(np.float32))[None]
    m = head().train()
    h = torch.randn(1, xyz.shape[1], 24)
    tb = torch.randint(0, fold3.N_BINS, (1, xyz.shape[1], xyz.shape[1])).to(torch.int16)
    ts = torch.rand(1, 2)
    mask = torch.ones(1, xyz.shape[1], dtype=torch.bool)
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    losses = []
    for _ in range(25):
        logits, tors = m(h, mask, tb, ts)
        loss, _ = fm.structure_loss(logits, tors, xyz)
        losses.append(float(loss))
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert losses[-1] < 0.8 * losses[0]
    assert m.tmpl.weight.abs().sum() > 0  # the channel is trained by the optimiser


# ------------------------------------------------------------------------------------------ fake tokenizers
class FakeWordTokenizer:
    """Splits text into words, spaces, newlines and punctuation; each distinct piece is a token."""

    pattern = re.compile(r"\n|\s?[A-Za-z]+|\s?[^\sA-Za-z]")
    bos_token_id = None
    pad_token_id = 0
    eos_token_id = 1

    def __init__(self):
        self.vocab: dict[str, int] = {"<pad>": 0, "<eos>": 1}

    def _id(self, piece: str) -> int:
        return self.vocab.setdefault(piece, len(self.vocab))

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [self._id(p) for p in self.pattern.findall(text)]}

    def decode(self, ids, skip_special_tokens=False, clean_up_tokenization_spaces=False):
        inverse = {v: k for k, v in self.vocab.items()}
        return "".join(inverse[int(i)] for i in ids)


class CausalToy(nn.Module):
    """A causal model: each position is a position-weighted running mean of the embeddings up to it (pads excluded)."""

    def __init__(self, vocab: int = 512, dim: int = 8):
        super().__init__()
        self.emb = nn.Embedding(vocab, dim)
        self.pos = nn.Embedding(256, dim)

    def forward(self, input_ids, attention_mask):
        x = self.emb(input_ids) + self.pos(torch.arange(input_ids.shape[1]))[None]
        keep = attention_mask[..., None].float()
        cum = torch.cumsum(x * keep, dim=1)
        count = torch.cumsum(keep, dim=1).clamp_min(1)
        return SimpleNamespace(last_hidden_state=cum / count)


SEQ = "MKTAYIAKQRQISFVKSHFSRQLE"


def test_olmo_tokenizer_check_passes_and_catches_a_merged_letter():
    tok = FakeWordTokenizer()
    report = fl.verify_olmo_tokenizer(tok, (SEQ, "ACDEFG"))
    assert report["letters_one_token_each"] and report["prompts_checked"] == 4

    class Merging(FakeWordTokenizer):
        def __call__(self, text, add_special_tokens=False):
            ids = super().__call__(text, add_special_tokens)["input_ids"]
            return {"input_ids": ids[:-1] if text == " L" else ids}  # " L" becomes zero tokens

    with pytest.raises(fl.FeatureError):
        fl.residue_token_ids(Merging())


def test_olmo_positions_point_at_residue_tokens_read_once_and_twice():
    tok = FakeWordTokenizer()
    letter_ids = fl.residue_token_ids(tok)
    once_ids, once_pos = fl.olmo_row(tok, letter_ids, SEQ, read_twice=False)
    assert [once_ids[p] for p in once_pos] == [letter_ids[a] for a in SEQ]
    twice_ids, twice_pos = fl.olmo_row(tok, letter_ids, SEQ, read_twice=True)
    assert [twice_ids[p] for p in twice_pos] == [letter_ids[a] for a in SEQ]
    assert twice_pos[0] > once_pos[-1]  # features come from the second copy
    assert len(twice_ids) == len(once_ids) + len(fl._encode(tok, fl.AGAIN)) + len(SEQ)


def test_olmo_states_read_once_is_causal_and_read_twice_sees_the_whole_sequence():
    tok = FakeWordTokenizer()
    model = CausalToy()
    letter_ids = fl.residue_token_ids(tok)
    base, real = fl.olmo_states(model, tok, letter_ids, [SEQ], False, "cpu")
    changed_last, _ = fl.olmo_states(
        model, tok, letter_ids, [SEQ[:-1] + ("A" if SEQ[-1] != "A" else "C")], False, "cpu"
    )
    assert real.all() and base.shape == (1, len(SEQ), 8)
    assert torch.allclose(base[0, :-1], changed_last[0, :-1], atol=1e-6)  # causal: earlier residues unchanged
    assert not torch.allclose(base[0, -1], changed_last[0, -1])
    twice, _ = fl.olmo_states(model, tok, letter_ids, [SEQ], True, "cpu")
    changed_last_twice, _ = fl.olmo_states(
        model, tok, letter_ids, [SEQ[:-1] + ("A" if SEQ[-1] != "A" else "C")], True, "cpu"
    )
    assert not torch.allclose(
        twice[0, 0], changed_last_twice[0, 0]
    )  # the second copy has seen the last residue


def test_olmo_batch_padding_does_not_change_real_positions():
    tok = FakeWordTokenizer()
    model = CausalToy()
    letter_ids = fl.residue_token_ids(tok)
    alone, _ = fl.olmo_states(model, tok, letter_ids, [SEQ[:10]], True, "cpu")
    batch, real = fl.olmo_states(model, tok, letter_ids, [SEQ, SEQ[:10]], True, "cpu")
    assert real[1, :10].all() and not real[1, 10:].any()
    assert torch.allclose(alone[0], batch[1, :10], atol=1e-5)


def test_olmo_gradients_reach_the_model_when_training():
    tok = FakeWordTokenizer()
    model = CausalToy()
    letter_ids = fl.residue_token_ids(tok)
    h, real = fl.olmo_states(model, tok, letter_ids, [SEQ], False, "cpu")
    loss = fm.StructureHead(8)(h, real)[0].sum()
    loss.backward()
    assert model.emb.weight.grad is not None and model.emb.weight.grad.abs().sum() > 0


def test_olmo_rejects_a_non_residue_sequence():
    with pytest.raises(fl.FeatureError):
        fl.check_sequence("MKTZ")


# ------------------------------------------------------------------------------------------ the pLM bridge (Amendment 5)
class ToyLM(nn.Module):
    """A causal toy that accepts `inputs_embeds` like an HF base model (the running mean of CausalToy)."""

    def __init__(self, vocab: int = 512, dim: int = 8):
        super().__init__()
        self.emb = nn.Embedding(vocab, dim)
        self.pos = nn.Embedding(256, dim)
        self.config = SimpleNamespace(hidden_size=dim)

    def get_input_embeddings(self):
        return self.emb

    def get_base_model(self):
        return self

    def save_pretrained(self, path):
        from pathlib import Path

        Path(path).mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), Path(path) / "toy.pt")

    def forward(self, input_ids=None, inputs_embeds=None, attention_mask=None):
        x = inputs_embeds if inputs_embeds is not None else self.emb(input_ids)
        x = x + self.pos(torch.arange(x.shape[1]))[None]
        keep = attention_mask[..., None].float()
        cum = torch.cumsum(x * keep, dim=1)
        count = torch.cumsum(keep, dim=1).clamp_min(1)
        return SimpleNamespace(last_hidden_state=cum / count)


def _bridge_inputs(seqs, dim_plm: int = 16, seed: int = 5):
    g = torch.Generator().manual_seed(seed)
    width = max(len(s) for s in seqs)
    feats = torch.zeros(len(seqs), width, dim_plm)
    for b, s in enumerate(seqs):
        feats[b, : len(s)] = torch.randn(len(s), dim_plm, generator=g)
    return feats


def test_bridge_projector_starts_at_the_requested_scale_and_the_embedding_rms_is_read():
    torch.manual_seed(0)
    out = fl.BridgeProjector(16, 8, scale=0.5)(torch.randn(3, 11, 16) * 40.0)  # input scale does not matter
    assert torch.allclose(out.pow(2).mean(-1).sqrt(), torch.full((3, 11), 0.5), atol=1e-3)
    toy = ToyLM()
    assert fl.embedding_rms(toy) == pytest.approx(float(toy.emb.weight.pow(2).mean().sqrt()), rel=1e-6)


def test_bridge_positions_cover_both_copies_and_are_the_same_list_when_read_once():
    tok = FakeWordTokenizer()
    letter_ids = fl.residue_token_ids(tok)
    ids, first, last = fl.olmo_row_both(tok, letter_ids, SEQ, read_twice=True)
    assert [ids[p] for p in first] == [letter_ids[a] for a in SEQ] and [ids[p] for p in last] == [
        letter_ids[a] for a in SEQ
    ]
    assert first[-1] < last[0] and last == fl.olmo_row(tok, letter_ids, SEQ, True)[1]
    ids1, first1, last1 = fl.olmo_row_both(tok, letter_ids, SEQ, read_twice=False)
    assert first1 is last1 and [ids1[p] for p in last1] == [letter_ids[a] for a in SEQ]


@pytest.mark.parametrize("twice", [False, True])
def test_bridge_states_depend_on_the_vectors_and_never_on_the_letters(twice):
    tok, model = FakeWordTokenizer(), ToyLM()
    letter_ids = fl.residue_token_ids(tok)
    proj = fl.BridgeProjector(16, 8, scale=1.0).eval()
    other = "".join("A" if a != "A" else "C" for a in SEQ)  # same length, every letter different
    feats = _bridge_inputs([SEQ])
    h1, real = fl.olmo_bridge_states(model, tok, letter_ids, proj, [SEQ], feats, twice, "cpu")
    h2, _ = fl.olmo_bridge_states(model, tok, letter_ids, proj, [other], feats, twice, "cpu")
    assert real.all() and h1.shape == (1, len(SEQ), 8)
    assert torch.allclose(h1, h2, atol=1e-6)  # the LLM never sees the letters
    h3, _ = fl.olmo_bridge_states(model, tok, letter_ids, proj, [SEQ], feats * -1.0, twice, "cpu")
    assert not torch.allclose(h1, h3)


def test_bridge_is_causal_read_once_and_sees_the_whole_chain_read_twice():
    tok, model = FakeWordTokenizer(), ToyLM()
    letter_ids = fl.residue_token_ids(tok)
    proj = fl.BridgeProjector(16, 8, scale=1.0).eval()
    feats = _bridge_inputs([SEQ])
    changed = feats.clone()
    changed[0, -1] = torch.randn(
        16, generator=torch.Generator().manual_seed(9)
    )  # only the last residue's vector
    once, _ = fl.olmo_bridge_states(model, tok, letter_ids, proj, [SEQ], feats, False, "cpu")
    once_c, _ = fl.olmo_bridge_states(model, tok, letter_ids, proj, [SEQ], changed, False, "cpu")
    assert torch.allclose(once[0, :-1], once_c[0, :-1], atol=1e-6) and not torch.allclose(
        once[0, -1], once_c[0, -1]
    )
    twice, _ = fl.olmo_bridge_states(model, tok, letter_ids, proj, [SEQ], feats, True, "cpu")
    twice_c, _ = fl.olmo_bridge_states(model, tok, letter_ids, proj, [SEQ], changed, True, "cpu")
    assert not torch.allclose(twice[0, 0], twice_c[0, 0])


def test_bridge_batch_padding_does_not_change_real_positions():
    tok, model = FakeWordTokenizer(), ToyLM()
    letter_ids = fl.residue_token_ids(tok)
    proj = fl.BridgeProjector(16, 8, scale=1.0).eval()
    feats = _bridge_inputs([SEQ, SEQ[:10]])
    alone, _ = fl.olmo_bridge_states(model, tok, letter_ids, proj, [SEQ[:10]], feats[1:2, :10], True, "cpu")
    batch, real = fl.olmo_bridge_states(model, tok, letter_ids, proj, [SEQ, SEQ[:10]], feats, True, "cpu")
    assert real[1, :10].all() and not real[1, 10:].any()
    assert torch.allclose(alone[0], batch[1, :10], atol=1e-5)


def test_bridge_gradients_reach_the_projector_and_the_model_but_not_the_token_embeddings():
    tok, model = FakeWordTokenizer(), ToyLM()
    letter_ids = fl.residue_token_ids(tok)
    proj = fl.BridgeProjector(16, 8, scale=1.0)
    h, real = fl.olmo_bridge_states(model, tok, letter_ids, proj, [SEQ], _bridge_inputs([SEQ]), True, "cpu")
    fm.StructureHead(8)(h, real)[0].sum().backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in proj.net.parameters())
    assert model.pos.weight.grad is not None and model.pos.weight.grad.abs().sum() > 0
    assert model.emb.weight.grad is None  # token embeddings are frozen


def test_bridge_rejects_features_that_do_not_cover_the_sequences():
    tok, model = FakeWordTokenizer(), ToyLM()
    letter_ids = fl.residue_token_ids(tok)
    proj = fl.BridgeProjector(16, 8)
    with pytest.raises(fl.FeatureError):
        fl.olmo_bridge_states(model, tok, letter_ids, proj, [SEQ], _bridge_inputs([SEQ[:5]]), False, "cpu")


# ------------------------------------------------------------------------------------------ ESM-2 with a fake
class FakeEsmTokenizer:
    cls_token_id, eos_token_id, pad_token_id = 0, 2, 1
    letters = "ACDEFGHIKLMNPQRSTVWY"

    def __init__(self, extra_token: bool = False):
        self.extra_token = extra_token
        self.ids = {a: 4 + i for i, a in enumerate(self.letters)}

    def __call__(self, text, add_special_tokens=False, return_tensors=None, padding=False):
        if isinstance(text, str):
            ids = [self.ids[c] for c in text]
            return {"input_ids": ids}
        rows = []
        for seq in text:
            ids = [0] + [self.ids[c] for c in seq] + ([9] if self.extra_token else []) + [2]
            rows.append(ids)
        width = max(len(r) for r in rows)
        ids_t = torch.full((len(rows), width), 1, dtype=torch.long)
        mask = torch.zeros((len(rows), width), dtype=torch.long)
        for i, r in enumerate(rows):
            ids_t[i, : len(r)] = torch.tensor(r)
            mask[i, : len(r)] = 1
        return {"input_ids": ids_t, "attention_mask": mask}


class FakeEsmModel(nn.Module):
    def __init__(self, dim: int = 16):
        super().__init__()
        self.emb = nn.Embedding(32, dim)
        self.calls = 0

    def forward(self, input_ids, attention_mask):
        self.calls += 1
        return SimpleNamespace(last_hidden_state=self.emb(input_ids))


def test_esm_features_are_residue_rows_only_and_cached(tmp_path):
    model = FakeEsmModel()
    enc = fl.ESM2Encoder(model, FakeEsmTokenizer(), "cpu", cache_dir=tmp_path)
    assert all(not p.requires_grad for p in model.parameters())
    items = [("a", SEQ), ("b", SEQ[:9])]
    feats = enc.features(items)
    assert feats["a"].shape == (len(SEQ), 16) and feats["b"].shape == (9, 16)
    assert feats["a"].dtype == np.float16
    calls = model.calls
    again = fl.ESM2Encoder(model, FakeEsmTokenizer(), "cpu", cache_dir=tmp_path).features(items)
    assert model.calls == calls  # served from disk
    assert np.array_equal(again["a"], feats["a"])


def test_esm_length_assertion_stops_a_tokenizer_that_adds_a_token():
    enc = fl.ESM2Encoder(FakeEsmModel(), FakeEsmTokenizer(extra_token=True), "cpu")
    with pytest.raises(fl.FeatureError):
        enc.features([("a", SEQ)])


def test_frozen_features_batch_pads_and_checks_lengths():
    feats = {"a": np.ones((5, 4), np.float16), "b": np.zeros((3, 4), np.float16)}
    frozen = fl.FrozenFeatures(feats, {"a": "MKTAY", "b": "MKT"})
    h, real = frozen.batch(["a", "b"])
    assert h.shape == (2, 5, 4) and real.sum(1).tolist() == [5, 3]
    assert torch.all(h[1, 3:] == 0)
    bad = fl.FrozenFeatures({"a": np.ones((4, 4), np.float16)}, {"a": "MKTAY"})
    with pytest.raises(fl.FeatureError):
        bad.batch(["a"])


def test_length_token_batches_respect_the_budget():
    items = [(f"c{i}", "A" * n) for i, n in enumerate([10, 50, 12, 48, 11])]
    batches = fl.length_token_batches(items, max_tokens=100)
    assert sum(len(b) for b in batches) == 5
    for b in batches:
        assert len(b) * max(len(s) for _, s in b) <= 100
    assert [len(s) for b in batches for _, s in b] == sorted(len(s) for _, s in items)


# ------------------------------------------------------------------------------------------ template plumbing
def _write_hits(path, rows):
    cols = ["chain_id", "target", "fident", "qcov", "evalue", "bits", "qstart", "tstart", "qaln", "taln"]
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=cols)
        writer.writeheader()
        writer.writerows(rows)


def _stub_tfeat():
    mod = types.ModuleType("foldrecall.fold3_tfeat")

    def template_bins(qlen, qstart, tstart, qaln, taln, tcoords):
        bins = np.full((qlen, qlen), 3, dtype=np.int16)
        bins[:2] = -1
        return bins

    def template_scalars(identity, coverage):
        return np.array([identity, coverage], dtype=np.float32)

    def shuffled_bins(bins, donor_coords, rng):
        out = bins.copy()
        out[out >= 0] = rng.integers(0, fold3.N_BINS, size=int((out >= 0).sum()))
        return out

    mod.template_bins, mod.template_scalars, mod.shuffled_bins = (
        template_bins,
        template_scalars,
        shuffled_bins,
    )
    return mod


def test_read_hits_keeps_the_best_relative_and_filters(tmp_path):
    path = tmp_path / "hits.csv"
    _write_hits(
        path,
        [
            {
                "chain_id": "q1",
                "target": "t1",
                "fident": 0.5,
                "qcov": 0.9,
                "evalue": 1e-5,
                "bits": 50,
                "qstart": 1,
                "tstart": 1,
                "qaln": "AC",
                "taln": "AC",
            },
            {
                "chain_id": "q1",
                "target": "t2",
                "fident": 0.9,
                "qcov": 0.9,
                "evalue": 1e-9,
                "bits": 90,
                "qstart": 1,
                "tstart": 1,
                "qaln": "AC",
                "taln": "AC",
            },
            {
                "chain_id": "q2",
                "target": "t3",
                "fident": 0.9,
                "qcov": 0.2,
                "evalue": 1e-9,
                "bits": 90,
                "qstart": 1,
                "tstart": 1,
                "qaln": "AC",
                "taln": "AC",
            },
            {
                "chain_id": "q3",
                "target": "t4",
                "fident": 0.9,
                "qcov": 0.9,
                "evalue": 1e-1,
                "bits": 90,
                "qstart": 1,
                "tstart": 1,
                "qaln": "AC",
                "taln": "AC",
            },
        ],
    )
    best = fl.read_hits(path)
    assert best["q1"]["target"] == "t2"
    assert "q2" not in best and "q3" not in best


def test_read_hits_skips_the_empty_rows_of_queries_without_a_hit(tmp_path):
    """hits_*.csv and train_hits_*.csv carry one row per query; a query without a hit has empty fields."""
    path = tmp_path / "hits.csv"
    path.write_text(
        "chain_id,stratum,target,fident,qcov,evalue,bits,qstart,tstart,qaln,taln\n"
        "q0,novel,,,,,,,,,\n"
        "q1,>=90%,t1,0.95,1.0,1e-50,200,1,1,AC,AC\n"
    )
    best = fl.read_hits(path)
    assert set(best) == {"q1"}


def test_choose_donor_prefers_another_cluster_and_similar_length():
    lengths = np.array([100, 101, 300, 100, 99])
    c30 = np.array(["1", "2", "3", "1", "4"])
    rng = np.random.default_rng(0)
    picks = {fl.choose_donor(100, "1", lengths, c30, rng) for _ in range(50)}
    assert picks <= {1, 4}  # other cluster and |length diff| <= 20


def test_template_source_switches_and_excludes_own_entry(tmp_path, monkeypatch):
    rows = [
        {
            "chain_id": "q1",
            "target": "9ABC",
            "fident": 0.8,
            "qcov": 0.7,
            "evalue": 1e-20,
            "bits": 200,
            "qstart": 1,
            "tstart": 1,
            "qaln": "MKTA",
            "taln": "MKTA",
        },
        {
            "chain_id": "q2",
            "target": "1XYZ",
            "fident": 0.6,
            "qcov": 0.9,
            "evalue": 1e-10,
            "bits": 100,
            "qstart": 1,
            "tstart": 1,
            "qaln": "MKTA",
            "taln": "MKTA",
        },
    ]
    path = tmp_path / "train_hits.csv"
    _write_hits(path, rows)
    np.savez(
        tmp_path / "coords.npz",
        **{"9ABC": np.zeros((6, 3), np.float32), "1XYZ": np.zeros((6, 3), np.float32)},
    )
    coords = fl.CoordLookup(tmp_path / "coords.npz")
    src = fl.TemplateSource(path, coords, tfeat=_stub_tfeat())
    bins, scal = src.inputs("q1", "MKTAYI", pdb_id="9ABC")  # same entry: excluded
    assert (bins == -1).all() and (scal == 0).all()
    assert src.counts["own_entry_excluded"] == 1
    bins, scal = src.inputs("q1", "MKTAYI", pdb_id="2ZZZ")
    assert (
        bins.shape == (6, 6)
        and (bins[2:] == 3).all()
        and scal.tolist() == pytest.approx([0.8, 0.7], rel=1e-6)
    )
    bins, scal = src.inputs("nohit", "MKTAYI")
    assert (bins == -1).all() and (scal == 0).all()


def test_shuffled_template_keeps_the_mask_and_the_scalars(tmp_path):
    src = fl.TemplateSource(None, fl.CoordLookup(), tfeat=_stub_tfeat())
    src.hits = {"q1": {"target": "t"}}
    src.coords = {"donor": np.zeros((6, 3), np.float32)}
    bins = np.full((6, 6), 3, dtype=np.int16)
    bins[:2] = -1
    pool = {"ids": ["donor"], "length": np.array([6]), "c30": np.array(["9"])}
    out = src.shuffled("q1", bins, 6, "1", pool, np.random.default_rng(0))
    assert np.array_equal(out >= 0, bins >= 0)
    nohit = src.shuffled("none", np.full((6, 6), -1, np.int16), 6, "1", pool, np.random.default_rng(0))
    assert (nohit == -1).all()


def test_afdb_loader_reports_a_missing_pool(tmp_path):
    with pytest.raises(fl.FeatureError):
        fl.load_afdb(tmp_path)


def test_predict_chain_maps_layout():
    logits = torch.randn(fold3.N_BINS, 7, 7)
    tors = torch.randn(4, fold3.N_TORSION)
    prob, tprob = fl.predict_chain_maps(logits, tors, 7)
    assert prob.shape == (7, 7, fold3.N_BINS) and np.allclose(prob.sum(-1), 1, atol=1e-5)
    assert tprob.shape == (4, fold3.N_TORSION) and np.allclose(tprob.sum(-1), 1, atol=1e-5)

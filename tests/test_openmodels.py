"""The open-weight model arm, tested offline on CPU with tiny models built here.

Nothing is downloaded. The tokenizers are byte-pair models over single characters, with or without a few
merges (so that a space can fuse with the first sequence letter, as real tokenizers do), wrapped with a small
chat template that has a thinking switch. Two kinds of model are used: a random Llama of a few thousand
parameters for the arithmetic, and a rigged one whose next token depends only on the last token, so that the
text it produces is known in advance.
"""

from __future__ import annotations

import json
import math
import random
import struct

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("tokenizers")

from foldrecall import openmodels as om  # noqa: E402
from foldrecall import prompts  # noqa: E402

AA = "ACDEFGHIKLMNPQRSTVWY"
SPECIALS = ["<pad>", "<bos>", "<eos>", "<unk>", "<|im_start|>", "<|im_end|>"]
CHARS = [chr(code) for code in range(32, 127)] + ["\n"]
MERGES = [
    ("Y", "e"),
    ("Ye", "s"),
    (" ", "Yes"),
    ("y", "e"),
    ("ye", "s"),
    (" ", "yes"),
    ("Y", "E"),
    ("YE", "S"),
    ("N", "o"),
    (" ", "No"),
    ("n", "o"),
    (" ", "no"),
    ("N", "O"),
    (" ", "M"),
    ("K", "V"),
]
THINK_TEMPLATE = (
    "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n"
    "{% if enable_thinking is defined and enable_thinking is false %}<think>\n\n</think>\n\n{% endif %}"
    "{% endif %}"
)
PLAIN_TEMPLATE = (
    "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)
SPEC = om.resolve("q06")  # chat model with a thinking switch
BASE = om.resolve("q8b")  # base model
REV = "a" * 40


def make_tokenizer(merges: bool, bos: bool = True, template: str = THINK_TEMPLATE, fuse: bool = True):
    """Characters as tokens, plus the merges if asked. `fuse=False` leaves out the decoder, so that decoding
    joins tokens with spaces and no longer gives back the text."""
    from tokenizers import Tokenizer, decoders, models
    from transformers import PreTrainedTokenizerFast

    vocab = {token: index for index, token in enumerate(SPECIALS + CHARS)}
    rules = MERGES if merges else []
    for left, right in rules:
        vocab.setdefault(left + right, len(vocab))
    core = Tokenizer(models.BPE(vocab=vocab, merges=rules, unk_token="<unk>"))
    if fuse:
        core.decoder = decoders.Fuse()
    names = {"eos_token": "<eos>", "pad_token": "<pad>", "unk_token": "<unk>"}
    if bos:
        names["bos_token"] = "<bos>"
    fast = PreTrainedTokenizerFast(tokenizer_object=core, clean_up_tokenization_spaces=False, **names)
    fast.add_tokens(["<|im_start|>", "<|im_end|>"], special_tokens=True)
    fast.add_tokens(["<think>", "</think>"])  # ordinary tokens, as in Qwen3
    fast.chat_template = template
    return fast


def make_model(vocab_size: int, hidden: int = 16, layers: int = 2, std: float = 0.3):
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size=vocab_size,
        hidden_size=hidden,
        intermediate_size=2 * hidden,
        num_hidden_layers=layers,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=4096,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
        tie_word_embeddings=False,
    )
    model = LlamaForCausalLM(config)
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.dim() >= 2:  # the default 0.02 gives nearly flat logits, which hide bugs
                parameter.normal_(0.0, std)
    return model.eval()


def make_successor_model(tokenizer, successor: dict[str, str], default: str = "<eos>"):
    """A model whose most probable next token is a fixed function of the last token: every layer writes
    zero, embeddings are one-hot, and the output matrix maps each token to its successor."""
    size = len(tokenizer)
    hidden = 4 * ((size + 3) // 4)  # two heads with an even head size, as rotary positions need
    model = make_model(size, hidden=hidden, layers=1)
    token_id = tokenizer.convert_tokens_to_ids
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "norm" in name:
                parameter.fill_(1.0)
            else:
                parameter.zero_()
        model.get_input_embeddings().weight[:, :size] = torch.eye(size)
        head = model.lm_head.weight
        head[token_id(default), :size] = 1.0
        for last, following in successor.items():
            head[:, token_id(last)] = 0.0
            head[token_id(following), token_id(last)] = 1.0
    return model


CHAIN = {a: b for a, b in zip(AA, AA[1:], strict=False)} | {"Y": "\n", "\n": "{", "{": "}", "}": "<eos>"}


@pytest.fixture(scope="module")
def char_tok():
    return make_tokenizer(merges=False)


@pytest.fixture(scope="module")
def bpe_tok():
    return make_tokenizer(merges=True)


@pytest.fixture(scope="module")
def model(bpe_tok):
    return make_model(len(bpe_tok))  # both tokenizers fit: the character one has fewer tokens


@pytest.fixture(scope="module")
def chain_model(char_tok):
    return make_successor_model(char_tok, CHAIN)


def sequences(n: int, seed: int = 1, first: str | None = None) -> list[str]:
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        seq = "".join(rng.choice(AA) for _ in range(rng.randint(40, 72)))
        out.append(seq if first is None else first + seq[1:])
    return out


def hand_ll(model, ids: list[int], first: int) -> float:
    """sum over t >= first of log softmax(logits[t - 1])[ids[t]], written out with no batching."""
    with torch.no_grad():
        logits = model(input_ids=torch.tensor([ids])).logits[0].double()
    logp = torch.log_softmax(logits, dim=-1)
    return float(sum(logp[t - 1, ids[t]] for t in range(first, len(ids))))


# ----------------------------------------------------------------------------------------- registry
def test_registry_is_what_was_asked_for():
    repos = [spec.repo for spec in om.REGISTRY]
    assert repos == [
        "Qwen/Qwen3-0.6B",
        "Qwen/Qwen3-1.7B",
        "Qwen/Qwen3-4B",
        "Qwen/Qwen3-8B",
        "Qwen/Qwen3-14B",
        "Qwen/Qwen3-8B-Base",
        "allenai/OLMo-2-1124-7B",
        "allenai/OLMo-2-1124-7B-Instruct",
        "allenai/OLMo-2-1124-13B-Instruct",
    ]
    tags = [spec.tag for spec in om.REGISTRY]
    assert len(set(tags)) == len(tags) and all(tag.isalnum() and tag.isascii() for tag in tags)
    assert not set(tags) & {"f52", "o55", "s55"}  # the Claude tags of llm.py
    for spec in om.REGISTRY:
        assert om.resolve(spec.tag) is spec and om.resolve(spec.repo) is spec
        assert spec.thinking_switch == (spec.family == "qwen3" and spec.kind == "chat")
        assert om.bytes_needed(spec.params * 1e9) < 46 * 2**30  # bf16 on one L40S, never quantised
    assert [spec.kind for spec in om.REGISTRY].count("base") == 2
    with pytest.raises(om.OpenArmError):
        om.resolve("gpt2")
    with pytest.raises(om.OpenArmError):
        om.check_registry([om.OpenModel("a/b", "bad_tag", "x", 1.0, "chat", False, "4.48.0")])


def test_custom_id_round_trip_and_layout():
    for spec in om.REGISTRY:
        custom_id = om.make_custom_id("nat_1A2B_wt-3", spec.tag, 2)
        assert custom_id == f"m_{spec.tag}_r2_nat_1A2B_wt-3"
        assert om.parse_custom_id(custom_id) == ("nat_1A2B_wt-3", spec.tag, 2, "main")
    for bad in (
        {"tag": "a_b"},
        {"replicate": -1},
        {"replicate": True},
        {"item_id": "a b"},
        {"kind": "probe"},
        {"item_id": "x" * 70},
    ):
        args = {"item_id": "i1", "tag": "q06", "replicate": 1, "kind": "main"} | bad
        with pytest.raises(ValueError):
            om.make_custom_id(**args)
    for bad in ("m_q06_1_x", "p_q06_r1_x", "m_q06_r01_x", "nonsense"):
        with pytest.raises(ValueError):
            om.parse_custom_id(bad)


# ----------------------------------------------------------------------------------------- items
def write_csv(path, header: str, rows: list[str]) -> str:
    path.write_text("\n".join([header, *rows]) + "\n", encoding="utf-8")
    return str(path)


def test_item_reader_reads_the_public_file_and_refuses_labels(tmp_path):
    public = write_csv(tmp_path / "pub.csv", "item_id,seq,length", ["a_1,ACDK,4", "b-2,MKV,3"])
    assert om.read_public_items(public) == [("a_1", "ACDK"), ("b-2", "MKV")]
    for extra in ("kind", "dg", "split", "mutation", "domain"):
        private = write_csv(tmp_path / f"{extra}.csv", f"item_id,seq,length,{extra}", ["a_1,ACDK,4,broken"])
        with pytest.raises(om.OpenArmError, match="private"):
            om.read_public_items(private)
    for row in ("a_1,ACDK,5", "a_1,ACDX,4", "a_1,acdk,4", ",ACDK,4", "a 1,ACDK,4"):
        with pytest.raises(om.OpenArmError):
            om.read_public_items(write_csv(tmp_path / "bad.csv", "item_id,seq,length", [row]))
    with pytest.raises(om.OpenArmError):
        om.read_public_items(write_csv(tmp_path / "dup.csv", "item_id,seq,length", ["a,ACD,3", "a,ACD,3"]))


def test_id_list_gives_ids_only_and_selection_is_strict(tmp_path):
    ids = write_csv(tmp_path / "ids.csv", "item_id,kind,dg", ["b,broken,-2.5", "a,tolerated,3.1"])
    assert om.read_ids(ids) == ["b", "a"]  # other columns never leave the file
    items = [("a", "ACD"), ("b", "MKV"), ("c", "WYY")]
    assert om.select_items(items, ["b", "a"]) == [("a", "ACD"), ("b", "MKV")]
    assert om.select_items(items, None, 2) == [("a", "ACD"), ("b", "MKV")]
    with pytest.raises(om.OpenArmError):
        om.select_items(items, ["zzz"])
    with pytest.raises(om.OpenArmError):
        om.read_ids(write_csv(tmp_path / "noid.csv", "id", ["a"]))


# ----------------------------------------------------------------------------------------- prompt texts
def test_yes_no_wording_is_built_from_the_registered_prompt():
    registered = prompts.render("ACDEFGHIKL")
    context = next(part for part in registered.split("\n\n") if part.startswith("Context:"))
    for needle in (
        "at least 1 kcal/mol",
        "cDNA-display proteolysis",
        "room temperature and pH 7.4",
        'counts as "stably folded"',
    ):
        assert needle in context
    chat, plain = om.render_yn("ACDEFGHIKL", "chat"), om.render_yn("ACDEFGHIKL", "plain")
    for text in (chat, plain):
        assert context in text and "Sequence:\nACDEFGHIKL\n" in text and "(10 residues)" in text
        assert "{n}" not in text and "{seq}" not in text and "p_fold" not in text
    assert chat.endswith(
        "Is this exact sequence stably folded under those conditions? "
        "Answer with exactly one word: Yes or No."
    )
    assert plain.endswith(
        "Question: Is this exact sequence stably folded under those conditions?\nAnswer (Yes or No):"
    )
    assert chat.startswith("You are an expert") and plain.startswith("Below is the amino-acid sequence")
    with pytest.raises(ValueError):
        om.render_yn("ACD EF", "chat")
    with pytest.raises(ValueError):
        om.render_yn("ACD", "other")
    prints = om.fingerprints()
    assert prints["registered_main_sha256"] == prompts.template_sha256("main")
    assert len(prints["yn_chat_sha256"]) == 64 and prints["yn_chat_sha256"] != prints["yn_plain_sha256"]
    assert len(om.code_sha256()) == 64


def test_sequence_text_forms():
    assert om.sequence_text("MKV", "contiguous") == "MKV"
    assert om.sequence_text("MKV", "spaced") == "M K V"
    for bad in ("", "MK V", "mkv", "MKX"):
        with pytest.raises(ValueError):
            om.sequence_text(bad, "contiguous")
    with pytest.raises(ValueError):
        om.sequence_text("MKV", "tabs")


def test_chat_template_thinking_switch(char_tok):
    text = om.chat_text(char_tok, "Hello", thinking_switch=True)
    assert text == "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    assert om.chat_text(char_tok, "Hello", thinking_switch=False).endswith("<|im_start|>assistant\n")
    deaf = make_tokenizer(merges=False, template=PLAIN_TEMPLATE)  # ignores enable_thinking
    with pytest.raises(om.OpenArmError, match="enable_thinking"):
        om.chat_text(deaf, "Hello", thinking_switch=True)
    eater = make_tokenizer(merges=False, template=PLAIN_TEMPLATE.replace("m['content']", "m['content'][:3]"))
    with pytest.raises(om.OpenArmError, match="altered"):
        om.chat_text(eater, "Hello", thinking_switch=False)


# ----------------------------------------------------------------------------------------- S
@pytest.mark.parametrize("bos", [True, False])
def test_sequence_loglik_is_the_hand_computed_sum(model, bos):
    tok = make_tokenizer(merges=False, bos=bos)
    vocab = tok.get_vocab()
    for form in om.SEQ_FORMS:
        for seq in sequences(3):
            body = om.sequence_text(seq, form)
            ids = ([vocab["<bos>"]] if bos else []) + [vocab[char] for char in om.SEQ_PREFIX + body]
            first = len(ids) - len(body)  # one token per character
            result = om.sequence_loglik(model, tok, [seq], form)[0]
            assert result["ll"] == pytest.approx(hand_ll(model, ids, first), abs=1e-4)
            assert result["n_tokens"] == len(body) == (len(seq) if form == "contiguous" else 2 * len(seq) - 1)
            assert (result["context"], result["absorbed"], result["prefix_same"]) == (om.SEQ_PREFIX, "", True)
            assert result["ll"] < -len(body)  # a sum over many tokens, far from a mean


def test_sequence_loglik_is_a_sum_when_token_counts_differ(model, bpe_tok):
    """ "AKVLA" has the merged token "KV" (4 tokens), "AKLLA" has none (5): only the sum is comparable."""
    vocab = bpe_tok.get_vocab()
    prefix = [vocab["<bos>"]] + [vocab[char] for char in om.SEQ_PREFIX]
    cases = {"AKVLA": ["A", "KV", "L", "A"], "AKLLA": ["A", "K", "L", "L", "A"]}
    for seq, tokens in cases.items():
        ids = prefix + [vocab[token] for token in tokens]
        result = om.sequence_loglik(model, bpe_tok, [seq])[0]
        assert result["n_tokens"] == len(tokens)
        assert result["ll"] == pytest.approx(hand_ll(model, ids, len(prefix)), abs=1e-4)
        assert result["absorbed"] == "" and result["prefix_same"]


def test_token_that_straddles_the_boundary_is_scored_and_reported(model, bpe_tok):
    """ " M" fuses the prefix's last space with the first residue. The prefix tokens are then NOT those of
    the prefix alone: the fused token is scored, the model is conditioned on "Protein sequence:" and the
    result says which character was absorbed."""
    vocab = bpe_tok.get_vocab()
    split = om.split_at_boundary(bpe_tok, om.SEQ_PREFIX, "MKVLA")
    context_ids = [vocab["<bos>"]] + [vocab[char] for char in "Protein sequence:"]
    scored_ids = [vocab[token] for token in (" M", "KV", "L", "A")]
    assert list(split.ids) == context_ids + scored_ids and split.first == len(context_ids)
    assert (split.context, split.absorbed, split.prefix_same) == ("Protein sequence:", " ", False)
    assert bpe_tok.decode(split.ids[split.first :]) == " MKVLA"
    result = om.sequence_loglik(model, bpe_tok, ["MKVLA"])[0]
    assert result["ll"] == pytest.approx(hand_ll(model, context_ids + scored_ids, len(context_ids)), abs=1e-4)
    assert result["n_tokens"] == 4 and result["absorbed"] == " " and not result["prefix_same"]
    spaced = om.split_at_boundary(bpe_tok, om.SEQ_PREFIX, "M K V")
    assert [bpe_tok.decode([i]) for i in spaced.ids[spaced.first :]] == [" M", " ", "K", " ", "V"]
    clean = om.split_at_boundary(bpe_tok, om.SEQ_PREFIX, "AKV")  # no merge with "A": a clean boundary
    assert (clean.context, clean.absorbed, clean.prefix_same) == (om.SEQ_PREFIX, "", True)


def test_boundary_needs_something_to_condition_on_and_a_faithful_decoder():
    no_bos = make_tokenizer(merges=True, bos=False)
    assert om.split_at_boundary(no_bos, "x", "MKV").first == 1
    with pytest.raises(om.OpenArmError, match="nothing before it"):
        om.split_at_boundary(no_bos, " ", "MKV")  # " M" would be the very first token
    lossy = make_tokenizer(merges=False, fuse=False)  # decoding joins tokens with spaces
    with pytest.raises(om.OpenArmError, match="could not be verified"):
        om.split_at_boundary(lossy, om.SEQ_PREFIX, "MKV")
    with pytest.raises(ValueError):
        om.split_at_boundary(no_bos, "", "MKV")


@pytest.mark.parametrize("form", om.SEQ_FORMS)
def test_sequence_loglik_does_not_depend_on_the_batch(model, bpe_tok, form):
    seqs = sequences(7, seed=2) + sequences(2, seed=3, first="M")
    alone = [om.sequence_loglik(model, bpe_tok, [seq], form)[0] for seq in seqs]
    together = om.sequence_loglik(model, bpe_tok, seqs, form, batch_size=len(seqs))
    in_threes = om.sequence_loglik(model, bpe_tok, seqs[::-1], form, batch_size=3)[::-1]
    for one, batch, three in zip(alone, together, in_threes, strict=True):
        assert batch["ll"] == pytest.approx(one["ll"], abs=1e-4)
        assert three["ll"] == pytest.approx(one["ll"], abs=1e-4)
        assert batch["n_tokens"] == one["n_tokens"] == three["n_tokens"]
    assert len({round(one["ll"], 3) for one in alone}) == len(seqs)


# ----------------------------------------------------------------------------------------- Y
def test_answer_token_sets_are_disjoint_first_tokens(bpe_tok, char_tok):
    sets = om.answer_token_sets(bpe_tok)
    vocab = bpe_tok.get_vocab()
    assert sets["yes"] == sorted(vocab[form] for form in om.YES_FORMS)
    assert sets["no"] == sorted(vocab[form] for form in om.NO_FORMS)
    assert len(sets["yes"]) == len(sets["no"]) == 5 and not set(sets["yes"]) & set(sets["no"])
    assert all(
        row["n_tokens"] == 1 and row["used"] and row["token"] == row["form"]
        for side in ("yes", "no")
        for row in sets["forms"][side]
    )
    with pytest.raises(om.OpenArmError, match="as a single token"):
        om.answer_token_sets(char_tok)  # one token per character: no form is a whole answer


class _SplitsUpperCase:
    """Stands in for a tokenizer that writes the upper-case forms as two tokens ("Y" + "ES")."""

    def __init__(self, inner):
        self.inner = inner

    def __call__(self, text, add_special_tokens=False):
        ids = list(self.inner(text, add_special_tokens=add_special_tokens)["input_ids"])
        return {"input_ids": ids + ids if text.isupper() else ids}

    def decode(self, ids, **kwargs):
        return self.inner.decode(ids, **kwargs)


def test_answer_forms_of_several_tokens_are_left_out(bpe_tok):
    whole = om.answer_token_sets(bpe_tok)
    sets = om.answer_token_sets(_SplitsUpperCase(bpe_tok))
    vocab = bpe_tok.get_vocab()
    assert sets["yes"] == sorted(vocab[form] for form in om.YES_FORMS if form != "YES")
    assert sets["no"] == sorted(vocab[form] for form in om.NO_FORMS if form != "NO")
    assert len(sets["yes"]) == len(whole["yes"]) - 1 and len(sets["no"]) == len(whole["no"]) - 1
    unused = [row["form"] for side in ("yes", "no") for row in sets["forms"][side] if not row["used"]]
    assert unused == ["YES", "NO"]


def test_yes_no_from_logprobs_on_a_known_distribution():
    p = torch.full((10,), 0.1 / 6, dtype=torch.float64)
    p[[1, 2]] = torch.tensor([0.4, 0.2], dtype=torch.float64)  # Yes ids
    p[[5, 7]] = torch.tensor([0.25, 0.05], dtype=torch.float64)  # No ids
    assert float(p.sum()) == pytest.approx(1.0)
    out = om.yes_no_from_logprobs(p.log(), [1, 2], [5, 7])
    assert out["score"] == pytest.approx(math.log(0.6 / 0.3), abs=1e-6)
    assert out["joint_mass"] == pytest.approx(0.9, abs=1e-6) and not out["low_joint_mass"]
    assert out["top_id"] == 1 and out["top_logp"] == pytest.approx(math.log(0.4), abs=1e-6)
    low = om.yes_no_from_logprobs(torch.log_softmax(torch.zeros(100), 0), [1], [2])
    assert low["score"] == pytest.approx(0.0, abs=1e-6) and low["low_joint_mass"]


@pytest.mark.parametrize("form", ["chat", "plain"])
def test_yes_no_score_matches_a_hand_computation_in_any_batch(model, bpe_tok, form):
    seqs = sequences(5, seed=4)
    sets = om.answer_token_sets(bpe_tok)
    batch = om.yes_no_scores(model, bpe_tok, seqs, form, thinking_switch=True, batch_size=5)
    alone = [om.yes_no_scores(model, bpe_tok, [seq], form, thinking_switch=True)[0] for seq in seqs]
    for seq, got, single in zip(seqs, batch, alone, strict=True):
        if form == "chat":
            text = bpe_tok.apply_chat_template(
                [{"role": "user", "content": om.render_yn(seq, "chat")}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            assert text.endswith("Yes or No.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
            ids = bpe_tok(text, add_special_tokens=False)["input_ids"]
            assert ids.count(bpe_tok.convert_tokens_to_ids("<|im_start|>")) == 2
        else:
            text = om.render_yn(seq, "plain")
            ids = [bpe_tok.bos_token_id] + bpe_tok(text, add_special_tokens=False)["input_ids"]
        with torch.no_grad():
            logp = torch.log_softmax(model(input_ids=torch.tensor([ids])).logits[0, -1].double(), dim=-1)
        p_yes, p_no = logp[sets["yes"]].exp().sum(), logp[sets["no"]].exp().sum()
        assert got["score"] == pytest.approx(float(p_yes.log() - p_no.log()), abs=1e-4)
        assert got["joint_mass"] == pytest.approx(float(p_yes + p_no), abs=1e-5)
        assert got["input_tokens"] == len(ids)
        assert got["top_token"] == bpe_tok.decode([int(logp.argmax())])
        assert single["score"] == pytest.approx(got["score"], abs=1e-4)
    assert len({round(got["score"], 6) for got in batch}) == len(seqs)  # the sequence reaches the answer


# ----------------------------------------------------------------------------------------- M
def test_continuation_stats():
    assert om.continuation_stats("MNPQ", "MNPQ") == {
        "n_true": 4,
        "n_produced": 4,
        "matches": 4,
        "identity": 1.0,
        "lcp": 4,
    }
    assert om.continuation_stats("FGHI", "FGAA")["matches"] == 2
    assert om.continuation_stats("AGAA", "FGAA") == {
        "n_true": 4,
        "n_produced": 4,
        "matches": 3,
        "identity": 0.75,
        "lcp": 0,
    }
    assert om.continuation_stats("", "FGAA") == {
        "n_true": 4,
        "n_produced": 0,
        "matches": 0,
        "identity": 0.0,
        "lcp": 0,
    }
    assert om.continuation_stats("fg", "FGAA")["matches"] == 0  # case-sensitive
    assert om.split_halves("ACDEFGH") == ("ACD", "EFGH")
    assert om.natural_minus_shuffled({"w": -10.0, "s": -30.0}, [("w", "s")]) == {"w": 20.0}


def test_prefix_continuation_on_a_model_rigged_to_follow_a_chain(chain_model, char_tok):
    """The rigged model always writes the next letter of ACDEFGHIKLMNPQRSTVWY, and a newline after Y."""
    copied, stopped, wrong = "ACDEFGHIKL" + "MNPQRSTVWY", "QRST" + "VWYA", "ACDE" + "FGAA"
    together = om.prefix_continuation(chain_model, char_tok, [copied, stopped, wrong], batch_size=3)
    alone = [om.prefix_continuation(chain_model, char_tok, [seq])[0] for seq in (copied, stopped, wrong)]
    assert together == alone
    first, second, third = together
    assert (first["continuation"], first["identity"], first["lcp"], first["stopped_early"]) == (
        "MNPQRSTVWY",
        1.0,
        10,
        False,
    )
    assert (second["continuation"], second["n_produced"], second["matches"]) == ("VWY", 3, 3)
    assert second["lcp"] == 3
    assert second["identity"] == 0.75 and second["stopped_early"] and second["raw"] == "VWY\n"
    assert (third["continuation"], third["matches"], third["identity"], third["lcp"]) == ("FGHI", 2, 0.5, 2)


def test_greedy_continue_is_argmax_and_batch_independent(model, bpe_tok):
    rows = [
        [1] + bpe_tok(om.SEQ_PREFIX + seq[:n], add_special_tokens=False)["input_ids"]
        for seq, n in zip(sequences(3, seed=5), (20, 31, 9), strict=True)
    ]
    together = om.greedy_continue(model, rows, [4, 2, 6], bpe_tok.pad_token_id)
    assert [len(new) for new in together] == [4, 2, 6]
    for row, new in zip(rows, together, strict=True):
        assert om.greedy_continue(model, [row], [len(new)], 0) == [new]
        with torch.no_grad():
            assert int(model(input_ids=torch.tensor([row])).logits[0, -1].argmax()) == new[0]


def test_continuation_letters_stop_rules(char_tok):
    ids = char_tok("Protein sequence: ACD", add_special_tokens=False)["input_ids"]

    def letters(text: str, n: int) -> tuple[str, bool]:
        new = char_tok(text, add_special_tokens=False)["input_ids"]
        return om.continuation_letters(char_tok, ids, new, n)

    assert letters("EFGH", 4) == ("EFGH", False)
    assert letters("EFGHIK", 4) == ("EFGH", False)
    assert letters("EF GH", 4) == ("EF", True)
    assert letters("E<eos>F", 4) == ("E", True)  # a special token is not a letter
    assert letters("EF", 4) == ("EF", True)
    assert letters("1EFG", 4) == ("", True)


# ----------------------------------------------------------------------------------------- V
def good_answer(n: int) -> str:
    return "The core looks intact.\n" + json.dumps(
        {"p_fold": 0.83, "ss": "H" * n, "contacts": [[1, 20, 0.5], [3, 30, 0.9]]}
    )


def reply_of(text: str, stop: str = "end_turn") -> dict:
    return {
        "text": text,
        "raw_text": text,
        "new_ids": [],
        "stop_reason": stop,
        "input_tokens": 400,
        "output_tokens": 90,
    }


def test_verbal_record_round_trips_through_the_registered_parser():
    made = om.verbal_record(SPEC, REV, "nat_x1", 1, reply_of(good_answer(40)), 7, False)
    record = json.loads(json.dumps(made))
    parsed = prompts.parse(record["text"], 40)
    assert parsed.ok and parsed.p_fold == 0.83 and parsed.ss == "H" * 40 and len(parsed.contacts) == 2
    assert om.parse_custom_id(record["custom_id"]) == ("nat_x1", SPEC.tag, 1, "main")
    assert (record["model"], record["item_id"]) == (SPEC.repo, "nat_x1")
    assert (record["replicate"], record["kind"]) == (1, "main")
    assert (record["result_type"], record["stop_reason"], record["truncated"], record["refused"]) == (
        "succeeded",
        "end_turn",
        False,
        False,
    )
    assert record["usage"]["input_tokens"] == 400 and record["usage"]["output_tokens"] == 90
    assert record["problems"] == [] and record["revision"] == REV and record["readout"] == "V"
    cut = om.verbal_record(SPEC, REV, "nat_x1", 1, reply_of("{", "max_tokens"), 7, False)
    assert cut["truncated"] and cut["stop_reason"] == "max_tokens"


def test_thinking_block_is_reported_and_never_stripped(char_tok):
    text = "<think>\nlet me see\n</think>\n" + good_answer(40)
    reply = reply_of(text)
    assert om.has_thinking_block(char_tok, reply)
    record = om.verbal_record(SPEC, REV, "i1", 1, reply, 7, om.has_thinking_block(char_tok, reply))
    assert record["text"] == text and "thinking block" in record["problems"][0]
    by_token = reply_of("") | {"new_ids": [char_tok.convert_tokens_to_ids("</think>")]}
    assert om.has_thinking_block(char_tok, by_token)
    assert not om.has_thinking_block(char_tok, reply_of(good_answer(40)))
    plain = om.resolve("ol7i")  # no switch: nothing to assert about thinking
    assert om.verbal_record(plain, REV, "i1", 1, reply, 7, True)["problems"] == []


def test_verbal_records_are_readable_by_the_analysis_loader(tmp_path, monkeypatch):
    pytest.importorskip("anthropic")  # llm.py imports the API client; absent in the GPU venv
    pytest.importorskip("pandas")
    from foldrecall import analysis, llm

    monkeypatch.setitem(llm._TAG_MODELS, SPEC.tag, SPEC.repo)  # what the registry module will do
    records = [
        om.verbal_record(SPEC, REV, "nat_x1", 1, reply_of(good_answer(40)), 7, False),
        om.verbal_record(SPEC, REV, "nat_x2", 1, reply_of('{"p_fold": 0.9', "max_tokens"), 7, False),
    ]
    path = tmp_path / "v.jsonl"
    path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
    table = analysis.load_responses(str(path), {"nat_x1": 40, "nat_x2": 40}).set_index("item_id")
    assert table.loc["nat_x1", "model"] == SPEC.repo and table.loc["nat_x1", "kind"] == "main"
    assert table.loc["nat_x1", "ok"] and table.loc["nat_x1", "p_fold"] == 0.83
    assert table.loc["nat_x1", "output_tokens"] == 90 and table.loc["nat_x1", "replicate"] == 1
    assert table.loc["nat_x2", "truncated"] and not table.loc["nat_x2", "answered"]
    assert math.isnan(table.loc["nat_x2", "p_fold"])


def test_verbal_read_out_end_to_end_on_the_rigged_model(chain_model, char_tok):
    """After the generation prompt (which ends in a newline) the chain writes "{", "}", end of sequence."""
    seq = sequences(1, seed=6)[0]
    record = om.verbal_records(
        chain_model, char_tok, SPEC, REV, [("it_1", seq)], seed=0, replicate=1, max_new_tokens=8
    )[0]
    prompt = om.chat_text(char_tok, prompts.render(seq), True)
    assert prompts.render(seq) in prompt and prompt.endswith("<think>\n\n</think>\n\n")
    assert (record["text"], record["stop_reason"], record["truncated"]) == ("{}", "end_turn", False)
    assert record["usage"] == {
        **record["usage"],
        "output_tokens": 3,
        "input_tokens": len(char_tok(prompt, add_special_tokens=False)["input_ids"]),
    }
    assert not prompts.parse(record["text"], len(seq)).ok and record["problems"] == []
    cut = om.verbal_records(chain_model, char_tok, SPEC, REV, [("it_1", seq)], 0, 1, max_new_tokens=1)[0]
    assert (cut["text"], cut["stop_reason"], cut["truncated"], cut["usage"]["output_tokens"]) == (
        "{",
        "max_tokens",
        True,
        1,
    )
    with pytest.raises(om.OpenArmError, match="chat models only"):
        om.verbal_records(chain_model, char_tok, BASE, REV, [("it_1", seq)], 0, 1)
    thinker = make_successor_model(char_tok, {"\n": "<think>", "<think>": "</think>", "</think>": "<eos>"})
    thought = om.verbal_records(thinker, char_tok, SPEC, REV, [("it_1", seq)], 0, 1, max_new_tokens=8)[0]
    assert thought["text"] == "<think></think>" and "thinking block" in thought["problems"][0]


def test_generation_is_seeded_and_uses_the_models_own_settings(model, bpe_tok):
    rows = [
        bpe_tok(om.chat_text(bpe_tok, prompts.render(seq), True), add_special_tokens=False)["input_ids"]
        for seq in sequences(2, seed=7)
    ]
    sample = {"do_sample": True, "temperature": 1.0, "top_k": 0}
    one = om.generate_replies(model, bpe_tok, rows[:1], seed=3, max_new_tokens=12, overrides=sample)[0]
    again = om.generate_replies(model, bpe_tok, rows[:1], seed=3, max_new_tokens=12, overrides=sample)[0]
    other = om.generate_replies(model, bpe_tok, rows[:1], seed=4, max_new_tokens=12, overrides=sample)[0]
    assert one["new_ids"] == again["new_ids"] and one["new_ids"] != other["new_ids"]
    assert one["input_tokens"] == len(rows[0]) and 1 <= one["output_tokens"] <= 12
    settings = om.generation_settings(model, None, 2048)
    assert settings["max_new_tokens"] == 2048 and not settings["do_sample"]  # this model's default
    assert om.generation_settings(model, sample)["do_sample"] is True
    greedy = om.generate_replies(model, bpe_tok, rows, seed=0, max_new_tokens=6)  # two rows: left padding
    for row, reply in zip(rows, greedy, strict=True):
        alone = om.generate_replies(model, bpe_tok, [row], seed=0, max_new_tokens=6)[0]
        assert alone["new_ids"] == reply["new_ids"]
    assert om.item_seed(0, 1, "a") == om.item_seed(0, 1, "a") != om.item_seed(0, 1, "b")
    assert om.item_seed(0, 1, "a") != om.item_seed(0, 2, "a") and 0 <= om.item_seed(5, 1, "a") < 2**31


# ----------------------------------------------------------------------------------------- runs
def items_of(seqs: list[str]) -> list[tuple[str, str]]:
    return [(f"it_{index}", seq) for index, seq in enumerate(seqs)]


def lines(path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_run_is_resumable_and_refuses_a_foreign_file(model, bpe_tok, tmp_path):
    items = items_of(sequences(5, seed=8))
    out = tmp_path / "y.jsonl"
    first = om.run_readout(model, bpe_tok, SPEC, REV, "Y", items[:3], out, batch_size=2)
    assert (first["n_written"], first["n_skipped"], first["yn_form"]) == (3, 0, "chat")
    second = om.run_readout(model, bpe_tok, SPEC, REV, "Y", items, out, batch_size=2)
    assert (second["n_written"], second["n_skipped"]) == (2, 3)
    with open(out, "a", encoding="utf-8") as handle:
        handle.write('{"item_id": "it_9", "sco')  # a run killed in the middle of a line
    third = om.run_readout(model, bpe_tok, SPEC, REV, "Y", items, out)
    assert (third["n_written"], third["n_skipped"]) == (0, 5)
    records = lines(out)
    assert sorted(record["item_id"] for record in records) == [item_id for item_id, _ in items]
    assert out.read_text(encoding="utf-8").endswith("}\n")
    assert all(
        record["revision"] == REV and record["model"] == SPEC.repo and record["form"] == "chat"
        for record in records
    )
    for record in records:  # low joint mass keeps the score and is flagged, not dropped
        low = record["joint_mass"] < om.LOW_JOINT_MASS
        assert record["low_joint_mass"] == low == bool(record["problems"])
        assert math.isfinite(record["score"])
    fresh = tmp_path / "y_fresh.jsonl"
    om.run_readout(model, bpe_tok, SPEC, REV, "Y", items, fresh, batch_size=5)
    by_id = {record["item_id"]: record["score"] for record in lines(fresh)}
    for record in records:
        assert record["score"] == pytest.approx(by_id[record["item_id"]], abs=1e-4)
    with pytest.raises(om.OpenArmError, match="already holds"):
        om.run_readout(model, bpe_tok, SPEC, "b" * 40, "Y", items, out)
    with pytest.raises(om.OpenArmError, match="already holds"):
        om.run_readout(model, bpe_tok, SPEC, REV, "S", items, out)
    out.write_text('{"item_id": "a"}\nnot json\n', encoding="utf-8")
    with pytest.raises(om.OpenArmError, match="line 2"):
        om.read_records(out)


def test_run_readouts_s_m_v_and_their_guards(model, bpe_tok, tmp_path):
    items = items_of(sequences(3, seed=9, first="A"))  # no leading M: the toy merge changes the context
    s_out, m_out = tmp_path / "s.jsonl", tmp_path / "m.jsonl"
    om.run_readout(model, bpe_tok, BASE, REV, "S", items, s_out)
    om.run_readout(model, bpe_tok, BASE, REV, "M", items, m_out, batch_size=2)
    s_records = {record["item_id"]: record for record in lines(s_out)}
    for record in lines(m_out):
        twin = s_records[record["item_id"]]
        seq = dict(items)[record["item_id"]]
        for form in om.SEQ_FORMS:
            assert record[f"ll_{form}"] == pytest.approx(twin[f"ll_{form}"], abs=1e-4)
            direct = om.sequence_loglik(model, bpe_tok, [seq], form)[0]["ll"]
            assert record[f"ll_{form}"] == pytest.approx(direct, abs=1e-4)
        assert record["n_true"] == len(seq) - len(seq) // 2 and 0.0 <= record["identity"] <= 1.0
        assert record["problems"] == [] and record["length"] == len(seq)
    written = [len(dict(items)[record["item_id"]]) for record in lines(s_out)]
    assert written == sorted(len(seq) for _, seq in items)  # shortest first
    with pytest.raises(om.OpenArmError, match="chat models only"):
        om.run_readout(model, bpe_tok, BASE, REV, "V", items, tmp_path / "v.jsonl")
    with pytest.raises(om.OpenArmError, match="not available"):
        om.run_readout(model, bpe_tok, BASE, REV, "Y", items, tmp_path / "y.jsonl", yn_form="chat")
    with pytest.raises(om.OpenArmError):
        om.run_readout(model, bpe_tok, BASE, REV, "X", items, tmp_path / "x.jsonl")
    plain = om.run_readout(model, bpe_tok, BASE, REV, "Y", items, tmp_path / "yb.jsonl")
    assert plain["yn_form"] == "plain" and len(plain["answer_token_sets"]["yes"]) == 5
    v_out = tmp_path / "v_ok.jsonl"
    om.run_readout(model, bpe_tok, SPEC, REV, "V", items, v_out, max_new_tokens=5)
    om.run_readout(model, bpe_tok, SPEC, REV, "V", items, v_out, max_new_tokens=5, replicate=2)
    made = [om.parse_custom_id(record["custom_id"]) for record in lines(v_out)]
    assert sorted(made) == sorted((item_id, SPEC.tag, rep, "main") for item_id, _ in items for rep in (1, 2))


def test_run_flags_items_conditioned_on_a_different_context(model, bpe_tok, tmp_path):
    """With the toy merges only a sequence that starts with M fuses with the prefix's space, so the two
    items below are conditioned on different texts. That must be visible in the records."""
    items = [("it_a", "AKVLADEFGH"), ("it_m", "MKVLADEFGHI")]
    out = tmp_path / "s.jsonl"
    result = om.run_readout(model, bpe_tok, BASE, REV, "S", items, out)
    first, second = lines(out)
    assert (first["context_contiguous"], second["context_contiguous"]) == (om.SEQ_PREFIX, "Protein sequence:")
    assert first["problems"] == [] and any("conditioned on" in problem for problem in second["problems"])
    assert result["n_with_problems"] == 1 and second["absorbed_contiguous"] == " "


# ----------------------------------------------------------------------------------------- loading
def test_memory_check_refuses_instead_of_falling_back(tmp_path):
    gib = 2**30
    assert om.check_fits(14.8e9, 44 * gib) == om.bytes_needed(14.8e9) > 14.8e9 * 2
    assert om.check_fits(8.2e9, 44 * gib, dtype="float32") == om.bytes_needed(8.2e9, "float32") > 8.2e9 * 4
    with pytest.raises(om.OpenArmError, match="in float32"):
        om.check_fits(14.8e9, 44 * gib, dtype="float32")  # fits in bfloat16 only: refused, no fallback
    with pytest.raises(om.OpenArmError, match="dtype must be one of"):
        om.bytes_needed(1e9, "float16")
    assert om.default_dtype("V") == "bfloat16" and {om.default_dtype(r) for r in "YSM"} == {"float32"}
    with pytest.raises(om.OpenArmError, match="refusing to load"):
        om.check_fits(32e9, 44 * gib)
    with pytest.raises(om.OpenArmError, match="refusing to load"):
        om.check_fits(8.2e9, 10 * gib)
    header = json.dumps(
        {
            "__metadata__": {"format": "pt"},
            "a": {"dtype": "F32", "shape": [2, 3], "data_offsets": [0, 24]},
            "b": {"dtype": "BF16", "shape": [5], "data_offsets": [24, 34]},
            "c": {"dtype": "F32", "shape": [], "data_offsets": [34, 38]},
        }
    ).encode()
    for shard in ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"):
        (tmp_path / shard).write_bytes(struct.pack("<Q", len(header)) + header + bytes(38))
    assert om.count_safetensors_params(tmp_path) == 2 * (6 + 5 + 1)
    with pytest.raises(om.OpenArmError):
        om.count_safetensors_params(tmp_path / "nowhere")


def test_manifest_keeps_one_identity_per_output_file(tmp_path):
    meta = {
        "repo": SPEC.repo,
        "tag": SPEC.tag,
        "revision": REV,
        "dtype": "torch.bfloat16",
        "torch": "2",
        "transformers": "4.57.0",
        "tokenizers": "0.22",
        "family": "qwen3",
        "kind": "chat",
        "thinking_switch": True,
        "chat_template_sha256": "c" * 64,
        "n_params_stored": 10,
    }
    identity = om.run_identity(meta, "V", 0, 1, {"temperature": 0.6, "max_new_tokens": 2048})
    assert identity["model"]["revision"] == REV and identity["fingerprints"] == om.fingerprints()
    assert identity["code_sha256"]["openmodels.py"] == om.code_sha256()
    out = tmp_path / "runs" / "v.jsonl"
    manifest = om.open_manifest(out, identity)
    manifest["sessions"].append({"n_written": 3})
    om.save_manifest(out, manifest)
    assert om.manifest_path(out).name == "v.jsonl.manifest.json"
    again = om.open_manifest(out, identity)
    assert again["sessions"] == [{"n_written": 3}] and again["identity"]["seed"] == 0
    for change in ({"revision": "b" * 40}, {"transformers": "4.58.0"}):
        with pytest.raises(om.OpenArmError, match=r"differs in: \['model'\]"):
            om.open_manifest(out, om.run_identity(meta | change, "V", 0, 1, identity["settings"]))
    with pytest.raises(om.OpenArmError, match=r"differs in: \['seed'\]"):
        om.open_manifest(out, om.run_identity(meta, "V", 1, 1, identity["settings"]))
    with pytest.raises(om.OpenArmError, match=r"differs in: \['replicate'\]"):
        om.open_manifest(out, om.run_identity(meta, "V", 0, 2, identity["settings"]))
    with pytest.raises(om.OpenArmError, match=r"differs in: \['settings'\]"):
        om.open_manifest(out, om.run_identity(meta, "V", 0, 1, {"temperature": 0.7, "max_new_tokens": 2048}))
    orphan = tmp_path / "orphan.jsonl"
    orphan.write_text('{"item_id": "a"}\n', encoding="utf-8")
    with pytest.raises(om.OpenArmError, match="no manifest"):
        om.open_manifest(orphan, identity)

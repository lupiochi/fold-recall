"""Open-weight language models run on our own GPU: the model registry and four read-outs.

Why this module exists. The Claude arms can only be asked through an API. A model whose weights sit on the
GPU can also be read directly: the probability of its next token and the likelihood it gives to the sequence
itself. Each read-out is a pure function of (model, tokenizer, text):

  V  verbal    the registered prompt, verbatim, answered in text (chat models only)
  Y  yes/no    log p(Yes) - log p(No) for one fixed question, read from the next-token distribution
  S  sequence  log p(sequence | neutral prefix): the SUM of the token log-probabilities
  M  memory    wild types and shuffles: the S values and a greedy continuation of the first half

Rules that keep the numbers honest:

  * S is a sum, never a per-token mean. Two variants split into different numbers of tokens and only the sum
    is the probability of the string.
  * The token boundary between prefix and sequence is located with offsets and then PROVED by decoding: the
    scored tokens must spell exactly the sequence text, plus whatever prefix characters the first of them
    swallowed (a byte-pair tokenizer merges the space before the sequence into the first sequence token).
  * Forward read-outs pad on the right and index the last real token. For a causal model that is exact: no
    token attends to a later position and positions count from the left.
  * Only the public item file (item_id, seq, length) is read, so no label can reach a prompt.
  * Models run whole on one GPU, in float32 or bfloat16, or not at all: no quantisation, no CPU offload,
    and no silent change of dtype.

torch, transformers and huggingface_hub are imported inside the functions that need them, so the registry,
the prompts and the bookkeeping import on a machine without a GPU stack.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import struct
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from . import prompts


class OpenArmError(Exception):
    """A problem with the inputs or the model set-up, reported as one line instead of a traceback."""


# ----------------------------------------------------------------------------------------------------
# Registry
# ----------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class OpenModel:
    """One open-weight model. `params` is the total parameter count in billions as the model card states it;
    the exact count is read from the weight files at load time and written to the manifest."""

    repo: str
    tag: str                 # letters and digits only: it is one "_"-separated field of custom_id
    family: str
    params: float
    kind: str                # "chat" (instruction-tuned, has a chat template) or "base" (pretrained only)
    thinking_switch: bool    # the chat template accepts enable_thinking
    min_transformers: str
    # The card's sampling advice for answers WITHOUT thinking, when it differs from generation_config.json.
    card_nothink_sampling: tuple[tuple[str, Any], ...] = ()


# Qwen3 cards: "For non-thinking mode (enable_thinking=False), we suggest using Temperature=0.7, TopP=0.8,
# TopK=20". The shipped generation_config.json holds the THINKING-mode values (0.6 / 0.95 / 20).
_QWEN3_NOTHINK = (("do_sample", True), ("temperature", 0.7), ("top_p", 0.8), ("top_k", 20))

REGISTRY: tuple[OpenModel, ...] = (
    OpenModel("Qwen/Qwen3-0.6B", "q06", "qwen3", 0.6, "chat", True, "4.51.0", _QWEN3_NOTHINK),
    OpenModel("Qwen/Qwen3-1.7B", "q17", "qwen3", 1.7, "chat", True, "4.51.0", _QWEN3_NOTHINK),
    OpenModel("Qwen/Qwen3-4B", "q4", "qwen3", 4.0, "chat", True, "4.51.0", _QWEN3_NOTHINK),
    OpenModel("Qwen/Qwen3-8B", "q8", "qwen3", 8.2, "chat", True, "4.51.0", _QWEN3_NOTHINK),
    OpenModel("Qwen/Qwen3-14B", "q14", "qwen3", 14.8, "chat", True, "4.51.0", _QWEN3_NOTHINK),
    OpenModel("Qwen/Qwen3-8B-Base", "q8b", "qwen3", 8.2, "base", False, "4.51.0"),
    OpenModel("allenai/OLMo-2-1124-7B", "ol7b", "olmo2", 7.3, "base", False, "4.48.0"),
    OpenModel("allenai/OLMo-2-1124-7B-Instruct", "ol7i", "olmo2", 7.3, "chat", False, "4.48.0"),
    OpenModel("allenai/OLMo-2-1124-13B-Instruct", "ol13i", "olmo2", 13.7, "chat", False, "4.48.0"),
)

_TAG = re.compile(r"[a-zA-Z0-9]+")
_ITEM_ID = re.compile(r"[a-zA-Z0-9_-]+")
_CUSTOM_ID = re.compile(r"[a-zA-Z0-9_-]{1,64}")
_REPLICATE = re.compile(r"r(0|[1-9][0-9]*)")
_SHA = re.compile(r"[0-9a-f]{40}")
KIND_TAGS: dict[str, str] = {"main": "m"}
_TAG_KINDS = {tag: kind for kind, tag in KIND_TAGS.items()}


def check_registry(registry: Sequence[OpenModel] = REGISTRY) -> None:
    """Tags and repos must be unique and tags must not contain "_", or custom_id could not be inverted."""
    tags = [model.tag for model in registry]
    repos = [model.repo for model in registry]
    if len(set(tags)) != len(tags) or len(set(repos)) != len(repos):
        raise OpenArmError("registry tags and repos must be unique")
    for model in registry:
        if not _TAG.fullmatch(model.tag):
            raise OpenArmError(f"tag {model.tag!r} must use letters and digits only")
        if model.kind not in ("chat", "base"):
            raise OpenArmError(f"{model.repo}: kind must be 'chat' or 'base'")
        if model.thinking_switch and model.kind != "chat":
            raise OpenArmError(f"{model.repo}: only a chat model can have a thinking switch")


check_registry()


def resolve(name: str) -> OpenModel:
    """A registry entry by repo id or by tag. Anything else is refused: only verified models are run."""
    for model in REGISTRY:
        if name in (model.repo, model.tag):
            return model
    known = ", ".join(f"{model.tag}={model.repo}" for model in REGISTRY)
    raise OpenArmError(f"unknown model {name!r}; known: {known}")


def make_custom_id(item_id: str, tag: str, replicate: int, kind: str = "main") -> str:
    """`<kind>_<tag>_r<replicate>_<item_id>`, the layout of llm.make_custom_id. llm.py is frozen and knows
    only the Claude tags, so this copy takes the tag directly; the item id is last because only it may
    hold "_"."""
    if not isinstance(tag, str) or not _TAG.fullmatch(tag):
        raise ValueError(f"tag {tag!r} must use letters and digits only")
    if kind not in KIND_TAGS:
        raise ValueError(f"kind must be one of {sorted(KIND_TAGS)}, got {kind!r}")
    if isinstance(replicate, bool) or not isinstance(replicate, int) or replicate < 0:
        raise ValueError(f"replicate must be a non-negative integer, got {replicate!r}")
    if not isinstance(item_id, str) or not _ITEM_ID.fullmatch(item_id):
        raise ValueError(f"item id {item_id!r} must use only letters, digits, hyphens and underscores")
    custom_id = f"{KIND_TAGS[kind]}_{tag}_r{replicate}_{item_id}"
    if not _CUSTOM_ID.fullmatch(custom_id):
        raise ValueError(f"custom_id {custom_id!r} is longer than 64 characters")
    return custom_id


def parse_custom_id(custom_id: str) -> tuple[str, str, int, str]:
    """Invert make_custom_id: (item_id, tag, replicate, kind)."""
    parts = custom_id.split("_", 3) if isinstance(custom_id, str) else []
    if len(parts) != 4 or parts[0] not in _TAG_KINDS or not _TAG.fullmatch(parts[1]):
        raise ValueError(f"not a custom_id made by this module: {custom_id!r}")
    replicate = _REPLICATE.fullmatch(parts[2])
    if replicate is None or not _ITEM_ID.fullmatch(parts[3]):
        raise ValueError(f"not a custom_id made by this module: {custom_id!r}")
    return parts[3], parts[1], int(replicate.group(1)), _TAG_KINDS[parts[0]]


# ----------------------------------------------------------------------------------------------------
# Items: the public file only
# ----------------------------------------------------------------------------------------------------
PUBLIC_COLUMNS = ("item_id", "seq", "length")
AA20 = frozenset("ACDEFGHIKLMNPQRSTVWY")


def read_public_items(path: str | os.PathLike[str]) -> list[tuple[str, str]]:
    """(item_id, seq) from the public item file. Any other column is refused, because a file with more
    columns may be the private one and nothing from it may come near a prompt."""
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        columns = tuple(reader.fieldnames or ())
        if sorted(columns) != sorted(PUBLIC_COLUMNS):
            raise OpenArmError(f"{path} has columns {list(columns)}; expected exactly {list(PUBLIC_COLUMNS)} "
                               "(is this the private item file?)")
        rows = list(reader)
    items: list[tuple[str, str]] = []
    seen: set[str] = set()
    for number, row in enumerate(rows, start=2):
        item_id, seq, length = row["item_id"], row["seq"], row["length"]
        if not item_id or item_id in seen or not _ITEM_ID.fullmatch(item_id):
            raise OpenArmError(f"{path} line {number}: item_id {item_id!r} is empty, repeated or malformed")
        if not seq or set(seq) - AA20:
            raise OpenArmError(f"{path} line {number}: seq is empty or has letters outside the 20 residues")
        if length != str(len(seq)):
            raise OpenArmError(f"{path} line {number}: length {length!r} does not match the sequence")
        seen.add(item_id)
        items.append((item_id, seq))
    if not items:
        raise OpenArmError(f"{path} has no items")
    return items


def read_ids(path: str | os.PathLike[str]) -> list[str]:
    """Item ids from a CSV with an item_id column. Only that column is returned, whatever else is there."""
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if "item_id" not in (reader.fieldnames or ()):
            raise OpenArmError(f"{path} has no item_id column")
        ids = [row["item_id"] for row in reader]
    if not ids or len(set(ids)) != len(ids):
        raise OpenArmError(f"{path} is empty or repeats an item_id")
    return ids


def select_items(items: Sequence[tuple[str, str]], only: Sequence[str] | None = None,
                 max_items: int | None = None) -> list[tuple[str, str]]:
    """Keep the listed ids (file order is kept), then the first `max_items`. An unknown id is an error."""
    out = list(items)
    if only is not None:
        known = {item_id for item_id, _ in out}
        missing = [item_id for item_id in only if item_id not in known]
        if missing:
            raise OpenArmError(f"{len(missing)} listed ids are not in the item file: {missing[:5]}")
        keep = set(only)
        out = [item for item in out if item[0] in keep]
    if max_items is not None:
        if max_items < 1:
            raise OpenArmError("--max-items must be at least 1")
        out = out[:max_items]
    return out


# ----------------------------------------------------------------------------------------------------
# Prompt texts
# ----------------------------------------------------------------------------------------------------
# The yes/no question reuses the registered paragraphs verbatim, so the definition of "stably folded" (free
# energy of at least 1 kcal/mol, cDNA-display proteolysis, room temperature, pH 7.4) cannot drift from the
# wording the Claude models saw. They are cut out of the frozen template instead of being retyped.
_PARAS = prompts._TEMPLATE.split("\n\n")
_NO_TOOLS = "Answer from your own knowledge and reasoning; no tools or databases are available."
if (len(_PARAS) != 6 or not _PARAS[1].startswith("Below is the amino-acid sequence")
        or not _PARAS[2].startswith("Context:") or 'counts as "stably folded"' not in _PARAS[2]
        or _PARAS[3] != "Sequence:\n{seq}" or not _PARAS[4].startswith(_NO_TOOLS)):
    raise RuntimeError("the registered prompt no longer has the paragraphs the yes/no question is built from")

YN_QUESTION = "Is this exact sequence stably folded under those conditions?"
YN_CHAT_TEMPLATE = "\n\n".join([
    _PARAS[0], _PARAS[1], _PARAS[2], _PARAS[3],
    f"{_NO_TOOLS} {YN_QUESTION} Answer with exactly one word: Yes or No.",
])
# Plain text for a model with no chat training: no persona line and no instruction to an assistant, only
# the same description, context and sequence, then a question a document could contain.
YN_BASE_TEMPLATE = "\n\n".join([
    _PARAS[1], _PARAS[2], _PARAS[3],
    f"Question: {YN_QUESTION}\nAnswer (Yes or No):",
])
YN_TEMPLATES = {"chat": YN_CHAT_TEMPLATE, "plain": YN_BASE_TEMPLATE}
YES_FORMS = ("Yes", " Yes", "yes", " yes", "YES")
NO_FORMS = ("No", " No", "no", " no", "NO")
LOW_JOINT_MASS = 0.5     # below this the model mostly wanted to say something other than yes or no

SEQ_PREFIX = "Protein sequence: "
SEQ_FORMS = ("contiguous", "spaced")
MAX_NEW_TOKENS = 2048
READOUTS = ("V", "Y", "S", "M")
# One prompt per forward pass unless asked otherwise. Measured on the GPU in bf16 (Qwen3-0.6B): the same
# sequence scored inside two different batches differed by 0.10 and 0.25 nat, about what one substitution
# moves the score. Alone, a prompt is never padded and its score cannot depend on the other items. Larger
# batches (--batch-size) agree with this to 1e-4 in float32 and stay available where that noise is harmless.
DEFAULT_BATCH = {"V": 1, "Y": 1, "S": 1, "M": 1}
_THINK = re.compile(r"</?think>")


def render_yn(seq: str, form: str) -> str:
    """The yes/no question for one sequence: "chat" (a user message) or "plain" (text for a base model)."""
    if form not in YN_TEMPLATES:
        raise ValueError(f"form must be one of {sorted(YN_TEMPLATES)}, got {form!r}")
    return prompts._fill(YN_TEMPLATES[form], seq)


def sequence_text(seq: str, form: str) -> str:
    """The sequence as it is shown to the model: letters in a row, or letters separated by single spaces."""
    if not isinstance(seq, str) or not seq or set(seq) - AA20:
        raise ValueError("sequence must be a non-empty string of the 20 amino-acid letters")
    if form == "contiguous":
        return seq
    if form == "spaced":
        return " ".join(seq)
    raise ValueError(f"form must be one of {SEQ_FORMS}, got {form!r}")


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def fingerprints() -> dict[str, str]:
    """Hashes of every fixed text, stored in each manifest so a silent edit of the wording is detectable."""
    return {
        "registered_main_sha256": prompts.template_sha256("main"),
        "prompt_version": prompts.PROMPT_VERSION,
        "yn_chat_sha256": _sha(YN_CHAT_TEMPLATE),
        "yn_plain_sha256": _sha(YN_BASE_TEMPLATE),
        "yes_forms": json.dumps(YES_FORMS),
        "no_forms": json.dumps(NO_FORMS),
        "seq_prefix": SEQ_PREFIX,
    }


def code_sha256(path: str | os.PathLike[str] | None = None) -> str:
    """Hash of this file's bytes (no git needed), so results can be tied to the code that made them."""
    return hashlib.sha256(Path(path or __file__).read_bytes()).hexdigest()


def item_seed(seed: int, replicate: int, key: str) -> int:
    """A seed for one generation call that depends only on (seed, replicate, item), so the answer to an
    item does not depend on which other items ran before it or on a resume."""
    digest = hashlib.sha256(f"{seed}|{replicate}|{key}".encode()).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


# ----------------------------------------------------------------------------------------------------
# Tokens
# ----------------------------------------------------------------------------------------------------
def _decode(tokenizer: Any, ids: Sequence[int]) -> str:
    """Exact text of some tokens: special tokens are shown and no space is "cleaned up"."""
    return tokenizer.decode(list(ids), skip_special_tokens=False, clean_up_tokenization_spaces=False)


def _encode(tokenizer: Any, text: str) -> list[int]:
    return list(tokenizer(text, add_special_tokens=False)["input_ids"])


def _pad_id(tokenizer: Any) -> int:
    """Any valid id: padded positions sit to the right of every real token and are masked."""
    for value in (tokenizer.pad_token_id, tokenizer.eos_token_id):
        if value is not None:
            return int(value)
    return 0


def _bos(tokenizer: Any) -> list[int]:
    return [] if tokenizer.bos_token_id is None else [int(tokenizer.bos_token_id)]


@dataclass(frozen=True)
class ScoredText:
    """A tokenised text split into what the model is conditioned on and what is scored.

    `ids[first:]` are the scored tokens. `context` is the text of the conditioning tokens (BOS aside) and
    `absorbed` the tail of the prefix that the first scored token swallowed, so that
    context + absorbed == prefix and the scored tokens spell absorbed + body exactly."""

    ids: tuple[int, ...]
    first: int
    context: str
    absorbed: str
    prefix_same: bool        # the conditioning tokens equal the tokens of the prefix on its own

    @property
    def n_scored(self) -> int:
        return len(self.ids) - self.first


def split_at_boundary(tokenizer: Any, prefix: str, body: str) -> ScoredText:
    """Tokenise prefix + body together and find where the body starts.

    Tokenising jointly keeps the tokens the model was trained to see. The price is that the boundary may
    fall inside a token: byte-pair tokenizers attach a space to the word after it, so "prefix: " + "MKV"
    becomes [..., ":", " MK", "V"] and the prefix alone would end in a lone " " token that is not there
    any more. Such a straddling token is SCORED, because its sequence letters are counted nowhere else; the
    quantity is then log p(" " + body | "prefix:"), still the probability of a string, and the swallowed
    characters are the same for every item, so comparisons between items are unaffected. What must not
    happen silently is a different split for different items: `context` is returned so the caller can
    check that it is constant.

    The split is located with character offsets and then verified by decoding, which does not depend on
    how a tokenizer reports offsets (some trim the leading space): the conditioning tokens must spell a
    head of the prefix and the scored tokens the rest of the text."""
    if not prefix or not body:
        raise ValueError("prefix and body must be non-empty")
    text = prefix + body
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = [int(i) for i in enc["input_ids"]]
    ends = [int(end) for _, end in enc["offset_mapping"]]
    k = next((i for i, end in enumerate(ends) if end > len(prefix)), None)
    if k is None:
        raise OpenArmError("no token covers the sequence text")
    context = _decode(tokenizer, ids[:k])
    tail = _decode(tokenizer, ids[k:])
    if context + tail != text or not prefix.startswith(context):
        raise OpenArmError(
            "the token boundary could not be verified by decoding: conditioning tokens spell "
            f"{context!r} and scored tokens {tail[:40]!r}; this tokenizer needs its own handling")
    bos = _bos(tokenizer)
    if not bos and k == 0:
        raise OpenArmError("the first scored token has nothing before it: no BOS and no prefix token")
    return ScoredText(ids=tuple(bos + ids), first=len(bos) + k, context=context,
                      absorbed=prefix[len(context):], prefix_same=ids[:k] == _encode(tokenizer, prefix))


def chat_text(tokenizer: Any, user_text: str, thinking_switch: bool) -> str:
    """The user message rendered by the model's chat template, ready for the answer, thinking OFF.

    Where a thinking switch exists the template is rendered both ways and the two must differ: a template
    that ignored enable_thinking would otherwise leave thinking on without any sign of it. The user text
    must appear in the result unchanged, or the model would not be reading the registered wording."""
    messages = [{"role": "user", "content": user_text}]
    if thinking_switch:
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                             enable_thinking=False)
        other = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                              enable_thinking=True)
        if text == other:
            raise OpenArmError("the chat template ignores enable_thinking: thinking cannot be switched off")
    else:
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    if user_text not in text:
        raise OpenArmError("the chat template altered the user message")
    return text


# ----------------------------------------------------------------------------------------------------
# Forward passes
# ----------------------------------------------------------------------------------------------------
def _forward(model: Any, rows: Sequence[Sequence[int]], pad_id: int) -> tuple[Any, Any]:
    """Logits ([batch, width, vocabulary], in the model's own dtype) and the padded ids for right-padded rows.

    Right padding is exact for a causal model: a real token never attends to a later position and position
    numbers count from the left, so a row's logits at its real tokens do not depend on the other rows.
    The caller converts only the positions it needs to float32, which keeps the memory of a 150 000-token
    vocabulary bounded."""
    import torch

    if not rows or any(len(row) == 0 for row in rows):
        raise ValueError("every row needs at least one token")
    device = next(model.parameters()).device
    width = max(len(row) for row in rows)
    ids = torch.full((len(rows), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(rows), width), dtype=torch.long)
    for b, row in enumerate(rows):
        ids[b, : len(row)] = torch.tensor(list(row), dtype=torch.long)
        mask[b, : len(row)] = 1
    ids, mask = ids.to(device), mask.to(device)
    with torch.inference_mode():
        logits = model(input_ids=ids, attention_mask=mask).logits
    return logits, ids


def sum_logprobs(model: Any, scored: Sequence[ScoredText], pad_id: int) -> list[float]:
    """For each text, the sum over its scored tokens of log p(token | all tokens before it).

    The log-softmax is taken in float32 over the whole vocabulary and the sum in float64."""
    import torch

    logits, ids = _forward(model, [text.ids for text in scored], pad_id)
    with torch.inference_mode():
        logp = torch.log_softmax(logits[:, :-1].float(), dim=-1)
        del logits
        # column j holds log p(token j + 1 | tokens 0..j)
        per_token = logp.gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1).double()
        return [float(per_token[b, text.first - 1 : len(text.ids) - 1].sum())
                for b, text in enumerate(scored)]


def next_token_logprobs(model: Any, rows: Sequence[Sequence[int]], pad_id: int) -> Any:
    """[batch, vocabulary] log-probabilities of the token that would follow each row."""
    import torch

    logits, _ = _forward(model, rows, pad_id)
    with torch.inference_mode():
        last = torch.tensor([len(row) - 1 for row in rows], device=logits.device)
        at_last = logits[torch.arange(len(rows), device=logits.device), last].float()
        return torch.log_softmax(at_last, dim=-1)


def greedy_continue(model: Any, rows: Sequence[Sequence[int]], n_new: Sequence[int],
                    pad_id: int) -> list[list[int]]:
    """Append the most probable token n_new[b] times to each row and return only the new tokens.

    A plain loop over full forward passes instead of generate(): nothing from a generation config (sampling,
    repetition penalty, stopping rules) can change the result, and with right padding a row's continuation
    is the same whatever else is in the batch. The texts are short, so the missing cache costs little."""
    work = [list(row) for row in rows]
    new: list[list[int]] = [[] for _ in rows]
    for _ in range(max(n_new, default=0)):
        active = [b for b in range(len(work)) if len(new[b]) < n_new[b]]
        best = next_token_logprobs(model, [work[b] for b in active], pad_id).argmax(dim=-1).tolist()
        for b, token in zip(active, best, strict=True):
            work[b].append(int(token))
            new[b].append(int(token))
    return new


# ----------------------------------------------------------------------------------------------------
# S: sequence log-likelihood
# ----------------------------------------------------------------------------------------------------
def sequence_loglik(model: Any, tokenizer: Any, seqs: Sequence[str], form: str = "contiguous",
                    batch_size: int = 1) -> list[dict[str, Any]]:
    """log p(sequence text | BOS if any, "Protein sequence: ") for each sequence, as a SUM over tokens.

    Returns per sequence: `ll` (higher = more natural to the model), `n_tokens` (how many tokens were
    summed), `context` and `absorbed` (see split_at_boundary) and `prefix_same`."""
    scored = [split_at_boundary(tokenizer, SEQ_PREFIX, sequence_text(seq, form)) for seq in seqs]
    pad_id = _pad_id(tokenizer)
    lls: list[float] = []
    for start in range(0, len(scored), batch_size):
        lls.extend(sum_logprobs(model, scored[start : start + batch_size], pad_id))
    return [{"ll": ll, "n_tokens": text.n_scored, "context": text.context, "absorbed": text.absorbed,
             "prefix_same": text.prefix_same} for ll, text in zip(lls, scored, strict=True)]


# ----------------------------------------------------------------------------------------------------
# Y: yes/no probability
# ----------------------------------------------------------------------------------------------------
def answer_token_sets(tokenizer: Any) -> dict[str, Any]:
    """Token ids that are a whole Yes and token ids that are a whole No.

    Each set holds the de-duplicated tokens of the surface forms that the tokenizer writes as ONE token. A
    form written as several tokens is left out (`used` false in `forms`): its first token also starts other
    words ("Y" + "ES" would add the probability of "You"), so it would not measure the answer. The sets must
    be disjoint and neither may be empty."""
    def first_tokens(forms: Sequence[str]) -> list[dict[str, Any]]:
        rows = []
        for form in forms:
            ids = _encode(tokenizer, form)
            if not ids:
                raise OpenArmError(f"the tokenizer gives no token for {form!r}")
            rows.append({"form": form, "id": int(ids[0]), "token": _decode(tokenizer, ids[:1]),
                         "n_tokens": len(ids), "used": len(ids) == 1})
        return rows

    yes, no = first_tokens(YES_FORMS), first_tokens(NO_FORMS)
    yes_ids = sorted({row["id"] for row in yes if row["used"]})
    no_ids = sorted({row["id"] for row in no if row["used"]})
    if not yes_ids or not no_ids:
        raise OpenArmError("the tokenizer writes no Yes form, or no No form, as a single token "
                           f"(Yes {[row['n_tokens'] for row in yes]}, No {[row['n_tokens'] for row in no]} "
                           "tokens); the yes/no read-out is not defined for this model")
    overlap = sorted(set(yes_ids) & set(no_ids))
    if overlap:
        raise OpenArmError(f"Yes and No share token ids {overlap} "
                           f"({[_decode(tokenizer, [i]) for i in overlap]}); the score would be meaningless")
    return {"yes": yes_ids, "no": no_ids, "forms": {"yes": yes, "no": no}}


def yes_no_from_logprobs(logp: Any, yes_ids: Sequence[int], no_ids: Sequence[int]) -> dict[str, Any]:
    """Score one next-token distribution: log(sum of p over the Yes ids) - log(sum of p over the No ids).

    `joint_mass` is p(Yes set) + p(No set). When it is low the model mostly wanted to say something else;
    the score is kept and the item is flagged rather than dropped."""
    import torch

    row = logp.double()
    lp_yes = torch.logsumexp(row[list(yes_ids)], dim=0)
    lp_no = torch.logsumexp(row[list(no_ids)], dim=0)
    top = int(row.argmax())
    joint = float(lp_yes.exp() + lp_no.exp())
    return {"score": float(lp_yes - lp_no), "logp_yes": float(lp_yes), "logp_no": float(lp_no),
            "joint_mass": joint, "low_joint_mass": joint < LOW_JOINT_MASS, "top_id": top,
            "top_logp": float(row[top])}


def yn_prompt_ids(tokenizer: Any, seq: str, form: str, thinking_switch: bool = False) -> list[int]:
    """Input ids of the yes/no question. "chat": the model's chat template with the generation prompt,
    thinking off (the template writes its own special tokens). "plain": BOS if any, then raw text."""
    if form == "chat":
        return _encode(tokenizer, chat_text(tokenizer, render_yn(seq, "chat"), thinking_switch))
    return _bos(tokenizer) + _encode(tokenizer, render_yn(seq, "plain"))


def yes_no_scores(model: Any, tokenizer: Any, seqs: Sequence[str], form: str, thinking_switch: bool = False,
                  sets: Mapping[str, Any] | None = None, batch_size: int = 1) -> list[dict[str, Any]]:
    """The yes/no read-out for each sequence. No sampling: one forward pass per prompt."""
    sets = sets or answer_token_sets(tokenizer)
    rows = [yn_prompt_ids(tokenizer, seq, form, thinking_switch) for seq in seqs]
    pad_id = _pad_id(tokenizer)
    out: list[dict[str, Any]] = []
    for start in range(0, len(rows), batch_size):
        chunk = rows[start : start + batch_size]
        logp = next_token_logprobs(model, chunk, pad_id)
        for b, row in enumerate(chunk):
            result = yes_no_from_logprobs(logp[b], sets["yes"], sets["no"])
            result["top_token"] = _decode(tokenizer, [result.pop("top_id")])
            result["input_tokens"] = len(row)
            out.append(result)
    return out


# ----------------------------------------------------------------------------------------------------
# M: memorisation probe
# ----------------------------------------------------------------------------------------------------
def continuation_letters(tokenizer: Any, prompt_ids: Sequence[int], new_ids: Sequence[int],
                         n_letters: int) -> tuple[str, bool]:
    """The letters a continuation produced before its first non-letter, at most n_letters of them, and
    whether it stopped short. The text of each new token is read as the growth of the jointly decoded
    string, which is right for any tokenizer (decoding a token on its own can drop a leading space)."""
    prompt = list(prompt_ids)
    previous = _decode(tokenizer, prompt)
    letters: list[str] = []
    for count in range(1, len(new_ids) + 1):
        text = _decode(tokenizer, prompt + list(new_ids[:count]))
        piece = text[len(previous) :] if text.startswith(previous) else ""
        if not piece:
            return "".join(letters), True
        for char in piece:
            if not (char.isascii() and char.isalpha()):
                return "".join(letters), True
            letters.append(char)
            if len(letters) == n_letters:
                return "".join(letters), False
        previous = text
    return "".join(letters), len(letters) < n_letters


def continuation_stats(predicted: str, truth: str) -> dict[str, Any]:
    """Position-wise identity to the true second half (letters not produced count as wrong; the comparison
    is case-sensitive) and the length of the exact common prefix."""
    if not truth:
        raise ValueError("truth must be non-empty")
    same = [a == b for a, b in zip(predicted, truth, strict=False)]
    lcp = next((i for i, hit in enumerate(same) if not hit), len(same))
    return {"n_true": len(truth), "n_produced": len(predicted), "matches": sum(same),
            "identity": sum(same) / len(truth), "lcp": lcp}


def split_halves(seq: str) -> tuple[str, str]:
    """First half (shown) and second half (to be continued); the extra residue of an odd length is hidden."""
    if len(seq) < 2:
        raise ValueError("sequence too short to split")
    return seq[: len(seq) // 2], seq[len(seq) // 2 :]


def prefix_continuation(model: Any, tokenizer: Any, seqs: Sequence[str],
                        batch_size: int = 1) -> list[dict[str, Any]]:
    """Give the neutral prefix and the first half of each sequence; decode greedily until the second half's
    number of letters has been produced or a non-letter appears; compare with the true second half.

    One new token per missing letter is always enough: a token either adds at least one letter or is the
    non-letter that ends the continuation. On a shuffled sequence the same numbers are the chance level."""
    pad_id = _pad_id(tokenizer)
    out: list[dict[str, Any]] = []
    for start in range(0, len(seqs), batch_size):
        halves = [split_halves(seq) for seq in seqs[start : start + batch_size]]
        texts = [_encode(tokenizer, SEQ_PREFIX + first) for first, _ in halves]
        rows = [_bos(tokenizer) + ids for ids in texts]
        new = greedy_continue(model, rows, [len(second) for _, second in halves], pad_id)
        for (_, second), ids, new_ids in zip(halves, texts, new, strict=True):
            letters, stopped = continuation_letters(tokenizer, ids, new_ids, len(second))
            result = continuation_stats(letters, second)
            result.update(continuation=letters, stopped_early=stopped, raw=_decode(tokenizer, new_ids))
            out.append(result)
    return out


def natural_minus_shuffled(ll: Mapping[str, float], pairs: Sequence[tuple[str, str]]) -> dict[str, float]:
    """Memorisation probe (i): log p(wild type) - log p(its shuffle) per (wild-type id, shuffle id) pair.
    The pairing comes from the private table at analysis time; this module never reads it."""
    return {wt: float(ll[wt]) - float(ll[shuffled]) for wt, shuffled in pairs}


# ----------------------------------------------------------------------------------------------------
# V: verbal answer
# ----------------------------------------------------------------------------------------------------
def _eos_ids(model: Any, tokenizer: Any) -> set[int]:
    ids: set[int] = set()
    for value in (getattr(model.generation_config, "eos_token_id", None), tokenizer.eos_token_id):
        if isinstance(value, int):
            ids.add(value)
        elif isinstance(value, (list, tuple)):
            ids.update(int(v) for v in value)
    return ids


def generation_settings(model: Any, overrides: Mapping[str, Any] | None = None,
                        max_new_tokens: int = MAX_NEW_TOKENS) -> dict[str, Any]:
    """What generate() will decode with: the model's own generation_config, then any explicit override."""
    config = model.generation_config
    names = ("do_sample", "temperature", "top_p", "top_k", "min_p", "repetition_penalty", "num_beams")
    settings = {name: getattr(config, name, None) for name in names}
    settings.update(overrides or {})
    settings["max_new_tokens"] = max_new_tokens
    return settings


def generate_replies(model: Any, tokenizer: Any, rows: Sequence[Sequence[int]], seed: int,
                     max_new_tokens: int = MAX_NEW_TOKENS,
                     overrides: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
    """Generate one reply per row of prompt ids with the model's own decoding defaults and a fixed seed.

    One row per call (the default of the runner) makes the reply a function of the prompt and the seed
    alone. Several rows are padded on the LEFT, as generation needs, and then share one random stream.
    A reply that ends with an end-of-sequence token has stop_reason "end_turn"; one that ran into
    max_new_tokens has "max_tokens" and is truncated. Nothing is stripped from the text except the
    end-of-sequence and padding tokens themselves."""
    import torch

    device = next(model.parameters()).device
    pad_id = _pad_id(tokenizer)
    width = max(len(row) for row in rows)
    ids = torch.full((len(rows), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(rows), width), dtype=torch.long)
    for b, row in enumerate(rows):
        ids[b, width - len(row) :] = torch.tensor(list(row), dtype=torch.long)
        mask[b, width - len(row) :] = 1
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    with torch.inference_mode():
        out = model.generate(input_ids=ids.to(device), attention_mask=mask.to(device),
                             max_new_tokens=max_new_tokens, pad_token_id=pad_id, **dict(overrides or {}))
    eos = _eos_ids(model, tokenizer)
    replies: list[dict[str, Any]] = []
    for b, row in enumerate(rows):
        new = [int(token) for token in out[b, width:].tolist()]
        stop = next((i for i, token in enumerate(new) if token in eos), None)
        kept = new if stop is None else new[:stop]
        replies.append({
            "text": tokenizer.decode(kept, skip_special_tokens=True, clean_up_tokenization_spaces=False),
            "raw_text": _decode(tokenizer, kept),
            "new_ids": kept,
            "stop_reason": "max_tokens" if stop is None else "end_turn",
            "input_tokens": len(row),
            "output_tokens": len(new) if stop is None else stop + 1,
        })
    return replies


def has_thinking_block(tokenizer: Any, reply: Mapping[str, Any]) -> bool:
    """True if a reply opens or closes a thinking block, as text or as the template's own think tokens."""
    if _THINK.search(reply.get("raw_text") or "") or _THINK.search(reply.get("text") or ""):
        return True
    vocab = tokenizer.get_vocab()
    think_ids = {vocab[token] for token in ("<think>", "</think>") if token in vocab}
    return bool(think_ids & set(reply.get("new_ids") or ()))


def verbal_record(spec: OpenModel, revision: str, item_id: str, replicate: int, reply: Mapping[str, Any],
                  seed: int, thinking_found: bool) -> dict[str, Any]:
    """One answer in the record format of llm.py, so analysis.load_responses reads it like an API answer.

    stop_reason uses the API's names ("end_turn", "max_tokens") because the analysis treats max_tokens as
    a missing output. There is no hidden reasoning and no API cost here. With the thinking switch off a
    thinking block must not appear; if one does, the text is kept whole and the record says so."""
    problems: list[str] = []
    if spec.thinking_switch and thinking_found:
        problems.append("the reply contains a thinking block although thinking was switched off "
                        "(nothing was stripped)")
    stop_reason = reply["stop_reason"]
    return {
        "custom_id": make_custom_id(item_id, spec.tag, replicate), "item_id": item_id, "model": spec.repo,
        "replicate": replicate, "kind": "main", "batch_id": None, "result_type": "succeeded",
        "response_model": spec.repo, "message_id": None, "stop_reason": stop_reason, "stop_details": None,
        "usage": {"input_tokens": reply["input_tokens"], "output_tokens": reply["output_tokens"],
                  "cache_creation_input_tokens": None, "cache_read_input_tokens": None,
                  "thinking_tokens": 0, "service_tier": None, "inference_geo": None},
        "thinking_tokens": 0, "cost_usd": 0.0, "text": reply["text"], "content_types": ["text"],
        "refused": False, "truncated": stop_reason == "max_tokens", "error_type": None,
        "error_message": None, "problems": problems,
        "readout": "V", "tag": spec.tag, "revision": revision, "seed": seed,
    }


# ----------------------------------------------------------------------------------------------------
# Records for one batch of items
# ----------------------------------------------------------------------------------------------------
def _base(spec: OpenModel, revision: str, readout: str, item_id: str, seq: str) -> dict[str, Any]:
    return {"readout": readout, "item_id": item_id, "model": spec.repo, "tag": spec.tag,
            "revision": revision, "length": len(seq), "problems": []}


def _add_sequence_fields(model: Any, tokenizer: Any, records: list[dict[str, Any]], seqs: Sequence[str],
                         batch_size: int) -> None:
    for form in SEQ_FORMS:
        results = sequence_loglik(model, tokenizer, seqs, form, batch_size)
        for record, result in zip(records, results, strict=True):
            for name, value in result.items():
                record[f"{name}_{form}"] = value
            if not result["prefix_same"] and not result["absorbed"]:
                record["problems"].append(f"{form}: the prefix tokens changed but no character was absorbed")


def sequence_records(model: Any, tokenizer: Any, spec: OpenModel, revision: str,
                     batch: Sequence[tuple[str, str]], batch_size: int = 1) -> list[dict[str, Any]]:
    """Read-out S for a batch of (item_id, seq): both surface forms in one record per item."""
    records = [_base(spec, revision, "S", item_id, seq) for item_id, seq in batch]
    _add_sequence_fields(model, tokenizer, records, [seq for _, seq in batch], batch_size)
    return records


def memory_records(model: Any, tokenizer: Any, spec: OpenModel, revision: str,
                   batch: Sequence[tuple[str, str]], batch_size: int = 1) -> list[dict[str, Any]]:
    """Read-out M for a batch of (item_id, seq): the S fields (for the natural-minus-shuffled gap) and the
    greedy continuation of the first half."""
    seqs = [seq for _, seq in batch]
    records = [_base(spec, revision, "M", item_id, seq) for item_id, seq in batch]
    _add_sequence_fields(model, tokenizer, records, seqs, batch_size)
    for record, result in zip(records, prefix_continuation(model, tokenizer, seqs, batch_size), strict=True):
        record.update(result)
    return records


def yes_no_records(model: Any, tokenizer: Any, spec: OpenModel, revision: str,
                   batch: Sequence[tuple[str, str]], form: str, sets: Mapping[str, Any],
                   batch_size: int = 1) -> list[dict[str, Any]]:
    """Read-out Y for a batch of (item_id, seq)."""
    seqs = [seq for _, seq in batch]
    results = yes_no_scores(model, tokenizer, seqs, form, spec.thinking_switch, sets, batch_size)
    records = []
    for (item_id, seq), result in zip(batch, results, strict=True):
        record = _base(spec, revision, "Y", item_id, seq)
        record.update(result, form=form)
        if result["low_joint_mass"]:
            record["problems"].append(f"Yes and No together hold only {result['joint_mass']:.3f} of the "
                                      f"next-token probability (top token {result['top_token']!r})")
        records.append(record)
    return records


def verbal_records(model: Any, tokenizer: Any, spec: OpenModel, revision: str,
                   batch: Sequence[tuple[str, str]], seed: int, replicate: int,
                   max_new_tokens: int = MAX_NEW_TOKENS,
                   overrides: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
    """Read-out V for a batch of (item_id, seq): the registered prompt as the single user message."""
    if spec.kind != "chat":
        raise OpenArmError(f"{spec.repo} is a base model; the verbal read-out is for chat models only")
    rows = [_encode(tokenizer, chat_text(tokenizer, prompts.render(seq), spec.thinking_switch))
            for _, seq in batch]
    call_seed = item_seed(seed, replicate, "|".join(item_id for item_id, _ in batch))
    replies = generate_replies(model, tokenizer, rows, call_seed, max_new_tokens, overrides)
    return [verbal_record(spec, revision, item_id, replicate, reply, call_seed,
                          has_thinking_block(tokenizer, reply))
            for (item_id, _), reply in zip(batch, replies, strict=True)]


# ----------------------------------------------------------------------------------------------------
# Running a read-out over items, resumably
# ----------------------------------------------------------------------------------------------------
def read_records(path: str | os.PathLike[str]) -> list[dict[str, Any]]:
    """The records already in an output file. A last line without its newline is the trace of a killed
    run: it is cut off (only that incomplete line) so the item is done again. A complete line that is
    not JSON is an error, never skipped."""
    path = Path(path)
    if not path.exists():
        return []
    data = path.read_bytes()
    if data and not data.endswith(b"\n"):
        data = data[: data.rfind(b"\n") + 1]
        with open(path, "r+b") as handle:
            handle.truncate(len(data))
    records = []
    for number, line in enumerate(data.decode("utf-8").splitlines(), start=1):
        try:
            records.append(json.loads(line))
        except ValueError:
            raise OpenArmError(f"{path} line {number} is not a JSON record") from None
    return records


def run_readout(model: Any, tokenizer: Any, spec: OpenModel, revision: str, readout: str,
                items: Sequence[tuple[str, str]], out: str | os.PathLike[str], *, seed: int = 0,
                replicate: int = 1, batch_size: int | None = None, max_new_tokens: int = MAX_NEW_TOKENS,
                overrides: Mapping[str, Any] | None = None, yn_form: str = "auto",
                log: Callable[[str], None] | None = None) -> dict[str, Any]:
    """Run one read-out over (item_id, seq) pairs and append one JSON line per item to `out`.

    Items already in `out` are skipped, so a killed run continues where it stopped; a file that holds
    another model, revision or read-out is refused. Items are processed shortest first so that batches
    waste little padding. Each batch is flushed to disk before the next one starts."""
    if readout not in READOUTS:
        raise OpenArmError(f"readout must be one of {READOUTS}, got {readout!r}")
    if readout == "V" and spec.kind != "chat":
        raise OpenArmError(f"{spec.repo} is a base model; the verbal read-out is for chat models only")
    batch_size = batch_size or DEFAULT_BATCH[readout]
    form = ("chat" if spec.kind == "chat" else "plain") if yn_form == "auto" else yn_form
    if readout == "Y" and (form not in YN_TEMPLATES or (form == "chat" and spec.kind != "chat")):
        raise OpenArmError(f"yes/no form {form!r} is not available for {spec.repo}")

    def key(item_id: str) -> str:
        return make_custom_id(item_id, spec.tag, replicate) if readout == "V" else item_id

    key_field = "custom_id" if readout == "V" else "item_id"
    existing = read_records(out)
    for record in existing:
        found = (record.get("model"), record.get("revision"), record.get("readout"))
        wanted = (spec.repo, revision, readout)
        if found != wanted:
            raise OpenArmError(f"{out} already holds records of {found}, not of {wanted}")
    done = {record[key_field] for record in existing}
    order = sorted(items, key=lambda item: (len(item[1]), item[0]))
    todo = [item for item in order if key(item[0]) not in done]
    sets = answer_token_sets(tokenizer) if readout == "Y" else None
    contexts: dict[str, str] = {}
    n_problems = 0
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "a", encoding="utf-8") as handle:
        for start in range(0, len(todo), batch_size):
            batch = todo[start : start + batch_size]
            if readout == "V":
                records = verbal_records(model, tokenizer, spec, revision, batch, seed, replicate,
                                         max_new_tokens, overrides)
            elif readout == "Y":
                records = yes_no_records(model, tokenizer, spec, revision, batch, form, sets, batch_size)
            elif readout == "S":
                records = sequence_records(model, tokenizer, spec, revision, batch, batch_size)
            else:
                records = memory_records(model, tokenizer, spec, revision, batch, batch_size)
            for record in records:
                for name in SEQ_FORMS:
                    context = record.get(f"context_{name}")
                    if context is not None and contexts.setdefault(name, context) != context:
                        record["problems"].append(
                            f"{name}: conditioned on {context!r} but earlier items on {contexts[name]!r}; "
                            "the scores are not log-likelihoods of the same kind of string")
                n_problems += bool(record["problems"])
                handle.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
            if log is not None:
                log(f"{readout} {spec.tag}: {min(start + batch_size, len(todo))}/{len(todo)} items")
    return {"n_items": len(items), "n_skipped": len(items) - len(todo), "n_written": len(todo),
            "n_with_problems": n_problems, "batch_size": batch_size,
            "yn_form": form if readout == "Y" else None, "contexts": contexts, "answer_token_sets": sets}


# ----------------------------------------------------------------------------------------------------
# Loading a model: whole, on one GPU, in bfloat16 or float32, or not at all
# ----------------------------------------------------------------------------------------------------
_SNAPSHOT_FILES = ["*.json", "*.safetensors", "*.txt", "*.jinja", "*.model"]
# Bytes per parameter. float32 doubles the memory and removes the rounding of bfloat16. Measured on Qwen3-0.6B
# (runs/open_numerics: 32 development variants, float32 at batch 1 as the reference), bfloat16 moved a sequence
# score by a median 0.13 nat (largest 0.52) and a yes/no score by a median 0.08 nat (largest 0.21), and it
# reversed 17 of 48 within-domain yes/no comparisons; float32 at batch 8 moved no score by more than 0.0002 nat.
# Read-outs that are scores (Y, S, M) therefore default to float32; text generation (V) does not need it.
DTYPE_BYTES = {"bfloat16": 2, "float32": 4}
SCORE_DTYPE = "float32"
TEXT_DTYPE = "bfloat16"


def default_dtype(readout: str) -> str:
    """The dtype a read-out runs in unless asked otherwise."""
    return TEXT_DTYPE if readout == "V" else SCORE_DTYPE
FIT_MARGIN = 1.10            # activations and the attention cache on top of the weights
FIT_EXTRA_BYTES = 1 << 30    # CUDA context and allocator slack


def count_safetensors_params(folder: str | os.PathLike[str]) -> int:
    """Number of stored parameters, read from the headers of the .safetensors files (no tensor is loaded).

    A safetensors file starts with an 8-byte little-endian header length and a JSON header that gives
    each tensor's shape. Counting from the files does not depend on the dtype they were saved in."""
    total = 0
    files = sorted(Path(folder).glob("*.safetensors"))
    if not files:
        raise OpenArmError(f"no .safetensors weights in {folder}")
    for file in files:
        with open(file, "rb") as handle:
            (size,) = struct.unpack("<Q", handle.read(8))
            header = json.loads(handle.read(size))
        for name, entry in header.items():
            if name == "__metadata__":
                continue
            count = 1
            for dim in entry["shape"]:
                count *= int(dim)
            total += count
    return total


def bytes_needed(n_params: float, dtype: str = "bfloat16") -> int:
    """GPU memory asked for before a model is loaded in `dtype`: weights, a margin, and fixed overhead."""
    if dtype not in DTYPE_BYTES:
        raise OpenArmError(f"dtype must be one of {sorted(DTYPE_BYTES)}, got {dtype!r}")
    return int(n_params * DTYPE_BYTES[dtype] * FIT_MARGIN) + FIT_EXTRA_BYTES


def check_fits(n_params: float, free_bytes: int, what: str = "the model", dtype: str = "bfloat16") -> int:
    """Refuse a model whose weights in `dtype` would not fit the free GPU memory. There is deliberately no
    fallback: a quantised or partly CPU-offloaded model would be a different model or a silent crawl, and a
    silent drop from float32 to bfloat16 would change the numbers without saying so."""
    need = bytes_needed(n_params, dtype)
    if need > free_bytes:
        raise OpenArmError(f"{what} needs about {need / 2**30:.1f} GiB in {dtype} ({n_params / 1e9:.2f} B "
                           f"parameters) but only {free_bytes / 2**30:.1f} GiB of GPU memory is free; "
                           "refusing to load (no quantisation, no CPU offload)")
    return need


def _version_tuple(text: str) -> tuple[int, ...]:
    return tuple(int(part) for part in re.findall(r"\d+", text.split("+")[0])[:3])


def load_model(spec: OpenModel, device: str = "cuda",
               dtype: str = "bfloat16") -> tuple[Any, Any, dict[str, Any]]:
    """Download (or find in the cache) and load one registry model on one GPU, in bfloat16 or float32.

    The commit that is loaded is the one the snapshot folder is named after, and the weights are read from
    that folder, so the revision in the manifest is the one that ran. Returns (model, tokenizer, meta)."""
    import tokenizers
    import torch
    import transformers
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if _version_tuple(transformers.__version__) < _version_tuple(spec.min_transformers):
        raise OpenArmError(f"{spec.repo} needs transformers >= {spec.min_transformers}; "
                           f"this environment has {transformers.__version__}")
    if not device.startswith("cuda") or not torch.cuda.is_available():
        raise OpenArmError("a CUDA device is required: the models are never run on CPU")
    if dtype not in DTYPE_BYTES:
        raise OpenArmError(f"dtype must be one of {sorted(DTYPE_BYTES)}, got {dtype!r}")
    torch_dtype = getattr(torch, dtype)
    # float32 products stay float32: TF32 would round them to about 10 bits on the hardware that has it.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    free, total = torch.cuda.mem_get_info(torch.device(device))
    check_fits(spec.params * 1e9, free, f"{spec.repo} (card size)", dtype)
    folder = snapshot_download(spec.repo, allow_patterns=_SNAPSHOT_FILES)
    revision = Path(folder).name
    if not _SHA.fullmatch(revision):
        raise OpenArmError(f"cannot read the commit of {spec.repo} from its snapshot folder {folder}")
    n_stored = count_safetensors_params(folder)
    need = check_fits(n_stored, free, spec.repo, dtype)
    tokenizer = AutoTokenizer.from_pretrained(folder)
    try:                     # asked for directly: what counts as a "fast" tokenizer changed between releases
        tokenizer("a b", add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    except Exception as error:
        raise OpenArmError(f"the tokenizer of {spec.repo} gives no character offsets ({error})") from None
    dtype_arg = "dtype" if _version_tuple(transformers.__version__) >= (4, 56) else "torch_dtype"
    model = AutoModelForCausalLM.from_pretrained(folder, **{dtype_arg: torch_dtype})
    model = model.eval().to(device)
    params = list(model.parameters())
    wrong = [p for p in params
             if p.device.type != "cuda" or (p.is_floating_point() and p.dtype != torch_dtype)]
    if wrong:
        raise OpenArmError(f"{len(wrong)} parameter tensors are not {dtype} on the GPU after loading")
    loaded = getattr(model.config, "_commit_hash", None)
    if loaded is not None and loaded != revision:
        raise OpenArmError(f"loaded commit {loaded} is not the snapshot commit {revision}")
    if spec.kind == "chat" and not tokenizer.chat_template:
        raise OpenArmError(f"{spec.repo} is registered as a chat model but ships no chat template")
    template = tokenizer.chat_template if isinstance(tokenizer.chat_template, str) else None
    meta = {
        **asdict(spec), "card_nothink_sampling": dict(spec.card_nothink_sampling),
        "revision": revision, "dtype": str(params[0].dtype), "device": str(params[0].device),
        "gpu": torch.cuda.get_device_name(torch.device(device)), "gpu_total_bytes": int(total),
        "gpu_free_bytes_before_load": int(free), "bytes_needed": int(need),
        "gpu_allocated_bytes_after_load": int(torch.cuda.memory_allocated(torch.device(device))),
        "n_params_stored": int(n_stored), "n_params_model": int(sum(p.numel() for p in params)),
        "training_mode": bool(model.training), "torch": torch.__version__, "cuda_build": torch.version.cuda,
        "allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32),
        "transformers": transformers.__version__, "tokenizers": tokenizers.__version__,
        "tokenizer_class": type(tokenizer).__name__, "bos_token": tokenizer.bos_token,
        "eos_token": tokenizer.eos_token, "pad_token": tokenizer.pad_token,
        "chat_template_sha256": _sha(template) if template else None,
        "generation_config": json.loads(json.dumps(model.generation_config.to_dict(), default=str)),
    }
    return model, tokenizer, meta


# ----------------------------------------------------------------------------------------------------
# Manifest
# ----------------------------------------------------------------------------------------------------
def run_identity(meta: Mapping[str, Any], readout: str, seed: int, replicate: int,
                 settings: Mapping[str, Any]) -> dict[str, Any]:
    """Everything that must be the same for two sessions to write into one output file."""
    keep = ("repo", "tag", "family", "kind", "thinking_switch", "revision", "dtype", "torch", "transformers",
            "tokenizers", "chat_template_sha256", "n_params_stored")
    return {"model": {name: meta.get(name) for name in keep}, "readout": readout, "seed": seed,
            "replicate": replicate, "settings": dict(settings), "fingerprints": fingerprints(),
            "code_sha256": {"openmodels.py": code_sha256()}}


def manifest_path(out: str | os.PathLike[str]) -> Path:
    return Path(str(out) + ".manifest.json")


def open_manifest(out: str | os.PathLike[str], identity: Mapping[str, Any]) -> dict[str, Any]:
    """Start or continue the manifest beside an output file. Continuing with a different identity (other
    revision, code, wording, seed, library version or decoding settings) is refused: the two halves of the
    file would not be the same experiment."""
    path = manifest_path(out)
    identity = json.loads(json.dumps(identity, sort_keys=True, default=str))
    if path.exists():
        manifest = json.loads(path.read_text(encoding="utf-8"))
        old = manifest.get("identity")
        if old != identity:
            old = old or {}
            names = sorted(name for name in set(old) | set(identity) if old.get(name) != identity.get(name))
            raise OpenArmError(f"{path} was written by a different set-up (differs in: {names}); "
                               "use another --out")
        return manifest
    if Path(out).exists() and Path(out).stat().st_size:
        raise OpenArmError(f"{out} has records but no manifest; use another --out")
    return {"identity": identity, "sessions": []}


def save_manifest(out: str | os.PathLike[str], manifest: Mapping[str, Any]) -> None:
    """Write the manifest whole, through a temporary file, so a killed run cannot leave half of it."""
    path = manifest_path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(manifest, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    os.replace(temporary, path)

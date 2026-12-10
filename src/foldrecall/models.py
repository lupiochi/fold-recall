"""Models outside the registered price table: open-weight models we serve ourselves, or any priced endpoint.

`register(model, tag, input_usd_per_mtok, output_usd_per_mtok)` adds an entry to the tables of llm.py in
memory (llm.py is frozen); `unregister`, `added` undo and list. Registered Claude models cannot be replaced or
shadowed. Prices are US dollars per million tokens, zero by default, so the spending caps never bind; cached
input is priced as plain input, which can only overstate a bill. A tag is 2 to 12 letters or digits:
custom_ids split on "_"."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from foldrecall import llm

# The registered tables as they are when this module is first imported, before anything is added.
FROZEN_MODELS: frozenset[str] = frozenset(llm.PRICES)
FROZEN_TAGS: frozenset[str] = frozenset(llm.MODEL_TAGS.values())
_TAG = re.compile(r"[A-Za-z0-9]{2,12}")
_MODEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/@+-]{0,199}")  # hub ids, Ollama tags, served names


@dataclass(frozen=True)
class ModelSpec:
    """One model added to the tables."""

    model: str
    tag: str
    input_usd_per_mtok: float = 0.0
    output_usd_per_mtok: float = 0.0

    @property
    def free(self) -> bool:
        return self.input_usd_per_mtok == 0.0 and self.output_usd_per_mtok == 0.0


_added: dict[str, ModelSpec] = {}


def _price(label: str, value: float) -> float:
    usable = not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)
    if not usable or value < 0:
        raise ValueError(
            f"{label} must be a finite number of US dollars per million tokens, zero or more; got {value!r}"
        )
    return float(value)


def register(
    model: str,
    tag: str,
    input_usd_per_mtok: float = 0.0,
    output_usd_per_mtok: float = 0.0,
) -> ModelSpec:
    """Add one model to the price, cache and tag tables of llm, in memory. Returns what was added.

    Registering the same model again with the same values changes nothing. Anything that would alter an
    existing entry is refused: a registered Claude model, a tag already in use, or the same model with other
    values (unregister it first).
    """
    if not isinstance(model, str) or not _MODEL.fullmatch(model):
        raise ValueError(f"not a usable model name: {model!r}")
    if not isinstance(tag, str) or not _TAG.fullmatch(tag):
        raise ValueError(
            f"a tag is 2 to 12 letters or digits (it sits between underscores in a custom_id); got {tag!r}"
        )
    spec = ModelSpec(
        model,
        tag,
        _price("input_usd_per_mtok", input_usd_per_mtok),
        _price("output_usd_per_mtok", output_usd_per_mtok),
    )
    if model in FROZEN_MODELS:
        raise ValueError(f"{model} is a registered model of the study; its entry cannot be replaced")
    if model in _added:
        if _added[model] == spec:
            return spec
        raise ValueError(f"{model} is already registered as {_added[model]}; unregister it first")
    if model in llm.PRICES or model in llm.MODEL_TAGS:
        raise ValueError(f"{model} already has an entry that this module did not add")
    owner = llm._TAG_MODELS.get(tag)
    if tag in FROZEN_TAGS or owner is not None:
        raise ValueError(f"the tag {tag!r} already belongs to {owner}")
    llm.PRICES[model] = {"input": spec.input_usd_per_mtok, "output": spec.output_usd_per_mtok}
    llm.CACHE_READ[model] = 1.0
    llm.MODEL_TAGS[model] = tag
    llm._TAG_MODELS[tag] = model
    _added[model] = spec
    return spec


def unregister(model: str) -> None:
    """Remove a model this module added. A registered Claude model, or an unknown one, is an error."""
    if model not in _added:
        raise KeyError(f"{model!r} was not added by this module")
    spec = _added.pop(model)
    for table, key in (
        (llm.PRICES, model),
        (llm.CACHE_READ, model),
        (llm.MODEL_TAGS, model),
        (llm._TAG_MODELS, spec.tag),
    ):
        table.pop(key, None)


def added() -> list[ModelSpec]:
    """The models added so far, in the order they were added."""
    return list(_added.values())


def is_added(model: str) -> bool:
    return model in _added

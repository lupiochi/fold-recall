"""The in-memory registry of models outside the frozen price table. No network, no model, no key."""

import copy

import pytest

from foldrecall import llm, models

LOCAL = "Qwen/Qwen3-8B"
TAG = "q3x8b"
USAGE = {"input_tokens": 1000, "output_tokens": 500}


def tables():
    return copy.deepcopy((llm.PRICES, llm.CACHE_READ, llm.MODEL_TAGS, llm._TAG_MODELS))


@pytest.fixture(autouse=True)
def clean_registry():
    """Every test starts and ends with the tables as the frozen file defines them."""
    before = tables()
    yield
    for spec in models.added():
        models.unregister(spec.model)
    assert tables() == before


def test_nothing_is_added_on_import():
    assert models.added() == []
    assert set(llm.PRICES) == set(models.FROZEN_MODELS) == set(llm.MODEL_TAGS)
    assert set(llm._TAG_MODELS) == set(models.FROZEN_TAGS)


def test_a_self_hosted_model_is_free_and_gets_an_id():
    spec = models.register(LOCAL, TAG)
    assert spec == models.ModelSpec(LOCAL, TAG) and spec.free and models.is_added(LOCAL)
    assert llm.cost(LOCAL, USAGE, batch=False) == 0.0
    custom_id = llm.make_custom_id("0123abcd_x", LOCAL, 2)
    assert custom_id == f"m_{TAG}_r2_0123abcd_x"
    assert llm.parse_custom_id(custom_id) == llm.RequestKey("0123abcd_x", LOCAL, 2, "main")


def test_a_priced_endpoint_is_charged_and_cached_input_is_never_cheaper():
    models.register("gateway/some-model", "gw1", input_usd_per_mtok=2.0, output_usd_per_mtok=6.0)
    assert llm.cost("gateway/some-model", USAGE, batch=False) == pytest.approx((1000 * 2.0 + 500 * 6.0) / 1e6)
    cached = {**USAGE, "cache_read_input_tokens": 1000}
    assert llm.cost("gateway/some-model", cached, batch=False) == pytest.approx(
        (2000 * 2.0 + 500 * 6.0) / 1e6
    )


def test_the_registered_models_keep_their_entries():
    before = tables()
    models.register(LOCAL, TAG)
    for table, frozen in zip(tables(), before, strict=True):
        assert {key: table[key] for key in frozen} == frozen
    models.unregister(LOCAL)
    assert tables() == before


def test_registering_twice_with_the_same_values_changes_nothing():
    first = models.register(LOCAL, TAG)
    assert models.register(LOCAL, TAG) == first
    assert models.added() == [first]


@pytest.mark.parametrize(
    "model, tag, kwargs, message",
    [
        ("claude-opus-5-5", "new1", {}, "registered model of the study"),
        (LOCAL, "o55", {}, "already belongs to claude-opus-5-5"),
        (LOCAL, "has_underscore", {}, "letters or digits"),
        (LOCAL, "x", {}, "letters or digits"),
        (LOCAL, "waytoolongtag1", {}, "letters or digits"),
        ("", TAG, {}, "not a usable model name"),
        ("bad name with spaces", TAG, {}, "not a usable model name"),
        (LOCAL, TAG, {"input_usd_per_mtok": -1.0}, "input_usd_per_mtok"),
        (LOCAL, TAG, {"output_usd_per_mtok": float("nan")}, "output_usd_per_mtok"),
        (LOCAL, TAG, {"input_usd_per_mtok": True}, "input_usd_per_mtok"),
    ],
)
def test_what_is_refused(model, tag, kwargs, message):
    with pytest.raises(ValueError, match=message):
        models.register(model, tag, **kwargs)
    assert models.added() == []


def test_an_entry_cannot_be_changed_or_its_tag_reused():
    models.register(LOCAL, TAG)
    with pytest.raises(ValueError, match="unregister it first"):
        models.register(LOCAL, TAG, input_usd_per_mtok=1.0)
    with pytest.raises(ValueError, match="unregister it first"):
        models.register(LOCAL, "other1")
    with pytest.raises(ValueError, match=f"already belongs to {LOCAL}"):
        models.register("Qwen/Qwen3-4B", TAG)
    assert [spec.model for spec in models.added()] == [LOCAL]


def test_only_what_was_added_can_be_removed():
    with pytest.raises(KeyError):
        models.unregister("claude-opus-5-5")
    with pytest.raises(KeyError):
        models.unregister("never/registered")
    assert "claude-opus-5-5" in llm.PRICES

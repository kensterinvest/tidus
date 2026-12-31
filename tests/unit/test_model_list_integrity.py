"""Checks on the shipped model list and on how OpenRouter rows become entries.

These load the real config files, so a sync or a hand edit that adds the same
model twice, or an enabled model nothing can call, fails CI.
"""

from __future__ import annotations

import re
from collections import defaultdict
from datetime import UTC, date, datetime
from pathlib import Path

import pytest
import yaml

from tidus.adapters.adapter_factory import list_adapters
from tidus.models.model_registry import ModelSpec
from tidus.registry.validators import InvariantValidator, SchemaValidator
from tidus.sync.auto_promote import _KNOWN_VENDORS, _NATIVE_VENDORS, AutoPromoter
from tidus.sync.discovery.base import DiscoveredModel
from tidus.sync.openrouter_id_map import (
    base_listings_first,
    canonical_from_openrouter,
    is_repriced_variant,
)
from tidus.sync.pricing.hardcoded_source import _KNOWN_PRICES
from tidus.sync.retired_models import is_unavailable

_CONFIG = Path(__file__).resolve().parents[2] / "config"


def _load(name: str) -> list[dict]:
    return yaml.safe_load((_CONFIG / name).read_text(encoding="utf-8"))["models"]


def _all_models() -> list[dict]:
    return _load("models.yaml") + _load("models.auto.yaml")


def test_no_model_is_listed_twice_under_different_spellings():
    seen: dict[str, list[str]] = defaultdict(list)
    for m in _all_models():
        seen[re.sub(r"[^a-z0-9]", "", m["model_id"].lower())].append(m["model_id"])
    assert {k: v for k, v in seen.items() if len(v) > 1} == {}


def test_every_enabled_model_can_be_dispatched():
    """An enabled entry needs a native adapter or an OpenRouter route."""
    adapters = set(list_adapters())
    stranded = [
        m["model_id"]
        for m in _all_models()
        if m.get("enabled", True) and not m.get("route_id") and m["vendor"] not in adapters
    ]
    assert stranded == []


def test_native_vendors_all_have_an_adapter():
    assert set(list_adapters()) >= _NATIVE_VENDORS


def test_anthropic_ids_use_the_dash_form():
    dotted = [m["model_id"] for m in _all_models() if m["vendor"] == "anthropic" and "." in m["model_id"]]
    assert dotted == []


@pytest.mark.parametrize(
    ("or_id", "expected"),
    [
        ("anthropic/claude-opus-5.6", "claude-opus-5-6"),
        ("anthropic/claude-haiku-9.1:batch", "claude-haiku-9-1"),
        ("openai/gpt-6.2-sol", "gpt-6.2-sol"),
    ],
)
def test_only_anthropic_versions_are_rewritten(or_id, expected):
    assert canonical_from_openrouter(or_id) == expected


def test_standard_listing_wins_over_a_cheaper_variant():
    rows = [{"id": "x/m:batch"}, {"id": "x/m"}, {"id": "x/m:tee"}]
    assert base_listings_first(rows)[0]["id"] == "x/m"
    assert is_repriced_variant("x/m:batch") and not is_repriced_variant("x/m")


def _disc(vendor_id: str, vendor: str) -> DiscoveredModel:
    return DiscoveredModel(
        model_id=canonical_from_openrouter(vendor_id),
        vendor_id=vendor_id,
        vendor=vendor,
        display_name=vendor_id,
        source_name="openrouter-discovery",
        retrieved_at=datetime.now(UTC),
        raw_metadata={
            "pricing": {"prompt": "0.000001", "completion": "0.000002"},
            "context_length": 100000,
        },
    )


@pytest.mark.parametrize("vendor", sorted(_KNOWN_VENDORS - _NATIVE_VENDORS))
async def test_vendors_without_an_adapter_get_an_openrouter_route(tmp_path, vendor):
    result = await AutoPromoter(auto_yaml_path=tmp_path / "a.yaml").run(
        discovered=[_disc(f"{vendor}/some-model", vendor)], hand_curated_ids=set()
    )
    assert [m.route_id for m in result.promoted] == [f"{vendor}/some-model"]


@pytest.mark.parametrize(
    ("vendor_id", "vendor"),
    [
        ("thinkingmachines/inkling-small:batch", "thinkingmachines"),
        ("z-ai/glm-5:tee", "zhipu"),
    ],
)
async def test_repriced_variants_are_not_promoted(tmp_path, vendor_id, vendor):
    result = await AutoPromoter(auto_yaml_path=tmp_path / "a.yaml").run(
        discovered=[_disc(vendor_id, vendor)], hand_curated_ids=set()
    )
    assert result.promoted == []
    assert result.skipped_variant == 1


@pytest.mark.parametrize("vendor_id",
    ["anthropic/claude-mythos-5.2", "openai/gpt-5-mini", "openai/gpt-6.2-cyber", "deepseek/deepseek-v3.2"],
)
async def test_models_the_vendor_does_not_offer_are_not_promoted(tmp_path, vendor_id):
    result = await AutoPromoter(auto_yaml_path=tmp_path / "a.yaml").run(
        discovered=[_disc(vendor_id, vendor_id.split("/")[0])], hand_curated_ids=set()
    )
    assert result.promoted == []
    assert result.skipped_unavailable == 1


def test_pro_mode_listings_leave_one_sync_after_the_clean_up():
    assert not is_unavailable("openai/gpt-6.2-sol-pro", date(2027, 1, 3))
    assert is_unavailable("openai/gpt-6.2-sol-pro", date(2027, 1, 4))
    assert not is_unavailable("openai/gpt-5.4-pro", date(2027, 1, 4))


def test_announced_shutdown_takes_effect_on_its_date():
    assert not is_unavailable("openai/gpt-4o", date(2027, 1, 13))
    assert is_unavailable("openai/gpt-4o:batch", date(2027, 1, 14))


def test_shipped_list_passes_the_checks_the_sync_applies():
    """One entry that breaks these rules makes the sync reject the whole update."""
    models = _all_models()
    assert SchemaValidator().validate(models) == []
    assert InvariantValidator().validate([ModelSpec.model_validate(m) for m in models]) == []


def test_vendor_price_table_covers_exactly_the_models_called_directly():
    """OpenRouter sets the price of what it serves; the table sets the rest."""
    curated = {m["model_id"]: m for m in _load("models.yaml") if m.get("enabled", True)}
    routed = {k for k, m in curated.items() if m.get("route_id")}
    direct = {k for k, m in curated.items() if not m.get("route_id") and not m.get("is_local")}
    assert routed & set(_KNOWN_PRICES) == set()
    assert direct - set(_KNOWN_PRICES) == set()


def test_shipped_prices_match_the_vendor_price_table():
    wrong = {
        m["model_id"]: (m["input_price"], m["output_price"])
        for m in _load("models.yaml")
        if m.get("enabled", True) and (p := _KNOWN_PRICES.get(m["model_id"]))
        and (m["input_price"], m["output_price"]) != pytest.approx((p["input"], p["output"]))
    }
    assert wrong == {}


async def test_open_weight_openai_models_are_routed_through_openrouter(tmp_path):
    result = await AutoPromoter(auto_yaml_path=tmp_path / "a.yaml").run(
        discovered=[_disc("openai/gpt-oss-20b", "openai")], hand_curated_ids=set()
    )
    assert result.promoted[0].route_id == "openai/gpt-oss-20b"


async def test_long_prompt_price_is_kept_for_automatic_entries(tmp_path):
    row = _disc("openai/gpt-9", "openai")
    row.raw_metadata["pricing"]["overrides"] = [
        {"utc_days": ["saturday"], "prompt": "0.0000001", "completion": "0.0000001"},
        {"min_prompt_tokens": 272000, "prompt": "0.000002", "completion": "0.000003"},
    ]
    result = await AutoPromoter(auto_yaml_path=tmp_path / "a.yaml").run(
        discovered=[row], hand_curated_ids=set()
    )
    (spec,) = result.promoted
    assert spec.long_prompt_threshold == 272000
    assert spec.long_prompt_input_price == pytest.approx(0.002)
    assert spec.long_prompt_output_price == pytest.approx(0.003)

"""Unit tests for reconcile_curated_specs (tidus/registry/reconcile.py).

The price sync builds each catalog revision from the previous one, so a model
keeps whatever spec first entered the database. Models that were auto-promoted
before being curated in models.yaml kept the auto-promote defaults, and curated
edits never reached routing (2026-12-16: 24 curated models, e.g. claude-fable-5
live as tier 3, chat only).
"""

from __future__ import annotations

from datetime import date

from tidus.models.model_registry import Capability, ModelSpec, ModelTier, TokenizerType
from tidus.registry.reconcile import reconcile_curated_specs


def _auto_promoted(model_id: str = "flagship", **overrides) -> ModelSpec:
    """A spec shaped like the auto-promote defaults, as stored in the database."""
    fields = {
        "model_id": model_id,
        "display_name": f"[auto-promoted] {model_id}",
        "vendor": "acme",
        "tier": ModelTier.economy,
        "max_context": 128000,
        "input_price": 0.004,
        "output_price": 0.02,
        "tokenizer": TokenizerType.tiktoken_cl100k,
        "latency_p50_ms": 1500,
        "capabilities": [Capability.chat],
        "min_complexity": "simple",
        "max_complexity": "moderate",
        "fallbacks": [],
        "route_id": "acme/flagship",
        "last_price_check": date(2026, 12, 16),
        "released_at": date(2026, 9, 1),
    }
    fields.update(overrides)
    return ModelSpec(**fields)


def _curated(model_id: str = "flagship", **overrides) -> ModelSpec:
    """The same model as curated in models.yaml, with stale seed prices."""
    fields = {
        "model_id": model_id,
        "vendor": "acme",
        "tier": ModelTier.premium,
        "max_context": 200000,
        "input_price": 0.001,
        "output_price": 0.002,
        "tokenizer": TokenizerType.tiktoken_cl100k,
        "latency_p50_ms": 2200,
        "capabilities": [Capability.chat, Capability.code, Capability.reasoning],
        "min_complexity": "complex",
        "max_complexity": "critical",
        "fallbacks": ["backup-model"],
        "last_price_check": date(2026, 1, 1),
    }
    fields.update(overrides)
    return ModelSpec(**fields)


def test_curated_fields_replace_auto_promoted_defaults():
    specs = {"flagship": _auto_promoted()}

    reconcile_curated_specs(specs, {"flagship": _curated()})

    spec = specs["flagship"]
    assert spec.tier == ModelTier.premium
    assert spec.capabilities == [Capability.chat, Capability.code, Capability.reasoning]
    assert (spec.min_complexity, spec.max_complexity) == ("complex", "critical")
    assert spec.max_context == 200000
    assert spec.latency_p50_ms == 2200
    assert spec.fallbacks == ["backup-model"]
    assert spec.display_name == ""


def test_invalid_complexity_level_in_database_is_replaced():
    specs = {"flagship": _auto_promoted(min_complexity="trivial")}

    reconcile_curated_specs(specs, {"flagship": _curated(min_complexity="simple")})

    assert specs["flagship"].min_complexity == "simple"


def test_sync_managed_fields_keep_their_database_values():
    specs = {"flagship": _auto_promoted()}

    reconcile_curated_specs(specs, {"flagship": _curated()})

    spec = specs["flagship"]
    assert (spec.input_price, spec.output_price) == (0.004, 0.02)
    assert spec.last_price_check == date(2026, 12, 16)


def test_unset_optional_yaml_values_do_not_erase_database_values():
    specs = {"flagship": _auto_promoted()}

    reconcile_curated_specs(specs, {"flagship": _curated()})  # curated sets no route_id / released_at

    assert specs["flagship"].route_id == "acme/flagship"
    assert specs["flagship"].released_at == date(2026, 9, 1)


def test_optional_values_set_in_yaml_win():
    specs = {"flagship": _auto_promoted()}

    reconcile_curated_specs(
        specs, {"flagship": _curated(route_id="acme/direct", released_at=date(2026, 8, 15))}
    )

    assert specs["flagship"].route_id == "acme/direct"
    assert specs["flagship"].released_at == date(2026, 8, 15)


def test_models_missing_from_models_yaml_are_untouched():
    auto_only = _auto_promoted("auto-only")
    specs = {"auto-only": auto_only}

    records = reconcile_curated_specs(specs, {"flagship": _curated()})

    assert specs["auto-only"] is auto_only
    assert records == []


def test_returns_one_record_per_changed_field():
    specs = {"flagship": _auto_promoted(), "steady": _curated("steady")}

    records = reconcile_curated_specs(specs, {"flagship": _curated(), "steady": _curated("steady")})

    assert {r["model_id"] for r in records} == {"flagship"}  # "steady" already matches
    by_field = {r["field"]: r for r in records}
    assert (by_field["tier"]["old_value"], by_field["tier"]["new_value"]) == (
        ModelTier.economy,
        ModelTier.premium,
    )
    assert "input_price" not in by_field
    assert "route_id" not in by_field

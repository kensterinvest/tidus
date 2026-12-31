"""Some vendors charge a higher rate for the whole request once the prompt passes
a threshold (Claude Haiku 5.5: 5x above 100K tokens). Estimates, budgets and
recorded cost must all use that rate, or a long prompt is billed at a fraction of
its real price.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tidus.cost.engine import CostEngine
from tidus.models.model_registry import Capability, ModelSpec, ModelTier, TokenizerType
from tidus.router.registry import ModelRegistry

ROOT = Path(__file__).resolve().parents[2]


def _spec(**extra) -> ModelSpec:
    return ModelSpec(
        model_id="m",
        vendor="test",
        tier=ModelTier(3),
        max_context=200_000,
        input_price=0.0001,
        output_price=0.0005,
        tokenizer=TokenizerType.anthropic,
        capabilities=[Capability.chat],
        **extra,
    )


TIERED = {
    "long_prompt_threshold": 100_000,
    "long_prompt_input_price": 0.0005,
    "long_prompt_output_price": 0.0025,
}


def test_prompt_at_threshold_uses_base_price():
    assert _spec(**TIERED).estimate_cost(100_000, 1_000) == pytest.approx(0.0105)


def test_whole_request_uses_higher_price_above_threshold():
    assert _spec(**TIERED).estimate_cost(100_001, 1_000) == pytest.approx(0.0525005)


def test_model_without_long_prompt_price_is_unchanged():
    assert _spec().estimate_cost(150_000, 1_000) == pytest.approx(0.0155)


def test_engine_estimate_uses_long_prompt_price():
    est = CostEngine(buffer_pct=0.0).estimate_from_counts(_spec(**TIERED), 150_000, 1_000)
    assert est.estimated_cost_usd == pytest.approx(0.0775)


def test_threshold_without_prices_is_rejected():
    with pytest.raises(ValueError, match="long_prompt"):
        _spec(long_prompt_threshold=100_000)


def test_haiku_5_5_carries_its_long_prompt_price():
    spec = ModelRegistry.load(str(ROOT / "config" / "models.yaml"), auto_path=None).get("claude-haiku-5-5")
    assert spec.estimate_cost(100_001, 0) == pytest.approx(0.0500005)

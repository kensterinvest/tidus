"""Regression tests: the complexity-range check must tolerate unknown strings.

ModelSpec.min_complexity / max_complexity are plain ``str`` fields, so catalog
data can carry a value outside the Complexity enum (2026-12-13: a hand-added
entry used ``trivial``, and the price sync copied it into the live catalog).
The matcher built ``Complexity(value)`` *before* its ``.get(..., default)``
lookup, so an unknown value raised ValueError and failed the whole routing
request instead of falling back to the open-ended default.
"""

from __future__ import annotations

from datetime import date

from tidus.models.guardrails import GuardrailPolicy
from tidus.models.model_registry import Capability, ModelSpec, ModelTier, TokenizerType
from tidus.models.routing import RejectionReason
from tidus.models.task import Complexity, Domain, Privacy, TaskDescriptor
from tidus.router.capability_matcher import CapabilityMatcher


def _make_spec(min_complexity: str = "simple", max_complexity: str = "critical") -> ModelSpec:
    return ModelSpec(
        model_id="catalog-model",
        vendor="acme",
        tier=ModelTier.mid,
        max_context=200000,
        input_price=0.001,
        output_price=0.002,
        tokenizer=TokenizerType.tiktoken_cl100k,
        capabilities=[Capability.chat],
        min_complexity=min_complexity,
        max_complexity=max_complexity,
        fallbacks=[],
        last_price_check=date(2026, 1, 1),
    )


def _make_task(complexity: Complexity) -> TaskDescriptor:
    return TaskDescriptor(
        team_id="team-eng",
        complexity=complexity,
        domain=Domain.chat,
        privacy=Privacy.public,
        estimated_input_tokens=10,
        messages=[{"role": "user", "content": "hello"}],
    )


def test_unknown_min_complexity_falls_back_to_lowest_level():
    matcher = CapabilityMatcher(GuardrailPolicy())
    spec = _make_spec(min_complexity="trivial")

    eligible, _ = matcher.filter([spec], _make_task(Complexity.simple))

    assert [s.model_id for s in eligible] == ["catalog-model"]


def test_unknown_max_complexity_falls_back_to_highest_level():
    matcher = CapabilityMatcher(GuardrailPolicy())
    spec = _make_spec(max_complexity="extreme")

    eligible, _ = matcher.filter([spec], _make_task(Complexity.critical))

    assert [s.model_id for s in eligible] == ["catalog-model"]


def test_known_range_still_rejects_task_outside_it():
    matcher = CapabilityMatcher(GuardrailPolicy())
    spec = _make_spec(min_complexity="complex")

    eligible, rejected = matcher.filter([spec], _make_task(Complexity.simple))

    assert eligible == []
    assert [r.rejection_reason for r in rejected] == [RejectionReason.complexity_mismatch]

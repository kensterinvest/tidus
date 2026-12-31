"""AutoPromoter — converts discovered+priced models into routable entries.

The weekly sync used to surface new vendor models as "pending review" rows
in the magazine and stop there. Promotion required a human edit to
`config/models.yaml` + `hardcoded_source.py` before routing would consider
the new model. That manual step accumulated months of backlog.

This module closes the loop: when discovery surfaces a model with usable
pricing from OpenRouter, the promoter writes a conservative ModelSpec to
`config/models.auto.yaml`. ModelRegistry.load() merges that file in
alongside the hand-curated catalog (auto entries lose conflicts), so the
next pipeline run picks the model up and starts routing to it.

Guardrails (aggressive promotion, but bounded):
  * Vendor must be in the known allow-list. Promotes Google, Anthropic,
    OpenAI, DeepSeek, xAI, Mistral, Moonshot, Cohere, Qwen — same set
    Tidus already has adapters for. A new "Foobar AI" model gets surfaced
    in the discovery report but never auto-promoted.
  * Both prompt AND completion pricing must be > 0. Free-tier or
    unpriced entries are ignored.
  * Models matching obvious junk patterns (`:free`, `:beta`, `:nightly`,
    `-preview`, `-experimental`, `-test`) are skipped. Pre-GA gates
    promotion behind an explicit yaml edit.
  * Defaults are deliberately conservative: tier=3 (economy),
    max_complexity=moderate, no fallbacks, enabled=true. Capabilities start
    at [chat] and are enriched with metadata-derived facts only — multimodal
    (non-text input modality) and long_context (>=200K window). Quality
    capabilities (code/reasoning/agents) and high tiers stay reserved for
    hand-curated models.yaml. These defaults don't preempt premium routing
    for high-stakes traffic but do make the model selectable for
    simple/moderate tasks.

Kill-switch:
  Setting `auto_promote_enabled=False` turns the whole pass into a no-op
  while leaving the file in place. The next run rebuilds from a clean
  slate when re-enabled.

File format:
  Same schema as `config/models.yaml`. Header comment marks it as
  generated — operators should NOT hand-edit it.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import structlog
import yaml

from tidus.models.model_registry import ModelSpec
from tidus.sync.ai_verifier import (
    ClaudeDiscoveryVerifier,
    ClaudeMarketPriceVerifier,
    DiscoveryCandidate,
    MarketCandidate,
)
from tidus.sync.discovery.base import DiscoveredModel
from tidus.sync.retired_models import is_unavailable

log = structlog.get_logger(__name__)


# Vendors with a NATIVE execution adapter in tidus/adapters/. Served directly
# (no OpenRouter markup); route_id stays None.
_NATIVE_VENDORS: frozenset[str] = frozenset({
    "openai", "anthropic", "google", "mistral", "deepseek", "xai", "moonshot",
})

# Expanded, vetted vendors WITHOUT a native adapter — served via the universal
# OpenRouter execution adapter. These get route_id set (the exec id + the
# "is-OpenRouter-served" marker the openrouter_routing_enabled flag gates on).
# Their routing is OFF by default until that flag is flipped.
_OPENROUTER_VENDORS: frozenset[str] = frozenset({
    "nvidia", "minimax", "tencent", "amazon", "baidu",
    "ai21", "allenai", "bytedance", "bytedance-seed", "arcee-ai",
    "zhipu",
    # No native adapter exists for these, so without a route_id an auto-promoted
    # entry would be eligible for routing and then fail at dispatch.
    "cohere", "qwen", "alibaba", "meta", "perplexity",
    # Labs with general-purpose models and public per-token prices, added
    # 2026-12-31. Role-play fine-tunes, single-purpose tools (code apply,
    # tool-call extraction) and routers stay out on purpose.
    "stepfun", "xiaomi", "thinkingmachines", "sakana", "inclusionai",
    "upstage", "prime-intellect", "reflection", "writer", "ibm-granite",
    "liquid", "fireworks", "rekaai",
})

# Vendors we promote at all (native OR OpenRouter-served). A vendor outside this
# set is left in the magazine's Pending-Review backlog, non-routable.
_KNOWN_VENDORS: frozenset[str] = _NATIVE_VENDORS | _OPENROUTER_VENDORS

# Tokenizer guess by vendor — best-effort. Wrong guess just means worse
# token-count estimates; routing still works.
_TOKENIZER_BY_VENDOR: dict[str, str] = {
    "openai":    "tiktoken_o200k",
    "anthropic": "anthropic",
    "google":    "google",
    "mistral":   "sentencepiece",
    "deepseek":  "tiktoken_cl100k",
    "xai":       "tiktoken_cl100k",
    "moonshot":  "tiktoken_cl100k",
    "cohere":    "tiktoken_cl100k",
    "qwen":      "tiktoken_cl100k",
    "alibaba":   "tiktoken_cl100k",
    "meta":      "tiktoken_cl100k",
    "zhipu":     "tiktoken_cl100k",
}

# Modality strings OpenRouter reports in architecture.input_modalities that imply
# the model accepts more than text. Used to enrich an auto-promoted model's
# capability list beyond the bare ["chat"] default — factual, metadata-derived,
# and therefore safe to auto-claim (unlike code/reasoning, which require a human
# capability judgement and remain reserved for hand-curated models.yaml entries).
_MULTIMODAL_INPUT_MODALITIES: frozenset[str] = frozenset({"image", "audio", "video"})

# Context length at/above which we add the long_context capability. 200K is the
# point where long-document workloads become viable across the 2026 lineup.
_LONG_CONTEXT_THRESHOLD = 200_000


def _infer_capabilities(raw_meta: dict, context_length: int) -> list[str]:
    """Derive a capability list from OpenRouter metadata.

    Always includes ``chat``. Adds ``multimodal`` when the model declares a
    non-text input modality, and ``long_context`` when its window meets the
    threshold. Deliberately conservative: code / reasoning / agents are quality
    judgements that the auto-promoter cannot make safely from metadata, so they
    stay reserved for hand-curated entries.
    """
    caps = ["chat"]
    modalities = raw_meta.get("input_modalities") or []
    if any(m in _MULTIMODAL_INPUT_MODALITIES for m in modalities):
        caps.append("multimodal")
    if context_length >= _LONG_CONTEXT_THRESHOLD:
        caps.append("long_context")
    return caps

# Patterns that mark a model as pre-GA / variant / not-yet-stable. We
# trust the magazine's pending-review surface for these and require a
# hand edit before they route.
_SKIP_PATTERNS: tuple[re.Pattern, ...] = (
    # `batch` and `tee` are the same model at a different price. Promoting one
    # would record a discounted or marked-up price as the standard one.
    re.compile(r":(free|nitro|beta|nightly|experimental|preview|batch|tee)"),
    re.compile(r"-(preview|experimental|test|alpha|beta|nightly)(-|$)"),
    re.compile(r"^(test-|stub-)"),
    # Cheaper only because the vendor may train on what is sent.
    re.compile(r"-contributor$"),
)


@dataclass
class AutoPromoteResult:
    """Returned by AutoPromoter.run() for the weekly_full_sync log line."""

    promoted: list[ModelSpec]            # entries written this run
    skipped_known: int                   # already in the hand-curated yaml
    skipped_unknown_vendor: int          # vendor not in adapter set
    skipped_no_price: int                # missing or zero pricing
    skipped_variant: int                 # `:free`, `-preview`, etc.
    skipped_unavailable: int = 0         # shut down or restricted by the vendor
    ai_rejected: int = 0                 # passed rule-based filters but Claude said no

    @property
    def total_evaluated(self) -> int:
        return (
            len(self.promoted)
            + self.skipped_known
            + self.skipped_unknown_vendor
            + self.skipped_no_price
            + self.skipped_variant
            + self.skipped_unavailable
            + self.ai_rejected
        )


def _is_skip_variant(or_id: str) -> bool:
    return any(p.search(or_id) for p in _SKIP_PATTERNS)


def _parse_pricing(meta: dict) -> tuple[float, float, float, float] | None:
    """Return (input_per_1k, output_per_1k, cache_read_per_1k, cache_write_per_1k)
    or None if the model lacks usable pricing.

    OpenRouter stores per-token prices as decimal strings; Tidus stores
    per-1K floats in ModelSpec. Multiplying by 1000 converts.
    """
    pricing = meta.get("pricing") or {}
    try:
        prompt_per_token = float(pricing.get("prompt") or 0)
        completion_per_token = float(pricing.get("completion") or 0)
    except (TypeError, ValueError):
        return None
    if prompt_per_token <= 0 or completion_per_token <= 0:
        return None
    try:
        cache_r = float(pricing.get("input_cache_read") or 0)
        cache_w = float(pricing.get("input_cache_write") or 0)
    except (TypeError, ValueError):
        cache_r, cache_w = 0.0, 0.0
    return (
        prompt_per_token * 1000,
        completion_per_token * 1000,
        cache_r * 1000,
        cache_w * 1000,
    )


def _parse_long_prompt(meta: dict) -> dict:
    """Return the ModelSpec long-prompt fields, or {} if the price is flat.

    OpenRouter lists a dearer rate for long prompts as an override with
    ``min_prompt_tokens``. ModelSpec holds one step, so the first one is used.
    """
    steps = [
        o for o in (meta.get("pricing") or {}).get("overrides") or []
        if o.get("min_prompt_tokens") and o.get("prompt") and o.get("completion")
    ]
    if not steps:
        return {}
    step = min(steps, key=lambda o: int(o["min_prompt_tokens"]))
    return {
        "long_prompt_threshold": int(step["min_prompt_tokens"]),
        "long_prompt_input_price": float(step["prompt"]) * 1000,
        "long_prompt_output_price": float(step["completion"]) * 1000,
    }


def _build_spec(model: DiscoveredModel, prices: tuple[float, float, float, float]) -> ModelSpec:
    """Build the conservative ModelSpec for an auto-promoted discovery."""
    input_p, output_p, cache_r, cache_w = prices
    raw_meta = model.raw_metadata or {}
    context_length = int(raw_meta.get("context_length") or 8000)
    if context_length <= 0:
        context_length = 8000

    tokenizer = _TOKENIZER_BY_VENDOR.get(model.vendor, "tiktoken_cl100k")
    display = f"[auto-promoted] {model.display_name or model.model_id}"

    # INVARIANT: route_id is set IFF the vendor has no native adapter (served via
    # OpenRouter). It is both the OpenRouter execution id and the marker the
    # routability flag gates on. Native vendors keep route_id=None.
    # gpt-oss is OpenAI's open-weight line: other hosts run it, OpenAI's API does not.
    via_openrouter = (
        model.vendor in _OPENROUTER_VENDORS or model.vendor_id.startswith("openai/gpt-oss-")
    )
    route_id = model.vendor_id if via_openrouter else None

    return ModelSpec.model_validate({
        "model_id":         model.model_id,
        "display_name":     display,
        "vendor":           model.vendor,
        "route_id":         route_id,
        "tier":             3,                       # economy default
        "max_context":      context_length,
        "input_price":      input_p,
        "output_price":     output_p,
        "cache_read_price": cache_r,
        "cache_write_price": cache_w,
        **_parse_long_prompt(raw_meta),
        "tokenizer":        tokenizer,
        "latency_p50_ms":   1500,                    # placeholder; health probe will refine
        "capabilities":     _infer_capabilities(raw_meta, context_length),
        "min_complexity":   "simple",
        "max_complexity":   "moderate",              # never auto-claims critical
        "is_local":         False,
        "enabled":          True,
        "deprecated":       False,
        "fallbacks":        [],                      # operator adds these on review
        "last_price_check": date.today().isoformat(),
    })


def _build_market_spec(model: DiscoveredModel) -> ModelSpec:
    """Build the ModelSpec for a Claude-web-search-discovered model.

    Unlike `_build_spec`, pricing comes from the discoverer's own metadata
    (not OpenRouter) and route_source is stamped "claude_market" — the dark
    marker CapabilityMatcher's gate rejects until
    claude_discovery_routing_enabled flips. route_id stays None: these
    models aren't OpenRouter-served.
    """
    meta = model.raw_metadata or {}
    return ModelSpec.model_validate({
        "model_id":         model.model_id,
        "display_name":     model.display_name or model.model_id,
        "vendor":           model.vendor,
        "tier":             3,                       # economy default, same as OpenRouter path
        "max_context":      int(meta.get("context_length", 128000)),
        "input_price":      float(meta["price_in_per_1k"]),
        "output_price":     float(meta["price_out_per_1k"]),
        "tokenizer":        _TOKENIZER_BY_VENDOR.get(model.vendor, "tiktoken_cl100k"),
        "capabilities":     ["chat"],
        "min_complexity":   "simple",
        "max_complexity":   "moderate",
        "route_source":     "claude_market",         # DARK until claude_discovery_routing_enabled
        "last_price_check": date.today().isoformat(),
    })


class AutoPromoter:
    """Promotes priced, vendor-known discovered models into models.auto.yaml.

    Designed to be called from `scripts/weekly_full_sync.py` AFTER
    discovery returns its report and BEFORE the price-sync pipeline runs.
    Writing happens before pipeline.run_price_sync_cycle() so the
    pipeline picks the new entries up in `yaml_by_id` on the same cycle.
    """

    def __init__(
        self,
        *,
        auto_yaml_path: str | Path = "config/models.auto.yaml",
        enabled: bool = True,
        ai_verifier: ClaudeDiscoveryVerifier | None = None,
        market_verifier: ClaudeMarketPriceVerifier | None = None,
    ) -> None:
        self._path = Path(auto_yaml_path)
        self._enabled = enabled
        self._ai_verifier = ai_verifier
        self._market_verifier = market_verifier

    async def run(
        self,
        *,
        discovered: Iterable[DiscoveredModel],
        hand_curated_ids: set[str],
    ) -> AutoPromoteResult:
        """Evaluate discovered models and rewrite config/models.auto.yaml.

        The auto-yaml is fully rewritten each run — entries that no longer
        show up in discovery, or that an operator has since promoted to
        hand-curated, disappear automatically. First-seen timestamps live
        in discovered_models.json, not here.
        """
        promoted: list[ModelSpec] = []
        skipped_known = 0
        skipped_unknown_vendor = 0
        skipped_no_price = 0
        skipped_variant = 0
        skipped_unavailable = 0
        seen_canonicals: set[str] = set()

        if not self._enabled:
            log.info("auto_promote_disabled")
            return AutoPromoteResult(
                promoted=[],
                skipped_known=0,
                skipped_unknown_vendor=0,
                skipped_no_price=0,
                skipped_variant=0,
            )

        # Materialize once — `discovered` may be a generator, and the AI
        # verifier branch below reads it a second time.
        discovered = list(discovered)

        # Claude-web-search-discovered candidates take a separate path: they
        # carry their own claimed pricing (raw_metadata["price_in_per_1k"] /
        # "price_out_per_1k"), not OpenRouter's "pricing" dict, and are
        # independently price-checked by ClaudeMarketPriceVerifier rather
        # than the rule-based filters below. The rest of `discovered` flows
        # through the existing OpenRouter promotion path unchanged.
        claude_models = [m for m in discovered if (m.raw_metadata or {}).get("claude_sourced")]
        openrouter_models = [m for m in discovered if not (m.raw_metadata or {}).get("claude_sourced")]

        for model in openrouter_models:
            canonical = model.model_id
            if not canonical or canonical in seen_canonicals:
                continue
            seen_canonicals.add(canonical)

            if canonical in hand_curated_ids:
                # Operator has explicitly vetted this id — leave it alone.
                skipped_known += 1
                continue

            if model.vendor not in _KNOWN_VENDORS:
                skipped_unknown_vendor += 1
                continue

            if _is_skip_variant(model.vendor_id or canonical):
                skipped_variant += 1
                continue

            if is_unavailable(model.vendor_id or canonical, date.today()):
                skipped_unavailable += 1
                continue

            prices = _parse_pricing(model.raw_metadata or {})
            if prices is None:
                skipped_no_price += 1
                continue

            try:
                spec = _build_spec(model, prices)
            except Exception as exc:
                log.warning(
                    "auto_promote_spec_build_failed",
                    model_id=canonical,
                    error=str(exc),
                )
                continue

            promoted.append(spec)
            log.info(
                "auto_promoted",
                model_id=canonical,
                vendor=model.vendor,
                input_price=spec.input_price,
                output_price=spec.output_price,
            )

        # AI confirmation pass — the rule-based filters above are the floor;
        # Claude is the ceiling. Closes the gap where a plausible-looking
        # name + plausible-looking price slips past structural rules.
        ai_rejected_count = 0
        if self._ai_verifier and self._ai_verifier.is_available and promoted:
            discovered_by_id = {d.model_id: d for d in discovered}
            candidates: list[DiscoveryCandidate] = []
            for spec in promoted:
                disc = discovered_by_id.get(spec.model_id)
                candidates.append(
                    DiscoveryCandidate(
                        model_id=spec.model_id,
                        vendor=spec.vendor,
                        openrouter_id=(disc.vendor_id if disc else spec.model_id),
                        display_name=(disc.display_name if disc else None),
                        input_price_per_1m=spec.input_price * 1000,
                        output_price_per_1m=spec.output_price * 1000,
                    )
                )
            verdict = await self._ai_verifier.verify(candidates)
            log.info(
                "auto_promote_ai_verify_complete",
                candidates=len(candidates),
                accepted=len(verdict.accepted),
                rejected=len(verdict.rejected),
                skipped=verdict.skipped,
            )
            if verdict.rejected:
                rejected_ids = {r.candidate.model_id for r in verdict.rejected}
                promoted = [s for s in promoted if s.model_id not in rejected_ids]
                ai_rejected_count = len(verdict.rejected)

        # Claude-market pass — independent web-search price cross-check
        # (Task 5's ClaudeMarketPriceVerifier) instead of the rule-based
        # filters above. Fail-open when no verifier is wired: accept-through,
        # same posture as the OpenRouter path when ai_verifier is absent.
        if claude_models:
            claude_by_id = {m.model_id: m for m in claude_models}
            market_candidates = [
                MarketCandidate(
                    model_id=m.model_id,
                    vendor=m.vendor,
                    input_price_per_1k=float(m.raw_metadata["price_in_per_1k"]),
                    output_price_per_1k=float(m.raw_metadata["price_out_per_1k"]),
                    sources=m.raw_metadata.get("sources", []),
                )
                for m in claude_models
            ]
            if self._market_verifier and self._market_verifier.is_available:
                market_verdict = await self._market_verifier.verify(market_candidates)
                accepted_ids = {c.model_id for c in market_verdict.accepted}
                log.info(
                    "auto_promote_market_verify_complete",
                    candidates=len(market_candidates),
                    accepted=len(market_verdict.accepted),
                    rejected=len(market_verdict.rejected),
                    skipped=market_verdict.skipped,
                )
                ai_rejected_count += len(market_verdict.rejected)
            else:
                accepted_ids = {c.model_id for c in market_candidates}

            for model_id in accepted_ids:
                model = claude_by_id[model_id]
                try:
                    promoted.append(_build_market_spec(model))
                except Exception as exc:
                    log.warning(
                        "auto_promote_market_spec_build_failed",
                        model_id=model_id,
                        error=str(exc),
                    )

        self._write_file(promoted)
        return AutoPromoteResult(
            promoted=promoted,
            skipped_known=skipped_known,
            skipped_unknown_vendor=skipped_unknown_vendor,
            skipped_no_price=skipped_no_price,
            skipped_variant=skipped_variant,
            skipped_unavailable=skipped_unavailable,
            ai_rejected=ai_rejected_count,
        )

    def _write_file(self, specs: list[ModelSpec]) -> None:
        """Atomically rewrite the auto.yaml file. Empty list → file with just
        the header (so an operator can still see the alarm: "auto promoter
        ran but nothing qualified")."""
        self._path.parent.mkdir(parents=True, exist_ok=True)

        header = (
            "# Tidus auto-promoted model catalog — DO NOT EDIT BY HAND.\n"
            "# Generated by tidus/sync/auto_promote.py on each weekly sync.\n"
            "# Entries are vendor-discovered models with live pricing that\n"
            "# have NOT been hand-vetted. To promote an entry to vetted status,\n"
            "# copy it to config/models.yaml and remove it from here (the next\n"
            "# sync would otherwise rewrite it back).\n"
            "#\n"
            "# Safety: ModelRegistry.load() drops auto entries whose model_id\n"
            "# also appears in models.yaml — hand-curated always wins.\n"
        )

        payload = {
            "models": [
                spec.model_dump(mode="json", exclude_none=False)
                for spec in specs
            ]
        }

        tmp = self._path.with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8") as f:
            f.write(header)
            yaml.safe_dump(
                payload,
                f,
                sort_keys=False,
                default_flow_style=False,
                allow_unicode=True,
            )
        tmp.replace(self._path)

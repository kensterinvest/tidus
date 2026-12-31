"""HardcodedSource — wraps the built-in verified-prices dict.

Always available (is_available=True). Confidence=0.7 reflects that prices
are manually maintained and may lag actual vendor changes by days-to-weeks.
"""

from __future__ import annotations

from datetime import UTC, date, datetime

from tidus.sync.pricing.base import PriceQuote, PricingSource

# Prices verified: 2026-12-31. Updated by host's sync_pricing.py script.
# Source: official vendor pricing pages (direct API prices, not OpenRouter).
# All prices in $/1K tokens. $/1M = value * 1000.
#
# Only models Tidus calls at the vendor belong here. A model served through
# OpenRouter (it has a route_id) costs what OpenRouter charges, so it is left out.
# These prices win over OpenRouter's while _EFFECTIVE_DATE is recent (see
# consensus.py). Move that date only after checking the vendor pages.
_KNOWN_PRICES: dict[str, dict[str, float]] = {
    # ── OpenAI ───────────────────────────────────────────────────────────────
    "o3":                        {"input": 0.002,     "output": 0.008},    # $2/$8 per 1M (updated Apr-17)
    "o4-mini":                   {"input": 0.0011,    "output": 0.0044},   # $1.10/$4.40 per 1M (shut down Oct-23-2026)
    "gpt-4.1":                   {"input": 0.002,     "output": 0.008},    # $2/$8 per 1M
    "gpt-4.1-mini":              {"input": 0.0004,    "output": 0.0016},   # $0.40/$1.60 per 1M
    "gpt-4.1-nano":              {"input": 0.0001,    "output": 0.0004},   # $0.10/$0.40 per 1M
    "gpt-4o":                    {"input": 0.0025,    "output": 0.01},     # $2.50/$10 per 1M
    "gpt-4o-mini":               {"input": 0.00015,   "output": 0.0006},   # $0.15/$0.60 per 1M
    "gpt-5-codex":               {"input": 0.00125,   "output": 0.01},     # $1.25/$10 per 1M
    "codex-mini-latest":         {"input": 0.00075,   "output": 0.003},    # $0.75/$3 per 1M

    # ── Anthropic ────────────────────────────────────────────────────────────
    "claude-fable-5-2":          {"input": 0.008,     "output": 0.04, "cache_read": 0.2e-3, "cache_write": 10e-3},     # $8/$40 per 1M (new Nov-09, 20% cut from 5.1)
    "claude-opus-4-7":           {"input": 0.005,     "output": 0.025, "cache_read": 0.5e-3, "cache_write": 6.25e-3},    # $5/$25 per 1M (new Apr-17)
    "claude-opus-4-6":           {"input": 0.005,     "output": 0.025, "cache_read": 0.5e-3, "cache_write": 6.25e-3},    # $5/$25 per 1M (updated Apr-17)
    "claude-opus-4-5":           {"input": 0.005,     "output": 0.025},    # $5/$25 per 1M (legacy) # deprecated 2026-11-23 (retires 2027-01-22)
    "claude-sonnet-4-6":         {"input": 0.003,     "output": 0.015, "cache_read": 0.3e-3, "cache_write": 3.75e-3},    # $3/$15 per 1M
    "claude-sonnet-4-5":         {"input": 0.003,     "output": 0.015},    # $3/$15 per 1M (legacy) # deprecated 2026-11-30 (retired)
    "claude-haiku-4-5":          {"input": 0.001,     "output": 0.005, "cache_read": 0.1e-3, "cache_write": 1.25e-3},    # $1/$5 per 1M (updated Apr-17)
    "claude-opus-5":             {"input": 0.005,     "output": 0.025, "cache_read": 0.5e-3, "cache_write": 6.25e-3},    # $5/$25 per 1M (legacy)
    "claude-sonnet-5":           {"input": 0.002,     "output": 0.01, "cache_read": 0.2e-3, "cache_write": 2.5e-3},     # $2/$10 per 1M (legacy)
    "claude-fable-5-1":          {"input": 0.01,      "output": 0.05, "cache_read": 0.25e-3, "cache_write": 12.5e-3},     # $10/$50 per 1M (new Oct-11)
    "claude-opus-5-5":           {"input": 0.004,     "output": 0.02, "cache_read": 0.2e-3, "cache_write": 5e-3},     # $4/$20 per 1M (new Oct-11)
    "claude-sonnet-5-5":         {"input": 0.002,     "output": 0.01, "cache_read": 0.1e-3, "cache_write": 2.5e-3},     # $2/$10 per 1M (new Oct-11)
    "claude-opus-5-6":           {"input": 0.004,     "output": 0.02, "cache_read": 0.2e-3, "cache_write": 5e-3},     # $4/$20 per 1M (new Dec-21)
    "claude-sonnet-5-6":         {"input": 0.002,     "output": 0.01, "cache_read": 0.1e-3, "cache_write": 2.5e-3},     # $2/$10 per 1M (new Dec-21)
    "claude-haiku-5-5":          {"input": 0.0001,    "output": 0.0005, "cache_read": 0.01e-3, "cache_write": 0.125e-3},   # $0.10/$0.50 per 1M (new Oct-11)

    # ── Google ────────────────────────────────────────────────────────────────
    "gemini-3.8-flash":          {"input": 0.0015,    "output": 0.0075, "cache_read": 0.15e-3},   # $1.50/$7.50 per 1M from Jan-01-2027 (was $0.75/$3.75)
    "gemini-4-argon":            {"input": 0.004,     "output": 0.02},     # $4/$20 per 1M (promo $2/$10 ended Nov-30-2026)
    "gemini-4-carbon":           {"input": 0.004,     "output": 0.02, "cache_read": 0.2e-3},     # $4/$20 per 1M (promo $2/$10 ended Nov-30-2026)
    "gemini-4-neon":             {"input": 0.003,     "output": 0.015, "cache_read": 0.15e-3},    # $3/$15 per 1M (released Nov-18-2026)
    "gemini-3.6-flash":          {"input": 0.0015,    "output": 0.0075, "cache_read": 0.15e-3},   # $1.50/$7.50 per 1M from Jan-01-2027 (was $0.75/$3.75)
    "gemini-3.1-pro":            {"input": 0.002,     "output": 0.012, "cache_read": 0.2e-3},    # $2/$12 per 1M
    "gemini-3.1-flash":          {"input": 0.001,     "output": 0.004},    # $1/$4 per 1M
    "gemini-2.5-pro":            {"input": 0.00125,   "output": 0.01},     # $1.25/$10 per 1M
    "gemini-2.5-flash":          {"input": 0.0003,    "output": 0.0025},   # $0.30/$2.50 per 1M
    "gemini-2.0-flash":          {"input": 0.0001,    "output": 0.0004},   # $0.10/$0.40 per 1M

    # ── Mistral ───────────────────────────────────────────────────────────────
    "mistral-large-4":           {"input": 0.0007,    "output": 0.0021, "cache_read": 0.07e-3},   # $0.70/$2.10 per 1M
    "mistral-large-3":           {"input": 0.0005,    "output": 0.0015},   # $0.50/$1.50 per 1M (675B Dec-25 price cut)
    "mistral-medium":            {"input": 0.0004,    "output": 0.002},    # $0.40/$2 per 1M
    "mistral-small":             {"input": 0.0001,    "output": 0.0003},   # $0.10/$0.30 per 1M
    "mistral-nemo":              {"input": 0.00015,   "output": 0.00015},  # $0.15/$0.15 per 1M
    "codestral":                 {"input": 0.0002,    "output": 0.0006},   # $0.20/$0.60 per 1M
    "devstral":                  {"input": 0.0004,    "output": 0.002},    # $0.40/$2 per 1M
    "devstral-small":            {"input": 0.0001,    "output": 0.0003},   # $0.10/$0.30 per 1M

    # ── DeepSeek ─────────────────────────────────────────────────────────────
    "deepseek-r1":               {"input": 0.0007,    "output": 0.0025},   # $0.70/$2.50 per 1M (updated Apr-17)
    "deepseek-v3":               {"input": 0.00032,   "output": 0.00089},  # $0.32/$0.89 per 1M (updated Apr-17)
    "deepseek-v4":               {"input": 0.0003,    "output": 0.0005},   # $0.30/$0.50 per 1M
    "deepseek-v4-1-flash":       {"input": 0.00015,   "output": 0.0006, "cache_read": 0.003e-3},   # $0.15/$0.60 per 1M off-peak (released Sep-10-2026)

    # ── xAI ──────────────────────────────────────────────────────────────────
    "grok-4":                    {"input": 0.003,     "output": 0.015},    # $3/$15 per 1M (released Jul-2025)
    "grok-4.5":                  {"input": 0.002,     "output": 0.006, "cache_read": 0.3e-3},    # $2/$6 per 1M (new Jul-2026)
    "grok-4.6":                  {"input": 0.002,     "output": 0.006, "cache_read": 0.5e-3},    # $2/$6 per 1M (released Aug-12-2026, 500K ctx)
    "grok-4.7":                  {"input": 0.002,     "output": 0.006, "cache_read": 0.5e-3},    # $2/$6 per 1M (released Sep-21-2026, 500K ctx)
    "grok-3":                    {"input": 0.003,     "output": 0.015},    # $3/$15 per 1M
    "grok-3-fast":               {"input": 0.005,     "output": 0.025},    # $5/$25 per 1M
    "grok-build-0.1":            {"input": 0.001,     "output": 0.002},    # $1/$2 per 1M (256K ctx, agentic coding, released May-20-2026)

    # ── Moonshot / Kimi ───────────────────────────────────────────────────────
    "kimi-k2.5":                 {"input": 0.0006,    "output": 0.0025},   # $0.60/$2.50 per 1M

    # ── Cohere (disabled in YAML but prices tracked) ──────────────────────────
    "command-r-plus":            {"input": 0.0025,    "output": 0.01},     # $2.50/$10 per 1M
    "command-r":                 {"input": 0.00015,   "output": 0.0006},   # $0.15/$0.60 per 1M

    # ── Qwen (partially disabled in YAML but prices tracked) ─────────────────
    "qwen-max":                  {"input": 0.00104,   "output": 0.00416},  # $1.04/$4.16 per 1M
    "qwen-plus":                 {"input": 0.00026,   "output": 0.00078},  # $0.26/$0.78 per 1M
    "qwen-flash":                {"input": 0.0004,    "output": 0.0012},   # $0.40/$1.20 per 1M

    # ── Perplexity (disabled in YAML but prices tracked) ─────────────────────
    "sonar-pro":                 {"input": 0.003,     "output": 0.015},    # $3/$15 per 1M
    "sonar":                     {"input": 0.001,     "output": 0.001},    # $1/$1 per 1M

    # ── Groq (hosted inference) ───────────────────────────────────────────────
    "groq-llama4-maverick":      {"input": 0.0005,    "output": 0.0015},   # $0.50/$1.50 per 1M
    "groq-deepseek-r1":          {"input": 0.001,     "output": 0.003},    # $1/$3 per 1M

    # ── Together AI (hosted inference) ───────────────────────────────────────
    "together-llama4-maverick":  {"input": 0.00027,   "output": 0.00085},  # $0.27/$0.85 per 1M

    # ── 2026-06-27 flagship refresh ──────────────────────────────────────────
    # Current top-tier models. Prices cross-checked vs live OpenRouter +
    # official vendor pages 2026-06-27. $/1K (= $/1M ÷ 1000).
    "gpt-5.5":                   {"input": 0.005,     "output": 0.03, "cache_read": 0.5e-3},     # $5/$30 per 1M
    "gpt-5.5-pro":               {"input": 0.03,      "output": 0.18},     # $30/$180 per 1M
    "gpt-5.1-codex-max":         {"input": 0.00125,   "output": 0.01},     # $1.25/$10 per 1M
    "claude-opus-4-8":           {"input": 0.005,     "output": 0.025, "cache_read": 0.5e-3, "cache_write": 6.25e-3},    # $5/$25 per 1M
    # In the automatic list; OpenRouter adds 10% to this one
    "gpt-5.6-sol":               {"input": 0.005, "output": 0.03, "cache_read": 0.5e-3},  # $5/$30 per 1M
    # 2026-12-31 refresh, read from each vendor's own pricing page
    "gpt-6.3-astra":            {"input": 0.008, "output": 0.04, "cache_read": 0.4e-3},  # $8/$40 per 1M
    "gpt-6.2-astra":            {"input": 0.008, "output": 0.04, "cache_read": 0.4e-3},  # $8/$40 per 1M
    "gpt-6.2-sol":              {"input": 0.002, "output": 0.01, "cache_read": 0.1e-3},  # $2/$10 per 1M
    "gpt-6.1-terra":            {"input": 0.001, "output": 0.005, "cache_read": 0.05e-3},  # $1/$5 per 1M
    "gpt-6-luna":               {"input": 0.0001, "output": 0.0005, "cache_read": 0.01e-3},  # $0.1/$0.5 per 1M
    "gemini-helium":            {"input": 0.0015, "output": 0.0075, "cache_read": 0.075e-3},  # $1.5/$7.5 per 1M
    "gemini-4-hydrogen":        {"input": 0.0015, "output": 0.0075, "cache_read": 0.075e-3},  # $1.5/$7.5 per 1M
    "gemini-3.5-flash-lite":    {"input": 0.0003, "output": 0.0025, "cache_read": 0.03e-3},  # $0.3/$2.5 per 1M
    "mistral-5-flash":          {"input": 0.00021, "output": 0.0006},  # $0.21/$0.6 per 1M
    "mistral-5-nano":           {"input": 0.000105, "output": 0.0003},  # $0.105/$0.3 per 1M
    "kimi-k3.1-pro":            {"input": 0.002, "output": 0.01},  # $2/$10 per 1M
    "kimi-k3":                  {"input": 0.003, "output": 0.015},  # $3/$15 per 1M
    "kimi-k3.2-flash":          {"input": 0.0003, "output": 0.0012},  # $0.3/$1.2 per 1M
    "claude-fable-5":            {"input": 0.01,      "output": 0.05, "cache_read": 1e-3, "cache_write": 12.5e-3},     # $10/$50 per 1M
    "gemini-3.5-flash":          {"input": 0.0015,    "output": 0.009},    # $1.50/$9 per 1M
    "grok-4.3":                  {"input": 0.00125,   "output": 0.0025, "cache_read": 0.2e-3},   # $1.25/$2.50 per 1M
    "deepseek-v4-pro":           {"input": 0.00066,   "output": 0.00198, "cache_read": 0.022e-3},  # $0.66/$1.98 per 1M off-peak (peak $1.32/$3.96; raised Aug-16-2026)
    "deepseek-v4-flash":         {"input": 0.00015,   "output": 0.0006},   # $0.15/$0.60 per 1M off-peak (raised Aug-16-2026)
    "mistral-medium-3-5":        {"input": 0.0015,    "output": 0.0075},   # $1.50/$7.50 per 1M (OpenRouter: mistralai/mistral-medium-3.5)
    "kimi-k2.6":                 {"input": 0.00095,   "output": 0.004},    # $0.95/$4.00 per 1M (price increase Oct-2026)
}

_EFFECTIVE_DATE = date(2026, 12, 31)
_CONFIDENCE = 0.7


class HardcodedSource(PricingSource):
    """Built-in price table — always available, confidence=0.7."""

    @property
    def source_name(self) -> str:
        return "hardcoded"

    @property
    def confidence(self) -> float:
        return _CONFIDENCE

    async def fetch_quotes(self) -> list[PriceQuote]:
        now = datetime.now(UTC)
        return [
            PriceQuote(
                model_id=model_id,
                input_price=prices["input"],
                output_price=prices["output"],
                cache_read_price=prices.get("cache_read", 0.0),
                cache_write_price=prices.get("cache_write", 0.0),
                currency="USD",
                effective_date=_EFFECTIVE_DATE,
                retrieved_at=now,
                source_name=self.source_name,
                source_confidence=_CONFIDENCE,
            )
            for model_id, prices in _KNOWN_PRICES.items()
        ]

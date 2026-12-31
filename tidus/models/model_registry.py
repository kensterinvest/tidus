from datetime import date, datetime
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ModelTier(int, Enum):
    """Cost tiers — lower number = more expensive, more capable."""
    premium = 1
    mid = 2
    economy = 3
    local = 4


class TokenizerType(str, Enum):
    tiktoken_cl100k = "tiktoken_cl100k"   # GPT-3.5, DeepSeek, Grok, Kimi
    tiktoken_o200k = "tiktoken_o200k"     # GPT-4o, GPT-4.1, GPT-5
    anthropic = "anthropic"               # Claude (count_tokens API endpoint)
    sentencepiece = "sentencepiece"       # Mistral family
    google = "google"                     # Gemini (generativeai SDK)
    ollama = "ollama"                     # Local models via Ollama tokenize endpoint


class Capability(str, Enum):
    chat = "chat"
    code = "code"
    reasoning = "reasoning"
    extraction = "extraction"
    classification = "classification"
    summarization = "summarization"
    creative = "creative"
    multimodal = "multimodal"
    long_context = "long_context"
    agents = "agents"


class ModelSpec(BaseModel):
    """Full specification for a single AI model in the registry.

    extra='ignore' ensures that spec_json entries with fields added in future
    schema versions are silently dropped when loaded by an older router,
    preserving backward compatibility during rolling upgrades.

    Example:
        spec = ModelSpec(
            model_id="claude-haiku-4-5",
            vendor="anthropic",
            tier=ModelTier.economy,
            max_context=200000,
            input_price=0.0008,
            output_price=0.004,
            tokenizer=TokenizerType.anthropic,
            capabilities=[Capability.chat, Capability.extraction],
            min_complexity="simple",
            max_complexity="moderate",
        )
    """

    model_config = ConfigDict(extra="ignore")

    model_id: str = Field(..., description="Unique identifier matching adapter lookup")
    display_name: str = Field("", description="Human-readable name shown in dashboard")
    vendor: str = Field(..., description="Matches AbstractModelAdapter.vendor constant")
    tier: ModelTier

    # Pricing (USD per 1K tokens; 0.0 for local)
    max_context: int = Field(..., gt=0, description="Maximum context window in tokens")
    input_price: float = Field(..., ge=0.0, description="USD per 1K input tokens")
    output_price: float = Field(..., ge=0.0, description="USD per 1K output tokens")
    cache_read_price: float = Field(0.0, ge=0.0, description="USD per 1K cache-read tokens (0.0 if unsupported)")
    cache_write_price: float = Field(0.0, ge=0.0, description="USD per 1K cache-write tokens (0.0 if unsupported)")

    # Some vendors charge a higher rate for the WHOLE request once the prompt
    # exceeds a threshold (e.g. Claude Haiku 5.5 above 100K tokens).
    long_prompt_threshold: int | None = Field(None, gt=0, description="Input tokens above which long-prompt prices apply")
    long_prompt_input_price: float | None = Field(None, ge=0.0, description="USD per 1K input tokens above the threshold")
    long_prompt_output_price: float | None = Field(None, ge=0.0, description="USD per 1K output tokens above the threshold")

    tokenizer: TokenizerType
    latency_p50_ms: int = Field(1000, gt=0, description="Baseline median latency; updated by health probe")

    capabilities: list[Capability] = Field(default_factory=list)
    min_complexity: str = Field("simple", description="Minimum complexity this model should handle")
    max_complexity: str = Field("critical", description="Maximum complexity this model should handle")

    is_local: bool = Field(False, description="True = self-hosted, no API cost")
    enabled: bool = Field(True, description="False = excluded from routing (auto-set on probe failure)")
    deprecated: bool = Field(False, description="True = vendor EOL; route via fallbacks only")

    fallbacks: list[str] = Field(
        default_factory=list,
        description="Ordered fallback model_ids: cheaper → mid → premium → local",
    )

    # Execution routing. INVARIANT: route_id is set IFF this model is served via
    # the OpenRouter adapter (i.e. its vendor has no native adapter). It is both
    # the OpenRouter execution id (e.g. "nvidia/nemotron-3-ultra-550b-a55b") AND
    # the "is-OpenRouter-served" marker the routability flag gates on. None for
    # natively-served / hand-curated models.
    route_id: str | None = Field(
        None, description="OpenRouter execution id; set iff served via OpenRouter adapter"
    )

    route_source: str | None = Field(
        None,
        description=(
            "Provenance marker for models promoted from a non-consensus source "
            "(e.g. 'claude_market' for Claude web-search discovery). Gated dark "
            "at Stage-1 until the matching routing flag is enabled."
        ),
    )

    last_price_check: date = Field(default_factory=date.today, description="Date of last price sync")
    last_health_check: datetime | None = None
    released_at: date | None = Field(None, description="Official GA release date; used as tie-breaker when scores are equal")

    # Model lifecycle
    retired_at: datetime | None = Field(None, description="Set when model is retired; excluded from routing")
    retirement_reason: str | None = Field(None, description="Human-readable reason for retirement")

    @model_validator(mode="after")
    def _long_prompt_fields_together(self) -> "ModelSpec":
        fields = (self.long_prompt_threshold, self.long_prompt_input_price, self.long_prompt_output_price)
        if any(f is None for f in fields) and any(f is not None for f in fields):
            raise ValueError("long_prompt_threshold and both long_prompt prices must be set together")
        return self

    @property
    def is_free(self) -> bool:
        return self.input_price == 0.0 and self.output_price == 0.0

    def estimate_cost(self, input_tokens: int, output_tokens: int) -> float:
        """Cost in USD for these token counts, without a safety buffer."""
        input_price, output_price = self.input_price, self.output_price
        if self.long_prompt_threshold is not None and input_tokens > self.long_prompt_threshold:
            input_price, output_price = self.long_prompt_input_price, self.long_prompt_output_price
        return (input_tokens / 1000 * input_price) + (output_tokens / 1000 * output_price)

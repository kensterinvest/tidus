"""Models their vendor has shut down, or that ordinary API customers cannot use.

OpenRouter keeps listing some of these because another host still serves them.
Tidus calls native vendors directly, so promoting one would add a model whose
first request fails or is silently answered by a different model.

Keys are OpenRouter ids. A date is the vendor's shutdown day: the model stops
being promoted from that day on, so an announced date can be added early.
Checked against the vendors' own pages on 2026-12-31:
  https://developers.openai.com/api/docs/deprecations
  https://aistudio.google.com/docs/deprecations
  https://platform.claude.com/docs/en/about-claude/model-deprecations
  https://docs.mistral.ai/getting-started/models/models_overview/
  https://api-docs.deepseek.com/updates
  https://platform.kimi.ai/docs/models.md
"""

from __future__ import annotations

import re
from datetime import date

from tidus.sync.openrouter_id_map import strip_variant

SHUTDOWN_DATES: dict[str, date] = {
    # OpenAI
    "openai/codex-mini": date(2026, 2, 12),
    "openai/gpt-5-codex": date(2026, 7, 23),
    "openai/gpt-5.1-codex": date(2026, 7, 23),
    "openai/gpt-5.1-codex-max": date(2026, 7, 23),
    "openai/gpt-5.1-codex-mini": date(2026, 7, 23),
    "openai/gpt-5.2-codex": date(2026, 7, 23),
    "openai/gpt-3.5-turbo": date(2026, 10, 23),
    "openai/gpt-4": date(2026, 10, 23),
    "openai/gpt-4-turbo": date(2026, 10, 23),
    "openai/gpt-4o-2024-05-13": date(2026, 10, 23),
    "openai/gpt-4.1-nano": date(2026, 10, 23),
    "openai/o1": date(2026, 10, 23),
    "openai/o1-pro": date(2026, 10, 23),
    "openai/o3-mini": date(2026, 10, 23),
    "openai/o4-mini": date(2026, 10, 23),
    "openai/gpt-5": date(2026, 12, 11),
    "openai/gpt-5-mini": date(2026, 12, 11),
    "openai/gpt-5-nano": date(2026, 12, 11),
    "openai/gpt-5-pro": date(2026, 12, 11),
    "openai/o3": date(2026, 12, 11),
    "openai/o3-pro": date(2026, 12, 11),
    "openai/gpt-4o": date(2027, 1, 14),
    "openai/gpt-4o-2024-08-06": date(2027, 1, 14),
    "openai/gpt-4o-2024-11-20": date(2027, 1, 14),
    "openai/gpt-4o-mini": date(2027, 1, 14),
    "openai/gpt-4o-mini-2024-07-18": date(2027, 1, 14),
    "openai/gpt-4.1": date(2027, 1, 14),
    "openai/gpt-4.1-mini": date(2027, 1, 14),
    "openai/gpt-audio": date(2027, 1, 20),
    "openai/gpt-audio-mini": date(2027, 1, 20),
    # Anthropic
    "anthropic/claude-opus-4.1": date(2026, 8, 5),
    "anthropic/claude-sonnet-4.5": date(2026, 11, 30),
    "anthropic/claude-opus-4.5": date(2027, 1, 22),
    # Google. Requests to 3.7 Flash are answered by 3.8 Flash since that date.
    "google/gemini-3.7-flash": date(2026, 10, 8),
    "google/gemini-omni-1.1-flash": date(2026, 12, 10),
    "google/gemini-2.5-flash-image": date(2027, 3, 15),
    # Mistral
    "mistralai/codestral-2508": date(2026, 12, 31),
    "mistralai/mistral-small-24b-instruct-2501": date(2025, 11, 30),
    "mistralai/mistral-small-3.1-24b-instruct": date(2025, 11, 30),
    "mistralai/pixtral-large-2502": date(2026, 5, 31),
    "mistralai/mistral-small-3.2-24b-instruct": date(2026, 7, 31),
    # DeepSeek serves V4.1 Flash and V4 Pro only. Older names are answered by
    # V4.1 Flash or refused, whatever another host still runs.
    "deepseek/deepseek-chat-v3-0324": date(2026, 7, 24),
    "deepseek/deepseek-chat-v3.1": date(2026, 7, 24),
    "deepseek/deepseek-r1-0528": date(2026, 7, 24),
    "deepseek/deepseek-v3.1-terminus": date(2026, 7, 24),
    "deepseek/deepseek-v3.2": date(2026, 7, 24),
    "deepseek/deepseek-v3.2-exp": date(2026, 7, 24),
    "deepseek/deepseek-v4-flash-0731": date(2026, 9, 10),
    "deepseek/deepseek-v4.1-flash-1017": date(2026, 12, 14),
    "deepseek/deepseek-v4-flash-vision-exp": date(2026, 9, 10),
    # Moonshot: every K2 model, "by the end of December 2026"
    "moonshotai/kimi-k2.5": date(2027, 1, 1),
    "moonshotai/kimi-k2.6": date(2027, 1, 1),
    "moonshotai/kimi-k2.7-code": date(2027, 1, 1),
}

# Open only to organisations the vendor has verified.
_RESTRICTED_PREFIXES = (
    "anthropic/claude-mythos-",
    "openai/gpt-5.6-cyber",
    "openai/gpt-6.2-cyber",
)

# From GPT-5.6 on, "pro" is a request setting at OpenAI, not a model of its own.
_PRO_MODE = re.compile(r"openai/gpt-(5\.6|[6-9](\.\d+)?)-[a-z]+-pro")
# One sync after the 2026-12-31 clean-up: dropping both sets at once would come
# close to the limit on how many models a single sync may retire.
_PRO_MODE_FROM = date(2027, 1, 4)


def is_unavailable(or_id: str, on: date) -> bool:
    """True when an ordinary customer cannot call this model on ``on``."""
    base = strip_variant(or_id)
    if base.startswith(_RESTRICTED_PREFIXES):
        return True
    if on >= _PRO_MODE_FROM and _PRO_MODE.fullmatch(base):
        return True
    shutdown = SHUTDOWN_DATES.get(base)
    return shutdown is not None and on >= shutdown

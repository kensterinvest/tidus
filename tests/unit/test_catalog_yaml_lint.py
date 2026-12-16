"""Lint the hand-curated catalog (config/models.yaml) for values Pydantic accepts but routing can't use.

``min_complexity`` / ``max_complexity`` are free-text ``str`` fields on ModelSpec,
so a typo or an invented level loads without error and only surfaces later: at
routing time, or in the price sync once the value reaches the catalog database
(2026-12-13: two entries used ``trivial``). Catch it in CI instead.
"""

from __future__ import annotations

from pathlib import Path

import yaml

from tidus.models.task import Complexity

_CATALOG = Path(__file__).resolve().parents[2] / "config" / "models.yaml"
_LEVELS = [c.value for c in Complexity]  # ordered: simple < moderate < complex < critical


def _curated_entries() -> list[dict]:
    return yaml.safe_load(_CATALOG.read_text(encoding="utf-8"))["models"]


def test_curated_catalog_uses_only_valid_complexity_levels():
    problems = [
        f"{entry.get('model_id')}: {field}={entry[field]!r}"
        for entry in _curated_entries()
        for field in ("min_complexity", "max_complexity")
        if field in entry and entry[field] not in _LEVELS
    ]

    assert not problems, (
        f"config/models.yaml uses complexity levels outside {_LEVELS}:\n" + "\n".join(problems)
    )


def test_curated_catalog_complexity_ranges_are_not_inverted():
    problems = []
    for entry in _curated_entries():
        low = entry.get("min_complexity", "simple")
        high = entry.get("max_complexity", "critical")
        if low in _LEVELS and high in _LEVELS and _LEVELS.index(low) > _LEVELS.index(high):
            problems.append(f"{entry.get('model_id')}: min={low!r} > max={high!r}")

    assert not problems, "config/models.yaml has inverted complexity ranges:\n" + "\n".join(problems)

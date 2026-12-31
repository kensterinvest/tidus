"""Keep curated catalog entries in line with config/models.yaml.

The price sync builds each catalog revision from the previous one, so a model
keeps whatever spec first entered the database. A model that was auto-promoted
before it was curated in models.yaml keeps the auto-promote defaults (tier 3,
chat only, simple-moderate), and later models.yaml edits never reach routing.
``reconcile_curated_specs`` makes models.yaml win for every field the sync
does not manage itself.
"""

from __future__ import annotations

from tidus.models.model_registry import ModelSpec

# Fields the sync owns: prices come from the price sources; the check dates and
# retirement markers are written by the sync itself.
SYNC_MANAGED_FIELDS: frozenset[str] = frozenset({
    "model_id",
    "input_price",
    "output_price",
    "cache_read_price",
    "cache_write_price",
    "last_price_check",
    "last_health_check",
    "retired_at",
    "retirement_reason",
})


# Price fields the sync does not refresh itself, so automatic entries need them too.
LONG_PROMPT_FIELDS: frozenset[str] = frozenset({
    "long_prompt_threshold",
    "long_prompt_input_price",
    "long_prompt_output_price",
})


def reconcile_curated_specs(
    specs: dict[str, ModelSpec],
    curated: dict[str, ModelSpec],
    fields: frozenset[str] = frozenset(ModelSpec.model_fields) - SYNC_MANAGED_FIELDS,
) -> list[dict]:
    """Overwrite the non-sync fields of curated models in ``specs`` with their models.yaml values.

    Mutates ``specs`` in place and returns one record per changed field:
    ``{"model_id", "field", "old_value", "new_value"}``. Models missing from
    ``curated`` (auto-promoted ones) are left alone. An unset optional value in
    models.yaml (``None``, e.g. no ``route_id`` or ``released_at``) never erases
    a value the database already has.
    """
    records: list[dict] = []
    for model_id, spec in list(specs.items()):
        curated_spec = curated.get(model_id)
        if curated_spec is None:
            continue
        update = {}
        for name in ModelSpec.model_fields:
            if name not in fields:
                continue
            new_value = getattr(curated_spec, name)
            old_value = getattr(spec, name)
            if new_value is None or new_value == old_value:
                continue
            update[name] = new_value
            records.append(
                {"model_id": model_id, "field": name, "old_value": old_value, "new_value": new_value}
            )
        if update:
            specs[model_id] = spec.model_copy(update=update)
    return records

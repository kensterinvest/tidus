"""POST /api/v1/complete — route AND execute a task in one call.

This is the full AI proxy endpoint: Tidus selects the best model,
calls the vendor adapter, logs the cost, and deducts from the budget.
"""

from __future__ import annotations

import uuid
from typing import Annotated

import structlog
from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from tidus.adapters.adapter_factory import get_adapter
from tidus.api.deps import (
    get_agent_guard,
    get_audit_logger,
    get_classifier_optional,
    get_cost_logger,
    get_enforcer,
    get_exact_cache,
    get_registry,
    get_selector,
    get_session_store,
)
from tidus.api.v1.classify import enrich_task_fields, make_telemetry_capture
from tidus.audit.logger import AuditLogger
from tidus.auth.middleware import TokenPayload
from tidus.auth.rbac import Role, require_role
from tidus.budget.enforcer import BudgetEnforcer
from tidus.cache.exact_cache import ExactCache
from tidus.classification import TaskClassifier
from tidus.cost.logger import CostLogger
from tidus.guardrails.agent_guard import AgentGuard
from tidus.guardrails.session_store import SessionStore
from tidus.models.task import Complexity, Domain, Privacy, TaskDescriptor
from tidus.router.registry import ModelRegistry
from tidus.router.selector import ModelSelectionError, ModelSelector
from tidus.settings import get_settings

log = structlog.get_logger(__name__)

router = APIRouter(tags=["complete"])

# Vendor wordings for "the model finished its answer".
_FINISHED_REASONS = frozenset({"stop", "end_turn", "stop_sequence"})


# ── Request / Response models ─────────────────────────────────────────────────

class CompleteRequest(BaseModel):
    """Request body for `POST /api/v1/complete`.

    v1.3.0: `complexity`, `domain`, `privacy`, `estimated_input_tokens` are
    OPTIONAL. When any is None, Tidus runs the classification cascade (T0→T5)
    against the last user message and auto-fills. Caller-supplied values are
    preserved except where asymmetric safety applies (any tier saying
    `confidential` forces `confidential`).
    """
    team_id: str
    complexity: Complexity | None = None
    domain: Domain | None = None
    privacy: Privacy | None = None
    estimated_input_tokens: int | None = Field(None, ge=1)
    messages: list[dict]
    estimated_output_tokens: int = Field(256, ge=1)
    agent_depth: int = Field(0, ge=0, le=5)
    preferred_model_id: str | None = None
    max_cost_usd: float | None = None
    workflow_id: str | None = None
    agent_session_id: str | None = None
    stream: bool = False


class CompleteResponse(BaseModel):
    task_id: str
    chosen_model_id: str
    vendor: str
    content: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_ms: float
    finish_reason: str
    fallback_from: str | None = None
    cache_hit: bool = False


# ── Endpoint ──────────────────────────────────────────────────────────────────

@router.post("/complete", response_model=CompleteResponse)
async def complete(
    request: Request,
    req: CompleteRequest,
    selector: Annotated[ModelSelector, Depends(get_selector)],
    registry: Annotated[ModelRegistry, Depends(get_registry)],
    enforcer: Annotated[BudgetEnforcer, Depends(get_enforcer)],
    cost_logger: Annotated[CostLogger, Depends(get_cost_logger)],
    audit: Annotated[AuditLogger, Depends(get_audit_logger)],
    session_store: Annotated[SessionStore, Depends(get_session_store)],
    agent_guard: Annotated[AgentGuard, Depends(get_agent_guard)],
    exact_cache: Annotated[ExactCache | None, Depends(get_exact_cache)],
    classifier: Annotated[TaskClassifier | None, Depends(get_classifier_optional)],
    _auth: Annotated[TokenPayload, Depends(require_role(
        Role.developer, Role.team_manager, Role.admin, Role.service_account,
    ))],
) -> CompleteResponse:
    """Route and execute a task. Returns the model response with cost metadata."""
    # JWT team_id takes precedence over body — prevents cross-team budget abuse.
    effective_team_id = _auth.team_id or req.team_id

    # Assign task_id up front so every error path can audit against the same ID.
    task_id = str(uuid.uuid4())

    # v1.3.0 — auto-classify missing fields before agent-depth gate so any
    # classification errors surface before server-session work.
    settings = get_settings()
    capture = make_telemetry_capture(
        enabled=settings.classify_telemetry_enabled,
        tenant_id=_auth.tenant_id,
        pca_path=settings.classify_pca_path,
    )
    classified = await enrich_task_fields(
        classifier=classifier,
        complexity=req.complexity,
        domain=req.domain,
        privacy=req.privacy,
        estimated_input_tokens=req.estimated_input_tokens,
        messages=req.messages,
        telemetry_observer=capture.observer,
    )

    async def _audit_error(status_code: int, reason: str, **extra) -> None:
        """Record an audit entry for a failed request (Fix 20). Non-fatal."""
        try:
            await audit.record(
                actor=_auth,
                action="complete",
                resource_type="task",
                resource_id=task_id,
                outcome="error",
                metadata={"reason": reason, "http_status": status_code, **extra},
            )
        except Exception as exc:
            log.warning("audit_error_record_failed", task_id=task_id, error=str(exc))

    # ── Agent-depth gate (Fix 3: Option a — hard break) ──────────────────────
    # agent_depth > 0 requires a server-tracked session. The server — not the
    # client — is the source of truth for the current depth; AgentGuard advances
    # the session and rejects requests that exceed max_agent_depth.
    server_depth = 0
    if req.agent_depth > 0:
        if not req.agent_session_id:
            await _audit_error(400, "agent_depth_without_session")
            # Stage B: classification ran — emit record so drift analysis can
            # see "classified + agent-gate-rejected" as a category. model_routed
            # is None because routing never got to run (task #55).
            capture.emit(model_routed=None)
            raise HTTPException(
                status_code=400,
                detail="agent_depth > 0 requires an agent_session_id created via "
                       "POST /api/v1/guardrails/sessions.",
            )
        session = await session_store.get(req.agent_session_id)
        if session is None:
            await _audit_error(400, "unknown_agent_session", session_id=req.agent_session_id)
            capture.emit(model_routed=None)
            raise HTTPException(
                status_code=400,
                detail=f"Unknown agent session '{req.agent_session_id}'.",
            )
        # Cross-team session use is not allowed.
        is_cross_team = _auth.role in {Role.admin.value, Role.team_manager.value}
        if session.team_id and session.team_id != effective_team_id and not is_cross_team:
            await _audit_error(
                400, "cross_team_session_access",
                session_id=req.agent_session_id,
                session_team=session.team_id,
            )
            capture.emit(model_routed=None)
            raise HTTPException(
                status_code=400,
                detail=f"Agent session '{req.agent_session_id}' not owned by caller's team.",
            )
        guard_result = await agent_guard.check_and_advance(
            req.agent_session_id, classified["estimated_input_tokens"],
        )
        if not guard_result.allowed:
            await _audit_error(
                429, "agent_guardrail_exceeded",
                session_id=req.agent_session_id,
                guard_reason=guard_result.reason,
            )
            capture.emit(model_routed=None)
            raise HTTPException(
                status_code=429,
                detail=guard_result.reason or "Agent guardrail exceeded",
            )
        server_depth = guard_result.session.current_depth if guard_result.session else 0

    task = TaskDescriptor(
        task_id=task_id,
        team_id=effective_team_id,
        workflow_id=req.workflow_id,
        agent_session_id=req.agent_session_id,
        # Authoritative depth from the server session, NOT the client body.
        agent_depth=server_depth,
        complexity=classified["complexity"],
        domain=classified["domain"],
        privacy=classified["privacy"],
        estimated_input_tokens=classified["estimated_input_tokens"],
        estimated_output_tokens=req.estimated_output_tokens,
        messages=req.messages,
        preferred_model_id=req.preferred_model_id,
        max_cost_usd=req.max_cost_usd,
    )

    # Stage 1–5: select the model
    try:
        decision = await selector.select(task)
    except ModelSelectionError as exc:
        # Derive dominant rejection reason from the last stage's rejections
        failure_reason = (
            exc.rejections[-1].rejection_reason if exc.rejections else "unknown"
        )
        log.warning(
            "complete_no_model",
            task_id=task.task_id,
            stage=exc.stage,
            reason=failure_reason,
        )
        await _audit_error(
            422, "no_capable_model",
            failure_stage=exc.stage,
            failure_reason=str(failure_reason),
        )
        # Stage B telemetry: emit with model_routed=None so drift analysis
        # can see what prompts trigger selection failures.
        capture.emit(model_routed=None)
        raise HTTPException(
            status_code=422,
            detail={
                "detail": "No capable model found",
                "failure_stage": exc.stage,
                "failure_reason": failure_reason,
                "rejections": [
                    {"model_id": r.chosen_model_id, "reason": r.rejection_reason}
                    for r in exc.rejections
                ],
            },
        )

    # Stage B: emit with the chosen model as soon as it's known. Subsequent
    # exit paths (cache hit, adapter missing, budget fail, adapter error) all
    # happen AFTER this emit; _captured resets so they're no-ops.
    capture.emit(model_routed=decision.chosen_model_id)

    spec = registry.get(decision.chosen_model_id)
    if spec is None:
        await _audit_error(
            500, "selected_model_not_in_registry",
            chosen_model_id=decision.chosen_model_id,
        )
        raise HTTPException(status_code=500, detail="Selected model not found in registry")

    # ── ExactCache lookup (Fix 11) ───────────────────────────────────────────
    # Confidential tasks bypass the cache entirely — no content from sensitive
    # prompts is ever persisted outside the one-shot adapter call.
    cache_key: str | None = None
    # Confidential tasks bypass the cache — use the classifier-resolved value,
    # not the raw request field (which may be None when auto-classifying).
    cache_eligible = exact_cache is not None and classified["privacy"] != Privacy.confidential.value
    if cache_eligible:
        cache_key = exact_cache.make_key(
            effective_team_id, req.messages, decision.chosen_model_id,
            task.estimated_output_tokens,
        )
        cached_content = await exact_cache.get(cache_key)
        if cached_content is not None:
            log.info(
                "complete_cache_hit",
                task_id=task.task_id,
                model_id=decision.chosen_model_id,
            )
            return CompleteResponse(
                task_id=task.task_id,
                chosen_model_id=decision.chosen_model_id,
                vendor=spec.vendor,
                content=cached_content,
                input_tokens=0,
                output_tokens=0,
                cost_usd=0.0,
                latency_ms=0.0,
                finish_reason="stop",
                fallback_from=None,
                cache_hit=True,
            )

    # Get the adapter and execute
    try:
        adapter = get_adapter(spec.vendor)
    except KeyError:
        await _audit_error(
            501, "no_adapter_for_vendor",
            vendor=spec.vendor, chosen_model_id=decision.chosen_model_id,
        )
        raise HTTPException(
            status_code=501,
            detail=f"No adapter available for vendor '{spec.vendor}'. "
                   "Check that the vendor adapter is installed and registered.",
        )

    # Atomic reservation — prevents concurrent requests from collectively
    # overrunning the hard-stop limit between Stage 4 check and deduct().
    estimated_cost = decision.estimated_cost_usd or 0.0
    primary_model_id = decision.chosen_model_id

    async def _reroute_after(failed_model_id: str):
        """Re-run the full 5-stage selector excluding ``failed_model_id``, then
        reserve + execute the alternative. Shared by BOTH a lost budget
        reservation race and an adapter error — preserves privacy/tier/budget/
        guardrails on the alternative (vs the old ``spec.fallbacks[0]`` shortcut).

        Returns ``(response, spec, decision, estimated_cost)`` for the model that
        answered. Raises HTTPException on unrecoverable failure (single hop).
        """
        try:
            fb_decision = await selector.select(
                task, exclude_model_ids=frozenset({failed_model_id}),
            )
        except ModelSelectionError:
            await _audit_error(
                502, "no_eligible_fallback", primary_model_id=failed_model_id,
            )
            raise HTTPException(
                status_code=502,
                detail="Upstream model unavailable and no eligible fallback. "
                       "Check server logs for details.",
            )

        fb_spec = registry.get(fb_decision.chosen_model_id)
        if fb_spec is None:
            await _audit_error(
                500, "fallback_model_missing_from_registry",
                fallback_model_id=fb_decision.chosen_model_id,
            )
            raise HTTPException(
                status_code=500,
                detail="Fallback model disappeared from registry mid-request",
            )
        try:
            fb_adapter = get_adapter(fb_spec.vendor)
        except KeyError:
            await _audit_error(
                502, "no_adapter_for_fallback_vendor",
                vendor=fb_spec.vendor, fallback_model_id=fb_decision.chosen_model_id,
            )
            raise HTTPException(
                status_code=502,
                detail=f"Fallback vendor '{fb_spec.vendor}' has no adapter installed.",
            )

        fb_estimated = fb_decision.estimated_cost_usd or 0.0
        if fb_estimated > 0 and not await enforcer.reserve(
            effective_team_id, req.workflow_id, fb_estimated,
        ):
            await _audit_error(
                402, "fallback_budget_reservation_failed",
                fallback_model_id=fb_decision.chosen_model_id,
                estimated_cost=fb_estimated,
            )
            raise HTTPException(
                status_code=402,
                detail="Budget would be exceeded by fallback — try again later.",
            )

        try:
            fb_response = await fb_adapter.complete(fb_decision.chosen_model_id, task)
        except Exception as fb_exc:
            if fb_estimated > 0:
                await enforcer.refund(effective_team_id, req.workflow_id, fb_estimated)
            log.error(
                "fallback_also_failed",
                primary=failed_model_id,
                fallback=fb_decision.chosen_model_id,
                error=str(fb_exc),
            )
            await _audit_error(
                502, "fallback_also_failed",
                primary_model_id=failed_model_id,
                fallback_model_id=fb_decision.chosen_model_id,
            )
            raise HTTPException(
                status_code=502,
                detail="Upstream model unavailable and fallback also failed. "
                       "Check server logs for details.",
            )

        fb_decision = fb_decision.model_copy(update={"fallback_from": failed_model_id})
        log.info(
            "fallback_used",
            task_id=task.task_id,
            primary=failed_model_id,
            fallback=fb_decision.chosen_model_id,
        )
        return fb_response, fb_spec, fb_decision, fb_estimated

    if estimated_cost > 0 and not await enforcer.reserve(
        effective_team_id, req.workflow_id, estimated_cost,
    ):
        # Lost the budget race between Stage-4 can_spend and reserve. Instead of
        # a hard 402, re-route to a cheaper in-budget model — it may fit the
        # remaining budget the primary did not. (Was: immediate 402.)
        log.warning(
            "budget_reservation_failed",
            task_id=task.task_id,
            team_id=effective_team_id,
            workflow_id=req.workflow_id,
            estimated_cost=estimated_cost,
        )
        response, spec, decision, estimated_cost = await _reroute_after(primary_model_id)
    else:
        try:
            response = await adapter.complete(decision.chosen_model_id, task)
        except Exception as exc:
            if estimated_cost > 0:
                await enforcer.refund(effective_team_id, req.workflow_id, estimated_cost)
            log.error(
                "adapter_error",
                task_id=task.task_id,
                model_id=decision.chosen_model_id,
                vendor=spec.vendor,
                error=str(exc),
            )
            response, spec, decision, estimated_cost = await _reroute_after(primary_model_id)

    # Deduct actual cost from budget — adjusts the prior reservation by the
    # difference (actual - estimated) so the counter ends at actual cost.
    actual_cost = spec.estimate_cost(response.input_tokens, response.output_tokens)
    reserved = estimated_cost if estimated_cost > 0 else None
    await enforcer.deduct(
        effective_team_id, req.workflow_id, actual_cost, reserved_usd=reserved,
    )

    # Log cost to DB (non-fatal) — pass actual_cost so DB reflects real billed amount
    await cost_logger.record(task, decision, response, spec.vendor, actual_cost)

    # Populate ExactCache (skip for confidential — guarded above). Only finished
    # replies are stored, and only under the model the key was made for: a
    # cut-off or fallback answer must not be served later as the real one.
    if (
        cache_key is not None
        and exact_cache is not None
        and response.finish_reason in _FINISHED_REASONS
        and decision.fallback_from is None
    ):
        await exact_cache.set(cache_key, response.content, response.model_id)

    # Audit trail (non-fatal)
    await audit.record(
        actor=_auth,
        action="complete",
        resource_type="task",
        resource_id=task.task_id,
        outcome="success",
        metadata={
            "chosen_model_id": response.model_id,
            "vendor": spec.vendor,
            "cost_usd": round(actual_cost, 6),
            "input_tokens": response.input_tokens,
            "output_tokens": response.output_tokens,
            "fallback_from": decision.fallback_from,
        },
    )

    log.info(
        "complete_success",
        task_id=task.task_id,
        model_id=response.model_id,
        cost_usd=round(actual_cost, 6),
        input_tokens=response.input_tokens,
        output_tokens=response.output_tokens,
    )

    return CompleteResponse(
        task_id=task.task_id,
        chosen_model_id=response.model_id,
        vendor=spec.vendor,
        content=response.content,
        input_tokens=response.input_tokens,
        output_tokens=response.output_tokens,
        cost_usd=actual_cost,
        latency_ms=round(response.latency_ms, 1),
        finish_reason=response.finish_reason,
        fallback_from=decision.fallback_from,
    )

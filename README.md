# Tidus — Enterprise AI Router

> **The AI system that governs all AIs.**

Tidus is a vendor-agnostic, enterprise-grade, cost-aware AI model router and governance system. Every AI request in your organisation passes through Tidus before reaching any model or AI service. Tidus selects the **cheapest model capable of doing the job**, enforces team and workflow budgets, limits agent depth and per-step token usage, and gives you full visibility into your AI spend.

```
┌───────────────────────────────────────────────────────────────┐
│                Enterprise AI Router (Tidus)                    │
├───────────────────────────────────────────────────────────────┤
│  Tiered Model Strategy   │  Router Agent Intelligence          │
│  Response Caching        │  Agent Autonomy Limits              │
│  Vendor-Agnostic Design  │  Budget + Policy Enforcement        │
├───────────────────────────────────────────────────────────────┤
│  OpenAI │ Anthropic │ Google  │ Mistral  │ DeepSeek            │
│  xAI    │ Kimi      │ Ollama (local/on-prem)                   │
│  Cohere │ Groq      │ Qwen    │ Perplexity │ Together AI        │
└───────────────────────────────────────────────────────────────┘
```

## Why Tidus?

Most AI systems default every request to the most powerful (most expensive) model — even for simple tasks like chat replies, classification, or summarisation. In enterprise multi-agent workflows, this cost multiplies with every agent hop, retry, and reflection loop.

**Tidus implements five cost-control pillars** that together eliminate 70–90% of enterprise AI spend:

| Pillar | What It Does | Status |
|--------|-------------|--------|
| **1. Tiered Model Strategy** | Routes to the cheapest capable tier — local models for filtering/routing, mid-tier for summarisation/extraction, premium only for reasoning/compliance | ✅ Live |
| **2. Router Agent Intelligence** | Decides model, local vs. cloud, multi-agent need, and budget feasibility before any compute runs | ✅ Live |
| **3. Response Caching** | Exact-match caching — identical queries pay once; 30–50% additional reduction (semantic caching is scaffolded but not yet wired into the request path) | ✅ Live (exact-match) |
| **4. Agent Autonomy Limits** | Enforced pre-execution: max agent depth and max tokens-per-step. (`max_retries_per_task` and `max_parallel_sessions_per_team` are defined in policy but not yet enforced; there is no loop-detection beyond the depth cap) | ✅ Live (depth, tokens) |
| **5. Vendor-Agnostic Architecture** | Pluggable adapters + MCP server — swap vendors without rewriting your system | ✅ Live (8 adapters + MCP) |

### Cost Impact — 500 users × 200 requests/day

| Scenario | Monthly AI Cost | Saving |
|----------|----------------|--------|
| Without Tidus (always Claude Opus 4.6) | $63,000 | — |
| Tidus — Pillar 1+2 tiered routing | $8,400 | **87%** |
| Tidus — + local models | $4,200 | **93%** |
| Tidus — + semantic caching (Phase 4) | ~$2,100 | **96%** |

*Based on real 2026 pricing. DeepSeek R1 wins critical reasoning at $0.00055/1K input vs. Claude Opus at $0.005/1K — a 9× cost difference for tier-1 quality. Tidus itself is free — every dollar of savings stays with your organisation.*

See [docs/roi-calculator.md](docs/roi-calculator.md) for your custom calculation.

## The 5-Stage Selection Algorithm (Pillars 1 & 2)

Every request passes through five sequential stages. The first failure rejects with a typed reason:

```
Stage 1 — Hard Constraints
  enabled, context window fits, domain capability supported,
  confidential tasks → local-only models,
  task complexity within model's min/max designed range

Stage 2 — Guardrails (Pillar 4 — partially live)
  agent_depth < max_agent_depth (default: 5)
  estimated_input_tokens < max_tokens_per_step (default: 8,000)

Stage 3 — Complexity Tier Ceiling
  simple   → any tier  (prefer cheapest)
  moderate → tier ≤ 3
  complex  → tier ≤ 2
  critical → tier 1 only

Stage 4 — Budget Filter
  reject if estimated cost exceeds team/workflow budget

Stage 5 — Score & Select
  score = cost×0.70 + tier_penalty×0.20 + latency×0.10
  lowest score wins
```

## Features

| Category | Feature |
|----------|---------|
| **Routing** | 5-stage model selection: hard constraints → guardrails → tier ceiling → budget → scoring |
| **Classification** | Local three-axis classifier — **domain** (task type), **complexity** (cognitive load), **privacy** (content sensitivity) — with 89.2% confidential recall on cross-family-validated ground truth. Targets 95–97% over time via a self-improvement design (disagreement-capture active learning) plus a parallel pre-adoption research programme (uncertainty sampling, corpus diversification, rubric refinement, encoder ensembling). The 95–97% figure is a target conditional on enterprise-traffic accumulation, not a contractual SLA. Full spec at [docs/classification.md](docs/classification.md) or the Technical Specification section at the bottom of the [landing page](https://kensterinvest.github.io/tidus/). |
| **Complexity** | Per-model `min_complexity`/`max_complexity` — prevents routing simple tasks to premium models |
| **Cost** | Token accounting with 15% safety buffer, per-call cost logging, price sync Sun + Wed |
| **Budget** | Per-team and per-workflow limits with hard-stop or warn-only behaviour |
| **Guardrails** | Max agent depth (5), max tokens per step (8K), max retries (3), session tracking |
| **Caching** | Exact + semantic response caching — 30–50% additional cost reduction |
| **Vendors** | OpenAI, Anthropic, Google Gemini, Mistral, DeepSeek, xAI, Kimi, Ollama (local) + Cohere, Groq, Qwen, Perplexity, Together AI (adapters in progress) |
| **Integration** | MCP server (`tidus-mcp`) for Claude Desktop / Cursor — 4 tools: route, complete, budget, models |
| **Visibility** | Dashboard at `/dashboard/`: cost by model, budget utilisation, active sessions, registry health |
| **Resilience** | Automatic fallback chains, health probes, model deprecation handling |

## Install

```bash
# pip (recommended)
pip install tidus

# Docker
docker run -p 8000:8000 \
  -e ANTHROPIC_API_KEY=sk-ant-... \
  tidus/tidus:latest

# From source (uv)
git clone https://github.com/kensterinvest/tidus.git && cd tidus && uv sync
```

## Quick Start

```bash
# 1. Install
pip install tidus

# 2. Configure — create .env with your API keys
cat > .env << 'EOF'
ANTHROPIC_API_KEY=sk-ant-...
OPENAI_API_KEY=sk-...
EOF

# 3. Run
tidus

# or with uvicorn directly:
uvicorn tidus.main:app --reload

# 4. Route a request (selects best model — no execution)
curl -X POST http://localhost:8000/api/v1/route \
  -H "Content-Type: application/json" \
  -d '{
    "team_id": "team-engineering",
    "complexity": "simple",
    "domain": "chat",
    "estimated_input_tokens": 200,
    "messages": [{"role": "user", "content": "Summarise this ticket in one sentence."}]
  }'
```

Response:
```json
{
  "task_id": "a1b2c3...",
  "accepted": true,
  "chosen_model_id": "deepseek-v3",
  "estimated_cost_usd": 0.000056,
  "score": 0.09
}
```

See [docs/quickstart.md](docs/quickstart.md) for the full guide including `/api/v1/complete` (route + execute).

## Supported Models — 288 models across 35 vendors

**Catalog composition:**
- **105 hand-curated** entries, 65 of them in use (the rest have been shut down by their vendor, or have no adapter yet) — the routing-critical baseline, prices manually confirmed against official vendor pricing pages.
- **183 auto-promoted** entries — newly discovered models from OpenRouter that pass the rule-based filters (known vendor, both prices > 0, not a pre-GA variant) plus the AI verification gate (Claude confirms the model exists and the price is plausible) before entering the routing catalog. Each sync re-confirms every entry against the live OpenRouter catalog, so the auto-promoted set self-prunes when vendors retire a model. Auto-promoted entries are conservative (tier-3, capabilities derived from metadata) — they become selectable for simple/moderate tasks; high-tier routing is reserved for hand-curated entries.

**Synced twice weekly** (Sun + Wed 02:00 UTC) via a systemd timer on the production VPS (`tidus-sync.timer`; the GitHub Actions workflow is retained as a `workflow_dispatch` emergency fallback). Live OpenRouter feed + hardcoded baseline + AI verification, all merged through MAD-based consensus before a new revision activates. Each issue is delivered by email and/or Telegram. See [docs/pricing-sync.md](docs/pricing-sync.md) for the pipeline.

**8 production adapters live. 5 adapters in progress (models registered, adapters coming).**

| Family | Models | Tier | Adapter |
|--------|--------|------|---------|
| OpenAI GPT | GPT-6.3 Astra, GPT-6.2 Astra, GPT-6.2 Sol, GPT-6.1 Terra, GPT-6 Luna, GPT-5.5, GPT-5.5 Pro, gpt-oss-120b; until 14 Jan 2027: gpt-4.1, gpt-4.1-mini, gpt-4o, gpt-4o-mini | 1–3 | ✅ Live |
| Anthropic Claude | Fable 5.2, Fable 5.1, Fable 5, Opus 5.6, Opus 5.5, Opus 5, Opus 4.8, Opus 4.7, Opus 4.6, Sonnet 5.6, Sonnet 5.5, Sonnet 5, Sonnet 4.6, Haiku 5.5, Haiku 4.5 | 1–3 | ✅ Live |
| Google Gemini | 4 Carbon, 4 Neon, Helium, 4 Hydrogen, 3.8 Flash, 3.6 Flash, 3.5 Flash-Lite, 3.1 Pro, 3.1 Flash | 1–3 | ✅ Live |
| Mistral | Large 4, Medium 3.5, Large 3, Medium, Small, 5 Flash (preview), 5 Nano (preview) | 2–3 | ✅ Live |
| DeepSeek | V4 Pro, V4.1 Flash, V4 | 2–3 | ✅ Live |
| xAI | Grok 4.7, Grok 4.6, Grok 4.5, Grok 4.3, Grok 3 Fast | 1–2 | ✅ Live |
| Kimi | K3.1 Pro, K3, K3.2 Flash, K2.6 (being retired) | 1–3 | ✅ Live |
| Local (Ollama) | Llama 4 Maverick, Llama 4 Scout, Mistral Small, Phi-4, Gemma 3, DeepSeek Coder V2, Qwen 2.5, Qwen 2.5 Coder, Falcon 11B | 4 | ✅ Live |
| Cohere | Command R, Command R+ | 2–3 | 🔧 In progress |
| Groq | Llama 4 Maverick, DeepSeek R1 | 3–1 | 🔧 In progress |
| Qwen / Alibaba | Qwen4 Max, Qwen3.7 Max | 1–2 | 🌙 Off until OpenRouter routing is enabled |
| Perplexity | Sonar Pro, Sonar | 1–3 | 🔧 In progress |
| Together AI | Llama 4 Maverick | 3 | 🔧 In progress |
| MiniMax | M4 | 2 | 🌙 Off until OpenRouter routing is enabled |
| Z.ai / GLM | GLM-5.4 | 1 | 🌙 Off until OpenRouter routing is enabled |
| Meta | Muse Spark 1.3 | 2 | 🌙 Off until OpenRouter routing is enabled |

## Free and Open Source — for Every Organisation

Tidus is free and open-source (Apache 2.0) for any organisation, at any scale — individual developers, startups, and enterprises with thousands of users all run the same software. **No tier-gating. No per-seat fees. No usage caps. No subscription.** Every dollar of AI-spend savings stays with your organisation.

All capabilities — 5-stage routing, budget enforcement, dashboard, multi-team, MCP server, semantic caching, audit logs, SSO/OIDC, RBAC, and the three-axis classification layer — are included in the open-source release. See [docs/roi-calculator.md](docs/roi-calculator.md) for your custom savings calculation.

**Optional paid services:** if your deployment needs managed hosting, integration consulting, a formal SLA, or dedicated support, email **lapkei01@gmail.com**. Services are offered separately from the product itself.

## Get Started

**New to Tidus?** → [How to Use Tidus — Step-by-Step Guide for New Users](docs/how-to-use.md)

Clone from GitHub and follow the deployment guide. No credit card needed — ever.

## Documentation

- [**How to Use Tidus (New User Guide)**](docs/how-to-use.md) ← Start here
- [Quickstart](docs/quickstart.md)
- [Architecture](docs/architecture.md)
- [Configuration Reference](docs/configuration.md)
- [API Reference](docs/api-reference.md)
- [Adapters & Vendors](docs/adapters.md)
- [Budgets & Guardrails](docs/budgets-and-guardrails.md)
- [Caching](docs/caching.md)
- [MCP Integration](docs/mcp-integration.md)
- [Dashboard](docs/dashboard.md)
- [Deployment](docs/deployment.md)
- [ROI Calculator](docs/roi-calculator.md)

## Build Status

| Phase | Scope | Status |
|-------|-------|--------|
| Phase 1 — Foundation | Scaffolding, models, DB, config | ✅ Complete |
| Phase 2 — Core Logic | Selector, cost engine, budget enforcer, guardrails | ✅ Complete |
| Phase 3 — API Layer | REST endpoints, integration tests, pricing corrections | ✅ Complete |
| Phase 4 — Adapters + Cache | All 8 vendor adapters, `/complete`, semantic caching, sync scheduler | ✅ Complete |
| Phase 5 — Dashboard | Cost SPA, budget bars, active sessions, registry health | ✅ Complete |
| Phase 6 — MCP + Docker | MCP server (`tidus-mcp`), Docker Compose, Ollama profile | ✅ Complete |
| Phase 7 — Release | Full docs, v0.1.0 tag, 115 tests passing | ✅ Complete |
| Phase 8 — SSO/OIDC + RBAC | Enterprise auth, role-based access control | ✅ Complete |
| Phase 9 — Audit Logs | Structured audit trail, queryable log records | ✅ Complete |
| Phase 10 — PostgreSQL/Redis | Production database + cache config | ✅ Complete |
| Phase 11 — Kubernetes + Helm | K8s manifests, Helm chart, Prometheus/Grafana, HPA | ✅ Complete |
| v1.0.0-community — Public Release | PyPI publish, Docker Hub images, community open-source launch | ✅ Complete |

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

Apache 2.0 — see [LICENSE](LICENSE).

## Author

**Kenny Wong**
lapkei01@gmail.com
Creator of Tidus — the AI system that governs all AIs.

"""Regression tests for the 2026-12-31 review fixes."""

from __future__ import annotations

import re
import stat
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from fastapi.testclient import TestClient

from tidus.adapters.google_adapter import _billed_tokens, _reply_text
from tidus.cache.exact_cache import ExactCache
from tidus.models.model_registry import ModelSpec
from tidus.models.routing import RejectionReason
from tidus.models.task import Complexity, Domain, Privacy, TaskDescriptor
from tidus.reporting import subscribers
from tidus.router.capability_matcher import CapabilityMatcher

_ROOT = Path(__file__).resolve().parents[2]


# ── Confidential text stays on the operator's hardware ────────────────────────

def _local_spec(vendor: str) -> ModelSpec:
    return ModelSpec.model_validate({
        "model_id": "m", "vendor": vendor, "tier": 4, "max_context": 32000,
        "input_price": 0, "output_price": 0, "tokenizer": "tiktoken_cl100k",
        "latency_p50_ms": 1, "capabilities": ["chat"], "min_complexity": "simple",
        "max_complexity": "critical", "is_local": True, "enabled": True,
    })


@pytest.mark.parametrize(
    ("vendor", "expected"), [("google", RejectionReason.privacy_violation), ("ollama", None)]
)
def test_confidential_needs_the_local_adapter_not_just_a_local_flag(vendor, expected):
    from tidus.models.guardrails import GuardrailPolicy

    task = TaskDescriptor(
        team_id="t", complexity=Complexity.simple, domain=Domain.chat,
        privacy=Privacy.confidential, estimated_input_tokens=10,
        messages=[{"role": "user", "content": "x"}],
    )
    matcher = CapabilityMatcher(GuardrailPolicy())
    assert matcher._check_hard_constraints(_local_spec(vendor), task) == expected


def test_only_ollama_entries_are_marked_local():
    for name in ("models.yaml", "models.auto.yaml"):
        models = yaml.safe_load((_ROOT / "config" / name).read_text(encoding="utf-8"))["models"]
        assert [m["model_id"] for m in models if m.get("is_local") and m["vendor"] != "ollama"] == []


# ── Public sign-up ────────────────────────────────────────────────────────────

@pytest.fixture
def signup(tmp_path, monkeypatch):
    from tidus import web_main

    path = tmp_path / "subscribers.yaml"
    monkeypatch.setattr(subscribers, "_SUBSCRIBERS_FILE", path)
    web_main._buckets.clear()
    return TestClient(web_main.app, raise_server_exceptions=False), path


@pytest.mark.parametrize("email", [
    r"\ud800@b.co", r"a\nb@c.co", "<b>@x.y", "a b@c.co", "a@b", "a@.co", "@b.co", "a" * 250 + "@b.co",
])
def test_signup_rejects_unsafe_addresses(signup, email):
    client, path = signup
    r = client.post("/api/v1/subscribe", content='{"email": "' + email + '"}',
                    headers={"content-type": "application/json"})
    assert r.status_code == 422
    assert not path.exists()


def test_signup_stores_a_normal_address_and_trims_the_name(signup):
    client, path = signup
    r = client.post("/api/v1/subscribe", json={"email": " First.Last+x@Mail.Example.co.uk ", "name": "A\n" + "b" * 5000})
    assert r.status_code == 200
    (entry,) = yaml.safe_load(path.read_text(encoding="utf-8"))["subscribers"]
    assert entry["email"] == "first.last+x@mail.example.co.uk"
    assert len(entry["name"]) == 100 and "\n" not in entry["name"]
    assert list(path.parent.iterdir()) == [path]


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX file modes")
def test_subscriber_file_is_not_world_readable(signup):
    client, path = signup
    client.post("/api/v1/subscribe", json={"email": "a@b.co"})
    assert stat.S_IMODE(path.stat().st_mode) == 0o640


def test_failed_write_keeps_the_existing_list(tmp_path, monkeypatch):
    path = tmp_path / "subscribers.yaml"
    monkeypatch.setattr(subscribers, "_SUBSCRIBERS_FILE", path)
    subscribers.add_subscriber("a@b.co")
    before = path.read_bytes()

    def boom(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(yaml, "dump", boom)
    with pytest.raises(OSError):
        subscribers.add_subscriber("c@d.co")
    assert path.read_bytes() == before


def test_public_site_config_serves_only_the_landing_page():
    snippet = (_ROOT / "deploy" / "Caddyfile.snippet").read_text(encoding="utf-8")
    directives = [ln.strip() for ln in snippet.splitlines() if not ln.strip().startswith("#")]
    assert "rewrite * /index.html" in directives
    assert not [d for d in directives if d.startswith("try_files")]


# ── Adapters ──────────────────────────────────────────────────────────────────

def test_gemini_thinking_tokens_are_charged_as_output():
    usage = SimpleNamespace(prompt_token_count=100, candidates_token_count=50, total_token_count=1150)
    assert _billed_tokens(usage) == (100, 1050)


def test_gemini_reply_without_text_is_empty_not_an_error():
    class Reply:
        @property
        def text(self):
            raise ValueError("no parts")

    assert _reply_text(Reply()) == ""


@pytest.mark.parametrize("name", ["openai", "anthropic", "deepseek", "moonshot", "xai", "openrouter"])
def test_sdk_clients_do_not_add_their_own_retries(name):
    source = (_ROOT / "tidus" / "adapters" / f"{name}_adapter.py").read_text(encoding="utf-8")
    assert len(re.findall(r"max_retries=0", source)) == 1


def test_mistral_client_can_be_built(monkeypatch):
    pytest.importorskip("mistralai")
    from tidus.adapters import mistral_adapter

    monkeypatch.setattr(mistral_adapter, "_client", None)
    monkeypatch.setattr(mistral_adapter, "get_settings", lambda: SimpleNamespace(mistral_api_key="test"))
    assert hasattr(mistral_adapter._get_client().chat, "complete_async")


# ── Cache ─────────────────────────────────────────────────────────────────────

def test_cache_key_depends_on_the_output_limit():
    cache, msgs = ExactCache(), [{"role": "user", "content": "x"}]
    assert cache.make_key("t", msgs, "m", 2) != cache.make_key("t", msgs, "m", 4000)

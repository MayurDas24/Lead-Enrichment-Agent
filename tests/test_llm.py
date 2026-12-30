"""LLM layer against a local HTTP stub, so the real SDK request/parse path is exercised."""

import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

from lead_agent.config import Settings
from lead_agent.llm import LLMError, UsageTracker, create_llm
from lead_agent.llm.anthropic_client import AnthropicClient
from lead_agent.llm.openai_compatible import OpenAICompatibleClient
from lead_agent.schemas import ExtractionDraft, LinkPlan

GOOD = json.dumps({"reasoning": "about page", "link_ids": [1]})


class Stub:
    def __init__(self) -> None:
        self.replies: list[tuple[int, dict[str, str], dict[str, Any]]] = []
        self.requests: list[dict[str, Any]] = []
        self.url = ""


@pytest.fixture
def stub() -> Iterator[Stub]:
    state = Stub()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers["content-length"])
            state.requests.append(json.loads(self.rfile.read(length)))
            status, headers, body = state.replies.pop(0)
            payload = json.dumps(body).encode()
            self.send_response(status)
            for key, value in {"content-type": "application/json", **headers}.items():
                self.send_header(key, value)
            self.send_header("content-length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args: object) -> None: ...

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    state.url = f"http://127.0.0.1:{server.server_port}"
    yield state
    server.shutdown()
    server.server_close()


def openai_reply(text: str, finish: str = "stop") -> tuple[int, dict[str, str], dict[str, Any]]:
    message = {"role": "assistant", "content": text}
    return 200, {}, {
        "id": "x", "object": "chat.completion", "created": 0, "model": "m",
        "choices": [{"index": 0, "finish_reason": finish, "message": message}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110},
    }  # fmt: skip


def groq(stub: Stub) -> OpenAICompatibleClient:
    return OpenAICompatibleClient("groq", "openai/gpt-oss-120b", "key", stub.url)


async def test_rate_limit_is_retried_and_schema_is_strict(stub: Stub) -> None:
    stub.replies = [(429, {"retry-after": "0"}, {"error": {"message": "slow"}}), openai_reply(GOOD)]
    usage = UsageTracker()
    client = groq(stub)
    plan = await client.structured("s", "u", LinkPlan, usage)
    assert plan.link_ids == [1]
    sent = stub.requests[-1]["response_format"]["json_schema"]
    assert sent["strict"] is True
    assert sent["schema"]["additionalProperties"] is False
    assert set(sent["schema"]["required"]) == {"reasoning", "link_ids"}
    assert client.cost(usage) == pytest.approx((100 * 0.33 + 10 * 0.71) / 1e6, abs=1e-6)


async def test_invalid_output_is_repaired_and_every_call_is_billed(stub: Stub) -> None:
    stub.replies = [openai_reply('{"reasoning": 1}'), openai_reply(GOOD)]
    usage = UsageTracker()
    await groq(stub).structured("s", "u", LinkPlan, usage)
    assert (usage.calls, usage.input_tokens) == (2, 200)
    assert "rejected" in stub.requests[1]["messages"][1]["content"]


async def test_groq_generation_failure_is_retried(stub: Stub) -> None:
    """Regression: this 400 used to end the extraction for supabase.com."""
    error = {"message": "Failed to generate JSON.", "code": "json_validate_failed"}
    stub.replies = [(400, {}, {"error": error}), openai_reply(GOOD)]
    plan = await groq(stub).structured("s", "u", LinkPlan, UsageTracker())
    assert plan.link_ids == [1]
    # The rejected text is used when it satisfies the schema after all.
    stub.replies = [(400, {}, {"error": {**error, "failed_generation": GOOD}})]
    assert (await groq(stub).structured("s", "u", LinkPlan, UsageTracker())).link_ids == [1]
    stub.replies = [(400, {}, {"error": {"message": "unknown model"}})]
    with pytest.raises(LLMError, match="HTTP 400"):
        await groq(stub).structured("s", "u", LinkPlan, UsageTracker())


async def test_truncation_and_auth_failures_become_llm_errors(stub: Stub) -> None:
    stub.replies = [openai_reply(GOOD, "length")] * 3
    with pytest.raises(LLMError, match="finish_reason=length"):
        await groq(stub).structured("s", "u", LinkPlan, UsageTracker())
    stub.replies = [(401, {}, {"error": {"message": "bad key"}})]
    with pytest.raises(LLMError, match="HTTP 401"):
        await groq(stub).structured("s", "u", LinkPlan, UsageTracker())


async def test_anthropic_request_shape(stub: Stub, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_BASE_URL", stub.url)
    draft = {
        "company_name": "Acme", "overview_what": "a.", "overview_how": "b.",
        "target_audience": "devs", "contact_emails": [], "people": [], "confidence": 0.5,
    }  # fmt: skip
    stub.replies = [
        (200, {}, {
            "id": "m", "type": "message", "role": "assistant", "model": "claude-opus-5-6",
            "content": [{"type": "text", "text": json.dumps(draft)}], "stop_reason": "end_turn",
            "stop_sequence": None, "usage": {"input_tokens": 7, "output_tokens": 3},
        })
    ]  # fmt: skip
    usage = UsageTracker()
    client = AnthropicClient("claude-opus-5-6", "key")
    result = await client.structured("s", "u", ExtractionDraft, usage)
    assert result.company_name == "Acme"
    assert usage.input_tokens == 7
    assert stub.requests[0]["output_config"]["format"]["type"] == "json_schema"


def test_unknown_price_is_none_not_zero() -> None:
    assert OpenAICompatibleClient("openai", "mystery", "k").cost(UsageTracker(1, 5, 5)) is None


def test_missing_key_explains_the_fix(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(ValueError, match=r"\.env\.example"):
        create_llm(Settings(_env_file=None, llm_provider="groq"))

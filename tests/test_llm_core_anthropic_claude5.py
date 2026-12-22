"""Claude 5 models reject temperature, think by default, and can stop without a reply."""
import httpx
import pytest
from fastapi import HTTPException

from src import llm_core

URL = "https://api.anthropic.com/v1"
MSGS = [{"role": "user", "content": "hi"}]
MODEL = "claude-opus-5-6"


@pytest.mark.parametrize("model", [
    MODEL, "claude-sonnet-5", "claude-haiku-5-5", "claude-fable-5-2",
    "anthropic/claude-sonnet-5-6", "claude-sonnet-5-20260101",
])
def test_claude_5_payload_omits_temperature_and_sets_effort(model):
    payload = llm_core._build_anthropic_payload(model, MSGS, 0.3, 100)
    assert "temperature" not in payload
    assert payload["output_config"] == {"effort": "low"}


@pytest.mark.parametrize("model", [
    "claude-sonnet-4-5-20250929", "claude-sonnet-4-20250514", "claude-haiku-4-5",
    "claude-opus-4-6", "claude-3-5-sonnet-20241022", "claude-3-haiku-20240307",
])
def test_older_models_keep_their_payload(model):
    payload = llm_core._build_anthropic_payload(model, MSGS, 0.3, 100)
    assert payload["temperature"] == 0.3
    assert payload["max_tokens"] == 100
    assert "output_config" not in payload


@pytest.mark.parametrize("cap,stream,expected,effort", [
    (5, False, 4101, "low"),
    (16384, False, 20480, "medium"),
    (127000, True, 128000, "medium"),
    (0, False, 16000, "medium"),
    (None, True, 64000, "medium"),
])
def test_claude_5_has_room_to_think(cap, stream, expected, effort):
    payload = llm_core._build_anthropic_payload(MODEL, MSGS, None, cap, stream=stream)
    assert payload["max_tokens"] == expected
    assert payload["output_config"] == {"effort": effort}


def _reply(monkeypatch, stop_reason, text):
    content = [{"type": "thinking", "thinking": ""}]
    if text:
        content.append({"type": "text", "text": text})
    response = httpx.Response(
        200, request=httpx.Request("POST", URL),
        json={"model": MODEL, "content": content, "stop_reason": stop_reason},
    )

    async def post_async(*args, **kwargs):
        return response

    monkeypatch.setattr(llm_core, "httpx_post_kimi_aware", lambda *a, **k: response)
    monkeypatch.setattr(llm_core, "httpx_post_kimi_aware_async", post_async)
    monkeypatch.setattr(llm_core, "_response_cache", {})


async def _call(kind):
    if kind == "sync":
        return llm_core.llm_call(URL, MODEL, MSGS)
    return await llm_core.llm_call_async(URL, MODEL, MSGS)


@pytest.mark.parametrize("kind", ["sync", "async"])
@pytest.mark.parametrize("stop_reason,text", [
    ("refusal", ""), ("refusal", "partial"), ("max_tokens", ""),
])
async def test_unusable_reply_raises_and_is_not_cached(monkeypatch, kind, stop_reason, text):
    _reply(monkeypatch, stop_reason, text)
    with pytest.raises(HTTPException) as error:
        await _call(kind)
    assert error.value.status_code == 502
    assert "Claude" in error.value.detail
    assert not llm_core._response_cache


@pytest.mark.parametrize("kind", ["sync", "async"])
@pytest.mark.parametrize("stop_reason", ["end_turn", "max_tokens"])
async def test_reply_with_text_is_returned(monkeypatch, kind, stop_reason):
    _reply(monkeypatch, stop_reason, "answer")
    assert await _call(kind) == "answer"

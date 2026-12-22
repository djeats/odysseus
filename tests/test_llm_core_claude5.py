"""Claude 5 models reject temperature, think by default, and can stop without a reply."""
import asyncio
import json

import httpx
import pytest
from fastapi import HTTPException

from src import llm_core

URL = "https://api.anthropic.com/v1"
MSGS = [{"role": "user", "content": "hi"}]


@pytest.mark.parametrize("model", ["claude-opus-5-6", "claude-sonnet-5", "claude-haiku-5-5",
                                   "claude-opus-4-7", "anthropic/claude-opus-4.8"])
def test_models_that_reject_temperature(model):
    assert "temperature" not in llm_core._build_anthropic_payload(model, MSGS, 0.2, 100)


@pytest.mark.parametrize("model", ["claude-opus-4-20250514", "claude-sonnet-4-5-20250929",
                                   "claude-opus-4-6", "claude-3-5-sonnet"])
def test_older_models_keep_their_payload(model):
    p = llm_core._build_anthropic_payload(model, MSGS, 0.2, 100)
    assert p["temperature"] == 0.2 and p["max_tokens"] == 100 and "output_config" not in p


@pytest.mark.parametrize("cap,stream,want,effort", [
    (5, False, 4101, "low"), (16384, False, 20480, "medium"),
    (0, False, 16000, "medium"), (0, True, 64000, "medium")])
def test_opus_5_6_has_room_to_think(cap, stream, want, effort):
    p = llm_core._build_anthropic_payload("claude-opus-5-6", MSGS, 1.0, cap, stream=stream)
    assert p["max_tokens"] == want and p["output_config"] == {"effort": effort}


@pytest.mark.parametrize("stop", ["refusal", "max_tokens"])
def test_empty_stop_raises_and_is_not_cached(monkeypatch, stop):
    llm_core._response_cache.clear()
    monkeypatch.setattr(llm_core.httpx, "post", lambda url, **kw: httpx.Response(
        200, request=httpx.Request("POST", url), json={"content": [], "stop_reason": stop}))
    with pytest.raises(HTTPException):
        llm_core.llm_call(URL, "claude-opus-5-6", MSGS)
    assert not llm_core._response_cache


def _stream(monkeypatch, stop):
    events = [
        {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": ""}},
        {"type": "content_block_start", "index": 1, "content_block": {"type": "tool_use", "id": "t1", "name": "bash"}},
        {"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": "{}"}},
        {"type": "message_delta", "delta": {"stop_reason": stop}, "usage": {"output_tokens": 3}},
        {"type": "message_stop"},
    ]
    body = "".join(f"data: {json.dumps(e)}\n\n" for e in events)

    async def run():
        transport = httpx.MockTransport(lambda req: httpx.Response(200, text=body))
        async with httpx.AsyncClient(transport=transport) as client:
            monkeypatch.setattr(llm_core, "_get_http_client", lambda: client)
            return "".join([c async for c in llm_core.stream_llm(URL, "claude-opus-5-6", MSGS)])
    return asyncio.run(run())


def test_stream_runs_complete_tool_calls(monkeypatch):
    out = _stream(monkeypatch, "tool_use")
    assert '"tool_calls"' in out and "event: error" not in out


@pytest.mark.parametrize("stop", ["refusal", "max_tokens"])
def test_stream_never_runs_a_partial_tool_call(monkeypatch, stop):
    out = _stream(monkeypatch, stop)
    assert '"tool_calls"' not in out and "event: error" in out

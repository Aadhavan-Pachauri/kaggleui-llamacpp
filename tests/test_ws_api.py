"""Public WebSocket APIs (chat, completions, realtime) and model capability advertising."""

from __future__ import annotations

import time

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from kaggleui.schemas import Settings
from kaggleui.server.app import create_app
from kaggleui.server.state import AppState


@pytest.fixture
def state(paths):
    s = Settings()
    s.exposure.provider = "none"
    return AppState(paths=paths, settings=s, port=8999, mock=True, fake_hw="t4x2")


@pytest.fixture
def client(state):
    with TestClient(create_app(state)) as c:
        yield c


def deploy(client, state):
    admin = {"Authorization": f"Bearer {state.auth.admin_token}"}
    spec = {"modality": "text", "model": {"source": "ollama", "id": "qwen3", "variant": "0.6b", "engine": "ollama"}}
    dep = client.post("/_kui/api/deployments", json=spec, headers=admin).json()
    for _ in range(100):
        cur = next(d for d in client.get("/_kui/api/deployments", headers=admin).json() if d["id"] == dep["id"])
        if cur["status"] == "ready":
            return cur
        time.sleep(0.1)
    raise AssertionError(cur)


def _drain(ws, done_type="done", limit=100):
    frames = []
    for _ in range(limit):
        frame = ws.receive_json()
        frames.append(frame)
        if frame.get("type") == done_type or frame.get("type") == "response.completed":
            return frames
    raise AssertionError(f"no {done_type} frame in {frames}")


def test_ws_chat_streams_chunks_and_done(client, state):
    deploy(client, state)
    key = {"Authorization": f"Bearer {state.auth.api_key}"}
    with client.websocket_connect("/v1/chat/completions", headers=key) as ws:
        ws.send_json({"model": "qwen3:0.6b", "messages": [{"role": "user", "content": "hello"}]})
        frames = _drain(ws)
    chunks = [f["chunk"] for f in frames if f.get("type") == "chunk"]
    assert chunks and chunks[0]["model"] == "qwen3:0.6b"
    assert any((c["choices"][0].get("delta") or {}).get("content") for c in chunks)
    done = frames[-1]
    assert done["type"] == "done" and done["finish_reason"] == "stop" and done["usage"]


def test_ws_chat_query_string_key(client, state):
    deploy(client, state)
    with client.websocket_connect(f"/v1/chat/completions?api_key={state.auth.api_key}") as ws:
        ws.send_json({"op": "ping"})
        assert ws.receive_json()["op"] == "pong"
        ws.send_json({"model": "qwen3:0.6b", "messages": [{"role": "user", "content": "hi"}]})
        assert _drain(ws)[-1]["type"] == "done"


def test_ws_chat_requires_key(client, state):
    deploy(client, state)
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/v1/chat/completions") as ws:
            ws.receive_json()


def test_ws_chat_passes_tool_calls_through(client, state):
    deploy(client, state)
    dep = next(iter(state.manager.deployments.values()))

    async def fake_stream(body):
        assert body.get("tools"), "tools must reach the backend"
        yield {"id": "x", "object": "chat.completion.chunk", "model": "m",
               "choices": [{"index": 0, "delta": {"role": "assistant", "content": None,
                                                  "tool_calls": [{"index": 0, "id": "call_1", "type": "function",
                                                                  "function": {"name": "get_weather",
                                                                               "arguments": "{\"city\":"}}]},
                           "finish_reason": None}]}
        yield {"id": "x", "object": "chat.completion.chunk", "model": "m",
               "choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0,
                                                                  "function": {"arguments": "\"Oslo\"}"}}]},
                            "finish_reason": "tool_calls"}]}

    dep.backend.chat_stream = fake_stream
    key = {"Authorization": f"Bearer {state.auth.api_key}"}
    tools = [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}]
    with client.websocket_connect("/v1/chat/completions", headers=key) as ws:
        ws.send_json({"model": "qwen3:0.6b", "tools": tools,
                      "messages": [{"role": "user", "content": "weather?"}]})
        frames = _drain(ws)
    deltas = [c["choices"][0]["delta"] for c in frames if c.get("type") == "chunk" for c in [c["chunk"]]]
    calls = [d["tool_calls"][0] for d in deltas if d.get("tool_calls")]
    assert calls[0]["function"]["name"] == "get_weather"
    assert "".join(c["function"].get("arguments", "") for c in calls) == '{"city":"Oslo"}'
    assert frames[-1]["finish_reason"] == "tool_calls"


def test_ws_completions_streams(client, state):
    deploy(client, state)
    key = {"Authorization": f"Bearer {state.auth.api_key}"}
    with client.websocket_connect("/v1/completions", headers=key) as ws:
        ws.send_json({"model": "qwen3:0.6b", "prompt": "hello world"})
        frames = _drain(ws)
    assert frames[-1]["type"] == "done"


def test_ws_realtime_session_and_response(client, state):
    deploy(client, state)
    key = {"Authorization": f"Bearer {state.auth.api_key}"}
    with client.websocket_connect("/v1/realtime", headers=key) as ws:
        created = ws.receive_json()
        assert created["type"] == "session.created"
        ws.send_json({"type": "response.create", "response": {
            "model": "qwen3:0.6b", "messages": [{"role": "user", "content": "hi"}]}})
        frames = _drain(ws, done_type="response.completed")
    types = [f["type"] for f in frames]
    assert "response.created" in types
    assert "response.output_text.delta" in types
    assert frames[-1]["response"]["status"] == "completed"


def test_models_advertise_tools_and_vision(client, state):
    deploy(client, state)
    key = {"Authorization": f"Bearer {state.auth.api_key}"}
    entries = client.get("/v1/models", headers=key).json()["data"]
    entry = next(e for e in entries if e["id"] == "qwen3:0.6b")
    assert entry["tools"] is True and entry["supports_tools"] is True
    assert entry["vision"] is False
    assert "tools" in entry["capabilities"]


def test_root_health_is_json_without_auth(client, state):
    r = client.get("/health")
    assert r.status_code == 200
    data = r.json()
    assert data["ok"] is True and isinstance(data["models"], list)

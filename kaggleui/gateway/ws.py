"""Public WebSocket APIs: OpenAI-style streaming chat/completions and a Realtime shim.

HTTP streaming uses SSE, which Cloudflare quick tunnels buffer badly. The same endpoints over
WebSocket (``ws://``, or ``wss://`` behind TLS / a named tunnel) stream token-by-token through
the tunnel. Protocol:

- ``/v1/chat/completions`` and ``/v1/completions``: send one JSON request body per message
  (the same body the HTTP endpoint takes; ``stream`` is implied). Replies are frames
  ``{"id": ..., "type": "chunk", "chunk": {...}}`` followed by
  ``{"id": ..., "type": "done", "finish_reason": ..., "usage": ...}``.
  ``{"op": "cancel", "id": ...}`` aborts a running request; ``{"op": "ping"}`` gets a pong.
  Image parts and ``tools``/``tool_calls`` pass through exactly like the HTTP API.
- ``/v1/realtime``: minimal OpenAI Realtime shape (``session.created`` on connect,
  ``response.create`` to generate, ``response.output_text.delta`` /
  ``response.function_call_arguments.delta`` while streaming, ``response.completed`` at the end).

Auth mirrors the HTTP gateway: Bearer API key, ``x-api-key``, Studio/access cookie, or
``?api_key=`` in the URL for header-less clients.
"""

from __future__ import annotations

import asyncio
import time
import uuid

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from .common import GatewayError, check_ws_access, find, state_of, wrap

router = APIRouter()

_CLOSE_CODES = {401: 4401, 403: 4403, 426: 4426, 429: 4429}


async def _authorized(ws: WebSocket, surface: str = "openai") -> bool:
    try:
        check_ws_access(ws, surface)
        return True
    except GatewayError as e:
        try:
            await ws.close(code=_CLOSE_CODES.get(e.status, 1008))
        except RuntimeError:
            pass
        return False


def _request_body(msg: dict) -> tuple[str, dict]:
    req_id = str(msg.get("id") or uuid.uuid4().hex[:12])
    body = msg.get("body") if isinstance(msg.get("body"), dict) else msg
    body = {k: v for k, v in body.items() if k not in ("op", "id")}
    return req_id, body


async def _stream_request(ws: WebSocket, send_lock: asyncio.Lock, req_id: str, body: dict, *,
                          completions: bool = False, realtime: bool = False,
                          response_id: str | None = None) -> None:
    async def send(msg: dict) -> None:
        async with send_lock:
            await ws.send_json(msg)

    finish: str | None = None
    usage: dict = {}
    item_id = "msg_" + uuid.uuid4().hex[:16]
    try:
        if state_of(ws).updates.blocked:
            raise GatewayError(426, state_of(ws).updates.status()["message"], "upgrade_required")
        dep = find(ws, body.get("model"), "text")
        backend = dep.backend
        assert backend
        stream = backend.completions_stream(body) if completions else backend.chat_stream(body)
        if realtime:
            await send({"type": "response.created", "response": {"id": response_id, "object": "response",
                        "status": "in_progress", "model": dep.served_name}})
        async for chunk in stream:
            chunk = {**chunk, "model": dep.served_name}
            if chunk.get("usage"):
                usage = chunk["usage"]
            if realtime:
                for choice in chunk.get("choices") or []:
                    delta = choice.get("delta") or {}
                    if delta.get("content"):
                        await send({"type": "response.output_text.delta", "response_id": response_id,
                                    "item_id": item_id, "output_index": 0, "content_index": 0,
                                    "delta": delta["content"]})
                    for tc in delta.get("tool_calls") or []:
                        fn = tc.get("function") or {}
                        if fn.get("arguments"):
                            await send({"type": "response.function_call_arguments.delta",
                                        "response_id": response_id, "item_id": item_id,
                                        "output_index": 0, "call_id": tc.get("id"),
                                        "name": fn.get("name"), "delta": fn["arguments"]})
                    if choice.get("finish_reason"):
                        finish = choice["finish_reason"]
            else:
                await send({"id": req_id, "type": "chunk", "chunk": chunk})
                for choice in chunk.get("choices") or []:
                    if choice.get("finish_reason"):
                        finish = choice["finish_reason"]
        if realtime:
            await send({"type": "response.completed", "response": {
                "id": response_id, "object": "response", "status": "completed", "model": dep.served_name,
                "usage": {"input_tokens": usage.get("prompt_tokens", 0),
                          "output_tokens": usage.get("completion_tokens", 0),
                          "total_tokens": usage.get("total_tokens", 0)}}})
        else:
            await send({"id": req_id, "type": "done", "finish_reason": finish or "stop", "usage": usage})
    except asyncio.CancelledError:
        if realtime:
            try:
                await send({"type": "response.completed", "response": {
                    "id": response_id, "object": "response", "status": "incomplete", "model": dep.served_name}})
            except RuntimeError:
                pass
        else:
            try:
                await send({"id": req_id, "type": "done", "finish_reason": "cancelled", "usage": usage})
            except RuntimeError:
                pass
        raise
    except Exception as e:  # noqa: BLE001
        err = wrap(e)
        if realtime:
            await send({"type": "error", "error": {"message": err.message, "type": err.kind, "code": err.code}})
            await send({"type": "response.completed", "response": {
                "id": response_id, "object": "response", "status": "failed"}})
        else:
            await send({"id": req_id, "type": "error",
                        "error": {"message": err.message, "type": err.kind, "code": err.code}})


async def _ws_chat(ws: WebSocket, *, completions: bool) -> None:
    if not await _authorized(ws):
        return
    await ws.accept()
    tasks: dict[str, asyncio.Task] = {}
    send_lock = asyncio.Lock()
    try:
        while True:
            msg = await ws.receive_json()
            if not isinstance(msg, dict):
                continue
            op = msg.get("op")
            if op == "ping":
                async with send_lock:
                    await ws.send_json({"op": "pong", "ts": time.time()})
                continue
            req_id, body = _request_body(msg)
            if op == "cancel":
                task = tasks.pop(req_id, None)
                if task:
                    task.cancel()
                continue
            tasks[req_id] = asyncio.create_task(
                _stream_request(ws, send_lock, req_id, body, completions=completions))
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        for task in list(tasks.values()):
            task.cancel()
        await asyncio.gather(*tasks.values(), return_exceptions=True)


@router.websocket("/v1/chat/completions")
async def ws_chat(ws: WebSocket):
    await _ws_chat(ws, completions=False)


@router.websocket("/v1/completions")
async def ws_completions(ws: WebSocket):
    await _ws_chat(ws, completions=True)


def _realtime_messages(items: list[dict]) -> list[dict]:
    msgs: list[dict] = []
    for item in items:
        role = item.get("role") or "user"
        content = item.get("content") or []
        if isinstance(content, str):
            msgs.append({"role": role, "content": content})
            continue
        parts: list[dict] = []
        for part in content:
            if not isinstance(part, dict):
                continue
            kind = part.get("type")
            if kind in ("input_text", "text"):
                parts.append({"type": "text", "text": part.get("text", "")})
            elif kind in ("input_image", "image"):
                url = part.get("image_url") or part.get("url")
                if url:
                    parts.append({"type": "image_url", "image_url": {"url": url}})
        if parts:
            msgs.append({"role": role, "content": parts})
    return msgs


@router.websocket("/v1/realtime")
async def ws_realtime(ws: WebSocket):
    if not await _authorized(ws):
        return
    await ws.accept()
    send_lock = asyncio.Lock()

    async def send(msg: dict) -> None:
        async with send_lock:
            await ws.send_json(msg)

    session: dict = {"id": "sess_" + uuid.uuid4().hex[:16], "object": "realtime.session",
                     "model": None, "modalities": ["text"], "voice": "alloy"}
    conversation: list[dict] = []
    tasks: dict[str, asyncio.Task] = {}
    await send({"type": "session.created", "session": session})
    try:
        while True:
            msg = await ws.receive_json()
            if not isinstance(msg, dict):
                continue
            kind = msg.get("type")
            if kind == "ping" or msg.get("op") == "ping":
                await send({"type": "pong", "ts": time.time()})
            elif kind == "session.update":
                session.update(msg.get("session") or {})
                await send({"type": "session.updated", "session": session})
            elif kind == "conversation.item.create":
                item = msg.get("item") or {}
                if item:
                    conversation.append(item)
            elif kind == "response.create":
                resp = msg.get("response") or {}
                response_id = "resp_" + uuid.uuid4().hex[:16]
                messages = resp.get("messages")
                if not isinstance(messages, list):
                    messages = _realtime_messages(conversation)
                instructions = resp.get("instructions") or session.get("instructions")
                if instructions:
                    messages = [{"role": "system", "content": str(instructions)}] + messages
                body = {"model": resp.get("model") or session.get("model"), "messages": messages}
                for k in ("temperature", "max_tokens", "max_output_tokens", "tools", "tool_choice",
                          "top_p", "seed", "response_format"):
                    if resp.get(k) is not None:
                        body["max_tokens" if k == "max_output_tokens" else k] = resp[k]
                if session.get("temperature") is not None and "temperature" not in body:
                    body["temperature"] = session["temperature"]
                if session.get("tools") and "tools" not in body:
                    body["tools"] = session["tools"]
                tasks[response_id] = asyncio.create_task(_stream_request(
                    ws, send_lock, response_id, body, realtime=True, response_id=response_id))
            elif kind == "response.cancel":
                for task in list(tasks.values()):
                    task.cancel()
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        for task in list(tasks.values()):
            task.cancel()
        await asyncio.gather(*tasks.values(), return_exceptions=True)

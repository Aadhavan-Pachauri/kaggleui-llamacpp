"""HTTPS/WSS serving: TLS config plumbing and self-signed certificate generation."""

from __future__ import annotations

import shutil

import pytest

from kaggleui.schemas import Settings
from kaggleui.server.run import build_state, ensure_self_signed, make_server
from kaggleui.server.state import AppState


def test_state_scheme_and_local_url(paths):
    plain = AppState(paths=paths, settings=Settings(), port=8890)
    assert plain.scheme == "http"
    assert plain.local_url() == "http://127.0.0.1:8890"
    tls = AppState(paths=paths, settings=Settings(), port=8890,
                   ssl_certfile="/tmp/c.crt", ssl_keyfile="/tmp/c.key")
    assert tls.scheme == "https"
    assert tls.local_url() == "https://127.0.0.1:8890"


def test_make_server_passes_tls_to_uvicorn(paths):
    state = AppState(paths=paths, settings=Settings(), port=8890,
                     ssl_certfile="/tmp/c.crt", ssl_keyfile="/tmp/c.key", ssl_keyfile_password="pw")
    cfg = make_server(state).config
    assert cfg.ssl_certfile == "/tmp/c.crt"
    assert cfg.ssl_keyfile == "/tmp/c.key"
    assert cfg.ssl_keyfile_password == "pw"


def test_make_server_plain_http_without_cert(paths):
    state = AppState(paths=paths, settings=Settings(), port=8890)
    assert make_server(state).config.ssl_certfile is None


def test_build_state_reads_tls_env(monkeypatch, tmp_path):
    monkeypatch.setenv("KAGGLEUI_SSL_CERT", "/tmp/env.crt")
    monkeypatch.setenv("KAGGLEUI_SSL_KEY", "/tmp/env.key")
    state = build_state(port=8890, home=str(tmp_path / "kui"))
    assert state.ssl_certfile == "/tmp/env.crt"
    assert state.scheme == "https"


@pytest.mark.skipif(not shutil.which("openssl"), reason="openssl not installed")
def test_ensure_self_signed_generates_once(paths):
    cert, key = ensure_self_signed(paths)
    from pathlib import Path

    assert Path(cert).exists() and Path(key).exists()
    assert "BEGIN CERTIFICATE" in Path(cert).read_text()
    assert ensure_self_signed(paths) == (cert, key)  # cached, not regenerated

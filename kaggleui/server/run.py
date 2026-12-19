"""Run the KaggleUI server in the foreground."""

from __future__ import annotations

import asyncio
import os
import shutil
import signal
import subprocess

import uvicorn

from ..config import Paths, default_tunnel
from ..schemas import Preset, Settings
from ..secretstore import init_local, load_kaggle_secrets
from .app import create_app
from .state import AppState


def ensure_self_signed(paths: Paths) -> tuple[str, str]:
    """Generate (once) a self-signed localhost certificate with the openssl CLI."""
    tls_dir = paths.home / "tls"
    tls_dir.mkdir(parents=True, exist_ok=True)
    cert, key = tls_dir / "localhost.crt", tls_dir / "localhost.key"
    if cert.exists() and key.exists():
        return str(cert), str(key)
    openssl = shutil.which("openssl")
    if not openssl:
        raise RuntimeError("TLS self-signed needs the `openssl` command. Install it, or pass "
                           "--ssl-cert/--ssl-key with your own certificate.")
    subprocess.run([openssl, "req", "-x509", "-newkey", "rsa:2048", "-keyout", str(key), "-out", str(cert),
                    "-days", "3650", "-nodes", "-subj", "/CN=localhost",
                    "-addext", "subjectAltName=DNS:localhost,IP:127.0.0.1"], check=True, capture_output=True)
    key.chmod(0o600)
    return str(cert), str(key)


def _truthy(value: str | None) -> bool:
    return (value or "").strip().lower() in ("1", "true", "yes", "on")


def build_state(*, port: int, tunnel: str | None = None, preset: Preset | None = None, mock: bool = False,
                fake_hw: str | None = None, home: str | None = None, ssl_cert: str | None = None,
                ssl_key: str | None = None, ssl_key_password: str | None = None,
                tls_self_signed: bool = False) -> AppState:
    secrets = load_kaggle_secrets()
    paths = Paths(home).ensure()
    init_local(paths.home)
    paths.apply_env()
    settings = preset.settings.model_copy(deep=True) if preset else Settings()
    if tunnel:
        settings.exposure.provider = tunnel  # type: ignore[assignment]
    elif not preset:
        settings.exposure.provider = default_tunnel()  # type: ignore[assignment]
    cert = ssl_cert or os.environ.get("KAGGLEUI_SSL_CERT") or None
    key = ssl_key or os.environ.get("KAGGLEUI_SSL_KEY") or None
    password = ssl_key_password or os.environ.get("KAGGLEUI_SSL_KEY_PASSWORD") or None
    if not cert and (tls_self_signed or _truthy(os.environ.get("KAGGLEUI_TLS_SELF_SIGNED"))):
        cert, key = ensure_self_signed(paths)
    return AppState(paths=paths, settings=settings, port=port, mock=mock, fake_hw=fake_hw, preset=preset,
                    secrets=secrets, ssl_certfile=cert, ssl_keyfile=key, ssl_keyfile_password=password)


def make_server(state: AppState, host: str = "127.0.0.1") -> uvicorn.Server:
    state.listen_host = host
    app = create_app(state)
    tls: dict = {}
    if state.ssl_certfile:
        tls = {"ssl_certfile": state.ssl_certfile}
        if state.ssl_keyfile:
            tls["ssl_keyfile"] = state.ssl_keyfile
        if state.ssl_keyfile_password:
            tls["ssl_keyfile_password"] = state.ssl_keyfile_password
    config = uvicorn.Config(app, host=host, port=state.port, log_level="warning", proxy_headers=True,
                            forwarded_allow_ips="127.0.0.1", ws_max_size=64 * 1024 * 1024,
                            timeout_graceful_shutdown=5, **tls)
    return uvicorn.Server(config)


async def serve_async(state: AppState, host: str = "127.0.0.1") -> None:
    server = make_server(state, host)
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, lambda: setattr(server, "should_exit", True))
        except (NotImplementedError, RuntimeError):
            pass
    await server.serve()


def serve(state: AppState, host: str = "127.0.0.1") -> None:
    asyncio.run(serve_async(state, host))

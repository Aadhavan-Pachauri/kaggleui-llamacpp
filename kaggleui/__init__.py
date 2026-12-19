"""KaggleUI — one-cell control panel for hosting AI models on Kaggle's free GPUs."""

from __future__ import annotations

__version__ = "0.2.16"


def launch(preset=None, *, block: bool = True, tunnel: str | None = None, port: int | None = None,
           ssl_cert: str | None = None, ssl_key: str | None = None, tls_self_signed: bool = False):
    """Start KaggleUI from a notebook cell.

    Starts the server in a background process, prints a link card with the admin token,
    and (when ``block`` is true) keeps the cell alive so batch ("Save & Run All") sessions
    don't end while models are being served. With ``ssl_cert``/``ssl_key`` (or
    ``tls_self_signed=True``) the server itself serves HTTPS/WSS instead of plain HTTP.
    """
    from .launcher import launch as _launch

    return _launch(preset=preset, block=block, tunnel=tunnel, port=port, ssl_cert=ssl_cert,
                   ssl_key=ssl_key, tls_self_signed=tls_self_signed)


def stop(home: str | None = None) -> bool:
    """Stop a KaggleUI server started with :func:`launch` (and the models it runs)."""
    from .launcher import stop as _stop

    return _stop(home)


def restart_tunnel(home: str | None = None) -> dict:
    """Reconnect the public URL without restarting running models."""
    from .launcher import restart_tunnel as _restart

    return _restart(home)

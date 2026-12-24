"""Paths, environment detection and preset loading."""

from __future__ import annotations

import json
import os
from pathlib import Path

from .schemas import Preset

ON_KAGGLE = os.path.isdir("/kaggle/working") or "KAGGLE_KERNEL_RUN_TYPE" in os.environ
ON_COLAB = "COLAB_RELEASE_TAG" in os.environ or "COLAB_GPU" in os.environ
ON_PAPERSPACE = os.environ.get("KAGGLEUI_PLATFORM", "").lower() == "paperspace" or (
    os.path.isdir("/storage") and os.path.isdir("/notebooks"))
ON_MODAL = os.environ.get("KAGGLEUI_PLATFORM", "").lower() == "modal"

DEFAULT_PORT = int(os.environ.get("KAGGLEUI_PORT", "8890"))


def _truthy(value: str | None) -> bool:
    return (value or "").strip().lower() in ("1", "true", "yes", "on")


class Paths:
    """Where models, runtimes, envs and logs live.

    By default everything big is on the ephemeral disk (``/tmp/kaggleui``), never in /kaggle/working
    (20 GB, saved as notebook output). With ``KAGGLEUI_PERSIST=1`` everything, including built
    runtimes and the KaggleUI package itself, is kept under a persistent directory instead.
    """

    def __init__(self, home: Path | None = None):
        default = os.environ.get("KAGGLEUI_HOME")
        if not default and _truthy(os.environ.get("KAGGLEUI_PERSIST")):
            if ON_KAGGLE:
                default = "/kaggle/working/kaggleui"
            elif ON_PAPERSPACE:
                default = "/storage/kaggleui"  # Paperspace persistent volume
            elif ON_MODAL:
                default = "/data/kaggleui"  # Modal Volume mount (see modal_app.py)
            elif ON_COLAB:
                # Google Drive (when mounted) survives Colab runtime recycling; /content does not.
                default = ("/content/drive/MyDrive/kaggleui"
                           if Path("/content/drive/MyDrive").is_dir() else "/content/kaggleui")
            else:
                default = str(Path.cwd() / ".kaggleui")
        self.home = Path(home or default or "/tmp/kaggleui")
        self.models = self.home / "models"
        self.hf_home = self.models / "hf"
        self.ollama_models = self.models / "ollama"
        self.envs = self.home / "envs"
        self.bin = self.home / "bin"
        self.src = self.home / "src"
        self.pkg = self.home / "pkg"
        self.logs = self.home / "logs"
        self.outputs = self.home / "outputs"
        self.cache = self.home / "cache"
        self.state_file = self.home / "state.json"

    def ensure(self) -> Paths:
        for p in (self.home, self.models, self.hf_home, self.ollama_models, self.envs, self.bin,
                  self.src, self.pkg, self.logs, self.outputs, self.cache):
            p.mkdir(parents=True, exist_ok=True)
        return self

    def apply_env(self) -> None:
        """Point every library's cache at our models dir so workers share downloads."""
        os.environ.setdefault("HF_HOME", str(self.hf_home))
        if str(self.hf_home).startswith("/content/drive"):
            # Google Drive (FUSE) breaks the HF cache's blob symlinks; store real files instead.
            os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS", "1")
        os.environ.setdefault("OLLAMA_MODELS", str(self.ollama_models))
        os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def load_preset(value: str | dict | Preset | None) -> Preset | None:
    """Accept a Preset, dict, JSON string, or path to a JSON file."""
    if value is None or value == "":
        return None
    if isinstance(value, Preset):
        return value
    if isinstance(value, dict):
        return Preset.model_validate(value)
    text = str(value).strip()
    if not text.startswith("{"):
        text = Path(text).expanduser().read_text()
    return Preset.model_validate(json.loads(text))


def default_tunnel() -> str:
    env = os.environ.get("KAGGLEUI_TUNNEL")
    if env:
        return env
    if ON_MODAL:
        return "none"  # Modal provides the public HTTPS URL itself
    return "cloudflare" if (ON_KAGGLE or ON_COLAB or ON_PAPERSPACE) else "none"

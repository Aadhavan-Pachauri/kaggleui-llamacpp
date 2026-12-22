"""Paths: persistent home mode keeps models, runtimes and the package under one directory."""

from __future__ import annotations

from pathlib import Path

from kaggleui.config import Paths


def test_default_home_is_ephemeral(monkeypatch):
    monkeypatch.delenv("KAGGLEUI_HOME", raising=False)
    monkeypatch.delenv("KAGGLEUI_PERSIST", raising=False)
    p = Paths()
    assert str(p.home) == "/tmp/kaggleui"


def test_persist_mode_moves_everything_under_one_home(monkeypatch, tmp_path):
    monkeypatch.delenv("KAGGLEUI_HOME", raising=False)
    monkeypatch.setenv("KAGGLEUI_PERSIST", "1")
    monkeypatch.chdir(tmp_path)
    p = Paths().ensure()
    # ON_KAGGLE is false off Kaggle, so persistent mode uses ./.kaggleui.
    assert p.home == tmp_path / ".kaggleui"
    for sub in (p.models, p.hf_home, p.envs, p.bin, p.src, p.pkg, p.logs):
        assert sub.is_dir() and sub.is_relative_to(p.home)
    assert p.pkg == p.home / "pkg"


def test_explicit_home_wins_over_persist(monkeypatch, tmp_path):
    monkeypatch.setenv("KAGGLEUI_PERSIST", "1")
    monkeypatch.setenv("KAGGLEUI_HOME", str(tmp_path / "custom"))
    assert Paths().home == tmp_path / "custom"


def test_paperspace_persist_home(monkeypatch):
    import kaggleui.config as cfg

    monkeypatch.setattr(cfg, "ON_PAPERSPACE", True)
    monkeypatch.setattr(cfg, "ON_KAGGLE", False)
    monkeypatch.delenv("KAGGLEUI_HOME", raising=False)
    monkeypatch.setenv("KAGGLEUI_PERSIST", "1")
    assert str(cfg.Paths().home) == "/storage/kaggleui"


def test_colab_persist_home_fallback(monkeypatch):
    import kaggleui.config as cfg

    monkeypatch.setattr(cfg, "ON_COLAB", True)
    monkeypatch.setattr(cfg, "ON_KAGGLE", False)
    monkeypatch.setattr(cfg, "ON_PAPERSPACE", False)
    monkeypatch.delenv("KAGGLEUI_HOME", raising=False)
    monkeypatch.setenv("KAGGLEUI_PERSIST", "1")
    # Drive not mounted in the test env: session-local /content home.
    if not Path("/content/drive/MyDrive").is_dir():
        assert str(cfg.Paths().home) == "/content/kaggleui"

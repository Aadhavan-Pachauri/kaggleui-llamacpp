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
    monkeypatch.setattr(cfg, "ON_MODAL", False)
    monkeypatch.delenv("KAGGLEUI_HOME", raising=False)
    monkeypatch.setenv("KAGGLEUI_PERSIST", "1")
    assert str(cfg.Paths().home) == "/storage/kaggleui"


def test_modal_persist_home(monkeypatch):
    import kaggleui.config as cfg

    monkeypatch.setattr(cfg, "ON_MODAL", True)
    monkeypatch.setattr(cfg, "ON_KAGGLE", False)
    monkeypatch.setattr(cfg, "ON_PAPERSPACE", False)
    monkeypatch.setattr(cfg, "ON_COLAB", False)
    monkeypatch.delenv("KAGGLEUI_HOME", raising=False)
    monkeypatch.setenv("KAGGLEUI_PERSIST", "1")
    assert str(cfg.Paths().home) == "/data/kaggleui"
    assert cfg.default_tunnel() == "none"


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


def test_drive_home_disables_hf_symlinks(monkeypatch):
    monkeypatch.delenv("HF_HUB_DISABLE_SYMLINKS", raising=False)
    Paths(home=Path("/content/drive/MyDrive/kaggleui")).apply_env()
    assert __import__("os").environ.get("HF_HUB_DISABLE_SYMLINKS") == "1"


def test_clear_suspend_removes_snapshot(tmp_path):
    from kaggleui.launcher import _clear_suspend

    home = tmp_path / "kui"
    home.mkdir()
    (home / "suspend.json").write_text("{}")
    (home / "suspend.consumed").write_text("1")
    _clear_suspend(Paths(home=home))
    assert not (home / "suspend.json").exists()
    assert not (home / "suspend.consumed").exists()


def test_venv_usable_checks_python(tmp_path):
    from kaggleui.engines.install import _venv_usable

    venv = tmp_path / "v"
    (venv / "bin").mkdir(parents=True)
    reqs = ["torch"]
    assert not _venv_usable(venv, reqs)  # no marker, no python
    (venv / ".kaggleui-ready").write_text("\n".join(reqs))
    assert not _venv_usable(venv, reqs)  # marker ok but python missing (broken FUSE venv)
    py = venv / "bin" / "python"
    py.write_text("x")
    py.chmod(0o755)
    assert _venv_usable(venv, reqs)

"""Suspend snapshots: freeze settings/deployments/training into persistent storage, then restore."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from kaggleui import suspend as suspend_mod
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


def _admin(state):
    return {"Authorization": f"Bearer {state.auth.admin_token}"}


def _deploy(client, state):
    spec = {"modality": "text", "model": {"source": "ollama", "id": "qwen3", "variant": "0.6b", "engine": "ollama"}}
    dep = client.post("/_kui/api/deployments", json=spec, headers=_admin(state)).json()
    for _ in range(100):
        cur = next(d for d in client.get("/_kui/api/deployments", headers=_admin(state)).json() if d["id"] == dep["id"])
        if cur["status"] == "ready":
            return cur
        time.sleep(0.1)
    raise AssertionError(cur)


def _fake_train_job(state):
    job = state.train._new_job("finetune", {
        "kind": "finetune", "base_model": "Qwen/Qwen3-0.6B", "method": "qlora", "backend": "hf",
        "dataset": {"kind": "hf", "id": "x/y", "name": None, "split": "train"},
        "epochs": 1.0, "lr": 0.0001, "seq_len": 2048, "batch_size": 1, "grad_accum": 1,
        "rank": 16, "alpha": 32, "dropout": 0.05, "scheduler": "cosine", "optimizer": "adamw_torch",
        "warmup_ratio": 0.03, "seed": 42, "gradient_checkpointing": True, "trust_remote_code": False,
        "packing": True, "group_by_length": True, "gguf_hint": False, "variant": None,
        "save_checkpoints": True, "save_steps": 50, "resume_checkpoint": None,
        "native_optimizer": "adamw", "output_format": "adapter", "quant": "Q4_K_M",
    }, {"label": "qlora · Qwen/Qwen3-0.6B", "method": "qlora", "backend": "hf",
        "base_model": "Qwen/Qwen3-0.6B", "dataset": "x/y", "output_format": "adapter", "quant": None})
    job["status"] = "running"
    job["step"] = 120
    checkpoint = Path(job["job_dir"]) / "checkpoints" / "checkpoint-120"
    checkpoint.mkdir(parents=True, exist_ok=True)
    return job


def test_suspend_requires_admin(client, state):
    assert client.post("/_kui/api/suspend").status_code == 401


def test_suspend_freezes_and_resume_restores(client, state, monkeypatch):
    monkeypatch.setenv("KAGGLEUI_TRAIN_PYTHON", sys.executable)
    _deploy(client, state)
    fake = _fake_train_job(state)
    before_deps = len(state.manager.deployments)

    r = client.post("/_kui/api/suspend", headers=_admin(state))
    assert r.status_code == 200, r.text
    summary = r.json()
    assert summary["deployments"] >= 1 and summary["train_jobs"] == 1
    assert (state.paths.home / "suspend.json").exists()
    script = (state.paths.home / "run.sh").read_text()
    assert "kaggleui.launch()" in script and "KAGGLEUI_PERSIST=1" in script
    # The script embeds the snapshot so it can restore even when the home was wiped.
    assert "Restoring suspended session snapshot" in script and '"qwen3"' in script
    assert suspend_mod.peek(state.paths) is not None
    assert client.get("/_kui/api/overview", headers=_admin(state)).json()["suspended"] is not None

    # Nothing was stopped by suspending.
    assert len(state.manager.deployments) == before_deps
    assert state.train.jobs[fake["id"]]["status"] == "running"

    # Change a setting; resume must restore the snapshot's version.
    client.put("/_kui/api/settings", headers=_admin(state), json={"api": {"require_key": False}})
    assert state.settings.api.require_key is False
    r = client.post("/_kui/api/suspend/resume", headers=_admin(state))
    assert r.status_code == 200, r.text
    restored = r.json()
    assert restored["deployments"] >= 1 and restored["train_jobs"] == 1
    assert state.settings.api.require_key is True
    assert len(state.manager.deployments) > before_deps
    # A new training job was relaunched from the snapshot (with the checkpoint path carried over).
    resumed = [j for j in state.train.jobs.values() if j["id"] != fake["id"]]
    assert resumed and resumed[0]["spec"].get("resume_checkpoint") is not None
    # Manifest consumed.
    assert suspend_mod.peek(state.paths) is None
    assert list(state.paths.home.glob("suspend.resumed-*.json"))


def test_manifest_found_in_attached_output(state, tmp_path, monkeypatch):
    # Simulates a saved notebook version attached as input in a fresh session (home was wiped).
    attached_home = tmp_path / "input" / "mynotebook" / "kaggleui"
    attached_home.mkdir(parents=True)
    (attached_home / "suspend.json").write_text(json.dumps(
        {"created_at": 123.5, "version": "0.2.16", "settings": {}, "deployments": [{}, {}], "train_jobs": [{}]}))
    monkeypatch.setenv("KAGGLEUI_INPUT_DIR", str(tmp_path / "input"))
    found = suspend_mod.peek(state.paths)
    assert found is not None and found["deployments"] == 2 and found["train_jobs"] == 1
    suspend_mod.consume(state.paths)  # read-only input: consumed via marker in home
    assert suspend_mod.peek(state.paths) is None
    assert (state.paths.home / "suspend.consumed").exists()

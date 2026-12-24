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


def test_backup_zips_split_models_from_app(state, tmp_path):
    import zipfile

    home = state.paths.home
    (home / "models" / "hf" / "m.gguf").parent.mkdir(parents=True, exist_ok=True)
    (home / "models" / "hf" / "m.gguf").write_bytes(b"model")
    ckpt = home / "train" / "job1" / "checkpoints" / "checkpoint-5"
    ckpt.mkdir(parents=True)
    (ckpt / "model.safetensors").write_bytes(b"ckpt")
    (home / "train" / "job1" / "spec.json").write_text("{}")
    (home / "suspend.json").write_text("{}")
    (home / "envs" / "v").mkdir(parents=True)
    (home / "envs" / "v" / "py").write_text("x")
    (home / "logs").mkdir(exist_ok=True)
    (home / "logs" / "big.log").write_text("noise")

    staging = tmp_path / "staging"
    result = suspend_mod.build_backup_zips(state.paths, staging)
    app_names = set(zipfile.ZipFile(result["app_zip"]).namelist())
    model_names = set(zipfile.ZipFile(result["models_zip"]).namelist())
    assert "suspend.json" in app_names and "envs/v/py" in app_names
    assert "train/job1/spec.json" in app_names
    assert not any(n.startswith("models/") for n in app_names)
    assert not any(n.startswith("logs/") for n in app_names)
    assert "models/hf/m.gguf" in model_names
    assert "train/job1/checkpoints/checkpoint-5/model.safetensors" in model_names
    assert "suspend.json" not in model_names


async def test_wait_for_models_blocks_until_restore_done(state):
    import asyncio

    pending = state.paths.home / ".models-restoring"
    done = state.paths.models / ".restore-done"
    assert await suspend_mod.wait_for_models(state.paths) is False  # nothing pending: no wait

    pending.touch()
    task = asyncio.create_task(suspend_mod.wait_for_models(state.paths))
    await asyncio.sleep(0.3)
    assert not task.done()  # still unzipping in the background
    done.parent.mkdir(parents=True, exist_ok=True)
    done.touch()
    pending.unlink()
    assert await asyncio.wait_for(task, timeout=10) is True


def test_backup_endpoint_validation(client, state):
    assert client.post("/_kui/api/suspend/backup", headers=_admin(state),
                       json={"system_dataset": "noslash", "models_dataset": "owner/models"}).status_code == 400
    assert client.post("/_kui/api/suspend/backup", headers=_admin(state),
                       json={"system_dataset": "owner/system", "models_dataset": "noslash"}).status_code == 400
    assert client.post("/_kui/api/suspend/backup",
                       json={"system_dataset": "owner/system", "models_dataset": "owner/models"}).status_code == 401


def test_ensure_kaggle_json_from_legacy_pair(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("KAGGLE_USERNAME", "someuser")
    monkeypatch.setenv("KAGGLE_KEY", "legacysecret")
    suspend_mod._ensure_kaggle_json()
    written = json.loads((tmp_path / ".kaggle" / "kaggle.json").read_text())
    assert written == {"username": "someuser", "key": "legacysecret"}
    # Second call must not overwrite an existing file.
    (tmp_path / ".kaggle" / "kaggle.json").write_text("{}")
    suspend_mod._ensure_kaggle_json()
    assert json.loads((tmp_path / ".kaggle" / "kaggle.json").read_text()) == {}


async def test_gguf_training_stays_adapter_only(client, state, monkeypatch):
    from kaggleui.train import manager as mgr

    called = {}

    async def fake_prepare_gguf(self, job, ctx, base):
        called["prepare"] = base
        return "/tmp/hf-staging", "/data/bonsai-PTQ1_0.gguf"

    async def fake_run(self, job, spec):
        called["spec"] = spec
        job["status"] = "done"

    monkeypatch.setattr(mgr.TrainManager, "_prepare_gguf_for_adapter", fake_prepare_gguf)
    monkeypatch.setattr(mgr.TrainManager, "_run", fake_run)
    monkeypatch.setattr(mgr.TrainManager, "_convert_adapter_to_gguf", lambda *a, **k: None)
    monkeypatch.setattr(mgr.TrainManager, "_resolve_base", lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not look for a twin")))
    monkeypatch.setattr(mgr.TrainManager, "_run_native", lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not expand to FP")))
    async def no_wait(*a, **k):
        return False

    monkeypatch.setattr(mgr.suspend_mod, "wait_for_models", no_wait)

    r = client.post("/_kui/api/train/finetune", headers=_admin(state), json={
        "base_model": "dealignai/Bonsai-2.5-27B-UNCENSORED-GGUF", "gguf": True,
        "method": "full", "dataset": {"id": "x/y"}, "output_format": "adapter"})
    assert r.status_code == 200, r.text
    for _ in range(300):
        cur = next(j for j in client.get("/_kui/api/train", headers=_admin(state)).json()
                   if j["id"] == r.json()["id"])
        if cur["status"] in ("done", "failed"):
            break
        time.sleep(0.05)
    assert cur["status"] == "done", (cur, client.get(f"/_kui/api/train/{cur['id']}/logs", headers=_admin(state)).json()["lines"][-8:])
    assert called["spec"]["method"] == "qlora"
    assert called["spec"]["output_format"] == "adapter"
    assert called["spec"]["quant"] is None
    assert cur["adapter_base"] == "/data/bonsai-PTQ1_0.gguf"


def test_sigv4_headers_structure_and_stability():
    from datetime import datetime, timezone

    now = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
    h1 = suspend_mod._sigv4_headers("PUT", "https://s3.example.com/bucket/kaggleui-backup/app.zip",
                                    "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
                                    "AKIDEXAMPLE", "secretsecret", "us-east-1", now=now)
    h2 = suspend_mod._sigv4_headers("PUT", "https://s3.example.com/bucket/kaggleui-backup/app.zip",
                                    "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
                                    "AKIDEXAMPLE", "secretsecret", "us-east-1", now=now)
    assert h1 == h2  # deterministic
    auth = h1["Authorization"]
    assert auth.startswith("AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/20260102/us-east-1/s3/aws4_request")
    assert "SignedHeaders=host;x-amz-content-sha256;x-amz-date" in auth
    assert len(auth.rsplit("Signature=", 1)[1]) == 64
    other = suspend_mod._sigv4_headers("PUT", "https://s3.example.com/bucket/kaggleui-backup/app.zip",
                                        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
                                        "AKIDEXAMPLE", "different-secret", "us-east-1", now=now)
    assert other["Authorization"] != auth


def test_complete_multipart_xml():
    xml = suspend_mod._complete_multipart_xml([(1, '"etag1"'), (2, '"etag2"')])
    assert "<PartNumber>1</PartNumber><ETag>\"etag1\"</ETag>" in xml
    assert xml.startswith('<?xml version="1.0" encoding="UTF-8"?>')


def test_stop_local_only_snapshots_and_terminates(client, state, monkeypatch):
    calls: list[bool] = []
    monkeypatch.setattr(suspend_mod, "_terminate", lambda: calls.append(True))
    r = client.post("/_kui/api/stop", headers=_admin(state),
                    json={"local_only": True, "delay_seconds": 0.1})
    assert r.status_code == 200, r.text
    assert r.json()["mode"] == "local"
    assert (state.paths.home / "suspend.json").exists()
    deadline = time.time() + 5
    while time.time() < deadline and not calls:
        time.sleep(0.1)
    assert calls, "server should have been asked to terminate after saving"


def test_stop_s3_not_configured_is_400(client, state, monkeypatch):
    for name in ("KAGGLEUI_S3_ENDPOINT", "KAGGLEUI_S3_BUCKET", "KAGGLEUI_S3_ACCESS_KEY", "KAGGLEUI_S3_SECRET_KEY"):
        monkeypatch.delenv(name, raising=False)
    r = client.post("/_kui/api/stop", headers=_admin(state), json={"s3": True})
    assert r.status_code == 400
    assert "S3" in r.json()["detail"]


def test_fingerprints_detect_stale_binaries(state):
    binary = state.paths.bin / "llama-server"
    binary.parent.mkdir(parents=True, exist_ok=True)
    binary.write_bytes(b"fake-binary-v1")
    binary.chmod(0o755)
    recorded = suspend_mod.compute_fingerprints(state.paths)
    assert recorded
    assert suspend_mod.verify_fingerprints(state.paths, recorded) == []
    binary.write_bytes(b"tampered")
    assert suspend_mod.verify_fingerprints(state.paths, recorded) == [str(binary.relative_to(state.paths.home))]


def test_latest_checkpoint_pointer_generation(state):
    job = state.train._new_job("finetune", {}, {"label": "x"})
    base = Path(job["job_dir"]) / "checkpoints"
    (base / "checkpoint-10").mkdir(parents=True)
    (base / "checkpoint-20").mkdir(parents=True)
    assert suspend_mod._latest_checkpoint(Path(job["job_dir"])).endswith("checkpoint-20")
    # A verified checkpoint is promoted to latest.json and wins over the incomplete newer one.
    (base / "checkpoint-10" / "trainer_state.json").write_text("{}")
    manifest = suspend_mod.build_manifest(state)
    entry = next(e for e in manifest["train_jobs"] if e["kind"] == "finetune")
    assert entry["checkpoint"].endswith("checkpoint-10")
    assert (base / "latest.json").exists()
    assert suspend_mod._latest_checkpoint(Path(job["job_dir"])).endswith("checkpoint-10")

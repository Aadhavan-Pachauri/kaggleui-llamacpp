"""Training estimates and the fine-tune/quantize API (worker runs fail fast without torch)."""

from __future__ import annotations

import sys
import time

import pytest
from fastapi.testclient import TestClient

from kaggleui.schemas import Settings
from kaggleui.server.app import create_app
from kaggleui.server.state import AppState
from kaggleui.train.estimate import estimate_training, parse_params_b


def test_estimate_scales_with_epochs_and_rows():
    one = estimate_training(params_b=7, rows=1000, epochs=1, method="qlora")
    many = estimate_training(params_b=7, rows=1000, epochs=3, method="qlora")
    assert many["est_seconds"] > one["est_seconds"] * 2.5
    assert many["total_tokens"] == one["total_tokens"] * 3
    assert many["steps"] == one["steps"] * 3


def test_estimate_memory_ordering():
    full = estimate_training(params_b=8, rows=100, method="full")
    lora = estimate_training(params_b=8, rows=100, method="lora")
    qlora = estimate_training(params_b=8, rows=100, method="qlora")
    assert full["est_vram_gb"] > lora["est_vram_gb"] > qlora["est_vram_gb"]


def test_parse_params_b():
    assert parse_params_b("Qwen/Qwen2.5-7B-Instruct") == 7.0
    assert parse_params_b("prism-ml/Ternary-Bonsai-2.5-27B-GGUF") == 27.0
    assert parse_params_b("model-no-size") is None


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


def test_estimate_endpoint_no_network(client, state):
    r = client.post("/_kui/api/train/estimate", headers=_admin(state), json={
        "base_model": "Qwen/Qwen2.5-7B-Instruct", "params_b": 7, "rows": 5000,
        "method": "qlora", "epochs": 2, "seq_len": 2048})
    assert r.status_code == 200, r.text
    data = r.json()
    assert data["rows"] == 5000 and data["est_seconds"] > 0 and data["steps"] > 0
    assert "fits" in data


def test_finetune_rejects_gguf_base(client, state):
    r = client.post("/_kui/api/train/finetune", headers=_admin(state), json={
        "base_model": "some/model.gguf", "method": "lora", "dataset_id": "x/y"})
    assert r.status_code == 400
    assert "gguf" in r.json()["detail"].lower()


def test_quantize_rejects_bad_target(client, state):
    r = client.post("/_kui/api/train/quantize", headers=_admin(state), json={
        "source": "some/model", "target_quant": "Q9_K"})
    assert r.status_code == 400


def test_finetune_job_runs_and_fails_without_torch(client, state, monkeypatch):
    monkeypatch.setenv("KAGGLEUI_TRAIN_PYTHON", sys.executable)
    r = client.post("/_kui/api/train/finetune", headers=_admin(state), json={
        "base_model": "Qwen/Qwen2.5-7B-Instruct", "method": "qlora", "backend": "hf",
        "dataset": {"id": "no/such-dataset-for-tests"}, "epochs": 1})
    assert r.status_code == 200, r.text
    job = r.json()
    assert job["kind"] == "finetune" and job["backend"] == "hf"
    # The worker has no torch/datasets in the test env (or the dataset does not exist): it must fail, not hang.
    for _ in range(150):
        jobs = client.get("/_kui/api/train", headers=_admin(state)).json()
        cur = next(j for j in jobs if j["id"] == job["id"])
        if cur["status"] in ("failed", "done", "stopped"):
            break
        time.sleep(0.2)
    assert cur["status"] == "failed", cur
    logs = client.get(f"/_kui/api/train/{job['id']}/logs", headers=_admin(state)).json()["lines"]
    assert logs

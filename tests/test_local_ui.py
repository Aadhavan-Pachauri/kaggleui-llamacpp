"""Local launcher UI: config, full-terminal live streaming and repeatable runs."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from kaggleui.local_ui import create_app


def test_config_exposes_cells_and_gpu_options():
    with TestClient(create_app()) as c:
        cfg = c.get("/api/config").json()
        assert "cpu" in cfg["gpus"] and "L4" in cfg["gpus"]
        assert {"kaggle", "colab", "paperspace", "restore_datasets", "restore_s3"}.issubset(cfg["cells"])
        assert "KAGGLEUI_PERSIST" in cfg["cells"]["kaggle"]


def test_run_streams_full_terminal_and_is_repeatable():
    with TestClient(create_app()) as c:
        first = c.post("/api/run", json={"custom": "printf 'alpha\\nbeta\\n'; echo finished"}).json()
        with c.websocket_connect(f"/ws?job={first['id']}") as ws:
            lines, done = [], None
            while True:
                msg = ws.receive_json()
                if msg["type"] == "line":
                    lines.append(msg["line"])
                else:
                    done = msg
                    break
        assert done["code"] == 0
        assert any("alpha" in line for line in lines) and any("beta" in line for line in lines)
        assert any("finished" in line for line in lines)
        log = c.get(f"/api/jobs/{first['id']}/log").json()
        assert log["status"] == "done" and "beta" in log["log"]

        second = c.post("/api/run", json={"custom": "echo second-run"}).json()
        assert second["id"] != first["id"]
        with c.websocket_connect(f"/ws?job={second['id']}") as ws:
            out = []
            while True:
                msg = ws.receive_json()
                if msg["type"] == "line":
                    out.append(msg["line"])
                else:
                    break
        assert any("second-run" in line for line in out)
        assert any(j["id"] == first["id"] for j in c.get("/api/jobs").json())


def test_modal_gpu_is_env_selectable():
    src = (Path(__file__).resolve().parents[1] / "modal_app.py").read_text()
    assert 'os.environ.get("MODAL_GPU")' in src
    assert "gpu=gpu" in src
    assert "numpy>=1.24" in src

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


def test_attn_implementation_choice():
    from kaggleui.train.worker import _attn_implementation

    assert _attn_implementation(90, True) == "flash_attention_2"
    assert _attn_implementation(80, True) == "flash_attention_2"
    assert _attn_implementation(75, True) == "sdpa"   # T4: no FA2
    assert _attn_implementation(90, False) == "sdpa"  # package missing
    assert _attn_implementation(None, True) == "sdpa"


def test_dataset_rows_parsers():
    from kaggleui.train.estimate import _rows_from_carddata, _rows_from_parquet

    # Real /parquet shape: {config: {split: [urls]}} — no counts at all.
    assert _rows_from_parquet({"default": {"train": ["u1", "u2"]}}, "train") is None
    # List-of-shards shape (when the server provides counts).
    assert _rows_from_parquet([{"split": "train", "num_rows": 100}, {"split": "train", "num_rows": 23},
                               {"split": "test", "num_rows": 5}], "train") == 123
    # cardData fallback shape.
    card = {"cardData": {"dataset_info": [{"splits": {"train": {"num_examples": 10000}}}]}}
    assert _rows_from_carddata(card, "train") == 10000
    assert _rows_from_carddata(card, "test") is None


def test_tensor_to_numpy_exact_quantized_values():
    np = pytest.importorskip("numpy")

    from kaggleui.train.worker import tensor_to_numpy

    class FakeType:
        def __init__(self, name):
            self.name = name

    class FakeTensor:
        def __init__(self, name, data, shape):
            self.tensor_type = FakeType(name)
            self.data = data
            self.shape = shape

    # Passthrough for float tensors.
    t = FakeTensor("F16", np.array([[1, 2], [3, 4]], dtype=np.float16), (2, 2))
    assert tensor_to_numpy(t).tolist() == [[1, 2], [3, 4]]
    # Quantized tensors go through the dequantize function with the exact type object.
    seen = {}

    def fake_dequant(data, qtype):
        seen["type"] = qtype.name
        return data.astype(np.float32) * 2

    t = FakeTensor("Q8_0", np.array([1, 2, 3, 4], dtype=np.uint8), (2, 2))
    out = tensor_to_numpy(t, fake_dequant)
    assert seen["type"] == "Q8_0"
    assert out.reshape(2, 2).tolist() == [[2, 4], [6, 8]]
    # Unsupported type without a dequantizer: clear marker for the fallback path.
    with pytest.raises(RuntimeError, match="UNSUPPORTED_TENSOR_TYPE:PTQ1_0"):
        tensor_to_numpy(FakeTensor("PTQ1_0", np.array([1], dtype=np.uint8), (1,)))


def test_dataset_info_parsers_and_limit_estimate(client, state, monkeypatch):
    from kaggleui.train import estimate as est

    assert est._rows_from_carddata({"cardData": {"dataset_info": {"splits": {"train": {"num_examples": 123}}}}}, "train") == 123
    assert est._rows_from_carddata({"cardData": {"dataset_info": [{"splits": {"train": {"num_examples": 5}}},
                                                                    {"splits": {"train": {"num_examples": 7}}}]}}, "train") == 12
    splits, rows = est._rows_from_datasets_server(
        {"size": {"dataset": {"num_rows": 100}, "splits": [{"split": "train", "num_rows": 80},
                                                           {"split": "test", "num_rows": 20}]}}, "train")
    assert splits == {"train": 80, "test": 20} and rows == 80

    async def fake_params(model_id):
        return 7.0

    async def fake_info(dataset_id, split="train"):
        return {"id": dataset_id, "splits": {"train": 1000}, "rows": 1000}

    monkeypatch.setattr(est, "fetch_model_params_b", fake_params)
    monkeypatch.setattr(est, "fetch_dataset_info", fake_info)
    r = client.post("/_kui/api/train/estimate", headers=_admin(state), json={
        "base_model": "x/y", "method": "qlora", "epochs": 1, "seq_len": 1024, "batch_size": 1, "grad_accum": 1,
        "datasets": [{"id": "a/b", "split": "train", "limit": 100, "repeat": 3},
                     {"id": "c/d", "split": "train", "rows": 50, "repeat": 2}]})
    assert r.status_code == 200, r.text
    data = r.json()
    assert data["rows"] == 400 and data["rows_source"] == "multi-dataset"
    assert data["datasets"][0]["effective_rows"] == 300 and data["datasets"][1]["effective_rows"] == 100


def test_worker_message_fallback_without_chat_template():
    from kaggleui.train.worker import _examples, _format_messages

    class DS:
        column_names = ["messages"]

        def __iter__(self):
            yield {"messages": [{"role": "user", "content": "hi"},
                                {"role": "assistant", "content": [{"type": "text", "text": "hello"}]}]}

    class Tok:
        chat_template = None

    examples = _examples(DS(), Tok())
    assert examples and "user: hi" in examples[0][0] and "assistant: hello" in examples[0][0]
    assert _format_messages([{"role": "user", "content": "x"}]) == "user: x"


def test_normalize_datasets_multi_and_legacy():
    from kaggleui.train.manager import normalize_datasets

    multi = normalize_datasets({"datasets": [
        {"id": "a/b", "split": "train", "repeat": 2},
        {"path": "/data/local.jsonl", "repeat": 3},
        {"id": "c/d"},
        {"bad": True},
    ]})
    assert multi == [
        {"kind": "hf", "id": "a/b", "name": None, "split": "train", "repeat": 2, "limit": 0},
        {"kind": "file", "path": "/data/local.jsonl", "repeat": 3, "limit": 0},
        {"kind": "hf", "id": "c/d", "name": None, "split": "train", "repeat": 1, "limit": 0},
    ]
    legacy = normalize_datasets({"dataset_id": "x/y"})
    assert legacy == [{"kind": "hf", "id": "x/y", "name": None, "split": "train", "repeat": 1, "limit": 0}]
    assert normalize_datasets({}) == []


def test_downloaded_repo_ids_scan(state, tmp_path):
    from kaggleui.catalog.service import CatalogService

    hf_home = tmp_path / "hf"
    snap = hf_home / "hub" / "models--Qwen--Qwen3-8B" / "snapshots" / "abc123"
    snap.mkdir(parents=True)
    (snap / "model.gguf").write_bytes(b"x")
    (hf_home / "hub" / "models--empty--repo").mkdir(parents=True)  # no snapshots: not downloaded
    svc = CatalogService(lambda: state.probe.snapshot(), hf_home=hf_home)
    assert svc.downloaded_repo_ids() == {"Qwen/Qwen3-8B"}
    models = svc.downloaded_models()
    assert models and models[0]["id"] == "Qwen/Qwen3-8B" and models[0]["path"].endswith("abc123")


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
    assert full["est_ram_gb"] > lora["est_ram_gb"] > qlora["est_ram_gb"]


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


def test_finetune_accepts_gguf_base_and_resolves_twin(client, state, monkeypatch):
    # A GGUF repo that doesn't exist: accepted (never a bare 400), then the job fails
    # with a resolution message instead of silently training something else.
    monkeypatch.setenv("KAGGLEUI_TRAIN_PYTHON", sys.executable)
    r = client.post("/_kui/api/train/finetune", headers=_admin(state), json={
        "base_model": "some-owner/Some-Model-7B-GGUF", "method": "qlora", "gguf": True,
        "dataset": {"id": "x/y"}, "output_format": "adapter"})
    assert r.status_code == 200, r.text
    job = r.json()
    for _ in range(150):
        jobs = client.get("/_kui/api/train", headers=_admin(state)).json()
        cur = next(j for j in jobs if j["id"] == job["id"])
        if cur["status"] in ("failed", "done", "stopped"):
            break
        time.sleep(0.2)
    assert cur["status"] == "failed", cur
    logs = client.get(f"/_kui/api/train/{job['id']}/logs", headers=_admin(state)).json()["lines"]
    assert logs
    text = " ".join([cur.get("message") or "", *logs]).lower()
    assert "gguf" in text or "safetensors" in text or "error" in text


def test_native_cmd_and_text_prep_helpers():
    from kaggleui.train.manager import build_native_cmd
    from kaggleui.train.worker import build_config_dict, map_tensor_name, row_to_text

    cmd = build_native_cmd("/bin/llama-finetune", "m-f16.gguf", "data.txt", "out.gguf",
                           epochs=2, lr=1e-5, seq_len=1024, batch_size=2, n_gpu_layers=999)
    assert cmd[0] == "/bin/llama-finetune"
    assert cmd[cmd.index("--model") + 1] == "m-f16.gguf"
    assert cmd[cmd.index("-o") + 1] == "out.gguf"
    assert cmd[cmd.index("--epochs") + 1] == "2"
    assert cmd[cmd.index("-b") + 1] == "2048"
    assert cmd[cmd.index("-lr") + 1] == "1e-05"

    assert row_to_text({"text": "hello"}) == "hello"
    assert row_to_text({"prompt": "Q?", "completion": "A."}) == "Q?A."
    assert "user: hi" in row_to_text({"messages": [{"role": "user", "content": "hi"},
                                                    {"role": "assistant", "content": "hey"}]})

    assert map_tensor_name("token_embd.weight") == "model.embed_tokens.weight"
    assert map_tensor_name("blk.3.attn_q.weight") == "model.layers.3.self_attn.q_proj.weight"
    assert map_tensor_name("blk.0.ffn_down.weight") == "model.layers.0.mlp.down_proj.weight"
    cfg = build_config_dict({"qwen3.embedding_length": 2560, "qwen3.block_count": 36,
                             "qwen3.feed_forward_length": 9728, "qwen3.attention.head_count": 32,
                             "qwen3.attention.head_count_kv": 8, "qwen3.context_length": 32768,
                             "qwen3.attention.rope.dimension_count": 128}, "qwen3", 151936)
    assert cfg["model_type"] == "qwen3" and cfg["num_hidden_layers"] == 36 and cfg["head_dim"] == 128


def test_qwen35_hybrid_config_and_tensor_mapping():
    from kaggleui.lowbit.import_hf import map_tensor_name
    from kaggleui.train.worker import build_config_dict

    meta = {
        "qwen35.embedding_length": 5120, "qwen35.block_count": 64, "qwen35.feed_forward_length": 17408,
        "qwen35.attention.head_count": 24, "qwen35.attention.head_count_kv": 4,
        "qwen35.attention.key_length": 256, "qwen35.attention.value_length": 256,
        "qwen35.attention.rope.dimension_count": 64, "qwen35.attention.rope.dimension_sections": [11, 11, 10, 0],
        "qwen35.attention.rope.freq_base": 1e7, "qwen35.attention.layer_norm_rms_epsilon": 1e-6,
        "qwen35.context_length": 262144, "qwen35.full_attention_interval": 4,
        "qwen35.ssm.conv_kernel": 4, "qwen35.ssm.state_size": 128,
        "qwen35.ssm.group_count": 16, "qwen35.ssm.time_step_rank": 48, "qwen35.ssm.inner_size": 6144,
    }
    cfg = build_config_dict(meta, "qwen35", 248320)
    assert cfg["model_type"] == "qwen3_5_text" and cfg["architectures"] == ["Qwen3_5ForCausalLM"]
    assert cfg["head_dim"] == 256 and cfg["num_hidden_layers"] == 64
    assert cfg["layer_types"][3] == "full_attention" and cfg["layer_types"][0] == "linear_attention"
    assert sum(t == "full_attention" for t in cfg["layer_types"]) == 16
    assert cfg["linear_num_value_heads"] == 48 and cfg["linear_num_key_heads"] == 16
    assert cfg["partial_rotary_factor"] == 0.25
    assert map_tensor_name("blk.3.attn_qkv.weight") == "model.layers.3.linear_attn.in_proj_qkv.weight"
    assert map_tensor_name("blk.3.attn_gate.weight") == "model.layers.3.linear_attn.in_proj_z.weight"
    assert map_tensor_name("blk.3.post_attention_norm.weight") == "model.layers.3.post_attention_layernorm.weight"
    assert map_tensor_name("blk.3.ssm_a") == "model.layers.3.linear_attn.A_log"
    assert map_tensor_name("blk.3.ssm_dt.bias") == "model.layers.3.linear_attn.dt_bias"
    assert map_tensor_name("output.weight") == "lm_head.weight"


def test_server_args_lora_adapters(paths, hw, tmp_path):
    from kaggleui.engines.context import EngineContext
    from kaggleui.engines.llamacpp import server_args
    from kaggleui.schemas import DeploymentSpec

    s = DeploymentSpec(modality="text", model={"source": "hf", "id": "org/m", "engine": "llama_cpp"},
                       options={"lora_adapters": ["/tmp/adapter.gguf"], "lora_scale": 0.5})
    ctx = EngineContext(paths=paths, dep_id="t", served_name="m", gpus=[0], hw=hw("t4x2"),
                        log=lambda _l: None, progress=lambda *a: None, internal_key="k", main_port=1)
    args = server_args(s, tmp_path / "m.gguf", 9000, ctx)
    assert args[args.index("--lora") + 1] == "/tmp/adapter.gguf"
    assert args[args.index("--lora-scale") + 1] == "0.5"


def test_stem_name_and_token_score():
    from kaggleui.train.manager import _token_score, stem_name

    assert stem_name("unsloth/Qwen2.5-7B-Instruct-GGUF") == "Qwen2.5-7B-Instruct"
    assert stem_name("/kaggle/input/Qwen2.5-7B-Instruct-Q4_K_M.gguf") == "Qwen2.5-7B-Instruct"
    assert stem_name("prism-ml/Ternary-Bonsai-2.5-27B-GGUF") == "Ternary-Bonsai-2.5-27B"
    assert _token_score("Qwen2.5-7B-Instruct", "Qwen2.5-7B-Instruct") == 1.0
    assert _token_score("Qwen2.5-7B-Instruct", "Llama-3.1-8B") < 0.5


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

"""llama.cpp engine: flag mapping, GGUF file picking and runtime flavours."""

from __future__ import annotations

import pytest

from kaggleui.engines.context import DeployError, EngineContext
from kaggleui.engines.llamacpp import _pick_gguf, flavor_of, server_args
from kaggleui.schemas import DeploymentSpec


def _ctx(paths, hw, gpus=(0, 1)) -> EngineContext:
    return EngineContext(paths=paths, dep_id="t", served_name="m", gpus=list(gpus), hw=hw,
                         log=lambda _line: None, progress=lambda *_args: None, internal_key="k", main_port=1)


def _spec(options: dict | None = None) -> DeploymentSpec:
    return DeploymentSpec(modality="text", model={"source": "hf", "id": "org/model-GGUF",
                                                  "variant": "Q4_K_M", "engine": "llama_cpp"},
                          options=options or {})


def test_flavor_of():
    assert flavor_of("llama_cpp") == "upstream"
    assert flavor_of("llama_cpp_prism") == "prism"


def test_defaults_use_every_gpu_layer(paths, hw, tmp_path):
    args = server_args(_spec(), tmp_path / "m.gguf", 9000, _ctx(paths, hw))
    assert ["--n-gpu-layers", "999"] == args[args.index("--n-gpu-layers"):args.index("--n-gpu-layers") + 2]
    assert ["--ctx-size", "8192"] == args[args.index("--ctx-size"):args.index("--ctx-size") + 2]
    assert ["--parallel", "1"] == args[args.index("--parallel"):args.index("--parallel") + 2]
    assert "--jinja" in args
    assert "--cache-type-k" not in args


def test_cpu_only_puts_no_layers_on_gpu(paths, hw, tmp_path):
    args = server_args(_spec(), tmp_path / "m.gguf", 9000, _ctx(paths, hw, gpus=()))
    assert args[args.index("--n-gpu-layers") + 1] == "0"


def test_kv_quantization_enables_flash_attention(paths, hw, tmp_path):
    args = server_args(_spec({"kv_cache_type": "q8_0"}), tmp_path / "m.gguf", 9000, _ctx(paths, hw))
    assert ["--cache-type-k", "q8_0", "--cache-type-v", "q8_0"] == args[args.index("--cache-type-k"):args.index("--cache-type-k") + 4]
    assert ["--flash-attn", "on"] == args[args.index("--flash-attn"):args.index("--flash-attn") + 2]


def test_lm_studio_style_options(paths, hw, tmp_path):
    args = server_args(_spec({
        "ctx": 131072, "parallel": 4, "seed": 42, "n_gpu_layers": 40, "n_cpu_moe": 20,
        "batch_size": 4096, "ubatch_size": 1024, "threads": 8, "tensor_split": "1,3",
        "mlock": True, "no_mmap": True, "flash_attn": "off",
    }), tmp_path / "m.gguf", 9000, _ctx(paths, hw))
    pairs = {"--ctx-size": "131072", "--parallel": "4", "--seed": "42", "--n-gpu-layers": "40",
             "--n-cpu-moe": "20", "--batch-size": "4096", "--ubatch-size": "1024",
             "--threads": "8", "--tensor-split": "1,3", "--flash-attn": "off"}
    for flag, value in pairs.items():
        assert args[args.index(flag) + 1] == value, flag
    assert "--mlock" in args and "--no-mmap" in args


def test_unknown_kv_cache_type_is_rejected(paths, hw, tmp_path):
    with pytest.raises(DeployError, match="Unknown kv_cache_type"):
        server_args(_spec({"kv_cache_type": "q3_0"}), tmp_path / "m.gguf", 9000, _ctx(paths, hw))


def test_advanced_llama_options(paths, hw, tmp_path):
    args = server_args(_spec({
        "kv_cache_type_k": "q8_0", "kv_cache_type_v": "q4_0",
        "rope_freq_base": 10000, "rope_freq_scale": 0.5, "cache_reuse": 256, "defrag_thold": 0.1,
        "keep": 4, "poll": 10, "prio": 5, "numa": "distribute", "split_mode": "row", "main_gpu": 1,
        "repeat_penalty": 1.05, "temperature": 0.7, "top_k": 20, "top_p": 0.9, "min_p": 0.02,
        "no_kv_offload": True, "no_context_shift": True, "cont_batching": False,
        "warmup": False, "metrics": True,
    }), tmp_path / "m.gguf", 9000, _ctx(paths, hw))
    pairs = {"--cache-type-k": "q8_0", "--cache-type-v": "q4_0", "--rope-freq-base": "10000.0",
             "--rope-freq-scale": "0.5", "--cache-reuse": "256", "--defrag-thold": "0.1",
             "--keep": "4", "--poll": "10", "--prio": "5", "--numa": "distribute",
             "--split-mode": "row", "--main-gpu": "1", "--repeat-penalty": "1.05",
             "--temp": "0.7", "--top-k": "20", "--top-p": "0.9", "--min-p": "0.02"}
    for flag, value in pairs.items():
        assert args[args.index(flag) + 1] == value, flag
    for flag in ("--no-kv-offload", "--no-context-shift", "--no-cont-batching", "--no-warmup", "--metrics"):
        assert flag in args


def test_pick_gguf_skips_projector_and_later_shards(tmp_path):
    (tmp_path / "mmproj-model-f16.gguf").write_bytes(b"")
    (tmp_path / "model-Q4_K_M-00002-of-00002.gguf").write_bytes(b"")
    first = tmp_path / "model-Q4_K_M-00001-of-00002.gguf"
    first.write_bytes(b"")
    assert _pick_gguf(tmp_path) == first


def test_pick_gguf_empty_dir(tmp_path):
    with pytest.raises(DeployError, match="gguf"):
        _pick_gguf(tmp_path)


def test_gguf_block_count_parses_header(tmp_path):
    import struct

    from kaggleui.engines.llamacpp import gguf_block_count

    def s(x):
        b = x.encode()
        return struct.pack("<Q", len(b)) + b

    def kv(key, vtype, payload):
        return s(key) + struct.pack("<I", vtype) + payload

    data = b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", 0) + struct.pack("<Q", 3)
    data += kv("general.architecture", 8, s("qwen3"))
    data += kv("qwen3.rope.dimension_sections", 9,
               struct.pack("<I", 5) + struct.pack("<Q", 4) + struct.pack("<4i", 11, 11, 10, 0))
    data += kv("qwen3.block_count", 4, struct.pack("<I", 36))
    f = tmp_path / "m.gguf"
    f.write_bytes(data)
    assert gguf_block_count(f) == 36
    assert gguf_block_count(tmp_path / "missing.gguf") is None


def test_small_vram_caps_gpu_layers(paths, hw, tmp_path):
    ctx = _ctx(paths, hw("p100"), gpus=(0,))  # single 16 GB GPU
    args = server_args(_spec(), tmp_path / "m.gguf", 9000, ctx,
                       weights_bytes=20_000_000_000, block_count=36)
    ngl = int(args[args.index("--n-gpu-layers") + 1])
    assert 20 <= ngl <= 30 and ngl < 36
    # Without size info the previous behaviour (all layers) is unchanged.
    args = server_args(_spec(), tmp_path / "m.gguf", 9000, ctx)
    assert args[args.index("--n-gpu-layers") + 1] == "999"


def test_single_model_mode_predicate():
    from types import SimpleNamespace

    from kaggleui.deploy.manager import single_model_mode

    assert single_model_mode(SimpleNamespace(gpus=[SimpleNamespace(vram_total=8_000_000_000)]))
    assert not single_model_mode(SimpleNamespace(gpus=[SimpleNamespace(vram_total=16_000_000_000)]))
    assert not single_model_mode(SimpleNamespace(gpus=[]))


def test_pick_mmproj_prefers_f16_projector(tmp_path):
    from kaggleui.engines.llamacpp import _pick_mmproj

    (tmp_path / "mmproj-model-Q8_0.gguf").write_bytes(b"")
    f16 = tmp_path / "mmproj-model-f16.gguf"
    f16.write_bytes(b"")
    model = tmp_path / "model-Q4_K_M.gguf"
    model.write_bytes(b"")
    assert _pick_mmproj(tmp_path) == f16
    assert _pick_mmproj(model) == f16
    assert _pick_mmproj(tmp_path / "nope") is None


def test_mmproj_and_vision_token_flags(paths, hw, tmp_path):
    args = server_args(_spec({"image_min_tokens": 128, "image_max_tokens": 1024}),
                       tmp_path / "m.gguf", 9000, _ctx(paths, hw), mmproj=tmp_path / "mmproj-f16.gguf")
    assert args[args.index("--mmproj") + 1].endswith("mmproj-f16.gguf")
    assert args[args.index("--image-min-tokens") + 1] == "128"
    assert args[args.index("--image-max-tokens") + 1] == "1024"
    assert args[args.index("--alias") + 1] == "m"


def test_disable_mmproj_skips_vision_projector(paths, hw, tmp_path):
    args = server_args(_spec({"disable_mmproj": True}), tmp_path / "m.gguf", 9000, _ctx(paths, hw),
                       mmproj=tmp_path / "mmproj-f16.gguf")
    assert "--mmproj" not in args

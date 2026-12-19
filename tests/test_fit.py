from dataclasses import replace

from kaggleui.catalog.fit import (
    Candidate,
    Fit,
    assess,
    gguf_size,
    kv_cache_factor,
    pick_quant,
    rank,
    runtime_vram,
    weights_from_safetensors,
)
from kaggleui.util import GB


def text(size_gb: float, params_b: float, engine: str = "ollama", **kw) -> Candidate:
    return Candidate(modality="text", engine=engine, weights_bytes=int(size_gb * GB), params=params_b * 1e9, **kw)


def test_small_llm_fits_one_t4(hw):
    f = assess(text(5.2, 8), hw("t4x2"))
    assert f.verdict == "good"
    assert f.placement == "single"


def test_27b_splits_across_both_t4s(hw):
    f = assess(text(17.7, 27), hw("t4x2"))
    assert f.verdict in ("good", "tight")
    assert f.placement == "split"
    assert any("Split across 2 GPUs" in r for r in f.reasons)


def test_27b_on_single_p100_spills_or_fails(hw):
    f = assess(text(17.7, 27), hw("p100"))
    assert f.placement != "split"
    assert f.verdict in ("tight", "worst")


def test_70b_is_worst(hw):
    f = assess(text(42, 70), hw("t4x2"))
    assert f.verdict == "worst"


def test_vllm_not_on_p100(hw):
    f = assess(text(5, 8, engine="vllm"), hw("p100"))
    assert f.verdict == "worst"
    assert "vllm" in f.reasons[0].lower()


def test_sglang_runs_and_splits_on_t4s(hw):
    f = assess(text(5.2, 8, engine="sglang"), hw("t4x2"))
    assert f.verdict in ("good", "best")
    assert f.placement == "single"
    f = assess(text(17.7, 27, engine="sglang"), hw("t4x2"))
    assert f.placement == "split"
    assert any("Split across 2 GPUs" in r for r in f.reasons)


def test_sglang_not_on_older_gpus_or_tpu(hw):
    f = assess(text(5, 8, engine="sglang"), hw("p100"))
    assert f.verdict == "worst"
    assert "sglang" in f.reasons[0].lower()
    f = assess(text(2, 1.5, engine="sglang"), hw("tpu"))
    assert f.verdict == "worst"
    assert "CUDA GPU" in f.reasons[0]


def test_tpu_needs_gpu_for_diffusers(hw):
    f = assess(Candidate(modality="image", engine="diffusers", weights_bytes=int(7 * GB)), hw("tpu"))
    assert f.verdict == "worst"
    assert "GPU" in f.reasons[0]


def test_cpu_can_run_small_ollama_slowly(hw):
    f = assess(text(0.5, 0.6), hw("cpu"))
    assert f.verdict == "tight"
    assert f.placement == "cpu"


def test_flux_needs_4bit_and_offload(hw):
    c = Candidate(modality="image", engine="diffusers", weights_bytes=int(33.7 * GB),
                  largest_component_bytes=int(23.8 * GB))
    f = assess(c, hw("t4x2"))
    assert f.verdict == "tight"
    assert f.suggest == {"offload": "model", "quantize": "nf4"}


def test_sd35_uses_offload(hw):
    c = Candidate(modality="image", engine="diffusers", weights_bytes=int(16.3 * GB),
                  largest_component_bytes=int(9.8 * GB))
    f = assess(c, hw("t4x2"))
    assert f.verdict == "good"  # model offload is the normal way to run it on a T4
    assert f.suggest == {"offload": "model"}
    assert f.placement == "offload"


WAN_13B = {"text_encoder": int(11.4 * GB), "transformer": int(2.8 * GB), "vae": int(0.5 * GB)}


def wan(**kw):
    return Candidate(modality="video", engine="diffusers_video", weights_bytes=sum(WAN_13B.values()),
                     largest_component_bytes=WAN_13B["text_encoder"], components=WAN_13B, **kw)


def test_video_auto_picks_model_offload_by_component(hw):
    f = assess(wan(), hw("t4x2"))
    assert f.verdict == "good" and f.suggest == {"offload": "model"}
    assert f.vram_needed < 13 * GB  # peak is the text encoder alone, not the whole pipeline


def test_chosen_memory_mode_is_assessed_as_chosen(hw):
    all_gpu = assess(wan(offload="none"), hw("t4x2"))
    assert all_gpu.verdict == "worst" and "all on GPU" in all_gpu.reasons[0]
    sequential = assess(wan(offload="sequential"), hw("t4x2"))
    assert sequential.verdict == "tight" and sequential.vram_needed < 5 * GB and sequential.suggest == {}
    nf4 = assess(wan(offload="model", quantize="nf4"), hw("t4x2"))
    assert nf4.vram_needed < assess(wan(offload="model"), hw("t4x2")).vram_needed


def test_14b_video_needs_4bit(hw):
    comps = {"text_encoder": int(11.4 * GB), "transformer": int(28.6 * GB), "vae": int(0.5 * GB)}
    c = Candidate(modality="video", engine="diffusers_video", weights_bytes=sum(comps.values()), components=comps)
    f = assess(c, hw("t4x2"))
    assert f.suggest == {"offload": "model", "quantize": "nf4"}


def test_non_split_engine_reports_single_gpu_limit(hw):
    c = Candidate(modality="world", engine="world_recipe", weights_bytes=int(21 * GB), min_vram=int(22 * GB))
    f = assess(c, hw("t4x2"))
    assert f.verdict == "worst"
    assert "one GPU" in f.reasons[0]


def test_disk_check(hw):
    f = assess(text(80, 120), hw("t4x2"))
    assert f.verdict == "worst"
    assert "disk" in f.reasons[0].lower()


def test_no_engine_is_worst(hw):
    f = assess(Candidate(modality="tts", engine=None, weights_bytes=GB), hw("t4x2"))
    assert f.verdict == "worst"


def test_gated_warning_without_token(hw, monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    f = assess(text(5, 8, gated=True), hw("t4x2"))
    assert any("Hugging Face token" in w for w in f.warnings)


def test_rank_promotes_top_three_and_skips_unproven():
    fits = [Fit("good", 1, 10, "single", score=s) for s in (0.9, 0.8, 0.7, 0.6)]
    fits.append(Fit("good", 1, 10, "single", score=0.99, unproven=True))
    rank(fits)
    assert [f.verdict for f in fits] == ["best", "best", "best", "good", "good"]


def test_pick_quant_prefers_largest_comfortable(hw):
    q, f = pick_quant(8e9, None, text(0, 8), hw("t4x2"))
    assert q == "Q8_0"
    q, f = pick_quant(32e9, None, text(0, 32), hw("t4x2"))
    assert q in ("Q5_K_M", "Q4_K_M", "Q6_K")


def test_size_helpers():
    assert 4.7e9 < gguf_size(8e9, "Q4_K_M") < 5.3e9
    assert weights_from_safetensors({"BF16": 1_000}) == 2_000
    assert weights_from_safetensors({"F32": 1_000}) == 2_000  # loaded as fp16
    assert weights_from_safetensors({"I8": 1_000, "F16": 10}) == 1_020


def test_kv_cache_quantization_lowers_vram():
    c = text(5.2, 8, engine="llama_cpp", ctx=32768)
    full = runtime_vram(c)
    q8 = runtime_vram(replace(c, kv_cache_factor=kv_cache_factor({"kv_cache_type": "q8_0"})))
    q4 = runtime_vram(replace(c, kv_cache_factor=kv_cache_factor({"kv_cache_type": "q4_0"})))
    assert q4 < q8 < full


def test_kv_cache_factor_reads_k_and_v_overrides():
    assert kv_cache_factor(None) == 1.0
    assert kv_cache_factor({"kv_cache_type": "q8_0"}) == 0.53
    assert kv_cache_factor({"kv_cache_type": "q8_0", "kv_cache_type_v": "q4_0"}) == (0.53 + 0.28) / 2


def test_too_big_text_model_suggests_smaller_context(hw):
    # Weights fit the TPU slice's HBM, but a 1M-token KV cache does not.
    f = assess(text(17.7, 27, engine="vllm", ctx=1_000_000), hw("tpu"))
    assert f.verdict == "worst"
    assert 512 <= f.suggest.get("ctx", 0) < 1_000_000

    fits = assess(text(5.2, 8, engine="vllm", ctx=8192), hw("t4x2"))
    assert fits.verdict == "good"
    assert "ctx" not in fits.suggest


def test_is_prism_quant():
    from kaggleui.catalog.hf import is_prism_quant

    assert is_prism_quant("Ternary-Bonsai-2.5-27B-PTQ1_0")
    assert is_prism_quant("model-PQ2_0.gguf")
    assert not is_prism_quant("Q4_K_M")
    assert not is_prism_quant(None)

"""Universal low-bit backend gates: numerical, gradient, inference, dispatch and exporters."""

from __future__ import annotations

import struct

import numpy as np
import pytest

from kaggleui.lowbit import (
    FORMATS,
    UnsupportedFormat,
    decode_tensor,
    encode_tensor,
    format_status,
    inspect_gguf,
    quantize,
    read_gguf,
    resolve_runtime,
    select_training_base,
)
from kaggleui.lowbit.exporters import export_adapter, export_quantized
from kaggleui.lowbit.train import LowBitCompensationModel, verify_format


@pytest.mark.parametrize("fmt", sorted(k for k, v in FORMATS.items() if v.verified))
def test_verified_formats_pass_numerical_gradient_inference_gates(fmt):
    report = verify_format(fmt)
    assert report["passed"], report
    assert report["numerical"] and report["gradient"] and report["inference"]


@pytest.mark.parametrize("fmt", ["F32", "F16", "BF16", "Q8_0", "Q4_0", "Q4_1", "UB1", "T2"])
def test_packed_roundtrip_and_symbol_sets(fmt):
    rng = np.random.default_rng(7)
    w = rng.normal(0, 0.4, (8, 32)).astype(np.float32)
    raw = encode_tensor(w, fmt)
    back = decode_tensor(raw, w.shape, fmt)
    assert back.shape == w.shape and np.isfinite(back).all()
    codes, scale = quantize(w, fmt)
    if fmt == "UB1":
        assert set(np.unique(codes)).issubset({0, 1})
        _, s = FORMATS[fmt].unpack(raw, w.shape)
        assert np.allclose(np.abs(back), np.repeat(s, w.shape[-1]).reshape(w.shape))
    if fmt == "T2":
        assert set(np.unique(codes)).issubset({0, 1, 2})
        _, s = FORMATS[fmt].unpack(raw, w.shape)
        ratio = back / np.repeat(s, w.shape[-1]).reshape(w.shape)
        assert (np.isclose(ratio, 0.0, atol=1e-5) | np.isclose(np.abs(ratio), 1.0, atol=1e-5)).all()


def test_ste_forward_backward_base_frozen_and_lowbit_residual_step():
    w = np.array([[0.4, -0.3], [0.1, 0.2], [-0.5, 0.6]], dtype=np.float32)
    codes, scale = quantize(w, "T2")
    base_before = decode_tensor(encode_tensor(w, "T2"), w.shape, "T2")
    model = LowBitCompensationModel(codes, scale, "T2", rank=2, optimize_lowbit_residual=True)
    x = np.array([[1.0, 0.5], [0.2, -0.8]], dtype=np.float32)
    out = model.forward(x)
    grads = model.backward(np.ones_like(out))
    model.step(grads, lr=0.1)
    assert np.allclose(model.base, base_before)  # base never changes
    assert model.residual_codes is not None and model.residual_scale is not None
    assert np.isfinite(model.forward(x)).all()


def test_independent_adapter_and_quantized_exporters(tmp_path):
    w = np.random.default_rng(3).normal(0, 0.5, (8, 16)).astype(np.float32)
    codes, scale = quantize(w, "Q8_0")
    model = LowBitCompensationModel(codes, scale, "Q8_0", rank=2)
    am = export_adapter(model, tmp_path / "adapter")
    qm = export_quantized(model, tmp_path / "quantized")
    assert am["contains_base_weights"] is False
    assert (tmp_path / "adapter" / "adapter.npz").exists()
    assert not (tmp_path / "adapter" / "weights.bin").exists()
    assert (tmp_path / "quantized" / "weights.bin").exists()
    assert not (tmp_path / "quantized" / "adapter.npz").exists()
    assert qm["format"] == "Q8_0"


def _build_synthetic_gguf(path, arch="qwen35", tensor_types=(0, 1), type_names=("token_embd.weight", "blk.0.attn_q.weight")):
    """Minimal GGUF v3 file with no publisher hints, parametrised by GGML tensor type ids."""
    def s(text):
        b = text.encode()
        return struct.pack("<Q", len(b)) + b

    def kv(key, vtype, payload):
        return s(key) + struct.pack("<I", vtype) + payload

    head = b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", len(tensor_types)) + struct.pack("<Q", 6)
    head += kv("general.architecture", 8, s(arch))
    head += kv("general.file_type", 4, struct.pack("<I", 143))
    head += kv(f"{arch}.block_count", 4, struct.pack("<I", 64))
    # Metadata arrays (int array + string array) like real GGUF files carry.
    head += kv(f"{arch}.rope.dimension_sections", 9,
               struct.pack("<I", 5) + struct.pack("<Q", 4) + struct.pack("<4i", 11, 11, 10, 0))
    head += kv("tokenizer.ggml.tokens", 9,
               struct.pack("<I", 8) + struct.pack("<Q", 2) + s("hello") + s("world"))
    head += kv("tokenizer.ggml.merges", 9, struct.pack("<I", 8) + struct.pack("<Q", 0))
    for name, tid in zip(type_names, tensor_types):
        head += s(name) + struct.pack("<I", 2) + struct.pack("<QQ", 4, 8) + struct.pack("<I", tid) + struct.pack("<Q", 0)
    pad = (32 - len(head) % 32) % 32
    path.write_bytes(head + b"\0" * pad + b"\x00" * 4096)


def test_gguf_inspection_is_publisher_agnostic_and_refuses_unverified(tmp_path):
    unknown = tmp_path / "some-custom-model.gguf"
    _build_synthetic_gguf(unknown, tensor_types=(250, 1))  # unknown custom type id, no publisher name
    info = inspect_gguf(unknown)
    assert info["architecture"] == "qwen35"
    assert info["tensor_layout"]["compatible"] is True
    assert info["trainable"] is False
    assert "CUSTOM:250" in info["reason"]
    assert format_status()["universal_compatibility"] is False

    verified = tmp_path / "another-model.gguf"
    _build_synthetic_gguf(verified, tensor_types=(8, 1))  # type 8 = Q8_0, type 1 = F16
    ok = inspect_gguf(verified)
    assert ok["trainable"] is True and ok["formats"] == ["F16", "Q8_0"]
    assert select_training_base(read_gguf(verified))["supported"] is True


def test_gguf_metadata_arrays_parse(tmp_path):
    path = tmp_path / "arrays.gguf"
    _build_synthetic_gguf(path, tensor_types=(6, 1))
    header = read_gguf(path)
    assert header.metadata["qwen35.rope.dimension_sections"] == [11, 11, 10, 0]
    assert header.metadata["tokenizer.ggml.tokens"] == ["hello", "world"]
    assert header.metadata["tokenizer.ggml.merges"] == []
    # GGUF stores tensor dims as uint64 — shapes must survive parsing.
    assert header.tensors[0].shape == (4, 8) and header.tensors[0].n_elements == 32


def test_custom_ggml_type_is_detected_and_refused(tmp_path):
    path = tmp_path / "custom99.gguf"
    _build_synthetic_gguf(path, tensor_types=(99, 1))  # unknown custom type id
    info = inspect_gguf(path)
    assert info["trainable"] is False
    assert "CUSTOM:99" in info["reason"]
    assert info["quant_types"] == {"CUSTOM:99": 1, "F16": 1}


def test_q1_0_g128_layout_matches_real_bonsai_blocks(tmp_path):
    """Observed layout from prism-ml/Bonsai-27B Q1_0_g128 (ggml type 41):
    fp16 scale + 16 bytes of LSB-first sign bits for 128 weights."""
    import struct

    from kaggleui.lowbit.codecs import decode_tensor

    # First real block bytes from Bonsai-27B-Q1_0.gguf: scale 0.011536, bits [135,152,131,119,...]
    first = struct.pack("<e", np.float16(0.011536)) + bytes([135, 152, 131, 119] + [0] * 12)
    vals = decode_tensor(first, (128,), 41)
    assert vals.shape == (128,)
    assert np.allclose(np.abs(vals), float(np.float16(0.011536)))
    # Byte 135 = 0b10000111 -> bit0=1(+), bit1=1(+), bit2=1(+), bit3=0(-), bit7=1(+)
    assert np.sign(vals[:4]).tolist() == [1.0, 1.0, 1.0, -1.0]

    # Type 41 is recognised as Q1_0 and accepted for training (no F16/expansion).
    path = tmp_path / "bonsai-like.gguf"
    _build_synthetic_gguf(path, tensor_types=(41, 1), type_names=("output.weight", "output_norm.weight"))
    info = inspect_gguf(path)
    assert info["trainable"] is True
    assert "Q1_0" in info["formats"]
    assert resolve_runtime(41, available=("llama_cpp", "llama_cpp_prism")) == "llama_cpp_prism"
    assert resolve_runtime(41, available=("llama_cpp",)) is None


def test_q1_0_roundtrip_encoder():
    from kaggleui.lowbit.codecs import decode_tensor, encode_tensor

    rng = np.random.default_rng(11)
    w = rng.normal(0, 0.5, (4, 128)).astype(np.float32)
    raw = encode_tensor(w, "Q1_0")
    assert len(raw) == 4 * 18  # 1.125 bits/weight
    back = decode_tensor(raw, w.shape, "Q1_0")
    mean_scale = np.mean(np.abs(w), axis=1)
    assert back.shape == w.shape
    assert np.allclose(np.abs(back), np.repeat(np.float16(mean_scale).astype(np.float32), 128).reshape(w.shape), atol=1e-2)


def test_runtime_dispatch_uses_capability_not_publisher():
    from kaggleui.lowbit.router import RUNTIME_CAPABILITIES

    assert "ternary_kernels" in RUNTIME_CAPABILITIES["llama_cpp_prism"]
    assert resolve_runtime("T2", available=("llama_cpp", "llama_cpp_prism")) == "llama_cpp"
    # Unverified formats are refused even when a runtime advertises their kernels.
    assert resolve_runtime("PQ2_0", available=("llama_cpp",)) is None
    assert resolve_runtime("PQ2_0", available=("llama_cpp", "llama_cpp_prism")) is None
    assert resolve_runtime("PTQ1_0", available=("llama_cpp", "llama_cpp_prism")) == "llama_cpp_prism"
    assert resolve_runtime("CUSTOM:250") is None
    assert resolve_runtime(143, available=("llama_cpp_prism",)) == "llama_cpp_prism"
    with pytest.raises(UnsupportedFormat):
        encode_tensor(np.ones((4, 4), dtype=np.float32), "CUSTOM:143")

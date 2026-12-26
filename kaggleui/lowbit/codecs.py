"""Format-specific packed-weight codecs and quantization-aware (STE) operations.

A format is *verified* only when it has a deterministic decoder and encoder that pass
the numerical, gradient and inference gates in ``tests/test_lowbit.py``. Everything
else is declared ``verified=False`` and refused by dispatch — no silent FP expansion
or re-quantization, and no publisher-name heuristics.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

NON_UNIFORM_NOTE = (
    "Non-uniform / custom packed layout (e.g. k-quants, importance-matrix or ternary "
    "sign/Hadamard formats). No verified format-agnostic CPU decoder/encoder yet; "
    "register a codec with numerical+gradient+inference tests to enable it."
)


@dataclass(frozen=True)
class QuantFormat:
    name: str
    bits: float
    verified: bool
    required_runtime: str = "llama_cpp"  # capability, not publisher
    note: str = ""
    quantize: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]] | None = None
    dequantize: Callable[[np.ndarray, np.ndarray, tuple[int, ...]], np.ndarray] | None = None
    pack: Callable[[np.ndarray, np.ndarray], bytes] | None = None
    unpack: Callable[[bytes, tuple[int, ...]], tuple[np.ndarray, np.ndarray]] | None = None
    aliases: tuple[str, ...] = field(default_factory=tuple)


def _f16(x: np.ndarray) -> bytes:
    return np.asarray(x, dtype=np.float16).tobytes()


def _from_f16(raw: bytes, count: int) -> np.ndarray:
    return np.frombuffer(raw, dtype=np.float16, count=count).astype(np.float32)


def _q8_0_quantize(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    flat = np.asarray(x, dtype=np.float32).reshape(-1)
    n = len(flat) // 32 * 32
    blocks = flat[:n].reshape(-1, 32)
    scale = np.maximum(np.max(np.abs(blocks), axis=1) / 127.0, 1e-12)
    codes = np.clip(np.rint(blocks / scale[:, None]), -127, 127).astype(np.int8)
    rem = flat[n:]
    if len(rem):
        s = max(float(np.max(np.abs(rem))) / 127.0, 1e-12)
        codes = np.concatenate([codes.ravel(), np.clip(np.rint(rem / s), -127, 127).astype(np.int8)])
        scale = np.concatenate([scale, np.array([s], dtype=np.float32)])
    return codes, scale.astype(np.float32)


def _q8_0_dequantize(codes: np.ndarray, scale: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    c = np.asarray(codes, dtype=np.float32).reshape(-1)
    s = np.repeat(np.asarray(scale, dtype=np.float32), 32)[:len(c)]
    return (c * s).reshape(shape)


def _q8_0_pack(codes: np.ndarray, scale: np.ndarray) -> bytes:
    c = np.asarray(codes, dtype=np.int8).reshape(-1)
    n = len(c) // 32
    out = bytearray()
    for i in range(n):
        out += _f16(np.float32(scale[i]))
        out += c[i * 32:(i + 1) * 32].tobytes()
    if len(c) > n * 32:
        s = float(scale[n]) if len(scale) > n else 1.0
        out += _f16(np.float32(s)) + c[n * 32:].astype(np.int8).tobytes()
    return bytes(out)


def _q8_0_unpack(raw: bytes, shape: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
    count = int(np.prod(shape))
    n = count // 32
    codes, scales = [], []
    off = 0
    for _ in range(n):
        scales.append(float(_from_f16(raw[off:off + 2], 1)[0]))
        codes.append(np.frombuffer(raw[off + 2:off + 34], dtype=np.int8).copy())
        off += 34
    if count > n * 32:
        scales.append(float(_from_f16(raw[off:off + 2], 1)[0]))
        codes.append(np.frombuffer(raw[off + 2:], dtype=np.int8).copy())
    return np.concatenate(codes), np.array(scales, dtype=np.float32)


def _q4_0_quantize(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    flat = np.asarray(x, dtype=np.float32).reshape(-1)
    n = len(flat) // 32 * 32
    blocks = flat[:n].reshape(-1, 32)
    scale = np.maximum(np.max(np.abs(blocks), axis=1) / 8.0, 1e-12)
    codes = np.clip(np.rint(blocks / scale[:, None]) + 8, 0, 15).astype(np.int8) - 8
    rem = flat[n:]
    if len(rem):
        s = max(float(np.max(np.abs(rem))) / 8.0, 1e-12)
        codes = np.concatenate([codes.ravel(), np.clip(np.rint(rem / s) + 8, 0, 15).astype(np.int8) - 8])
        scale = np.concatenate([scale, np.array([s], dtype=np.float32)])
    return codes, scale.astype(np.float32)


def _q4_0_dequantize(codes: np.ndarray, scale: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    c = np.asarray(codes, dtype=np.float32).reshape(-1)
    s = np.repeat(np.asarray(scale, dtype=np.float32), 32)[:len(c)]
    return (c * s).reshape(shape)


def _nibbles(codes: np.ndarray) -> bytes:
    c = np.asarray(codes, dtype=np.int8).reshape(-1)
    out = bytearray()
    for i in range(0, len(c), 2):
        lo = int(c[i]) & 15
        hi = (int(c[i + 1]) & 15) if i + 1 < len(c) else 0
        out.append(lo | (hi << 4))
    return bytes(out)


def _from_nibbles(raw: bytes, count: int, signed: bool) -> np.ndarray:
    out = np.empty(count, dtype=np.int8)
    for i in range(count):
        byte = raw[i // 2]
        v = (byte & 15) if i % 2 == 0 else ((byte >> 4) & 15)
        out[i] = v - 8 if signed else v
    return out


def _q4_0_pack(codes: np.ndarray, scale: np.ndarray) -> bytes:
    c = np.asarray(codes, dtype=np.int8).reshape(-1)
    n = len(c) // 32
    out = bytearray()
    for i in range(n):
        out += _f16(np.float32(scale[i]))
        out += _nibbles(c[i * 32:(i + 1) * 32] + 8)
    if len(c) > n * 32:
        out += _f16(np.float32(scale[n] if len(scale) > n else 1.0))
        out += _nibbles(c[n * 32:] + 8)
    return bytes(out)


def _q4_0_unpack(raw: bytes, shape: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
    count = int(np.prod(shape))
    n = count // 32
    codes, scales = [], []
    off = 0
    for _ in range(n):
        scales.append(float(_from_f16(raw[off:off + 2], 1)[0]))
        codes.append(_from_nibbles(raw[off + 2:off + 18], 32, signed=True))
        off += 18
    if count > n * 32:
        scales.append(float(_from_f16(raw[off:off + 2], 1)[0]))
        codes.append(_from_nibbles(raw[off + 2:], count - n * 32, signed=True))
    return np.concatenate(codes), np.array(scales, dtype=np.float32)


def _q4_1_quantize(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # scales carry (d, m) interleaved so the generic codec contract stays uniform
    flat = np.asarray(x, dtype=np.float32).reshape(-1)
    n = len(flat) // 32 * 32
    blocks = flat[:n].reshape(-1, 32)
    lo = np.min(blocks, axis=1)
    d = np.maximum((np.max(blocks, axis=1) - lo) / 15.0, 1e-12)
    codes = np.clip(np.rint((blocks - lo[:, None]) / d[:, None]), 0, 15).astype(np.int8)
    params = np.stack([d, lo], axis=1).reshape(-1)
    rem = flat[n:]
    if len(rem):
        m = float(np.min(rem))
        d0 = max((float(np.max(rem)) - m) / 15.0, 1e-12)
        codes = np.concatenate([codes.ravel(), np.clip(np.rint((rem - m) / d0), 0, 15).astype(np.int8)])
        params = np.concatenate([params, np.array([d0, m], dtype=np.float32)])
    return codes, params.astype(np.float32)


def _q4_1_dequantize(codes: np.ndarray, params: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    c = np.asarray(codes, dtype=np.float32).reshape(-1)
    p = np.asarray(params, dtype=np.float32).reshape(-1, 2)
    d = np.repeat(p[:, 0], 32)[:len(c)]
    m = np.repeat(p[:, 1], 32)[:len(c)]
    return (c * d + m).reshape(shape)


def _q4_1_pack(codes: np.ndarray, params: np.ndarray) -> bytes:
    c = np.asarray(codes, dtype=np.int8).reshape(-1)
    p = np.asarray(params, dtype=np.float32).reshape(-1, 2)
    n = len(c) // 32
    out = bytearray()
    for i in range(n):
        out += _f16(p[i, 0]) + _f16(p[i, 1]) + _nibbles(c[i * 32:(i + 1) * 32])
    if len(c) > n * 32:
        out += _f16(p[n, 0]) + _f16(p[n, 1]) + _nibbles(c[n * 32:])
    return bytes(out)


def _q4_1_unpack(raw: bytes, shape: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
    count = int(np.prod(shape))
    n = count // 32
    codes, params = [], []
    off = 0
    for _ in range(n):
        d = float(_from_f16(raw[off:off + 2], 1)[0])
        m = float(_from_f16(raw[off + 2:off + 4], 1)[0])
        params += [d, m]
        codes.append(_from_nibbles(raw[off + 4:off + 20], 32, signed=False))
        off += 20
    if count > n * 32:
        d = float(_from_f16(raw[off:off + 2], 1)[0])
        m = float(_from_f16(raw[off + 2:off + 4], 1)[0])
        params += [d, m]
        codes.append(_from_nibbles(raw[off + 4:], count - n * 32, signed=False))
    return np.concatenate(codes), np.array(params, dtype=np.float32)


def _subbit_codec(bits: int, symbols: tuple[int, ...]):
    """Row-scaled packed sub-bit codec with explicit discrete symbol levels.

    UB1: bits=1, symbols=(-1, +1)
    T2:  bits=2, symbols=(-1, 0, +1)
    """
    levels = 1 << bits
    sym = np.asarray(symbols, dtype=np.float32)
    max_symbol = float(np.max(np.abs(sym)))

    def quantize(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        arr = np.asarray(x, dtype=np.float32)
        rows = arr.reshape(-1, arr.shape[-1])
        scale = np.maximum(np.max(np.abs(rows), axis=1) / max_symbol, 1e-12)
        codes = np.argmin(np.abs(rows[:, :, None] / scale[:, None, None] - sym[None, None, :]), axis=2)
        return codes.astype(np.int8).reshape(arr.shape), scale.astype(np.float32)

    def dequantize(codes: np.ndarray, scale: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
        c = np.asarray(codes, dtype=np.int64).reshape(-1, shape[-1])
        s = np.asarray(scale, dtype=np.float32).reshape(-1, 1)
        return (sym[c] * s).reshape(shape)

    def pack(codes: np.ndarray, scale: np.ndarray) -> bytes:
        c = np.asarray(codes, dtype=np.int8).reshape(-1, codes.shape[-1])
        s = np.asarray(scale, dtype=np.float32).reshape(-1)
        out = bytearray()
        for row, sc in zip(c, s):
            out += np.float32(sc).tobytes()
            acc, filled = 0, 0
            for code in row:
                acc |= int(code) << filled
                filled += bits
                if filled >= 8:
                    out.append(acc & 255)
                    acc >>= 8
                    filled -= 8
            if filled:
                out.append(acc & 255)
        return bytes(out)

    def unpack(raw: bytes, shape: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
        rows = int(np.prod(shape[:-1]))
        cols = shape[-1]
        row_bytes = 4 + (cols * bits + 7) // 8
        codes = np.empty((rows, cols), dtype=np.int8)
        scales = np.empty(rows, dtype=np.float32)
        mask = levels - 1
        for r in range(rows):
            chunk = raw[r * row_bytes:(r + 1) * row_bytes]
            scales[r] = np.frombuffer(chunk[:4], dtype=np.float32)[0]
            payload = chunk[4:]
            acc, filled, pos = 0, 0, 0
            for j in range(cols):
                while filled < bits:
                    acc |= payload[pos] << filled
                    pos += 1
                    filled += 8
                codes[r, j] = acc & mask
                acc >>= bits
                filled -= bits
        return codes.reshape(shape), scales
    return quantize, dequantize, pack, unpack


_UB1 = _subbit_codec(1, (-1, 1))
_T2 = _subbit_codec(2, (-1, 0, 1))


def _q1_g128_quantize(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """1-bit blocks of 128: sign bit + a shared fp16 scale (1.125 bits/weight)."""
    flat = np.asarray(x, dtype=np.float32).reshape(-1)
    n = (len(flat) + 127) // 128
    padded = np.zeros(n * 128, dtype=np.float32)
    padded[:len(flat)] = flat
    blocks = padded.reshape(n, 128)
    scale = np.maximum(np.max(np.abs(blocks), axis=1), 1e-12).astype(np.float32)
    codes = (blocks >= 0).astype(np.int8)
    return codes.reshape(x.shape), scale


def _q1_g128_dequantize(codes: np.ndarray, scale: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    flat = np.asarray(codes, dtype=np.float32).reshape(-1)
    n = len(scale)
    padded = np.zeros(n * 128, dtype=np.float32)
    padded[:len(flat)] = flat
    vals = (padded.reshape(n, 128) * 2.0 - 1.0) * np.asarray(scale, dtype=np.float32)[:, None]
    return vals.reshape(-1)[:int(np.prod(shape))].reshape(shape)


def _q1_g128_pack(codes: np.ndarray, scale: np.ndarray) -> bytes:
    flat = np.asarray(codes, dtype=np.int8).reshape(-1)
    n = len(scale)
    padded = np.zeros(n * 128, dtype=np.uint8)
    padded[:len(flat)] = np.asarray(flat, dtype=np.uint8) & 1
    blocks = padded.reshape(n, 128)
    out = bytearray()
    for i in range(n):
        out += np.float16(np.float32(scale[i])).tobytes()
        bits = blocks[i]
        for byte_i in range(16):
            b = 0
            for bit in range(8):
                b |= int(bits[byte_i * 8 + bit]) << bit
            out.append(b)
    return bytes(out)


def _q1_g128_unpack(raw: bytes, shape: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
    count = int(np.prod(shape))
    n = (count + 127) // 128
    codes = np.empty((n, 128), dtype=np.int8)
    scales = np.empty(n, dtype=np.float32)
    off = 0
    for i in range(n):
        scales[i] = float(np.frombuffer(raw[off:off + 2], dtype=np.float16)[0])
        payload = raw[off + 2:off + 18]
        for byte_i, byte in enumerate(payload):
            for bit in range(8):
                codes[i, byte_i * 8 + bit] = (byte >> bit) & 1
        off += 18
    return codes.reshape(-1)[:count].reshape(shape), scales


def _identity_quantize(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    arr = np.asarray(x, dtype=np.float32)
    return arr, np.ones(1, dtype=np.float32)


def _identity_dequantize(codes: np.ndarray, scale: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    return np.asarray(codes, dtype=np.float32).reshape(shape)


def _raw_pack(dtype):
    def pack(codes: np.ndarray, _scale: np.ndarray) -> bytes:
        return np.asarray(codes, dtype=dtype).tobytes()
    return pack


def _raw_unpack(dtype):
    def unpack(raw: bytes, shape: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
        return np.frombuffer(raw, dtype=dtype).reshape(shape).astype(np.float32).copy(), np.ones(1, dtype=np.float32)
    return unpack


def _bf16_to_f32(raw: bytes, count: int) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype=np.uint16, count=count).astype(np.uint32)
    return ((u16 << 16).view(np.uint32)).view(np.float32).copy()


def _f32_to_bf16(x: np.ndarray) -> bytes:
    u32 = np.asarray(x, dtype=np.float32).view(np.uint32)
    return ((u32 + 0x7FFF + ((u32 >> 16) & 1)) >> 16).astype(np.uint16).tobytes()


FORMATS: dict[str, QuantFormat] = {
    "F32": QuantFormat("F32", 32, True, required_runtime="uniform_quant", quantize=_identity_quantize,
                       dequantize=_identity_dequantize, pack=_raw_pack(np.float32),
                       unpack=_raw_unpack(np.float32)),
    "F16": QuantFormat("F16", 16, True, required_runtime="uniform_quant", quantize=_identity_quantize,
                       dequantize=_identity_dequantize, pack=_raw_pack(np.float16),
                       unpack=_raw_unpack(np.float16)),
    "BF16": QuantFormat("BF16", 16, True, required_runtime="uniform_quant", quantize=_identity_quantize,
                        dequantize=_identity_dequantize, pack=lambda codes, scale: _f32_to_bf16(codes),
                        unpack=lambda raw, shape: (_bf16_to_f32(raw, int(np.prod(shape))).reshape(shape),
                                                   np.ones(1, dtype=np.float32))),
    "Q8_0": QuantFormat("Q8_0", 8.5, True, required_runtime="uniform_quant", quantize=_q8_0_quantize, dequantize=_q8_0_dequantize,
                        pack=_q8_0_pack, unpack=_q8_0_unpack),
    "Q4_0": QuantFormat("Q4_0", 4.5, True, required_runtime="uniform_quant", quantize=_q4_0_quantize, dequantize=_q4_0_dequantize,
                        pack=_q4_0_pack, unpack=_q4_0_unpack),
    "Q4_1": QuantFormat("Q4_1", 5.0, True, required_runtime="uniform_quant", quantize=_q4_1_quantize, dequantize=_q4_1_dequantize,
                        pack=_q4_1_pack, unpack=_q4_1_unpack),
    "UB1": QuantFormat("UB1", 1.0, True, required_runtime="subbit_packed",
                       note="Row-scaled 1-bit binary {-1,+1} packed weights (KaggleUI universal format)",
                       quantize=_UB1[0], dequantize=_UB1[1], pack=_UB1[2], unpack=_UB1[3]),
    "T2": QuantFormat("T2", 2.0, True, required_runtime="subbit_packed",
                      note="Row-scaled 2-bit ternary {-1,0,+1} packed weights (KaggleUI universal format)",
                      quantize=_T2[0], dequantize=_T2[1], pack=_T2[2], unpack=_T2[3]),
    "Q1_0": QuantFormat("Q1_0", 1.125, True, required_runtime="q1_g128_kernels",
                        note="GGUF Q1_0_g128: 128-weight blocks of binary sign bits + fp16 scale (1.125 bpw)",
                        quantize=_q1_g128_quantize, dequantize=_q1_g128_dequantize,
                        pack=_q1_g128_pack, unpack=_q1_g128_unpack),
}

# Known formats without a tested universal decoder: they are detected by type name, never
# silently expanded, and only become `verified=True` after codec + numerical/gradient/inference tests.
for _unverified, _bits, _runtime in (
    ("Q5_0", 5.5, "uniform_quant"), ("Q5_1", 6.0, "uniform_quant"),
    ("Q2_K", 2.6, "uniform_quant"), ("Q3_K", 3.5, "uniform_quant"),
    ("Q4_K", 4.5, "uniform_quant"), ("Q5_K", 5.5, "uniform_quant"), ("Q6_K", 6.6, "uniform_quant"),
    ("IQ1_S", 1.6, "uniform_quant"), ("IQ1_M", 1.75, "uniform_quant"),
    ("IQ2_XXS", 2.1, "uniform_quant"), ("IQ2_XS", 2.3, "uniform_quant"), ("IQ2_S", 2.5, "uniform_quant"),
    ("IQ3_XXS", 3.1, "uniform_quant"), ("IQ3_S", 3.2, "uniform_quant"), ("IQ4_NL", 4.5, "uniform_quant"),
    ("IQ4_XS", 4.25, "uniform_quant"), ("MXFP4", 4.5, "uniform_quant"),
    ("TQ1_0", 1.7, "ternary_kernels"), ("TQ2_0", 2.1, "ternary_kernels"),
    ("PTQ1_0", 1.0, "ternary_kernels"), ("PQ2_0", 2.0, "ternary_kernels"),
):
    FORMATS[_unverified] = QuantFormat(_unverified, _bits, False, required_runtime=_runtime, note=NON_UNIFORM_NOTE)

# GGML type id -> canonical format key
TYPE_ID_TO_FORMAT: dict[int, str] = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 4: "Q5_0", 5: "Q5_1",
    6: "Q8_0", 7: "Q8_1", 8: "Q2_K", 9: "Q3_K", 10: "Q4_K", 11: "Q5_K",
    12: "Q6_K", 13: "Q8_K", 14: "IQ2_XXS", 15: "IQ2_XS", 16: "IQ3_XXS",
    17: "IQ1_S", 18: "IQ4_NL", 19: "IQ3_S", 20: "IQ2_S", 21: "IQ4_XS",
    22: "F32", 23: "F16", 26: "F32", 27: "IQ1_M", 28: "BF16",
    29: "TQ1_0", 30: "TQ2_0", 31: "MXFP4", 41: "Q1_0",
}


class UnsupportedFormat(Exception):
    """Raised when a model's quantization format lacks a verified codec."""


def canonical_format(name_or_id: str | int | None) -> str | None:
    if name_or_id is None:
        return None
    if isinstance(name_or_id, int):
        return TYPE_ID_TO_FORMAT.get(name_or_id, f"CUSTOM:{name_or_id}")
    text = str(name_or_id).upper().removesuffix(".GGUF")
    if text in FORMATS:
        return text
    import re

    m = re.search(r"(?:^|[-_.])((?:PTQ|PQ|TQ|IQ|Q|MXFP)[0-9A-Z_]+|F16|F32|BF16)(?=[-_.]|$)", text)
    if m and m.group(1) in FORMATS:
        return m.group(1)
    return None


def format_info(name_or_id: str | int | None) -> dict:
    key = canonical_format(name_or_id)
    if key is None:
        return {"name": str(name_or_id) if name_or_id is not None else "unknown",
                "verified": False, "bits": None, "required_runtime": "unknown",
                "note": "Unrecognized quantization format; no codec registered."}
    fmt = FORMATS[key]
    return {"name": fmt.name, "verified": fmt.verified, "bits": fmt.bits,
            "required_runtime": fmt.required_runtime, "note": fmt.note}


def format_status() -> dict:
    return {"verified": sorted(k for k, v in FORMATS.items() if v.verified),
            "unverified": sorted(k for k, v in FORMATS.items() if not v.verified),
            "universal_compatibility": False}


def verified_formats() -> set[str]:
    return {k for k, v in FORMATS.items() if v.verified}


def _require(name_or_id: str | int) -> QuantFormat:
    key = canonical_format(name_or_id)
    fmt = FORMATS.get(key or "") if key else None
    if fmt is None or not fmt.verified:
        info = format_info(name_or_id)
        raise UnsupportedFormat(
            f"Quantization format '{info['name']}' has no verified packed-weight codec "
            f"({info['note']}). Supported verified formats: {', '.join(sorted(verified_formats()))}. "
            "No full-precision expansion or re-quantization is performed.")
    return fmt


def quantize(values: np.ndarray, name_or_id: str | int) -> tuple[np.ndarray, np.ndarray]:
    return _require(name_or_id).quantize(np.asarray(values, dtype=np.float32))


def dequantize(codes: np.ndarray, scale: np.ndarray, shape: tuple[int, ...],
               name_or_id: str | int) -> np.ndarray:
    return _require(name_or_id).dequantize(codes, scale, shape).astype(np.float32)


def encode_tensor(values: np.ndarray, name_or_id: str | int) -> bytes:
    fmt = _require(name_or_id)
    codes, scale = fmt.quantize(np.asarray(values, dtype=np.float32))
    return fmt.pack(codes, scale)


def decode_tensor(raw: bytes, shape: tuple[int, ...], name_or_id: str | int) -> np.ndarray:
    fmt = _require(name_or_id)
    codes, scale = fmt.unpack(raw, tuple(shape))
    return fmt.dequantize(codes, scale, tuple(shape)).astype(np.float32)


def quantize_ste(values, name_or_id: str | int):
    """Quantization-aware forward with straight-through backward (torch tensor or numpy array)."""
    key = canonical_format(name_or_id)
    _require(key or "")
    if hasattr(values, "requires_grad"):
        from torch.autograd import Function

        class STE(Function):
            @staticmethod
            def forward(ctx, x):
                codes, scale = quantize(x.detach().cpu().numpy(), key)
                q = dequantize(codes, scale, tuple(x.shape), key)
                return x.new_tensor(q)

            @staticmethod
            def backward(ctx, grad):
                return grad

        return STE.apply(values)
    codes, scale = quantize(values, key)
    return dequantize(codes, scale, tuple(np.asarray(values).shape), key)

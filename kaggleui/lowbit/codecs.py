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
    decode_raw: Callable[[bytes, tuple[int, ...]], np.ndarray] | None = None
    aliases: tuple[str, ...] = field(default_factory=tuple)

    @property
    def has_encoder(self) -> bool:
        return self.quantize is not None and (self.decode_raw is not None or (self.pack is not None and self.unpack is not None))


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
    # Reference scale: mean absolute value of the block (matches ggml Q1_0 quantizer).
    scale = np.maximum(np.sum(np.abs(blocks), axis=1) / 128.0, 1e-12).astype(np.float32)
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


def _np_roundf(n: np.ndarray) -> np.ndarray:
    a = np.abs(n)
    floored = np.floor(a)
    b = floored + np.floor(2 * (a - floored))
    return np.sign(n) * b


# -- PTQ1_0 (GGML type 143, block 128, 28 bytes: 26 packed base-3 + 2 qh, fp16 scale last) --------

def _ptq1_0_quantize(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    flat = np.asarray(x, dtype=np.float32).reshape(-1)
    n = (len(flat) + 127) // 128
    padded = np.zeros(n * 128, dtype=np.float32)
    padded[:len(flat)] = flat
    blocks = padded.reshape(n, 128)
    d = np.max(np.abs(blocks), axis=-1, keepdims=True)
    with np.errstate(divide="ignore"):
        inv = np.where(d == 0, 0, 1 / d)
    qs = _np_roundf(blocks * inv).astype(np.int8) + np.int8(1)  # 0..2 ternary
    qs0, qs1, qh = qs[..., :80], qs[..., 80:120], qs[..., 120:]
    qs0 = (qs0.reshape(n, -1, 5, 16) * np.array([81, 27, 9, 3, 1], dtype=np.uint8).reshape(1, 1, 5, 1)).sum(axis=-2)
    qs1 = (qs1.reshape(n, -1, 5, 8) * np.array([81, 27, 9, 3, 1], dtype=np.uint8).reshape(1, 1, 5, 1)).sum(axis=-2)
    qh = (qh.reshape(n, -1, 4, 2) * np.array([81, 27, 9, 3], dtype=np.uint8).reshape(1, 1, 4, 1)).sum(axis=-2)
    packed = np.concatenate([qs0.reshape(n, 16), qs1.reshape(n, 8), qh.reshape(n, 2)], axis=-1)
    packed = ((packed.astype(np.uint16) * 256 + 242) // 243).astype(np.uint8)
    scale = d.reshape(-1).astype(np.float16).astype(np.float32)
    # return codes as per-block packed byte arrays reshaped into (n*28 state) via special pack below
    return packed.reshape(n, 26), scale


def _ptq1_0_dequantize(codes: np.ndarray, scale: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    # codes: per-block packed bytes (n, 26); scale: per-block fp32
    blocks = np.asarray(codes, dtype=np.uint8).reshape(-1, 26)
    n = blocks.shape[0]
    qs = blocks[:, :24]
    qh = blocks[:, 24:26]
    qs0 = (qs[:, :16].reshape(n, -1, 1, 16) * np.array([1, 3, 9, 27, 81], dtype=np.uint8).reshape(1, 1, 5, 1)).reshape(n, -1)
    qs1 = (qs[:, 16:].reshape(n, -1, 1, 8) * np.array([1, 3, 9, 27, 81], dtype=np.uint8).reshape(1, 1, 5, 1)).reshape(n, -1)
    qh_d = (qh.reshape(n, -1, 1, 2) * np.array([1, 3, 9, 27], dtype=np.uint8).reshape(1, 1, 4, 1)).reshape(n, -1)
    vals = np.concatenate([qs0, qs1, qh_d], axis=-1)
    vals = ((vals.astype(np.uint16) * 3) >> 8).astype(np.int8) - np.int8(1)
    return (vals.astype(np.float32) * np.asarray(scale, dtype=np.float32).reshape(n, 1)).reshape(-1)[:int(np.prod(shape))].reshape(shape)


def _ptq1_0_pack(codes: np.ndarray, scale: np.ndarray) -> bytes:
    packed = np.asarray(codes, dtype=np.uint8).reshape(-1, 26)
    scales = np.asarray(scale, dtype=np.float32).reshape(-1)
    out = bytearray()
    for i in range(packed.shape[0]):
        out += packed[i].tobytes() + np.float16(scales[i]).tobytes()
    return bytes(out)


def _ptq1_0_unpack(raw: bytes, shape: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
    n = (int(np.prod(shape)) + 127) // 128
    arr = np.frombuffer(raw, dtype=np.uint8)[:n * 28].reshape(n, 28)
    packed = arr[:, :26].copy()
    scale = arr[:, 26:28].copy().view(np.float16).astype(np.float32).reshape(-1)
    return packed, scale


def _q6_k_decode(raw: bytes, shape: tuple[int, ...]) -> np.ndarray:
    count = int(np.prod(shape))
    n_blocks = (count + 255) // 256
    need = n_blocks * 210
    if len(raw) < need:
        raise ValueError(f"Q6_K tensor needs {need} bytes for shape {shape}, got {len(raw)}")
    blocks = np.frombuffer(raw, dtype=np.uint8)[:need].reshape(n_blocks, 210)
    ql, rest = np.hsplit(blocks, [128])
    qh, rest = np.hsplit(rest, [64])
    scales, d = np.hsplit(rest, [16])
    scales = scales.copy().view(np.int8).astype(np.float32)
    d = d.copy().view(np.float16).astype(np.float32)
    d = (d * scales).reshape(n_blocks, 16, 1)
    ql = ql.reshape(n_blocks, -1, 1, 64) >> np.array([0, 4], dtype=np.uint8).reshape(1, 1, 2, 1)
    ql = (ql & np.uint8(0x0F)).reshape(n_blocks, -1, 32)
    qh = qh.reshape(n_blocks, -1, 1, 32) >> np.array([0, 2, 4, 6], dtype=np.uint8).reshape(1, 1, 4, 1)
    qh = (qh & np.uint8(0x03)).reshape(n_blocks, -1, 32)
    q = (ql | (qh << np.uint8(4))).astype(np.int8) - np.int8(32)
    q = q.reshape(n_blocks, 16, -1).astype(np.float32)
    vals = (d * q).reshape(n_blocks, 256).reshape(-1)
    return vals[:count].reshape(shape)


# -- IQ2_XXS (GGML type 16, block 256, 66 bytes) — decoder-only verified frozen-base format -------

_IQ2_XXS_KSIGNS = (
    b"\x00\x81\x82\x03\x84\x05\x06\x87\x88\x09\x0a\x8b\x0c\x8d\x8e\x0f"
    b"\x90\x11\x12\x93\x14\x95\x96\x17\x18\x99\x9a\x1b\x9c\x1d\x1e\x9f"
    b"\xa0\x21\x22\xa3\x24\xa5\xa6\x27\x28\xa9\xaa\x2b\xac\x2d\x2e\xaf"
    b"\x30\xb1\xb2\x33\xb4\x35\x36\xb7\xb8\x39\x3a\xbb\x3c\xbd\xbe\x3f"
    b"\xc0\x41\x42\xc3\x44\xc5\xc6\x47\x48\xc9\xca\x4b\xcc\x4d\x4e\xcf"
    b"\x50\xd1\xd2\x53\xd4\x55\x56\xd7\xd8\x59\x5a\xdb\x5c\xdd\xde\x5f"
    b"\x60\xe1\xe2\x63\xe4\x65\x66\xe7\xe8\x69\x6a\xeb\x6c\xed\xee\x6f"
    b"\xf0\x71\x72\xf3\x74\xf5\xf6\x77\x78\xf9\xfa\x7b\xfc\x7d\x7e\xff"
)
_IQ2_XXS_GRID_HEX = (
    b"00000200050008000a00110014002000220028002a0041004400500058006100"
    b"6400800082008a00a20001010401100115014001840198010002020222028202"
    b"010404041004210424044004420448046004810484049004a404000502050805"
    b"200546056905800591050906100640068406a406000805080808140828084108"
    b"440850085208880804094009020a140a01100410101021104010601084109010"
    b"951000110811201150115a118011241245120014081420142514491480141815"
    b"6215001616160118041810184018811800190519a019511a002002200a204420"
    b"6120802082202921482100220222012404241024402456240025412564259026"
    b"082820289428442a014004401040184021402440404048405640604081408440"
    b"9040004120416141804185410142104248425642684200440844204480449944"
    b"124524450046014804481048404845480049584961498249454a904a00500850"
    b"1150195020508050885004514251a4519152905492540a550156545600581158"
    b"195864584059085a046010604060686000615561186260620064056410651265"
    b"84654268008002800a8041808280048118814081118201840484108415844084"
    b"608400854685948509864086608602880489118a0490109024904090a1901691"
    b"8091459200942294449451958198209902a050a085a009a100a218a450a804a9"
)


def _init_quant_grid(grid_hex: bytes, grid_map: tuple[int, ...], grid_shape: tuple[int, int]):
    bits_per_elem = max(1, (len(grid_map) - 1).bit_length())
    elems_per_byte = 8 // bits_per_elem
    grid = np.frombuffer(grid_hex, dtype=np.uint8).reshape(-1, 2)
    grid = (np.where(grid > 0x40, grid + 9, grid) & 0x0F) << np.array([4, 0], dtype=np.uint8).reshape(1, 2)
    grid = grid[..., 0] | grid[..., 1]
    grid = grid.reshape(-1, 1) >> np.array([i for i in range(0, 8, 8 // elems_per_byte)], dtype=np.uint8).reshape(1, elems_per_byte)
    grid = (grid & ((1 << bits_per_elem) - 1)).reshape(-1, 1)
    gm = np.array(grid_map, dtype=np.float32).reshape(1, -1)
    grid = np.take_along_axis(gm, grid, axis=-1)
    return grid.reshape((1, 1, *grid_shape))


_IQ2_XXS_GRID = _init_quant_grid(_IQ2_XXS_GRID_HEX, (0x08, 0x19, 0x2B), (256, 8))


def _iq2_xxs_decode(raw: bytes, shape: tuple[int, ...]) -> np.ndarray:
    count = int(np.prod(shape))
    n_blocks = (count + 255) // 256
    blocks = np.frombuffer(raw, dtype=np.uint8)
    need = n_blocks * 66
    if len(blocks) < need:
        raise ValueError(f"IQ2_XXS tensor needs {need} bytes for shape {shape}, got {len(blocks)}")
    blocks = blocks[:need].reshape(n_blocks, 66)
    d, qs = np.hsplit(blocks, [2])
    d = d.copy().view(np.float16).astype(np.float32)
    qs = qs.copy().view(np.uint32).reshape(n_blocks, -1, 2)
    db = d * (np.float32(0.5) + (qs[..., 1] >> 28).astype(np.float32)) * np.float32(0.25)
    db = db.reshape(n_blocks, -1, 1, 1)
    signs = qs[..., 1].reshape(n_blocks, -1, 1) >> np.array([0, 7, 14, 21], dtype=np.uint32).reshape(1, 1, 4)
    ksigns = np.frombuffer(_IQ2_XXS_KSIGNS, dtype=np.uint8).reshape(1, 1, 1, 128)
    signs = (signs & np.uint32(0x7F)).reshape(n_blocks, -1, 4, 1).astype(np.intp)
    signs = np.take_along_axis(ksigns, signs, axis=-1)
    signs = signs.reshape(n_blocks, -1, 4, 1) >> np.arange(8, dtype=np.uint8).reshape(1, 1, 1, 8)
    signs = signs & np.uint8(1)
    signs = np.where(signs == 0, np.float32(1), np.float32(-1)).astype(np.float32).reshape(n_blocks, -1, 4, 8)
    grid_idx = qs[..., 0].copy().view(np.uint8).reshape(n_blocks, -1, 4, 1)
    grid = np.take_along_axis(_IQ2_XXS_GRID, grid_idx, axis=-2).reshape(n_blocks, -1, 4, 8)
    vals = (db * grid * signs).reshape(n_blocks, -1)
    return vals.reshape(-1)[:count].reshape(shape)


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
    "PTQ1_0": QuantFormat("PTQ1_0", 1.75, True, required_runtime="ternary_kernels",
                          note="GGUF PTQ1_0 (type 143): 128-weight ternary blocks packed base-3 + fp16 scale (28 bytes/block)",
                          quantize=_ptq1_0_quantize, dequantize=_ptq1_0_dequantize,
                          pack=_ptq1_0_pack, unpack=_ptq1_0_unpack),
    "IQ2_XXS": QuantFormat("IQ2_XXS", 2.06, True, required_runtime="uniform_quant",
                           note="GGUF IQ2_XXS (type 16): 256-weight grid/sign blocks (decoder-only frozen-base support; no encoder)",
                           decode_raw=_iq2_xxs_decode),
    "Q6_K": QuantFormat("Q6_K", 6.56, True, required_runtime="uniform_quant",
                        note="GGUF Q6_K (type 14): 256-weight 6-bit k-quant blocks (decoder-only frozen-base support; no encoder)",
                        decode_raw=_q6_k_decode),
}

# Known formats without a tested universal decoder: they are detected by type name, never
# silently expanded, and only become `verified=True` after codec + numerical/gradient/inference tests.
for _unverified, _bits, _runtime in (
    ("Q5_0", 5.5, "uniform_quant"), ("Q5_1", 6.0, "uniform_quant"),
    ("Q2_K", 2.6, "uniform_quant"), ("Q3_K", 3.5, "uniform_quant"),
    ("Q4_K", 4.5, "uniform_quant"), ("Q5_K", 5.5, "uniform_quant"),
    ("IQ1_S", 1.6, "uniform_quant"), ("IQ1_M", 1.75, "uniform_quant"),
    ("IQ2_XS", 2.3, "uniform_quant"), ("IQ2_S", 2.5, "uniform_quant"),
    ("IQ3_XXS", 3.1, "uniform_quant"), ("IQ3_S", 3.2, "uniform_quant"), ("IQ4_NL", 4.5, "uniform_quant"),
    ("IQ4_XS", 4.25, "uniform_quant"), ("MXFP4", 4.5, "uniform_quant"),
    ("TQ1_0", 1.7, "ternary_kernels"), ("TQ2_0", 2.1, "ternary_kernels"),
    ("PQ2_0", 2.0, "ternary_kernels"),
):
    FORMATS[_unverified] = QuantFormat(_unverified, _bits, False, required_runtime=_runtime, note=NON_UNIFORM_NOTE)

# GGML type id -> canonical format key
TYPE_ID_TO_FORMAT: dict[int, str] = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1",
    8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K",
    14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS",
    19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS",
    24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64", 29: "IQ1_M", 30: "BF16",
    34: "TQ1_0", 35: "TQ2_0", 39: "MXFP4", 40: "NVFP4", 41: "Q1_0", 42: "Q2_0",
    43: "F8_E4M3", 143: "PTQ1_0",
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
    fmt = FORMATS.get(key)
    if fmt is None:
        return {"name": key, "verified": False, "bits": None, "required_runtime": "unknown",
                "note": "No codec registered for this quantization format."}
    return {"name": fmt.name, "verified": fmt.verified, "bits": fmt.bits,
            "required_runtime": fmt.required_runtime, "note": fmt.note,
            "decoder_only": fmt.decode_raw is not None and not fmt.has_encoder,
            "has_encoder": fmt.has_encoder}


def format_status() -> dict:
    return {"verified": sorted(k for k, v in FORMATS.items() if v.verified),
            "verified_decoder_only": sorted(k for k, v in FORMATS.items()
                                            if v.verified and not v.has_encoder),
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
    fmt = _require(name_or_id)
    if fmt.quantize is None:
        raise UnsupportedFormat(
            f"Format '{fmt.name}' is verified for decoding frozen bases only (no encoder/STE quantizer); "
            "compensation training still works, quantized-weight export does not.")
    return fmt.quantize(np.asarray(values, dtype=np.float32))


def dequantize(codes: np.ndarray, scale: np.ndarray, shape: tuple[int, ...],
               name_or_id: str | int) -> np.ndarray:
    fmt = _require(name_or_id)
    if fmt.dequantize is None:
        raise UnsupportedFormat(f"Format '{fmt.name}' is decode-only; use decode_tensor on packed raw bytes.")
    return fmt.dequantize(codes, scale, shape).astype(np.float32)


def encode_tensor(values: np.ndarray, name_or_id: str | int) -> bytes:
    fmt = _require(name_or_id)
    if fmt.quantize is None or fmt.pack is None:
        raise UnsupportedFormat(
            f"Format '{fmt.name}' has no verified encoder; cannot export quantized weights in this format.")
    codes, scale = fmt.quantize(np.asarray(values, dtype=np.float32))
    return fmt.pack(codes, scale)


def decode_tensor(raw: bytes, shape: tuple[int, ...], name_or_id: str | int) -> np.ndarray:
    fmt = _require(name_or_id)
    if fmt.decode_raw is not None:
        return fmt.decode_raw(raw, tuple(shape)).astype(np.float32)
    codes, scale = fmt.unpack(raw, tuple(shape))
    return fmt.dequantize(codes, scale, tuple(shape)).astype(np.float32)


def quantize_ste(values, name_or_id: str | int):
    """Quantization-aware forward with straight-through backward (torch tensor or numpy array)."""
    key = canonical_format(name_or_id)
    fmt = _require(key or "")
    if fmt.quantize is None:
        # Decoder-only format: the frozen base is exact; the compensation adapter stays full precision
        # (no STE weight quantization is needed because the base is never written).
        if hasattr(values, "requires_grad"):
            return values
        return np.asarray(values, dtype=np.float32)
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

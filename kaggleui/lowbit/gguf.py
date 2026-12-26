"""Stdlib-only GGUF header reader: metadata, tensor layout and quantization types."""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from pathlib import Path

# Current GGML type ids (as used by recent llama.cpp/Prism forks and GGUF v3 files).
GGML_TYPES: dict[int, str] = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1",
    8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K",
    14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS",
    19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS",
    24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64", 29: "IQ1_M",
    30: "BF16", 34: "TQ1_0", 35: "TQ2_0", 39: "MXFP4", 40: "NVFP4",
    41: "Q1_0", 42: "Q2_0", 43: "F8_E4M3", 143: "PTQ1_0",
}

_KV_SIZES: dict[int, int] = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1,
                             10: 8, 11: 8, 12: 8, 22: 1, 23: 2, 24: 4, 25: 8, 26: 8}
_KV_FMTS: dict[int, str] = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?",
                            10: "Q", 11: "q", 12: "d", 22: "b", 23: "h", 24: "i", 25: "q", 26: "d"}


@dataclass
class GGUFTensor:
    name: str
    type_id: int
    type_name: str
    shape: tuple[int, ...]
    offset: int
    n_bytes: int
    n_elements: int


@dataclass
class GGUFHeader:
    path: str
    version: int
    metadata: dict = field(default_factory=dict)
    tensors: list[GGUFTensor] = field(default_factory=list)
    data_offset: int = 0
    alignment: int = 32

    @property
    def architecture(self) -> str | None:
        return self.metadata.get("general.architecture")

    @property
    def file_type(self) -> int | None:
        return self.metadata.get("general.file_type")

    @property
    def quant_types(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for t in self.tensors:
            out[t.type_name] = out.get(t.type_name, 0) + 1
        return out

    @property
    def block_count(self) -> int | None:
        arch = self.architecture
        return self.metadata.get(f"{arch}.block_count") if arch else None


def _decode_str(f) -> str:
    (length,) = struct.unpack("<Q", f.read(8))
    return f.read(length).decode("utf-8", "replace")


def _read_kv(f, vtype: int):
    if vtype == 8:
        return _decode_str(f)
    if vtype == 9:
        (elem_type,) = struct.unpack("<I", f.read(4))
        (count,) = struct.unpack("<Q", f.read(8))
        if elem_type == 8:
            return [_decode_str(f) for _ in range(count)]
        if elem_type not in _KV_SIZES:
            raise ValueError(f"unknown GGUF array element type {elem_type}")
        fmt = "<" + _KV_FMTS[elem_type] * count
        size = _KV_SIZES[elem_type]
        return list(struct.unpack(fmt, f.read(size * count)))
    if vtype not in _KV_SIZES:
        raise ValueError(f"unknown GGUF value type {vtype}")
    return struct.unpack("<" + _KV_FMTS[vtype], f.read(_KV_SIZES[vtype]))[0]


def read_gguf(path: str | Path) -> GGUFHeader:
    """Parse GGUF metadata + tensor descriptors without loading any tensor bytes."""
    with open(path, "rb") as f:
        def read(n: int) -> bytes:
            data = f.read(n)
            if len(data) < n:
                raise ValueError("truncated GGUF file")
            return data

        if read(4) != b"GGUF":
            raise ValueError("not a GGUF file")
        (version,) = struct.unpack("<I", read(4))
        if version not in (2, 3):
            raise ValueError(f"unsupported GGUF version {version}")
        (tensor_count,) = struct.unpack("<Q", read(8))
        (kv_count,) = struct.unpack("<Q", read(8))
        metadata: dict = {}
        for _ in range(kv_count):
            key = _decode_str(f)
            (vtype,) = struct.unpack("<I", read(4))
            metadata[key] = _read_kv(f, vtype)
        alignment = int(metadata.get("general.alignment", 32) or 32)
        tensors: list[GGUFTensor] = []
        for _ in range(tensor_count):
            name = _decode_str(f)
            (ndim,) = struct.unpack("<I", read(4))
            dims = tuple(int(d) for d in struct.unpack("<" + "Q" * ndim, read(8 * ndim)))
            (type_id,) = struct.unpack("<I", read(4))
            (offset,) = struct.unpack("<Q", read(8))
            n_elements = 1
            for d in dims:
                n_elements *= d
            tensors.append(GGUFTensor(
                name=name, type_id=type_id,
                type_name=GGML_TYPES.get(type_id, f"CUSTOM:{type_id}"),
                shape=dims, offset=offset, n_bytes=0, n_elements=n_elements))
        data_offset = f.tell()
        aligned = (data_offset + alignment - 1) // alignment * alignment
        data_offset = aligned
        for tensor in tensors:
            if tensor.type_id in _TYPE_SIZES:
                bs, ts = _TYPE_SIZES[tensor.type_id]
                tensor.n_bytes = tensor.n_elements * ts // bs
            else:
                # Unknown custom packing: leave n_bytes unknown rather than guess.
                tensor.n_bytes = 0
        return GGUFHeader(path=str(path), version=version, metadata=metadata,
                          tensors=tensors, data_offset=data_offset, alignment=alignment)


# block_size, bytes_per_block for quantized types (standard GGML layouts)
_TYPE_SIZES: dict[int, tuple[int, int]] = {
    0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24),
    8: (32, 34), 9: (32, 36), 10: (256, 84), 11: (256, 110), 12: (256, 144),
    13: (256, 176), 14: (256, 210), 15: (256, 292), 16: (256, 66), 17: (256, 74),
    18: (256, 98), 19: (256, 50), 20: (32, 18), 21: (256, 110), 22: (256, 82),
    23: (256, 136), 24: (1, 1), 25: (1, 2), 26: (1, 4), 27: (1, 8), 28: (1, 8),
    29: (256, 56), 30: (1, 2), 34: (256, 54), 35: (256, 66), 39: (32, 17),
    40: (64, 36), 41: (128, 18), 42: (64, 18), 43: (1, 1), 143: (128, 28),
}


_ROLE_PATTERNS = (
    ("embedding", r"(token_embd|embed_tokens|wte)\.weight$"),
    ("attention.q", r"(attn_q|self_attn\.q_proj)\.weight$"),
    ("attention.k", r"(attn_k|self_attn\.k_proj)\.weight$"),
    ("attention.v", r"(attn_v|self_attn\.v_proj)\.weight$"),
    ("attention.o", r"(attn_output|self_attn\.o_proj)\.weight$"),
    ("mlp.gate", r"(ffn_gate|mlp\.gate_proj)\.weight$"),
    ("mlp.up", r"(ffn_up|mlp\.up_proj)\.weight$"),
    ("mlp.down", r"(ffn_down|mlp\.down_proj)\.weight$"),
    ("norm", r"(norm|layernorm)\.weight$"),
    ("output", r"(output|lm_head)\.weight$"),
)


def detect_tensor_layout(names: list[str]) -> dict:
    """Architecture-independent tensor-role detection from naming conventions."""
    import re

    counts: dict[str, int] = {}
    layers: set[int] = set()
    for name in names:
        for role, pattern in _ROLE_PATTERNS:
            if re.search(pattern, name, re.I):
                counts[role] = counts.get(role, 0) + 1
                m = re.search(r"(?:blk|layers)\.(\d+)", name)
                if m:
                    layers.add(int(m.group(1)))
                break
    compatible = any(counts.get(role, 0) > 0 for role in
                     ("attention.q", "attention.k", "attention.v", "attention.o", "mlp.gate", "mlp.up",
                      "mlp.down", "embedding", "output"))
    return {"compatible": compatible, "roles": counts, "layer_count": len(layers) or None}


def inspect_gguf(path: str | Path) -> dict:
    """Full capability summary for a model file (no publisher heuristics)."""
    from .codecs import format_info
    from .router import select_training_base

    header = read_gguf(path)
    quant_types = header.quant_types
    formats = {name: format_info(name) for name in quant_types}
    layout = detect_tensor_layout([t.name for t in header.tensors])
    decision = select_training_base(header)
    return {
        "path": str(path), "version": header.version, "architecture": header.architecture,
        "file_type": header.file_type, "block_count": header.block_count,
        "tensor_count": len(header.tensors), "quant_types": quant_types,
        "formats": sorted(formats), "format_details": formats, "tensor_layout": layout,
        "trainable": decision["supported"], "reason": decision["reason"],
    }

"""Independent exporters: adapter-only and packed-quantized outputs (never an expanded FP model)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .codecs import encode_tensor, format_info


def export_adapter(model, out_dir: str | Path) -> dict:
    """Write only compensation adapter tensors + manifest (base is referenced by format/hash)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    payload = {"A": np.asarray(model.A, dtype=np.float32), "B": np.asarray(model.B, dtype=np.float32)}
    if model.residual_codes is not None:
        payload["residual_codes"] = np.asarray(model.residual_codes, dtype=np.int8)
        payload["residual_scale"] = np.asarray(model.residual_scale, dtype=np.float32)
    np.savez(out / "adapter.npz", **payload)
    manifest = {"kind": "lowbit-compensation-adapter", "format": model.format,
                "shape": list(model.shape), "rank": model.rank, "adapter_scale": model.adapter_scale,
                "optimize_lowbit_residual": model.optimize_lowbit_residual,
                "contains_base_weights": False, "files": ["adapter.npz"]}
    (out / "adapter_manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def export_quantized(model, out_dir: str | Path) -> dict:
    """Write the effective low-bit weights packed in the same format — independent of adapter export."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    w = model.effective_weight().astype(np.float32)
    raw = encode_tensor(w, model.format)
    (out / "weights.bin").write_bytes(raw)
    info = format_info(model.format)
    manifest = {"kind": "lowbit-quantized-weights", "format": model.format,
                "bits": info["bits"], "shape": list(model.shape), "bytes": len(raw),
                "files": ["weights.bin"]}
    (out / "quantized_manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest

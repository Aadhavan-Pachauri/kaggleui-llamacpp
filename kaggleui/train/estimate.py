"""Rough training-time and memory estimates (shown before a job starts, refined live)."""

from __future__ import annotations

import math
import re

import httpx

from ..lowbit.codecs import FORMATS as _LOWBIT_FORMATS

# FP16/BF16 tensor-core TFLOPS by GPU family (peak); MFU accounts for real-world efficiency.
GPU_TFLOPS = (
    ("h100", 989.0), ("h200", 989.0), ("a100", 312.0), ("l40", 146.0), ("l4", 121.0),
    ("a10", 125.0), ("a16", 78.0), ("t4", 65.0), ("p100", 21.0), ("p40", 12.0),
    ("v100", 125.0), ("tpu", 275.0),
)
DEFAULT_MFU = 0.35

METHODS = ("full", "lora", "qlora")
# Export/quantize targets follow the registered low-bit format matrix (verified + declared unverified).

QUANT_TARGETS = tuple(sorted(k for k, v in _LOWBIT_FORMATS.items() if v.verified and v.required_runtime == "uniform_quant"))
LOWBIT_TARGETS = tuple(sorted(k for k, v in _LOWBIT_FORMATS.items() if v.required_runtime == "ternary_kernels"))
ALL_QUANT_TARGETS = QUANT_TARGETS + LOWBIT_TARGETS


def gpu_tflops(name: str | None) -> float:
    lowered = (name or "").lower()
    for key, flops in GPU_TFLOPS:
        if key in lowered:
            return flops
    return 40.0


def parse_params_b(model_id: str) -> float | None:
    """Parameter count (in billions) guessed from a model name like ``...-27B-...``."""
    m = re.search(r"(?<![\w.])([\d.]+)\s?[bB](?![\w])", model_id or "")
    if m:
        try:
            value = float(m.group(1))
            return value if value > 0 else None
        except ValueError:
            return None
    return None


def estimate_training(*, params_b: float, rows: int, epochs: float = 1.0, seq_len: int = 2048,
                      avg_tokens: int | None = None, method: str = "lora", gpus: int = 1,
                      gpu_name: str | None = "T4", mfu: float = DEFAULT_MFU,
                      batch_size: int = 1, grad_accum: int = 1) -> dict:
    """Approximate wall-clock and peak memory for one fine-tune run.

    Time uses the standard ``6*N*T`` FLOPs rule (fwd+bwd) scaled by a method factor
    (LoRA skips most optimizer/gradient memory traffic), at a realistic MFU of the GPU.
    """
    if params_b <= 0 or rows <= 0:
        raise ValueError("params_b and rows must be positive")
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    tokens_per_example = max(16, min(int(avg_tokens or 512), int(seq_len)))
    total_tokens = rows * float(epochs) * tokens_per_example
    flops_per_token = params_b * 1e9 * {"full": 6.0, "lora": 4.5, "qlora": 4.5}[method]
    rate = gpu_tflops(gpu_name) * 1e12 * mfu * max(1, int(gpus))
    seconds = total_tokens * flops_per_token / rate
    # Peak training memory per parameter (bytes): bf16 weights + grads + AdamW states (+ fp32 master).
    bytes_per_param = {"full": 16.0, "lora": 2.5, "qlora": 0.9}[method]
    est_vram_gb = params_b * bytes_per_param + 1.0 + seq_len / 8192.0  # activations + CUDA context, rough
    steps = math.ceil(rows * float(epochs) / max(1, int(batch_size) * int(grad_accum)))
    # Host RAM: weights staging/master copies + tokenized dataset cache + runtime overhead.
    ram_bytes_per_param = {"full": 6.0, "lora": 2.5, "qlora": 1.2}[method]
    dataset_ram_gb = rows * tokens_per_example * 8 / 1e9
    est_ram_gb = params_b * ram_bytes_per_param + dataset_ram_gb + 2.0
    return {
        "params_b": params_b, "rows": rows, "epochs": epochs, "method": method,
        "tokens_per_example": tokens_per_example, "total_tokens": int(total_tokens),
        "steps": steps, "est_seconds": round(seconds), "est_minutes": round(seconds / 60, 1),
        "est_hours": round(seconds / 3600, 2), "est_vram_gb": round(est_vram_gb, 1),
        "est_ram_gb": round(est_ram_gb, 1),
        "gpu_tflops": gpu_tflops(gpu_name), "gpus": max(1, int(gpus)),
        "assumptions": "6*N*T FLOPs at 35% MFU; avg tokens/example capped by seq_len. "
                       "Real runs vary with packing, padding and hardware.",
    }


def _rows_from_parquet(payload, split: str) -> int | None:
    """Row count from a datasets-server /parquet payload (list-of-shards shape, when present)."""
    if not isinstance(payload, list):
        return None
    total = 0
    found = False
    for item in payload:
        if isinstance(item, dict) and item.get("split") == split and isinstance(item.get("num_rows"), int):
            total += item["num_rows"]
            found = True
    return total if found else None


def _rows_from_carddata(payload: dict, split: str) -> int | None:
    """Row count from a dataset's cardData.dataset_info splits (the /parquet shape has none)."""
    total = 0
    found = False
    for cfg in ((payload or {}).get("cardData") or {}).get("dataset_info") or []:
        info = (cfg.get("splits") or {}).get(split)
        if isinstance(info, dict) and isinstance(info.get("num_examples"), int):
            total += info["num_examples"]
            found = True
    return total if found else None


async def fetch_dataset_rows(dataset_id: str, split: str = "train") -> int | None:
    """Best-effort row count: datasets-server parquet metadata, then cardData dataset_info."""
    try:
        async with httpx.AsyncClient(timeout=20) as c:
            r = await c.get(f"https://huggingface.co/api/datasets/{dataset_id}/parquet")
            if r.status_code == 200:
                rows = _rows_from_parquet(r.json(), split)
                if rows is not None:
                    return rows
            r = await c.get(f"https://huggingface.co/api/datasets/{dataset_id}", params={"full": "true"})
            if r.status_code == 200:
                return _rows_from_carddata(r.json(), split)
    except (httpx.HTTPError, ValueError, AttributeError, TypeError):
        return None
    return None


async def fetch_model_params_b(model_id: str) -> float | None:
    """Parameter count from the Hub safetensors metadata (falls back to the model name)."""
    try:
        async with httpx.AsyncClient(timeout=20) as c:
            r = await c.get(f"https://huggingface.co/api/models/{model_id}",
                            params={"expand[]": "safetensors"})
            if r.status_code == 200:
                total = ((r.json().get("safetensors") or {}).get("total") or 0)
                if total:
                    return float(total) / 1e9
    except (httpx.HTTPError, ValueError):
        pass
    return parse_params_b(model_id)


async def search_datasets(query: str, limit: int = 20) -> list[dict]:
    """Search public Hugging Face datasets (id, downloads, likes, tags, split sizes)."""
    try:
        async with httpx.AsyncClient(timeout=20) as c:
            r = await c.get("https://huggingface.co/api/datasets",
                            params={"search": query, "limit": limit, "sort": "downloads",
                                    "direction": -1, "full": "true"})
            if r.status_code != 200:
                return []
            out = []
            for d in r.json():
                if not d.get("id"):
                    continue
                splits: dict[str, int] = {}
                for cfg in (d.get("cardData") or {}).get("dataset_info") or []:
                    for name, info in (cfg.get("splits") or {}).items():
                        if isinstance(info, dict) and isinstance(info.get("num_examples"), int):
                            splits[name] = splits.get(name, 0) + info["num_examples"]
                out.append({"id": d.get("id"), "downloads": d.get("downloads") or 0,
                            "likes": d.get("likes") or 0, "tags": (d.get("tags") or [])[:6],
                            "splits": splits})
            return out
    except (httpx.HTTPError, ValueError):
        return []

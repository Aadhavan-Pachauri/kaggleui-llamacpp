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


def _iter_card_infos(payload: dict) -> list[dict]:
    """cardData.dataset_info may be a dict (single config) or a list of configs."""
    info = ((payload or {}).get("cardData") or {}).get("dataset_info")
    if isinstance(info, dict):
        return [info]
    if isinstance(info, list):
        return [item for item in info if isinstance(item, dict)]
    return []


def _rows_from_carddata(payload: dict, split: str) -> int | None:
    """Row count from a dataset's cardData.dataset_info splits."""
    total = 0
    found = False
    for cfg in _iter_card_infos(payload):
        splits = cfg.get("splits")
        if isinstance(splits, list):
            for item in splits:
                if isinstance(item, dict) and item.get("name") == split and isinstance(item.get("num_examples"), int):
                    total += item["num_examples"]
                    found = True
        elif isinstance(splits, dict):
            info = splits.get(split)
            if isinstance(info, dict) and isinstance(info.get("num_examples"), int):
                total += info["num_examples"]
                found = True
    return total if found else None


def _rows_from_datasets_server(payload: dict, split: str | None = None) -> tuple[dict[str, int], int | None]:
    """Parse datasets-server /size payload -> ({split: rows}, total_or_None)."""
    size = (payload or {}).get("size") if isinstance(payload, dict) else None
    splits: dict[str, int] = {}
    if isinstance(size, dict):
        for item in size.get("splits") or []:
            if isinstance(item, dict) and isinstance(item.get("num_rows"), int):
                splits[str(item.get("split") or "train")] = splits.get(str(item.get("split") or "train"), 0) + item["num_rows"]
        if not splits:
            for item in size.get("configs") or []:
                if isinstance(item, dict) and isinstance(item.get("num_rows"), int):
                    splits[str(item.get("split") or "train")] = splits.get("train", 0) + item["num_rows"]
        total = (size.get("dataset") or {}).get("num_rows") if isinstance(size.get("dataset"), dict) else None
    else:
        total = None
    if split and split in splits:
        return splits, splits[split]
    return splits, (splits.get("train") if splits else total)


async def fetch_dataset_info(dataset_id: str, split: str = "train") -> dict | None:
    """Auto-detect split names and row counts from datasets-server, then cardData/parquet."""
    splits: dict[str, int] = {}
    async with httpx.AsyncClient(timeout=15) as c:
        try:
            r = await c.get("https://datasets-server.huggingface.co/size", params={"dataset": dataset_id})
            if r.status_code == 200:
                found, _ = _rows_from_datasets_server(r.json(), split)
                splits.update(found)
        except (httpx.HTTPError, ValueError, AttributeError, TypeError):
            pass
        if not splits:
            try:
                r = await c.get("https://datasets-server.huggingface.co/splits", params={"dataset": dataset_id})
                if r.status_code == 200:
                    for item in (r.json() or {}).get("splits") or []:
                        if isinstance(item, dict) and item.get("split"):
                            splits.setdefault(str(item["split"]), 0)
            except (httpx.HTTPError, ValueError, AttributeError, TypeError):
                pass
        try:
            r = await c.get(f"https://huggingface.co/api/datasets/{dataset_id}/parquet")
            if r.status_code == 200:
                for sp_name in list(splits) + ([split] if split not in splits else []):
                    n = _rows_from_parquet(r.json(), sp_name)
                    if n:
                        splits[sp_name] = max(splits.get(sp_name, 0), n)
        except (httpx.HTTPError, ValueError, AttributeError, TypeError):
            pass
        if not any(splits.values()):
            try:
                r = await c.get(f"https://huggingface.co/api/datasets/{dataset_id}", params={"full": "true"})
                if r.status_code == 200:
                    payload = r.json()
                    for info in _iter_card_infos(payload):
                        sp = info.get("splits")
                        if isinstance(sp, dict):
                            for name, val in sp.items():
                                if isinstance(val, dict) and isinstance(val.get("num_examples"), int):
                                    splits.setdefault(str(name), int(val["num_examples"]))
                        else:
                            for item in sp or []:
                                if isinstance(item, dict) and item.get("name") and isinstance(item.get("num_examples"), int):
                                    splits.setdefault(str(item["name"]), int(item["num_examples"]))
            except (httpx.HTTPError, ValueError, AttributeError, TypeError):
                pass
    if not splits:
        return None
    rows = splits.get(split) or next((v for v in splits.values() if v), None)
    return {"id": dataset_id, "splits": {k: v for k, v in splits.items() if v}, "rows": rows}


async def fetch_dataset_rows(dataset_id: str, split: str = "train") -> int | None:
    """Auto-detected row count for a dataset split (datasets-server size, cardData, parquet)."""
    info = await fetch_dataset_info(dataset_id, split)
    return info.get("rows") if info else None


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
    """Search public Hugging Face datasets with split sizes where available."""
    import asyncio

    try:
        async with httpx.AsyncClient(timeout=20) as c:
            r = await c.get("https://huggingface.co/api/datasets",
                            params={"search": query, "limit": limit, "sort": "downloads",
                                    "direction": -1, "full": "true"})
            if r.status_code != 200:
                return []
            raw = r.json()
    except (httpx.HTTPError, ValueError, TypeError):
        return []
    out: list[dict] = []
    for d in raw if isinstance(raw, list) else []:
        if not isinstance(d, dict) or not d.get("id"):
            continue
        splits: dict[str, int] = {}
        for cfg in _iter_card_infos(d):
            sp = cfg.get("splits")
            if isinstance(sp, dict):
                for name, info in sp.items():
                    if isinstance(info, dict) and isinstance(info.get("num_examples"), int):
                        splits[str(name)] = splits.get(str(name), 0) + info["num_examples"]
            elif isinstance(sp, list):
                for item in sp:
                    if isinstance(item, dict) and item.get("name") and isinstance(item.get("num_examples"), int):
                        splits[str(item["name"])] = splits.get(str(item["name"]), 0) + item["num_examples"]
        tags = d.get("tags")
        out.append({"id": d.get("id"), "downloads": d.get("downloads") or 0,
                    "likes": d.get("likes") or 0,
                    "tags": [str(t) for t in tags[:6]] if isinstance(tags, list) else [],
                    "splits": splits})
    # Fill missing row counts from datasets-server concurrently (bounded wait so search stays fast).
    missing = [item for item in out[:12] if not any(item["splits"].values())]

    async def enrich(item: dict) -> None:
        try:
            info = await asyncio.wait_for(fetch_dataset_info(item["id"]), timeout=5)
            if info and info.get("splits"):
                item["splits"] = info["splits"]
        except Exception:  # noqa: BLE001 - search must never fail because one dataset lookup did
            pass

    if missing:
        await asyncio.gather(*(enrich(item) for item in missing))
    return out

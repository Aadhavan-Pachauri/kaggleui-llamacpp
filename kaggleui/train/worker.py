"""Worker subprocess for fine-tune and quantize jobs: ``python -m kaggleui.train.worker <spec.json>``.

Emits ``KUI_JSON {...}`` progress lines on stdout; the manager joins them with the job log.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


def emit(obj: dict) -> None:
    print("KUI_JSON " + json.dumps(obj), flush=True)


def _quantize(convert_script: str | None, quantize_binary: str, source_dir: str, source_gguf: str | None,
              out_gguf: str, quant: str, python: str) -> None:
    """Convert a transformers directory to GGUF (unless already GGUF) and quantize it."""
    gguf = source_gguf
    if not gguf:
        f16 = str(Path(out_gguf).with_suffix(".f16.gguf"))
        emit({"event": "progress", "phase": "converting", "message": f"Converting to GGUF (F16) with {convert_script}"})
        r = subprocess.run([python, convert_script, source_dir, "--outfile", f16, "--outtype", "f16"])
        if r.returncode != 0:
            raise RuntimeError(f"convert_hf_to_gguf.py failed ({r.returncode})")
        gguf = f16
    emit({"event": "progress", "phase": "quantizing", "message": f"Quantizing to {quant}"})
    r = subprocess.run([quantize_binary, "--allow-requantize", gguf, out_gguf, quant])
    if r.returncode != 0:
        raise RuntimeError(f"llama-quantize failed ({r.returncode})")


def run_quantize(spec: dict) -> dict:
    out = Path(spec["output_path"])
    out.parent.mkdir(parents=True, exist_ok=True)
    emit({"event": "progress", "phase": "quantizing", "message": f"Quantizing {spec.get('source_path')} -> {out}"})
    _quantize(spec.get("convert_script"), spec["quantize_binary"], spec.get("source_path") or "",
              spec.get("source_gguf"), str(out), spec["target_quant"], sys.executable)
    emit({"event": "done", "output_gguf": str(out)})
    return {"output_gguf": str(out)}


def _attn_implementation(sm: int | None, flash_available: bool) -> str:
    """FlashAttention-2 (Ampere+) when available, else SDPA (T4/Pascal-safe)."""
    return "flash_attention_2" if (sm or 0) >= 80 and flash_available else "sdpa"


def _format_messages(messages: list) -> str:
    lines = []
    for m in messages:
        if not isinstance(m, dict):
            continue
        content = m.get("content")
        if isinstance(content, list):
            content = " ".join(p.get("text", "") for p in content if isinstance(p, dict))
        lines.append(f"{m.get('role', 'user')}: {content or ''}")
    return "\n".join(lines)


def _examples(ds, tokenizer) -> list[tuple[str, str | None]]:
    cols = set(ds.column_names)
    out: list[tuple[str, str | None]] = []
    for row in ds:
        if "messages" in cols and isinstance(row.get("messages"), list):
            try:
                if getattr(tokenizer, "chat_template", None):
                    text = tokenizer.apply_chat_template(row["messages"], tokenize=False, add_generation_prompt=False)
                else:
                    text = _format_messages(row["messages"])
            except Exception:  # noqa: BLE001 - fall back to a plain role/content transcript
                text = _format_messages(row["messages"])
            out.append((text, None))
        elif "prompt" in cols and ("completion" in cols or "response" in cols or "output" in cols):
            comp = row.get("completion") or row.get("response") or row.get("output") or ""
            out.append((str(row.get("prompt") or ""), str(comp)))
        elif "instruction" in cols:
            prompt = str(row.get("instruction") or "")
            extra = str(row.get("input") or "")
            if extra:
                prompt += "\n" + extra
            out.append((prompt, str(row.get("output") or row.get("response") or "")))
        elif "text" in cols:
            out.append((str(row.get("text") or ""), None))
        else:
            for value in row.values():
                if isinstance(value, str) and value.strip():
                    out.append((value, None))
                    break
    return [ex for ex in out if ex[0].strip()]


def run_finetune(spec: dict) -> dict:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainerCallback, TrainingArguments

    base = spec["base_model"]
    method = spec.get("method", "lora")
    seq_len = int(spec.get("seq_len") or 2048)
    out_dir = Path(spec["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    emit({"event": "progress", "phase": "dataset", "message": f"Loading dataset(s) {spec.get('datasets') or spec.get('dataset')}"})
    parts = _load_datasets(spec)
    tokenizer = AutoTokenizer.from_pretrained(base, trust_remote_code=bool(spec.get("trust_remote_code")))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Optional Unsloth fast path (fused kernels, ~2x training speed and far less VRAM for LoRA/QLoRA).
    # Falls back to plain HF when unsloth isn't installed or the method is full fine-tuning.
    backend = str(spec.get("backend") or "auto")
    model = None
    if backend in ("auto", "unsloth") and method in ("lora", "qlora"):
        try:
            from unsloth import FastLanguageModel

            emit({"event": "progress", "phase": "loading", "message": f"Loading {base} with Unsloth ({method})"})
            model, tokenizer = FastLanguageModel.from_pretrained(
                model_name=base, max_seq_length=seq_len, dtype=None,
                load_in_4bit=(method == "qlora"), trust_remote_code=bool(spec.get("trust_remote_code")))
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            model = FastLanguageModel.get_peft_model(
                model, r=int(spec.get("rank") or 16), target_modules=[
                    "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                lora_alpha=int(spec.get("alpha") or 32), lora_dropout=float(spec.get("dropout") or 0.05),
                use_gradient_checkpointing="unsloth", random_state=int(spec.get("seed") or 42))
            model.print_trainable_parameters()
        except ImportError:
            emit({"event": "progress", "phase": "loading",
                  "message": "Unsloth not installed; falling back to the Hugging Face Trainer"})
            model = None
        except Exception as exc:  # noqa: BLE001 - unsupported arch / kernel issue: use the plain trainer
            emit({"event": "progress", "phase": "loading",
                  "message": f"Unsloth unavailable for this model ({type(exc).__name__}: {str(exc)[:160]}); "
                             "falling back to the Hugging Face Trainer"})
            model = None
    examples = []
    for part in parts:
        examples.extend(_examples(part, tokenizer))
    if len(parts) > 1:
        import random
        random.Random(int(spec.get("seed") or 42)).shuffle(examples)
    emit({"event": "dataset", "rows": len(examples)})
    if not examples:
        raise RuntimeError("Dataset produced no usable text examples (need text, prompt/completion, "
                           "instruction/output, or messages columns)")

    def tokenize(batch):
        input_ids_all, labels_all = [], []
        for prompt, completion in zip(batch["prompt"], batch["completion"]):
            p_ids = tokenizer(prompt, add_special_tokens=True)["input_ids"]
            if completion is None:
                ids = p_ids
                labels = list(ids)
            else:
                eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else (
                    tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
                c_ids = tokenizer(completion, add_special_tokens=False)["input_ids"] + [eos_id]
                ids = (p_ids + c_ids)[:seq_len]
                labels = ([-100] * len(p_ids) + c_ids)[:seq_len]
            input_ids_all.append(ids)
            labels_all.append(labels)
        return {"input_ids": input_ids_all, "labels": labels_all}

    from datasets import Dataset as HFDataset

    train_ds = HFDataset.from_dict({
        "prompt": [e[0] for e in examples],
        "completion": [e[1] for e in examples],
    }).map(tokenize, batched=True, remove_columns=["prompt", "completion"], desc=None)

    # Sequence packing (full-text examples only): concatenating short examples into seq_len
    # blocks removes almost all padding waste, usually the single biggest training speedup.
    all_plain = all(e[1] is None for e in examples)
    if spec.get("packing", True) and all_plain and examples:
        stream: list[int] = []
        for ids in train_ds["input_ids"]:
            stream.extend(ids)
            stream.append(tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0)
        blocks = [stream[i:i + seq_len] for i in range(0, len(stream), seq_len) if stream[i:i + seq_len]]
        train_ds = HFDataset.from_dict({
            "input_ids": blocks, "labels": [list(b) for b in blocks],
            "length": [len(b) for b in blocks]})
        emit({"event": "progress", "phase": "dataset",
              "message": f"Packed {len(examples)} examples into {len(blocks)} blocks of {seq_len} tokens"})
    else:
        train_ds = train_ds.add_column("length", [len(ids) for ids in train_ds["input_ids"]])
    total_steps = max(1, -(-len(examples) * 1 // max(1, int(spec.get("batch_size") or 1)
                                                      * int(spec.get("grad_accum") or 1))))
    total_steps = int(total_steps * float(spec.get("epochs") or 1)) or 1

    bf16_ok = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    torch_dtype = torch.bfloat16 if bf16_ok else torch.float16
    if method == "qlora" and not torch.cuda.is_available():
        emit({"event": "progress", "phase": "loading",
              "message": "QLoRA needs a CUDA GPU; falling back to plain LoRA on this machine"})
        method = "lora"
        spec["method"] = "lora"
    if model is None:
        import importlib.util

        sm = None
        if torch.cuda.is_available():
            major, minor = torch.cuda.get_device_capability()
            sm = major * 10 + minor
        load_kwargs: dict = {"trust_remote_code": bool(spec.get("trust_remote_code")),
                             "attn_implementation": _attn_implementation(
                                 sm, importlib.util.find_spec("flash_attn") is not None)}
        if method == "qlora":
            from transformers import BitsAndBytesConfig

            load_kwargs.update(torch_dtype=torch_dtype, quantization_config=BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch_dtype,
                bnb_4bit_use_double_quant=True), device_map="auto")
        else:
            load_kwargs["torch_dtype"] = torch_dtype
            if torch.cuda.is_available():
                load_kwargs["device_map"] = "auto"
        emit({"event": "progress", "phase": "loading", "message": f"Loading {base} ({method})"})
        model = AutoModelForCausalLM.from_pretrained(base, **load_kwargs)
        if method in ("lora", "qlora"):
            from peft import LoraConfig, get_peft_model

            model.config.use_cache = False
            model = get_peft_model(model, LoraConfig(
                r=int(spec.get("rank") or 16), lora_alpha=int(spec.get("alpha") or 32),
                lora_dropout=float(spec.get("dropout") or 0.05), target_modules="all-linear",
                task_type="CAUSAL_LM"))
            model.print_trainable_parameters()

    class Progress(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kw):
            emit({"event": "log", "step": state.global_step, "total": state.max_steps or total_steps,
                  "loss": (logs or {}).get("loss"), "epoch": (logs or {}).get("epoch")})

        def on_step_end(self, args, state, control, **kw):
            if state.global_step % 5 == 0 or state.global_step == state.max_steps:
                emit({"event": "progress", "step": state.global_step, "total": state.max_steps or total_steps})

    args = TrainingArguments(
        output_dir=str(out_dir / "checkpoints"),
        per_device_train_batch_size=int(spec.get("batch_size") or 1),
        gradient_accumulation_steps=int(spec.get("grad_accum") or 1),
        num_train_epochs=float(spec.get("epochs") or 1),
        learning_rate=float(spec.get("lr") or 1e-4),
        lr_scheduler_type=spec.get("scheduler") or "cosine",
        warmup_ratio=float(spec.get("warmup_ratio") or 0.03),
        logging_steps=5, save_strategy="steps" if spec.get("save_checkpoints", True) else "no",
        save_steps=int(spec.get("save_steps") or 50), save_total_limit=2,
        report_to=[], disable_tqdm=True,
        bf16=bf16_ok, fp16=torch.cuda.is_available() and not bf16_ok,
        seed=int(spec.get("seed") or 42),
        gradient_checkpointing=bool(spec.get("gradient_checkpointing", method == "qlora")),
        optim=spec.get("optimizer") or "adamw_torch",
        group_by_length=bool(spec.get("group_by_length", True)), length_column_name="length",
        torch_compile=bool(spec.get("torch_compile")),
    )
    trainer = Trainer(model=model, args=args, train_dataset=train_ds,
                      data_collator=lambda feats: _collate(feats, tokenizer.pad_token_id),
                      callbacks=[Progress()])
    emit({"event": "progress", "phase": "training", "message": f"Training {len(examples)} examples"})
    trainer.train(resume_from_checkpoint=spec.get("resume_checkpoint") or False)

    result: dict = {"rows": len(examples)}
    fmt = spec.get("output_format") or "adapter"
    if method in ("lora", "qlora") and fmt == "adapter":
        target = out_dir / "adapter"
        model.save_pretrained(str(target))
        tokenizer.save_pretrained(str(target))
        result["output_dir"] = str(target)
    else:
        final = model
        if method in ("lora", "qlora"):
            final = model.merge_and_unload()
        merged = out_dir / "merged"
        final.save_pretrained(str(merged), safe_serialization=True)
        tokenizer.save_pretrained(str(merged))
        result["output_dir"] = str(merged)
        if fmt == "gguf":
            quant = spec.get("quant") or "Q4_K_M"
            out_gguf = out_dir / f"model-{quant}.gguf"
            _quantize(spec.get("convert_script"), spec["quantize_binary"], str(merged), None,
                      str(out_gguf), quant, sys.executable)
            result["output_gguf"] = str(out_gguf)
    emit({"event": "done", **result})
    return result


def _collate(features, pad_id):
    import torch

    maxlen = max(len(f["input_ids"]) for f in features)
    input_ids, labels, attn = [], [], []
    for f in features:
        ids, lab = f["input_ids"], f["labels"]
        pad = maxlen - len(ids)
        input_ids.append(ids + [pad_id] * pad)
        labels.append(lab + [-100] * pad)
        attn.append([1] * len(ids) + [0] * pad)
    return {"input_ids": torch.tensor(input_ids), "labels": torch.tensor(labels),
            "attention_mask": torch.tensor(attn)}


def row_to_text(row: dict) -> str:
    """Flatten one dataset row into plain training text (for llama-finetune's text dataset)."""
    if isinstance(row.get("messages"), list):
        lines = []
        for m in row["messages"]:
            if isinstance(m, dict):
                content = m.get("content")
                text = content if isinstance(content, str) else " ".join(
                    p.get("text", "") for p in (content or []) if isinstance(p, dict))
                lines.append(f"{m.get('role', 'user')}: {text}")
        return "\n".join(lines)
    if "prompt" in row and ("completion" in row or "response" in row or "output" in row):
        return f"{row.get('prompt') or ''}{row.get('completion') or row.get('response') or row.get('output') or ''}"
    if "instruction" in row:
        text = str(row.get("instruction") or "")
        if row.get("input"):
            text += "\n" + str(row["input"])
        return text + "\n" + str(row.get("output") or row.get("response") or "")
    if isinstance(row.get("text"), str):
        return row["text"]
    for value in row.values():
        if isinstance(value, str) and value.strip():
            return value
    return ""


def _dataset_entries(spec: dict) -> list[dict]:
    raw = spec.get("datasets") or ([spec["dataset"]] if spec.get("dataset") else [])
    return [e for e in raw if isinstance(e, dict)]


def _load_datasets(spec: dict) -> list:
    """Load each configured dataset (HF or JSONL), apply max-rows limit and repeat weight.

    Datasets are kept separate so different schemas (messages vs text vs prompt/completion)
    never break a multi-dataset run; examples are merged and shuffled after extraction.
    """
    from datasets import load_dataset

    parts = []
    for entry in _dataset_entries(spec):
        try:
            if entry.get("kind") == "file" or (entry.get("path") and not entry.get("id")):
                ds = load_dataset("json", data_files=entry["path"], split="train")
            else:
                try:
                    ds = load_dataset(entry["id"], entry.get("name") or None, split=entry.get("split") or "train")
                except Exception:  # noqa: BLE001 - retry with explicit default config
                    try:
                        ds = load_dataset(entry["id"], "default", split=entry.get("split") or "train")
                    except Exception:
                        import json as _json
                        import urllib.request as _url
                        url = f"https://datasets-server.huggingface.co/splits?dataset={entry['id']}"
                        with _url.urlopen(_url.Request(url, headers={"User-Agent": "kaggleui"}), timeout=20) as resp:
                            cfg = (_json.load(resp).get("splits") or [{}])[0].get("config") or "default"
                        ds = load_dataset(entry["id"], cfg, split=entry.get("split") or "train")
        except Exception as exc:
            raise RuntimeError(f"Couldn't load dataset {entry.get('id') or entry.get('path')}: {exc}") from exc
        limit = int(entry.get("limit") or 0)
        if 0 < limit < len(ds):
            ds = ds.select(range(limit))
            emit({"event": "progress", "phase": "dataset",
                  "message": f"Using first {limit:,} rows of {entry.get('id') or entry.get('path')}"})
        parts.extend([ds] * max(1, int(entry.get("repeat") or 1)))
    if not parts:
        raise RuntimeError("no datasets configured")
    return parts


def run_prep_text(spec: dict) -> dict:
    """Load a HF dataset / JSONL file and write one plain-text training file for llama-finetune."""
    texts = []
    for ds in _load_datasets(spec):
        texts.extend(t for t in (row_to_text(row) for row in ds) if t.strip())
    if not texts:
        raise RuntimeError("Dataset produced no usable text (need text, prompt/completion, "
                           "instruction/output, or messages columns)")
    out = Path(spec["output_path"])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n\n".join(texts) + "\n", encoding="utf-8")
    emit({"event": "dataset", "rows": len(texts)})
    emit({"event": "done", "text_path": str(out), "rows": len(texts)})
    return {"text_path": str(out), "rows": len(texts)}


# -- GGUF (F16) -> Hugging Face safetensors conversion ------------------------------------------


def map_tensor_name(name: str) -> str:
    """GGUF tensor name -> Hugging Face state-dict name (llama/qwen family layout)."""
    import re

    if name == "token_embd.weight":
        return "model.embed_tokens.weight"
    if name == "output_norm.weight":
        return "model.norm.weight"
    if name == "output.weight":
        return "lm_head.weight"
    m = re.match(r"blk\.(\d+)\.(.+)$", name)
    if not m:
        raise RuntimeError(f"Unsupported GGUF tensor {name!r} (vision/mmproj tensors are not trainable text weights)")
    i, rest = m.group(1), m.group(2)
    table = {
        "attn_norm.weight": f"model.layers.{i}.input_layernorm.weight",
        "ffn_norm.weight": f"model.layers.{i}.post_attention_layernorm.weight",
        "attn_q.weight": f"model.layers.{i}.self_attn.q_proj.weight",
        "attn_k.weight": f"model.layers.{i}.self_attn.k_proj.weight",
        "attn_v.weight": f"model.layers.{i}.self_attn.v_proj.weight",
        "attn_output.weight": f"model.layers.{i}.self_attn.o_proj.weight",
        "attn_q_norm.weight": f"model.layers.{i}.self_attn.q_norm.weight",
        "attn_k_norm.weight": f"model.layers.{i}.self_attn.k_norm.weight",
        "ffn_gate.weight": f"model.layers.{i}.mlp.gate_proj.weight",
        "ffn_up.weight": f"model.layers.{i}.mlp.up_proj.weight",
        "ffn_down.weight": f"model.layers.{i}.mlp.down_proj.weight",
    }
    if rest not in table:
        raise RuntimeError(f"Unsupported GGUF tensor {name!r}")
    return table[rest]


ARCH_MAP = {
    "llama": ("llama", "LlamaForCausalLM"),
    "qwen2": ("qwen2", "Qwen2ForCausalLM"),
    "qwen3": ("qwen3", "Qwen3ForCausalLM"),
    "qwen": ("qwen2", "Qwen2ForCausalLM"),
    "qwen35": ("qwen3_5_text", "Qwen3_5ForCausalLM"),
}


def _qwen35_config(get, arch: str, vocab_size: int) -> dict:
    """Hybrid full-attention + gated linear-attention (SSM) config derived from GGUF metadata."""
    layers = int(get(f"{arch}.block_count", 0) or 0)
    interval = int(get(f"{arch}.full_attention_interval", 4) or 4)
    key_length = int(get(f"{arch}.attention.key_length", 0) or 0)
    section = get(f"{arch}.rope.dimension_sections") or [11, 11, 10]
    rope_dim = int(get(f"{arch}.rope.dimension_count", 64) or 64)
    partial = round(rope_dim / key_length, 6) if key_length else 0.25
    layer_types = ["full_attention" if (i + 1) % interval == 0 else "linear_attention" for i in range(layers)]
    return {
        "architectures": ["Qwen3_5ForCausalLM"],
        "model_type": "qwen3_5_text",
        "hidden_size": int(get(f"{arch}.embedding_length", 0) or 0),
        "intermediate_size": int(get(f"{arch}.feed_forward_length", 0) or 0),
        "num_hidden_layers": layers,
        "num_attention_heads": int(get(f"{arch}.attention.head_count", 1) or 1),
        "num_key_value_heads": int(get(f"{arch}.attention.head_count_kv", 1) or 1),
        "head_dim": key_length or int(get(f"{arch}.attention.rope.dimension_count", 128) or 128),
        "vocab_size": int(vocab_size),
        "max_position_embeddings": int(get(f"{arch}.context_length", 32768) or 32768),
        "rms_norm_eps": float(get(f"{arch}.attention.layer_norm_rms_epsilon", 1e-6) or 1e-6),
        "hidden_act": "silu",
        "attention_bias": False,
        "attention_dropout": 0.0,
        "attn_output_gate": True,
        "output_gate_type": "swish",
        "partial_rotary_factor": partial,
        "rope_parameters": {"mrope_interleaved": True, "mrope_section": list(section)[:3],
                            "partial_rotary_factor": partial, "rope_theta": float(get(f"{arch}.attention.rope.freq_base", 10000000.0) or 10000000.0),
                            "rope_type": "default"},
        "full_attention_interval": interval,
        "layer_types": layer_types,
        "linear_conv_kernel_dim": int(get(f"{arch}.ssm.conv_kernel", 4) or 4),
        "linear_key_head_dim": int(get(f"{arch}.ssm.state_size", 128) or 128),
        "linear_value_head_dim": int(get(f"{arch}.ssm.state_size", 128) or 128),
        "linear_num_key_heads": int(get(f"{arch}.ssm.group_count", 16) or 16),
        "linear_num_value_heads": int(get(f"{arch}.ssm.time_step_rank", 48) or 48),
        "mamba_ssm_dtype": "float32",
        "tie_word_embeddings": False,
        "use_cache": True,
        "dtype": "bfloat16",
        "torch_dtype": "bfloat16",
    }


def build_config_dict(meta: dict, arch: str, vocab_size: int) -> dict:
    """Minimal HF config.json contents derived from GGUF metadata."""
    if arch not in ARCH_MAP:
        raise RuntimeError(f"Unsupported GGUF architecture {arch!r} for conversion; "
                           f"supported: {', '.join(ARCH_MAP)}")

    def get(key, default=None):
        return meta.get(key, default)

    if arch == "qwen35":
        cfg = _qwen35_config(get, arch, vocab_size)
        if not cfg["hidden_size"] or not cfg["num_hidden_layers"]:
            raise RuntimeError(f"GGUF metadata for {arch!r} is missing embedding_length/block_count")
        return cfg
    model_type, architecture = ARCH_MAP[arch]

    cfg: dict = {
        "architectures": [architecture],
        "model_type": model_type,
        "hidden_size": int(get(f"{arch}.embedding_length", 0) or 0),
        "intermediate_size": int(get(f"{arch}.feed_forward_length", 0) or 0),
        "num_hidden_layers": int(get(f"{arch}.block_count", 0) or 0),
        "num_attention_heads": int(get(f"{arch}.attention.head_count", 1) or 1),
        "num_key_value_heads": int(get(f"{arch}.attention.head_count_kv", get(f"{arch}.attention.head_count", 1)) or 1),
        "vocab_size": int(vocab_size),
        "max_position_embeddings": int(get(f"{arch}.context_length", 2048) or 2048),
        "rms_norm_eps": float(get(f"{arch}.attention.layer_norm_rms_epsilon", 1e-5) or 1e-5),
        "rope_theta": float(get(f"{arch}.attention.rope.freq_base", 10000.0) or 10000.0),
        "tie_word_embeddings": True,
        "torch_dtype": "bfloat16",
    }
    head_dim = get(f"{arch}.attention.rope.dimension_count")
    if head_dim:
        cfg["head_dim"] = int(head_dim)
    sliding = get(f"{arch}.attention.sliding_window")
    if sliding:
        cfg["sliding_window"] = int(sliding)
        cfg["use_sliding_window"] = False
    scaling_type = get(f"{arch}.rope.scaling.type")
    scaling_factor = get(f"{arch}.rope.scaling.factor")
    if scaling_type and str(scaling_type) not in ("none", "None") and scaling_factor:
        cfg["rope_scaling"] = {"type": str(scaling_type), "factor": float(scaling_factor)}
    if not cfg["hidden_size"] or not cfg["num_hidden_layers"]:
        raise RuntimeError(f"GGUF metadata for {arch!r} is missing embedding_length/block_count")
    return cfg


def _as_str_list(value) -> list[str]:
    out = []
    for item in value or []:
        if isinstance(item, bytes):
            out.append(item.decode("utf-8", "surrogateescape"))
        elif isinstance(item, (list, tuple)):
            out.append(bytes(item).decode("utf-8", "surrogateescape"))
        else:
            out.append(str(item))
    return out


def tensor_to_numpy(tensor, dequantize_fn=None):
    """Exact quantized values expanded in memory (the base the adapter trains against).

    F16/F32 tensors pass through; quantized tensors go through gguf-py's dequantize
    (Q4/Q8/IQ/MXFP4…), i.e. the identical values llama.cpp computes with — the GGUF file
    itself is never converted or modified. Raises RuntimeError for unsupported types.
    """
    import numpy as np

    ttype = tensor.tensor_type
    name = str(getattr(ttype, "name", ttype)).upper()
    if name in ("F16", "F32", "BF16", "F64", "I8", "I16"):
        arr = np.asarray(tensor.data)
    else:
        if dequantize_fn is None:
            raise RuntimeError(f"UNSUPPORTED_TENSOR_TYPE:{name}")
        arr = dequantize_fn(np.asarray(tensor.data), ttype)
    expected = tuple(int(d) for d in tensor.shape)
    if arr.size == int(np.prod(expected)):
        arr = arr.reshape(expected)
    return arr


def run_gguf_to_hf(spec: dict) -> dict:
    """Convert a GGUF into a trainable HF safetensors dir (quantized values expanded in memory)."""
    import sys as _sys

    _sys.path.insert(0, spec["gguf_py_dir"])
    import gguf  # noqa: PLC0415  (vendored in the llama.cpp clone)
    import gguf.quants as gguf_quants  # noqa: PLC0415
    import numpy as np
    import torch
    from safetensors.torch import save_file
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    reader = gguf.GGUFReader(spec["gguf_path"])

    def field(key):
        f = reader.get_field(key)
        if f is None:
            return None
        try:
            value = f.contents()
        except Exception:  # noqa: BLE001
            return None
        if isinstance(value, list) and len(value) == 1 and not isinstance(value[0], (list, bytes)):
            return value[0]
        return value

    arch = str(field("general.architecture") or "")
    tokens_raw = field("tokenizer.ggml.tokens") or []
    tokens = _as_str_list(tokens_raw)
    merges_raw = field("tokenizer.ggml.merges") or []
    merges = _as_str_list(merges_raw)
    if not tokens:
        raise RuntimeError("GGUF has no tokenizer tokens to rebuild")
    if not merges:
        raise RuntimeError("Only BPE (gpt2-style) GGUF tokenizers can be rebuilt; this GGUF uses a "
                           "SentencePiece tokenizer. Use the safetensors twin or llama.cpp native training.")
    meta = {k: field(k) for k in reader.fields.keys()}
    config = build_config_dict(meta, arch, len(tokens))

    out_dir = Path(spec["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    # Stream tensors into ~4 GB safetensors shards so peak RAM stays bounded.
    shard_bytes = 4 * 1024 ** 3
    shard_state: dict = {}
    shard_size = 0
    shard_index = 0
    weight_map: dict[str, str] = {}
    total_size = 0

    def flush():
        nonlocal shard_state, shard_size, shard_index
        if not shard_state:
            return
        shard_index += 1
        # Temp names while sharding; renamed to model[.safetensors] once the count is known.
        fname = f"shard-{shard_index:03d}.safetensors"
        save_file(shard_state, str(out_dir / fname), metadata={"format": "pt"})
        for key in shard_state:
            weight_map[key] = fname
        shard_state = {}
        shard_size = 0

    for tensor in reader.tensors:
        hf_name = map_tensor_name(tensor.name)
        arr = tensor_to_numpy(tensor, gguf_quants.dequantize)
        weight = torch.from_numpy(np.array(arr, copy=False)).to(torch.bfloat16)
        nbytes = weight.numel() * 2
        if shard_state and shard_size + nbytes > shard_bytes:
            flush()
        shard_state[hf_name] = weight
        shard_size += nbytes
        total_size += nbytes
    flush()
    if shard_index == 1:
        (out_dir / "shard-001.safetensors").rename(out_dir / "model.safetensors")
        weight_map = {k: "model.safetensors" for k in weight_map}
    else:
        shards = sorted(p.name for p in out_dir.glob("shard-*.safetensors"))
        for i, name in enumerate(shards, 1):
            new = f"model-{i:05d}-of-{len(shards):05d}.safetensors"
            (out_dir / name).rename(out_dir / new)
            for k, v in list(weight_map.items()):
                if v == name:
                    weight_map[k] = new
        (out_dir / "model.safetensors.index.json").write_text(json.dumps(
            {"metadata": {"total_size": total_size}, "weight_map": weight_map}, indent=2))
    (out_dir / "config.json").write_text(json.dumps(config, indent=2))
    bos_id, eos_id = field("tokenizer.ggml.bos_token_id"), field("tokenizer.ggml.eos_token_id")
    (out_dir / "generation_config.json").write_text(json.dumps(
        {"bos_token_id": bos_id, "eos_token_id": eos_id, "pad_token_id": eos_id}, indent=2))

    vocab = {tok: i for i, tok in enumerate(tokens)}
    merge_pairs = [tuple(m.split(" ", 1)) for m in merges if " " in m]
    tok = Tokenizer(models.BPE(vocab=vocab, merges=merge_pairs, byte_fallback=False))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    hf_tok = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        bos_token=tokens[int(bos_id)] if bos_id is not None and int(bos_id) < len(tokens) else None,
        eos_token=tokens[int(eos_id)] if eos_id is not None and int(eos_id) < len(tokens) else None,
        pad_token=tokens[int(eos_id)] if eos_id is not None and int(eos_id) < len(tokens) else None)
    hf_tok.save_pretrained(str(out_dir))
    emit({"event": "done", "output_dir": str(out_dir), "arch": arch, "tensors": len(weight_map)})
    return {"output_dir": str(out_dir)}


def main(argv: list[str] | None = None) -> int:
    argv = argv if argv is not None else sys.argv[1:]
    spec = json.loads(Path(argv[0]).read_text())
    try:
        if spec.get("kind") == "quantize":
            run_quantize(spec)
        elif spec.get("kind") == "prep_text":
            run_prep_text(spec)
        elif spec.get("kind") == "gguf_to_hf":
            run_gguf_to_hf(spec)
        else:
            run_finetune(spec)
        return 0
    except Exception as exc:  # noqa: BLE001 - worker reports and exits nonzero
        import traceback

        traceback.print_exc()
        emit({"event": "error", "message": f"{type(exc).__name__}: {exc}"})
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

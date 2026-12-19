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
    r = subprocess.run([quantize_binary, gguf, out_gguf, quant])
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


def _examples(ds, tokenizer) -> list[tuple[str, str | None]]:
    cols = set(ds.column_names)
    out: list[tuple[str, str | None]] = []
    for row in ds:
        if "messages" in cols and isinstance(row.get("messages"), list):
            text = tokenizer.apply_chat_template(row["messages"], tokenize=False, add_generation_prompt=False)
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
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainerCallback, TrainingArguments

    base = spec["base_model"]
    method = spec.get("method", "lora")
    seq_len = int(spec.get("seq_len") or 2048)
    out_dir = Path(spec["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    emit({"event": "progress", "phase": "dataset", "message": f"Loading dataset {spec['dataset']}"})
    ds_spec = spec["dataset"]
    if ds_spec.get("kind") == "file":
        ds = load_dataset("json", data_files=ds_spec["path"], split="train")
    else:
        ds = load_dataset(ds_spec["id"], ds_spec.get("name") or None, split=ds_spec.get("split") or "train")
    emit({"event": "dataset", "rows": len(ds)})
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
    examples = _examples(ds, tokenizer)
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
                c_ids = tokenizer(completion, add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]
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
            stream.append(tokenizer.eos_token_id)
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
    if model is None:
        load_kwargs: dict = {"trust_remote_code": bool(spec.get("trust_remote_code")),
                             "attn_implementation": "sdpa"}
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
            if spec.get("gradient_checkpointing"):
                model.gradient_checkpointing_enable()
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
        logging_steps=5, save_strategy="no", report_to=[], disable_tqdm=True,
        bf16=bf16_ok, fp16=torch.cuda.is_available() and not bf16_ok,
        seed=int(spec.get("seed") or 42),
        gradient_checkpointing=bool(spec.get("gradient_checkpointing")) and method == "full",
        optim=spec.get("optimizer") or "adamw_torch",
        group_by_length=bool(spec.get("group_by_length", True)), length_column_name="length",
    )
    trainer = Trainer(model=model, args=args, train_dataset=train_ds,
                      data_collator=lambda feats: _collate(feats, tokenizer.pad_token_id),
                      callbacks=[Progress()])
    emit({"event": "progress", "phase": "training", "message": f"Training {len(examples)} examples"})
    trainer.train()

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


def main(argv: list[str] | None = None) -> int:
    argv = argv if argv is not None else sys.argv[1:]
    spec = json.loads(Path(argv[0]).read_text())
    try:
        if spec.get("kind") == "quantize":
            run_quantize(spec)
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

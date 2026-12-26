"""Decode verified GGUF packed tensors directly into HF safetensors for compensation training.

Uses only :mod:`kaggleui.lowbit` codecs — no gguf-py, no Prism-specific libraries, no
expanded FP GGUF intermediate. Tensor roles are detected by architecture-independent
naming patterns; unknown/custom quantization formats are refused before any work.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from .codecs import UnsupportedFormat, decode_tensor
from .gguf import read_gguf
from .router import select_training_base


def map_tensor_name(name: str) -> str | None:
    """Architecture-independent GGUF tensor name -> HF linear/embedding role mapping."""
    import re

    table = {
        "token_embd.weight": "model.embed_tokens.weight",
        "output_norm.weight": "model.norm.weight",
        "output.weight": "lm_head.weight",
    }
    if name in table:
        return table[name]
    m = re.match(r"blk\.(\d+)\.(.+)$", name)
    if not m:
        return None
    i, rest = m.group(1), m.group(2)
    roles = {
        "attn_norm.weight": f"model.layers.{i}.input_layernorm.weight",
        "post_attention_norm.weight": f"model.layers.{i}.post_attention_layernorm.weight",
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
        # hybrid linear-attention (qwen35) tensors
        "attn_qkv.weight": f"model.layers.{i}.linear_attn.in_proj_qkv.weight",
        "attn_gate.weight": f"model.layers.{i}.linear_attn.in_proj_z.weight",
        "ssm_alpha.weight": f"model.layers.{i}.linear_attn.in_proj_a.weight",
        "ssm_beta.weight": f"model.layers.{i}.linear_attn.in_proj_b.weight",
        "ssm_conv1d.weight": f"model.layers.{i}.linear_attn.conv1d.weight",
        "ssm_dt.bias": f"model.layers.{i}.linear_attn.dt_bias",
        "ssm_a": f"model.layers.{i}.linear_attn.A_log",
        "ssm_norm.weight": f"model.layers.{i}.linear_attn.norm.weight",
        "ssm_out.weight": f"model.layers.{i}.linear_attn.out_proj.weight",
    }
    return roles.get(rest)


def decode_gguf_to_hf(gguf_path: str | Path, out_dir: str | Path,
                      on_line=lambda _line: None) -> dict:
    """Decode verified packed weights straight into sharded safetensors + HF config/tokenizer."""
    from ..train.worker import _as_str_list, build_config_dict, emit

    path = Path(gguf_path)
    out = Path(out_dir)
    header = read_gguf(path)
    decision = select_training_base(header)
    if not decision["supported"]:
        raise UnsupportedFormat(decision["reason"])
    arch = header.architecture or ""
    meta = {k: header.metadata.get(k) for k in header.metadata}
    tokens = _as_str_list(header.metadata.get("tokenizer.ggml.tokens"))
    merges = _as_str_list(header.metadata.get("tokenizer.ggml.merges"))
    if not tokens or not merges:
        raise RuntimeError("Only GGUFs with BPE tokenizer metadata can be staged for HF training")
    config = build_config_dict(meta, arch, len(tokens))

    out.mkdir(parents=True, exist_ok=True)
    state: dict[str, np.ndarray] = {}
    shard = 0
    shard_size = 0
    weight_map: dict[str, str] = {}
    total_size = 0
    max_shard = 4 * 1024 ** 3
    skipped: set[str] = set()

    def flush() -> None:
        nonlocal state, shard, shard_size
        if not state:
            return
        shard += 1
        fname = "model.safetensors" if shard == 1 else f"model-{shard:05d}.safetensors"
        try:
            import torch
            from safetensors.torch import save_file

            save_file({k: torch.from_numpy(v) for k, v in state.items()}, str(out / fname),
                      metadata={"format": "pt"})
        except ImportError:
            np.savez(out / (fname + ".npz"), **state)
            fname += ".npz"
        for k in state:
            weight_map[k] = fname
        state, shard_size = {}, 0

    with path.open("rb") as f:
        for tensor in header.tensors:
            hf_name = map_tensor_name(tensor.name)
            if hf_name is None or tensor.n_bytes == 0:
                skipped.add(tensor.name)
                continue
            if tensor.type_id not in __import__("kaggleui.lowbit.codecs", fromlist=["TYPE_ID_TO_FORMAT"]).TYPE_ID_TO_FORMAT:
                raise UnsupportedFormat(f"tensor {tensor.name} uses unknown/custom type id {tensor.type_id}")
            f.seek(header.data_offset + tensor.offset)
            raw = f.read(tensor.n_bytes)
            arr = decode_tensor(raw, tensor.shape, tensor.type_id)
            if hf_name.endswith("linear_attn.conv1d.weight"):
                # GGUF (kernel, channels) -> torch Conv1d (channels, 1, kernel)
                arr = np.ascontiguousarray(arr.T[:, None, :])
            elif arr.ndim == 2:
                # GGUF stores linear/embedding matrices as (in, out); HF expects (out, in).
                arr = np.ascontiguousarray(arr.T)
            nbytes = arr.size * 2  # bfloat16 staging
            if state and shard_size + nbytes > max_shard:
                flush()
            state[hf_name] = arr.astype(np.float32)
            shard_size += nbytes
            total_size += nbytes
    flush()
    if shard > 1:
        (out / "model.safetensors.index.json").write_text(json.dumps(
            {"metadata": {"total_size": total_size}, "weight_map": weight_map}, indent=2))
    (out / "config.json").write_text(json.dumps(config, indent=2))
    eos = header.metadata.get("tokenizer.ggml.eos_token_id")
    bos = header.metadata.get("tokenizer.ggml.bos_token_id")
    (out / "generation_config.json").write_text(json.dumps(
        {"eos_token_id": eos, "bos_token_id": bos, "pad_token_id": eos}, indent=2))
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    vocab = {tok: i for i, tok in enumerate(tokens)}
    tok = Tokenizer(models.BPE(vocab=vocab, merges=[tuple(m.split(" ", 1)) for m in merges if " " in m]))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    PreTrainedTokenizerFast(tokenizer_object=tok,
                            eos_token=tokens[int(eos)] if eos is not None and int(eos) < len(tokens) else None,
                            bos_token=tokens[int(bos)] if bos is not None and int(bos) < len(tokens) else None,
                            pad_token=tokens[int(eos)] if eos is not None and int(eos) < len(tokens) else None
                            ).save_pretrained(str(out))
    on_line(f"Decoded {len(weight_map)} verified low-bit tensors (formats: "
            f"{', '.join(decision['formats'])}) into training staging; skipped {len(skipped)} non-linear tensors")
    emit({"event": "done", "output_dir": str(out), "arch": arch, "tensors": len(weight_map)})
    return {"output_dir": str(out), "tensors": len(weight_map), "formats": decision["formats"]}


if __name__ == "__main__":
    decode_gguf_to_hf(sys.argv[1], sys.argv[2])

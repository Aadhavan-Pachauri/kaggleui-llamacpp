"""TrainManager: fine-tune and quantize jobs as supervised worker subprocesses."""

from __future__ import annotations

import asyncio
import json
import os
import re
import time
import uuid
from collections import deque
from pathlib import Path
from typing import TYPE_CHECKING

import httpx

from .. import suspend as suspend_mod
from ..catalog import hf
from ..engines import llamacpp
from ..engines.context import EngineContext
from ..engines.download import hf_download, repo_files
from ..engines.install import ensure_venv, pip_install, worker_pythonpath
from ..proc import ManagedProcess, run_cmd
from .estimate import ALL_QUANT_TARGETS, METHODS

if TYPE_CHECKING:
    from ..server.state import AppState

TRAIN_PACKAGES = [
    "torch", "transformers>=4.44", "accelerate>=0.33", "datasets>=2.21", "peft>=0.12",
    "huggingface_hub>=0.24", "safetensors", "sentencepiece", "numpy",
    "bitsandbytes>=0.43; sys_platform != 'darwin'",
]

_QUANT_TAIL_RE = re.compile(r"[-_](?:I?Q\d.*|PTQ\d.*|PQ\d.*|MXFP4.*|F16|BF16)$", re.I)
_GGUF_SUFFIX_RE = re.compile(r"[-_]gguf$", re.I)


def stem_name(ref: str) -> str:
    """Model name used to look for a safetensors twin: owner/quant/GGUF suffixes stripped."""
    name = Path(ref).name
    if name.lower().endswith(".gguf"):
        name = name[:-5]
    name = _QUANT_TAIL_RE.sub("", name)
    name = _GGUF_SUFFIX_RE.sub("", name)
    return name.strip("-_ ")


def _name_tokens(name: str) -> set[str]:
    return {t for t in re.split(r"[^a-z0-9]+", name.lower()) if t and t != "gguf"}


def _token_score(a: str, b: str) -> float:
    ta, tb = _name_tokens(a), _name_tokens(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def _prefer_gguf(groups: list[dict]) -> dict | None:
    """Best GGUF file to dequantize from: highest fidelity first. PTQ1_0 last — the Prism
    quantizer refuses to requantize *from* ptq1_0, so it is only usable when nothing else exists."""
    if not groups:
        return None
    order = ["F16", "Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "IQ4_XS", "Q3_K_M", "Q2_K", "PQ2_0", "PTQ1_0"]
    by_quant = {g["quant"].upper(): g for g in groups}
    for quant in order:
        if quant in by_quant:
            return by_quant[quant]
    return max(groups, key=lambda g: g.get("size") or 0)


def normalize_datasets(body: dict) -> list[dict]:
    """Training datasets from a request body: `datasets` list (multi) or legacy single `dataset`."""
    raw = body.get("datasets")
    if isinstance(raw, list) and raw:
        out = []
        for entry in raw:
            if not isinstance(entry, dict):
                continue
            path = str(entry.get("path") or "").strip()
            did = str(entry.get("id") or entry.get("dataset_id") or "").strip()
            repeat = max(1, int(entry.get("repeat") or 1))
            if path and not did:
                out.append({"kind": "file", "path": path, "repeat": repeat})
            elif did:
                out.append({"kind": "hf", "id": did, "name": entry.get("name"),
                            "split": entry.get("split") or "train", "repeat": repeat})
        return out
    dataset = body.get("dataset") if isinstance(body.get("dataset"), dict) else {}
    ds_id = str(dataset.get("id") or body.get("dataset_id") or "").strip()
    ds_path = str(dataset.get("path") or body.get("dataset_path") or "").strip()
    if ds_path and not ds_id:
        return [{"kind": "file", "path": ds_path, "repeat": 1}]
    if ds_id:
        return [{"kind": "hf", "id": ds_id, "name": dataset.get("name"),
                 "split": dataset.get("split") or body.get("split") or "train", "repeat": 1}]
    return []


class _NativeTooBig(RuntimeError):
    """Native llama-finetune would not fit in RAM; auto mode falls back to the dequantize path."""


_QUANT_TOKEN_RE = re.compile(r"(?:^|[-_])(?:I?Q\d|PTQ\d|PQ\d|MXFP4)", re.I)


def _is_quantized_gguf_name(name: str) -> bool:
    return bool(_QUANT_TOKEN_RE.search(name))


def build_native_cmd(binary: str, model: str, data_file: str, out_file: str, *, epochs: float = 1,
                     lr: float | None = None, seq_len: int = 2048, batch_size: int = 1,
                     n_gpu_layers: int = 999, optimizer: str = "adamw") -> list[str]:
    """llama-finetune command line (flags verified against llama.cpp's common arg parser)."""
    ubatch = max(32, min(512, int(seq_len)))
    cmd = [binary, "--model", str(model), "--file", str(data_file), "-o", str(out_file),
           "-ngl", str(int(n_gpu_layers)), "-c", str(int(seq_len)),
           "-b", str(int(seq_len) * max(1, int(batch_size))), "-ub", str(ubatch),
           "--epochs", str(max(1, int(round(float(epochs))))), "-opt", optimizer, "-val-split", "0"]
    if lr:
        cmd += ["-lr", str(float(lr))]
    return cmd


class TrainManager:
    def __init__(self, state: AppState) -> None:
        self.state = state
        self.jobs: dict[str, dict] = {}
        self._procs: dict[str, ManagedProcess] = {}
        self._logs: dict[str, deque] = {}

    # -- helpers -----------------------------------------------------------------------------

    def _ctx(self, job_id: str) -> EngineContext:
        hw = self.state.probe.snapshot()
        gpus = list(range(len(hw.gpus))) if hw.accelerator == "gpu" else []
        return EngineContext(paths=self.state.paths, dep_id=job_id, served_name="train", gpus=gpus, hw=hw,
                             log=lambda line: self._on_line(job_id, line),
                             progress=lambda *_a: None, internal_key=self.state.auth.internal_key,
                             main_port=self.state.port)

    def _on_line(self, job_id: str, line: str) -> None:
        job = self.jobs.get(job_id)
        if job is None:
            return
        self._logs[job_id].append(line)
        if line.startswith("KUI_JSON "):
            try:
                event = json.loads(line[len("KUI_JSON "):])
            except ValueError:
                return
            job["step"] = event.get("step", job.get("step"))
            job["total_steps"] = event.get("total", job.get("total_steps"))
            if event.get("loss") is not None:
                job["loss"] = event["loss"]
            if event.get("rows"):
                job["rows"] = event["rows"]
            if event.get("output_gguf"):
                job["output_gguf"] = event["output_gguf"]
                job["output"] = event["output_gguf"]
            if event.get("output_dir"):
                job["output"] = event["output_dir"]
            if event.get("phase"):
                job["phase"] = event["phase"]
            if event.get("message"):
                job["message"] = event["message"]
            step, total = job.get("step"), job.get("total_steps")
            if step and total and step > 0:
                job["eta_seconds"] = round((time.time() - job["started_at"]) * (total - step) / step)
        self.state.bus.publish("train", self.public(job))

    def public(self, job: dict) -> dict:
        out = {k: v for k, v in job.items() if k != "spec"}
        total, step = job.get("total_steps"), job.get("step")
        out["progress"] = round(step / total, 4) if total and step else (1.0 if job["status"] == "done" else 0.0)
        out["logs_url"] = f"/_kui/api/train/{job['id']}/logs"
        return out

    def list(self) -> list[dict]:
        return [self.public(j) for j in sorted(self.jobs.values(), key=lambda j: -j["created_at"])]

    def logs(self, job_id: str) -> list[str]:
        return list(self._logs.get(job_id, []))

    async def _python(self, ctx: EngineContext) -> str:
        override = os.environ.get("KAGGLEUI_TRAIN_PYTHON")
        if override:
            return override
        import sys

        if sys.platform == "darwin":
            # torch/transformers are expected in the current environment for local Mac runs.
            try:
                import torch  # noqa: F401

                return sys.executable
            except ImportError:
                pass
        return await ensure_venv(ctx, "train", TRAIN_PACKAGES, label="training (torch, transformers, peft)")

    async def _tools(self, ctx: EngineContext, engine: str) -> tuple[str, str]:
        """(llama-quantize binary, convert_hf_to_gguf.py) for the requested flavour."""
        qbin = await llamacpp.quantize_binary(ctx, engine)
        script = llamacpp.convert_script(ctx)
        if script is None:
            src = ctx.paths.src / "llama.cpp-upstream"
            if not (src / "convert_hf_to_gguf.py").exists():
                ctx.log("Fetching llama.cpp conversion tools")
                rc = await run_cmd(["git", "clone", "--depth", "1",
                                    f"https://github.com/{llamacpp.UPSTREAM_REPO}.git", str(src)], on_line=ctx.log)
                if rc != 0:
                    raise RuntimeError("Couldn't fetch the llama.cpp conversion tools")
            script = str(src / "convert_hf_to_gguf.py")
        return qbin, script

    async def _has_safetensors(self, repo_id: str) -> bool:
        try:
            siblings = await repo_files(repo_id)
        except Exception:  # noqa: BLE001 - probe only
            return False
        return any(s.get("rfilename", "").endswith(".safetensors") for s in siblings)

    async def _find_twin(self, ctx: EngineContext, base: str) -> str | None:
        """Best full-precision (safetensors) Hugging Face repo matching a GGUF reference."""
        stem = stem_name(base)
        if "/" in base and not Path(base).exists():  # same-owner candidate first
            owner = base.split("/", 1)[0]
            same_owner = f"{owner}/{stem}"
            if same_owner != base and await self._has_safetensors(same_owner):
                ctx.log(f"GGUF twin: {same_owner} (same owner)")
                return same_owner
        try:
            async with httpx.AsyncClient(timeout=20) as c:
                r = await c.get("https://huggingface.co/api/models",
                                params={"search": stem, "limit": 30, "sort": "downloads", "direction": -1})
                if r.status_code != 200:
                    return None
                candidates = [d.get("id") for d in r.json() if d.get("id") and d["id"] != base]
        except httpx.HTTPError:
            return None
        scored = sorted(candidates, key=lambda cid: _token_score(stem, cid.split("/")[-1]), reverse=True)
        for cid in scored[:5]:
            if _token_score(stem, cid.split("/")[-1]) < 0.5:
                continue
            if await self._has_safetensors(cid):
                ctx.log(f"GGUF twin: {cid} (safetensors original of {base})")
                return cid
        return None

    async def _resolve_base(self, ctx: EngineContext, base: str) -> str:
        """Training needs safetensors weights: GGUF refs resolve to their full-precision twin."""
        path = Path(base)
        if path.is_dir():
            return base
        if path.is_file() or base.lower().endswith(".gguf"):
            twin = await self._find_twin(ctx, base)
            if twin:
                return twin
            raise RuntimeError(
                f"Couldn't find a safetensors (full-precision) twin for GGUF model {base} on Hugging Face. "
                "Fine-tune its safetensors repo instead (search the same model name without the GGUF quant).")
        fetch_failed = False
        try:
            siblings = await repo_files(base)
        except Exception:  # noqa: BLE001 - repo may not exist, or the network is down
            siblings = []
            fetch_failed = True
        if any(s.get("rfilename", "").endswith(".safetensors") for s in siblings):
            return base
        # No safetensors here (GGUF-only release, missing repo, or unreachable Hub): find the twin.
        twin = await self._find_twin(ctx, base)
        if twin:
            return twin
        if fetch_failed:
            raise RuntimeError(
                f"Couldn't reach Hugging Face repo {base} and found no safetensors twin matching "
                f"{stem_name(base)}. Check the model name and the notebook's Internet setting.")
        raise RuntimeError(
            f"{base} only ships GGUF weights, which can't be fine-tuned directly, and no matching "
            "safetensors repo was found on Hugging Face. Pick the full-precision repo as the base model; "
            "the result can still be quantized back to GGUF (including PQ2_0/PTQ1_0 for PrismML models).")

    async def _is_gguf_ref(self, ctx: EngineContext, base: str, hint: bool) -> bool:
        if hint or base.lower().endswith(".gguf"):
            return True
        path = Path(base)
        if path.is_file():
            return path.suffix.lower() == ".gguf"
        if path.is_dir():
            has_gguf = any(p.suffix.lower() == ".gguf" for p in path.rglob("*.gguf"))
            has_st = any(p.suffix.lower() == ".safetensors" for p in path.rglob("*.safetensors"))
            return has_gguf and not has_st
        try:
            siblings = await repo_files(base)
        except Exception:  # noqa: BLE001
            return False
        names = [s.get("rfilename", "").lower() for s in siblings]
        return any(n.endswith(".gguf") for n in names) and not any(n.endswith(".safetensors") for n in names)

    def _prism_flavor(self, *refs: str) -> str:
        return "llama_cpp_prism" if any(
            hf.is_prism_quant(r) or "bonsai" in r.lower() or "prism" in r.lower() for r in refs) else "llama_cpp"

    async def _resolve_gguf_preferred(self, ctx: EngineContext, base: str,
                                      variant: str | None = None) -> tuple[str, str]:
        """Local GGUF file for dequantize/native paths, preferring a dequantizable quant."""
        path = Path(base)
        if path.is_file() and path.suffix.lower() == ".gguf":
            return str(path), str(path)
        if path.is_dir():
            ggufs = sorted(p for p in path.rglob("*.gguf") if "mmproj" not in p.name.lower())
            if ggufs:
                groups = hf.gguf_variants([{"rfilename": p.name, "size": p.stat().st_size} for p in ggufs])
                chosen = _prefer_gguf(groups)
                hit = next((p for p in ggufs if chosen and chosen["quant"].upper() in p.name.upper()), ggufs[0])
                return str(hit), str(hit)
            return str(path), ""
        siblings = await repo_files(base)
        groups = hf.gguf_variants(siblings)
        if not groups:
            raise RuntimeError(f"No GGUF files found in {base}; this path needs a GGUF model file.")
        chosen = next((g for g in groups if g["quant"].upper() == (variant or "").upper()), None) \
            or _prefer_gguf(groups)
        assert chosen is not None
        if chosen["quant"].upper() == "PTQ1_0":
            others = ", ".join(sorted(g["quant"] for g in groups))
            raise RuntimeError(
                f"{base} only offers PTQ1_0 here ({others}), and the PrismML quantizer refuses to "
                "dequantize/requantize FROM ptq1_0 (\"requantizing from type ptq1_0 is disabled\"), so its "
                "weights can't be expanded for training. Pick a higher-precision file of this model "
                "(F16/Q8_0/Q6_K…) or its safetensors repo as the base — training then requantizes back to PTQ1_0.")
        root = Path(await hf_download(ctx, base, list(chosen["files"]), chosen["size"]))
        first = root / chosen["files"][0]
        return str(first), str(first)

    async def _dequantize_to_hf(self, job: dict, ctx: EngineContext, base: str) -> tuple[str, str]:
        """GGUF -> HF safetensors dir at the file's exact quantized values (base stays frozen).

        First tries direct conversion (gguf-py expands quantized tensors in memory — the GGUF
        file itself is never modified or converted). Falls back to llama-quantize F16 for
        tensor types gguf-py cannot expand.
        """
        _src, gguf_file = await self._resolve_gguf_preferred(ctx, base)
        if not gguf_file:
            raise RuntimeError(f"No GGUF file found for {base}; GGUF training needs a GGUF base file.")
        job_dir = Path(job["job_dir"])
        out_dir = job_dir / "hf-model"
        py = await self._python(ctx)
        _qb, script = await self._tools(ctx, self._prism_flavor(base, gguf_file))
        gguf_py_dir = str(Path(script).parent / "gguf-py")

        async def convert(src_file: str) -> bool:
            conv_spec = {"kind": "gguf_to_hf", "gguf_path": src_file, "output_dir": str(out_dir),
                         "gguf_py_dir": gguf_py_dir}
            spec_file = job_dir / "dequantize-spec.json"
            spec_file.write_text(json.dumps(conv_spec))
            rc = await run_cmd([py, "-m", "kaggleui.train.worker", str(spec_file)],
                               env=ctx.env({"PYTHONPATH": worker_pythonpath(ctx)}), on_line=ctx.log)
            return rc == 0 and (out_dir / "config.json").exists()

        self._on_line(job["id"], f"Loading {Path(gguf_file).name} at its exact quantized values "
                                 "(base frozen; the adapter trains on top — no converted copy is kept)")
        if await convert(gguf_file):
            self._on_line(job["id"], f"Converted GGUF weights to {out_dir} for training")
            return str(out_dir), gguf_file

        # Fallback for tensor types gguf-py can't expand: dequantize to F16 with the quantizer binary.
        flavor = self._prism_flavor(base, gguf_file)
        qbin, _script = await self._tools(ctx, flavor)
        f16 = job_dir / "dequantized-f16.gguf"
        self._on_line(job["id"], "Direct conversion unavailable for some tensors; dequantizing via "
                                 f"the {'PrismML' if flavor.endswith('prism') else 'llama.cpp'} quantizer…")
        tail: deque[str] = deque(maxlen=30)

        def capture(line: str) -> None:
            tail.append(line)
            ctx.log(line)

        rc = await run_cmd([qbin, "--allow-requantize", gguf_file, str(f16), "F16"], on_line=capture)
        if rc != 0:
            if any("requantizing from type" in line or "no dequantization available" in line for line in tail):
                raise RuntimeError(
                    f"The fork's CPU quantizer has no dequantizer for {Path(gguf_file).name}'s "
                    "1-bit/ternary type (PTQ1_0/PQ2_0 exist only as CUDA inference kernels there, "
                    "and gguf-py has no PTQ reader either), so its exact values can't be expanded "
                    "for training. Train from a higher-precision file of this model "
                    "(F16/Q8_0/Q6_K…) or its safetensors repo instead — the result still "
                    "requantizes back to PTQ1_0/PQ2_0, and adapters trained on a quantized file "
                    "serve on that same untouched file.")
            raise RuntimeError(f"Dequantization failed (exit {rc}); see the log above")
        ok = await convert(str(f16))
        f16.unlink(missing_ok=True)
        if not ok:
            raise RuntimeError("GGUF→HF conversion failed (see log). Supported: llama/qwen-family "
                               "architectures with BPE tokenizers.")
        self._on_line(job["id"], f"Converted GGUF weights to {out_dir} for training")
        return str(out_dir), gguf_file

    async def _convert_adapter_to_gguf(self, job: dict, ctx: EngineContext, spec: dict) -> None:
        """Export the trained HF LoRA adapter as a GGUF adapter for `--lora` on the frozen GGUF base."""
        adapter_dir = Path(job["output"]) if job.get("output") and Path(job["output"]).is_dir() \
            else Path(spec["output_dir"]) / "adapter"
        if not (adapter_dir / "adapter_model.safetensors").exists() \
                and not (adapter_dir / "adapter_model.bin").exists():
            self._on_line(job["id"], f"No HF adapter found at {adapter_dir}; keeping it as-is")
            return
        _qbin, script = await self._tools(ctx, "llama_cpp")
        py = await self._python(ctx)
        out = Path(spec["output_dir"]) / "adapter.gguf"
        self._on_line(job["id"], "Converting LoRA adapter to GGUF for --lora serving")
        rc = await run_cmd([py, script, str(adapter_dir), "--outfile", str(out), "--outtype", "f32",
                            "--base", str(spec["base_model"])],
                           env=ctx.env({"PYTHONPATH": worker_pythonpath(ctx)}), on_line=ctx.log)
        if rc != 0:
            self._on_line(job["id"], "Adapter GGUF conversion failed (see log); the HF adapter is still in the output dir")
            return
        job["output_gguf"] = str(out)
        job["output"] = str(out)
        base_ref = job.get("adapter_base") or ""
        job["engine"] = "llama_cpp_prism" if self._prism_flavor(base_ref).endswith("prism") else "llama_cpp"

    async def _run_native(self, job: dict, spec: dict, ctx: EngineContext, base: str) -> None:
        """llama-finetune on the GGUF itself (F16), then requantize. Raises _NativeTooBig if it cannot fit."""
        _src, gguf_file = await self._resolve_gguf_preferred(ctx, base, spec.get("variant"))
        if not gguf_file:
            raise RuntimeError("Native llama.cpp training needs a GGUF base model "
                               "(this reference has no .gguf file).")
        flavor = self._prism_flavor(base, gguf_file, spec.get("quant") or "")
        job["engine"] = flavor
        ram_gb = ctx.hw.ram_available / 1e9
        optimizer = spec.get("native_optimizer") or "adamw"
        from .estimate import parse_params_b

        if _is_quantized_gguf_name(Path(gguf_file).name):
            raise _NativeTooBig(
                f"Native llama-finetune trains FP weights in place and needs an F16/F32 GGUF; "
                f"{Path(gguf_file).name} is quantized. Adapter training on the frozen quantized "
                "weights (auto backend) is the right path for quantized models — the file stays "
                "exactly as-is and the adapter serves on it via --lora.")

        params_b = parse_params_b(base) or parse_params_b(str(gguf_file))
        if params_b:
            # llama-finetune trains every weight: F16 weights + grads + optimizer state, in RAM.
            need_gb = params_b * (12.0 if optimizer == "adamw" else 4.5)
            if need_gb > ram_gb * 0.85:
                raise _NativeTooBig(
                    f"Native full fine-tune of a ~{params_b:g}B model needs ≈{need_gb:.0f} GB RAM "
                    f"(F16 weights + optimizer); this machine has {ram_gb:.0f} GB.")
        job_dir = Path(job["job_dir"])
        model_file = gguf_file
        f16_gb = Path(model_file).stat().st_size / 1e9
        need_gb = f16_gb * (6.0 if optimizer == "adamw" else 2.25)
        if need_gb > ram_gb * 0.85:
            raise _NativeTooBig(
                f"Native full fine-tune needs ≈{need_gb:.0f} GB RAM for a {f16_gb:.0f} GB F16 model; "
                f"this machine has {ram_gb:.0f} GB.")
        # Prepare the plain-text dataset with the training worker (HF datasets -> text file).
        py = await self._python(ctx)
        data_txt = job_dir / "data.txt"
        prep_spec = {"kind": "prep_text", "dataset": spec["dataset"], "output_path": str(data_txt)}
        prep_file = job_dir / "prep-spec.json"
        prep_file.write_text(json.dumps(prep_spec))
        self._on_line(job["id"], "Preparing training text from the dataset")
        rc = await run_cmd([py, "-m", "kaggleui.train.worker", str(prep_file)],
                           env=ctx.env({"PYTHONPATH": worker_pythonpath(ctx)}), on_line=ctx.log)
        if rc != 0:
            raise RuntimeError("Dataset preparation failed (see log)")
        train_bin = await llamacpp.training_binary(ctx, flavor)
        out_raw = job_dir / "trained-f16.gguf"
        cmd = build_native_cmd(train_bin, model_file, str(data_txt), str(out_raw),
                               epochs=float(spec.get("epochs") or 1),
                               lr=spec.get("lr") if spec.get("_lr_explicit") else None,
                               seq_len=int(spec.get("seq_len") or 2048),
                               batch_size=int(spec.get("batch_size") or 1),
                               n_gpu_layers=999 if ctx.gpus else 0, optimizer=optimizer)
        job["status"] = "running"
        job["started_at"] = time.time()
        job["phase"] = "training (llama.cpp native)"

        def on_line(line: str) -> None:
            self._on_line(job["id"], line)
            m = re.search(r"loss[^\d]*([0-9]+(?:\.[0-9]*)?(?:[eE][-+]?\d+)?)", line, re.I)
            if m:
                try:
                    job["loss"] = float(m.group(1))
                except ValueError:
                    pass

        proc = ManagedProcess(f"train-{job['id']}", cmd, env=ctx.env(),
                              log_path=job_dir / "worker.log", on_line=on_line)
        self._procs[job["id"]] = proc
        await proc.start()
        rc = await proc.wait()
        self._procs.pop(job["id"], None)
        if rc != 0:
            raise RuntimeError(f"llama-finetune exited ({rc}): " + " | ".join(list(proc.tail)[-3:]))
        quant = str(spec.get("quant") or "Q4_K_M").upper()
        if quant == "F16":
            out_gguf = job_dir / "model-F16.gguf"
            out_raw.replace(out_gguf)
        else:
            q_flavor = "llama_cpp_prism" if hf.is_prism_quant(quant) else "llama_cpp"
            qqbin, _s = await self._tools(ctx, q_flavor)
            out_gguf = job_dir / f"model-{quant}.gguf"
            self._on_line(job["id"], f"Quantizing trained model to {quant}")
            rc = await run_cmd([qqbin, str(out_raw), str(out_gguf), quant], on_line=ctx.log)
            if rc != 0:
                raise RuntimeError(f"Requantization to {quant} failed (exit {rc})")
            out_raw.unlink(missing_ok=True)
            job["engine"] = q_flavor
        job["output_gguf"] = str(out_gguf)
        job["output"] = str(out_gguf)

    def _spawn(self, job: dict, spec: dict, py: str) -> ManagedProcess:
        job_dir = Path(job["job_dir"])
        spec_file = job_dir / "spec.json"
        spec_file.write_text(json.dumps(spec))
        ctx = self._ctx(job["id"])
        env = ctx.env({"PYTHONPATH": worker_pythonpath(ctx)})
        return ManagedProcess(f"train-{job['id']}", [py, "-m", "kaggleui.train.worker", str(spec_file)],
                              env=env, log_path=job_dir / "worker.log", on_line=lambda line: self._on_line(job["id"], line))

    async def _run(self, job: dict, spec: dict) -> None:
        job["status"] = "running"
        job["started_at"] = time.time()
        self.state.bus.publish("train", self.public(job))
        try:
            ctx = self._ctx(job["id"])
            py = await self._python(ctx)
            proc = self._spawn(job, spec, py)
            self._procs[job["id"]] = proc
            await proc.start()
            rc = await proc.wait()
            job["status"] = "done" if rc == 0 else "failed"
            if rc != 0:
                job["message"] = "Worker exited: " + " | ".join(list(proc.tail)[-3:])
        except Exception as exc:  # noqa: BLE001
            job["status"] = "failed"
            job["message"] = f"{type(exc).__name__}: {exc}"
            self._on_line(job["id"], f"ERROR: {job['message']}")
        finally:
            self._procs.pop(job["id"], None)
            job["finished_at"] = time.time()
            self.state.bus.publish("train", self.public(job))

    def _new_job(self, kind: str, spec: dict, extra: dict) -> dict:
        job_id = f"{kind[:4]}-{uuid.uuid4().hex[:10]}"
        job_dir = self.state.paths.home / "train" / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        job = {"id": job_id, "kind": kind, "status": "queued", "created_at": time.time(),
               "started_at": None, "finished_at": None, "job_dir": str(job_dir),
               "step": None, "total_steps": None, "loss": None, "eta_seconds": None,
               "rows": None, "phase": None, "message": None, "output": None, "output_gguf": None,
               "spec": spec, **extra}
        self.jobs[job_id] = job
        self._logs[job_id] = deque(maxlen=600)
        return job

    # -- public API --------------------------------------------------------------------------

    async def create_finetune(self, body: dict) -> dict:
        base = str(body.get("base_model") or "").strip()
        datasets = normalize_datasets(body)
        if not base:
            raise ValueError("base_model is required")
        if not datasets:
            raise ValueError("A dataset is required: datasets list (HF ids and/or local JSONL paths) "
                             "or a single dataset_id / dataset_path")
        method = str(body.get("method") or "lora").lower()
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}")
        backend = str(body.get("backend") or "auto").lower()
        if backend not in ("auto", "hf", "unsloth", "llama"):
            raise ValueError("backend must be auto, hf, unsloth or llama")
        output_format = str(body.get("output_format") or "adapter").lower()
        if output_format not in ("adapter", "merged", "gguf"):
            raise ValueError("output_format must be adapter, merged or gguf")
        quant = str(body.get("quant") or "Q4_K_M").upper()
        if output_format == "gguf" and quant not in ALL_QUANT_TARGETS:
            raise ValueError(f"quant must be one of {ALL_QUANT_TARGETS}")
        job_dir = self.state.paths.home / "train" / "pending"
        spec: dict = {
            "kind": "finetune", "base_model": base, "method": method,
            "datasets": datasets, "dataset": datasets[0],
            "epochs": float(body.get("epochs") or 1), "lr": float(body.get("lr") or (5e-5 if method == "full" else 1e-4)),
            "seq_len": int(body.get("seq_len") or 2048), "batch_size": int(body.get("batch_size") or 1),
            "grad_accum": int(body.get("grad_accum") or 1), "rank": int(body.get("rank") or 16),
            "alpha": int(body.get("alpha") or 32), "dropout": float(body.get("dropout") or 0.05),
            "scheduler": body.get("scheduler") or "cosine", "optimizer": body.get("optimizer") or "adamw_torch",
            "warmup_ratio": float(body.get("warmup_ratio") or 0.03), "seed": int(body.get("seed") or 42),
            "gradient_checkpointing": bool(body.get("gradient_checkpointing", method == "qlora")),
            "trust_remote_code": bool(body.get("trust_remote_code")),
            "backend": backend, "packing": bool(body.get("packing", True)),
            "group_by_length": bool(body.get("group_by_length", True)),
            "gguf_hint": bool(body.get("gguf")), "variant": body.get("variant"),
            "save_checkpoints": bool(body.get("save_checkpoints", True)),
            "torch_compile": bool(body.get("torch_compile")),
            "save_steps": int(body.get("save_steps") or 50),
            "resume_checkpoint": body.get("resume_checkpoint"),
            "_lr_explicit": body.get("lr") is not None,
            "native_optimizer": "sgd" if str(body.get("native_optimizer") or body.get("optimizer") or "").lower().startswith("sgd") else "adamw",
            "output_format": output_format, "quant": quant,
            "output_dir": str(job_dir),
        }
        job = self._new_job("finetune", spec, {"label": f"{method} · {base}", "method": method,
                                              "backend": backend, "base_model": base,
                                              "dataset": ", ".join((d.get("id") or d.get("path") or "") for d in datasets)[:140],
                                              "gguf": bool(body.get("gguf")), "adapter_base": None,
                                              "resolved_base": None,
                                              "output_format": output_format, "quant": quant if output_format == "gguf" else None})
        spec["output_dir"] = job["job_dir"]

        async def prepare() -> None:
            try:
                ctx0 = self._ctx(job["id"])
                job["status"] = "running"
                job["started_at"] = time.time()
                # Restored sessions: resumed training waits for the background models unzip.
                await suspend_mod.wait_for_models(self.state.paths, lambda m: self._on_line(job["id"], m))
                is_gguf = await self._is_gguf_ref(ctx0, base, bool(spec.get("gguf_hint")))
                job["gguf"] = is_gguf
                effective = backend
                if backend == "auto" and is_gguf:
                    effective = "llama"
                if effective == "llama":
                    try:
                        await self._run_native(job, spec, ctx0, base)
                        job["status"] = "done"
                        job["finished_at"] = time.time()
                        self.state.bus.publish("train", self.public(job))
                        return
                    except _NativeTooBig as exc:
                        self._on_line(job["id"], f"Native llama.cpp training won't fit here ({exc}). "
                                                 "Falling back to training on the GGUF's own dequantized weights (QLoRA).")
                        effective = "hf"
                # HF-family paths (safetensors base, twin resolution, or dequantized GGUF weights).
                if is_gguf:
                    if backend in ("hf", "unsloth"):
                        try:
                            resolved = await self._resolve_base(ctx0, base)
                            spec["base_model"] = resolved
                            job["resolved_base"] = resolved
                            self._on_line(job["id"], f"Training the safetensors original {resolved} (base was GGUF {base})")
                        except RuntimeError:
                            resolved, gguf_file = await self._dequantize_to_hf(job, ctx0, base)
                            spec["base_model"] = resolved
                            job["resolved_base"] = resolved
                            job["adapter_base"] = gguf_file
                    else:  # auto (native diverted): train on the GGUF's own dequantized weights
                        resolved, gguf_file = await self._dequantize_to_hf(job, ctx0, base)
                        spec["base_model"] = resolved
                        job["resolved_base"] = resolved
                        job["adapter_base"] = gguf_file
                else:
                    resolved = await self._resolve_base(ctx0, base)
                    spec["base_model"] = resolved
                    job["resolved_base"] = resolved
                if backend == "unsloth":
                    py0 = await self._python(ctx0)
                    self._on_line(job["id"], "Installing Unsloth into the training environment (first time only)")
                    try:
                        await pip_install(ctx0, ["unsloth"], python=py0, label="Unsloth")
                    except Exception as exc:  # noqa: BLE001
                        self._on_line(job["id"], f"Unsloth install failed ({exc}); falling back to the HF Trainer")
                        spec["backend"] = "hf"
                if output_format == "gguf":
                    engine = "llama_cpp_prism" if hf.is_prism_quant(quant) else "llama_cpp"
                    qbin, script = await self._tools(ctx0, engine)
                    spec.update(quantize_binary=qbin, convert_script=script)
                    job["engine"] = engine
                await self._run(job, spec)
                if job["status"] == "done" and is_gguf and method in ("lora", "qlora") \
                        and output_format == "adapter":
                    await self._convert_adapter_to_gguf(job, ctx0, spec)
                    self.state.bus.publish("train", self.public(job))
            except Exception as exc:  # noqa: BLE001
                job["status"] = "failed"
                job["finished_at"] = time.time()
                job["message"] = f"{type(exc).__name__}: {exc}"
                self._on_line(job["id"], f"ERROR: {job['message']}")
            finally:
                if job["status"] in ("done", "failed"):
                    job["finished_at"] = job.get("finished_at") or time.time()
                    self.state.bus.publish("train", self.public(job))

        asyncio.create_task(prepare())
        return self.public(job)

    async def create_quantize(self, body: dict) -> dict:
        source = str(body.get("source") or "").strip()
        quant = str(body.get("target_quant") or body.get("quant") or "Q4_K_M").upper()
        if not source:
            raise ValueError("source is required (Hugging Face repo id or local path)")
        if quant not in ALL_QUANT_TARGETS:
            raise ValueError(f"target_quant must be one of {ALL_QUANT_TARGETS}")
        engine = "llama_cpp_prism" if hf.is_prism_quant(quant) else "llama_cpp"
        job = self._new_job("quantize", {}, {"label": f"quantize {quant}", "source": source,
                                             "target_quant": quant, "engine": engine})
        out_dir = Path(job["job_dir"]) / "out"
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = Path(source.rstrip("/")).name.replace(".gguf", "") or "model"
        output_path = str(out_dir / f"{stem}-{quant}.gguf")

        async def prepare() -> None:
            try:
                ctx = self._ctx(job["id"])
                qbin, script = await self._tools(ctx, engine)
                source_path, source_gguf = await self._resolve_source(ctx, source, body.get("variant"))
                spec = {"kind": "quantize", "source_path": source_path, "source_gguf": source_gguf,
                        "target_quant": quant, "output_path": output_path,
                        "quantize_binary": qbin, "convert_script": script}
                job["spec"] = spec
                await self._run(job, spec)
                if job["status"] == "done":
                    job["output"] = output_path
                    job["output_gguf"] = output_path
            except Exception as exc:  # noqa: BLE001
                job["status"] = "failed"
                job["message"] = f"{type(exc).__name__}: {exc}"
                self._on_line(job["id"], f"ERROR: {job['message']}")

        asyncio.create_task(prepare())
        return self.public(job)

    async def _resolve_source(self, ctx: EngineContext, source: str, variant: str | None) -> tuple[str, str | None]:
        path = Path(source)
        if path.is_file() and path.suffix.lower() == ".gguf":
            return str(path), str(path)
        if path.is_dir():
            ggufs = [p for p in path.rglob("*.gguf") if "mmproj" not in p.name.lower()]
            return str(path), (str(sorted(ggufs)[0]) if ggufs else None)
        if path.exists():
            return str(path), None
        # Hugging Face repo: GGUF repos need just the file; safetensors need the full model dir.
        siblings = await repo_files(source)
        ggufs = [s for s in siblings if s.get("rfilename", "").lower().endswith(".gguf")
                 and "mmproj" not in s.get("rfilename", "").lower()]
        if ggufs:
            groups = hf.gguf_variants(siblings)
            chosen = next((g for g in groups if g["quant"].upper() == (variant or "").upper()), None) \
                or groups[0]
            root = Path(await hf_download(ctx, source, list(chosen["files"]), chosen["size"]))
            first = root / chosen["files"][0]
            return str(first), str(first)
        sel = hf.transformers_files(siblings)
        root = Path(await hf_download(ctx, source, sel["files"], sel["size"]))
        return root, None

    async def stop(self, job_id: str) -> bool:
        job = self.jobs.get(job_id)
        proc = self._procs.get(job_id)
        if job is None:
            return False
        if proc is not None:
            await proc.stop()
        if job["status"] in ("queued", "running"):
            job["status"] = "stopped"
            self.state.bus.publish("train", self.public(job))
        return True

    async def close(self) -> None:
        for job_id in list(self._procs):
            await self.stop(job_id)

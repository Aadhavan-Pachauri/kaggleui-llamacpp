"""TrainManager: fine-tune and quantize jobs as supervised worker subprocesses."""

from __future__ import annotations

import asyncio
import json
import os
import time
import uuid
from collections import deque
from pathlib import Path
from typing import TYPE_CHECKING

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
        dataset = body.get("dataset") if isinstance(body.get("dataset"), dict) else {}
        ds_id = str(dataset.get("id") or body.get("dataset_id") or "").strip()
        ds_path = str(dataset.get("path") or body.get("dataset_path") or "").strip()
        if not base:
            raise ValueError("base_model is required")
        if base.lower().endswith(".gguf"):
            raise ValueError("A .gguf file can't be fine-tuned directly. Pick the full-precision "
                             "(safetensors) Hugging Face repo as the base; the result can be quantized "
                             "to GGUF (including PQ2_0/PTQ1_0 for PrismML models) afterwards.")
        if not ds_id and not ds_path:
            raise ValueError("A dataset is required: dataset_id (Hugging Face) or dataset_path (local JSONL)")
        method = str(body.get("method") or "lora").lower()
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}")
        backend = str(body.get("backend") or "auto").lower()
        if backend not in ("auto", "hf", "unsloth"):
            raise ValueError("backend must be auto, hf or unsloth")
        output_format = str(body.get("output_format") or "adapter").lower()
        if output_format not in ("adapter", "merged", "gguf"):
            raise ValueError("output_format must be adapter, merged or gguf")
        quant = str(body.get("quant") or "Q4_K_M").upper()
        if output_format == "gguf" and quant not in ALL_QUANT_TARGETS:
            raise ValueError(f"quant must be one of {ALL_QUANT_TARGETS}")
        job_dir = self.state.paths.home / "train" / "pending"
        spec: dict = {
            "kind": "finetune", "base_model": base, "method": method,
            "dataset": ({"kind": "file", "path": ds_path} if ds_path and not ds_id else
                        {"kind": "hf", "id": ds_id, "name": dataset.get("name"),
                         "split": dataset.get("split") or body.get("split") or "train"}),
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
            "output_format": output_format, "quant": quant,
            "output_dir": str(job_dir),
        }
        job = self._new_job("finetune", spec, {"label": f"{method} · {base}", "method": method,
                                              "backend": backend, "base_model": base, "dataset": ds_id or ds_path,
                                              "output_format": output_format, "quant": quant if output_format == "gguf" else None})
        spec["output_dir"] = job["job_dir"]

        async def prepare() -> None:
            try:
                if backend == "unsloth":
                    ctx0 = self._ctx(job["id"])
                    py0 = await self._python(ctx0)
                    self._on_line(job["id"], "Installing Unsloth into the training environment (first time only)")
                    try:
                        await pip_install(ctx0, ["unsloth"], python=py0, label="Unsloth")
                    except Exception as exc:  # noqa: BLE001
                        self._on_line(job["id"], f"Unsloth install failed ({exc}); falling back to the HF Trainer")
                        spec["backend"] = "hf"
                if output_format == "gguf":
                    engine = "llama_cpp_prism" if hf.is_prism_quant(quant) else "llama_cpp"
                    ctx = self._ctx(job["id"])
                    qbin, script = await self._tools(ctx, engine)
                    spec.update(quantize_binary=qbin, convert_script=script)
                    job["engine"] = engine
                await self._run(job, spec)
            except Exception as exc:  # noqa: BLE001
                job["status"] = "failed"
                job["message"] = f"{type(exc).__name__}: {exc}"
                self._on_line(job["id"], f"ERROR: {job['message']}")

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

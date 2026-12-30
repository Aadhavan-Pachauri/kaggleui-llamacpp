"""The KaggleUI server: control panel API, Studio, API gateway, Gradio proxy and the static SPA."""

from __future__ import annotations

import asyncio
import json
import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import psutil
from fastapi import Body, FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response
from pydantic import ValidationError

from .. import __version__, notify, secretstore, suspend
from ..capabilities import profile
from ..catalog.filters import CatalogFilters
from ..catalog.resolve import ENGINE_LABELS, MODALITY_ENGINES
from ..engines.world_engine import list_recipes
from ..gateway import anthropic as anthropic_gw
from ..gateway import ollama_compat as ollama_gw
from ..gateway import openai as openai_gw
from ..gateway import ws as ws_gw
from ..schemas import MODALITIES, DeploymentSpec, Preset, SettingsPatch
from ..secretstore import secret_status
from ..tunnels.manager import PROVIDER_LABELS
from ..tunnels.persistent import PersistentProcess, take_handoff
from .auth import ACCESS_COOKIE, ADMIN_COOKIE
from .proxy import proxy_http, proxy_ws
from .state import AppState
from .studio import studio_ws

STATIC = Path(__file__).resolve().parents[1] / "static"
RESERVED = ("/v1/", "/api/", "/_kui/", "/gradio/")
INSTALL_LINE = "!curl -fsSL https://raw.githubusercontent.com/UltraFEmotes/KaggleUI/main/install.sh | bash"


def create_app(state: AppState) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        state.bus.bind_loop(asyncio.get_running_loop())
        tasks = [asyncio.create_task(_metrics_loop(state)), asyncio.create_task(_startup(state)),
                 asyncio.create_task(state.updates.run())]
        try:
            yield
        finally:
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            handoff = take_handoff(state.paths)
            if not handoff:
                try:  # freeze a snapshot so the next launch restores this session (even after a hard kill, see autosave)
                    suspend.write_suspend(state)
                except Exception:
                    pass
            await state.imports.close()
            await state.manager.shutdown()
            await state.train.close()
            from ..engines.ollama import OllamaServer

            await OllamaServer.get().stop()  # only stops an Ollama we started ourselves
            # Update restarts explicitly request a handoff. A regular shutdown
            # closes every tunnel, including calls from older notebook helpers.
            await state.tunnels.close_all(preserve_main=handoff)
            await state.catalog.close()
            try:
                _write_state(state, "stopped")
            except Exception:
                pass

    app = FastAPI(title="KaggleUI", version=__version__, lifespan=lifespan, docs_url=None, redoc_url=None,
                  openapi_url=None)
    app.state.kui = state
    # Browser-based API clients (playgrounds, Open WebUI, LM Studio) call /v1 from other origins.
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

    @app.middleware("http")
    async def headers(request: Request, call_next):
        if state.updates.blocked and request.url.path.startswith(("/v1/", "/api/", "/gradio/")):
            return JSONResponse({"error": {"message": state.updates.status()["message"], "type": "upgrade_required"}},
                                status_code=426, headers={"Cache-Control": "no-store"})
        response = await call_next(request)
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Request-Id", request.headers.get("x-request-id") or uuid.uuid4().hex)
        if request.url.path.startswith(("/_kui/api/", "/v1/")):
            response.headers["Cache-Control"] = "no-store"
        return response

    app.include_router(openai_gw.router)
    app.include_router(anthropic_gw.router)
    app.include_router(ollama_gw.router)
    app.include_router(ws_gw.router)

    # =========================================================================================
    # Session / auth
    # =========================================================================================
    def require_admin(request: Request) -> None:
        if not state.auth.is_admin(request):
            raise HTTPException(401, "Admin token required")

    def require_access(request: Request) -> None:
        if not state.auth.has_access(request, state.settings):
            raise HTTPException(401, "Password required")

    @app.get("/health")
    async def root_health():
        """Unauthenticated liveness probe for external clients (OpenAI-style base checks)."""
        return {"ok": True, "version": __version__,
                "models": [d.served_name for d in state.manager.ready()]}

    @app.get("/_kui/api/session")
    async def session(request: Request):
        return {"admin": state.auth.is_admin(request), "access": state.auth.has_access(request, state.settings),
                "password_enabled": state.settings.access.password_enabled, "version": __version__,
                "mock": state.mock, "fake_hw": state.fake_hw, "compatibility": {"blocked": state.updates.blocked,
                "message": state.updates.status()["message"]}}

    @app.get("/_kui/api/updates")
    async def update_status(request: Request, check: bool = False):
        require_admin(request)
        return await state.updates.check(force=check)

    @app.post("/_kui/api/updates/install")
    async def install_update(request: Request):
        require_admin(request)
        try:
            return await state.updates.install()
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.get("/_kui/api/updates/logs")
    async def update_logs(request: Request):
        require_admin(request)
        path = state.paths.logs / "update.log"
        if not path.exists():
            return {"lines": []}
        def tail():
            with path.open("rb") as stream:
                stream.seek(max(0, path.stat().st_size - 64_000))
                return stream.read().decode(errors="replace").splitlines()[-250:]
        return {"lines": await asyncio.to_thread(tail)}

    @app.post("/_kui/api/login")
    async def login(request: Request, body: dict = Body(...)):
        ip = state.auth.client_ip(request)
        if state.auth.is_rate_limited(ip):
            raise HTTPException(429, "Too many attempts. Wait a few minutes.")
        if not state.auth.check_admin_token(str(body.get("token", "")).strip()):
            state.auth.record_failure(ip)
            raise HTTPException(401, "Wrong admin token")
        resp = JSONResponse({"ok": True})
        state.auth.set_admin_cookie(request, resp)
        return resp

    @app.post("/_kui/api/access-login")
    async def access_login(request: Request, body: dict = Body(...)):
        ip = state.auth.client_ip(request)
        if state.auth.is_rate_limited(ip):
            raise HTTPException(429, "Too many attempts. Wait a few minutes.")
        if not state.auth.check_password(str(body.get("password", ""))):
            state.auth.record_failure(ip)
            raise HTTPException(401, "Wrong password")
        resp = JSONResponse({"ok": True})
        state.auth.set_access_cookie(request, resp)
        return resp

    @app.post("/_kui/api/logout")
    async def logout():
        resp = JSONResponse({"ok": True})
        resp.delete_cookie(ADMIN_COOKIE, path="/")
        resp.delete_cookie(ACCESS_COOKIE, path="/")
        return resp

    # =========================================================================================
    # Panel (admin)
    # =========================================================================================
    def overview() -> dict:
        main = state.tunnels.get("main")
        return {
            "version": __version__, "mock": state.mock, "fake_hw": state.fake_hw,
            "system": state.probe.snapshot().to_dict(),
            "settings": state.settings.model_dump(),
            "credentials": {"admin_token": state.auth.admin_token, "password": state.auth.password,
                            "api_key": state.auth.api_key},
            "secrets": secret_status(),
            "tunnels": state.tunnels.list(),
            "main_url": state.main_url(),
            "streaming_ok": bool(main and main.supports_sse),
            "deployments": state.manager.list(),
            "suspended": suspend.peek(state.paths),
            "started_at": state.started_at,
        }

    @app.get("/_kui/api/overview")
    async def get_overview(request: Request):
        require_admin(request)
        return overview()

    @app.get("/_kui/api/system")
    async def system(request: Request):
        require_admin(request)
        return state.probe.snapshot().to_dict()

    @app.put("/_kui/api/settings")
    async def update_settings(request: Request, patch: SettingsPatch):
        require_admin(request)
        before = state.settings.exposure.provider
        data = state.settings.model_dump()
        for section in ("access", "api", "exposure"):
            changes = getattr(patch, section)
            if changes:
                data[section].update(changes)
        try:
            from ..schemas import Settings

            state.settings = Settings.model_validate(data)
        except ValidationError as e:
            raise HTTPException(422, str(e)) from e
        if state.settings.exposure.provider != before:
            asyncio.create_task(_open_main_tunnel(state))
        state.bus.publish("settings", state.settings.model_dump())
        return state.settings.model_dump()

    @app.post("/_kui/api/credentials/regenerate")
    async def regenerate(request: Request, body: dict = Body(...)):
        require_admin(request)
        which = body.get("which")
        if which not in ("password", "api_key"):
            raise HTTPException(400, "which must be 'password' or 'api_key'")
        state.auth.regenerate(which)
        _write_state(state)
        return {"admin_token": state.auth.admin_token, "password": state.auth.password, "api_key": state.auth.api_key}

    # -- secrets (keys & tokens) ----------------------------------------------------------------
    async def hf_identity() -> dict:
        token = os.environ.get("HF_TOKEN")
        if not token:
            return {"ok": False, "user": None, "error": None}
        try:
            import httpx

            async with httpx.AsyncClient(timeout=10) as c:
                r = await c.get("https://huggingface.co/api/whoami-v2", headers={"Authorization": f"Bearer {token}"})
            if r.status_code == 200:
                return {"ok": True, "user": r.json().get("name"), "error": None}
            return {"ok": False, "user": None, "error": "Hugging Face rejected this token" if r.status_code == 401
                    else f"Hugging Face returned {r.status_code}"}
        except Exception as e:  # noqa: BLE001
            return {"ok": False, "user": None, "error": f"Couldn't reach Hugging Face: {type(e).__name__}"}

    def secrets_payload(hf: dict | None = None) -> dict:
        data = secretstore.secret_details()
        if hf is not None:
            data["hf"] = hf
        return data

    def secrets_changed() -> None:
        state.bus.publish("secrets", secret_status())

    @app.get("/_kui/api/secrets")
    async def get_secrets(request: Request):
        require_admin(request)
        return secrets_payload(await hf_identity())

    @app.put("/_kui/api/secrets/{name}")
    async def put_secret(request: Request, name: str, body: dict = Body(...)):
        require_admin(request)
        value = str(body.get("value") or "").strip()
        if name not in secretstore.EDITABLE:
            raise HTTPException(400, "That secret can't be set here")
        if not value:
            raise HTTPException(400, "Empty value")
        secretstore.set_secret(name, value)
        secrets_changed()
        hf = await hf_identity() if name == "HF_TOKEN" else None
        return secrets_payload(hf)

    @app.delete("/_kui/api/secrets/{name}")
    async def delete_secret(request: Request, name: str):
        require_admin(request)
        if name not in secretstore.EDITABLE:
            raise HTTPException(400, "That secret can't be removed here")
        secretstore.clear_secret(name)
        secrets_changed()
        return secrets_payload()

    @app.post("/_kui/api/secrets/reload")
    async def reload_secrets(request: Request):
        require_admin(request)
        before = secret_status()
        await asyncio.to_thread(secretstore.load_kaggle_secrets, True)
        after = secret_status()
        secrets_changed()
        data = secrets_payload(await hf_identity())
        data["added"] = [n for n in after if after[n] and not before[n]]
        return data

    @app.post("/_kui/api/secrets/import")
    async def import_secrets(request: Request, body: dict = Body(...)):
        """Used by launch() to hand over Kaggle secrets read in the notebook kernel."""
        require_admin(request)
        updated = []
        for name, value in (body.get("values") or {}).items():
            if name in secretstore.EDITABLE and value and os.environ.get(name) != value:
                secretstore.set_secret(name, str(value), source="kaggle")
                updated.append(name)
        if updated:
            secrets_changed()
        return {"updated": updated}

    @app.get("/_kui/api/catalog/meta")
    async def catalog_meta(request: Request):
        require_admin(request)
        return {"modalities": list(MODALITIES), "engines": MODALITY_ENGINES, "engine_labels": ENGINE_LABELS,
                "recipes": [{"name": r["name"], "title": r["title"], "repo": r["repo"], "controls": r.get("controls"),
                             "unverified": bool(r.get("unverified"))} for r in list_recipes()],
                "tunnel_providers": PROVIDER_LABELS}

    @app.get("/_kui/api/catalog/search")
    async def catalog_search(request: Request, modality: str = "text", q: str = "", source: str = "all",
                             sort: str = "recommended", limit: int = 40, show_unsupported: bool | None = None,
                             fit: str = "all", live: bool = True, min_params: float | None = None,
                             max_params: float | None = None, min_ctx: int | None = None, capabilities: str = "",
                             capability_match: str = "all", brand: str = "", engine: str = "", include_unknown: bool = False,
                             hide_gated: bool = False, hide_experimental: bool = False,
                             downloaded_only: bool = False):
        require_admin(request)
        if modality not in MODALITIES:
            raise HTTPException(400, "unknown modality")
        try:
            filters = CatalogFilters(min_params=min_params, max_params=max_params, min_ctx=min_ctx,
                                     capabilities=tuple(sorted({cap.strip().lower() for cap in capabilities.split(",") if cap.strip()})),
                                     capability_match=capability_match, brand=brand.strip().lower(), engine=engine.strip(),
                                     include_unknown=include_unknown, hide_gated=hide_gated,
                                     hide_experimental=hide_experimental, downloaded_only=downloaded_only)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        return await state.catalog.search(modality, q, source, sort, max(1, min(limit, 300)), show_unsupported,
                                          "fits" if fit == "fits" else "all", live=live, filters=filters)

    @app.get("/_kui/api/catalog/detail")
    async def catalog_detail(request: Request, key: str):
        require_admin(request)
        try:
            return await state.catalog.detail(key)
        except KeyError as e:
            raise HTTPException(404, "Unknown model") from e
        except Exception as e:  # noqa: BLE001
            raise HTTPException(502, f"Couldn't load model details: {e}") from e

    @app.get("/_kui/api/catalog/downloaded")
    async def catalog_downloaded(request: Request):
        """Models already in the local HF cache (downloaded at least once)."""
        require_admin(request)
        return {"models": state.catalog.downloaded_models()}

    @app.post("/_kui/api/catalog/assess")
    async def catalog_assess(request: Request):
        require_admin(request)
        body = await request.json()
        if not isinstance(body, dict) or not isinstance(body.get("key"), str):
            raise HTTPException(400, "key is required")
        options = body.get("options") if isinstance(body.get("options"), dict) else {}
        try:
            return await state.catalog.assess_choice(body["key"], body.get("variant"), body.get("engine"), options)
        except KeyError as exc:
            raise HTTPException(404, f"unknown model {exc}") from exc
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(502, f"Couldn't assess this configuration: {exc}") from exc

    @app.get("/_kui/api/catalog/imports")
    async def model_imports(request: Request):
        require_admin(request)
        return state.imports.list()

    @app.post("/_kui/api/catalog/imports")
    async def import_model(request: Request, body: dict = Body(...)):
        require_admin(request)
        try:
            return state.imports.create(str(body.get("url") or ""), str(body.get("kind") or "auto"),
                                        str(body.get("name") or ""), str(body.get("revision") or "") or None)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.post("/_kui/api/catalog/abliterate")
    async def abliterate_model(request: Request, body: dict = Body(...)):
        require_admin(request)
        try:
            return state.imports.abliterate(str(body.get("repo") or ""), str(body.get("method") or "quick"),
                                            int(body.get("trials") or 40), bool(body.get("quantize")),
                                            str(body.get("name") or ""), str(body.get("revision") or "") or None)
        except (ValueError, TypeError) as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.get("/_kui/api/catalog/original")
    async def catalog_original(request: Request, name: str, tag: str = ""):
        """Best guess at the full-precision Hugging Face repo behind an Ollama model (for abliteration)."""
        require_admin(request)
        return {"repo": await state.catalog._hf_original(name, tag)}

    @app.get("/_kui/api/catalog/imports/{ident}/models/{index}")
    async def customize_import(request: Request, ident: str, index: int):
        require_admin(request)
        job = state.imports.jobs.get(ident)
        if not job or job["status"] != "complete" or not 0 <= index < len(job["models"]):
            raise HTTPException(404, "Imported checkpoint not found")
        model = job["models"][index]
        if not Path(model["path"]).exists():
            raise HTTPException(410, "The imported files are no longer on disk. Download the model again.")
        return state.catalog.imported(model)

    @app.delete("/_kui/api/catalog/imports/{ident}")
    async def cancel_import(request: Request, ident: str):
        require_admin(request)
        if ident not in state.imports.jobs:
            raise HTTPException(404, "No such download")
        return await state.imports.cancel(ident)

    @app.get("/_kui/api/deployments")
    async def list_deployments(request: Request):
        require_admin(request)
        return state.manager.list()

    @app.post("/_kui/api/deployments")
    async def create_deployment(request: Request, spec: DeploymentSpec):
        require_admin(request)
        if state.updates.blocked:
            raise HTTPException(426, state.updates.status()["message"])
        dep = state.manager.create(spec)
        return dep.public()

    @app.delete("/_kui/api/deployments/{dep_id}")
    async def delete_deployment(request: Request, dep_id: str):
        require_admin(request)
        if not state.manager.get(dep_id):
            raise HTTPException(404, "No such deployment")
        await state.manager.stop(dep_id)
        return {"ok": True}

    @app.post("/_kui/api/deployments/{dep_id}/restart")
    async def restart_deployment(request: Request, dep_id: str):
        require_admin(request)
        if state.updates.blocked:
            raise HTTPException(426, state.updates.status()["message"])
        dep = await state.manager.restart(dep_id)
        if not dep:
            raise HTTPException(404, "No such deployment")
        return dep.public()

    @app.get("/_kui/api/deployments/{dep_id}/logs")
    async def deployment_logs(request: Request, dep_id: str):
        require_admin(request)
        dep = state.manager.get(dep_id)
        if not dep:
            raise HTTPException(404, "No such deployment")
        return {"lines": list(dep.logs)}

    @app.get("/_kui/api/deployments/{dep_id}/props")
    async def deployment_props(request: Request, dep_id: str):
        """Upstream server properties (llama.cpp /props: template, slots, context) for debugging."""
        require_admin(request)
        dep = state.manager.get(dep_id)
        if not dep:
            raise HTTPException(404, "No such deployment")
        return await dep.backend.props() if dep.backend else {}

    # -- training & quantization -------------------------------------------------------------

    @app.get("/_kui/api/train/datasets/search")
    async def train_dataset_search(request: Request, q: str = ""):
        require_admin(request)
        from ..train.estimate import search_datasets

        return {"datasets": await search_datasets(q)}

    @app.get("/_kui/api/train/dataset-info")
    async def train_dataset_info(request: Request, id: str, split: str = "train"):
        require_admin(request)
        from ..train.estimate import fetch_dataset_info

        info = await fetch_dataset_info(id, split)
        return info or {"id": id, "splits": {}, "rows": None}

    @app.get("/_kui/api/train")
    async def list_train_jobs(request: Request):
        require_admin(request)
        return state.train.list()

    @app.get("/_kui/api/lowbit/formats")
    async def lowbit_formats(request: Request):
        """Verified/unverified quantization formats and their required kernel capabilities."""
        require_admin(request)
        from ..lowbit import format_status

        return format_status()

    @app.get("/_kui/api/lowbit/inspect")
    async def lowbit_inspect(request: Request, path: str = ""):
        """Inspect a local GGUF's architecture, tensor layout and quantization capability."""
        require_admin(request)
        from ..lowbit import inspect_gguf

        if not path:
            raise HTTPException(400, "path is required")
        try:
            return inspect_gguf(path)
        except (OSError, ValueError) as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.post("/_kui/api/train/estimate")
    async def train_estimate(request: Request, body: dict = Body(...)):
        require_admin(request)
        from ..train.estimate import (
            estimate_training,
            fetch_dataset_info,
            fetch_dataset_rows,
            fetch_model_params_b,
        )

        base = str(body.get("base_model") or "")
        params_b = body.get("params_b") or (await fetch_model_params_b(base) if base else None)
        if not params_b:
            raise HTTPException(400, "Couldn't determine the model size. Pass params_b (billions).")
        dataset_id = str(body.get("dataset_id") or "")
        rows = body.get("rows")
        rows_source = "given"
        if not rows and isinstance(body.get("datasets"), list) and body["datasets"]:
            total, complete = 0, True
            dataset_rows = []
            for entry in body["datasets"]:
                if not isinstance(entry, dict):
                    continue
                split = str(entry.get("split") or "train")
                r = entry.get("rows")
                source = "given"
                if not r and entry.get("id"):
                    info = await fetch_dataset_info(str(entry["id"]), split)
                    r = (info or {}).get("rows")
                    source = "auto" if r else "unknown"
                if not r:
                    complete = False
                    break
                r = int(r)
                limit = int(entry.get("limit") or 0)
                used = min(r, limit) if limit > 0 else r
                repeat = max(1, int(entry.get("repeat") or 1))
                dataset_rows.append({"id": entry.get("id"), "split": split, "rows": r, "limit": limit or None,
                                     "repeat": repeat, "effective_rows": used * repeat, "source": source})
                total += used * repeat
            if complete and total:
                rows, rows_source = total, "multi-dataset"
                body["_dataset_rows"] = dataset_rows
        if not rows and dataset_id:
            rows = await fetch_dataset_rows(dataset_id, str(body.get("split") or "train"))
            rows_source = "huggingface" if rows else "unknown"
        if not rows:
            raise HTTPException(400, "Couldn't determine the dataset size. Pass rows (number of examples).")
        snap = state.probe.snapshot()
        gpu = snap.gpus[0] if snap.gpus else None
        free_gb = (sum(g.vram_free for g in snap.gpus) / 1e9) if snap.gpus else 0
        result = estimate_training(
            params_b=float(params_b), rows=int(rows), epochs=float(body.get("epochs") or 1),
            seq_len=int(body.get("seq_len") or 2048), avg_tokens=body.get("avg_tokens"),
            method="full" if body.get("backend") == "llama" else str(body.get("method") or "lora"),
            gpus=max(1, len(snap.gpus)), gpu_name=(gpu.name if gpu else snap.accelerator_label),
            batch_size=int(body.get("batch_size") or 1), grad_accum=int(body.get("grad_accum") or 1))
        if body.get("backend") == "llama":
            result["backend_note"] = "llama.cpp native full fine-tune estimate (weights + optimizer live in RAM)"
        result.update({"rows_source": rows_source, "free_vram_gb": round(free_gb, 1),
                       "free_ram_gb": round(snap.ram_available / 1e9, 1),
                       "fits": bool(free_gb and result["est_vram_gb"] <= free_gb),
                       "ram_fits": bool(result["est_ram_gb"] <= snap.ram_available / 1e9),
                       "datasets": body.get("_dataset_rows") or []})
        return result

    @app.post("/_kui/api/train/finetune")
    async def create_finetune(request: Request, body: dict = Body(...)):
        require_admin(request)
        try:
            return await state.train.create_finetune(body)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.post("/_kui/api/train/quantize")
    async def create_quantize(request: Request, body: dict = Body(...)):
        require_admin(request)
        try:
            return await state.train.create_quantize(body)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.post("/_kui/api/train/{job_id}/stop")
    async def stop_train_job(request: Request, job_id: str):
        require_admin(request)
        if not await state.train.stop(job_id):
            raise HTTPException(404, "No such training job")
        return {"ok": True}

    @app.get("/_kui/api/train/{job_id}/logs")
    async def train_job_logs(request: Request, job_id: str):
        require_admin(request)
        if job_id not in state.train.jobs:
            raise HTTPException(404, "No such training job")
        return {"lines": state.train.logs(job_id)}

    @app.get("/_kui/api/tunnels")
    async def tunnels(request: Request):
        require_admin(request)
        return state.tunnels.list()

    @app.post("/_kui/api/tunnels/main/restart")
    async def restart_tunnel(request: Request):
        require_admin(request)
        asyncio.create_task(_open_main_tunnel(state))
        return {"ok": True}

    @app.post("/_kui/api/suspend")
    async def suspend_session(request: Request):
        """Freeze a snapshot (settings, deployments, training jobs) into persistent storage + run.sh.

        Nothing is stopped: the current session keeps running. The next launch (or run.sh)
        restores everything from the snapshot.
        """
        require_admin(request)
        return suspend.write_suspend(state)

    @app.post("/_kui/api/suspend/resume")
    async def resume_suspended(request: Request):
        require_admin(request)
        summary = await suspend.resume_suspended(state)
        return summary or {"resumed": False}

    @app.post("/_kui/api/suspend/backup")
    async def suspend_backup(request: Request, body: dict = Body(...)):
        """Zip the persistent home (app state + models/checkpoints) and upload to two Kaggle Datasets.

        Expects {system_dataset, models_dataset}; legacy {dataset: "owner/kaggleui"} derives
        owner/kaggleui-system and owner/kaggleui-models.
        """
        require_admin(request)
        system_dataset = str(body.get("system_dataset") or body.get("dataset") or "").strip()
        models_dataset = str(body.get("models_dataset") or "").strip()
        if system_dataset and not models_dataset:
            models_dataset = system_dataset[:-7] + "-models" if system_dataset.endswith("-system") \
                else system_dataset + "-models"
        for handle in (system_dataset, models_dataset):
            if "/" not in handle or handle.startswith("/") or handle.endswith("/"):
                raise HTTPException(400, "datasets must look like owner/name (e.g. you/kaggleui-system and you/kaggleui-models)")
        return await suspend.start_backup(state, system_dataset, models_dataset)

    @app.post("/_kui/api/suspend/backup/status")
    async def suspend_backup_status(request: Request):
        require_admin(request)
        return suspend.backup_status()

    @app.post("/_kui/api/stop")
    async def stop_and_save(request: Request, body: dict = Body(...)):
        """Save everything (snapshot + dataset/S3 backup), then stop this server.

        local_only: snapshot only (written to the persistent home). Otherwise zips and uploads
        to the chosen targets first; the server terminates only after the backup succeeds.
        """
        require_admin(request)
        delay = min(30.0, max(0.05, float(body.get("delay_seconds") or 2.0)))
        if body.get("local_only"):
            summary = suspend.write_suspend(state)
            asyncio.create_task(suspend.terminate_soon(delay))
            return {"mode": "local", "stopping": True, **summary}
        system_dataset = str(body.get("system_dataset") or "").strip() or None
        models_dataset = str(body.get("models_dataset") or "").strip() or None
        use_s3 = bool(body.get("s3"))
        if use_s3 and not suspend.s3_configured():
            raise HTTPException(400, "S3 storage is not configured — add KAGGLEUI_S3_* keys in "
                                     "Access & API → Keys & tokens first (or run a local-only stop).")
        if bool(system_dataset) != bool(models_dataset):
            raise HTTPException(400, "Give both dataset handles (system + models), S3 only, or local-only.")
        for handle in (system_dataset, models_dataset):
            if handle and ("/" not in handle or handle.startswith("/") or handle.endswith("/")):
                raise HTTPException(400, "datasets must look like owner/name")
        if not use_s3 and not system_dataset:
            raise HTTPException(400, "Choose Kaggle Datasets, S3 storage, or local-only.")

        def _done() -> None:
            asyncio.create_task(suspend.terminate_soon(delay))

        status = await suspend.start_backup(state, system_dataset, models_dataset, s3=use_s3, on_done=_done)
        return {"mode": "backup", "stopping": True, **status}

    @app.get("/_kui/api/preset")
    async def preset(request: Request):
        require_admin(request)
        specs = []
        for d in state.manager.deployments.values():
            if d.status in ("ready", "queued", "installing", "downloading", "loading"):
                specs.append(d.spec)
        p = Preset(settings=state.settings, deployments=specs)
        data = p.model_dump(exclude_defaults=False)
        cell = (f"{INSTALL_LINE}\n\nimport kaggleui\nkaggleui.launch(preset={json.dumps(data)})\n")
        return {"preset": data, "cell": cell}

    @app.websocket("/_kui/ws")
    async def events(ws: WebSocket):
        if not state.auth.is_admin(ws):  # type: ignore[arg-type]
            await ws.close(code=4401)
            return
        await ws.accept()
        q = state.bus.subscribe()

        async def send_events() -> None:
            await ws.send_json({"type": "overview", "data": overview(), "ts": time.time()})
            while True:
                await ws.send_json(await q.get())

        async def wait_disconnect() -> None:
            while (await ws.receive())["type"] != "websocket.disconnect":
                pass

        tasks = [asyncio.create_task(send_events()), asyncio.create_task(wait_disconnect())]
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                task.result()
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            state.bus.unsubscribe(q)

    # =========================================================================================
    # Studio (access password)
    # =========================================================================================
    @app.get("/_kui/api/studio/models")
    async def studio_models(request: Request):
        require_access(request)
        out = []
        for d in state.manager.deployments.values():
            detected = profile(d.spec.model.id, tags=d.info.get("capabilities", [])) if d.spec.modality == "text" else {}
            if d.info.get("reasoning"):
                detected = {"capabilities": d.info.get("capabilities", []), "reasoning": d.info["reasoning"]}
            out.append({"id": d.id, "name": d.served_name, "modality": d.spec.modality, "status": d.status,
                        "message": d.message, "progress": d.progress, "capabilities": d.info.get("capabilities", []),
                        **detected,
                        "controls": d.info.get("controls"), "start_frame": d.info.get("start_frame"),
                        "prompt_conditioning": bool(d.info.get("prompt_conditioning")),
                        "text_input": bool(d.info.get("text_input")), "result_kind": d.info.get("result_kind", "video"),
                        "needs_vlm": bool(d.info.get("needs_vlm")),
                        "options": d.spec.options, "model_id": d.spec.model.id, "source": d.spec.model.source,
                        "adapter": d.info.get("adapter"),
                        "interface": d.interface, "engine": d.spec.model.engine, "runtime": d.info.get("runtime")})
        return out

    @app.get("/_kui/api/studio/worlds/{ident}/content")
    async def studio_world_content(request: Request, ident: str):
        require_access(request)
        try:
            return await openai_gw.world_file_response(request, ident)
        except Exception as exc:
            return openai_gw.openai_error(openai_gw.wrap(exc))

    @app.get("/_kui/api/studio/worlds/{ident}/assets/{path:path}")
    async def studio_world_asset(request: Request, ident: str, path: str):
        require_access(request)
        try:
            return await openai_gw.world_file_response(request, ident, path)
        except Exception as exc:
            return openai_gw.openai_error(openai_gw.wrap(exc))

    @app.websocket("/_kui/studio/ws")
    async def studio(ws: WebSocket):
        await studio_ws(ws, state)

    # =========================================================================================
    # Gradio (path-prefixed proxy)
    # =========================================================================================
    def gradio_target(dep_id: str) -> int:
        dep = state.manager.get(dep_id)
        port = (dep.interface or {}).get("local_port") if dep else None
        if not port or dep.spec.interface != "gradio":
            raise HTTPException(404, "No Gradio app for that deployment")
        return int(port)

    @app.api_route("/gradio/{dep_id}/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "OPTIONS", "HEAD", "PATCH"])
    async def gradio_http(request: Request, dep_id: str, path: str):
        if not state.auth.has_access(request, state.settings):
            if request.method == "GET" and "text/html" in request.headers.get("accept", ""):
                return RedirectResponse(f"/login?next=/gradio/{dep_id}/", status_code=303)
            raise HTTPException(401, "Password required")
        return await proxy_http(request, f"http://127.0.0.1:{gradio_target(dep_id)}", path)

    @app.get("/gradio/{dep_id}")
    async def gradio_root(dep_id: str):
        return RedirectResponse(f"/gradio/{dep_id}/")

    @app.websocket("/gradio/{dep_id}/{path:path}")
    async def gradio_ws(ws: WebSocket, dep_id: str, path: str):
        if not state.auth.has_access(ws, state.settings):  # type: ignore[arg-type]
            await ws.close(code=4401)
            return
        query = ("?" + ws.url.query) if ws.url.query else ""
        await proxy_ws(ws, f"ws://127.0.0.1:{gradio_target(dep_id)}/{path}{query}")

    @app.api_route("/_kui/{path:path}", methods=["POST", "PUT", "PATCH", "DELETE"])
    async def unknown_panel_call(path: str):
        # Without this, a page newer than the server gets a confusing "405 Method Not Allowed".
        raise HTTPException(404, f"This KaggleUI server ({__version__}) doesn't have /_kui/{path}. It's probably "
                                 "older than this page: in the notebook, re-run the KaggleUI cell (it restarts the server).")

    # =========================================================================================
    # Static SPA
    # =========================================================================================
    @app.get("/{path:path}")
    async def spa(request: Request, path: str):
        token = request.query_params.get("token")
        if token is not None:
            target = "/" + path
            if state.auth.check_admin_token(token):
                resp = RedirectResponse(target, status_code=303)
                state.auth.set_admin_cookie(request, resp)
                return resp
            state.auth.record_failure(state.auth.client_ip(request))
            return RedirectResponse(target + "?bad_token=1", status_code=303)
        if ("/" + path).startswith(RESERVED):
            raise HTTPException(404)
        candidate = (STATIC / path).resolve()
        if path and candidate.is_file() and STATIC.resolve() in candidate.parents:
            headers = {"Cache-Control": "public, max-age=31536000, immutable"} if path.startswith("assets/") else {}
            return FileResponse(candidate, headers=headers)
        if path.startswith("assets/"):
            # Never serve index.html for a missing asset: the browser would reject it as a module.
            raise HTTPException(404, f"Static asset not found: {path}. Rebuild the panel or reinstall KaggleUI.")
        index = STATIC / "index.html"
        if index.exists():
            return FileResponse(index, headers={"Cache-Control": "no-cache"})
        return HTMLResponse("<h1>KaggleUI</h1><p>The web UI isn't built. Run <code>pnpm build</code> in <code>web/</code>.</p>")

    return app


# =============================================================================================
# Background tasks
# =============================================================================================

async def _metrics_loop(state: AppState) -> None:
    autosave_left = 30  # 30 iterations x 2s: snapshot about every minute while work is active
    while True:
        await asyncio.sleep(2)
        try:
            snap = await asyncio.to_thread(state.probe.refresh)
            state.bus.publish("metrics", snap.to_dict())
        except Exception:
            pass
        autosave_left -= 1
        if autosave_left <= 0:
            autosave_left = 30
            if os.environ.get("KAGGLEUI_AUTOSAVE", "1") != "0":
                try:
                    active = any(d.status in ("queued", "installing", "downloading", "loading", "ready")
                                 for d in state.manager.deployments.values()) or \
                        any(j["status"] in ("running", "queued") for j in state.train.jobs.values())
                    if active:  # covers hard kills (Colab disconnects, OOM) that never reach shutdown
                        await asyncio.to_thread(suspend.write_suspend, state)
                except Exception:
                    pass


def _write_state(state: AppState, status: str = "running") -> None:
    tunnel = state.tunnels.get("main")
    if tunnel and isinstance(tunnel.proc, PersistentProcess):
        # Keep bookmark tokens and sign-in cookies valid even when an older
        # notebook helper clears state.json before starting the updated server.
        tunnel.proc.save({"credentials": {"admin_token": state.auth.admin_token,
                                          "password": state.auth.password, "api_key": state.auth.api_key}})
    public_url = state.main_url()
    data_status = status
    visible_url = public_url if status == "running" else None
    # A tunnel failure must never hide a healthy server: expose the local URL instead.
    if status == "tunnel_error" and public_url.startswith("http://127.0.0.1"):
        data_status = "running"
        visible_url = public_url
    data = {
        "pid": os.getpid(), "version": __version__, "port": state.port, "status": data_status,
        "url": visible_url,
        "process_started_at": psutil.Process().create_time(),
        "tunnel": (state.tunnels.get("main").info() if state.tunnels.get("main") else None),
        "admin_token": state.auth.admin_token,
        "password": state.auth.password if state.settings.access.password_enabled else None,
        "api_key": state.auth.api_key if state.settings.api.enabled and state.settings.api.require_key else None,
        "updated": time.time(),
    }
    path = state.paths.state_file
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data))
    os.chmod(tmp, 0o600)
    tmp.replace(path)


def _log_tail(path: Path, n: int = 15) -> str:
    try:
        return "\n".join(path.read_text(errors="replace").splitlines()[-n:])
    except OSError:
        return ""


async def _open_main_tunnel(state: AppState) -> bool:
    provider = state.settings.exposure.provider
    await state.tunnels.open("main", state.port, provider)
    _write_state(state, "starting")
    url = await state.tunnels.wait_url("main", timeout=90)
    if not url:
        main_tunnel = state.tunnels.get("main")
        log = state.paths.logs / "tunnel-main.log"
        tail = _log_tail(log)
        diag_url = getattr(main_tunnel, "url", None)
        msg = ("[kaggleui] Public tunnel not confirmed yet (this does NOT stop KaggleUI). "
               f"Local UI is available at {state.local_url()}. "
               "Run kaggleui.restart_tunnel() later or check the tunnel log: "
               f"{log}" + (f"\n{tail}" if tail else ""))
        if diag_url:
            msg += f"\nTunnel URL reported by cloudflared: {diag_url}"
        print(msg, flush=True)
        # Keep serving locally and keep the supervisor retrying; never kill startup for DNS/tunnel lag.
        _write_state(state, "tunnel_error")
        asyncio.create_task(_announce_tunnel_when_ready(state, main_tunnel))
        return False
    _write_state(state)
    if url and provider != "none":
        result = await notify.push(url, state.auth.admin_token)
        if result:
            print(f"[kaggleui] notification {result}", flush=True)
    return True


async def _announce_tunnel_when_ready(state: AppState, tunnel) -> None:
    """Background retry: when DNS/registration finally confirms, publish the public URL."""
    for _ in range(60):
        await asyncio.sleep(10)
        if state.tunnels.get("main") is not tunnel or tunnel.status == "stopped":
            return
        if tunnel.url and tunnel.status == "up":
            try:
                url = await state.tunnels.wait_url("main", timeout=20)
            except Exception:
                url = None
            if url:
                _write_state(state)
                print(f"[kaggleui] public tunnel ready: {url}", flush=True)
                try:
                    await notify.push(url, state.auth.admin_token)
                except Exception:
                    pass
                return


async def _startup(state: AppState) -> None:
    _write_state(state, "starting")
    # Lifespan tasks can run before Uvicorn binds its listening socket. In particular,
    # a local-only tunnel is instant: publishing its URL early raced notebook clients.
    import httpx

    async with httpx.AsyncClient(timeout=1, trust_env=False, verify=state.scheme != "https") as client:
        for _ in range(300):
            try:
                response = await client.get(f"{state.local_url()}/_kui/api/session",
                                            headers={"Authorization": f"Bearer {state.auth.admin_token}"})
                if response.is_success and response.json().get("admin"):
                    break
            except httpx.HTTPError:
                pass
            await asyncio.sleep(.1)
        else:
            _write_state(state, "tunnel_error")
            print("[kaggleui] The local HTTP server did not become ready; no public link was announced.", flush=True)
            return
    suspend.apply_manifest_settings(state)  # restored settings (incl. tunnel provider) for this launch
    ready = await _open_main_tunnel(state)

    last_url = state.main_url()

    def on_tunnel(t) -> None:
        nonlocal last_url
        state.bus.publish("tunnel", t.info())
        if t.name == "main" and t.status == "up" and t.url and t.url != last_url:
            last_url = t.url

            async def announce() -> None:
                url = await state.tunnels.wait_url("main", timeout=30)
                if url and state.tunnels.get("main") is t and t.status == "up":
                    _write_state(state)
                    print(f"[kaggleui] public URL changed: {url}", flush=True)
                    await notify.push(url, state.auth.admin_token)

            asyncio.create_task(announce())

    state.tunnels.on_change = on_tunnel
    if state.preset and not state.updates.blocked:
        for spec in state.preset.deployments:
            state.manager.create(spec)
    try:
        await suspend.resume_suspended(state)
    except Exception as exc:  # noqa: BLE001 - a broken snapshot must never block startup
        print(f"[kaggleui] Suspended-session restore failed: {exc}", flush=True)
    # Always surface a usable link, even if the public tunnel is not confirmed yet.
    try:
        _write_state(state)
    except Exception:
        pass
    print(notify.card_text(state.main_url(), state.auth.admin_token,
                           state.auth.password if state.settings.access.password_enabled else None,
                           state.auth.api_key if state.settings.api.enabled else None), flush=True)
    if not ready:
        print("[kaggleui] Server is running locally; public tunnel will be announced when it confirms. "
              "On notebook runtimes (Colab/Kaggle) also try opening the trycloudflare URL from the tunnel log - "
              "it often works in your browser before local DNS resolves.", flush=True)


def response_json(data) -> Response:
    return JSONResponse(data)

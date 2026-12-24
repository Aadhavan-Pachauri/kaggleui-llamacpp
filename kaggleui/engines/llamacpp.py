"""llama.cpp engine: GGUF text models on ``llama-server``.

Two flavours share this module:

- ``llama_cpp``: upstream llama.cpp (prebuilt release binaries, or a source build).
- ``llama_cpp_prism``: PrismML's llama.cpp fork (``prismml-eng/llama.cpp``), built from source.
  It adds the PQ2_0/PTQ1_0 ternary kernels used by Bonsai-family GGUFs.

The binary can be overridden with ``KAGGLEUI_LLAMACPP_SERVER`` (upstream) or
``KAGGLEUI_PRISM_LLAMACPP_SERVER`` (Prism) so a prebuilt server can be reused.
"""

from __future__ import annotations

import asyncio
import json
import os
import platform
import re
import shutil
import tarfile
import zipfile
from pathlib import Path

import httpx

from ..capabilities import profile
from ..catalog import hf
from ..proc import ManagedProcess, run_cmd
from ..schemas import DeploymentSpec
from ..util import free_port, which
from .base import OpenAIUpstream
from .context import DeployError, EngineContext
from .download import hf_download, repo_files

SHARD_RE = re.compile(r"-\d{5}-of-\d{5}\.gguf$", re.I)
UPSTREAM_REPO = "ggml-org/llama.cpp"
PRISM_REPO = "prismml-eng/llama.cpp"

KV_CACHE_TYPES = ("f16", "q8_0", "q4_0", "q4_1", "iq4_nl", "q5_0", "q5_1")

_binaries: dict[str, str] = {}
_quantize_binaries: dict[str, str] = {}
_training_binaries: dict[str, str] = {}


def flavor_of(engine: str) -> str:
    return "prism" if engine == "llama_cpp_prism" else "upstream"


# -- binary install --------------------------------------------------------------------------

def _override(flavor: str) -> str | None:
    env = "KAGGLEUI_PRISM_LLAMACPP_SERVER" if flavor == "prism" else "KAGGLEUI_LLAMACPP_SERVER"
    value = os.environ.get(env)
    return value if value and Path(value).exists() else None


async def _github_json(client: httpx.AsyncClient, url: str) -> dict:
    headers = {"Accept": "application/vnd.github+json"}
    if token := os.environ.get("GITHUB_TOKEN"):
        headers["Authorization"] = f"Bearer {token}"
    r = await client.get(url, headers=headers)
    r.raise_for_status()
    return r.json()


async def _download_file(ctx: EngineContext, client: httpx.AsyncClient, url: str, dest: Path) -> None:
    ctx.progress("installing", 0.0, f"Downloading {dest.name}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    async with client.stream("GET", url, follow_redirects=True) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length") or 0)
        got = 0
        with tmp.open("wb") as f:
            async for chunk in r.aiter_bytes(1 << 20):
                f.write(chunk)
                got += len(chunk)
                if total:
                    ctx.progress("installing", got / total, f"Downloading {dest.name}: {got / 1e6:.0f} MB")
    tmp.replace(dest)


def _extract(archive: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    if archive.name.endswith((".tar.gz", ".tgz")):
        with tarfile.open(archive) as t:
            t.extractall(dest, filter="data")
    elif archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as z:
            z.extractall(dest)
    else:
        raise DeployError(f"Unsupported archive {archive.name}")


def _find_in(root: Path, names: tuple[str, ...]) -> str | None:
    for name in names:
        for p in sorted(root.rglob(name + "*")):
            if p.is_file() and os.access(p, os.X_OK) and not p.name.endswith((".dll", ".exe")):
                return str(p)
    return None


def _find_server(root: Path) -> str | None:
    for p in sorted(root.rglob("llama-server*")):
        if p.is_file() and os.access(p, os.X_OK) and not p.name.endswith((".dll", ".exe")):
            return str(p)
    for p in sorted(root.rglob("llama-server")):
        if p.is_file():
            os.chmod(p, 0o755)
            return str(p)
    return None


async def _install_upstream(ctx: EngineContext, client: httpx.AsyncClient) -> str:
    if platform.system() == "Darwin":
        exe = which("llama-server", [ctx.paths.bin])
        if exe:
            return exe
        raise DeployError("llama.cpp isn't installed. Run `brew install llama.cpp`, or set "
                          "KAGGLEUI_LLAMACPP_SERVER to a llama-server binary.")
    if (ctx.hw.min_sm or 0) and (ctx.hw.min_sm or 0) < 75:
        # Prebuilt CUDA binaries no longer ship sm<75 (Pascal, e.g. P4000/P100) kernels; build for this GPU.
        return await _build_from_source(ctx, UPSTREAM_REPO, "llama.cpp")
    try:
        release = await _github_json(client, f"https://api.github.com/repos/{UPSTREAM_REPO}/releases/latest")
    except httpx.HTTPError as exc:
        raise DeployError(f"Couldn't reach GitHub to install llama.cpp: {exc}") from exc
    tag = release.get("tag_name") or "latest"
    assets = release.get("assets") or []
    names = [a["name"] for a in assets]
    want_cuda = bool(ctx.gpus)
    ubuntu = [n for n in names if "ubuntu" in n and ("x64" in n or "amd64" in n)]
    pick = next((n for n in ubuntu if want_cuda and "cuda" in n), None) or next((n for n in ubuntu if "cuda" not in n), None)
    if not pick:
        raise DeployError("No prebuilt llama.cpp server for this platform. Set KAGGLEUI_LLAMACPP_SERVER "
                          "or build it from source: https://github.com/ggml-org/llama.cpp")
    target = ctx.paths.bin / f"llamacpp-{tag}"
    exe = _find_server(target)
    if exe:
        return exe
    by_name = {a["name"]: a for a in assets}
    await _download_file(ctx, client, by_name[pick]["browser_download_url"], target / pick)
    # CUDA builds link against the CUDA runtime shipped as a separate cudart archive.
    cudart = next((n for n in names if n.startswith("cudart") and "ubuntu" in n and ("x64" in n or "amd64" in n)
                   and "cuda" in n), None)
    if want_cuda and cudart:
        await _download_file(ctx, client, by_name[cudart]["browser_download_url"], target / cudart)
        _extract(target / cudart, target)
        (target / cudart).unlink(missing_ok=True)
    _extract(target / pick, target)
    (target / pick).unlink(missing_ok=True)
    exe = _find_server(target)
    if not exe:
        raise DeployError(f"llama.cpp archive {pick} didn't contain llama-server")
    return exe


def _cuda_stub_dirs() -> list[str]:
    """Dirs that hold libcuda.so (driver stub), which CMake needs for CUDA::cuda_driver."""
    cuda = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH") or "/usr/local/cuda"
    candidates = [f"{cuda}/lib64/stubs", f"{cuda}/targets/x86_64-linux/lib/stubs",
                  f"{cuda}/targets/aarch64-linux/lib/stubs", "/usr/local/cuda/lib64/stubs",
                  "/usr/local/nvidia/lib64"]
    return [d for d in candidates if Path(d, "libcuda.so").exists() or Path(d, "libcuda.so.1").exists()]


async def _apply_prism_patches(ctx: EngineContext, src: Path) -> None:
    """Apply KaggleUI's patches (kaggleui/patches/*.patch) to a fresh PrismML clone, live.

    Idempotent: already-applied patches are detected via reverse-check. A freshly applied
    patch deletes the build dir so the next build picks the changes up. Failures only warn —
    an unpatched build is better than no build.
    """
    patch_dir = Path(__file__).parent / "patches"
    if not patch_dir.is_dir():
        return
    for patch in sorted(patch_dir.glob("*.patch")):
        rc_check = await run_cmd(["git", "-C", str(src), "apply", "--check", str(patch)])
        if rc_check == 0:
            rc = await run_cmd(["git", "-C", str(src), "apply", str(patch)], on_line=ctx.log)
            if rc == 0:
                ctx.log(f"Applied patch {patch.name} to the PrismML fork")
                shutil.rmtree(src / "build", ignore_errors=True)
            else:
                ctx.log(f"WARNING: patch {patch.name} failed to apply; continuing unpatched")
        else:
            rc_rev = await run_cmd(["git", "-C", str(src), "apply", "--reverse", "--check", str(patch)])
            if rc_rev == 0:
                ctx.log(f"Patch {patch.name} already applied to the PrismML fork")
            else:
                ctx.log(f"WARNING: patch {patch.name} does not apply cleanly (fork may have moved); continuing unpatched")


async def _build_from_source(ctx: EngineContext, repo: str, label: str,
                             targets: tuple[str, ...] = ("llama-server",)) -> str:
    src = ctx.paths.src / repo.split("/")[1]
    if not (src / "CMakeLists.txt").exists():
        ctx.progress("installing", None, f"Fetching {label} source")
        rc = await run_cmd(["git", "clone", "--depth", "1", f"https://github.com/{repo}.git", str(src)], on_line=ctx.log)
        if rc != 0:
            raise DeployError(f"Couldn't clone {repo}. Is Internet enabled?")
    if repo == PRISM_REPO:
        await _apply_prism_patches(ctx, src)
    exe = _find_in(src / "build", targets)
    if exe:
        return exe
    ctx.progress("installing", None, f"Building {label} (this takes a while)")
    cpu = os.cpu_count() or 2
    ninja = which("ninja", [])
    ccache = which("ccache", [])
    cfg = ["cmake", "-B", "build", "-DCMAKE_BUILD_TYPE=Release", "-DLLAMA_CURL=OFF", "-DGGML_NATIVE=ON"]
    if ninja:
        cfg += ["-G", "Ninja"]
    if ccache:
        cfg += [f"-DCMAKE_C_COMPILER_LAUNCHER={ccache}", f"-DCMAKE_CXX_COMPILER_LAUNCHER={ccache}"]
    if ctx.gpus:
        cfg += ["-DGGML_CUDA=ON"]
        arch = os.environ.get("CMAKE_CUDA_ARCHITECTURES") or (str(ctx.hw.min_sm) if ctx.hw.min_sm else None)
        if arch:
            cfg += [f"-DCMAKE_CUDA_ARCHITECTURES={arch}"]
        if ccache:
            cfg += [f"-DCMAKE_CUDA_COMPILER_LAUNCHER={ccache}"]
        stubs = _cuda_stub_dirs()
        if stubs:
            existing = os.environ.get("CMAKE_LIBRARY_PATH", "")
            cfg += [f"-DCMAKE_LIBRARY_PATH={';'.join([*stubs, *([existing] if existing else [])])}"]
    rc = await run_cmd(cfg, cwd=src, on_line=ctx.log)
    if rc != 0 and ctx.gpus:
        # CUDA 13 + Kaggle: CMake may still miss CUDA::cuda_driver. VMM is optional, so retry without it.
        ctx.log("Retrying CMake with GGML_CUDA_NO_VMM=ON (CUDA driver stub not found)")
        rc = await run_cmd([*cfg, "-DGGML_CUDA_NO_VMM=ON"], cwd=src, on_line=ctx.log)
    if rc != 0:
        raise DeployError(f"Configuring {label} failed: see the deployment log")
    rc = await run_cmd(["cmake", "--build", "build", "--config", "Release", *sum(
        [["--target", t] for t in targets], []), "--parallel", str(cpu)], cwd=src, on_line=ctx.log)
    if rc != 0:
        raise DeployError(f"Building {label} failed: see the deployment log")
    exe = _find_in(src / "build", targets)
    if not exe:
        raise DeployError(f"{label} built but {targets[0]} wasn't found")
    return exe


async def server_binary(ctx: EngineContext, engine: str) -> str:
    flavor = flavor_of(engine)
    if exe := _binaries.get(flavor):
        return exe
    exe = _override(flavor) or which("llama-server", [ctx.paths.bin])
    if not exe:
        async with httpx.AsyncClient(timeout=30, follow_redirects=True) as client:
            if flavor == "prism":
                exe = await _build_from_source(ctx, PRISM_REPO, "PrismML llama.cpp")
            else:
                exe = await _install_upstream(ctx, client)
    _binaries[flavor] = exe
    return exe


async def quantize_binary(ctx: EngineContext, engine: str) -> str:
    """The ``llama-quantize`` binary for a flavour (upstream download or PrismML build)."""
    flavor = flavor_of(engine)
    if exe := _quantize_binaries.get(flavor):
        return exe
    env = "KAGGLEUI_PRISM_LLAMACPP_QUANTIZE" if flavor == "prism" else "KAGGLEUI_LLAMACPP_QUANTIZE"
    override = os.environ.get(env)
    exe = override if override and Path(override).exists() else which("llama-quantize", [ctx.paths.bin])
    if not exe and flavor == "upstream":
        server = await server_binary(ctx, engine)
        sibling = Path(server).parent / "llama-quantize"
        exe = str(sibling) if sibling.exists() else None
    if not exe:
        if flavor == "prism":
            exe = await _build_from_source(ctx, PRISM_REPO, "PrismML llama.cpp", targets=("llama-quantize",))
        else:
            server = await server_binary(ctx, engine)
            exe = _find_in(Path(server).parent, ("llama-quantize",))
            if not exe:
                raise DeployError("llama-quantize wasn't found next to llama-server. Set KAGGLEUI_LLAMACPP_QUANTIZE.")
    _quantize_binaries[flavor] = exe
    return exe


def convert_script(ctx: EngineContext) -> str | None:
    """Path to llama.cpp's ``convert_hf_to_gguf.py`` in an existing source clone, if any."""
    for name in ("llama.cpp", "llama.cpp-upstream"):
        script = ctx.paths.src / name / "convert_hf_to_gguf.py"
        if script.exists():
            return str(script)
    return None


async def training_binary(ctx: EngineContext, engine: str) -> str:
    """The ``llama-finetune`` binary for a flavour (upstream download or PrismML build)."""
    flavor = flavor_of(engine)
    if exe := _training_binaries.get(flavor):
        return exe
    env = "KAGGLEUI_PRISM_LLAMACPP_FINETUNE" if flavor == "prism" else "KAGGLEUI_LLAMACPP_FINETUNE"
    override = os.environ.get(env)
    exe = override if override and Path(override).exists() else which("llama-finetune", [ctx.paths.bin])
    if not exe and flavor == "upstream":
        server = await server_binary(ctx, engine)
        sibling = Path(server).parent / "llama-finetune"
        exe = str(sibling) if sibling.exists() else None
    if not exe:
        if flavor == "prism":
            exe = await _build_from_source(ctx, PRISM_REPO, "PrismML llama.cpp", targets=("llama-finetune",))
        else:
            server = await server_binary(ctx, engine)
            exe = _find_in(Path(server).parent, ("llama-finetune",))
            if not exe:
                raise DeployError("llama-finetune wasn't found next to llama-server. "
                                  "Build llama.cpp from source, or set KAGGLEUI_LLAMACPP_FINETUNE.")
    _training_binaries[flavor] = exe
    return exe


# -- model files -----------------------------------------------------------------------------

def _pick_gguf(root: Path) -> Path:
    files = sorted(root.rglob("*.gguf")) if root.is_dir() else [root]
    files = [f for f in files if "mmproj" not in f.name.lower()]
    firsts = [f for f in files if not SHARD_RE.search(f.name) or "-00001-of-" in f.name]
    if not firsts:
        raise DeployError(f"No loadable .gguf file in {root}")
    return firsts[0]


def _pick_mmproj(root: Path, model: Path | None = None) -> Path | None:
    """Vision projector (mmproj*.gguf) sitting next to the model, if the repo ships one."""
    if model is not None and model.is_file():
        base = model.parent
    elif root.is_dir():
        base = root
    elif root.is_file():
        base = root.parent
    else:
        return None
    found = sorted(p for p in base.rglob("*.gguf") if "mmproj" in p.name.lower())
    if not found:
        return None
    # Prefer the full-precision projector; that is what llama.cpp expects next to the main GGUF.
    return next((p for p in found if "f16" in p.name.lower()), found[0])


async def model_files(spec: DeploymentSpec, ctx: EngineContext) -> tuple[Path, Path | None]:
    """(main GGUF, vision projector or None) for this deployment."""
    if spec.model.source == "attached":
        model = _pick_gguf(Path(spec.model.id))
        return model, _pick_mmproj(model.parent, model)
    if spec.model.source == "ollama":
        raise DeployError("llama.cpp runs GGUF files, not Ollama tags. Pick a Hugging Face GGUF repo "
                          "or an attached .gguf file, or keep the Ollama engine for this model.")
    revision = spec.options.get("revision")
    siblings = await repo_files(spec.model.id, revision=revision)
    variants = hf.gguf_variants(siblings)
    if not variants:
        raise DeployError(f"{spec.model.id} has no .gguf files. Pick a GGUF repository or another engine.")
    want = (spec.model.variant or "").upper()
    chosen = next((v for v in variants if v["quant"].upper() == want), None) or variants[0]
    patterns = list(chosen["files"])
    patterns += [s["rfilename"] for s in siblings
                 if "mmproj" in s.get("rfilename", "").lower() and s.get("rfilename", "").lower().endswith(".gguf")]
    root = Path(await hf_download(ctx, spec.model.id, patterns, chosen["size"], revision=revision))
    model = _pick_gguf(root / chosen["files"][0] if (root / chosen["files"][0]).exists() else root)
    return model, _pick_mmproj(root, model)


async def model_path(spec: DeploymentSpec, ctx: EngineContext) -> Path:
    return (await model_files(spec, ctx))[0]


# -- launch ----------------------------------------------------------------------------------

def gguf_block_count(path) -> int | None:
    """Block (layer) count from GGUF metadata — a tiny streaming header parse, no gguf-py needed."""
    import struct

    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    fmts = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
    try:
        with open(path, "rb") as f:
            def read(n: int) -> bytes:
                data = f.read(n)
                if len(data) < n:
                    raise struct.error("eof")
                return data

            def read_str() -> str:
                (length,) = struct.unpack("<Q", read(8))
                return read(length).decode("utf-8", "replace")

            def skip_bytes(n: int) -> None:
                f.seek(n, 1)

            def skip_value(vtype: int):
                if vtype == 8:  # string
                    return read_str()
                if vtype == 9:  # array: element type + count + elements (skipped)
                    (etype,) = struct.unpack("<I", read(4))
                    (count,) = struct.unpack("<Q", read(8))
                    if etype == 8:
                        for _ in range(count):
                            (length,) = struct.unpack("<Q", read(8))
                            skip_bytes(length)
                    elif etype in sizes:
                        skip_bytes(sizes[etype] * count)
                    else:
                        raise struct.error("bad array type")
                    return None
                if vtype not in sizes:
                    raise struct.error("bad type")
                return struct.unpack("<" + fmts[vtype], read(sizes[vtype]))[0]

            if read(4) != b"GGUF":
                return None
            struct.unpack("<I", read(4))  # version
            struct.unpack("<Q", read(8))  # tensor count
            (kv_count,) = struct.unpack("<Q", read(8))
            for _ in range(kv_count):
                key = read_str()
                (vtype,) = struct.unpack("<I", read(4))
                value = skip_value(vtype)
                if key.endswith(".block_count") and isinstance(value, int):
                    return value
    except (OSError, struct.error):
        return None
    return None


def server_args(spec: DeploymentSpec, path: Path, port: int, ctx: EngineContext,
                mmproj: Path | None = None, weights_bytes: int | None = None,
                block_count: int | None = None) -> list[str]:
    """llama-server flags from the deployment options (LM Studio-style knobs).

    ``--jinja`` is always on: tool calling and template kwargs need it. When the repo ships a
    vision projector it is passed with ``--mmproj`` so image inputs actually reach the model.
    """
    o = spec.options
    ctx_len = int(o.get("ctx") or 8192)
    parallel = max(1, int(o.get("parallel") or 1))
    gpu_layers = o.get("n_gpu_layers")
    if gpu_layers is None:
        gpu_layers = 999 if ctx.gpus else 0
        # Small-VRAM GPUs (e.g. 8 GB): cap layers to the share of the weights that fits,
        # so the rest runs from RAM instead of OOM-crashing the load.
        if ctx.gpus and weights_bytes and block_count and ctx.hw.gpus:
            total_vram = sum(g.vram_total for g in ctx.hw.gpus)
            if total_vram and weights_bytes > total_vram * 0.88:
                frac = max(0.0, min(1.0, (total_vram * 0.88) / weights_bytes))
                gpu_layers = max(0, round(block_count * frac))
    kv = str(o.get("kv_cache_type") or "f16")
    kv_k = str(o.get("kv_cache_type_k") or kv)
    kv_v = str(o.get("kv_cache_type_v") or kv)
    for name, value in (("kv_cache_type", kv), ("kv_cache_type_k", kv_k), ("kv_cache_type_v", kv_v)):
        if value not in KV_CACHE_TYPES:
            raise DeployError(f"Unknown {name} '{value}'. Use one of: {', '.join(KV_CACHE_TYPES)}")
    flash = str(o.get("flash_attn") or ("on" if kv_k != "f16" or kv_v != "f16" else "auto"))
    args = [
        "--model", str(path), "--host", "127.0.0.1", "--port", str(port),
        "--alias", ctx.served_name,
        "--ctx-size", str(ctx_len), "--parallel", str(parallel),
        "--n-gpu-layers", str(int(gpu_layers)),
        "--jinja",
    ]
    projector = mmproj
    if o.get("mmproj"):
        projector = Path(str(o["mmproj"]))
    if projector is not None and not o.get("disable_mmproj"):
        args += ["--mmproj", str(projector)]
    if o.get("image_min_tokens"):
        args += ["--image-min-tokens", str(int(o["image_min_tokens"]))]
    if o.get("image_max_tokens"):
        args += ["--image-max-tokens", str(int(o["image_max_tokens"]))]
    if o.get("media_path"):
        args += ["--media-path", str(o["media_path"])]
    if o.get("chat_template"):
        args += ["--chat-template", str(o["chat_template"])]
    if o.get("seed") is not None:
        args += ["--seed", str(int(o["seed"]))]
    if kv_k != "f16":
        args += ["--cache-type-k", kv_k]
    if kv_v != "f16":
        args += ["--cache-type-v", kv_v]
    if flash in ("on", "off"):
        args += ["--flash-attn", flash]
    if int(o.get("n_cpu_moe") or 0) > 0:
        args += ["--n-cpu-moe", str(int(o["n_cpu_moe"]))]
    if o.get("batch_size"):
        args += ["--batch-size", str(int(o["batch_size"]))]
    if o.get("ubatch_size"):
        args += ["--ubatch-size", str(int(o["ubatch_size"]))]
    if o.get("threads"):
        args += ["--threads", str(int(o["threads"]))]
    if o.get("tensor_split"):
        args += ["--tensor-split", str(o["tensor_split"])]
    if o.get("split_mode"):
        args += ["--split-mode", str(o["split_mode"])]
    if o.get("main_gpu") is not None:
        args += ["--main-gpu", str(int(o["main_gpu"]))]
    if o.get("rope_freq_base"):
        args += ["--rope-freq-base", str(float(o["rope_freq_base"]))]
    if o.get("rope_freq_scale"):
        args += ["--rope-freq-scale", str(float(o["rope_freq_scale"]))]
    if o.get("cache_reuse"):
        args += ["--cache-reuse", str(int(o["cache_reuse"]))]
    if o.get("defrag_thold") is not None:
        args += ["--defrag-thold", str(float(o["defrag_thold"]))]
    if o.get("keep"):
        args += ["--keep", str(int(o["keep"]))]
    if o.get("poll"):
        args += ["--poll", str(int(o["poll"]))]
    if o.get("prio"):
        args += ["--prio", str(int(o["prio"]))]
    if o.get("numa"):
        args += ["--numa", str(o["numa"])]
    if o.get("repeat_penalty"):
        args += ["--repeat-penalty", str(float(o["repeat_penalty"]))]
    if o.get("temperature") is not None:
        args += ["--temp", str(float(o["temperature"]))]
    if o.get("top_k"):
        args += ["--top-k", str(int(o["top_k"]))]
    if o.get("top_p"):
        args += ["--top-p", str(float(o["top_p"]))]
    if o.get("min_p"):
        args += ["--min-p", str(float(o["min_p"]))]
    if o.get("mlock"):
        args.append("--mlock")
    if o.get("no_mmap"):
        args.append("--no-mmap")
    if o.get("no_kv_offload"):
        args.append("--no-kv-offload")
    if o.get("no_context_shift"):
        args.append("--no-context-shift")
    if o.get("cont_batching") is False:
        args.append("--no-cont-batching")
    if o.get("warmup") is False:
        args.append("--no-warmup")
    if o.get("metrics"):
        args.append("--metrics")
    if o.get("embeddings"):
        args.append("--embeddings")
    adapters = o.get("lora_adapters") or o.get("lora") or []
    if isinstance(adapters, str):
        adapters = [adapters]
    for adapter in adapters:
        args += ["--lora", str(adapter)]
        if o.get("lora_scale"):
            args += ["--lora-scale", str(float(o["lora_scale"]))]
    return args


async def deploy(spec: DeploymentSpec, ctx: EngineContext) -> tuple[OpenAIUpstream, dict]:
    if spec.modality != "text":
        raise DeployError("llama.cpp serves text and embedding models. Pick another engine for this modality.")
    path, mmproj = await model_files(spec, ctx)
    exe = await server_binary(ctx, spec.model.engine)
    port = free_port()
    try:
        weights_bytes = path.stat().st_size
    except OSError:
        weights_bytes = None
    cmd = [exe, *server_args(spec, path, port, ctx, mmproj=mmproj, weights_bytes=weights_bytes,
                             block_count=gguf_block_count(path))]
    env = ctx.env()
    # Release archives ship shared libraries next to the binary.
    libdir = str(Path(exe).parent)
    env["LD_LIBRARY_PATH"] = os.pathsep.join(p for p in (libdir, env.get("LD_LIBRARY_PATH")) if p)
    proc = ManagedProcess(f"llamacpp-{ctx.dep_id}", cmd, env=env,
                          log_path=ctx.paths.logs / f"{ctx.dep_id}-llamacpp.log", on_line=ctx.log)
    ctx.processes.append(proc)
    flavor = "PrismML llama.cpp" if flavor_of(spec.model.engine) == "prism" else "llama.cpp"
    ctx.progress("loading", None, f"Starting {flavor} (loading weights)")
    await proc.start()
    base = f"http://127.0.0.1:{port}"
    async with httpx.AsyncClient(timeout=5) as c:
        for _ in range(900):
            if not proc.running:
                raise DeployError(f"{flavor} exited: " + " | ".join(list(proc.tail)[-5:]))
            try:
                r = await c.get(f"{base}/health")
                if r.status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            await asyncio.sleep(1)
        else:
            raise DeployError(f"{flavor} didn't become ready within 15 minutes")
    detected = profile(spec.model.id)
    caps = set(detected["capabilities"])
    if mmproj is not None:
        caps.add("vision")
    props: dict = {}
    try:
        async with httpx.AsyncClient(timeout=10) as c:
            r = await c.get(f"{base}/props")
            if r.status_code == 200:
                props = r.json()
    except httpx.HTTPError:
        props = {}
    template = str(props.get("chat_template") or "")
    if template:
        # The loaded GGUF's own template decides whether tools/reasoning controls really exist.
        from_template = profile(spec.model.id, template=template)
        caps |= set(from_template["capabilities"])
        if from_template["reasoning"].get("supported") is not None:
            detected["reasoning"] = from_template["reasoning"]
    modalities = props.get("modalities") or props.get("capabilities") or []
    if isinstance(modalities, list) and any(str(m).lower() in ("vision", "image") for m in modalities):
        caps.add("vision")
    detected["capabilities"] = sorted(caps)
    n_ctx = int(props.get("n_ctx") or spec.options.get("ctx") or 8192)
    info = {"port": port, "path": str(path), "backend": spec.model.engine,
            "mmproj": str(mmproj) if mmproj else None,
            "vision": "vision" in caps, "tools": "tools" in caps,
            "n_ctx": n_ctx,
            "kv_cache_type": spec.options.get("kv_cache_type") or "f16", **detected}
    return OpenAIUpstream(base, ctx.served_name, template_thinking=True, profile=detected), info


def write_preset_example() -> str:
    """A minimal preset showing the new runtime + settings fields (used in docs/tests)."""
    return json.dumps({"deployments": [{
        "modality": "text",
        "model": {"source": "hf", "id": "unsloth/Qwen3-4B-GGUF", "variant": "Q4_K_M", "engine": "llama_cpp"},
        "options": {"ctx": 32768, "kv_cache_type": "q8_0", "seed": 42, "parallel": 4, "n_gpu_layers": 999},
    }]}, indent=2)

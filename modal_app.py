"""Run KaggleUI on Modal (serverless GPU runner).

Deploy:
    pip install -q modal
    modal token set            # or set MODAL_TOKEN_ID / MODAL_TOKEN_SECRET
    modal deploy modal_app.py  # prints your public https://…modal.run URL

The whole KaggleUI server (panel + model engines + training) runs in one Modal
container with a GPU attached; everything persistent (models, venvs, compiled
llama.cpp/PrismML builds, suspend snapshots) lives on the `kaggleui-home`
Modal Volume mounted at /data, so it survives container recycling.
Change `gpu=` below to taste: "L4" (24 GB, good value), "T4" (16 GB), "A10G" (24 GB),
"L40S" (48 GB), "A100-40GB". `scaledown_window` keeps the container (and any loaded
models / running training) alive that long after the last request — raise it while
actively using the panel; processes themselves do not survive container recycling,
but the suspend snapshot + Stop backup/restore flows do (see README).

Optional secrets (Modal → Secrets → create `kaggleui`):
    modal secret create kaggleui HF_TOKEN=hf_... KAGGLE_API_TOKEN=KGAT_...
"""

from __future__ import annotations

import os

import modal

app = modal.App("kaggleui")

volume = modal.Volume.from_name("kaggleui-home", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "build-essential", "cmake", "ninja-build", "ccache", "zstd", "curl")
    .pip_install(
        "fastapi", "uvicorn[standard]", "httpx", "websockets", "huggingface_hub>=0.24",
        "psutil", "pyyaml", "python-multipart", "pydantic>=2", "nvidia-ml-py", "numpy>=1.24",
    )
    .add_local_python_source("kaggleui")
)

# Pick the GPU via MODAL_GPU (set by the local launcher UI or in your shell):
#   cpu (free, no card needed) | T4 | L4 | A10G | L40S | A100-40GB | A100-80GB
# Paid GPUs require a payment method on Modal; cpu lets you deploy the panel immediately.
_gpu = (os.environ.get("MODAL_GPU") or "L4").strip()
gpu = None if _gpu.lower() in ("cpu", "none", "") else _gpu
_scaledown = int(os.environ.get("MODAL_SCALEDOWN") or 600)

# No Modal secrets are referenced by default, so `modal deploy` works before any secret
# exists. To inject env secrets (HF_TOKEN, KAGGLE_API_TOKEN, ...), create one first:
#   modal secret create kaggleui HF_TOKEN=hf_...
# then add `secrets=[modal.Secret.from_name("kaggleui")]` to the @app.function below.


@app.function(image=image, volumes={"/data": volume}, gpu=gpu, timeout=86400,
              scaledown_window=_scaledown)
@modal.asgi_app()
def web():
    import os

    os.environ.setdefault("KAGGLEUI_PLATFORM", "modal")
    os.environ.setdefault("KAGGLEUI_HOME", "/data/kaggleui")
    os.environ.setdefault("KAGGLEUI_PERSIST", "1")
    # Modal serves the public HTTPS URL itself; no cloudflare/ngrok tunnel needed.
    from kaggleui.server.run import build_state, make_server

    state = build_state(port=8890, tunnel="none")
    return make_server(state, host="0.0.0.0").config.app

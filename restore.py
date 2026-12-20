#!/usr/bin/env python3
"""Standalone S3 restore for KaggleUI backups (stdlib only, no install needed).

Reads KAGGLEUI_S3_* from the environment, downloads manifest.json + app.zip + models.zip
from the bucket, extracts the app state first, verifies build fingerprints, unzips the
models in a background thread, then hands off to run.sh (which launches KaggleUI and
restores the suspended session; resumed training waits for the models marker).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import shutil
import subprocess
import sys
import threading
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote, urlparse


def log(msg: str) -> None:
    print(f"[restore.py] {msg}", flush=True)


def target() -> dict:
    endpoint = (os.environ.get("KAGGLEUI_S3_ENDPOINT") or "").rstrip("/")
    bucket = os.environ.get("KAGGLEUI_S3_BUCKET") or ""
    access = os.environ.get("KAGGLEUI_S3_ACCESS_KEY") or ""
    secret = os.environ.get("KAGGLEUI_S3_SECRET_KEY") or ""
    if not (endpoint and bucket and access and secret):
        raise SystemExit("S3 backup not configured: set KAGGLEUI_S3_ENDPOINT, KAGGLEUI_S3_BUCKET, "
                         "KAGGLEUI_S3_ACCESS_KEY and KAGGLEUI_S3_SECRET_KEY (Kaggle Secrets or panel keys).")
    region = os.environ.get("KAGGLEUI_S3_REGION") or ("auto" if "r2.cloudflarestorage" in endpoint else "us-east-1")
    prefix = os.environ.get("KAGGLEUI_S3_PREFIX") or "kaggleui-backup/"
    if not prefix.endswith("/"):
        prefix += "/"
    return {"endpoint": endpoint, "bucket": bucket, "access": access, "secret": secret,
            "region": region, "prefix": prefix,
            "style": (os.environ.get("KAGGLEUI_S3_STYLE") or "path").lower()}


def obj_url(cfg: dict, key: str) -> str:
    parsed = urlparse(cfg["endpoint"])
    quoted = quote(key, safe="/-_.~")
    if cfg["style"] == "virtual":
        return f"{parsed.scheme}://{cfg['bucket']}.{parsed.netloc}{parsed.path.rstrip('/')}/{quoted}"
    return f"{cfg['endpoint']}/{cfg['bucket']}/{quoted}"


def signed_headers(method: str, url: str, access: str, secret: str, region: str) -> dict:
    parsed = urlparse(url)
    moment = datetime.now(timezone.utc)
    amzdate = moment.strftime("%Y%m%dT%H%M%SZ")
    datestamp = amzdate[:8]
    body_hash = hashlib.sha256(b"").hexdigest()
    headers = {"host": parsed.netloc, "x-amz-content-sha256": body_hash, "x-amz-date": amzdate}
    signed = sorted(headers)
    canonical = "\n".join([
        method.upper(), parsed.path or "/", parsed.query,
        "".join(f"{k}:{headers[k].strip()}\n" for k in signed),
        ";".join(signed), body_hash])
    scope = f"{datestamp}/{region}/s3/aws4_request"
    to_sign = "\n".join(["AWS4-HMAC-SHA256", amzdate, scope,
                         hashlib.sha256(canonical.encode()).hexdigest()])

    def _sign(key: bytes, msg: str) -> bytes:
        return hmac.new(key, msg.encode(), hashlib.sha256).digest()

    k_signing = _sign(_sign(_sign(_sign(("AWS4" + secret).encode(), datestamp), region), "s3"), "aws4_request")
    signature = hmac.new(k_signing, to_sign.encode(), hashlib.sha256).hexdigest()
    return {"Authorization": (f"AWS4-HMAC-SHA256 Credential={access}/{scope}, "
                             f"SignedHeaders={';'.join(signed)}, Signature={signature}"),
            "x-amz-date": amzdate, "x-amz-content-sha256": body_hash}


def download(cfg: dict, key: str, dest: Path) -> None:
    url = obj_url(cfg, key)
    req = urllib.request.Request(url, method="GET",
                                 headers=signed_headers("GET", url, cfg["access"], cfg["secret"], cfg["region"]))
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(req) as resp, dest.open("wb") as f:
        shutil.copyfileobj(resp, f, length=1 << 20)


def extract(zip_path: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.infolist():
            target = (dest / member.filename).resolve()
            if dest.resolve() not in target.parents and target != dest.resolve():
                continue  # path-traversal guard
            zf.extract(member, dest)


def verify_fingerprints(home: Path) -> None:
    fp = home / "build-fingerprints.json"
    if not fp.exists():
        return
    for rel, digest in json.loads(fp.read_text()).items():
        target = home / rel
        ok = target.exists() and hashlib.sha256(target.read_bytes()).hexdigest() == digest
        if not ok:
            log(f"fingerprint mismatch/missing: {rel} — will rebuild on demand")
            target.unlink(missing_ok=True)


def models_restore(cfg: dict, home: Path) -> None:
    pending = home / ".models-restoring"
    try:
        staging = home / ".restore"
        download(cfg, cfg["prefix"] + "models.zip", staging / "models.zip")
        extract(staging / "models.zip", home)
        (home / "models" / ".restore-done").parent.mkdir(parents=True, exist_ok=True)
        (home / "models" / ".restore-done").touch()
        log("Models restore complete")
    except Exception as exc:  # noqa: BLE001 - marker removal below unblocks training waiters
        log(f"Models restore failed: {exc}")
    finally:
        pending.unlink(missing_ok=True)


def main() -> int:
    cfg = target()
    if Path("/kaggle/working").exists():
        home = Path(os.environ.get("KAGGLEUI_HOME") or "/kaggle/working/kaggleui")
        repo = Path(os.environ.get("KAGGLEUI_REPO") or "/kaggle/working/kaggleui-llamacpp")
    else:
        home = Path(os.environ.get("KAGGLEUI_HOME") or Path.home() / ".kaggleui")
        repo = Path(os.environ.get("KAGGLEUI_REPO") or Path.home() / "kaggleui-llamacpp")
    home.mkdir(parents=True, exist_ok=True)
    staging = home / ".restore"
    try:
        download(cfg, cfg["prefix"] + "manifest.json", staging / "manifest.json")
        log(f"Manifest: {(staging / 'manifest.json').read_text()[:200]}")
    except Exception as exc:  # noqa: BLE001
        log(f"No manifest readable ({exc}); continuing with the zips")
    log("Downloading app.zip…")
    download(cfg, cfg["prefix"] + "app.zip", staging / "app.zip")
    log("Extracting app state…")
    extract(staging / "app.zip", home)
    verify_fingerprints(home)
    (home / ".models-restoring").touch()
    worker = threading.Thread(target=models_restore, args=(cfg, home), daemon=True)
    worker.start()
    log("Models downloading/unzipping in the background; starting KaggleUI now…")
    run_sh = home / "run.sh"
    if not run_sh.exists():
        run_sh = repo / "run.sh"
    rc = subprocess.run(["bash", str(run_sh)]).returncode if run_sh.exists() else 1
    worker.join(timeout=10)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())

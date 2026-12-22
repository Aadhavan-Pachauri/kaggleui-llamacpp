#!/usr/bin/env bash
# KaggleUI one-command restore. Two modes:
#   1) S3-compatible backup (env KAGGLEUI_S3_* set, e.g. from Kaggle Secrets):
#        bash restore.sh            -> delegates to restore.py (download, unzip, run)
#   2) Kaggle Datasets backup:
#        bash restore.sh <owner>/kaggleui-system <owner>/kaggleui-models
# Order: app state first -> KaggleUI starts (restores the suspended session) ->
# models.zip unzips in the BACKGROUND; resumed training waits for the done-marker.
set -e
export KAGGLEUI_PERSIST=1
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
if [ -d /storage ] && [ -d /notebooks ]; then
  HOME_DIR="${KAGGLEUI_HOME:-/storage/kaggleui}"
  REPO_DIR="${KAGGLEUI_REPO:-/storage/kaggleui-llamacpp}"
  BACKUP_DIR="${KAGGLEUI_BACKUP_DIR:-/storage/backup}"
elif [ -d /content/drive/MyDrive ]; then
  HOME_DIR="${KAGGLEUI_HOME:-/content/drive/MyDrive/kaggleui}"
  REPO_DIR="${KAGGLEUI_REPO:-/content/kaggleui-llamacpp}"
  BACKUP_DIR="${KAGGLEUI_BACKUP_DIR:-/content/backup}"
elif [ -d /kaggle/working ]; then
  HOME_DIR="${KAGGLEUI_HOME:-/kaggle/working/kaggleui}"
  REPO_DIR="${KAGGLEUI_REPO:-/kaggle/working/kaggleui-llamacpp}"
  BACKUP_DIR="${KAGGLEUI_BACKUP_DIR:-/kaggle/working/backup}"
else
  HOME_DIR="${KAGGLEUI_HOME:-$HOME/.kaggleui}"
  REPO_DIR="${KAGGLEUI_REPO:-$HOME/kaggleui-llamacpp}"
  BACKUP_DIR="${KAGGLEUI_BACKUP_DIR:-$HOME/.kaggleui-backup}"
fi
# Inside Kaggle, pull backup keys from Kaggle Secrets when not already in the environment.
if [ -z "${KAGGLEUI_S3_BUCKET:-}" ] && [ -d /kaggle/input ]; then
  eval "$(python3 - <<'PYEOF' 2>/dev/null || true
try:
    from kaggle_secrets import UserSecretsClient
    import shlex
    c = UserSecretsClient()
    for n in ("KAGGLEUI_S3_ENDPOINT","KAGGLEUI_S3_BUCKET","KAGGLEUI_S3_ACCESS_KEY",
              "KAGGLEUI_S3_SECRET_KEY","KAGGLEUI_S3_REGION","KAGGLEUI_S3_PREFIX"):
        try:
            v = c.get_secret(n)
        except Exception:
            v = None
        if v:
            print(f"export {n}={shlex.quote(v)}")
except Exception:
    pass
PYEOF
)"
fi
# Ensure the KaggleUI code is present (restore.py lives there).
if [ ! -f "$REPO_DIR/pyproject.toml" ]; then
  echo "[restore.sh] Cloning KaggleUI into $REPO_DIR"
  git clone https://github.com/Aadhavan-Pachauri/kaggleui-llamacpp.git "$REPO_DIR"
else
  cd "$REPO_DIR" && (git pull --ff-only || true)
fi
# Mode 1: S3-compatible backup.
if [ -n "${KAGGLEUI_S3_BUCKET:-}" ] && [ -n "${KAGGLEUI_S3_ACCESS_KEY:-}" ]; then
  echo "[restore.sh] S3 backup detected (bucket $KAGGLEUI_S3_BUCKET) — delegating to restore.py"
  exec python3 "$REPO_DIR/restore.py"
fi
# Mode 2: two Kaggle Datasets (mounted preferred, kagglehub download fallback).
SYSTEM_DS="${1:-$KAGGLEUI_SYSTEM_DATASET}"
MODELS_DS="${2:-$KAGGLEUI_MODELS_DATASET}"
if [ -z "$SYSTEM_DS" ]; then
  echo "usage: bash restore.sh <owner>/kaggleui-system <owner>/kaggleui-models" >&2
  echo "   or set KAGGLEUI_S3_* env (S3-compatible backup) and run: bash restore.sh" >&2
  exit 1
fi
if [ -z "$MODELS_DS" ]; then
  case "$SYSTEM_DS" in
    *-system) MODELS_DS="${SYSTEM_DS%-system}-models" ;;
    *) MODELS_DS="${SYSTEM_DS}-models" ;;
  esac
fi
extract() { # extract <zip> <dest>
  if command -v unzip >/dev/null 2>&1; then unzip -o -q "$1" -d "$2";
  else python3 -m zipfile -e "$1" "$2"; fi
}
find_mounted_zip() { # find_mounted_zip <dataset-handle> <zip-name> -> path or empty
  local slug="$1" name="$2" root="${KAGGLEUI_INPUT_DIR:-/kaggle/input}" base
  base="${slug##*/}"
  if [ -f "$root/$base/$name" ]; then echo "$root/$base/$name"; return; fi
  local hit
  hit=$(find "$root" -maxdepth 3 -name "$name" 2>/dev/null | head -n 1)
  [ -n "$hit" ] && echo "$hit"
}
download_dataset() { # download_dataset <handle> <destdir>
  mkdir -p "$2"
  python3 -c "import kagglehub,sys; kagglehub.dataset_download(sys.argv[1], path=sys.argv[2])" "$1" "$2"
}
mkdir -p "$BACKUP_DIR" "$HOME_DIR"
SYS_ZIP=$(find_mounted_zip "$SYSTEM_DS" app.zip)
MOD_ZIP=$(find_mounted_zip "$MODELS_DS" models.zip)
if [ -z "$SYS_ZIP" ] || [ -z "$MOD_ZIP" ]; then
  echo "[restore.sh] Downloading datasets via kagglehub (not mounted)…"
  pip install -q kagglehub 2>/dev/null || pip install -q kagglehub
  [ -z "$SYS_ZIP" ] && download_dataset "$SYSTEM_DS" "$BACKUP_DIR/system"
  [ -z "$MOD_ZIP" ] && download_dataset "$MODELS_DS" "$BACKUP_DIR/models"
  [ -z "$SYS_ZIP" ] && SYS_ZIP="$BACKUP_DIR/system/app.zip"
  [ -z "$MOD_ZIP" ] && MOD_ZIP="$BACKUP_DIR/models/models.zip"
fi
[ -n "$SYS_ZIP" ] && [ -f "$SYS_ZIP" ] || { echo "[restore.sh] app.zip not found for dataset $SYSTEM_DS" >&2; exit 1; }
echo "[restore.sh] Unzipping app state first: $SYS_ZIP"
extract "$SYS_ZIP" "$HOME_DIR"
# Verify compiled-engine fingerprints: reuse matching builds, drop stale ones (they rebuild on demand).
python3 - "$HOME_DIR" <<'PYEOF'
import hashlib, json, sys
from pathlib import Path
home = Path(sys.argv[1])
fp = home / "build-fingerprints.json"
if fp.exists():
    for rel, digest in json.loads(fp.read_text()).items():
        target = home / rel
        ok = target.exists() and hashlib.sha256(target.read_bytes()).hexdigest() == digest
        if not ok:
            print(f"[restore.sh] fingerprint mismatch/missing: {rel} — will rebuild on demand")
            target.unlink(missing_ok=True)
PYEOF
# Models + checkpoints unzip in the background; training jobs wait for .restore-done.
if [ -n "$MOD_ZIP" ] && [ -f "$MOD_ZIP" ]; then
  echo "[restore.sh] Unzipping models in the background: $MOD_ZIP"
  touch "$HOME_DIR/.models-restoring"
  (
    if command -v unzip >/dev/null 2>&1; then unzip -o -q "$MOD_ZIP" -d "$HOME_DIR";
    else python3 -m zipfile -e "$MOD_ZIP" "$HOME_DIR"; fi \
    && touch "$HOME_DIR/models/.restore-done"
    rm -f "$HOME_DIR/.models-restoring"
  ) > "$HOME_DIR/models-restore.log" 2>&1 &
else
  mkdir -p "$HOME_DIR/models" && touch "$HOME_DIR/models/.restore-done"
fi
cd "$REPO_DIR"
pip install -q -e .
echo "[restore.sh] Starting KaggleUI — suspended session is being restored (models may still be unzipping in the background)…"
exec python3 -c "import kaggleui; kaggleui.launch()"

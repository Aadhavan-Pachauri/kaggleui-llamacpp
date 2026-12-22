#!/usr/bin/env bash
# KaggleUI one-command restore:  bash run.sh
# - clones/updates this repo if needed, installs it, and launches with persistence on.
# - if a suspend snapshot exists (persistent home, or a saved notebook output attached
#   under /kaggle/input), kaggleui.launch() restores deployments + training automatically.
# The Suspend button in the UI writes a richer run.sh (with the snapshot embedded) to
# /kaggle/working/run.sh — prefer that copy when you have one.
set -e
export KAGGLEUI_PERSIST=1
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
if [ -f "$SCRIPT_DIR/pyproject.toml" ]; then
  REPO_DIR="$SCRIPT_DIR"
elif [ -d /storage ] && [ -d /notebooks ]; then
  REPO_DIR="${KAGGLEUI_REPO:-/storage/kaggleui-llamacpp}"
elif [ -d /content/drive/MyDrive ]; then
  REPO_DIR="${KAGGLEUI_REPO:-/content/kaggleui-llamacpp}"
elif [ -d /kaggle/working ]; then
  REPO_DIR="${KAGGLEUI_REPO:-/kaggle/working/kaggleui-llamacpp}"
else
  REPO_DIR="${KAGGLEUI_REPO:-$HOME/kaggleui-llamacpp}"
fi
if [ ! -f "$REPO_DIR/pyproject.toml" ]; then
  echo "[run.sh] Cloning KaggleUI into $REPO_DIR"
  git clone https://github.com/Aadhavan-Pachauri/kaggleui-llamacpp.git "$REPO_DIR"
else
  cd "$REPO_DIR" && (git pull --ff-only || true)
fi
cd "$REPO_DIR"
pip install -q -e .
echo "[run.sh] Starting KaggleUI (any suspended session snapshot will be restored)…"
python3 -c "import kaggleui; kaggleui.launch()"

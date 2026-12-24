#!/usr/bin/env bash
# Apply KaggleUI's patches to a PrismML llama.cpp clone, live (no rebuild done here;
# the next engine build — deploy, quantize or train — picks the changes up because
# the stale build directory is removed when a patch lands).
# Usage:  bash change.sh [path-to-prism-llama.cpp-clone]
set -e
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
SRC="${1:-${KAGGLEUI_PRISM_SRC:-}}"
if [ -z "$SRC" ]; then
  for d in /kaggle/working/kaggleui/src/llama.cpp /storage/kaggleui/src/llama.cpp \
           /content/drive/MyDrive/kaggleui/src/llama.cpp /data/kaggleui/src/llama.cpp \
           "$HOME/.kaggleui/src/llama.cpp"; do
    if [ -d "$d/.git" ]; then SRC="$d"; break; fi
  done
fi
if [ -z "$SRC" ] || [ ! -d "$SRC/.git" ]; then
  echo "usage: bash change.sh <prism-llama.cpp-clone-dir>" >&2
  exit 1
fi
echo "[change.sh] Applying KaggleUI patches to $SRC"
applied=0
for p in "$SCRIPT_DIR"/kaggleui/patches/*.patch; do
  [ -e "$p" ] || continue
  if git -C "$SRC" apply --check "$p" 2>/dev/null; then
    git -C "$SRC" apply "$p" && echo "[change.sh] applied $(basename "$p")"
    applied=1
  elif git -C "$SRC" apply --reverse --check "$p" 2>/dev/null; then
    echo "[change.sh] already applied: $(basename "$p")"
  else
    echo "[change.sh] WARNING: cannot apply $(basename "$p") (fork may have moved)" >&2
  fi
done
if [ "$applied" = 1 ]; then
  rm -rf "$SRC/build"
  echo "[change.sh] Removed stale build dir — the next PrismML engine build will include the patches."
fi

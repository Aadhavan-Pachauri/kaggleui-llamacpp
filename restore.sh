#!/usr/bin/env bash
# KaggleUI one-command restore from a Kaggle Dataset backup:
#   bash restore.sh <owner>/<dataset>        e.g. bash restore.sh yourname/kaggleui-backup
# Pulls app.zip + models.zip from the dataset, unzips the app state first, starts KaggleUI
# (which restores settings/deployments/training), and unzips models.zip in the BACKGROUND.
# Resumed training jobs wait for the models to finish unzipping before they touch weights.
set -e
DATASET="${1:-$KAGGLEUI_BACKUP_DATASET}"
if [ -z "$DATASET" ]; then
  echo "usage: bash restore.sh <owner>/<dataset-name>" >&2
  exit 1
fi
export KAGGLEUI_PERSIST=1
if [ -d /kaggle/working ]; then
  HOME_DIR="${KAGGLEUI_HOME:-/kaggle/working/kaggleui}"
  REPO_DIR="${KAGGLEUI_REPO:-/kaggle/working/kaggleui-llamacpp}"
  BACKUP_DIR="${KAGGLEUI_BACKUP_DIR:-/kaggle/working/backup}"
else
  HOME_DIR="${KAGGLEUI_HOME:-$HOME/.kaggleui}"
  REPO_DIR="${KAGGLEUI_REPO:-$HOME/kaggleui-llamacpp}"
  BACKUP_DIR="${KAGGLEUI_BACKUP_DIR:-$HOME/.kaggleui-backup}"
fi
extract() { # extract <zip> <dest>
  if command -v unzip >/dev/null 2>&1; then unzip -o -q "$1" -d "$2";
  else python3 -m zipfile -e "$1" "$2"; fi
}
mkdir -p "$BACKUP_DIR" "$HOME_DIR"
echo "[restore.sh] Downloading backup dataset $DATASET into $BACKUP_DIR"
pip install -q kagglehub 2>/dev/null || pip install -q kagglehub
python3 -c "import kagglehub,sys; kagglehub.dataset_download(sys.argv[1], path=sys.argv[2])" "$DATASET" "$BACKUP_DIR"
echo "[restore.sh] Unzipping app state (fast) into $HOME_DIR"
extract "$BACKUP_DIR/app.zip" "$HOME_DIR"
# Models + checkpoints unzip in the background while KaggleUI starts; training waits for the done marker.
if [ -f "$BACKUP_DIR/models.zip" ]; then
  echo "[restore.sh] Unzipping models.zip in the background…"
  touch "$HOME_DIR/.models-restoring"
  (
    if command -v unzip >/dev/null 2>&1; then unzip -o -q "$BACKUP_DIR/models.zip" -d "$HOME_DIR";
    else python3 -m zipfile -e "$BACKUP_DIR/models.zip" "$HOME_DIR"; fi \
    && touch "$HOME_DIR/models/.restore-done"
    rm -f "$HOME_DIR/.models-restoring"
  ) >/dev/null 2>&1 &
else
  mkdir -p "$HOME_DIR/models" && touch "$HOME_DIR/models/.restore-done"
fi
# Ensure the KaggleUI code is present, then launch (restores the suspended session).
if [ ! -f "$REPO_DIR/pyproject.toml" ]; then
  echo "[restore.sh] Cloning KaggleUI into $REPO_DIR"
  git clone https://github.com/Aadhavan-Pachauri/kaggleui-llamacpp.git "$REPO_DIR"
else
  cd "$REPO_DIR" && (git pull --ff-only || true)
fi
cd "$REPO_DIR"
pip install -q -e .
echo "[restore.sh] Starting KaggleUI — suspended session is being restored (models may still be unzipping in the background)…"
exec python3 -c "import kaggleui; kaggleui.launch()"

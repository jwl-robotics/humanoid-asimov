#!/usr/bin/env bash
# Fetch external assets (not committed): the open-source Asimov MuJoCo model (sparse, ~60 MB
# vs the full ~650 MB repo) and the reference walking trajectory used by walk.py / run_walk.py.
#
# Both are pinned to the upstream commits this project was built on. Upstream has since renamed
# the model's folders (asimov-1 0e15267, Aug 2026), so tracking its main branch breaks scene.py.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"

MODEL_REPO="https://github.com/asimovinc/asimov-1.git"
MODEL_COMMIT="41b13c7404a71c394104f355bc4e7d73b42f6519"   # 2026-05-18
GAIT_COMMIT="98870d12f079c0b6313bb0fe459aa591a5e7f251"    # asimov-mjlab, 2025-12-18

# 1. MuJoCo model (sparse checkout of just sim-model/)
MODEL_DIR="$ROOT/external/asimov-1"
if [ -d "$MODEL_DIR/.git" ] && [ "$(git -C "$MODEL_DIR" rev-parse HEAD)" = "$MODEL_COMMIT" ]; then
  echo "model: already present"
else
  mkdir -p "$MODEL_DIR"
  git -C "$MODEL_DIR" init -q
  git -C "$MODEL_DIR" remote add origin "$MODEL_REPO" 2>/dev/null || true
  git -C "$MODEL_DIR" sparse-checkout set sim-model
  git -C "$MODEL_DIR" fetch -q --depth 1 --filter=blob:none origin "$MODEL_COMMIT"
  git -C "$MODEL_DIR" checkout -q --detach FETCH_HEAD
  echo "model: external/asimov-1/sim-model/xmls/asimov.xml"
fi

# 2. Walking reference trajectory (single file from asimov-mjlab)
mkdir -p "$ROOT/data"
if [ -f "$ROOT/data/walking_1.25Hz_50Hz.csv" ]; then
  echo "walking csv: already present"
else
  URL="https://raw.githubusercontent.com/asimovinc/asimov-mjlab/$GAIT_COMMIT/new_imitation_data_walking_1.25Hz_50Hz.csv"
  if curl -fsSL "$URL" -o "$ROOT/data/walking_1.25Hz_50Hz.csv"; then
    echo "walking csv: fetched"
  else
    echo "WARN: walking csv fetch failed — grab new_imitation_data_walking_1.25Hz_50Hz.csv"
    echo "      from asimovinc/asimov-mjlab and place it at data/walking_1.25Hz_50Hz.csv"
  fi
fi

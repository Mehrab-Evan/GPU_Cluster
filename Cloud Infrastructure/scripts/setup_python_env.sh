#!/usr/bin/env bash
set -euo pipefail

# Run this ONCE on Master (no sudo needed) to create a shared Python .venv
# inside /home/cluster/cloud_workspace/.venv (accessible by both Master & Worker via NFS)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(dirname "$SCRIPT_DIR")"
source "$ROOT_DIR/cluster.env"

VENV_DIR="$SHARED_DIR/.venv"
mkdir -p "$SHARED_DIR/src" "$SHARED_DIR/data" "$SHARED_DIR/results" "$SHARED_DIR/logs"

echo "=== Creating shared Python environment at $VENV_DIR ==="
python3 -m venv "$VENV_DIR"
source "$VENV_DIR/bin/activate"

pip install --upgrade pip
pip install torch torchvision transformers scikit-learn pandas pillow kaggle six matplotlib

echo "=== Copying src/ from Research/GPU Cluster if present ==="
RESEARCH_SRC="$(dirname "$ROOT_DIR")/Research/GPU Cluster/src"
if [ -d "$RESEARCH_SRC" ]; then
    cp -r "$RESEARCH_SRC/"* "$SHARED_DIR/src/"
    echo "Copied scripts to $SHARED_DIR/src/"
fi

echo "=== Done! Both nodes now share $VENV_DIR and $SHARED_DIR/src/ ==="

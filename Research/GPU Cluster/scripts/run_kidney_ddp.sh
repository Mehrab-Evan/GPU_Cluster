#!/usr/bin/env bash
set -euo pipefail

ROLE="${1:-}"
SKIP_BASELINE="${2:-}"
if [[ "$ROLE" != "master" && "$ROLE" != "worker" ]]; then
    echo "Usage: bash scripts/run_kidney_ddp.sh [master|worker] [--skip-baseline]"
    exit 1
fi

MASTER_IP="192.168.8.218"
IFACE="enp3s0"
PORT="29500"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -f "$SCRIPT_DIR/train_kidney_ddp.py" ]]; then
    REPO_DIR="$SCRIPT_DIR"
    TRAIN_SCRIPT="$SCRIPT_DIR/train_kidney_ddp.py"
else
    REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
    TRAIN_SCRIPT="$REPO_DIR/src/train_kidney_ddp.py"
fi
cd "$REPO_DIR"

if [[ -f "$REPO_DIR/.venv/bin/activate" ]]; then
    source "$REPO_DIR/.venv/bin/activate"
fi

mkdir -p "$REPO_DIR/results/logs"
LOG_FILE="$REPO_DIR/results/logs/kidney_${ROLE}_$(date +%Y%m%d_%H%M%S).log"

export NCCL_SOCKET_IFNAME="$IFACE"
export GLOO_SOCKET_IFNAME="$IFACE"
export TP_SOCKET_IFNAME="$IFACE"
export NCCL_IB_DISABLE=1
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export PYTHONUNBUFFERED=1

if [[ "$ROLE" == "master" ]]; then
    if [[ "$SKIP_BASELINE" != "--skip-baseline" ]]; then
        echo "============================================================" | tee -a "$LOG_FILE"
        echo "1) Running 1-Node Baseline on Master ($MASTER_IP)" | tee -a "$LOG_FILE"
        echo "============================================================" | tee -a "$LOG_FILE"
        python3 "$TRAIN_SCRIPT" --single-only --out-dir "$REPO_DIR/results" 2>&1 | tee -a "$LOG_FILE"
    fi

    echo "" | tee -a "$LOG_FILE"
    echo "============================================================" | tee -a "$LOG_FILE"
    echo "2) Starting 2-Node DDP Training & Calibration (Master Rank 0)" | tee -a "$LOG_FILE"
    echo "============================================================" | tee -a "$LOG_FILE"
    python3 -m torch.distributed.run \
        --nproc_per_node=1 \
        --nnodes=2 \
        --node_rank=0 \
        --master_addr="$MASTER_IP" \
        --master_port="$PORT" \
        "$TRAIN_SCRIPT" --out-dir "$REPO_DIR/results" 2>&1 | tee -a "$LOG_FILE"
else
    echo "============================================================" | tee -a "$LOG_FILE"
    echo "Starting 2-Node DDP Training & Calibration (Worker Rank 1 -> $MASTER_IP)" | tee -a "$LOG_FILE"
    echo "============================================================" | tee -a "$LOG_FILE"
    python3 -m torch.distributed.run \
        --nproc_per_node=1 \
        --nnodes=2 \
        --node_rank=1 \
        --master_addr="$MASTER_IP" \
        --master_port="$PORT" \
        "$TRAIN_SCRIPT" --out-dir "$REPO_DIR/results" 2>&1 | tee -a "$LOG_FILE"
fi

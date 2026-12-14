#!/usr/bin/env bash
set -euo pipefail

ROLE="${1:-}"
if [[ "$ROLE" != "master" && "$ROLE" != "worker" ]]; then
    echo "Usage: bash scripts/run_reality_check.sh [master|worker]"
    exit 1
fi

MASTER_IP="192.168.8.218"
IFACE="enp3s0"
PORT="29500"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"

if [[ -f "$REPO_DIR/.venv/bin/activate" ]]; then
    source "$REPO_DIR/.venv/bin/activate"
fi

mkdir -p "$REPO_DIR/results/logs"
LOG_FILE="$REPO_DIR/results/logs/${ROLE}_$(date +%Y%m%d_%H%M%S).log"

export NCCL_SOCKET_IFNAME="$IFACE"
export GLOO_SOCKET_IFNAME="$IFACE"
export TP_SOCKET_IFNAME="$IFACE"
export NCCL_IB_DISABLE=1
export NCCL_DEBUG="${NCCL_DEBUG:-INFO}"
export PYTHONUNBUFFERED=1

if [[ "$ROLE" == "master" ]]; then
    echo "============================================================" | tee -a "$LOG_FILE"
    echo "1) Running 1-Node Baseline (K=4) on Master ($MASTER_IP)" | tee -a "$LOG_FILE"
    echo "============================================================" | tee -a "$LOG_FILE"
    python3 "$REPO_DIR/src/reality_check.py" --single-only --out-csv "$REPO_DIR/results/reality_check_summary.csv" 2>&1 | tee -a "$LOG_FILE"

    echo "" | tee -a "$LOG_FILE"
    echo "============================================================" | tee -a "$LOG_FILE"
    echo "2) Starting 2-Node NCCL Reality Check (Master Rank 0)" | tee -a "$LOG_FILE"
    echo "============================================================" | tee -a "$LOG_FILE"
    python3 -m torch.distributed.run --nproc_per_node=1 --nnodes=2 --node_rank=0 --master_addr="$MASTER_IP" --master_port="$PORT" "$REPO_DIR/src/reality_check.py" --out-csv "$REPO_DIR/results/reality_check_summary.csv" 2>&1 | tee -a "$LOG_FILE"
else
    echo "============================================================" | tee -a "$LOG_FILE"
    echo "Starting 2-Node NCCL Reality Check (Worker Rank 1 -> $MASTER_IP)" | tee -a "$LOG_FILE"
    echo "============================================================" | tee -a "$LOG_FILE"
    python3 -m torch.distributed.run --nproc_per_node=1 --nnodes=2 --node_rank=1 --master_addr="$MASTER_IP" --master_port="$PORT" "$REPO_DIR/src/reality_check.py" --out-csv "$REPO_DIR/results/reality_check_summary.csv" 2>&1 | tee -a "$LOG_FILE"
fi

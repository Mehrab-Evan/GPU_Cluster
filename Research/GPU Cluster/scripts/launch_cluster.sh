#!/usr/bin/env bash
set -euo pipefail

# Single-command launcher: run ONLY on Master.
# Automatically starts Worker(s) over SSH and runs both 1-Node and 2-Node DDP benchmarks.

MASTER_IP="192.168.8.218"
WORKER_IPS=("192.168.8.251")
SSH_USER="cluster"
REMOTE_DIR="/home/cluster/Desktop/kidney_classification"
VENV_ACTIVATE="/home/cluster/Desktop/.venv/bin/activate"
IFACE="enp3s0"
PORT="29500"

EPOCHS="${1:-3}"
BATCH_SIZE="${2:-64}"
GRAD_ACCUM="${3:-8}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -f "$SCRIPT_DIR/resnet50_cifar100_benchmark.py" ]]; then
    WORK_DIR="$SCRIPT_DIR"
else
    WORK_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
fi
cd "$WORK_DIR"

if [[ -f "$VENV_ACTIVATE" ]]; then
    source "$VENV_ACTIVATE"
elif [[ -f "$WORK_DIR/.venv/bin/activate" ]]; then
    source "$WORK_DIR/.venv/bin/activate"
fi

export NCCL_SOCKET_IFNAME="$IFACE"
export GLOO_SOCKET_IFNAME="$IFACE"
export TP_SOCKET_IFNAME="$IFACE"
export NCCL_IB_DISABLE=1
export PYTHONUNBUFFERED=1

echo "============================================================"
echo "1) Running 1-Node Baseline on Master ($MASTER_IP)"
echo "============================================================"
python3 resnet50_cifar100_benchmark.py \
    --single-only --amp --batch-size "$BATCH_SIZE" --grad-accum "$GRAD_ACCUM" --epochs "$EPOCHS" --out-dir results

NNODES=$((1 + ${#WORKER_IPS[@]}))

echo ""
echo "============================================================"
echo "2) Launching $NNODES-Node DDP from Master (auto-starting workers)"
echo "============================================================"

for idx in "${!WORKER_IPS[@]}"; do
    WIP="${WORKER_IPS[$idx]}"
    RANK=$((idx + 1))
    echo "[Launcher] Syncing script to Worker $RANK ($WIP) and starting..."
    scp -q resnet50_cifar100_benchmark.py "${SSH_USER}@${WIP}:${REMOTE_DIR}/"
    ssh -f "${SSH_USER}@${WIP}" "cd ${REMOTE_DIR} && source .venv/bin/activate && \
        export NCCL_SOCKET_IFNAME=${IFACE} GLOO_SOCKET_IFNAME=${IFACE} TP_SOCKET_IFNAME=${IFACE} NCCL_IB_DISABLE=1 && \
        python3 -m torch.distributed.run --nproc_per_node=1 --nnodes=${NNODES} --node_rank=${RANK} \
        --master_addr=${MASTER_IP} --master_port=${PORT} \
        resnet50_cifar100_benchmark.py --amp --batch-size ${BATCH_SIZE} --grad-accum ${GRAD_ACCUM} --epochs ${EPOCHS} --out-dir results \
        > ${REMOTE_DIR}/worker_${RANK}.log 2>&1"
done

python3 -m torch.distributed.run \
    --nproc_per_node=1 --nnodes="$NNODES" --node_rank=0 \
    --master_addr="$MASTER_IP" --master_port="$PORT" \
    resnet50_cifar100_benchmark.py --amp --batch-size "$BATCH_SIZE" --grad-accum "$GRAD_ACCUM" --epochs "$EPOCHS" --out-dir results

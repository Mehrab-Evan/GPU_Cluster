#!/usr/bin/env bash
#SBATCH --job-name=pneumonia-2nodes
#SBATCH --partition=gpu
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --output=/home/cluster/cloud_workspace/logs/%x_%j.out
#SBATCH --error=/home/cluster/cloud_workspace/logs/%x_%j.err

set -euo pipefail
cp -n "$(pwd)/src/train_pneumonia_ddp.py" /home/cluster/cloud_workspace/src/ 2>/dev/null || true

export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_PORT=29500
export NCCL_SOCKET_IFNAME=enp3s0

echo "Running Pneumonia EfficientNet-B0 (2-Node DDP) | Master: $MASTER_ADDR:$MASTER_PORT"

srun bash -c '
    if [ ! -d /tmp/chest-xray-pneumonia/chest_xray ]; then
        echo "[$(hostname)] Staging dataset to local /tmp SSD..."
        mkdir -p /tmp/chest-xray-pneumonia
        cp -r /home/cluster/cloud_workspace/data/chest-xray-pneumonia/chest_xray /tmp/chest-xray-pneumonia/
    fi
    source /home/cluster/cloud_workspace/.venv/bin/activate
    cd /home/cluster/cloud_workspace
    torchrun \
        --nnodes=$SLURM_NNODES \
        --nproc_per_node=1 \
        --node_rank=$SLURM_PROCID \
        --rdzv_id=$SLURM_JOB_ID \
        --rdzv_backend=c10d \
        --rdzv_endpoint=$MASTER_ADDR:$MASTER_PORT \
        src/train_pneumonia_ddp.py --amp --batch-size 64 --data-dir /tmp/chest-xray-pneumonia
'

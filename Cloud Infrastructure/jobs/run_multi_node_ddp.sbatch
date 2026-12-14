#!/usr/bin/env bash
#SBATCH --job-name=multi-gpu-ddp
#SBATCH --partition=gpu
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Run PyTorch DDP across BOTH nodes (2x RTX 3050) from Master:
#   sbatch jobs/run_multi_node_ddp.sbatch
# Slurm automatically launches this on both master-node and worker-node!

set -euo pipefail
mkdir -p logs

# Automatically detect Master node IP and port for PyTorch DDP
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_PORT=29500
export NCCL_SOCKET_IFNAME=enp3s0

echo "Master: $MASTER_ADDR:$MASTER_PORT | Total Nodes: $SLURM_NNODES"

# srun launches the command on ALL allocated nodes simultaneously
srun bash -c '
    echo "Node $(hostname) | SLURM_PROCID=$SLURM_PROCID"
    # source /home/cluster/cloud_workspace/.venv/bin/activate
    # torchrun \
    #     --nnodes=$SLURM_NNODES \
    #     --nproc_per_node=1 \
    #     --node_rank=$SLURM_PROCID \
    #     --rdzv_id=$SLURM_JOB_ID \
    #     --rdzv_backend=c10d \
    #     --rdzv_endpoint=$MASTER_ADDR:$MASTER_PORT \
    #     /home/cluster/cloud_workspace/your_ddp_script.py
'

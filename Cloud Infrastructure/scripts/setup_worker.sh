#!/usr/bin/env bash
set -euo pipefail

# Run this script on PC 2 (Worker) with sudo:
#   sudo bash scripts/setup_worker.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(dirname "$SCRIPT_DIR")"
source "$ROOT_DIR/cluster.env"

echo "=== [Worker Setup] Configuring $WORKER_HOSTNAME ($WORKER_IP) ==="

# 1. Install Slurm compute daemon, Munge, and NFS client
apt-get update
DEBIAN_FRONTEND=noninteractive apt-get install -y slurmd slurm-client munge nfs-common

# 2. Set hostname & /etc/hosts
hostnamectl set-hostname "$WORKER_HOSTNAME"
grep -q "$MASTER_HOSTNAME" /etc/hosts || echo "$MASTER_IP $MASTER_HOSTNAME" >> /etc/hosts
grep -q "$WORKER_HOSTNAME" /etc/hosts || echo "$WORKER_IP $WORKER_HOSTNAME" >> /etc/hosts

# 3. Sync Munge key & Slurm configs from Master
echo "Copying munge.key and slurm configs from Master ($MASTER_IP)..."
scp "$CLUSTER_USER@$MASTER_IP:/etc/munge/munge.key" /etc/munge/munge.key
scp "$CLUSTER_USER@$MASTER_IP:/etc/slurm/slurm.conf" /etc/slurm/slurm.conf
scp "$CLUSTER_USER@$MASTER_IP:/etc/slurm/gres.conf" /etc/slurm/gres.conf

chown munge:munge /etc/munge/munge.key
chmod 400 /etc/munge/munge.key
systemctl enable --now munge

# 4. Mount Shared NFS Workspace
mkdir -p "$SHARED_DIR"
chown -R "$CLUSTER_USER:$CLUSTER_USER" "$SHARED_DIR"
mount -t nfs "$MASTER_IP:$SHARED_DIR" "$SHARED_DIR"
FSTAB_LINE="$MASTER_IP:$SHARED_DIR $SHARED_DIR nfs defaults 0 0"
grep -qF "$SHARED_DIR" /etc/fstab || echo "$FSTAB_LINE" >> /etc/fstab

# 5. Start Slurm Compute Daemon
mkdir -p /var/spool/slurmd /var/log/slurm
systemctl enable --now slurmd

echo "=== [Worker Setup Complete] ==="
echo "You no longer need to run scripts manually on this PC!"
echo "Submit jobs from Master using: sbatch jobs/run_multi_node_ddp.sbatch"

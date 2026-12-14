#!/usr/bin/env bash
set -euo pipefail

# Run this script on PC 1 (Master) with sudo:
#   sudo bash scripts/setup_master.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(dirname "$SCRIPT_DIR")"
source "$ROOT_DIR/cluster.env"

echo "=== [Master Setup] Configuring $MASTER_HOSTNAME ($MASTER_IP) ==="

# 1. Install Slurm controller, compute daemon, Munge, and NFS server
apt-get update
DEBIAN_FRONTEND=noninteractive apt-get install -y slurm-wlm munge nfs-kernel-server

# 2. Set hostname & /etc/hosts
hostnamectl set-hostname "$MASTER_HOSTNAME"
grep -q "$MASTER_HOSTNAME" /etc/hosts || echo "$MASTER_IP $MASTER_HOSTNAME" >> /etc/hosts
grep -q "$WORKER_HOSTNAME" /etc/hosts || echo "$WORKER_IP $WORKER_HOSTNAME" >> /etc/hosts

# 3. Configure Munge authentication
if [ ! -f /etc/munge/munge.key ]; then
    /usr/sbin/create-munge-key -f
fi
chown munge:munge /etc/munge/munge.key
chmod 400 /etc/munge/munge.key
systemctl enable --now munge

# 4. Generate slurm.conf and copy gres.conf
mkdir -p /etc/slurm /var/spool/slurmctld /var/spool/slurmd /var/log/slurm
sed -e "s/__MASTER_HOSTNAME__/$MASTER_HOSTNAME/g" \
    -e "s/__MASTER_IP__/$MASTER_IP/g" \
    -e "s/__WORKER_HOSTNAME__/$WORKER_HOSTNAME/g" \
    -e "s/__WORKER_IP__/$WORKER_IP/g" \
    -e "s/__GPU_TYPE__/$GPU_TYPE/g" \
    "$ROOT_DIR/configs/slurm.conf.template" > /etc/slurm/slurm.conf

cp "$ROOT_DIR/configs/gres.conf" /etc/slurm/gres.conf
chown -R slurm:slurm /var/spool/slurmctld /var/log/slurm

# 5. Setup Shared NFS Workspace (so datasets, code, and results are shared automatically)
mkdir -p "$SHARED_DIR"
chown -R "$CLUSTER_USER:$CLUSTER_USER" "$SHARED_DIR"
EXPORT_LINE="$SHARED_DIR $WORKER_IP(rw,sync,no_subtree_check,no_root_squash)"
grep -qF "$SHARED_DIR" /etc/exports || echo "$EXPORT_LINE" >> /etc/exports
exportfs -ra
systemctl enable --now nfs-kernel-server

# 6. Start Slurm Controller & Local Compute Daemon
systemctl enable --now slurmctld
systemctl enable --now slurmd

echo "=== [Master Setup Complete] ==="
echo "Next: Run 'sudo bash scripts/setup_worker.sh' on PC 2 ($WORKER_IP)."
echo "Then verify with: sinfo"

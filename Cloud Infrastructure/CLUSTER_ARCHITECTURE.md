# 2-Node RTX 3050 Cloud Infrastructure: Architecture & Summary

## 1. What We Did
We transformed two standalone Linux PCs (each with an **NVIDIA GeForce RTX 3050**) into a unified, cloud-like GPU cluster managed from a single **Master** node:

- **Cluster Scheduler (`Slurm`):** Installed `slurmctld` (controller) on Master (`192.168.8.218`) and `slurmd` (compute daemon) on both Master and Worker (`192.168.8.251`), with GPU resource scheduling (`Gres=gpu:rtx3050:1`).
- **Cluster Authentication (`Munge`):** Configured shared `/etc/munge/munge.key` across both nodes so Master can securely dispatch tasks to Worker.
- **Shared Storage (`NFS`):** Exported `/home/cluster/cloud_workspace` from Master and mounted it at the exact same path on Worker, so code, datasets, Python `.venv`, results, and logs are automatically shared.
- **Ready-to-Run Job Scripts (`.sbatch`):** Created 1-node and 2-node Slurm batch scripts for both **Kidney Calibration DDP** (`train_kidney_ddp.py`) and **CIFAR-100 ResNet-50** (`resnet50_cifar100_benchmark.py`).

---

## 2. How We Did It
1. **Centralized Configuration (`cluster.env`):** Defined `MASTER_IP=192.168.8.218`, `WORKER_IP=192.168.8.251`, `NET_IFACE=enp3s0`, `CLUSTER_USER=cluster`, and `SHARED_DIR=/home/cluster/cloud_workspace`.
2. **Automated Node Setup (`setup_master.sh` & `setup_worker.sh`):**
   - Configured `/etc/hosts` (`master-node`, `worker-node`), `slurm.conf`, and `gres.conf` (`/dev/nvidia0`).
   - Tuned `RealMemory=14000` in `slurm.conf` to match Worker's detected `14976 MB` RAM.
3. **Shared Python Environment (`setup_python_env.sh`):** Installed PyTorch, TorchVision, Transformers, and dependencies once into `/home/cluster/cloud_workspace/.venv` over NFS.
4. **Dynamic Multi-Node DDP Launch (`srun` + `torchrun`):** In 2-node `.sbatch` scripts, Slurm automatically populates `$SLURM_JOB_NODELIST`, `$SLURM_NNODES`, and `$SLURM_PROCID`, and `srun` launches `torchrun` simultaneously on both nodes without manual SSH.

---

## 3. Why We Did It This Way
- **Why Slurm instead of manual scripts?** Previously, running 2-PC DDP required manually running `master` on PC 1 and `worker` on PC 2 within ~30 seconds. With Slurm, you submit everything from Master (`sbatch --nodes=1` or `sbatch --nodes=2`).
- **Why Slurm instead of HTCondor?** HTCondor is designed for high-throughput independent single-node jobs. Slurm is the industry standard for GPU clouds and AI/HPC clusters because it natively orchestrates tightly-coupled multi-node PyTorch DDP (`srun`, `NCCL`, GPU GRES).
- **Why NFS?** Without shared storage, every code edit, dataset, and Python package had to be manually copied to both PCs. NFS gives both nodes a single unified workspace.

---

## 4. What We Expect
- **Cloud-Like Workflow:** You only ever log into **Master**. Use `sinfo` to check GPU availability, `sbatch` to submit 1-node or 2-node jobs, `squeue` to monitor, and `scancel` to stop jobs.
- **Flexible Scaling:**
  - `--nodes=1`: Runs on 1x RTX 3050 (single-GPU baseline).
  - `--nodes=2`: Runs across 2x RTX 3050s via NCCL over `enp3s0` (distributed data-parallel training, doubling effective batch size / throughput).
- **Centralized Outputs:** All job logs (`/home/cluster/cloud_workspace/logs/`), checkpoints, and benchmark CSVs appear directly on Master.


cluster@master-node:~/Desktop/gpu_cluster/Cloud Infrastructure$ tail -f /home/cluster/cloud_workspace/logs/kidney-2nodes_9.out /home/cluster/cloud_workspace/logs/kidney-2nodes_9.err


tail -f /home/cluster/cloud_workspace/logs/kidney-1node_*.out







You already have both CIFAR-100 job scripts ready! Run them from Master:

bash
# 1. Run on 1 node (1x RTX 3050)
sbatch jobs/run_cifar100_1node.sbatch
# 2. Run on 2 nodes (2x RTX 3050)
sbatch jobs/run_cifar100_2nodes.sbatch
How to Check & Compare Which Is Better

Watch the logs or check the final summary lines:

bash
squeue
tail -f /home/cluster/cloud_workspace/logs/cifar100-*.out

Compare these metrics between the 1-node and 2-node runs:

Throughput (img/s) & Epoch Time (s/epoch): Higher img/s and lower s/epoch wins.
Total Training Time (TotalTime): Shows real end-to-end speedup (accounting for network gradient sync over enp3s0).
Accuracy: Should be comparable across both runs.






Find your job's JOBID with:
bash
squeue
Watch its live epochs and errors using that JOBID:
bash
# For 1-node CIFAR-100:
tail -f /home/cluster/cloud_workspace/logs/cifar100-1node_<JOBID>.out
# For 2-node CIFAR-100:
tail -f /home/cluster/cloud_workspace/logs/cifar100-2nodes_<JOBID>.out
(Press Ctrl+C anytime to stop watching — the job keeps running in the background.)
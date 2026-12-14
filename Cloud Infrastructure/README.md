# Cloud Infrastructure (2-Node RTX 3050 Slurm Cluster)

This setup turns your 2 RTX 3050 PCs into a **real GPU cloud cluster** using **Slurm** + **Munge** + **NFS Shared Storage**.

You submit everything **only from the Master node**:
- Want to run on **1 node**? Submit with `--nodes=1`.
- Want to run on **both nodes**? Submit with `--nodes=2` — Slurm automatically dispatches the job to both `master-node` and `worker-node` simultaneously. You never have to manually run scripts on PC 2 again.

---

## Why Slurm (vs HTCondor)?
- **Slurm** is the industry standard for GPU clouds and AI/HPC clusters (used by major GPU clouds and research labs).
- It natively supports **multi-node PyTorch DDP** (`srun`, `SLURM_PROCID`, `SLURM_NNODES`) and **GPU scheduling** (`--gres=gpu:1`).
- **HTCondor** is geared toward high-throughput independent single-node jobs rather than tightly-coupled multi-node GPU training.

---

## Folder Structure

| File | Purpose |
| :--- | :--- |
| `cluster.env` | Central IPs, hostnames, interface (`enp3s0`), and shared NFS path |
| `configs/slurm.conf.template` | Slurm cluster & GPU partition configuration |
| `configs/gres.conf` | Registers `/dev/nvidia0` (`rtx3050`) on both nodes |
| `scripts/setup_master.sh` | Installs & configures Slurm controller, Munge, and NFS server on PC 1 |
| `scripts/setup_worker.sh` | Installs & configures Slurm worker, Munge, and NFS mount on PC 2 |
| `jobs/run_single_node.sbatch` | Example job for **1 node** (1x RTX 3050) |
| `jobs/run_multi_node_ddp.sbatch` | Example job for **2 nodes** (2x RTX 3050 DDP) |

---

## One-Time Setup

1. **Edit `cluster.env`**:
   Set `WORKER_IP` to PC 2's actual LAN IP (Master is already set to `192.168.8.218` on `enp3s0`).

2. **On PC 1 (Master)**:
   ```bash
   sudo bash scripts/setup_master.sh
   ```

3. **On PC 2 (Worker)**:
   ```bash
   sudo bash scripts/setup_worker.sh
   ```

4. **Verify from Master**:
   ```bash
   sinfo
   ```
   You should see `master-node` and `worker-node` in state `idle` under the `gpu` partition.

---

## Daily Usage (From Master Only)

- **Run on 1 node:**
  ```bash
  sbatch jobs/run_single_node.sbatch
  ```
- **Run on both nodes (2x RTX 3050):**
  ```bash
  sbatch jobs/run_multi_node_ddp.sbatch
  ```
- **Interactive quick command on 1 or 2 nodes:**
  ```bash
  srun --nodes=1 --gres=gpu:1 nvidia-smi
  srun --nodes=2 --gres=gpu:1 nvidia-smi
  ```
- **Check queue / cancel job:**
  ```bash
  squeue
  scancel <job_id>
  ```

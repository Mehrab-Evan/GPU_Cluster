# 2-PC GPU Cluster Run Guide (Kidney Calibration DDP)

This guide explains how to run the distributed PyTorch (`DDP` + `NCCL`) training, benchmarking, and temperature-scaling calibration across your two-PC cluster.

---

## Cluster Roles

| Node | Role | Rank | IP / Interface |
| :--- | :--- | :--- | :--- |
| **PC 1 (Master)** | Coordinates DDP, runs 1-PC baseline + 2-PC Rank 0, saves results | `0` | `192.168.8.218` (`enp3s0`, port `29500`) |
| **PC 2 (Worker)** | Joins 2-PC DDP as Rank 1 | `1` | Connects to `192.168.8.218:29500` via `enp3s0` |

> **Note:** If your network interface name or Master IP changes, update `MASTER_IP` and `IFACE` in `scripts/run_kidney_ddp.sh`.

---

## Step 1: Setup Environment (Run on BOTH PCs)

On **both** Master and Worker, navigate to the cluster folder and run `setup_env.sh` (which creates `.venv` and installs all dependencies):

```bash
cd "Research/GPU Cluster"
bash scripts/setup_env.sh
```

Or create and activate the virtual environment manually:

```bash
cd "Research/GPU Cluster"
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch torchvision transformers scikit-learn pandas pillow kaggle
```

---

## Step 2: Prepare Dataset (Run on BOTH PCs)

Place the CT Kidney dataset folders (`Cyst/`, `Normal/`, `Stone/`, `Tumor/`) at:

```text
Research/GPU Cluster/data/ct-kidney-dataset/
```

*(Alternatively, if `~/.kaggle/kaggle.json` is configured on Master, `train_kidney_ddp.py` will attempt to download it automatically on Rank 0, but Worker still needs a copy at `data/ct-kidney-dataset/`.)*

---

## Step 3: Run Training & Benchmarking

Start **Master** first, then start **Worker** within ~30 seconds.

### On PC 1 (Master):
```bash
cd "Research/GPU Cluster"
bash scripts/run_kidney_ddp.sh master
/home/cluster/Desktop/.venv/bin/pip install --no-cache-dir six
bash run_kidney_ddp.sh master
```
What this does:
1. Runs a **1-PC baseline** (`--single-only`) on Master to measure single-GPU training time and throughput.
2. Starts **2-PC DDP** (`--nnodes=2 --node_rank=0`) and waits for Worker to connect.

*(To skip the 1-PC baseline and run only 2-PC DDP, use: `bash scripts/run_kidney_ddp.sh master --skip-baseline`)*

### On PC 2 (Worker):
```bash
cd "Research/GPU Cluster"
bash scripts/run_kidney_ddp.sh worker
/home/cluster/Desktop/.venv/bin/pip install --no-cache-dir six
bash run_kidney_ddp.sh worker
```
What this does:
- Connects to Master (`192.168.8.218:29500`) as `--node_rank=1` and contributes its GPU to training.

---

## Step 4: Check Benchmarks & Results (On Master)

All outputs are saved on **Master** under `Research/GPU Cluster/results/`:

| File | Contents |
| :--- | :--- |
| `results/kidney_ddp_summary.csv` | 1-PC vs 2-PC comparison: `total_train_time_s`, `total_time_s`, `peak_vram_mb`, `test_acc`, `best_T`, `nll_before/after`, `ece_before/after`, `brier_before/after` |
| `results/kidney_ddp_epochs.csv` | Per-epoch `train_loss`, `train_acc`, `val_loss`, `val_acc`, `epoch_time_s`, `throughput_img_s` |
| `results/mobilenetv2_kidney_best.pt` | Best model checkpoint (lowest `val_loss`) |
| `results/logs/kidney_master_*.log` | Full console output and classification report |

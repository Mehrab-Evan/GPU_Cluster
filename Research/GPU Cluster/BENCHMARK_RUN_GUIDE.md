# ResNet-50 CIFAR-100: 1-Node vs 2-Node GPU Benchmark Guide

Single-file script: `resnet50_cifar100_benchmark.py`  
It trains **ResNet-50** (full 25.5M parameters, `224×224`) on **CIFAR-100** (50,000 train / 10,000 test), saves every epoch's metrics to CSV, calculates **1-Node vs 2-Node speedup**, and automatically generates PNG plots.

---

## Option A: Run 1-Node Only (Master PC)

```bash
python3 resnet50_cifar100_benchmark.py --single-only --amp --epochs 10 --out-dir results
```

---

## Option B: Run 2-Node DDP (Master + Worker)

### On Master (`192.168.8.218`):
```bash
export NCCL_SOCKET_IFNAME=enp3s0 GLOO_SOCKET_IFNAME=enp3s0 TP_SOCKET_IFNAME=enp3s0 NCCL_IB_DISABLE=1
python3 -m torch.distributed.run \
  --nproc_per_node=1 --nnodes=2 --node_rank=0 \
  --master_addr=192.168.8.218 --master_port=29500 \
  resnet50_cifar100_benchmark.py --amp --epochs 10 --out-dir results
```

### On Worker (`192.168.8.251`):
```bash
export NCCL_SOCKET_IFNAME=enp3s0 GLOO_SOCKET_IFNAME=enp3s0 TP_SOCKET_IFNAME=enp3s0 NCCL_IB_DISABLE=1
python3 -m torch.distributed.run \
  --nproc_per_node=1 --nnodes=2 --node_rank=1 \
  --master_addr=192.168.8.218 --master_port=29500 \
  resnet50_cifar100_benchmark.py --amp --epochs 10 --out-dir results
```

---

## Outputs (Saved on Master in `results/`)

| File | Contents |
| :--- | :--- |
| `results/benchmark_summary.csv` | 1-Node vs 2-Node total time, avg epoch time, throughput (`img/s`), peak VRAM, best val accuracy |
| `results/benchmark_epochs.csv` | Every epoch's loss, accuracy, time, throughput, and VRAM |
| `results/plots/speedup_1node_vs_2node.png` | Side-by-side 1-Node vs 2-Node bar charts |
| `results/plots/training_curves.png` | Loss, accuracy, and throughput curves across epochs |

*(If you run Option A and Option B in any order, the script automatically prints the exact speedup e.g. `2-Node DDP is X.XXx faster than 1-Node` and updates both plots.)*





Optional args: bash launch_cluster.sh [epochs] [batch_size] [grad_accum], defaults to 3 64 8.)

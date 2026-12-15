#!/usr/bin/env python3
"""
Optimized Deep Learning Benchmark: ResNet-50 on CIFAR-100 (224x224)
Supports 1-Node (--single-only) and 2-Node DDP (torch.distributed.run).
Optimizations:
- Distributed Validation (50/50 split across nodes)
- Persistent DataLoader workers + Prefetching (reduces CPU Resize bottleneck)
- cuDNN benchmark mode + DDP bucket tuning for 1 Gbps LAN
- Local /tmp storage default to avoid NFS bottleneck
"""

import argparse
import os
import pathlib
import random
import time
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torchvision import datasets, transforms
from torchvision.models import resnet50

SEED = 42


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def sync_cuda():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def evaluate(model, loader, criterion, device, use_amp: bool, is_ddp: bool):
    model.eval()
    total_loss, total_correct, total_samples = 0.0, 0, 0
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
                logits = model(images)
                loss = criterion(logits, labels)
            bs = labels.size(0)
            total_loss += loss.item() * bs
            total_correct += (logits.argmax(dim=1) == labels).sum().item()
            total_samples += bs

    if is_ddp:
        stats = torch.tensor([total_loss, total_correct, total_samples], dtype=torch.float64, device=device)
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
        return (stats[0] / stats[2]).item(), (stats[1] / stats[2]).item()

    return total_loss / total_samples, total_correct / total_samples


def generate_plots(out_dir: pathlib.Path):
    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "benchmark_summary.csv"
    epochs_path = out_dir / "benchmark_epochs.csv"

    if summary_path.exists():
        sdf = pd.read_csv(summary_path)
        latest = sdf.groupby("mode", as_index=False).tail(1).copy()
        latest["label"] = latest["mode"].map({"single": "1-Node (1 GPU)", "ddp": "2-Node (2 GPUs)"})

        fig, axes = plt.subplots(1, 4, figsize=(16, 4.2))
        colors = ["#4C72B0", "#55A868"]

        metrics = [
            ("total_train_time_s", "Total Train Time (s)", "s"),
            ("avg_epoch_time_s", "Avg Epoch Time (s)", "s"),
            ("avg_throughput_img_s", "Throughput (img/s)", " img/s"),
            ("peak_vram_mb", "Peak VRAM (MB)", " MB"),
        ]
        for ax, (col, title, unit) in zip(axes, metrics):
            ax.bar(latest["label"], latest[col], color=colors[: len(latest)])
            ax.set_title(title)
            for i, v in enumerate(latest[col]):
                ax.text(i, v, f"{v:.1f}{unit}", ha="center", va="bottom", fontweight="bold", fontsize=9)

        plt.suptitle("ResNet-50 CIFAR-100: 1-Node vs 2-Node Performance", fontsize=13, fontweight="bold")
        plt.tight_layout()
        plt.savefig(plots_dir / "speedup_1node_vs_2node.png", dpi=150)
        plt.close()

    if epochs_path.exists():
        edf = pd.read_csv(epochs_path)
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
        for mode, grp in edf.groupby("mode"):
            lbl = "1-Node" if mode == "single" else "2-Node DDP"
            axes[0].plot(grp["epoch"], grp["train_loss"], marker="o", markersize=3, label=f"{lbl} Train")
            axes[0].plot(grp["epoch"], grp["val_loss"], marker="s", markersize=3, linestyle="--", label=f"{lbl} Val")
            axes[1].plot(grp["epoch"], grp["val_acc"], marker="o", markersize=3, label=f"{lbl} Val Acc")
            axes[2].plot(grp["epoch"], grp["throughput_img_s"], marker="o", markersize=3, label=f"{lbl} img/s")

        axes[0].set_title("Loss per Epoch")
        axes[0].set_xlabel("Epoch")
        axes[0].legend(fontsize=8)

        axes[1].set_title("Validation Accuracy per Epoch")
        axes[1].set_xlabel("Epoch")
        axes[1].legend(fontsize=8)

        axes[2].set_title("Throughput per Epoch (img/s)")
        axes[2].set_xlabel("Epoch")
        axes[2].legend(fontsize=8)

        plt.suptitle("Epoch-by-Epoch Training & Throughput", fontsize=13, fontweight="bold")
        plt.tight_layout()
        plt.savefig(plots_dir / "training_curves.png", dpi=150)
        plt.close()

    print(f"[Plots] Saved graphs to {plots_dir}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Optimized ResNet-50 CIFAR-100 1-Node vs 2-Node DDP Benchmark")
    parser.add_argument("--data-dir", type=str, default="/tmp/cifar100", help="Use local /tmp SSD for fast I/O")
    parser.add_argument("--out-dir", type=str, default="results")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64, help="64 works well with FP16 on 6GB RTX 3050")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--amp", action="store_true", help="Enable FP16 mixed precision")
    parser.add_argument("--grad-accum", type=int, default=4, help="Gradient accumulation steps (uses DDP no_sync)")
    parser.add_argument("--single-only", action="store_true", help="Run on 1 GPU without DDP")
    args = parser.parse_args()

    set_seed(SEED)
    is_ddp = (not args.single_only) and ("RANK" in os.environ) and ("WORLD_SIZE" in os.environ)

    if is_ddp:
        dist.init_process_group(backend="nccl" if torch.cuda.is_available() else "gloo")
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
    else:
        rank, world_size, local_rank = 0, 1, 0

    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.set_device(device)
        torch.backends.cudnn.benchmark = True  # Fixed 224x224 input speedup

    mode_str = "ddp" if is_ddp else "single"
    out_dir = pathlib.Path(args.out_dir)
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        print(
            f"[Setup] Mode={mode_str.upper()} | WorldSize={world_size} | "
            f"Device={torch.cuda.get_device_name(device) if torch.cuda.is_available() else 'CPU'} | "
            f"Epochs={args.epochs} | BatchSize={args.batch_size}/GPU | GradAccum={args.grad_accum} | AMP={args.amp}",
            flush=True,
        )

    # Download dataset locally on each node's local disk (/tmp)
    if local_rank == 0:
        datasets.CIFAR100(root=args.data_dir, train=True, download=True)
        datasets.CIFAR100(root=args.data_dir, train=False, download=True)
    if is_ddp:
        dist.barrier()

    norm = transforms.Normalize(mean=[0.5071, 0.4867, 0.4408], std=[0.2675, 0.2565, 0.2761])
    train_tf = transforms.Compose([
        transforms.Resize((224, 224), antialias=True),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        norm,
    ])
    val_tf = transforms.Compose([
        transforms.Resize((224, 224), antialias=True),
        transforms.ToTensor(),
        norm,
    ])

    train_ds = datasets.CIFAR100(root=args.data_dir, train=True, download=False, transform=train_tf)
    val_ds = datasets.CIFAR100(root=args.data_dir, train=False, download=False, transform=val_tf)

    train_sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True, seed=SEED) if is_ddp else None
    val_sampler = DistributedSampler(val_ds, num_replicas=world_size, rank=rank, shuffle=False) if is_ddp else None

    use_persistent = args.num_workers > 0
    loader_kwargs = {
        "num_workers": args.num_workers,
        "pin_memory": torch.cuda.is_available(),
        "persistent_workers": use_persistent,
    }
    if use_persistent:
        loader_kwargs["prefetch_factor"] = 2

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        **loader_kwargs,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        sampler=val_sampler,
        **loader_kwargs,
    )

    base_model = resnet50(weights=None, num_classes=100).to(device)
    if is_ddp and torch.cuda.is_available():
        model = DDP(base_model, device_ids=[local_rank], bucket_cap_mb=25)
    elif is_ddp:
        model = DDP(base_model)
    else:
        model = base_model

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    use_amp = args.amp and torch.cuda.is_available()
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    epoch_rows = []
    best_val_acc = 0.0
    t_train_start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)

        model.train()
        sync_cuda()
        t_ep = time.perf_counter()
        running_loss, running_correct, running_samples = 0.0, 0, 0
        accum = max(1, args.grad_accum)
        num_batches = len(train_loader)
        optimizer.zero_grad(set_to_none=True)

        for step_idx, (images, labels) in enumerate(train_loader, start=1):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            is_sync_step = (step_idx % accum == 0) or (step_idx == num_batches)

            if is_ddp and not is_sync_step:
                with model.no_sync():
                    with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
                        logits = model(images)
                        loss = criterion(logits, labels) / accum
                    scaler.scale(loss).backward()
            else:
                with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
                    logits = model(images)
                    loss = criterion(logits, labels) / accum
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            bs = labels.size(0)
            running_loss += (loss.item() * accum) * bs
            running_correct += (logits.argmax(dim=1) == labels).sum().item()
            running_samples += bs

        if is_ddp:
            stats = torch.tensor([running_loss, running_correct, running_samples], dtype=torch.float64, device=device)
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)
            train_loss = (stats[0] / stats[2]).item()
            train_acc = (stats[1] / stats[2]).item()
            global_samples = int(stats[2].item())
        else:
            train_loss = running_loss / running_samples
            train_acc = running_correct / running_samples
            global_samples = running_samples

        sync_cuda()
        ep_time = time.perf_counter() - t_ep
        throughput = global_samples / ep_time
        scheduler.step()

        # Pass `model` (DDP-wrapped) or `base_model` safely with distributed sampler
        val_loss, val_acc = evaluate(model, val_loader, criterion, device, use_amp, is_ddp)
        peak_vram_mb = (torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if torch.cuda.is_available() else 0.0

        if rank == 0:
            best_val_acc = max(best_val_acc, val_acc)
            print(
                f"Epoch {epoch:02d}/{args.epochs} | "
                f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
                f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} | "
                f"time={ep_time:.2f}s | {throughput:.1f} img/s | VRAM={peak_vram_mb:.1f}MB",
                flush=True,
            )
            epoch_rows.append({
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "mode": mode_str,
                "world_size": world_size,
                "epoch": epoch,
                "train_loss": round(train_loss, 5),
                "train_acc": round(train_acc, 5),
                "val_loss": round(val_loss, 5),
                "val_acc": round(val_acc, 5),
                "epoch_time_s": round(ep_time, 3),
                "throughput_img_s": round(throughput, 2),
                "peak_vram_mb": round(peak_vram_mb, 1),
            })

    sync_cuda()
    total_train_time = time.perf_counter() - t_train_start

    if rank == 0:
        epochs_path = out_dir / "benchmark_epochs.csv"
        edf_new = pd.DataFrame(epoch_rows)
        if epochs_path.exists():
            edf_old = pd.read_csv(epochs_path)
            edf_old = edf_old[edf_old["mode"] != mode_str]
            edf_all = pd.concat([edf_old, edf_new], ignore_index=True)
        else:
            edf_all = edf_new
        edf_all.to_csv(epochs_path, index=False)

        avg_ep_time = float(edf_new["epoch_time_s"].mean())
        avg_tput = float(edf_new["throughput_img_s"].mean())
        peak_vram = float(edf_new["peak_vram_mb"].max())

        summary_path = out_dir / "benchmark_summary.csv"
        s_new = pd.DataFrame([{
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "mode": mode_str,
            "world_size": world_size,
            "epochs": args.epochs,
            "total_train_time_s": round(total_train_time, 3),
            "avg_epoch_time_s": round(avg_ep_time, 3),
            "avg_throughput_img_s": round(avg_tput, 2),
            "peak_vram_mb": round(peak_vram, 1),
            "best_val_acc": round(best_val_acc, 4),
        }])
        if summary_path.exists():
            s_old = pd.read_csv(summary_path)
            s_old = s_old[s_old["mode"] != mode_str]
            s_all = pd.concat([s_old, s_new], ignore_index=True)
        else:
            s_all = s_new
        s_all.to_csv(summary_path, index=False)

        print(
            f"\n[Summary] Mode={mode_str.upper()} | TotalTrainTime={total_train_time:.2f}s | "
            f"AvgEpoch={avg_ep_time:.2f}s | AvgThroughput={avg_tput:.1f} img/s | BestValAcc={best_val_acc:.4f}",
            flush=True,
        )

        if {"single", "ddp"}.issubset(set(s_all["mode"])):
            t1 = float(s_all.loc[s_all["mode"] == "single", "total_train_time_s"].iloc[-1])
            t2 = float(s_all.loc[s_all["mode"] == "ddp", "total_train_time_s"].iloc[-1])
            speedup = t1 / t2 if t2 > 0 else 0.0
            print(f"[Speedup] 2-Node DDP is {speedup:.2f}x faster than 1-Node ({t1:.2f}s vs {t2:.2f}s)", flush=True)

        generate_plots(out_dir)

    if is_ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
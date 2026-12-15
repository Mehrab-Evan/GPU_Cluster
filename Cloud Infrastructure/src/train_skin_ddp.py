import argparse
import csv
import os
import subprocess
import time
import zipfile
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from sklearn.metrics import classification_report
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
from torchvision import datasets, models, transforms


def prepare_dataset(data_dir: Path, rank: int) -> Path:
    if (data_dir / "train").exists() and (data_dir / "test").exists():
        return data_dir

    if rank == 0:
        data_dir.mkdir(parents=True, exist_ok=True)
        zip_path = data_dir / "skin-cancer-malignant-vs-benign.zip"
        if not zip_path.exists():
            print("[Data] Downloading fanconic/skin-cancer-malignant-vs-benign from Kaggle...")
            subprocess.run(
                [
                    "kaggle",
                    "datasets",
                    "download",
                    "-d",
                    "fanconic/skin-cancer-malignant-vs-benign",
                    "-p",
                    str(data_dir),
                ],
                check=True,
            )
        print("[Data] Extracting skin-cancer-malignant-vs-benign.zip...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(data_dir)

    if dist.is_initialized():
        dist.barrier()
    return data_dir


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--data-dir", type=str, default="data/skin-cancer")
    args = parser.parse_args()

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_ddp = world_size > 1

    if is_ddp:
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)

    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    dataset_root = prepare_dataset(Path(args.data_dir), rank)

    if rank == 0:
        gpu_name = torch.cuda.get_device_name(device) if torch.cuda.is_available() else "CPU"
        print(
            f"[Setup] Model=MobileNetV2 | Mode={'DDP' if is_ddp else 'SINGLE'} | "
            f"WorldSize={world_size} | Device={gpu_name} | Epochs={args.epochs} | "
            f"BatchSize={args.batch_size}/GPU | GradAccum={args.grad_accum}",
            flush=True,
        )

    train_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    val_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    train_ds = datasets.ImageFolder(dataset_root / "train", transform=train_tf)
    test_ds = datasets.ImageFolder(dataset_root / "test", transform=val_tf)

    train_sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True) if is_ddp else None
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=2,
        pin_memory=True,
    )
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    # Same lightweight MobileNetV2 architecture as train_kidney_ddp.py (~3.5M params -> ~14 MB sync)
    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(train_ds.classes))
    model = model.to(device)
    if is_ddp:
        model = DDP(model, device_ids=[local_rank])

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    total_start = time.time()
    for epoch in range(1, args.epochs + 1):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        model.train()
        ep_start = time.time()
        correct, total, loss_sum = 0, 0, 0.0
        optimizer.zero_grad()

        for step, (x, y) in enumerate(train_loader):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            is_sync_step = ((step + 1) % args.grad_accum == 0) or ((step + 1) == len(train_loader))
            sync_ctx = nullcontext() if (not is_ddp or is_sync_step) else model.no_sync()

            with sync_ctx:
                out = model(x)
                loss = criterion(out, y) / args.grad_accum
                loss.backward()

            if is_sync_step:
                optimizer.step()
                optimizer.zero_grad()

            loss_sum += loss.item() * args.grad_accum * x.size(0)
            correct += (out.argmax(1) == y).sum().item()
            total += x.size(0)

        ep_time = time.time() - ep_start
        img_s = (total * world_size) / ep_time
        if rank == 0:
            print(
                f"Epoch {epoch:02d}/{args.epochs} | loss={loss_sum/total:.4f} "
                f"acc={correct/total:.4f} | time={ep_time:.2f}s | {img_s:.1f} img/s",
                flush=True,
            )

    total_time = time.time() - total_start
    if rank == 0:
        model.eval()
        all_preds, all_labels = [], []
        with torch.no_grad():
            for x, y in test_loader:
                x = x.to(device)
                preds = model(x).argmax(1).cpu().numpy()
                all_preds.extend(preds)
                all_labels.extend(y.numpy())

        test_acc = float(np.mean(np.array(all_preds) == np.array(all_labels)))
        peak_vram = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if torch.cuda.is_available() else 0.0
        print("\n=== Classification Report (Test Set) ===")
        print(classification_report(all_labels, all_preds, target_names=train_ds.classes, digits=4))
        print(f"[Benchmark] Mode={'DDP' if is_ddp else 'SINGLE'} | WorldSize={world_size} | TestAcc={test_acc:.4f} | TotalTime={total_time:.2f}s | PeakVRAM={peak_vram:.1f} MB")

        Path("results").mkdir(exist_ok=True)
        summary_path = Path("results/skin_ddp_summary.csv")
        write_header = not summary_path.exists()
        with open(summary_path, "a", newline="") as f:
            writer = csv.writer(f)
            if write_header:
                writer.writerow(["mode", "world_size", "epochs", "test_acc", "total_time_s", "peak_vram_mb"])
            writer.writerow(["DDP" if is_ddp else "SINGLE", world_size, args.epochs, f"{test_acc:.4f}", f"{total_time:.2f}", f"{peak_vram:.1f}"])

    if is_ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

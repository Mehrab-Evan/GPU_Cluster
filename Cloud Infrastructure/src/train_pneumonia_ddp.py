import argparse
import csv
import os
import subprocess
import time
import zipfile
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
from torchvision import datasets, models, transforms


def prepare_dataset(data_dir: Path, rank: int) -> Path:
    dataset_root = data_dir / "chest_xray"
    if (dataset_root / "train").exists() and (dataset_root / "test").exists():
        return dataset_root

    if rank == 0:
        data_dir.mkdir(parents=True, exist_ok=True)
        zip_path = data_dir / "chest-xray-pneumonia.zip"
        if not zip_path.exists():
            print("[Data] Downloading paultimothymooney/chest-xray-pneumonia from Kaggle...")
            subprocess.run(
                [
                    "kaggle",
                    "datasets",
                    "download",
                    "-d",
                    "paultimothymooney/chest-xray-pneumonia",
                    "-p",
                    str(data_dir),
                ],
                check=True,
            )
        print("[Data] Extracting chest-xray-pneumonia.zip...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(data_dir)
        # Handle nested chest_xray/chest_xray if present
        nested = dataset_root / "chest_xray"
        if nested.exists() and (nested / "train").exists():
            return nested

    if dist.is_initialized():
        dist.barrier()

    nested = dataset_root / "chest_xray"
    if nested.exists() and (nested / "train").exists():
        return nested
    return dataset_root


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--data-dir", type=str, default="data/chest-xray-pneumonia")
    args = parser.parse_args()

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_ddp = world_size > 1

    if is_ddp:
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)

    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    data_dir = Path(args.data_dir)
    dataset_root = prepare_dataset(data_dir, rank)

    if rank == 0:
        gpu_name = torch.cuda.get_device_name(device) if torch.cuda.is_available() else "CPU"
        print(
            f"[Setup] Model=EfficientNet-B0 | Mode={'DDP' if is_ddp else 'SINGLE'} | "
            f"WorldSize={world_size} | Device={gpu_name} | Epochs={args.epochs} | "
            f"BatchSize={args.batch_size}/GPU | AMP={args.amp}",
            flush=True,
        )

    train_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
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

    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(train_ds.classes))
    model = model.to(device)
    if is_ddp:
        model = DDP(model, device_ids=[local_rank])

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp)

    total_start = time.time()
    for epoch in range(1, args.epochs + 1):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        model.train()
        ep_start = time.time()
        correct, total, loss_sum = 0, 0, 0.0

        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=args.amp):
                out = model(x)
                loss = criterion(out, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            loss_sum += loss.item() * x.size(0)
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
        test_correct, test_total = 0, 0
        with torch.no_grad():
            for x, y in test_loader:
                x, y = x.to(device), y.to(device)
                test_correct += (model(x).argmax(1) == y).sum().item()
                test_total += x.size(0)
        test_acc = test_correct / test_total
        peak_vram = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if torch.cuda.is_available() else 0.0
        print(f"[Benchmark] Mode={'DDP' if is_ddp else 'SINGLE'} | WorldSize={world_size} | TestAcc={test_acc:.4f} | TotalTime={total_time:.2f}s | PeakVRAM={peak_vram:.1f} MB")

        Path("results").mkdir(exist_ok=True)
        summary_path = Path("results/pneumonia_ddp_summary.csv")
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

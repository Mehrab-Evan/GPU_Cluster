#!/usr/bin/env python3
"""
Distributed PyTorch (DDP + NCCL) training, benchmarking, and temperature-scaling
calibration for MobileNetV2 on the CT Kidney Dataset (Cyst / Normal / Stone / Tumor).

Ported from Kidney_Calibration_Extension_ran_in_Colab.ipynb for a 2-PC GPU cluster.
"""

import argparse
import csv
import os
import pathlib
import random
import time
import zipfile
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
import torch.nn as nn
from PIL import Image
from sklearn.metrics import classification_report, log_loss
from sklearn.model_selection import train_test_split
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler
from torchvision import transforms
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

SEED = 42
CLASS_NAMES = ["Cyst", "Normal", "Stone", "Tumor"]
NUM_CLASSES = 4
KAGGLE_SLUG = "nazmul0087/ct-kidney-dataset-normal-cyst-tumor-and-stone"


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def sync_cuda():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def find_dataset_root(data_dir: pathlib.Path) -> pathlib.Path | None:
    if not data_dir.exists():
        return None
    if {c.name for c in data_dir.iterdir() if c.is_dir()} >= set(CLASS_NAMES):
        return data_dir
    for p in data_dir.rglob("*"):
        if p.is_dir() and {c.name for c in p.iterdir() if c.is_dir()} >= set(CLASS_NAMES):
            return p
    return None


def prepare_dataset(data_dir: pathlib.Path, rank: int) -> pathlib.Path:
    if rank == 0:
        found = find_dataset_root(data_dir)
        if found is None:
            data_dir.mkdir(parents=True, exist_ok=True)
            print(f"[Data] Dataset not found in {data_dir}. Attempting Kaggle download...", flush=True)
            zip_path = data_dir / "ct-kidney-dataset.zip"
            ret = os.system(f'kaggle datasets download -d {KAGGLE_SLUG} -p "{data_dir}"')
            if ret != 0:
                raise RuntimeError(
                    f"Failed to download dataset via Kaggle CLI. "
                    f"Please place the CT Kidney dataset folders ({CLASS_NAMES}) in {data_dir} on all nodes."
                )
            zips = list(data_dir.glob("*.zip"))
            if not zips:
                raise RuntimeError(f"No zip file found in {data_dir} after Kaggle download.")
            with zipfile.ZipFile(zips[0], "r") as zf:
                zf.extractall(data_dir)
            if zip_path.exists():
                zip_path.unlink()
    if dist.is_initialized():
        dist.barrier()
    found = find_dataset_root(data_dir)
    if found is None:
        raise FileNotFoundError(
            f"Dataset with folders {CLASS_NAMES} not found under {data_dir} on rank {rank}. "
            f"Ensure each node has the dataset at {data_dir}."
        )
    return found


def build_splits(dataset_path: pathlib.Path, seed: int = SEED):
    records = []
    for class_dir in sorted(dataset_path.iterdir()):
        if not class_dir.is_dir() or class_dir.name not in CLASS_NAMES:
            continue
        label = CLASS_NAMES.index(class_dir.name)
        for img_path in sorted(class_dir.glob("*")):
            if img_path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                records.append((str(img_path), label))

    df = pd.DataFrame(records, columns=["filepath", "label"])
    train_df, temp_df = train_test_split(
        df, train_size=0.70, stratify=df["label"], random_state=seed
    )
    val_df, test_df = train_test_split(
        temp_df, train_size=0.50, stratify=temp_df["label"], random_state=seed
    )
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_df.reset_index(drop=True)


class KidneyDataset(Dataset):
    def __init__(self, df: pd.DataFrame, transform=None):
        self.paths = df["filepath"].tolist()
        self.labels = df["label"].tolist()
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, self.labels[idx]


class MobileNetV2Kidney(nn.Module):
    def __init__(self, num_classes: int = NUM_CLASSES):
        super().__init__()
        backbone = mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V1)
        for p in backbone.parameters():
            p.requires_grad = False
        self.features = backbone.features
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(0.3)
        self.classifier = nn.Linear(backbone.last_channel, num_classes)

    def forward(self, x):
        self.features.eval()
        with torch.no_grad():
            x = self.features(x)
        x = self.pool(x).flatten(1)
        x = self.dropout(x)
        return self.classifier(x)


def evaluate_loss_acc(model, loader, criterion, device, use_amp: bool):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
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
    return total_loss / total_samples, total_correct / total_samples


def collect_logits(model, loader, device, use_amp: bool):
    model.eval()
    all_logits, all_labels = [], []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
                logits = model(images)
            all_logits.append(logits.float().cpu().numpy())
            all_labels.append(labels.numpy())
    return np.concatenate(all_logits), np.concatenate(all_labels)


def softmax_temperature(logits: np.ndarray, T: float) -> np.ndarray:
    scaled = logits / T
    exp = np.exp(scaled - np.max(scaled, axis=1, keepdims=True))
    return exp / np.sum(exp, axis=1, keepdims=True)


def fit_temperature(logits: np.ndarray, labels: np.ndarray):
    best_T, best_nll = 1.0, np.inf
    for T in np.linspace(0.5, 5.0, 91):
        probs = softmax_temperature(logits, float(T))
        nll = log_loss(labels, probs, labels=list(range(NUM_CLASSES)))
        if nll < best_nll:
            best_nll, best_T = nll, float(T)
    return best_T, best_nll


def expected_calibration_error(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    correct = (predictions == labels).astype(int)
    bin_edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
        mask = (confidences > lo) & (confidences <= hi)
        if mask.sum() == 0:
            continue
        ece += np.abs(correct[mask].mean() - confidences[mask].mean()) * mask.sum() / len(labels)
    return float(ece)


def multiclass_brier_score(probs: np.ndarray, labels: np.ndarray, n_classes: int = NUM_CLASSES) -> float:
    one_hot = np.eye(n_classes)[labels]
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def main():
    parser = argparse.ArgumentParser(description="Distributed MobileNetV2 Kidney Calibration")
    parser.add_argument("--data-dir", type=str, default="data/ct-kidney-dataset")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--amp", action="store_true", help="Enable FP16 mixed precision")
    parser.add_argument("--single-only", action="store_true", help="Run on 1 GPU without DDP")
    parser.add_argument("--out-dir", type=str, default="results")
    args = parser.parse_args()

    set_seed(SEED)
    is_ddp = (not args.single_only) and ("RANK" in os.environ) and ("WORLD_SIZE" in os.environ)

    if is_ddp:
        dist.init_process_group(backend="nccl" if torch.cuda.is_available() else "gloo")
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
    else:
        rank = 0
        world_size = 1
        local_rank = 0

    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.set_device(device)

    t_start_total = time.perf_counter()
    data_dir = pathlib.Path(args.data_dir)
    dataset_path = prepare_dataset(data_dir, rank)
    train_df, val_df, test_df = build_splits(dataset_path, SEED)

    if rank == 0:
        print(
            f"[Setup] Mode={'DDP' if is_ddp else 'Single'} | WorldSize={world_size} | "
            f"Device={torch.cuda.get_device_name(device) if torch.cuda.is_available() else 'CPU'} | "
            f"AMP={args.amp}",
            flush=True,
        )
        print(
            f"[Data] Train={len(train_df)} | Val={len(val_df)} | Test={len(test_df)}",
            flush=True,
        )

    imagenet_norm = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    train_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        imagenet_norm,
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        imagenet_norm,
    ])

    train_ds = KidneyDataset(train_df, transform=train_tf)
    val_ds = KidneyDataset(val_df, transform=eval_tf)
    test_ds = KidneyDataset(test_df, transform=eval_tf)

    train_sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True, seed=SEED) if is_ddp else None
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=torch.cuda.is_available())
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=torch.cuda.is_available())

    base_model = MobileNetV2Kidney(NUM_CLASSES).to(device)
    model = DDP(base_model, device_ids=[local_rank]) if (is_ddp and torch.cuda.is_available()) else (DDP(base_model) if is_ddp else base_model)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3, min_lr=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=(args.amp and torch.cuda.is_available()))

    out_dir = pathlib.Path(args.out_dir)
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        epoch_rows = []

    best_val_loss = float("inf")
    best_state = None
    patience_counter = 0
    patience = 5

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    t_train_start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)

        model.train()
        sync_cuda()
        t_ep_start = time.perf_counter()

        running_loss = 0.0
        running_correct = 0
        running_samples = 0

        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(args.amp and torch.cuda.is_available()), dtype=torch.float16):
                logits = model(images)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            bs = labels.size(0)
            running_loss += loss.item() * bs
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
        ep_time = time.perf_counter() - t_ep_start
        throughput = global_samples / ep_time

        val_loss, val_acc = evaluate_loss_acc(base_model, val_loader, criterion, device, args.amp and torch.cuda.is_available())
        scheduler.step(val_loss)

        stop_flag = 0
        if rank == 0:
            lr_now = optimizer.param_groups[0]["lr"]
            print(
                f"Epoch {epoch:02d}/{args.epochs} | "
                f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
                f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} | "
                f"lr={lr_now:.1e} | time={ep_time:.2f}s | {throughput:.1f} img/s",
                flush=True,
            )
            epoch_rows.append({
                "mode": "ddp" if is_ddp else "single",
                "world_size": world_size,
                "epoch": epoch,
                "train_loss": round(train_loss, 5),
                "train_acc": round(train_acc, 5),
                "val_loss": round(val_loss, 5),
                "val_acc": round(val_acc, 5),
                "epoch_time_s": round(ep_time, 3),
                "throughput_img_s": round(throughput, 2),
            })
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = {k: v.cpu().clone() for k, v in base_model.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    stop_flag = 1

        if is_ddp:
            stop_tensor = torch.tensor([stop_flag], dtype=torch.int32, device=device)
            dist.broadcast(stop_tensor, src=0)
            stop_flag = int(stop_tensor.item())

        if stop_flag == 1:
            if rank == 0:
                print(f"[EarlyStopping] Triggered at epoch {epoch}.", flush=True)
            break

    sync_cuda()
    total_train_time = time.perf_counter() - t_train_start
    peak_vram_mb = (torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if torch.cuda.is_available() else 0.0

    if rank == 0:
        if best_state is not None:
            base_model.load_state_dict(best_state)
            torch.save(best_state, out_dir / "mobilenetv2_kidney_best.pt")

        val_logits, val_labels = collect_logits(base_model, val_loader, device, args.amp and torch.cuda.is_available())
        test_logits, test_labels = collect_logits(base_model, test_loader, device, args.amp and torch.cuda.is_available())

        test_probs = softmax_temperature(test_logits, 1.0)
        test_preds = np.argmax(test_probs, axis=1)

        best_T, best_val_nll = fit_temperature(val_logits, val_labels)
        cal_probs = softmax_temperature(test_logits, best_T)
        cal_preds = np.argmax(cal_probs, axis=1)
        assert np.array_equal(test_preds, cal_preds), "Temperature scaling altered predictions!"

        acc = float((test_preds == test_labels).mean())
        nll_before = log_loss(test_labels, test_probs, labels=list(range(NUM_CLASSES)))
        nll_after = log_loss(test_labels, cal_probs, labels=list(range(NUM_CLASSES)))
        ece_before = expected_calibration_error(test_probs, test_labels)
        ece_after = expected_calibration_error(cal_probs, test_labels)
        brier_before = multiclass_brier_score(test_probs, test_labels)
        brier_after = multiclass_brier_score(cal_probs, test_labels)
        total_time = time.perf_counter() - t_start_total

        print("\n=== Classification Report (Test Set) ===", flush=True)
        print(classification_report(test_labels, test_preds, target_names=CLASS_NAMES, digits=4), flush=True)

        print(f"Best Temperature T = {best_T:.3f} (val NLL = {best_val_nll:.4f})", flush=True)
        print(f"Accuracy:    {acc:.4f}", flush=True)
        print(f"NLL:         {nll_before:.4f} -> {nll_after:.4f}", flush=True)
        print(f"ECE:         {ece_before:.4f} -> {ece_after:.4f}", flush=True)
        print(f"Brier Score: {brier_before:.4f} -> {brier_after:.4f}", flush=True)
        print(
            f"[Benchmark] Mode={'DDP' if is_ddp else 'Single'} | WorldSize={world_size} | "
            f"TrainTime={total_train_time:.2f}s | TotalTime={total_time:.2f}s | PeakVRAM={peak_vram_mb:.1f} MB",
            flush=True,
        )

        pd.DataFrame(epoch_rows).to_csv(out_dir / "kidney_ddp_epochs.csv", index=False)

        summary_path = out_dir / "kidney_ddp_summary.csv"
        write_header = not summary_path.exists()
        with open(summary_path, "a", newline="") as f:
            writer = csv.writer(f)
            if write_header:
                writer.writerow([
                    "timestamp", "mode", "world_size", "amp", "epochs_ran",
                    "total_train_time_s", "total_time_s", "peak_vram_mb",
                    "test_acc", "best_T", "nll_before", "nll_after",
                    "ece_before", "ece_after", "brier_before", "brier_after",
                ])
            writer.writerow([
                datetime.now().isoformat(timespec="seconds"),
                "ddp" if is_ddp else "single",
                world_size,
                args.amp,
                len(epoch_rows),
                round(total_train_time, 3),
                round(total_time, 3),
                round(peak_vram_mb, 1),
                round(acc, 4),
                round(best_T, 3),
                round(nll_before, 4),
                round(nll_after, 4),
                round(ece_before, 4),
                round(ece_after, 4),
                round(brier_before, 4),
                round(brier_after, 4),
            ])

    if is_ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

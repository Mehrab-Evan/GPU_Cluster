#!/usr/bin/env python3
"""
YOLO11 Object Detection Benchmark (1-Node vs 2-Node DDP)
Saves per-epoch metrics, summary benchmark CSV, 1-Node vs 2-Node speedup,
and plots graphs into <out-dir>/plots/.
"""

import argparse
import os
import pathlib
import time
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
import torch.distributed as dist
from ultralytics import YOLO


def is_rank_zero() -> bool:
    return int(os.environ.get("RANK", os.environ.get("SLURM_PROCID", "0"))) == 0


def status_bar(current: int, total: int, width: int = 20) -> str:
    filled = int(width * current / max(total, 1))
    return "[" + "█" * filled + "░" * (width - filled) + f"] {current}/{total}"


def count_dataset_images(data_yaml: str) -> int:
    """Best-effort count of training images from dataset YAML/directory for throughput calculation."""
    try:
        import yaml
        p = pathlib.Path(data_yaml)
        if not p.exists():
            return 0
        cfg = yaml.safe_load(p.read_text()) or {}
        root = pathlib.Path(cfg.get("path", p.parent))
        train_entry = cfg.get("train")
        if not train_entry:
            return 0
        train_path = pathlib.Path(train_entry)
        if not train_path.is_absolute():
            train_path = root / train_path

        exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        if train_path.is_file() and train_path.suffix == ".txt":
            lines = [ln.strip() for ln in train_path.read_text().splitlines() if ln.strip()]
            return len(lines)
        if train_path.is_dir():
            return sum(1 for f in train_path.rglob("*") if f.is_file() and f.suffix.lower() in exts)
    except Exception:
        pass
    return 0


def generate_plots(out_dir: pathlib.Path):
    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "yolo_benchmark_summary.csv"
    epochs_path = out_dir / "yolo_benchmark_epochs.csv"

    if summary_path.exists():
        sdf = pd.read_csv(summary_path)
        latest = sdf.groupby("mode", as_index=False).tail(1).copy()
        latest["label"] = latest["mode"].map({"single": "1-Node (1 GPU)", "ddp": "2-Node (2 GPUs)"})

        fig, axes = plt.subplots(1, 4, figsize=(16, 4.2))
        colors = ["#4C72B0", "#55A868"]

        panels = [
            ("total_train_time_s", "Total Train Time (s)", "s"),
            ("avg_epoch_time_s", "Avg Epoch Time (s)", "s"),
            ("avg_throughput_img_s", "Throughput (img/s)", " img/s"),
            ("best_map50", "Best mAP@50", ""),
        ]
        for ax, (col, title, unit) in zip(axes, panels):
            vals = latest[col].fillna(0.0)
            ax.bar(latest["label"], vals, color=colors[: len(latest)])
            ax.set_title(title)
            for i, v in enumerate(vals):
                fmt = f"{v:.3f}" if col == "best_map50" else f"{v:.1f}{unit}"
                ax.text(i, v, fmt, ha="center", va="bottom", fontweight="bold", fontsize=9)

        plt.suptitle("YOLO Benchmark: 1-Node vs 2-Node Performance", fontsize=13, fontweight="bold")
        plt.tight_layout()
        plt.savefig(plots_dir / "yolo_speedup_1node_vs_2node.png", dpi=150)
        plt.close()

    if epochs_path.exists():
        edf = pd.read_csv(epochs_path)
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
        for mode, grp in edf.groupby("mode"):
            lbl = "1-Node" if mode == "single" else "2-Node DDP"
            axes[0].plot(grp["epoch"], grp["train_box_loss"], marker="o", markersize=3, label=f"{lbl} Box Loss")
            axes[1].plot(grp["epoch"], grp["mAP50"], marker="o", markersize=3, label=f"{lbl} mAP@50")
            axes[1].plot(grp["epoch"], grp["mAP50_95"], marker="s", markersize=3, linestyle="--", label=f"{lbl} mAP@50-95")
            axes[2].plot(grp["epoch"], grp["throughput_img_s"], marker="o", markersize=3, label=f"{lbl} img/s")

        axes[0].set_title("Box Loss per Epoch")
        axes[0].set_xlabel("Epoch")
        axes[0].legend(fontsize=8)

        axes[1].set_title("Validation mAP per Epoch")
        axes[1].set_xlabel("Epoch")
        axes[1].legend(fontsize=8)

        axes[2].set_title("Throughput per Epoch (img/s)")
        axes[2].set_xlabel("Epoch")
        axes[2].legend(fontsize=8)

        plt.suptitle("YOLO Epoch-by-Epoch Metrics & Throughput", fontsize=13, fontweight="bold")
        plt.tight_layout()
        plt.savefig(plots_dir / "yolo_training_curves.png", dpi=150)
        plt.close()

    print(f"[Step 5/5] Saved YOLO graphs to {plots_dir}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="YOLO11 1-Node vs 2-Node DDP Benchmark")
    parser.add_argument("--model", type=str, default="yolo11m.pt")
    parser.add_argument("--data", type=str, default="VOC.yaml")
    parser.add_argument("--out-dir", type=str, default="results")
    parser.add_argument("--project", type=str, default="results/yolo_runs")
    parser.add_argument("--name", type=str, default="exp_yolo")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--single-only", action="store_true")
    args = parser.parse_args()

    is_ddp = (not args.single_only) and ("RANK" in os.environ) and ("WORLD_SIZE" in os.environ)
    world_size = int(os.environ.get("WORLD_SIZE", "1")) if is_ddp else 1
    local_rank = int(os.environ.get("LOCAL_RANK", "0")) if is_ddp else 0
    mode_str = "ddp" if is_ddp else "single"

    if is_ddp and not dist.is_initialized():
        dist.init_process_group(backend="nccl")
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)

    out_dir = pathlib.Path(args.out_dir)
    if is_rank_zero():
        out_dir.mkdir(parents=True, exist_ok=True)
        print(
            f"[Step 1/5] Setup | Mode={mode_str.upper()} | WorldSize={world_size} | Model={args.model} | "
            f"Data={args.data} | Epochs={args.epochs} | ImgSz={args.imgsz} | Batch={args.batch_size} | AMP={args.amp}",
            flush=True,
        )

    approx_train_imgs = count_dataset_images(args.data)
    epoch_records = []
    epoch_timer = {"start": time.perf_counter()}

    def on_train_epoch_start(trainer):
        epoch_timer["start"] = time.perf_counter()

    def on_fit_epoch_end(trainer):
        if not is_rank_zero():
            return
        ep_time = max(time.perf_counter() - epoch_timer["start"], 1e-6)
        epoch_num = int(trainer.epoch) + 1
        metrics = trainer.metrics or {}
        loss_items = trainer.label_loss_items(trainer.loss_items, prefix="train") if hasattr(trainer, "label_loss_items") else {}

        map50 = float(metrics.get("metrics/mAP50(B)", 0.0))
        map50_95 = float(metrics.get("metrics/mAP50-95(B)", 0.0))
        precision = float(metrics.get("metrics/precision(B)", 0.0))
        recall = float(metrics.get("metrics/recall(B)", 0.0))

        train_box = float(loss_items.get("train/box_loss", 0.0))
        train_cls = float(loss_items.get("train/cls_loss", 0.0))
        train_dfl = float(loss_items.get("train/dfl_loss", 0.0))
        throughput = (approx_train_imgs / ep_time) if approx_train_imgs > 0 else 0.0

        bar = status_bar(epoch_num, args.epochs)
        print(
            f"[Step 3/5] {bar} | box_loss={train_box:.4f} | mAP50={map50:.4f} | "
            f"mAP50-95={map50_95:.4f} | time={ep_time:.2f}s | {throughput:.1f} img/s",
            flush=True,
        )
        epoch_records.append({
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "mode": mode_str,
            "world_size": world_size,
            "model": args.model,
            "data": args.data,
            "epoch": epoch_num,
            "train_box_loss": round(train_box, 5),
            "train_cls_loss": round(train_cls, 5),
            "train_dfl_loss": round(train_dfl, 5),
            "precision": round(precision, 5),
            "recall": round(recall, 5),
            "mAP50": round(map50, 5),
            "mAP50_95": round(map50_95, 5),
            "epoch_time_s": round(ep_time, 3),
            "throughput_img_s": round(throughput, 2),
        })

    if is_rank_zero():
        print(f"[Step 2/5] Loading {args.model} and preparing dataset ({args.data})...", flush=True)

    model = YOLO(args.model)
    model.add_callback("on_train_epoch_start", on_train_epoch_start)
    model.add_callback("on_fit_epoch_end", on_fit_epoch_end)

    device_arg = local_rank if torch.cuda.is_available() else "cpu"
    t_start = time.perf_counter()

    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch_size,
        workers=args.workers,
        amp=args.amp,
        device=device_arg,
        project=args.project,
        name=f"{args.name}_{mode_str}",
        exist_ok=True,
        verbose=is_rank_zero(),
    )

    total_train_time = time.perf_counter() - t_start

    if is_rank_zero() and epoch_records:
        edf_new = pd.DataFrame(epoch_records)
        epochs_path = out_dir / "yolo_benchmark_epochs.csv"
        if epochs_path.exists():
            edf_old = pd.read_csv(epochs_path)
            edf_old = edf_old[edf_old["mode"] != mode_str]
            edf_all = pd.concat([edf_old, edf_new], ignore_index=True)
        else:
            edf_all = edf_new
        edf_all.to_csv(epochs_path, index=False)

        avg_ep_time = float(edf_new["epoch_time_s"].mean())
        avg_tput = float(edf_new["throughput_img_s"].mean())
        best_map50 = float(edf_new["mAP50"].max())
        best_map50_95 = float(edf_new["mAP50_95"].max())

        summary_path = out_dir / "yolo_benchmark_summary.csv"
        s_new = pd.DataFrame([{
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "mode": mode_str,
            "world_size": world_size,
            "model": args.model,
            "data": args.data,
            "epochs": args.epochs,
            "imgsz": args.imgsz,
            "batch_size": args.batch_size,
            "total_train_time_s": round(total_train_time, 3),
            "avg_epoch_time_s": round(avg_ep_time, 3),
            "avg_throughput_img_s": round(avg_tput, 2),
            "best_map50": round(best_map50, 5),
            "best_map50_95": round(best_map50_95, 5),
        }])
        if summary_path.exists():
            s_old = pd.read_csv(summary_path)
            s_old = s_old[s_old["mode"] != mode_str]
            s_all = pd.concat([s_old, s_new], ignore_index=True)
        else:
            s_all = s_new
        s_all.to_csv(summary_path, index=False)

        print(
            f"\n[Step 4/5] Summary | Mode={mode_str.upper()} | TotalTime={total_train_time:.2f}s | "
            f"AvgEpoch={avg_ep_time:.2f}s | AvgThroughput={avg_tput:.1f} img/s | Best mAP50={best_map50:.4f}",
            flush=True,
        )

        if {"single", "ddp"}.issubset(set(s_all["mode"])):
            t1 = float(s_all.loc[s_all["mode"] == "single", "total_train_time_s"].iloc[-1])
            t2 = float(s_all.loc[s_all["mode"] == "ddp", "total_train_time_s"].iloc[-1])
            speedup = t1 / t2 if t2 > 0 else 0.0
            print(f"[Speedup] 2-Node DDP is {speedup:.2f}x faster than 1-Node ({t1:.2f}s vs {t2:.2f}s)", flush=True)

        generate_plots(out_dir)

    if is_ddp and dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

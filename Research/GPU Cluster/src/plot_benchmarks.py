#!/usr/bin/env python3
"""
Generate visual benchmark and calibration graphs from:
  - results/kidney_ddp_summary.csv
  - results/kidney_ddp_epochs.csv
Saves PNGs to results/plots/.
"""

import argparse
import pathlib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_summary_benchmarks(summary_df: pd.DataFrame, out_dir: pathlib.Path):
    # Keep latest run per mode (single vs ddp)
    latest = summary_df.groupby("mode", as_index=False).tail(1).copy()
    latest["label"] = latest["mode"].map({"single": "1-PC (Single)", "ddp": "2-PC (DDP)"})

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    colors = ["#4C72B0", "#55A868"]

    # 1. Total Train Time
    axes[0].bar(latest["label"], latest["total_train_time_s"], color=colors[: len(latest)])
    axes[0].set_title("Total Training Time (s)")
    axes[0].set_ylabel("Seconds (lower is better)")
    for i, v in enumerate(latest["total_train_time_s"]):
        axes[0].text(i, v, f"{v:.1f}s", ha="center", va="bottom", fontweight="bold")

    # 2. Total End-to-End Time
    axes[1].bar(latest["label"], latest["total_time_s"], color=colors[: len(latest)])
    axes[1].set_title("Total End-to-End Time (s)")
    axes[1].set_ylabel("Seconds (lower is better)")
    for i, v in enumerate(latest["total_time_s"]):
        axes[1].text(i, v, f"{v:.1f}s", ha="center", va="bottom", fontweight="bold")

    # 3. Peak VRAM
    axes[2].bar(latest["label"], latest["peak_vram_mb"], color=colors[: len(latest)])
    axes[2].set_title("Peak GPU VRAM (MB)")
    axes[2].set_ylabel("MB")
    for i, v in enumerate(latest["peak_vram_mb"]):
        axes[2].text(i, v, f"{v:.1f} MB", ha="center", va="bottom", fontweight="bold")

    plt.suptitle("1-PC vs 2-PC Cluster Training Benchmark", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_dir / "benchmark_1pc_vs_2pc.png", dpi=150)
    plt.close()


def plot_calibration_metrics(summary_df: pd.DataFrame, out_dir: pathlib.Path):
    latest = summary_df.groupby("mode", as_index=False).tail(1).copy()
    metrics = ["nll", "ece", "brier"]
    titles = ["Negative Log-Likelihood (NLL)", "Expected Calibration Error (ECE)", "Brier Score"]

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    x = np.arange(len(latest))
    width = 0.35
    labels = latest["mode"].map({"single": "1-PC (Single)", "ddp": "2-PC (DDP)"}).tolist()

    for ax, m, title in zip(axes, metrics, titles):
        before = latest[f"{m}_before"].values
        after = latest[f"{m}_after"].values
        ax.bar(x - width / 2, before, width, label="Before Scaling", color="#C44E52")
        ax.bar(x + width / 2, after, width, label="After Scaling", color="#55A868")
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_title(title)
        ax.legend()
        for i, v in enumerate(before):
            ax.text(i - width / 2, v, f"{v:.4f}", ha="center", va="bottom", fontsize=8)
        for i, v in enumerate(after):
            ax.text(i + width / 2, v, f"{v:.4f}", ha="center", va="bottom", fontsize=8)

    plt.suptitle("Temperature Scaling Calibration (Before vs After)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_dir / "calibration_before_after.png", dpi=150)
    plt.close()


def plot_epoch_curves(epochs_df: pd.DataFrame, out_dir: pathlib.Path):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))

    axes[0].plot(epochs_df["epoch"], epochs_df["train_loss"], label="Train Loss", marker="o", markersize=3)
    axes[0].plot(epochs_df["epoch"], epochs_df["val_loss"], label="Val Loss", marker="s", markersize=3)
    axes[0].set_title("Loss per Epoch")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()

    axes[1].plot(epochs_df["epoch"], epochs_df["train_acc"], label="Train Acc", marker="o", markersize=3)
    axes[1].plot(epochs_df["epoch"], epochs_df["val_acc"], label="Val Acc", marker="s", markersize=3)
    axes[1].set_title("Accuracy per Epoch")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()

    axes[2].plot(epochs_df["epoch"], epochs_df["throughput_img_s"], color="#8172B2", marker="o", markersize=3)
    axes[2].set_title("Throughput per Epoch")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Images / sec")

    plt.suptitle("Training Curves & Throughput", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_dir / "epoch_curves.png", dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Plot kidney DDP benchmarks & calibration")
    parser.add_argument("--results-dir", type=str, default="results")
    args = parser.parse_args()

    res_dir = pathlib.Path(args.results_dir)
    out_dir = res_dir / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_path = res_dir / "kidney_ddp_summary.csv"
    epochs_path = res_dir / "kidney_ddp_epochs.csv"

    if summary_path.exists():
        summary_df = pd.read_csv(summary_path)
        plot_summary_benchmarks(summary_df, out_dir)
        plot_calibration_metrics(summary_df, out_dir)
        print(f"Saved summary plots to {out_dir}")
    else:
        print(f"Missing {summary_path}")

    if epochs_path.exists():
        epochs_df = pd.read_csv(epochs_path)
        plot_epoch_curves(epochs_df, out_dir)
        print(f"Saved epoch curves to {out_dir}")
    else:
        print(f"Missing {epochs_path}")


if __name__ == "__main__":
    main()

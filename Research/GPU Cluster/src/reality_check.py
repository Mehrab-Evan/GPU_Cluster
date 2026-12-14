#!/usr/bin/env python3
"""
GPU Cluster 30-Minute Reality Check (2x RTX 3050 6GB over 1 Gbps Ethernet)
Measures:
  1. NCCL AllReduce effective bandwidth (100 MB & 500 MB)
  2. Tri-modal K=1 vs K=16 in FP32 and AMP FP16 (ResNet-18, Whisper-Tiny, GPT-2 Small)
  3. Exact GPU T_comp vs T_comm (with torch.cuda.synchronize()) and Peak VRAM (MB)
"""

import argparse
import csv
import os
import time
from datetime import datetime

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torchvision.models import resnet18
from transformers import GPT2Config, GPT2LMHeadModel, WhisperConfig, WhisperForConditionalGeneration


def sync_cuda():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def measure_nccl_bandwidth(rank: int, device: torch.device):
    results = []
    for size_mb in [100, 500]:
        num_elems = (size_mb * 1024 * 1024) // 4
        tensor = torch.ones(num_elems, dtype=torch.float32, device=device)
        dist.barrier()
        sync_cuda()
        t0 = time.perf_counter()
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        sync_cuda()
        dt = time.perf_counter() - t0
        bw_mbps = (size_mb * 8.0) / dt
        bw_mbs = size_mb / dt
        if rank == 0:
            print(f"[NCCL BW] {size_mb} MB AllReduce: {dt:.3f}s | {bw_mbs:.2f} MB/s ({bw_mbps:.1f} Mbps)", flush=True)
        results.append((size_mb, dt, bw_mbs, bw_mbps))
        del tensor
        torch.cuda.empty_cache()
    return results


def build_model_and_batch(model_name: str, batch_size: int, device: torch.device):
    if model_name == "resnet18":
        model = resnet18(num_classes=10).to(device)
        x = torch.randn(batch_size, 3, 224, 224, device=device)
        y = torch.randint(0, 10, (batch_size,), device=device)
        criterion = nn.CrossEntropyLoss()

        def step_fn(m, opt_amp):
            with torch.amp.autocast("cuda", enabled=opt_amp, dtype=torch.float16):
                out = m(x)
                loss = criterion(out, y)
            return loss

        unit = "img/s"
        samples_per_micro = batch_size

    elif model_name == "whisper":
        cfg = WhisperConfig(
            vocab_size=51865,
            d_model=384,
            encoder_layers=4,
            decoder_layers=4,
            encoder_attention_heads=6,
            decoder_attention_heads=6,
            encoder_ffn_dim=1536,
            decoder_ffn_dim=1536,
        )
        model = WhisperForConditionalGeneration(cfg).to(device)
        mel = torch.randn(batch_size, 80, 3000, device=device)
        dec_ids = torch.randint(0, 51865, (batch_size, 32), device=device)

        def step_fn(m, opt_amp):
            with torch.amp.autocast("cuda", enabled=opt_amp, dtype=torch.float16):
                out = m(input_features=mel, labels=dec_ids)
                loss = out.loss
            return loss

        unit = "clips/s"
        samples_per_micro = batch_size

    elif model_name == "gpt2":
        cfg = GPT2Config(n_embd=768, n_layer=12, n_head=12, n_positions=1024, n_ctx=1024)
        model = GPT2LMHeadModel(cfg).to(device)
        ids = torch.randint(0, cfg.vocab_size, (batch_size, 1024), device=device)

        def step_fn(m, opt_amp):
            with torch.amp.autocast("cuda", enabled=opt_amp, dtype=torch.float16):
                out = m(input_ids=ids, labels=ids)
                loss = out.loss
            return loss

        unit = "tok/s"
        samples_per_micro = batch_size * 1024

    else:
        raise ValueError(f"Unknown model: {model_name}")

    return model, step_fn, unit, samples_per_micro


def run_benchmark(
    model_name: str,
    batch_size: int,
    k_accum: int,
    use_amp: bool,
    distributed: bool,
    rank: int,
    world_size: int,
    device: torch.device,
    warmup_steps: int = 1,
    timed_steps: int = 3,
):
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.empty_cache()

    model, step_fn, unit, samples_per_micro = build_model_and_batch(model_name, batch_size, device)
    if distributed:
        model = DDP(model, device_ids=[0])

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    comp_times, step_times = [], []
    total_steps = warmup_steps + timed_steps

    for step in range(total_steps):
        optimizer.zero_grad(set_to_none=True)
        if distributed:
            dist.barrier()
        sync_cuda()
        t_step_start = time.perf_counter()

        t_comp_accum = 0.0
        for micro in range(k_accum):
            is_last = micro == (k_accum - 1)
            sync_cuda()
            t_c0 = time.perf_counter()

            if distributed and not is_last:
                with model.no_sync():
                    loss = step_fn(model, use_amp) / k_accum
                    scaler.scale(loss).backward()
            else:
                loss = step_fn(model, use_amp) / k_accum
                scaler.scale(loss).backward()

            sync_cuda()
            t_comp_accum += time.perf_counter() - t_c0

        scaler.step(optimizer)
        scaler.update()
        if distributed:
            dist.barrier()
        sync_cuda()
        t_step_total = time.perf_counter() - t_step_start

        if step >= warmup_steps:
            comp_times.append(t_comp_accum)
            step_times.append(t_step_total)

    avg_step = sum(step_times) / len(step_times)
    avg_comp = sum(comp_times) / len(comp_times)
    avg_comm = max(0.0, avg_step - avg_comp) if distributed else 0.0
    gamma = (avg_comp / avg_comm) if avg_comm > 1e-6 else float("inf")
    nodes = world_size if distributed else 1
    throughput = (nodes * k_accum * samples_per_micro) / avg_step
    peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)

    del model, optimizer, scaler
    torch.cuda.empty_cache()

    return {
        "model": model_name,
        "mode": f"{nodes}N",
        "precision": "FP16_AMP" if use_amp else "FP32",
        "batch_local": batch_size,
        "K": k_accum,
        "step_s": round(avg_step, 4),
        "t_comp_s": round(avg_comp, 4),
        "t_comm_s": round(avg_comm, 4),
        "gamma": round(gamma, 3) if gamma != float("inf") else "inf",
        "throughput": round(throughput, 2),
        "unit": unit,
        "peak_vram_mb": round(peak_vram_mb, 1),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--single-only", action="store_true", help="Run 1-node baseline only")
    parser.add_argument("--backend", default="nccl", choices=["nccl", "gloo"], help="Distributed backend")
    parser.add_argument("--out-csv", default="results/reality_check_summary.csv")
    args = parser.parse_args()

    device = torch.device("cuda:0")
    distributed = not args.single_only

    if distributed:
        dist.init_process_group(backend=args.backend)
        rank = dist.get_rank()
        world_size = dist.get_world_size()
    else:
        rank = 0
        world_size = 1

    if rank == 0:
        print("=" * 72, flush=True)
        print(f"GPU Reality Check | {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | Mode: {'2-Node NCCL' if distributed else '1-Node Baseline'}", flush=True)
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
        print("=" * 72, flush=True)

    if distributed:
        measure_nccl_bandwidth(rank, device)

    configs = [
        ("resnet18", 32, False),
        ("resnet18", 32, True),
        ("whisper", 4, False),
        ("whisper", 4, True),
        ("gpt2", 2, False),
        ("gpt2", 2, True),
    ]

    k_list = [4] if args.single_only else [1, 16]
    rows = []

    for model_name, bs, use_amp in configs:
        for k in k_list:
            prec = "FP16_AMP" if use_amp else "FP32"
            try:
                res = run_benchmark(
                    model_name=model_name,
                    batch_size=bs,
                    k_accum=k,
                    use_amp=use_amp,
                    distributed=distributed,
                    rank=rank,
                    world_size=world_size,
                    device=device,
                )
                rows.append(res)
                if rank == 0:
                    print(
                        f"[{res['mode']}] {model_name:8s} | {prec:8s} | B={bs:2d} | K={k:2d} | "
                        f"Step={res['step_s']:6.3f}s (Comp={res['t_comp_s']:5.3f}s, Comm={res['t_comm_s']:5.3f}s, Gamma={res['gamma']}) | "
                        f"{res['throughput']:8.2f} {res['unit']} | VRAM={res['peak_vram_mb']} MB",
                        flush=True,
                    )
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if rank == 0:
                    print(f"[OOM] {model_name:8s} | {prec:8s} | B={bs:2d} | K={k:2d} exceeded 6GB VRAM", flush=True)

    if rank == 0 and rows:
        os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
        file_exists = os.path.exists(args.out_csv)
        with open(args.out_csv, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            if not file_exists:
                writer.writeheader()
            writer.writerows(rows)
        print(f"\nSaved results to {args.out_csv}", flush=True)

    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Measure the CPU and CUDA crossover of every TENEX pseudotime method."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

import tenex as tnx


def input_data(n: int, seed: int):
    rng = np.random.default_rng(seed + n)
    latent = np.linspace(0, 1, n)
    branch = np.where(np.arange(n) % 2, 1.0, -1.0)
    trajectory = np.c_[
        3 * latent,
        branch * np.maximum(latent - 0.45, 0) * 2,
        np.sin(3 * latent),
    ]
    trajectory += rng.normal(scale=0.03, size=trajectory.shape)
    clusters = np.minimum((latent * 6).astype(np.int64), 5)
    clusters[(latent > 0.65) & (branch < 0)] = 6
    pca = trajectory @ rng.normal(size=(3, 20))
    pca += rng.normal(scale=0.02, size=pca.shape)
    return pca.astype(np.float32), trajectory.astype(np.float32), clusters


def measure(function, repeats: int, synchronize):
    function()
    synchronize()
    values = []
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        synchronize()
        values.append(time.perf_counter() - start)
    return {
        "median_seconds": float(np.median(values)),
        "min_seconds": float(np.min(values)),
        "max_seconds": float(np.max(values)),
        "repeats": repeats,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", nargs="+", type=int, default=[500, 2000, 10000])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("pseudotime_device_scaling.json"))
    args = parser.parse_args()
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    rows = []
    for n in args.sizes:
        pca, trajectory, clusters = input_data(n, args.seed)
        for device in devices:
            synchronize = torch.cuda.synchronize if device == "cuda" else lambda: None
            methods = {
                "DPT": lambda: tnx.pseudotime.dpt(pca, 0, device=device),
                "PAGA-DPT": lambda: tnx.pseudotime.paga(pca, clusters, 0, device=device),
                "Slingshot": lambda: tnx.pseudotime.slingshot(
                    trajectory, clusters, start_cluster=0, device=device),
                "Monocle 3 approximate core": lambda: tnx.pseudotime.monocle3_simpleppt_approximate(
                    trajectory[:, :2], 0, clusters=clusters,
                    n_nodes=min(60, n - 1), device=device),
            }
            for method, function in methods.items():
                stats = measure(function, args.repeats, synchronize)
                rows.append({"cells": n, "method": method, "device": device, **stats})
                print(n, method, device, stats["median_seconds"], flush=True)
    payload = {
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "torch": torch.__version__,
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    main()

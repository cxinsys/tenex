#!/usr/bin/env python3
"""Sample host and GPU use of the native TENEX TE-matrix path."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import threading
import time
from pathlib import Path

import numpy as np

import tenex as tnx

from datasets import DATASETS, resolve_dataset
from run_benchmark import load_dataset, validate_inputs


def resident_gib() -> float:
    fields = Path("/proc/self/statm").read_text().split()
    return int(fields[1]) * os.sysconf("SC_PAGE_SIZE") / 2**30


def gpu_samples(devices: list[int]) -> list[dict[str, int]]:
    output = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,utilization.gpu,memory.used,memory.total",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=2,
    )
    rows = []
    for line in output.strip().splitlines():
        index, utilization, used, total = (
            int(value.strip()) for value in line.split(",")
        )
        if index in devices:
            rows.append(
                {
                    "index": index,
                    "utilization_percent": utilization,
                    "memory_used_mib": used,
                    "memory_total_mib": total,
                }
            )
    return rows


def run_native(matrix: np.ndarray, names: np.ndarray, devices: list[int]):
    expr = tnx.ExpressionData(values=matrix, variable_names=names, layout="variables_first")
    dev = devices[0] if len(devices) == 1 else list(devices)
    return tnx.HistogramTE(backend="native")(expr, device=dev, profile=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=sorted(DATASETS), required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--n-gpus", type=int, required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--interval", type=float, default=0.2)
    parser.add_argument("--profile-repeats", type=int, default=1)
    parser.add_argument("--json-out", type=Path, required=True)
    args = parser.parse_args()
    if args.n_gpus < 1 or args.profile_repeats < 1:
        parser.error("n-gpus and profile-repeats must be positive")

    entry = resolve_dataset(args.dataset, args.data_root)
    validate_inputs(
        entry["expression"],
        entry["pseudotime"],
        entry["branch"],
        entry.get("gene_names"),
    )
    scrna = load_dataset(
        entry["expression"],
        entry["pseudotime"],
        entry["branch"],
        entry.get("gene_names"),
    )
    matrix = np.ascontiguousarray(scrna.data, dtype=np.float32)
    names = np.asarray(scrna.gene_names)
    devices = list(range(args.device, args.device + args.n_gpus))
    run_native(matrix, names, devices)

    stop = threading.Event()
    records: list[dict] = []
    start = time.perf_counter()
    previous_wall = start
    previous_cpu = sum(os.times()[:2])

    def monitor() -> None:
        nonlocal previous_wall, previous_cpu
        while not stop.is_set():
            now = time.perf_counter()
            cpu_now = sum(os.times()[:2])
            wall_delta = max(now - previous_wall, 1.0e-9)
            cpu_percent = (cpu_now - previous_cpu) / wall_delta * 100
            selected = gpu_samples(devices)
            records.append(
                {
                    "time_seconds": now - start,
                    "cpu_percent": cpu_percent,
                    "host_rss_gib": resident_gib(),
                    "gpu_utilization_mean_percent": sum(
                        row["utilization_percent"] for row in selected
                    ) / len(selected),
                    "gpu_memory_sum_gib": sum(
                        row["memory_used_mib"] for row in selected
                    ) / 1024,
                    "gpu_memory_max_gib": max(
                        row["memory_used_mib"] for row in selected
                    ) / 1024,
                    "gpus": selected,
                }
            )
            previous_wall, previous_cpu = now, cpu_now
            stop.wait(args.interval)

    thread = threading.Thread(target=monitor, daemon=True)
    thread.start()
    try:
        for _ in range(args.profile_repeats):
            result = run_native(matrix, names, devices)
    finally:
        stop.set()
        thread.join(timeout=5)
    elapsed = time.perf_counter() - start

    output = {
        "dataset": args.dataset,
        "shape": list(matrix.shape),
        "devices": devices,
        "execution_backend": "TENEX native C++/CUDA",
        "scope": "ordered matrix through assembled TE matrix",
        "elapsed_seconds": elapsed,
        "profile_repeats": args.profile_repeats,
        "sampling_interval_seconds": args.interval,
        "native_timings_seconds": result.timings,
        "samples": records,
    }
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()

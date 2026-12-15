"""Compare native C++ and retained PyTorch TE kernels on identical CPU bins.

This microbenchmark excludes discretization, inference and AOT import time.
It does not represent an end-to-end GRN benchmark or a GPU comparison.
"""
import argparse
import itertools
import json
from pathlib import Path
import platform
import statistics
import time

import numpy as np
import torch

from tenex.kernels.cpu_kernel import _load_module
from tenex.kernels.scatter_add import compute_te_scatter_add


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--genes", type=int, nargs="+", default=[64, 128])
    parser.add_argument("--cells", type=int, nargs="+", default=[256, 2048])
    parser.add_argument("--bins", type=int, nargs="+", default=[2, 7, 17])
    parser.add_argument("--threads", type=int, nargs="+", default=[1, 4])
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=1704)
    parser.add_argument("--json-out", type=Path, required=True)
    args = parser.parse_args()
    if min(args.genes) < 2 or min(args.cells) < 2 or min(args.bins) < 1 or min(args.threads) < 1:
        parser.error("genes/cells must be >=2 and bins/threads must be positive")
    if args.warmup < 0 or args.repeats < 1 or args.batch_size < 1:
        parser.error("invalid repetition or batch settings")
    module = _load_module()
    rows = []
    original_threads = torch.get_num_threads()
    try:
        for genes, cells, bins, threads in itertools.product(args.genes, args.cells, args.bins, args.threads):
            rng = np.random.default_rng(args.seed)
            x = torch.from_numpy(rng.integers(0, bins, size=(genes, cells, 1), dtype=np.int32))
            sizes = torch.full((genes,), bins, dtype=torch.int32)
            pairs = torch.tensor([(i, j) for i in range(genes) for j in range(genes) if i != j])
            torch.set_num_threads(threads)
            native = lambda: module.compute(x, pairs, sizes, 1).numpy()
            retained = lambda: compute_te_scatter_add(x, pairs, bins, tau=1, batch_size=args.batch_size)
            first, second = native(), retained()
            np.testing.assert_allclose(first, second, rtol=1e-5, atol=8e-7)
            row = {"genes": genes, "cells": cells, "bins": bins, "threads": threads,
                   "pairs": len(pairs), "max_abs_difference": float(np.max(np.abs(first - second)))}
            for name, calculate in (("cpp", native), ("pytorch", retained)):
                for _ in range(args.warmup):
                    calculate()
                durations = []
                for _ in range(args.repeats):
                    started = time.perf_counter()
                    calculate()
                    durations.append(time.perf_counter() - started)
                row[name + "_seconds"] = durations
                row[name + "_median_seconds"] = statistics.median(durations)
            row["speedup"] = row["pytorch_median_seconds"] / row["cpp_median_seconds"]
            rows.append(row)
            print(json.dumps(row), flush=True)
    finally:
        torch.set_num_threads(original_threads)
    report = {"scope": "TE kernel only, synthetic bins, CPU, explicit-pair inputs",
              "platform": platform.platform(), "torch": torch.__version__,
              "warmup": args.warmup, "repeats": args.repeats, "seed": args.seed,
              "batch_size": args.batch_size, "results": rows}
    args.json_out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()

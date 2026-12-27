"""Compare automatic and CPU binary POINT on mESC, including all requested selection steps."""
import argparse
import csv
import sys
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

import tenex as tx
from benchmark_apple_point import history
from benchmark_metal import read_verified


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--sizes", nargs="+", type=int, default=[256, 1024, 2048, 3281])
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--tau", type=int, default=1)
    parser.add_argument("--surrogates", type=int, default=100)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    x = np.asarray(read_verified("mesc", args.data_root).values)
    out = csv.writer(sys.stdout)
    out.writerow(["variables", "device", "median_ms", "metal_targets", "coreml_targets", "steps", "edges"])
    estimator = tx.POINT(binarization="detection", n_surrogates=args.surrogates,
                         max_steps=args.max_steps, tau=args.tau)
    for n in args.sizes:
        if not 2 <= n <= len(x):
            parser.error("invalid subset size")
        data = np.ascontiguousarray(x[:n])
        reference = None
        for device in ("auto", "cpu"):
            warm = estimator(data, device=device)
            if reference is None:
                reference = history(warm)
            if history(warm) != reference:
                raise ValueError(f"{n} variables, warmup mismatch on {device}")
            times = []
            for _ in range(3):
                start = perf_counter()
                result = estimator(data, device=device)
                times.append(1000 * (perf_counter() - start))
                if history(result) != reference:
                    raise ValueError(f"{n} variables, result mismatch on {device}")
            scan = warm.plan.get("first_scan", {})
            out.writerow([n, device, round(median(times), 3), scan.get("metal_targets", 0),
                          scan.get("coreml_targets", 0), len(warm.selection_log),
                          sum(map(len, warm.selected_sources.values()))])
            sys.stdout.flush()


if __name__ == "__main__":
    main()

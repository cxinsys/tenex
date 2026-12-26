"""Time POINT on verified mESC subsets and compare the complete selection history across builds."""
import argparse
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

import tenex as tx
from benchmark_metal import read_verified


def workloads(x):
    yield "mesc128", x[:128], {}
    yield "mesc512", x[:512], {}
    yield "maxstat", x[:48], dict(test="max_statistic")
    yield "gaussian", x[:128], dict(density="gaussian")
    yield "conditions", x[:48], dict(conditions=x[50:56])
    yield "binary", (x[:128] > 0).astype("f"), {}
    rng = np.random.default_rng(42)
    chain = np.stack([np.roll(a, i) for a in rng.normal(size=(12, 1000)) for i in range(4)])
    yield "chain", chain, dict(rng="shared")


def history(result):
    return repr((result.selection_log, result.target_p_values, result.selected_sources))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--threads", type=int, default=8)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--record", type=Path, help="New directory for baseline histories")
    mode.add_argument("--compare", type=Path, help="Directory containing baseline histories")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    x = np.asarray(read_verified("mesc", args.data_root).values)
    if args.record:
        args.record.mkdir(parents=True, exist_ok=False)
    print("workload,median_ms,steps")
    for name, data, opts in workloads(x):
        est = tx.POINT(n_surrogates=39, max_steps=3, **opts)
        ref = history(est(np.ascontiguousarray(data)))
        path = (args.record or args.compare) / f"{name}.txt"
        if args.record:
            path.write_text(ref)
        elif path.read_text() != ref:
            raise ValueError(f"{name} differs from baseline")
        times = []
        for _ in range(5):
            start = perf_counter()
            result = est(np.ascontiguousarray(data))
            times.append((perf_counter() - start) * 1000)
            if history(result) != ref:
                raise ValueError(f"{name} differs from warmup")
        print(f"{name},{median(times):.3f},{len(result.selection_log)}", flush=True)


if __name__ == "__main__":
    main()

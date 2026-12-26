"""Compare one-call execution on Apple Silicon with the public CPU pipeline."""
import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
import tenex as tx
from tenex.apple import _benchmark_network
from benchmark_apple_routes import compare
from benchmark_metal import read_verified


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--data-root", type=Path, default=Path(__file__).resolve().parents[1] / "data")
    parser.add_argument("--dataset", default="mesc", choices=["mesc", "skin"])
    parser.add_argument("--mode", nargs="+", choices=["binary", "histogram", "gaussian"],
                        default=["binary", "histogram", "gaussian"])
    args = parser.parse_args()
    if args.threads < 1 or args.repeats < 1:
        parser.error("use positive thread and repetition counts")
    torch.set_num_threads(args.threads)
    data = read_verified(args.dataset, args.data_root)
    for mode in args.mode:
        gaussian = mode == "gaussian"
        estimator = tx.GaussianTE() if gaussian else tx.HistogramTE(
            backend="torch", coarsening=False, binarization="detection" if mode == "binary" else None)
        reference = (estimator | tx.FDR(use_p_values=gaussian))(data, device="cpu", keep_scores=True)
        routes = ["cpu", "metal"]
        if not gaussian:
            routes.append("metal_exact")
        if mode == "binary":
            routes.extend(["coreml", "cpu_coreml", "hybrid", "triple"])
        runs = {route: [] for route in routes}
        for trial in range(args.repeats + 1):
            for route in routes:
                start = perf_counter()
                net = _benchmark_network(data, mode=mode, route=route)
                elapsed = perf_counter() - start
                check = compare(reference, net, route == "metal" and not gaussian)
                if trial:
                    runs[route].append(elapsed)
                print(json.dumps(dict(mode=mode, route=route, trial=trial, total_s=elapsed, **check)), flush=True)
                del net
            routes = routes[1:] + routes[:1]
        print(json.dumps(dict(dataset=args.dataset, variables=data.n_vars, samples=data.n_samples,
                              threads=args.threads, repeats=args.repeats, mode=mode,
                              median_s={k: median(v) for k, v in runs.items()})), flush=True)


if __name__ == "__main__":
    main()

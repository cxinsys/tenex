"""Compare public TENEX calls on Apple Silicon and verify outputs against CPU."""
import argparse
import csv
import hashlib
from pathlib import Path
import random
from statistics import median
from time import perf_counter_ns

import numpy as np
import torch
import tenex as tx


def cases(prepared):
    if prepared:
        for name in ("zebrafish", "cengen"):
            folder = prepared / name
            x = np.load(folder / f"{name}_expression.npy", mmap_mode="r")
            times = np.loadtxt(folder / "pseudotime.txt", dtype="f")
            if x.ndim != 2 or times.shape != (x.shape[1],) or not np.isfinite(times).all():
                raise ValueError(f"{name} requires one finite pseudotime per expression column")
            if x.shape[0] < 1024 or x.shape[1] < 4096:
                raise ValueError(f"{name} needs at least 1024 variables and 4096 observations")
            order = np.argsort(times, kind="stable")
            for mode, n, t in [("gaussian", 256, 1024), ("binary", 1024, 4096)]:
                rows = np.random.default_rng(17).choice(len(x), n, replace=False)
                yield name, mode, np.ascontiguousarray(x[np.ix_(rows, order[:t])]), 1
        return
    for n, t, h in [(128, 512, 1), (256, 1024, 1), (256, 1024, 3), (512, 2048, 1)]:
        yield "normal", "gaussian", np.random.default_rng(17).normal(size=(n, t)), h
    for n, t in [(256, 1024), (1024, 4096)]:
        x = np.random.default_rng(17).poisson(0.3, (n, t)).astype("float32")
        yield "poisson", "binary", x, 1
    yield "poisson", "multi", np.random.default_rng(404).poisson(5, (36, 1026, 24)), 1
    yield "poisson", "point", np.random.default_rng(17).poisson(0.3, (257, 513)).astype("float32"), 1


def make_call(mode, x, history, route):
    device = route.split("+") if "+" in route else route
    if mode == "multi":
        est = tx.MultivariateGaussianTE(p_values=True, output_dtype="float64", batch_cells=36)
        return lambda: est(x, sources=list(range(16)), device=device)
    if mode == "gaussian":
        est = tx.GaussianTE(history=history, output_dtype="float64")
    elif mode == "binary":
        kernel = "MTL-HTE-EX" if route == "metal" else None
        est = tx.HistogramTE(binarization="detection", backend="torch", coarsening=False, kernel=kernel)
    else:
        est = tx.POINT(tau=1, binarization="detection", n_surrogates=21, max_steps=1, seed=42)
    return lambda: est(x, device=device)


def verify(mode, result, reference):
    if mode == "point":
        for field in ("selected_sources", "selection_log", "target_p_values"):
            if getattr(result, field) != getattr(reference, field):
                raise AssertionError(field)
        return
    keys = ("matrix",) if mode == "binary" else ("matrix", "partial_correlation", "p_values")
    for field in keys:
        x, y = getattr(result, field), getattr(reference, field)
        if (x.dtype != y.dtype or x.shape != y.shape or
                not torch.equal(x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8))):
            raise AssertionError(field)


def measure(writer, case, repeats, rng):
    name, mode, x, history = case
    shape = "x".join(map(str, x.shape))
    digest = hashlib.sha256(x.tobytes()).hexdigest()
    routes = ["auto", "cpu", "cpu+metal", "cpu+coreml", "metal+coreml", "cpu+metal+coreml"]
    if mode in ("binary", "gaussian"):
        routes.append("metal")
    configs = [(r, "all") for r in routes] + [("cpu", "auto"), ("cpu", 4)]
    calls = {key: make_call(mode, x, history, key[0]) for key in configs}
    samples = {key: [] for key in configs}
    threads = {}
    kernels = {}
    tx.set_cpu_threads("all")
    reference = calls["cpu", "all"]()
    for trial in range(repeats + 1):
        rng.shuffle(configs)
        for key in configs:
            threads[key] = tx.set_cpu_threads(key[1])
            start = perf_counter_ns()
            result = calls[key]()
            elapsed = (perf_counter_ns() - start) / 1e6
            kernels[key] = result.kernel if mode != "point" else ""
            try:
                verify(mode, result, reference)
            except AssertionError as exc:
                raise AssertionError((name, mode, shape, history, key, trial, str(exc))) from exc
            del result
            if trial:
                samples[key].append(elapsed)
    for key, times in samples.items():
        writer.writerow([name, "TNX-HTE-NC" if mode == "binary" else mode, kernels[key],
                         shape, history, *key, threads[key], round(median(times), 3),
                         digest, *(round(v, 3) for v in times)])
    print(name, mode, shape, history, "verified", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--wide", action="store_true", help="Exercise automatic CPU and Core ML target sharing")
    inputs.add_argument("--prepared", type=Path, help="Local prepared zebrafish and cengen directories")
    parser.add_argument("--repeats", type=int, default=9)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    rng = random.Random(17)
    with args.output.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["input", "estimator", "kernel", "shape", "history", "device", "threads", "workers",
                         "median_ms", "input_sha256", *(f"ms_{i+1}" for i in range(args.repeats))])
        if args.wide:
            x = np.random.default_rng(17).poisson(0.3, (1536, 512)).astype("float32")
            measure(writer, ("poisson", "binary", x, 1), args.repeats, rng)
            return
        for case in cases(args.prepared):
            measure(writer, case, args.repeats, rng)
            f.flush()


if __name__ == "__main__":
    main()

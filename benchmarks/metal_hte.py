"""Compare native and staged pairwise HTE on one Apple GPU with the same host input."""

import argparse
import json
import platform
from statistics import median
from time import perf_counter

import numpy as np
import torch

import tenex as tnx


def measure(data, binary, repeats):
    estimates = {name: tnx.HistogramTE(backend=name, coarsening=False, binarization=binary)
                 for name in ("native", "torch")}

    def run(name):
        torch.mps.synchronize()
        start = perf_counter()
        result = estimates[name](data, device="mps")
        torch.mps.synchronize()
        elapsed = perf_counter() - start
        if result.backend != name or result.device.type != "mps":
            raise RuntimeError("Unexpected backend or device")
        return elapsed, result

    # Warm both implementations. Exclude the validation copies from the timings.
    _, native = run("native")
    _, staged = run("torch")
    torch.testing.assert_close(native.bins, staged.bins, rtol=0, atol=0, check_dtype=False)
    torch.testing.assert_close(native.n_per_var, staged.n_per_var, rtol=0, atol=0, check_dtype=False)
    left, right = native.matrix.cpu(), staged.matrix.cpu()
    torch.testing.assert_close(left, right, rtol=1e-6, atol=1e-7)
    error = float((left - right).abs().max())
    del native, staged, left, right

    elapsed = {name: [] for name in estimates}
    for iteration in range(repeats):
        for name in (reversed(estimates) if iteration % 2 else estimates):
            duration, result = run(name)
            elapsed[name].append(duration)
            del result
    medians = {name: median(values) for name, values in elapsed.items()}
    return dict(method=binary or "FSBW-L", max_abs_error=error, seconds=elapsed,
                median_seconds=medians, speedup=medians["torch"] / medians["native"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--genes", type=int, default=256)
    parser.add_argument("--cells", type=int, default=8192)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.genes, args.cells) < 2 or args.repeats < 1:
        parser.error("Need at least two genes, two cells and one repeat")
    if not torch.backends.mps.is_available():
        parser.error("An available Apple GPU is required")
    rng = np.random.default_rng(args.seed)
    x = rng.standard_normal((args.genes, args.cells), dtype=np.float32)
    np.maximum(x, 0, out=x)
    x[1, 1:] = x[0, :-1]
    data = tnx.ExpressionData(x, variable_names=[f"g{i}" for i in range(args.genes)])
    info = dict(**vars(args), macos=platform.mac_ver()[0], chip=platform.processor(),
                torch=torch.__version__, tenex=tnx.__version__, threads=torch.get_num_threads())
    print(json.dumps(info), flush=True)
    for binary in (None, "detection"):
        print(json.dumps(measure(data, binary, args.repeats)), flush=True)


if __name__ == "__main__":
    main()

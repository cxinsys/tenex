# Compare Apple devices

Start with the same input, estimator and lag for every run. The fastest
choice depends on the number of pairs, series length, sparsity and the
amount of work left on the CPU.

See [Apple Silicon benchmarks](apple-benchmarks.md) for measured device comparisons,
thread counts and runnable examples.

## Select an execution path

| Argument | What it requests |
| --- | --- |
| Omit `device` or use `"auto"` | Let TENEX choose a supported path for the estimator. |
| `"cpu"` | Run on the host with the current [thread budget](cpu-threads.md). |
| `"metal"` | Use supported GPU kernels and return host scores. |
| `["cpu", "metal"]` | Share eligible work between CPU and GPU. |
| `["cpu", "coreml"]` | Share work between native CPU code and Core ML. |
| `["metal", "coreml"]` | Use GPU and Core ML with host preparation and reduction. |
| `["cpu", "metal", "coreml"]` | Assign work to all three backends. |
| `"mps"` | Keep pairwise histogram scores on the GPU for PyTorch tensor workflows. See [MPS limitations](compute.md#apple-gpu-scoring). |

The benchmark tables abbreviate Metal as **MTL**. For example, CPU + MTL
corresponds to `device=["cpu", "metal"]`. See the [Metal kernel labels](kernels.md#apple-metal).

Use distinct names. List order does not set priority. Core ML requires
macOS 15 or newer and an available Neural Engine for these groups.
Core ML decides which operations run on the CPU or Neural Engine.
Selecting a group does not guarantee simultaneous execution.

For binary histogram groups and the first binary POINT scan, use one
series, all sources, no extra conditions and at least one target per backend.
For histogram scoring, omit the kernel override. A group does not change
the binning. Gaussian estimators also accept groups for supported products
without converting continuous input to binary states.

## Benchmark TNX-HTE-NC with detection

The example times calls that return a host matrix. It warms each route
once and checks every result against CPU before comparing median times.
Add the three Core ML groups from the table on a compatible Mac.

```python
from statistics import median
from time import perf_counter

import numpy as np
import torch
import tenex as tx

x = np.random.default_rng(17).poisson(0.3, (256, 1024)).astype("float32")
est = tx.HistogramTE(binarization="detection", backend="torch", coarsening=False)
reference = est(x, device="cpu").matrix
routes = ["cpu", "auto", ["cpu", "metal"]]
for route in routes:
    warm = est(x, device=route)
    print(route, warm.kernel, warm.backend_reason)
    elapsed = []
    for _ in range(5):
        start = perf_counter()
        scores = est(x, device=route)
        elapsed.append(perf_counter() - start)
        assert torch.equal(scores.matrix, reference)
    print(route, round(1000 * median(elapsed), 2), "ms")
```

This equality check targets the binary counting paths above. Fast standalone
Metal histogram kernels can round differently. For cutoff-sensitive
comparisons, see [Metal scoring and calibration](compute.md#metal-histogram-memory-and-calibration).
For POINT, inspect `result.plan.get("first_scan")` to see the assigned
targets. Time the full pipeline separately if edge selection dominates.

## Try continuous data

```python
import numpy as np
import tenex as tx

rng = np.random.default_rng(19)
devices = ["cpu", "metal"]
series = rng.normal(size=(32, 512))
pairwise = tx.GaussianTE()(series, device=devices)
print(pairwise.matrix.shape)

# Finite, nonnegative counts with axes (cells, time, genes).
repeated = rng.poisson(3, size=(24, 16, 12)).astype("float64")
conditional = tx.MultivariateGaussianTE()(
    repeated, sources=[1, 4, 6], device=devices
)
print(conditional.matrix.shape)
```

The pairwise matrix has 32 sources and 32 targets. The conditional matrix
has three requested sources and 12 targets.

## Account for memory and synchronization

Apple unified memory lets the CPU and GPU access shared allocations.
Eligible binary kernels pack past and future states into buffers that Metal
can read directly. Packing, changing dtype, making arrays contiguous and
assembling the final matrix can still allocate or copy data.

A dense float32 matrix of 10,000 × 10,000 scores alone takes about 381 MiB.
Include input arrays, temporary buffers and retained statistics in the memory
budget. When timing GPU-resident MPS tensors, synchronize with
`torch.mps.synchronize()` before starting and stopping the timer.

For large grouped Gaussian products, workers can claim additional rows or
batches of cells as they finish. Small products can use a fixed split.
For sparse inputs, Core ML can identify pairs with overlapping nonzero
samples while Metal evaluates a previous batch. The host may process
other rows. This scheduling happens within a call. The result is ready
when the estimator returns.

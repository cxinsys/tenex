# Apple Silicon benchmarks and recommendations

Start with `device="auto"` and the estimator that fits your data. On the
M1 Pro tested here, explicitly requesting more devices often increased the
time to a result. Compare complete calls on a representative input before
choosing a device group.

| Workload | First choice | When to compare another setting |
| --- | --- | --- |
| Pairwise Gaussian | `device="auto"` | Try eight threads when sharing this Mac. |
| TNX-HTE-NC (detection) | `device="auto"` | Test `["cpu", "metal"]` for many variables and a short series. |
| Multivariate Gaussian | `device="auto"` or `"cpu"` | Retest groups when changing the number of sources or cells per batch. |
| POINT (detection) | `device="auto"` | Compare `["cpu", "metal"]` if the first scan dominates. |

## Recommended settings

### Continuous time series

For pairwise Gaussian TE, leave the device on automatic selection. TENEX
uses the CPU on this Mac. The eight-thread setting was close to ten threads
on the normal inputs below, including both history lengths.

```python
import numpy as np
import tenex as tx

tx.set_cpu_threads("auto")
x = np.random.default_rng(17).normal(size=(256, 1024))
scores = tx.GaussianTE(history=3, output_dtype="float64")(x, device="auto")
print(scores.matrix.shape)
```

The two automatic settings are independent. [CPU thread control](cpu-threads.md)
sets the host budget once. Device selection chooses a path for each call.
Use `tx.set_cpu_threads("all")` for a dedicated run, or try
`tx.set_cpu_threads(4)` while sharing the Mac with other work. macOS chooses
where to schedule the threads.

### TNX-HTE-NC with detection

The TNX-HTE-NC rows use `HistogramTE` with `coarsening=False`.
Detection converts counts to absence or presence. The [kernel](kernels.md)
depends on the device column. **MTL** stands for Metal in the tables.
Use `"metal"` in Python. The CSV files retain the full device and kernel names.

| Device column | `scores.kernel` | Execution in this comparison |
| --- | --- | --- |
| Auto | `CPU-Kernel` | Packed CPU counts, with Core ML on the 1,536-variable input |
| CPU | `CPU-Kernel` | Standard CPU counting through the Torch backend |
| MTL | `MTL-HTE-EX` | Exact comparison with CPU |
| Device groups | `CPU-Kernel` | Targets split among the requested backends |

For groups, check `scores.backend_reason` for the actual target counts.
The kernel label alone does not identify which devices processed targets.
The standalone MTL column for TNX-HTE-NC measures MTL-HTE-EX. It excludes
[MTL-HTE-B2 and MTL-HTE](kernels.md#apple-metal). `GEMM-B2` is a CUDA kernel.

```python
import numpy as np
import tenex as tx

tx.set_cpu_threads("all")
x = np.random.default_rng(17).poisson(0.3, (256, 1024)).astype("float32")
est = tx.HistogramTE(binarization="detection", backend="torch", coarsening=False)
scores = est(x)
print(scores.kernel, scores.backend_reason)
```

On the 1,536 × 512 input, automatic selection used packed CPU counts
with Core ML. CPU + Metal took 65.87 ms against 71.16 ms for automatic
selection. On the 1,024 × 4,096 input, automatic selection used packed CPU
counts alone and finished faster. To test the group, change only the call
to `scores = est(x, device=["cpu", "metal"])`.

### Repeated measurements

For multivariate Gaussian TE, supply a count array with axes
(cells, time, genes). Keep the same candidate sources, cell batch size
and p-value settings when timing [device groups](apple-devices.md).

```python
import numpy as np
import tenex as tx

tx.set_cpu_threads("all")
x = np.random.default_rng(404).poisson(5, (36, 1026, 24))
est = tx.MultivariateGaussianTE(batch_cells=36, p_values=True, output_dtype="float64")
scores = est(x, sources=list(range(16)), device="auto")
print(scores.matrix.shape)
```

### POINT

POINT can distribute the first binary scan. Later conditional searches
and surrogate tests use the CPU. Compare the whole search with
`device="cpu"` and `device="auto"` at the settings you intend to use.
In this test CPU + Metal took 13.38 ms and automatic selection took
14.07 ms. The short test below limits the search to one step and 21 surrogates for
timing. Choose the search depth and surrogate count for your analysis
using the [POINT guide](inference.md#stepwise-conditional-te-point).

```python
import numpy as np
import tenex as tx

tx.set_cpu_threads("all")
x = np.random.default_rng(17).poisson(0.3, (257, 513)).astype("float32")
point = tx.POINT(tau=1, binarization="detection", n_surrogates=21, max_steps=1, seed=42)
result = point(x, device="auto")
print(result.plan.get("first_scan"))
```

## Measurements

Median wall time in milliseconds. Lower is faster. The device comparison uses
a budget of ten host threads. A dash marks a path outside this comparison.

### Synthetic inputs

| Input | Auto | CPU | MTL | CPU + MTL | CPU + Core ML | MTL + Core ML | All three |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Gaussian 128 × 512 | 22.68 | 22.73 | 32.47 | 26.63 | 25.74 | 26.83 | 27.24 |
| Gaussian 256 × 1024 | 58.04 | 58.05 | 94.12 | 68.82 | 65.08 | 75.18 | 70.26 |
| Gaussian 256 × 1024, history 3 | 71.15 | 71.13 | 134.47 | 98.46 | 85.63 | 101.87 | 88.77 |
| Gaussian 512 × 2048 | 206.57 | 206.77 | 452.14 | 290.39 | 251.42 | 298.84 | 273.74 |
| TNX-HTE-NC 256 × 1024 | 3.20 | 16.77 | 7.91 | 5.35 | 10.74 | 11.47 | 10.18 |
| TNX-HTE-NC 1024 × 4096 | 35.21 | 1,030.56 | 125.97 | 37.66 | 58.01 | 57.76 | 56.50 |
| TNX-HTE-NC 1536 × 512 | 71.16 | 307.59 | 141.99 | 65.87 | 70.04 | 71.27 | 67.90 |
| Multivariate 36 × 1026 × 24 | 16.84 | 16.22 | — | 29.73 | 32.94 | 29.25 | 28.78 |
| POINT 257 × 513 | 14.07 | 20.89 | — | 13.38 | 16.92 | 17.95 | 17.03 |

Gaussian inputs use standard normal samples with history 1 unless marked.
TNX-HTE-NC and POINT inputs use Poisson counts with mean 0.3. Multivariate
inputs use Poisson counts with mean 5 and the first 16 genes as sources.

### CPU thread budgets

These runs force `device="cpu"`. The automatic thread budget was eight.

| Input | 4 threads | 8 threads | 10 threads |
| --- | ---: | ---: | ---: |
| Gaussian 128 × 512 | 22.63 | 22.63 | 22.73 |
| Gaussian 256 × 1024 | 61.99 | 58.03 | 58.05 |
| Gaussian 256 × 1024, history 3 | 76.72 | 71.00 | 71.13 |
| Gaussian 512 × 2048 | 255.57 | 205.91 | 206.77 |
| Multivariate 36 × 1026 × 24 | 27.61 | 16.77 | 16.22 |
| POINT 257 × 513 | 32.63 | 19.24 | 20.89 |

### Ordered expression panels

These are locally reconstructed subsets of Zebrafish and CeNGEN. They
illustrate how the same device choices behave on expression data. The
full [atlas benchmarks](benchmarks.md) use different inputs. The local
panels have not been verified against the Zenodo manifests.

| Input | Auto | CPU | MTL | CPU + MTL | CPU + Core ML | MTL + Core ML | All three |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Zebrafish Gaussian 256 × 1024 | 49.15 | 48.98 | 86.02 | 61.81 | 58.62 | 68.61 | 56.46 |
| Zebrafish TNX-HTE-NC 1024 × 4096 | 24.72 | 114.44 | 155.24 | 26.45 | 47.40 | 48.97 | 47.75 |
| CeNGEN Gaussian 256 × 1024 | 42.18 | 42.08 | 70.14 | 54.75 | 56.60 | 62.59 | 54.50 |
| CeNGEN TNX-HTE-NC 1024 × 4096 | 12.51 | 32.22 | 154.37 | 13.94 | 36.87 | 35.47 | 36.46 |

Download the individual timings and input hashes for the
[synthetic suite](assets/apple-synthetic.csv), [wide TNX-HTE-NC input](assets/apple-wide.csv) and
the [expression panels](assets/apple-panels.csv).

## Reproduce the comparison

Install the [full Apple wheel](apple-silicon.md#installation) and run the
benchmark from outside the checkout. The complete sweep requires Metal,
macOS 15 or later and an available Neural Engine. Core ML controls placement
on the CPU and Neural Engine.

```bash
python /path/to/tenex/benchmarks/benchmark_apple_devices.py --output synthetic.csv
python /path/to/tenex/benchmarks/benchmark_apple_devices.py --wide --output wide.csv
```

For local expression data, run the same script with
`--prepared /path/to/prepared --output panels.csv`. Supply one directory
per dataset named `zebrafish` and `cengen`, each containing
`<name>_expression.npy` and `pseudotime.txt`. The script stably sorts
observations by pseudotime, takes the first columns and samples rows
without replacement using seed 17.

The benchmark used TENEX 0.2.1 from revision `33a25398` on an Apple M1 Pro with 10 CPU cores and 32 GiB of unified
memory. The run used macOS 26.6.2, arm64 Python 3.12.16, PyTorch 2.12.1
and NumPy 2.5.5. Repeated calls used the same in-memory input and lag 1.
Each configuration had one warm-up and nine timed calls in shuffled order.
Times include the public estimator call through return of the host result.
Input preparation, thread configuration, validation and downstream FDR
selection are outside the timer.

Every call was checked against the all-thread CPU reference. Histogram
scores were compared bit for bit. Gaussian comparisons also checked partial
correlations and p-values. POINT comparisons checked selected sources,
selection history and target p-values. The standalone Metal histogram test
used the exact histogram path, now named `kernel="MTL-HTE-EX"`. The CSV
files use the current names for the measured kernels. The results do not cover the fast Metal histogram
kernel or GPU-resident MPS output.

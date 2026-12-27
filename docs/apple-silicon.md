# Get started on Apple Silicon

TENEX selects a device automatically. You can also [set the CPU thread count](cpu-threads.md)
or [compare devices](apple-devices.md). See [benchmarks and recommended settings](apple-benchmarks.md)
for examples by estimator.

## Requirements

Use a Mac with Apple Silicon, a native arm64 Python environment and Xcode
with the [Metal toolchain](installation.md#apple-silicon-from-source). Check the architecture in the environment you plan to use.

```bash
python -c "import platform; print(platform.machine())"
```

Confirm that Python reports `arm64` before building. For device groups
that include Core ML, use macOS 15 or later with an available Neural Engine.

## Installation

From the repository root, build and install the full wheel for the active
Python and PyTorch versions.

```bash
python -m pip install torch==2.12.1 "setuptools>=77" wheel ninja "numpy>=1.26,<3" "scipy>=1.15,<2"
python tools/build_apple_wheel.py
python -m pip install --force-reinstall --no-deps dist/tnx-*.whl
```

The full and TE-only wheel builders enable Metal compilation by default.
Run `xcrun -sdk macosx metal --version` to check the toolchain. To omit offline
shader compilation and the embedded HTE library, set `TENEX_METAL=0`.

## Quick start

Run this example **outside the checkout** so Python loads the installed
native extensions.

```python
import numpy as np
import tenex as tx

rng = np.random.default_rng(7)
x = rng.poisson(0.4, size=(128, 512)).astype("float32")
estimator = tx.HistogramTE(binarization="detection")
result = (estimator | tx.FDR())(x, keep_scores=True)
print(result.scores.matrix.shape)
print(result.scores.backend_reason)
```

This example models detection in count data. Each row holds a variable and
each column an ordered observation. Expect a 128 × 128 score matrix, with
sources in rows and targets in columns. Choose detection only when the
distinction between absence and presence answers your question. For continuous
data, see [choosing an estimator](compute.md).

Check `backend_reason` to see which execution path TENEX selected.
Automatic selection can choose the CPU even when a GPU is available.

## Supported operations

| Operation | Apple Silicon execution |
| --- | --- |
| Pairwise histogram TE | Eligible binary inputs use packed CPU counts and can share targets with Core ML. Explicit Metal also supports multibin scoring. |
| Pairwise Gaussian TE | Automatic selection uses CPU. Metal or device groups can compute products. The host finishes the regression and significance tests. |
| Multivariate Gaussian TE | The native host implementation accepts repeated measurements. Device groups can share the product calculations. |
| Multivariate histogram TE | CPU or explicit Metal for 2–4 bins. Supply candidate sources. |
| POINT | The first eligible binary scan can use Metal and Core ML. The CPU handles conditional searches and surrogate tests. |
| Gaussian surrogate tests | The CPU generates shifts and evaluates the null distribution. Supported groups can compute observed and shuffled products. |
| Trajectory inference | CPU orders the cells. The histogram pipeline can then use the selected Apple devices. |

See [multivariate inputs](multivariate.md), [POINT eligibility](inference.md#stepwise-conditional-te-point)
and [Gaussian surrogate memory requirements](gaussian-surrogates.md#apple-silicon).

## Troubleshooting

- **A native module fails to load.** Check `tx.__file__`, the active interpreter
  and the installed PyTorch version. Rebuild with `python tools/build_apple_wheel.py --fresh`
  after changing toolchains and reinstall the resulting wheel.
- **A group is rejected.** Check the input layout, source selection and
  [device requirements](apple-devices.md). A forced group must be supported
  by the requested operation.
- **The Mac is busy during inference.** Set a smaller [thread budget](cpu-threads.md)
  before starting the pipeline. Accelerator routes still need CPU time.

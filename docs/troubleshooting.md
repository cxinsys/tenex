# Troubleshooting

Start in the environment where the problem occurs. Print the interpreter,
package versions, and build details before changing anything.

```python
import sys
from importlib.metadata import version

print(sys.executable)
print("tnx", version("tnx"))

import torch
import tenex as tnx

print("PyTorch", torch.__version__, "CUDA build", torch.version.cuda)
print("GPU available", torch.cuda.is_available())
print("TENEX loaded from", tnx.__file__)
```

## Installation and imports

Use the error message and the diagnostic output to pick a check.

| Symptom | Check | What to do |
| --- | --- | --- |
| No matching distribution | Python version, OS, architecture, and versioned index | Choose the matching [wheel](installation.md#pre-built-wheels). Intel Macs need Python 3.10–3.12. |
| `ModuleNotFoundError` for `tenex` | Compare `python -m pip show tnx` with `sys.executable` | Install `tnx` in that environment. Restart the notebook kernel. |
| A compiled module cannot load | Compare the PyTorch and CUDA versions with the TENEX wheel tag | Install a matching pair in a fresh environment. Run the [verification calculation](installation.md#verify-the-installation). |
| Import succeeds, calculation fails in a checkout | Inspect `tnx.__file__` | Run outside the source tree to use the installed wheel, or build the checkout first. |
| `storage` or `reference` is unexpected | Check whether you installed a published wheel | Omit the argument or [build the development branch](installation.md#development-features). |

## CUDA and memory

When `torch.version.cuda` is `None`, the PyTorch installation targets CPUs.
When a CUDA build cannot see the GPU, check the driver and the devices
visible to the process. Check `CUDA_VISIBLE_DEVICES` if the expected GPU
is missing. A requested CUDA run stops on failure. To use a
CPU for a supported operation, specify `device="cpu"` before starting.

A dense float32 matrix for 20,000 variables takes about 1.49 GiB
(20,000 × 20,000 × 4 bytes), before temporary arrays and other outputs.
Limit sources to candidate regulators and avoid exporting large matrices
unless you need them. A GPU can have enough memory while a host allocation
still fails. See [memory planning](gaussian-performance.md#host-memory-planning) and the development option
for [disk storage](pipeline.md#disk-backed-gaussian-scores-and-fdr).

## Unexpected results

Check the input and the selection rule before tuning performance.

- **The direction looks reversed.** For ordered arrays, verify that rows
  are variables. For a pairwise matrix, read `[source, target]`. Check the
  [file layouts](inputs.md) before transposing.
- **Some sources disappear.** `load_scrna` filters the TF list against the
  gene names. Match identifiers and capitalization. An empty intersection
  raises an error.
- **No edges survive.** Confirm that your branch has enough observations,
  inspect the scores, then compare the edge counts before and after DPI.
  A fixed `top_k` can help inspect a ranking. It gives no significance test.
- **Two GPUs give different edges.** Check the input order, lag, and
  `scores.bin_max`. The default histogram estimator may merge bins on
  one device. Compare with `coarsening=False` or a [fixed bin limit](kernels.md#bin-coarsening).

If the issue persists, include the diagnostic output, the array shapes,
a small synthetic example, and the error message in a
[GitHub issue](https://github.com/cxinsys/tenex/issues).

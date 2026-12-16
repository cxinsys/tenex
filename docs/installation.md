# Installation

These instructions target the 0.2.1 API. Check [Releases](https://github.com/cxinsys/tenex/releases)
for a wheel that matches your platform and Python version. If none is available,
[build the checkout from source](#build-from-source-and-troubleshooting).
The 0.1.0 package has a different API.

## Requirements

| Requirement | Version |
|-------------|---------|
| Python | >= 3.10 |
| PyTorch | Matching the major/minor version of the selected wheel |
| NVIDIA driver | CUDA builds only, compatible with the selected CUDA wheel |
| OS | Linux x86_64 and Windows x86_64 (GPU & CPU wheels), macOS arm64/x86_64 (CPU wheels) |

## Pre-built wheels (recommended)

PyTorch is required at runtime but is intentionally not a hard dependency for
CUDA wheels, so that you control which CUDA build is installed. Install it
first, then install TENEX with PyPI kept as the primary index (so NumPy, SciPy,
and the other runtime dependencies resolve normally) and the TENEX wheel index
added as an extra source.

```bash
# CUDA 13.2 (cu132), Linux or Windows
# Step 1: install PyTorch (Python 3.11–3.13; on Python 3.10 use torch==2.12.1)
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cu132
# Step 2: install TENEX from the matching CUDA sub-index
# For Python 3.10 use tnx==0.2.1+pt212cu132 with torch==2.12.1
pip install "tnx==0.2.1+pt215cu132" --extra-index-url https://cxinsys.github.io/tenex/whl/v0.2.1/cu132/

# CUDA 12.8 (cu128), Linux or Windows, for drivers older than CUDA 13
# Step 1: install PyTorch (Python 3.10–3.13)
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
# Step 2: install TENEX from the matching CUDA sub-index
pip install "tnx==0.2.1+pt211cu128" --extra-index-url https://cxinsys.github.io/tenex/whl/v0.2.1/cu128/
```

Use the same CUDA line in both URLs. The release workflow targets
Linux x86_64 and Windows x86_64, for the CUDA lines `cu132` and `cu128`, each
for Python 3.10–3.13:

| Platform | CUDA line | PyTorch | Python |
|----------|-----------|---------|--------|
| Linux x86_64, Windows x86_64 | `cu132` | 2.15.0 | 3.11–3.13 |
| Linux x86_64, Windows x86_64 | `cu132` | 2.12.1 | 3.10 |
| Linux x86_64, Windows x86_64 | `cu128` | 2.11.0 | 3.10–3.13 |

CPU AOT wheels (Linux x86_64, Windows x86_64, macOS arm64, macOS x86_64) contain
optimized C++ TE and CPU pseudotime kernels without requiring any system
BLAS/LAPACK library. There is no universal `py3-none-any` wheel. On a platform
without a CPU wheel, follow the CPU source build instructions below.

## How the wheels are distributed

GitHub Actions attaches the CPU and CUDA wheels to the
[GitHub Release](https://github.com/cxinsys/tenex/releases/tag/v0.2.1).
The versioned indexes on GitHub Pages link directly to these files.
Choose `cpu`, `cu128` or `cu132` to match your PyTorch build.
Publishing a CPU wheel and source archive to PyPI requires separate approval.

For CPU use, first install the [matching PyTorch build](https://github.com/cxinsys/tenex/blob/main/INSTALL.md#4-cpu-only-no-gpu).
Use PyTorch 2.12.1 on Linux, Windows and Apple silicon. Intel Macs require
PyTorch 2.2.2 and NumPy 1.x. Then run

```bash
pip install "tnx==0.2.1" --only-binary=tnx --extra-index-url https://cxinsys.github.io/tenex/whl/v0.2.1/cpu/
```

## Verify the installation

```python
import tenex as tnx

print(tnx.__version__)  # 0.2.1
print([k.name for k in tnx.kernels.registered_kernels()])
# ['GEMM-B2', 'Full-SMEM', 'Adaptive-SMEM', 'CPU-Kernel', 'Scatter-Add']
```

## Build from source and troubleshooting

For source builds, explicit development JIT, CPU-only mode, the full wheel matrix,
and troubleshooting, see
[`INSTALL.md`](https://github.com/cxinsys/tenex/blob/main/INSTALL.md) in the
repository.

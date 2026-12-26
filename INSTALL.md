# Installing TENEX

For the [GPU quick start](README.md#quick-start), [build this branch with CUDA](#2-build-from-source).
The TestPyPI candidate includes native CPU wheels and a source archive.
Use a fresh environment. For example, on Linux x86_64 with Python 3.13, run

```bash
python -m pip install torch==2.12.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install "numpy>=1.26,<3" "scipy>=1.15,<2"
python -m pip install --no-deps --only-binary=:all: --index-url https://test.pypi.org/simple/ tnx==0.2.1rc1
python -c "import tenex; print(tenex.__version__)"
```

The [release notes](CHANGELOG.md#021rc1) describe the changes in this candidate.
The pre-built GitHub wheels below belong to the previous release.

**Commercial use.** The original code in this checkout uses the
[Apache license](LICENSE). The published wheels in these examples retain
their [earlier non-commercial license](https://github.com/cxinsys/tenex/blob/v0.2.1/LICENSE).
See [Licensing](docs/licensing.md).

TENEX builds separate CPU and CUDA wheels. Both include AOT-compiled C++ TE
and CPU pseudotime operators. CUDA wheels additionally include GPU kernels.
If a matching wheel is unavailable, build from source explicitly. Missing or
incompatible AOT modules raise an error and never trigger an automatic JIT build.

Check [Releases](https://github.com/cxinsys/tenex/releases)
for a matching wheel. If it is unavailable, use the [CUDA source build](#2-build-from-source)
or the [CPU build](#4-cpu-only-no-gpu) from this checkout.

Each published version has its own index under `whl/vX.Y.Z/<line>/`.
Use the full package version and matching PyTorch build in the commands below.
Unversioned URLs point to a legacy release. New paths become available
after the corresponding release and index deployment.

## Requirements

| Requirement | Version |
|-------------|---------|
| Python | 3.10–3.13 for published wheels, 3.10–3.12 on Intel macOS |
| PyTorch | The major/minor version used to build the selected wheel |
| NVIDIA driver | CUDA builds only, compatible with the selected CUDA wheel |
| CUDA toolkit | Build machines only, not required for AOT wheel users |
| OS | Linux x86_64 and Windows x86_64 (GPU and CPU wheels), macOS arm64 and macOS x86_64 (CPU wheels) |
| OpenMP runtime | Linux only: the system `libgomp.so.1` (GCC runtime library, not bundled with the wheels) |

---

## 1. Pre-built Wheels (Recommended)

Pre-built wheels ship with AOT-compiled CUDA extensions, so no computation
needs a compiler toolchain on the user machine.

### Install

Install PyTorch separately as a Python package. Select its CUDA-matched wheel first
when installing a GPU build. TENEX is then installed with PyPI kept as the
primary index (so NumPy, SciPy, and the other runtime dependencies resolve
normally) and the TENEX wheel index added as an extra source.

```bash
# CUDA 13.2 (cu132), Linux or Windows
# Step 1: Install PyTorch (Python 3.11–3.13; on Python 3.10 use torch==2.12.1)
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cu132
# Step 2: Install TENEX from the matching CUDA sub-index
# For Python 3.10 use tnx==0.2.1+pt212cu132 with torch==2.12.1
pip install "tnx==0.2.1+pt215cu132" --extra-index-url https://cxinsys.github.io/tenex/whl/v0.2.1/cu132/

# CUDA 12.8 (cu128), Linux or Windows, for drivers older than CUDA 13
# Step 1: Install PyTorch (Python 3.10–3.13)
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
# Step 2: Install TENEX from the matching CUDA sub-index
pip install "tnx==0.2.1+pt211cu128" --extra-index-url https://cxinsys.github.io/tenex/whl/v0.2.1/cu128/
```

Use the same CUDA line in both URLs. The release workflow targets
Linux x86_64 and Windows x86_64, for the CUDA lines `cu132` and `cu128`. The sub-index
URL keeps each CUDA line separate so pip picks the wheel that matches your
PyTorch. The matrix below gives the PyTorch version of each CUDA line and
Python version. Step 2 installs:

- **TENEX** (with pre-compiled extension modules, `.so` on Linux and `.pyd` on Windows)
- **NumPy**, **SciPy**, and the other runtime dependencies from PyPI

### Numerical libraries without system installation

TENEX requires no separate system installation of BLAS or LAPACK. Native
CPU kernels reproduce the operation order of the reference libraries
identified in the documentation of each method. Some operations, including
the default network deconvolution solve, use the numerical libraries supplied
with PyTorch. Those results can depend on the platform and thread count.

GPU linear algebra uses cuBLAS/cuSOLVER/cuSPARSE supplied with the matching
NVIDIA Python-package dependencies of the CUDA PyTorch build. The NVIDIA
kernel driver and the base OS/Python ABI remain platform prerequisites.
Selecting CUDA does not permit a CPU numerical fallback.

### Dependencies in the current source tree

TENEX uses NumPy, SciPy and a matching PyTorch build. CPU wheels declare
the PyTorch version range once. For CUDA wheels, install the matching
PyTorch build first as shown above.

| Optional extra | Purpose |
| --- | --- |
| `cupy` | CuPy interoperability on CUDA builds. The package matches the CUDA major version of PyTorch. |
| `pseudotime-reference` | Inspect NumPy and SciPy BLAS settings with `threadpoolctl` for reference comparisons. |
| `dev` | Run tests with pytest, scikit-learn and pandas. |

Native pseudotime inference and k-means binning need no extras.

### Available wheel matrix

| Platform | CUDA line | PyTorch | Python | Sub-index |
|----------|-----------|---------|--------|-----------|
| Linux x86_64 | `cu132` | 2.15.0 | 3.11–3.13 | `.../whl/v0.2.1/cu132/` |
| Linux x86_64 | `cu132` | 2.12.1 | 3.10 | `.../whl/v0.2.1/cu132/` |
| Linux x86_64 | `cu128` | 2.11.0 | 3.10–3.13 | `.../whl/v0.2.1/cu128/` |
| Windows x86_64 | `cu132` | 2.15.0 | 3.11–3.13 | `.../whl/v0.2.1/cu132/` |
| Windows x86_64 | `cu132` | 2.12.1 | 3.10 | `.../whl/v0.2.1/cu132/` |
| Windows x86_64 | `cu128` | 2.11.0 | 3.10–3.13 | `.../whl/v0.2.1/cu128/` |

PyTorch 2.15.0 has no wheel for Python 3.10, so the `cu132` line uses PyTorch
2.12.1 there. CUDA builds need PyTorch 2.11 or later. The `cu132` wheels contain
cubins for compute capabilities 7.5, 8.0, 8.6, 8.9, 9.0, 10.0 and 12.0, and the
`cu128` wheels also for 7.0.

> Install the PyTorch version listed for your CUDA line, then install TENEX from
> the matching sub-index. CPU TE and pseudotime also require a platform-specific
> AOT wheel matching the Python ABI and PyTorch major/minor version.

For DLPack interop, install CuPy in the same Python environment as PyTorch
and TENEX so both frameworks load the matching CUDA userspace libraries.

Wheel naming convention:
```
tnx-X.Y.Z+pt215cu132-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl
       │     │   │      │            │
       │     │   │      │            └─ platform tags written by the wheel repair step
       │     │   │      └─ Python 3.12
       │     │   └─ CUDA 13.2
       │     └─ PyTorch 2.15
       └─ version
```

A source build uses `TENEX_VERSION` when set. Otherwise it reads
`__version__` from `tenex/__init__.py` without adding a PyTorch or CUDA
label. On Linux x86-64, the wheel carries the `linux_x86_64` platform tag
until `auditwheel` repairs it.

### Verify installation

```python
import tenex as tnx

print(tnx.__version__)
print([k.name for k in tnx.kernels.registered_kernels()])
# ['GEMM-B2', 'Full-SMEM', 'Adaptive-SMEM', 'CPU-Kernel', 'Scatter-Add']
```

The registry lists supported implementations without loading their binaries.
Run a calculation to validate the selected AOT extension. CPU calculations
select `CPU-Kernel`, which supports at most 1,024 bins for each gene. `Scatter-Add`
runs only when requested by name.

---

## 2. Build from Source

Build TENEX yourself when you need a CUDA version or architecture not covered
by the pre-built wheels.

### Prerequisites

- CUDA toolkit with `nvcc` (set `CUDA_HOME` if not in default path)
- PyTorch with CUDA support
- C++ compiler (GCC >= 9)

`CUDA_HOME` must name the complete toolkit containing `bin/nvcc`, its headers
and link libraries. Both conventional toolkit layouts and Conda layouts with
`targets/x86_64-linux/include` and `targets/x86_64-linux/lib` are supported.
For a complete toolkit installed in the active Conda environment,
`export CUDA_HOME="$CONDA_PREFIX"` is valid. A runtime-only CUDA installation
is insufficient. Missing development headers cause an explicit build error,
not a CPU build or a search for a different toolkit. Runtime CUDA libraries
still come from the matching NVIDIA Python packages.

### Install

```bash
git clone --branch 0.2.1rc1 https://github.com/cxinsys/tenex.git
cd tenex

# Install PyTorch first, for the CUDA line of the toolkit in CUDA_HOME
# (cu132 for a CUDA 13.2 toolkit, cu128 with torch==2.11.0 for a CUDA 12.8 toolkit)
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cu132
pip install "setuptools>=77" ninja

# Build with the corresponding toolkit selected in CUDA_HOME
pip install . --no-build-isolation
```

### Build options

| Environment variable | Description | Example |
|---------------------|-------------|---------|
| `CUDA_HOME` | CUDA toolkit root containing `bin/nvcc` | `"$CONDA_PREFIX"` for a full toolkit in the active Conda environment |
| `TORCH_CUDA_ARCH_LIST` | Target GPU architectures (default `7.5;8.6;8.9;12.0`) | `"7.5;8.6;8.9;12.0"` |
| `TENEX_CPU_ONLY` | Build native CPU TE and pseudotime without CUDA | `1` |
| `TENEX_CPU_PORTABLE` | Build the pseudotime modules with the software binary80 and scalar CPU implementation on x86 (as used on other CPUs), and the CPU TE module with its scalar form only (the same bits as its AVX2 and AVX-512 forms, which a default build selects at run time) | `1` |
| `TENEX_VERSION` | Version of the distribution (the wheel), for example with a local label. `tenex.__version__` and the build tag of the extensions keep the version of `tenex/__init__.py` | `X.Y.Z+pt212cu132` |

These three `TENEX_*` variables are read by `setup.py` while the extensions are
built. The installed package reads no `TENEX_*` variable. At run time it reads
only standard variables of PyTorch, CUDA and the cache location
(`PYTORCH_CUDA_ALLOC_CONF`, `PYTORCH_ALLOC_CONF`, `CUBLAS_WORKSPACE_CONFIG`,
`CUDA_MODULE_LOADING` and `XDG_CACHE_HOME`). The memory planner reads
`PYTORCH_CUDA_ALLOC_CONF` first and uses `PYTORCH_ALLOC_CONF` if the
former is unset.

`python setup.py build_ext --inplace -j 8` compiles up to eight extensions at
once.

### Example: targeting specific GPU architectures

The default includes the RTX 2080 Ti, RTX A5000, RTX 3090, RTX 4090 and
RTX PRO 6000 Blackwell. A build does not select only the GPU of the builder.
An explicit narrower list is intended for local research, not replacement of
the multi-architecture distribution. Each CUDA wheel records the selected
list in `tenex/_ext/cuda_architectures.json`. Verify the actual cubins with
`benchmarks/verify_wheel_architectures.py` before distributing that wheel.

```bash
# Build for Ampere (A100) and Hopper (H100) only
TORCH_CUDA_ARCH_LIST="8.0;9.0" pip install . --no-build-isolation
```

### Build a wheel

A wheel builds without any binary build dependency besides PyTorch:

```bash
python setup.py bdist_wheel
# Filename pattern for Python 3.12 on Linux x86-64
# dist/tnx-X.Y.Z-cp312-cp312-linux_x86_64.whl
```

A CUDA wheel for the TENEX wheel index carries the label
`+pt<PyTorch major and minor><CUDA line>` of the PyTorch it was built against,
as the release workflow sets it. Set `TENEX_VERSION` the same way for a local
build of such a wheel:

```bash
TORCH_LINE=$(python -c "import torch; print(''.join(torch.__version__.split('+')[0].split('.')[:2]))")
CUDA_LINE=$(python -c "import torch; print('cu' + torch.version.cuda.replace('.', ''))")
TENEX_VERSION="$(python setup.py --version)+pt${TORCH_LINE}${CUDA_LINE}" python setup.py bdist_wheel
# Filename pattern for PyTorch 2.12, CUDA 13.2 and Python 3.13
# dist/tnx-X.Y.Z+pt212cu132-cp313-cp313-linux_x86_64.whl
```

The label is part of the version recorded in the wheel metadata. Renaming a
wheel file does not change it, so build the wheel again with the intended
`TENEX_VERSION`.

---

## 3. Explicit Development Builds

Missing or incompatible AOT modules are errors. A contributor who changes the
native sources can select a build at run time, before the first call of the
process, through the private developer hooks of `tenex._hooks` (described in
the docstring of `tenex/_hooks.py`). They are not options of the package.

```python
from tenex import _hooks

_hooks.apply({"kernel_jit": "1"})       # the kernels of backend="torch", the CPU-Kernel, TRACE, POINT and ND
_hooks.apply({"pseudotime_jit": "1"})   # the pseudotime modules
```

The hook `kernel_jit` builds the histogram TE, surrogate-test and CUDA
binarization kernels of `backend="torch"` (with the CPU-Kernel of
`compute()`), TRACE, POINT and network deconvolution from the sources of the
checkout. The hook `pseudotime_jit` builds the pseudotime modules. Neither is
an automatic recovery mechanism, and neither retries another implementation
after a failure. CUDA source builds require a build toolchain and `nvcc`.
Production users should install the matching AOT wheel.

Neither selector replaces a rebuild after a change of a native source. Every
compiled module carries the digest of all native sources (its build tag), so
after any change under `tenex/csrc` the loader refuses every module of the tree
until the extensions are built again. The native pipeline (the default
backend), the CUDA binning module, the CPU TE module of the inference methods
and the Gaussian TE modules have no run-time build. They are refused in every
mode, also when the hook `kernel_jit` is set.

Native DPT and PAGA calls do not inspect scikit-learn, Numba or the
NumPy/SciPy BLAS provider. Their omitted numerical settings specify the
SkylakeX FMA accumulation order, one reference thread, a neighbor chunk size
of 256, automatic chunk strategy and the introsort order of equal values. The UMAP mean
reduction also uses a one-thread contract. Explicit API settings can replay
a different reference configuration. These are numerical contracts, not
failure-recovery defaults.

Single-cluster CPU Slingshot inputs of every size use the native DGESDD of
TENEX: the unblocked reductions up to 128 and the blocked ones of LAPACK 3.12.0
above it, in the order of OpenBLAS 0.3.34 with the blocking of the reference
system, so the results have the same bits on every CPU. CUDA inputs outside the
implemented PC1 domain (both dimensions greater than 128) fail explicitly
instead of transferring that calculation to the CPU.

CPU pseudotime loads a CPU-only AOT extension and does not inspect NVIDIA
package metadata. CUDA calls check the actual bound cuBLAS, cuSOLVER,
cuSPARSE and CUDA runtime providers against packaged files. Conflicts are
checked before TENEX loads additional providers. In particular, an obsolete
`nvidia-cusparse-cu12` package can preload a different `libcusparse.so.12`
alongside a CUDA 13 PyTorch installation. The identical SONAME is not evidence
of compatibility. Use a clean CUDA-matched environment, or remove obsolete
packages after checking their dependents, and restart Python. TENEX never
unloads or replaces a live provider to recover from a conflict.

### When to select a development build

- Testing modified native sources explicitly
- Developing a new CUDA build configuration

### Prerequisites for JIT

- CUDA toolkit with `nvcc`
- If `nvcc` is outside `PATH`, set `CUDA_HOME` to the root of the
  toolkit that matches the installed PyTorch build.

### Behavior

The first kernel call triggers compilation (may take 30–60 seconds). Compiled
modules are cached in `~/.cache/torch_extensions/` and reused in subsequent runs.

> **Note:** A failed selected build or runtime calculation is never retried
> automatically through another backend, numerical library or implementation.

---

## 4. CPU-only (No GPU)

CPU wheels provide optimized C++ TE histogram counting and CPU pseudotime
without a CUDA toolkit, NVIDIA packages, or an end-user compiler. No CPU
computation compiles code at run time. Selecting
`device="cpu"` chooses the CPU implementation before execution, not as
recovery from a CUDA failure.

```bash
# Linux x86_64 and Windows x86_64: the CPU build from the PyTorch CPU index
pip install torch==2.12.1 --index-url https://download.pytorch.org/whl/cpu
# macOS arm64: PyPI carries the CPU build
#   pip install torch==2.12.1
# macOS x86_64: the last PyTorch line for Intel macOS, with NumPy 1.x
#   pip install torch==2.2.2 "numpy<2"
# All platforms use the CPU wheel index for this release.
pip install "tnx==0.2.1" --only-binary=tnx --extra-index-url https://cxinsys.github.io/tenex/whl/v0.2.1/cpu/
```

These commands require a published CPU wheel matching your platform. There is
no universal `py3-none-any` wheel, because the CPU TE kernel and pseudotime
exist only as compiled extensions. On a platform or Python version without a
CPU wheel, use the explicit CPU build below. Before
publication, the release workflow (`.github/workflows/build-wheels.yml`) builds
the Linux x86_64, Windows x86_64, macOS arm64 and macOS x86_64 CPU wheels,
installs each one and runs the CPU tests on it. The Intel macOS job uses PyTorch
2.2.2, Python 3.10-3.12 and NumPy 1.x because newer upstream PyTorch wheels do
not support Intel macOS. Other jobs use PyTorch 2.12.1 and Python 3.10-3.13.
CPU wheel metadata requires the PyTorch line of the build (`torch>=2.12,<2.13`,
and `torch>=2.2,<2.3` on Intel macOS). Install that exact CPU PyTorch first, as
above: it already satisfies the requirement, so pip keeps it. An
unpinned PyTorch from the CPU index is a newer line, which pip replaces with the
PyPI build of the required line, and on Linux x86_64 that build is the
CUDA-enabled one with the NVIDIA packages. Check the result with
`python -c "import torch; print(torch.__version__, torch.version.cuda)"`, which
prints `None` for the CUDA version of a CPU build.

Build a CPU wheel explicitly when none has been published:

```bash
pip install torch==2.12.1 --index-url https://download.pytorch.org/whl/cpu
pip install "setuptools>=77" ninja
TENEX_CPU_ONLY=1 python setup.py bdist_wheel
pip install dist/tnx-*.whl
```

On Windows, set `$env:TENEX_CPU_ONLY="1"` in PowerShell and use Clang with the
MSVC ABI (`clang-cl`) for the native pseudotime sources. The workflows select
this compiler explicitly. CPU wheels contain `te_cpu`, `pseudotime_cpu`,
`gaussian_te_cpu`, `histogram_te_cpu` and `network_deconvolution_cpu`, not CUDA extensions. CPU and CUDA build directories are separate to prevent stale GPU
artifacts from being packaged into a CPU wheel.

```python
import numpy as np
import tenex as tnx

data = np.random.default_rng(0).normal(size=(8, 100)).astype(np.float32)
scores = tnx.HistogramTE()(
    data,
    variable_names=[f"g{i}" for i in range(8)],
    device="cpu",
)
assert scores.kernel == "CPU-Kernel"
```

The C++ TE implementation owns its histograms and workers, accumulates each
pair in a fixed bin order, and returns float32 TE values. Tests compare it with
an independent float64 histogram calculation and the retained PyTorch kernel
within float32 tolerance. This does not claim bitwise equality with GPU TE.
CPU `Scatter-Add` is selectable with `backend="torch", kernel="Scatter-Add"`. An
AOT import failure never selects it automatically.

Reference-compatible pseudotime reductions use native x87 binary80 where
available and an integer-based binary80 implementation elsewhere. Fixed default
settings specify SkylakeX accumulation and one reference thread. Agreement with
a reference run is conditional on that reference configuration, not a claim
about arbitrary Scanpy installations or untested platforms. In particular, the
optional pinned Scanpy-neighbor compatibility path can reject unsupported
architectures instead of substituting a different neighbor algorithm.

---

### Apple Silicon and Metal

Use an arm64 Python environment with Xcode command line tools. From the
checkout, build the full CPU and Metal wheel and install it in that environment.

```bash
python -m pip install torch==2.12.1 "setuptools>=77" wheel ninja
python tools/build_apple_wheel.py
python -m pip install --force-reinstall --no-deps dist/tnx-*.whl
python -m pip install "numpy>=1.26,<3" "scipy>=1.15,<2"
```

For local development, rerun the same build command after edits. It
checks the input files and the cached wheel digest before reuse.
Edits to existing runtime Python files and Metal shaders only require
repackaging and a new wheel RECORD. Native source edits use Ninja's
incremental compilation. New or removed files, a changed build recipe,
or a different compiler, SDK or Python package environment can require
a clean build. The full and TE-only caches live under `build/apple-wheels/`.
Concurrent calls for the same variant share a lock.

Use `python tools/build_apple_wheel.py --fresh` for a clean release
candidate or after manual changes to installed headers or external
toolchains. Set `MAX_JOBS` to control the Ninja worker count per
extension. The default leaves room for four other CPU extensions.
`--out` selects the wheel destination. The standard
`TENEX_CPU_ONLY=1 python setup.py bdist_wheel` remains available.

Run the following example outside the checkout so Python finds the installed
extensions. The CPU kernel uses NEON for dense histogram updates on arm64
macOS. The explicit Metal path requires MPS and compiles the packaged Metal
shaders on first use via `torch.mps.compile_shader`.

```python
import numpy as np
import tenex as tx

x = np.random.default_rng(7).normal(size=(128, 512)).astype("float32")
scores = tx.HistogramTE()(x, device="metal")
print(scores.kernel, scores.matrix.shape)
exact = tx.HistogramTE(kernel="Metal-Exact", coarsening=False)
reference = tx.HistogramTE(coarsening=False)(x, device="cpu")
assert np.array_equal(exact(x, device="metal").matrix_numpy(), reference.matrix_numpy())
network = (exact | tx.CLR() | tx.FDR())(x, device="metal")
gaussian = (tx.GaussianTE() | tx.FDR(use_p_values=True))(x, device="metal")
surrogates = (exact | tx.SurrogateTest(n_surrogates=20))(x, device="metal")
```

`device="auto"` retains CUDA/CPU selection. Metal takes host inputs and
returns a host `ScoreMatrix`. A requested Metal operation fails explicitly
if the device or kernel is unavailable. This is a staged backend. The CPU
prepares the inputs and performs the statistical steps listed below.

| Operation | Metal work | Host work and limits |
| --- | --- | --- |
| `HistogramTE` | Joint counts, log ratios and float32 reductions | Discretization and matrix assembly. Use the default backend or `backend="torch"`. |
| `HistogramTE(kernel="Metal-Exact")` | Ordered counts or packed keys and device sort | Marginals and the CPU kernel's correctly rounded log2 in the same order. Supports 1–1,024 bins. |
| `GaussianTE` | Source × target products for future values and history, using binary64 arithmetic implemented with Metal integers | Standardization, conditioning, regression, exact degeneracy checks and analytic p-values. Use `segment_standardize=True`, `sparse="auto"` or `False`, and `gemm_path="auto"` or `"dgemm"`. Products retain float64 precision. |
| `MultivariateHistogramTE` | Per-pair joint counts, 2–4 bins | Quantile cuts, summary conditioning, final scores and optional CLR. Pass the source indices or names. |
| Histogram `SurrogateTest` | Observed and shuffled histogram TE, including multiple lags | Shift generation, accumulation, significance and selection |
| `CLR()` | Exact int64 row and column reductions | Scaling, rounding and final z-scores. Pipeline `statistics="library"` stays on the CPU. |
| `NetworkDeconvolution` | Library linear solve for matrices or selected edges | Spectral norm and edge handling. In a Metal pipeline set `solve="library"` to use the GPU. The default pipeline solve stays on the CPU to preserve its rounding. |

The fast histogram route chooses `Metal-Binary` for two bins and
`Metal-Histogram` through 64 bins. The latter tiles larger tables and can
pack sparse transitions. Above 64 bins the selector uses `Metal-Exact`.
All three handle source filters, multiple components and lagged observations.
Keep the same estimator settings and disable coarsening for comparisons.
The fast kernels and the optional Metal deconvolution solve can differ from
CPU by float32 rounding. For reproducible networks near cutoffs use
`Metal-Exact` with the default pipeline solve. The exact paths can cost
more than CPU execution. See the [benchmark instructions](benchmarks/README.md#cpu-and-apple-metal).

FDR and TRACE consume host scores. Multivariate Gaussian TE runs on the CPU or CUDA.
Gaussian surrogate tests, POINT and the fused trajectory pipeline require CUDA. Run standalone pseudotime methods on the CPU on Apple Silicon.
The legacy `TransferEntropyEngine.compute` accepts `accelerator="metal"`
for pairwise estimators. Use the composable API for network inference.

#### Apple TE-only wheel

For ordered expression data, including data with precomputed pseudotime,
you can build a smaller wheel. Use the arm64 build environment above.

```bash
python tools/build_apple_te.py
python -m pip install --force-reinstall --no-deps dist/apple-te/tnx-*.whl
python -m pip install "numpy>=1.26,<3" "scipy>=1.15,<2"
```

This command is equivalent to `python tools/build_apple_wheel.py --te-only`
and accepts the same `--fresh` and `--out` options.

The `+applete` wheel replaces the full `tnx` wheel in this environment.
It builds four CPU extensions from an isolated copy of their sources and
headers and includes the Metal shaders. It omits native pseudotime, including
the OpenBLAS-derived routines used by reference trajectory algorithms.
Install the full wheel for DPT, PAGA, Slingshot or Monocle 3. Neither build
requires a separately installed OpenBLAS library. NumPy, SciPy and PyTorch
choose their own BLAS implementations. Both wheels retain TENEX's existing
[license](LICENSE) and [third-party notices](THIRD_PARTY_NOTICES).

#### Choosing a route on an Apple Silicon Mac

For a single run, choose `device="cpu"` for CPU arithmetic or
`device="metal"` for fast histogram TE. To plan a repeated workload,
time the entire pipeline on representative data on each Mac. The plan
checks every candidate against CPU first, then runs the candidates three
times each in rotating order and selects the lowest median. The cost of
validation and timing is incurred once per call to `tune_apple`.

```python
import tenex as tx

pipe = tx.HistogramTE() | tx.FDR()
plan = pipe.tune_apple(data)  # CPU vs Metal-Exact, bitwise comparison
print(plan.explain())
result = plan(data, keep_scores=True)
fast = pipe.tune_apple(data, exact=False)
network = fast(data)
```

Use a new plan when the shape, layout or number of sources changes.
Supply the same source names on calibration and subsequent calls when
using a source filter. Recalibrate if density, CPU thread settings or
hardware change. Timings and data stay in memory. A failed candidate or
validation raises an error. A plan does not retry on another device.

Calibration supports in-memory histogram, multivariate histogram and
Gaussian estimators with optional CLR, default or fixed deconvolution
and FDR. Fast mode is for histogram TE. It checks float32 tolerance
and the identity and order of the selected edges on the calibration input.
For new data, rounding near a threshold can change the network.
Use the default exact setting when reproducibility matters.

The optional binary path needs macOS 15 or later and
`python -m pip install coremltools==9.0`. It uses Core ML's
[CPU and Neural Engine configuration](https://developer.apple.com/documentation/coreml/mlcomputeunits/cpuandneuralengine)
for binary counts and the native ordered CPU reducer for scores. It checks
that Core ML prefers the Neural Engine for the matrix product. Actual
scheduling is controlled by Core ML. The model is compiled on first use
and reused. This path takes all variables as sources and one component.
Use it only for a genuinely binary analysis.

```python
binary = tx.HistogramTE(binarization="detection") | tx.FDR()
plan = binary.tune_apple(data, coreml=True)
print(plan.explain())
result = plan(data)
```

Here `route` names the winning candidate. The Core ML route uses host
input and output, so its device is `cpu` and its kernel is `CoreML-Binary`.
To run that kernel directly, use
`tx.HistogramTE(backend="torch", binarization="detection", kernel="CoreML-Binary")(data, device="cpu")`.
The default device policy remains unchanged.

#### Keeping histogram scores on the Apple GPU

Use `device="mps"` for pairwise histogram TE when you want to keep the
score matrix on the GPU. Call `scores.cpu()` before network selection.
For the native MPS path, build with `TENEX_METAL=1 python tools/build_apple_wheel.py`
and the [Metal toolchain](docs/installation.md#apple-silicon-from-source).
See [Apple GPU scoring](docs/compute.md#apple-gpu-scoring) for the API and limits.

## 5. Installation for Development

```bash
git clone --branch 0.2.1rc1 https://github.com/cxinsys/tenex.git
cd tenex

# Python 3.11-3.13 (Python 3.10: torch==2.12.1)
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cu132
pip install "setuptools>=77" ninja
pip install -e ".[dev]" --no-build-isolation
```

This installs TENEX in editable mode with the test dependencies.
The build script imports the installed PyTorch, so the
command runs without build isolation and needs the prerequisites of section 2.
A build with isolation stops with a message that says so.
It compiles the AOT extensions into `tenex/_ext` of the source tree. After a
change of a native source, build the extensions again with
`python setup.py build_ext --inplace`. The development hooks of section 3 do
not replace that rebuild. Missing AOT modules do not trigger JIT
compilation automatically.

### Run tests

```bash
pytest                    # all tests (a test that needs a GPU is skipped when none is present)
pytest -m cuda            # only the tests marked cuda
pytest -k "not cuda"      # the tests that the CI runs on the CPU: none marked cuda or with cuda in the name
```

For an editable build, run `pytest` from the checkout. To test an installed
wheel, run the following from outside the checkout. Replace `$TENEX_SOURCE`
with the path to the checkout.

```bash
python -c "import tenex; print(tenex.__file__)"
python -m pytest "$TENEX_SOURCE/tests"
```

Running `python -m pytest` inside the checkout can load the local
`tenex/` directory before the wheel. An unbuilt checkout lacks the
compiled modules in `tenex/_ext`.

---

## Troubleshooting

### `device="cuda"` raises an error on a machine with a GPU

`torch.cuda.is_available()` returns `False` when PyTorch was installed without
CUDA support (`torch.version.cuda` is `None`). Reinstall it with the correct
index and the PyTorch version of the wheel matrix:

```bash
# cu132, Python 3.11-3.13
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cu132
# cu132, Python 3.10
pip install torch==2.12.1 --index-url https://download.pytorch.org/whl/cu132
# cu128, Python 3.10-3.13
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
```

### JIT compilation fails with `nvcc not found`

Use the environment containing the CUDA toolkit that matches PyTorch.
Check `nvcc --version`. If the compiler is outside `PATH`, set
`CUDA_HOME` to the directory containing `bin/nvcc` before starting Python.

### Wheel version mismatch

CUDA wheel names encode PyTorch and CUDA versions. After upgrading
PyTorch, select a matching build from the [wheel matrix](#available-wheel-matrix).
For example, for PyTorch 2.15.0 on CUDA 13.2 and Python 3.11–3.13, run

```bash
pip install --force-reinstall "tnx==0.2.1+pt215cu132" --extra-index-url https://cxinsys.github.io/tenex/whl/v0.2.1/cu132/
```

### `RuntimeError` when a compiled module is loaded

Load the CPU TE extension the way TENEX loads it, with the check of its build
tag:

```python
import torch
from tenex.kernels._loader import load_compiled
load_compiled("te_cpu")
print("CPU TE AOT extension loaded", torch.__version__)
```

A module that is missing, truncated, built from other native sources or
rejected by the operating system raises a `RuntimeError` that names it. It
requires a matching wheel or a new source build. It does not authorize an
automatic change of backend.

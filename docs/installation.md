# Install TENEX { #installation }

Install the `tnx` package and import it as `tenex`. Choose **one**
configuration below. Install PyTorch first, then install the matching
TENEX wheel.

!!! note "Published wheels and development builds"
    The commands below install published wheels. To use CPU support for
    mGTE, multi-GPU mGTE or mHTE, disk-backed Gaussian scoring or the CUDA
    reference option for Monocle 3, [build from the current checkout](#development-features).
    The [release candidate](https://github.com/cxinsys/tenex/blob/0.2.1rc1/INSTALL.md) uses
    [Apache-2.0](licensing.md). Published wheels in these examples retain
    their [original license](https://github.com/cxinsys/tenex/blob/v0.2.1/LICENSE).

<a id="requirements"></a>

## Create an environment

Use 64-bit CPython 3.10–3.13. Intel Macs support Python 3.10–3.12.
In a new project directory, create and activate an environment.

=== "Linux or macOS"

    ```bash
    python3 -m venv .venv
    source .venv/bin/activate
    ```

=== "Windows PowerShell"

    ```powershell
    py -m venv .venv
    .\.venv\Scripts\Activate.ps1
    ```

<a id="pre-built-wheels-recommended"></a>

## Pre-built wheels

For an NVIDIA GPU on Linux or Windows x86-64, run `nvidia-smi` and choose
a CUDA version supported by your driver. The wheel includes compiled
kernels. If you have no NVIDIA GPU, choose the CPU or macOS tab.

=== "CUDA 13.2"

    For Python 3.11–3.13, use PyTorch 2.15.0.

    ```bash
    python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cu132
    python -m pip install "tnx==0.2.1+pt215cu132" --extra-index-url https://cxinsys.github.io/tenex/whl/v0.2.1/cu132/
    ```

    For Python 3.10, use this pair instead.

    ```bash
    python -m pip install torch==2.12.1 --index-url https://download.pytorch.org/whl/cu132
    python -m pip install "tnx==0.2.1+pt212cu132" --extra-index-url https://cxinsys.github.io/tenex/whl/v0.2.1/cu132/
    ```

=== "CUDA 12.8"

    For Python 3.10–3.13, use PyTorch 2.11.0.

    ```bash
    python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
    python -m pip install "tnx==0.2.1+pt211cu128" --extra-index-url https://cxinsys.github.io/tenex/whl/v0.2.1/cu128/
    ```

=== "CPU"

    On Linux or Windows x86-64, use the CPU build of PyTorch.

    ```bash
    python -m pip install torch==2.12.1 --index-url https://download.pytorch.org/whl/cpu
    python -m pip install "tnx==0.2.1" --only-binary=tnx --extra-index-url https://cxinsys.github.io/tenex/whl/v0.2.1/cpu/
    ```

=== "Apple silicon"

    Build the [Apple Silicon wheel](apple-silicon.md) for CPU, Metal and Core ML. For native MPS tensors see [Apple silicon from source](#apple-silicon-from-source).

    Use a native arm64 Python interpreter. This wheel runs on the CPU.

    ```bash
    python -m pip install torch==2.12.1
    python -m pip install "tnx==0.2.1" --only-binary=tnx --extra-index-url https://cxinsys.github.io/tenex/whl/v0.2.1/cpu/
    ```

=== "Intel Mac"

    Use Python 3.10–3.12, PyTorch 2.2.2, and NumPy 1.x.

    ```bash
    python -m pip install torch==2.2.2 "numpy<2"
    python -m pip install "tnx==0.2.1" --only-binary=tnx --extra-index-url https://cxinsys.github.io/tenex/whl/v0.2.1/cpu/
    ```

## Verify the installation

Run a small computation to exercise the compiled extension. For a CPU
installation, set `device = "cpu"`.

```python
import tenex as tnx
import torch

device = "cuda"
x = torch.randn(3, 100, device=device)
scores = tnx.HistogramTE()(x, device=device)
print(scores.device, tuple(scores.shape))
```

Check that the device matches your selection and the shape is `(3, 3)`.
Continue to the [quick start](quickstart.md) to interpret an edge.

## How the wheels are distributed

Leave the default Python package index enabled for dependencies. A CPU wheel
contains compiled extensions. Match its operating system, architecture,
Python version, and PyTorch version to your environment.

## Build from source and troubleshooting

For a custom build, follow the compiler, PyTorch, and platform instructions
in [INSTALL.md](https://github.com/cxinsys/tenex/blob/0.2.1rc1/INSTALL.md).
If a command fails, check [common installation errors](troubleshooting.md).

### Apple silicon from source

Use a native arm64 Python environment, Xcode and its Metal toolchain.
Check the compiler with `xcrun -sdk macosx metal --version`. If it is
missing, install the Metal toolchain in Xcode. From the repository root, run

```bash
python -m pip install torch==2.12.1 "setuptools>=77" ninja
export TENEX_CPU_ONLY=1 TENEX_METAL=1
python -m pip install --no-build-isolation -e .
python -c "import torch; assert torch.backends.mps.is_available()"
```

`TENEX_CPU_ONLY=1` excludes CUDA. With `TENEX_METAL=1`, the build compiles
both Objective-C++ bridges and compiles and links every Metal shader.
It embeds the native HTE library in the extension. For shaders that depend on
the input, the build checks representative configurations and ships the source
so the runtime can specialize it for the actual data. See
[Apple GPU scoring](compute.md#apple-gpu-scoring) for supported inputs and limits.

<a id="development-features"></a>

### Building from a checkout

Follow the source build instructions in `INSTALL.md` in the checkout that you intend to use. Build in a separate environment and
record `git rev-parse HEAD` to identify the source commit.

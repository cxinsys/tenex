# Contributing to TENEX

Thanks for your interest in improving TENEX. This guide covers a quick
development setup, running the tests, and the licensing terms for contributions.

## Development setup

PyTorch is a prerequisite and is installed separately so you can match your
CUDA build. Once PyTorch is present, install TENEX in editable mode.

```bash
git clone https://github.com/cxinsys/tenex.git
cd tenex

# Install PyTorch first, matching your CUDA version
# (cu132: Python 3.11-3.13 torch==2.15.0, Python 3.10 torch==2.12.1;
#  cu128: torch==2.11.0 from https://download.pytorch.org/whl/cu128)
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cu132

# Build against the installed PyTorch
pip install "setuptools>=77" wheel ninja
pip install -e ".[dev]" --no-build-isolation
```

`--no-build-isolation` lets the CUDA extensions build against the PyTorch you
just installed. A CUDA build requires the matching toolkit and `nvcc`.
For CPU development, install CPU PyTorch and run
`TENEX_CPU_ONLY=1 pip install -e ".[dev]" --no-build-isolation`.
Missing or incompatible extensions raise an error. After editing native
sources, rebuild the extensions as described in [INSTALL.md](INSTALL.md#5-installation-for-development).

## Running the tests

Pushes and pull requests targeting `main` or `v0.2.1dev` build TENEX on
Linux, macOS and Windows. The smoke check loads the five native CPU
extensions and runs small histogram and Gaussian TE calculations.
The CPU wheel jobs run the same check against the installed wheel.

For the full Linux CPU suite, including memory-limit tests, and the
desktop regression suites, run CI manually. You can also use the
`cpu-tests` scope of Build Wheels on the selected branch. Supply the
version from `tenex/__init__.py` on that branch.

```bash
gh workflow run build-wheels.yml --ref "$BRANCH" -f version="$VERSION" -f scope=cpu-tests
```

This scope does not publish packages. Run GPU tests and benchmarks
on a host with the required hardware.

```bash
pytest -k "not cuda"      # CPU-only tests (no GPU required)
pytest -m cuda            # GPU tests (require a CUDA device)
```

Tests marked `exclusive_gpu` set the free memory of GPU 0 to exact amounts.
Run them by themselves, one at a time, on a GPU that no other program uses
(`pytest -m exclusive_gpu` after `pytest -m "not exclusive_gpu"`). When
another process holds memory on that GPU, they are skipped with a message
naming the process count or the change of free memory. Release runs pass
`--require-exclusive-gpu`, which turns that skip into a failure:

```bash
pytest -m "not exclusive_gpu"
pytest -m exclusive_gpu --require-exclusive-gpu
```

Please make sure the CPU test selection passes before opening a pull request.

## Building release wheels

In **Actions → Build Wheels**, select the branch with the intended source and
enter its exact `tenex.__version__` (for example `0.2.1`). Select `linux-cpu` for
a Python 3.12 wheel, an installation test and a source archive. Select
`desktop-cpu` for macOS and Windows CPU wheels or `full` for the complete
CPU and CUDA matrix. Manual builds upload test artifacts without publishing.

For publication, push a new `vX.Y.Z` tag at the tested commit. The workflow checks
the tag against the source before compiling, then verifies the filenames,
distribution metadata and packaged source before uploading. The release and
PyPI jobs consume only the artifacts for that version from that run. The Linux
and macOS jobs must pass. Only successful Windows builds are included.

Each published release has separate CPU and CUDA indexes under
`whl/vX.Y.Z/<line>/`. The unversioned paths remain dedicated to 0.1.0.
Keep previously published tags and assets intact. The archived v0.1.0 tag
contains its original workflow, so use a branch with the updated workflow
for build-only runs.

## Coding conventions

- Python identifiers use `snake_case` for variables, functions, and attributes.
- Keep numerical results consistent with the reference FastTENET implementation
  (no overflow or NaN, matching values within float32 precision).

## Licensing of contributions

TENEX is source-available under the **TENEX Non-Commercial License** (see
[LICENSE](LICENSE)), and the copyright holder also offers TENEX under separate
commercial licenses. Contributions are therefore accepted only under the
following inbound license grant.

By submitting a contribution (code, documentation, data or any other
material) you grant the copyright holder named in LICENSE (Daewon Lee) a
perpetual, worldwide, non-exclusive, royalty-free, irrevocable license to
use, copy, modify, distribute, sublicense and relicense the contribution
under any terms, including the TENEX Non-Commercial License and commercial licenses.
You confirm that the contribution is your original work, or that you have
the right to grant this license for it, and that it contains no third-party
code except under a license that THIRD_PARTY_NOTICES can list and that
permits this grant. You keep the copyright of your contribution. For a larger
contribution we may ask you to sign a contributor license agreement with the
same terms. For commercial licensing or any questions, contact Daewon Lee
(dwlee@cau.ac.kr).

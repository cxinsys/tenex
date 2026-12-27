# Contributing to TENEX

Thanks for your interest in improving TENEX. This guide covers a quick
development setup, running the tests, and the licensing terms for contributions.

## Development setup

PyTorch is a prerequisite and is installed separately so you can match your
CUDA build. Once PyTorch is present, install TENEX in editable mode.

```bash
git clone --branch 0.2.1rc1 https://github.com/cxinsys/tenex.git
cd tenex

# Install PyTorch first, matching your CUDA version
# (cu132: Python 3.11-3.13 torch==2.15.0, Python 3.10 torch==2.12.1;
#  cu128: torch==2.11.0 from https://download.pytorch.org/whl/cu128)
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cu132

# Build against the installed PyTorch
pip install "setuptools>=77" ninja
pip install -e ".[dev]" --no-build-isolation
```

`--no-build-isolation` lets the CUDA extensions build against the PyTorch you
just installed. A CUDA build requires the matching toolkit and `nvcc`.
For CPU development, install CPU PyTorch and run
`TENEX_CPU_ONLY=1 pip install -e ".[dev]" --no-build-isolation`.
Missing or incompatible extensions raise an error. After editing native
sources, rebuild the extensions as described in [INSTALL.md](INSTALL.md#5-installation-for-development).

## Preview and check the documentation

Edit `README.md` for the short introduction and `docs/` for the user guides.
Add new pages to `nav` in `mkdocs.yml`. Run these commands from the repository
root in a Python environment. Building the site does not require a GPU or a
TENEX build.

```bash
python -m pip install -r docs/requirements.txt
python -m mkdocs build --strict --clean
python -m mkdocs serve
```

Open the local URL printed by MkDocs. Check links, tables, and code on
both wide and narrow screens. Run new examples in a clean environment
with the documented TENEX version, outside the source checkout when
testing an installed wheel. Label features that require a development build.

## Running the tests

Pushes and pull requests targeting `main` or `v0.2.1dev` build on Linux,
macOS and Windows with Python 3.13 and verify the source distribution.
Documentation-only changes skip native builds. Automatic checks load the
five CPU extensions and verify their build tags. Apple Silicon builds also
compile the Metal shaders and check the native entry point and kernel names.

Release wheels cover all supported Python versions. Wheel builds check
package contents and imports. Numerical tests run on manual request.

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
enter its exact `tenex.__version__`. Select `linux-cpu` to build and test
wheels for Python 3.12 and 3.13 and create a source archive. Select
`desktop-cpu` for macOS and Windows CPU wheels or `full` for the complete
CPU and CUDA matrix. These builds upload artifacts without publishing.

For `0.2.1rc3` on branch `0.2.1rc1`, choose `rc-build` to prepare and
verify the source archive and native CPU wheels for Linux, macOS and
Windows. Only `testpypi` publishes a candidate through the TestPyPI
trusted publisher. Do not tag a release candidate.

Development builds can share a version with a published wheel. Identify
the development build by its commit and install it in a separate environment.
For a new public release, choose an unused version and tag before publishing.

Review the staged files in the run before tagging. Both `linux-cpu` and
`full` check the package metadata with Twine and produce `pypi-X.Y.Z`
and `checksums-X.Y.Z` artifacts. To repeat the checks locally, put the
wheels and source archive from one build in a fresh `dist/github` directory.
Use Python with Twine installed.

```bash
python .github/scripts/wheel_release.py --bundle dist/github --pypi-dir dist/pypi
python -m twine check --strict dist/pypi/*
(cd dist/github && sha256sum --check SHA256SUMS)
```

For a Linux CPU rehearsal, append `--cpu-only` to the first command.
A full build includes CUDA wheels. The Linux and macOS jobs must pass.
Only successful Windows builds are included.

A new `vX.Y.Z` tag on the tested commit in `cxinsys/tenex` triggers the
GitHub Release. It includes every verified wheel, the source archive and
`SHA256SUMS`. The protected `pypi` environment controls publication of
the CPU wheels and source archive from that run. Before approving a PyPI
deployment, match its tag and commit to the intended release.

Each published release has separate CPU and CUDA indexes under
`whl/vX.Y.Z/<line>/`. Preserve the legacy unversioned paths and previously
published tags and assets. For build-only runs, select a branch with the
updated workflow. Archived tags retain their original workflows.

### Apple Silicon builds

Rerun `python tools/build_apple_wheel.py` after edits. Set `MAX_JOBS` to limit
Ninja workers per extension and `--out` to choose the wheel destination.
Use `--fresh` after changing external headers or toolchains.

To regenerate the bundled count model, install coremltools 9 and run
`python tools/build_apple_counts.py /path/to/Counts.mlpackage` with a new
output path. Compare the model with `tenex/assets/Counts.mlpackage` before
replacing it. Package identifiers and conversion dates can differ.

## Coding conventions

- Python identifiers use `snake_case` for variables, functions, and attributes.
- Keep numerical results consistent with the reference FastTENET implementation
  (no overflow or NaN, matching values within float32 precision).

## Licensing of contributions

Under section 5 of the [Apache License, Version 2.0](LICENSE), original
contributions intentionally submitted for inclusion in TENEX are licensed
under Apache-2.0 unless you explicitly state otherwise. You retain your
copyright. Submit only material you have the right to contribute.

For third-party code, identify the upstream project, revision, license,
affected files and any changes. Preserve the original notices and mark
modified files. Update [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES) and
its copy in `tenex/` together. Include the corresponding source of any
MPL-covered files you distribute, including changes to those files.

For example data, document the source and reuse terms in
[data/README.md](data/README.md). See the [licensing guide](docs/licensing.md)
for the distinction between software and data.

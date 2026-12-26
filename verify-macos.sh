#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ "$(uname -s)" != Darwin || "$(uname -m)" != arm64 ]]; then
    echo "Use a native arm64 terminal on an Apple silicon Mac." >&2
    exit 1
fi
xcrun --find clang++ >/dev/null
if ! xcrun -sdk macosx metal --version; then
    echo "Install Xcode's Metal toolchain (xcodebuild -downloadComponent MetalToolchain) and retry." >&2
    exit 1
fi
python_bin="${PYTHON:-python3}"
"$python_bin" - <<'PY'
import platform, sys
if platform.machine() != "arm64" or not (3, 10) <= sys.version_info[:2] <= (3, 13):
    sys.exit("Set PYTHON to a native arm64 Python 3.10 through 3.13 executable.")
PY
"$python_bin" -m venv .venv-metal
source .venv-metal/bin/activate
python -m pip install torch==2.12.1 numpy "setuptools>=77" ninja pytest
python - <<'PY'
import torch, sys
if not torch.backends.mps.is_available() or not callable(getattr(torch.mps, "compile_shader", None)):
    sys.exit("Metal is unavailable in this PyTorch environment.")
print("MPS available with PyTorch", torch.__version__)
PY
export TENEX_CPU_ONLY=1 TENEX_METAL=1
export MAX_JOBS="${MAX_JOBS:-2}"
python -m pip install --no-build-isolation -e .
python -m pytest -q tests/test_metal.py tests/test_metal_te.py tests/test_apple_pipeline.py -rs
python benchmarks/metal_hte.py "$@"
echo 'To use this build in your shell, run source .venv-metal/bin/activate'

"""Compiler integration checks of the explicit JIT build (the developer hook pseudotime_jit), never implicit AOT
recovery tests: they compile the pseudotime extensions from the source tree, minutes on the CPU (slow, source_tree)."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch


@pytest.mark.slow
@pytest.mark.source_tree
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_explicit_jit_loads_from_the_cache_and_no_library(device, tmp_path):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    program = r'''
import json
import os
import sys
from pathlib import Path
import numpy as np
import torch
import tenex
from tenex import _hooks
_hooks.apply(json.loads(sys.argv[2]))     # (pseudotime_jit before the first load)
from tenex.pseudotime._ext import ext
device = sys.argv[1]
module = ext(device)
from torch.utils.cpp_extension import get_default_build_root
cache = Path(os.environ.get('TORCH_EXTENSIONS_DIR') or get_default_build_root()).resolve()
assert Path(module.__file__).resolve().is_relative_to(cache)
assert not Path(module.__file__).resolve().is_relative_to(Path(tenex.__file__).resolve().parent)
assert module.with_cuda() == (device == 'cuda')
from tenex.pseudotime import slingshot
# 129 columns take the blocked native DGESDD on the CPU; the CUDA PC1 covers up to 128
wide = np.random.default_rng(174).normal(size=(151, 129 if device == 'cpu' else 128))
curve = slingshot(wide, np.repeat('only',151), device=device,
                  approx_points=40, max_iterations=1)
assert torch.isfinite(curve).all()
# (no library of the package is loaded: the JIT module is the only TENEX file mapped for pseudotime)
assert not (Path(tenex.__file__).parent / '_vendor').exists()
print('explicit-jit-ok', device, module.__file__)
'''
    environment = dict(os.environ, OPENBLAS_NUM_THREADS="64", OMP_NUM_THREADS="1", MAX_JOBS="12")
    from tenex import _hooks
    switches = json.dumps(dict(_hooks.snapshot(), pseudotime_jit="1"))
    run = subprocess.run([sys.executable, "-c", program, device, switches], env=environment,
                         cwd=tmp_path, text=True, capture_output=True, timeout=1200)
    assert run.returncode == 0, run.stdout + run.stderr
    assert "explicit-jit-ok " + device in run.stdout

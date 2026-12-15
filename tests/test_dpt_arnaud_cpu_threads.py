"""The CPU eigsh replay of DPT with several threads and its vector kernels.

The loops of the CPU replay over the n rows (the operator, the dgemv 'T' blocks
and 'N' rows of the reorthogonalization, the restart update) run on the ATen
intra-op threads, and the dgemv and restart loops use AVX2 kernels when the CPU
has them (the test hook ``dpt_cpu_isa`` requests ``scalar`` or ``avx2``). A lane holds one
row, or one of the four dgemv 'T' lanes of a column, with the operations of the
scalar code, so the eigenvectors and the pseudotime must be the same bits for
every thread count and instruction set. The cells below give more rows than the
parallel threshold (32,768) and a row count that is not a multiple of four.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

tp = pytest.importorskip("tenex.pseudotime")

# Pseudotime, eigenvalues and eigenvectors of the cells of _cells(33335, 30, 5) by the
# one-thread scalar computation.
_DIGEST = "f6ca7c9ba91cf67fa5c13d13b0525f44a43fb4e96650af45a5d6f35385d5a9bc"

_SCRIPT = r"""
import hashlib, json, pathlib, sys
import numpy as np, torch
torch.set_num_threads(int(sys.argv[1]))
import tenex, tenex.pseudotime as tp
from tenex import _hooks
assert str(pathlib.Path(tenex.__file__).resolve()) == sys.argv[2]
_hooks.apply(json.loads(sys.argv[3]))       # (before the first call: the dispatch is chosen once)
from tenex.pseudotime._ext import ext
rng = np.random.default_rng(5)
n, d = 33335, 30
t = rng.uniform(0, 1, n)
branch = rng.integers(0, 2, n)
basis = rng.normal(size=(4, d))
curve = np.stack([t, np.sin(5 * t) * (2 * branch - 1), t ** 2, np.cos(4 * t)], 1)
x = (curve @ basis + rng.normal(scale=0.05, size=(n, d))).astype(np.float32)
pt, det = tp.dpt(x, 0, device="cpu", return_details=True)
h = hashlib.sha256()
for v in (pt, det["eigenvalues"], det["eigenvectors"]):
    h.update(v.numpy().tobytes())
print(json.dumps({"digest": h.hexdigest()}))
"""


def _run(threads, isa=None):
    # The child imports the tenex of this test session: its folder first on the import path,
    # and an empty working folder, so that no other tenex is found first.
    import tempfile

    import tenex
    env = dict(os.environ)
    root = str(Path(tenex.__file__).resolve().parents[1])
    env["PYTHONPATH"] = os.pathsep.join([root] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    from tenex import _hooks
    switches = dict(_hooks.snapshot(), **({} if isa is None else {"dpt_cpu_isa": isa}))
    with tempfile.TemporaryDirectory() as folder:
        return subprocess.run([sys.executable, "-c", _SCRIPT, str(threads), str(Path(tenex.__file__).resolve()),
                               json.dumps(switches)], env=env, capture_output=True, text=True, timeout=1800,
                              cwd=folder)


@pytest.mark.parametrize("threads", [1])
def test_eigensolver_bits_for_every_thread_count(threads):
    run = _run(threads)
    assert run.returncode == 0, run.stderr
    assert json.loads(run.stdout.strip().splitlines()[-1])["digest"] == _DIGEST


@pytest.mark.parametrize("isa", ["scalar", "avx2"])
def test_eigensolver_bits_for_every_instruction_set(isa):
    # scalar on 2 threads, avx2 on 3 (the thread counts 1, 2 and 3 with the automatic choice on 1 thread)
    run = _run({"scalar": 2, "avx2": 3}[isa], isa)
    if run.returncode != 0:
        # an instruction set this CPU or build lacks is refused, not replaced
        assert isa != "scalar" and "dpt_cpu_isa" in run.stderr, run.stderr
        pytest.skip(f"{isa} unavailable on this CPU or build")
    assert json.loads(run.stdout.strip().splitlines()[-1])["digest"] == _DIGEST


def test_invalid_instruction_set_request_is_an_error():
    run = _run(1, "avx512")
    assert run.returncode != 0
    assert "the hook dpt_cpu_isa must be scalar or avx2" in run.stderr

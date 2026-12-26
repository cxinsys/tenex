"""An allocation that fails inside the host curve projection.

The closest-point search of the host projection runs in ranges of points, each with a search
stack, on the threads of the loop: the caller with one thread, an OpenMP team in a process that
did not fork, the host pool of the package in a child of fork(). Each allocation of a projection,
before its loop and in the search of every range, is made to fail in turn: every one must end the
projection with a status (the caller raises), not the process, and the next projection must work.

The compiled driver (tests/native/curve_allocation_failure_test.cpp) replaces the allocation
function of the C++ library, so the check runs in a process of its own. It compiles the
sources of the installed package (tenex/csrc ships with it)."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

tenex = pytest.importorskip("tenex")
ROOT = Path(__file__).resolve().parents[1]
CSRC = Path(tenex.__file__).resolve().parent / "csrc"

_EXPECTED = [
    "projection: ok",
    "projection with a failing allocation: internal_error",
    "projection again: same outputs",
]


@pytest.mark.parametrize("pool", [False, True], ids=["openmp", "pool"])
@pytest.mark.parametrize("threads", [1, 4])
def test_failing_allocation_ends_with_a_status(tmp_path, threads, pool):
    compiler = os.environ.get("CXX") or shutil.which("c++") or shutil.which("g++")
    if compiler is None:
        pytest.skip("no C++ compiler available")
    curve = CSRC / "trajectory" / "curve"
    sources = [ROOT / "tests" / "native" / "curve_allocation_failure_test.cpp",
               curve / "curve_projection.cpp", curve / "curve_leaf.cpp",
               curve / "curve_leaf_avx2.cpp", curve / "curve_leaf_avx512.cpp"]
    target = tmp_path / "curve_allocation_failure_test"
    environment = dict(os.environ, PATH=os.defpath + os.pathsep + os.environ.get("PATH", ""))
    build = subprocess.run(
        [compiler, "-pthread", "-std=c++17", "-O2", "-ffp-contract=off", "-frounding-math", "-fopenmp",
         "-I", str(CSRC / "trajectory"), *map(str, sources), "-o", str(target)],
        env=environment, capture_output=True, text=True, timeout=900,
    )
    if build.returncode != 0 and "fopenmp" in build.stderr:
        pytest.skip("the compiler has no OpenMP")
    assert build.returncode == 0, build.stderr
    run = subprocess.run([str(target)] + (["pool"] if pool else []), capture_output=True, text=True, timeout=600,
                         env=dict(environment, OMP_NUM_THREADS=str(threads)))
    assert run.returncode == 0, run.stdout + run.stderr
    assert run.stdout.strip().splitlines() == _EXPECTED, run.stdout + run.stderr

"""Compiled checks of the host-order routine of the CUDA projection.

When projection keys are equal, the CUDA projection orders the cells with the order of the
host comparison sort (std::sort of the cell indices by key), computed on the device by
curve_host_order.h, so that CPU and CUDA give the same cell order. That order is the tie
order of std::sort of the host standard library that TENEX is built with (GCC 13).

- test_host_order_matches_host_std_sort compiles tests/native/host_order_test.cpp with the
  C++ compiler that builds the extension ($CXX, else c++) and compares the routine with that
  compiler's std::sort on random, large and adversarial key arrays (worst_case_keys.h, which
  drive the library sort into its depth limit). It also evaluates the device form of the
  routine on the host: it must give the same order, or report unsupported_on_device exactly
  on the arrays that reach the depth limit.
- test_device_host_order_matches_host_std_sort compiles tests/native/host_order_device_test.cu
  with nvcc and runs the routine on the GPU, one thread per array, with the same rule.

A failure of the first test means the extension was built with a standard library whose
std::sort orders ties differently; CUDA Slingshot results would then differ from CPU results
on inputs with equal projection keys.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.source_tree


def _compiler() -> str | None:
    candidate = os.environ.get("CXX") or shutil.which("c++") or shutil.which("g++")
    return candidate


def test_host_order_matches_host_std_sort(tmp_path):
    compiler = _compiler()
    if compiler is None:
        pytest.skip("no C++ compiler available")
    target = tmp_path / "host_order_test"
    # System tools first, as for the other native tests: some environments put a
    # linker first in PATH that does not match the system C library.
    env = dict(os.environ, PATH=os.defpath + os.pathsep + os.environ.get("PATH", ""))
    build = subprocess.run(
        [compiler, "-std=c++17", "-O2", "-ffp-contract=off", "-pthread",
         "-I", str(ROOT / "tenex" / "csrc" / "trajectory"),
         "-I", str(ROOT / "tests" / "native"),
         str(ROOT / "tests" / "native" / "host_order_test.cpp"),
         "-o", str(target)],
        env=env, capture_output=True, text=True, timeout=600,
    )
    assert build.returncode == 0, build.stderr
    run = subprocess.run([str(target), "20000", "4"], capture_output=True, text=True,
                         timeout=1200)
    assert run.returncode == 0, run.stdout + run.stderr
    assert " 0 mismatches, 0 failures" in run.stdout, run.stdout


def test_device_host_order_matches_host_std_sort(tmp_path):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA device unavailable")
    cuda_home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    nvcc = shutil.which("nvcc", path=str(Path(cuda_home) / "bin") if cuda_home else None)
    if nvcc is None:
        pytest.skip("nvcc unavailable")
    # The host compiler of nvcc for the extension builds: CUDAHOSTCXX, else the C++ compiler of the environment.
    host_compiler = os.environ.get("CUDAHOSTCXX") or _compiler()
    if host_compiler is None:
        pytest.skip("no C++ compiler available")
    major, minor = torch.cuda.get_device_capability()
    target = tmp_path / "host_order_device_test"
    env = dict(os.environ, PATH=os.defpath + os.pathsep + os.environ.get("PATH", ""))
    build = subprocess.run(
        [str(nvcc), f"-ccbin={host_compiler}", "-std=c++17", "-O3", "--fmad=false",
         "-Xcompiler=-ffp-contract=off", f"-arch=sm_{major}{minor}",
         "-I", str(ROOT / "tenex" / "csrc" / "trajectory"),
         "-I", str(ROOT / "tests" / "native"),
         "-c", str(ROOT / "tests" / "native" / "host_order_device_test.cu"),
         "-o", str(target) + ".o"],
        env=env, capture_output=True, text=True, timeout=900,
    )
    assert build.returncode == 0, build.stdout + build.stderr
    # The host compiler links, with its own linker and C library (the linker that a toolkit of a Conda environment
    # brings can be older than the C library of the system).
    import runpy
    toolkit = cuda_home or Path(nvcc).resolve().parents[1]
    _, libraries = runpy.run_path(str(ROOT / "tenex" / "_cuda_toolkit.py"))["cuda_toolkit_paths"](toolkit)
    link = subprocess.run(
        [host_compiler, str(target) + ".o", "-o", str(target)]
        + [f"-L{directory}" for directory in libraries] + ["-lcudart_static", "-ldl", "-lrt", "-lpthread"],
        env=env, capture_output=True, text=True, timeout=300,
    )
    assert link.returncode == 0, link.stdout + link.stderr
    run = subprocess.run([str(target), "2000", "400"], capture_output=True, text=True,
                         timeout=1200)
    assert run.returncode == 0, run.stdout + run.stderr
    assert " 0 mismatches;" in run.stdout, run.stdout

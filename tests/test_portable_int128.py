"""Compiled checks of the 128-bit integers of tenex/csrc/portable_int128.h.

MSVC has no 128-bit integer type, so the code takes the classes U128 and I128 of portable_int128.h there (and in the
device code of nvcc with cl as host compiler). tests/native/portable_int128_check.cpp is compiled with the C++
compiler that builds the extension ($CXX, else c++) twice: with the built-in types and with TENEX_FORCE_NO_INT128
(the classes). The forced build compares every operation of the classes with the built-in types, and both builds
must print the same digest of the routines that use 128-bit integers or the bit scans of portable_int128.h (label
formatting and its decimal expansion, spline, cluster tree and curve arithmetic, the host sort order of the curves and
the 64-bit products of the canonical histogram TE). When nvcc is there, tests/native/portable_int128_check.cu is
built the same two ways (the forced build is the code that nvcc compiles with cl as host compiler, in host and device
code), and the host and one device thread must give one digest in both builds. The source tree is needed (marker
source_tree).
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CSRC = ROOT / "tenex" / "csrc"
SOURCE = ROOT / "tests" / "native" / "portable_int128_check.cpp"
CUDA_SOURCE = ROOT / "tests" / "native" / "portable_int128_check.cu"

pytestmark = pytest.mark.source_tree


def _compiler():
    candidate = os.environ.get("CXX") or shutil.which("c++") or shutil.which("g++")
    if candidate is None or not SOURCE.is_file() or not (CSRC / "portable_int128.h").is_file():
        pytest.skip("no C++ compiler or no source tree")
    return candidate


def _run(tmp_path, forced: bool) -> str:
    target = tmp_path / ("forced" if forced else "builtin")
    flags = ["-DTENEX_FORCE_NO_INT128"] if forced else []
    # (the system linker first, as the other compiled checks: a linker of another toolchain on PATH can miss the
    # private symbols of the system C library)
    environment = dict(os.environ, PATH=os.defpath + os.pathsep + os.environ.get("PATH", ""))
    build = subprocess.run([_compiler(), "-pthread", "-std=c++17", "-O2", "-ffp-contract=off", "-frounding-math",
                            *flags, "-I", str(CSRC), str(SOURCE), "-o", str(target)], env=environment,
                           capture_output=True, text=True, timeout=900)
    if build.returncode != 0:
        if "__int128" in build.stderr or "SIZEOF_INT128" in build.stderr:
            pytest.skip("the compiler has no 128-bit integer type to compare with")
        pytest.fail(build.stderr[-4000:])
    run = subprocess.run([str(target)], capture_output=True, text=True, timeout=600)
    assert run.returncode == 0, run.stdout + run.stderr
    return run.stdout.strip()


def test_portable_classes_match_the_builtin_types(tmp_path):
    builtin = _run(tmp_path, forced=False)
    forced = _run(tmp_path, forced=True)
    assert builtin.startswith("int128 1 mismatches 0 "), builtin
    assert forced.startswith("int128 0 mismatches 0 "), forced
    assert builtin.split("digest ")[1] == forced.split("digest ")[1]


def _nvcc():
    home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    candidates = [Path(home) / "bin" / "nvcc"] if home else []
    found = shutil.which("nvcc")
    if found:
        candidates.append(Path(found))
    for candidate in candidates:
        if candidate.is_file() and CUDA_SOURCE.is_file():
            return candidate
    pytest.skip("no nvcc or no source tree")


def _cuda_runtime_dirs(nvcc: Path) -> list[str]:
    root = nvcc.resolve().parent.parent
    return [str(path) for path in (root / "lib64", root / "targets" / "x86_64-linux" / "lib", root / "lib")
            if (path / "libcudart.so").exists()]


def _run_cuda(tmp_path, nvcc: Path, forced: bool) -> tuple[str, str, str]:
    target = tmp_path / ("cuda_forced" if forced else "cuda_builtin")
    flags = ["-DTENEX_FORCE_NO_INT128"] if forced else []
    environment = dict(os.environ, PATH=os.defpath + os.pathsep + os.environ.get("PATH", ""))
    compiled = None
    for architecture in (["-arch=native"], []):   # (no visible device: the default architecture, host digest only)
        compiled = subprocess.run([str(nvcc), "-std=c++17", "-O2", "--fmad=false", "--expt-relaxed-constexpr",
                                   *architecture, *flags, "-I", str(CSRC), "-c", str(CUDA_SOURCE), "-o",
                                   str(target) + ".o"], capture_output=True, text=True, timeout=900)
        if compiled.returncode == 0:
            break
    if compiled.returncode != 0:
        pytest.fail(compiled.stderr[-4000:])
    libraries = _cuda_runtime_dirs(nvcc)
    if not libraries:
        pytest.skip("no CUDA runtime library next to nvcc")
    # (the system linker first, as in _run)
    linked = subprocess.run([_compiler(), str(target) + ".o", *[f"-L{d}" for d in libraries],
                             *[f"-Wl,-rpath,{d}" for d in libraries], "-lcudart", "-o", str(target)],
                            env=environment, capture_output=True, text=True, timeout=300)
    if linked.returncode != 0:
        pytest.fail(linked.stderr[-4000:])
    run = subprocess.run([str(target)], capture_output=True, text=True, timeout=600)
    assert run.returncode == 0, run.stdout + run.stderr
    fields = run.stdout.split()
    assert fields[0] == "int128" and fields[2] == "host" and fields[4] == "device", run.stdout
    return fields[1], fields[3], fields[5]


def test_portable_classes_in_cuda_code(tmp_path):
    nvcc = _nvcc()
    builtin = _run_cuda(tmp_path, nvcc, forced=False)
    forced = _run_cuda(tmp_path, nvcc, forced=True)
    assert forced[0] == "0", forced
    assert builtin[1] == forced[1], (builtin, forced)
    for build in (builtin, forced):
        if build[2] != "none":
            assert build[2] == build[1], build

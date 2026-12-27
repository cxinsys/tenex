"""Pieces of the native OpenBLAS 0.3.33 reproduction used by the exact Monocle 3 path.

SimplePPT forms its m x K products in row tiles with ``tnx_ob033::dgemm_nn_part`` and
inverts its K x K matrix with ``tnx_ob033::dgesv_threads``. The compiled check
(tests/native/dgemm_parts_test.cpp) assembles products from row, column and K-panel
pieces and solves with 1 to 4 worker threads, and compares every element bit for bit
with the full ``dgemm`` and ``dgesv`` calls.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.source_tree
def test_dgemm_pieces_and_threaded_dgesv_match_full_calls(tmp_path):
    compiler = os.environ.get("CXX") or shutil.which("c++") or shutil.which("g++")
    if compiler is None:
        pytest.skip("no C++ compiler available")
    csrc = ROOT / "tenex" / "csrc"
    blas = csrc / "openblas_native" / "src"
    sources = [ROOT / "tests" / "native" / "dgemm_parts_test.cpp"]
    sources += [blas / name for name in (
        "ob033_level1.cpp", "ob033_level2.cpp", "ob033_level3.cpp", "ob033_lapack.cpp",
        "ob033_api.cpp", "ob033_simd_scalar.cpp", "ob033_simd_avx2.cpp", "ob033_simd_avx512.cpp",
        "ob_variants.cpp", "ob_blas_extra.cpp", "ob_lapack_aux.cpp", "ob_lapack_householder.cpp",
        "ob_lapack_bdsdc.cpp", "ob_lapack_gesdd.cpp")]
    target = tmp_path / "dgemm_parts_test"
    env = dict(os.environ, PATH=os.defpath + os.pathsep + os.environ.get("PATH", ""))
    flags = ["-pthread", "-std=c++17", "-O2", "-ffp-contract=off", "-frounding-math"]
    build = subprocess.run([compiler, *flags, "-fopenmp", "-I", str(csrc), *map(str, sources),
                            "-o", str(target)], env=env, capture_output=True, text=True, timeout=900)
    if build.returncode != 0:
        # Without OpenMP the worker loops run on one thread; the pieces are still checked.
        build = subprocess.run([compiler, *flags, "-I", str(csrc), *map(str, sources), "-o", str(target)],
                               env=env, capture_output=True, text=True, timeout=900)
    assert build.returncode == 0, build.stderr
    run = subprocess.run([str(target), "40", "20261113"], capture_output=True, text=True, timeout=900,
                         env=dict(env, OMP_NUM_THREADS="4"))
    assert run.returncode == 0, run.stdout + run.stderr
    assert "TOTAL 0 mismatches" in run.stdout, run.stdout


@pytest.mark.source_tree
def test_zero_skipping_dgesv_matches_dgesv(tmp_path):
    # tnx_ob033::dgesv_zero_skipping on tree Laplacians plus a diagonal (the SimplePPT
    # systems), sparse matrices with row swaps and zero diagonals, a singular and a dense
    # matrix: the same pivots, info and non-zero values as dgesv (zeros may differ in sign).
    compiler = os.environ.get("CXX") or shutil.which("c++") or shutil.which("g++")
    if compiler is None:
        pytest.skip("no C++ compiler available")
    csrc = ROOT / "tenex" / "csrc"
    blas = csrc / "openblas_native" / "src"
    sources = [ROOT / "tests" / "native" / "dgesv_zero_skipping_test.cpp"]
    sources += [blas / name for name in (
        "ob033_level1.cpp", "ob033_level2.cpp", "ob033_level3.cpp", "ob033_lapack.cpp",
        "ob033_api.cpp", "ob033_simd_scalar.cpp", "ob033_simd_avx2.cpp", "ob033_simd_avx512.cpp",
        "ob_variants.cpp", "ob_blas_extra.cpp", "ob_lapack_aux.cpp", "ob_lapack_householder.cpp",
        "ob_lapack_bdsdc.cpp", "ob_lapack_gesdd.cpp")]
    target = tmp_path / "dgesv_zero_skipping_test"
    env = dict(os.environ, PATH=os.defpath + os.pathsep + os.environ.get("PATH", ""))
    flags = ["-pthread", "-std=c++17", "-O2", "-ffp-contract=off", "-frounding-math"]
    build = subprocess.run([compiler, *flags, "-fopenmp", "-I", str(csrc), *map(str, sources),
                            "-o", str(target)], env=env, capture_output=True, text=True, timeout=900)
    if build.returncode != 0:
        build = subprocess.run([compiler, *flags, "-I", str(csrc), *map(str, sources), "-o", str(target)],
                               env=env, capture_output=True, text=True, timeout=900)
    assert build.returncode == 0, build.stderr
    run = subprocess.run([str(target), "20261113"], capture_output=True, text=True, timeout=900,
                         env=dict(env, OMP_NUM_THREADS="4"))
    assert run.returncode == 0, run.stdout + run.stderr
    assert "TOTAL 0 mismatches" in run.stdout, run.stdout
    assert "replayed 0\n" not in run.stdout


# Shapes of the DGESDD paths 3, 5, 3t and 5t: up to 128 (unblocked) and above it (blocked QR, LQ and
# bidiagonalisation), K sums over several DGEMM blocks of Q = 512, and DTRMM row blocks of GEMM_P = 512
# with 8-, 4-, 2- and 1-row tails.
_DGESDD_SHAPES = ((60, 40), (129, 129), (200, 150), (150, 200), (1000, 130), (130, 1000), (300, 250),
                  (2000, 300), (300, 2000), (513, 513), (517, 700), (700, 517), (800, 800), (1030, 1030),
                  (1100, 1200), (1200, 1100), (3000, 700), (700, 3000), (129, 5000), (5000, 129), (2049, 600))


@pytest.mark.source_tree
@pytest.mark.parametrize("instruction_set", ["avx512", "avx2", "scalar"])
def test_native_dgesdd_matches_the_reference_openblas(tmp_path, request, instruction_set):
    """The native DGESDD (JOBZ = 'S') of every path and size against DGESDD of the conda-forge OpenBLAS 0.3.34 of
    the Slingshot reference (the option --reference-openblas: the path of its libopenblasp-r0.3.34.so) on a CPU on which
    that library runs its SkylakeX kernels with the blocking of the reference system (an AMD CPU with AVX-512,
    such as the RTX PRO 6000 host): the singular values and both vector sets bit for bit, with the native kernels
    of each instruction set."""
    library = request.config.getoption("reference_openblas", default=None)
    if not library or not Path(library).is_file():
        pytest.skip("give --reference-openblas=<the libopenblasp-r0.3.34.so of the Slingshot reference>")
    compiler = os.environ.get("CXX") or shutil.which("c++") or shutil.which("g++")
    if compiler is None:
        pytest.skip("no C++ compiler available")
    csrc = ROOT / "tenex" / "csrc"
    blas = csrc / "openblas_native" / "src"
    sources = [ROOT / "tests" / "native" / "dgesdd_native_test.cpp"]
    sources += [blas / name for name in (
        "ob033_level1.cpp", "ob033_level2.cpp", "ob033_level3.cpp", "ob033_lapack.cpp",
        "ob033_api.cpp", "ob033_simd_scalar.cpp", "ob033_simd_avx2.cpp", "ob033_simd_avx512.cpp",
        "ob_variants.cpp", "ob_blas_extra.cpp", "ob_lapack_aux.cpp", "ob_lapack_householder.cpp",
        "ob_lapack_bdsdc.cpp", "ob_lapack_gesdd.cpp")]
    target = tmp_path / "dgesdd_native_test"
    env = dict(os.environ, PATH=os.defpath + os.pathsep + os.environ.get("PATH", ""))
    build = subprocess.run([compiler, "-pthread", "-std=c++17", "-O2", "-ffp-contract=off", "-frounding-math",
                            "-I", str(csrc), *map(str, sources), "-o", str(target), "-ldl"],
                           env=env, capture_output=True, text=True, timeout=900)
    assert build.returncode == 0, build.stderr
    shapes = [str(value) for shape in _DGESDD_SHAPES for value in shape]
    run = subprocess.run([str(target), instruction_set, library, *shapes], capture_output=True, text=True,
                         timeout=1800, env=dict(env, OMP_NUM_THREADS="1"))
    if run.returncode != 0 and "unsupported instruction set" in run.stderr:
        pytest.skip(f"this CPU has no {instruction_set}")
    core = run.stdout.splitlines()[0].split(" core ")[-1] if run.stdout else "unknown"
    if run.returncode == 3:
        pytest.skip(f"the reference library runs its {core} kernels on this CPU")
    assert run.returncode == 0, run.stdout + run.stderr
    cpu = Path("/proc/cpuinfo").read_text() if Path("/proc/cpuinfo").is_file() else ""
    if "AuthenticAMD" not in cpu:
        # (OpenBLAS takes the DGEMM blocking of the reference, P = Q = 512, on an AMD CPU with AVX-512 only)
        pytest.skip(f"the reference library runs its {core} kernels with another blocking on this CPU")
    assert "TOTAL 0 mismatches" in run.stdout, run.stdout

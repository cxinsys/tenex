"""First principal component of a single-cluster Slingshot lineage on CUDA.

The CUDA path evaluates the shared code of tenex/csrc/slingshot_pc1/ on the device; the
CPU path runs the OpenBLAS 0.3.34 reproduction with its lapack-netlib (tnx_ob034::dgesdd). Both
give the same bits for min(rows, columns) <= 128. The compiled check compares the shared
code on the host with that reproduction on random and structured inputs of the four
DGESDD paths.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

tp = pytest.importorskip("tenex.pseudotime")
ROOT = Path(__file__).resolve().parents[1]
CUDA = torch.cuda.is_available()


@pytest.fixture(scope="module")
def native_ext():
    from tenex.pseudotime._ext import ext as load

    return load()


def _bits(value):
    array = value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else np.asarray(value)
    return np.ascontiguousarray(array, dtype=np.float64).view(np.uint64)


def _rows(shape, kind, seed=17):
    rng = np.random.default_rng(seed)
    n, p = shape
    if kind == "gaussian":
        return rng.normal(size=shape)
    if kind == "integers":
        x = rng.integers(-2, 3, size=shape).astype(np.float64)
        if p > 1:
            x[:, p // 2] = 0.0
        return x
    if kind == "low_rank":
        return rng.normal(size=(n, 2)) @ rng.normal(size=(2, p))
    if kind == "tiny":
        return 1e-300 * rng.normal(size=shape)
    if kind == "huge":
        return 1e290 * rng.normal(size=shape)
    if kind == "constant_column":
        x = rng.normal(size=shape)
        x[:, 0] = 3.25
        return x
    if kind == "duplicates":
        base = rng.normal(size=(min(n, 3), p))
        return base[np.arange(n) % base.shape[0]]
    t = np.linspace(0.0, 4.0, n)[:, None]
    return np.sin(t * (1.0 + 0.1 * np.arange(p))) + 0.05 * rng.normal(size=shape) + 10.0 * np.arange(p)


SHAPES = [(2, 1), (3, 1), (5, 2), (17, 1), (80, 3), (200, 3), (1000, 10), (3000, 50),
          (300, 128), (234, 128), (233, 128), (128, 128), (200, 117), (2, 5), (3, 7),
          (10, 100), (40, 2000), (128, 600), (128, 233), (128, 234), (100, 150), (7, 12),
          (12, 7)]
KINDS = ["gaussian", "integers", "low_rank", "tiny", "huge", "constant_column",
         "duplicates", "trajectory"]


@pytest.mark.source_tree
def test_shared_pc1_code_matches_host_modules(tmp_path):
    compiler = os.environ.get("CXX") or shutil.which("c++") or shutil.which("g++")
    if compiler is None:
        pytest.skip("no C++ compiler available")
    csrc = ROOT / "tenex" / "csrc"
    blas = csrc / "openblas_native" / "src"
    sources = [ROOT / "tests" / "native" / "pc1_shared_test.cpp"]
    sources += [blas / name for name in (
        "ob033_level1.cpp", "ob033_level2.cpp", "ob033_level3.cpp", "ob033_lapack.cpp",
        "ob033_api.cpp", "ob033_simd_scalar.cpp", "ob033_simd_avx2.cpp", "ob033_simd_avx512.cpp",
        "ob_variants.cpp", "ob_blas_extra.cpp", "ob_lapack_aux.cpp", "ob_lapack_householder.cpp",
        "ob_lapack_bdsdc.cpp", "ob_lapack_gesdd.cpp")]
    target = tmp_path / "pc1_shared_test"
    env = dict(os.environ, PATH=os.defpath + os.pathsep + os.environ.get("PATH", ""))
    build = subprocess.run(
        [compiler, "-pthread", "-std=c++17", "-O2", "-ffp-contract=off", "-frounding-math",
         "-I", str(csrc), *map(str, sources), "-o", str(target)],
        env=env, capture_output=True, text=True, timeout=900,
    )
    assert build.returncode == 0, build.stderr
    run = subprocess.run([str(target), "600", "1200", "20261018", "2000"], capture_output=True,
                         text=True, timeout=1800)
    assert run.returncode == 0, run.stdout + run.stderr
    assert "TOTAL 0 mismatches" in run.stdout, run.stdout


@pytest.mark.skipif(not CUDA, reason="CUDA is unavailable")
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("shape", SHAPES)
def test_cuda_principal_component_equals_cpu(native_ext, shape, kind):
    x = _rows(shape, kind)
    cpu = native_ext.slingshot_principal_component_native(torch.as_tensor(x), True)
    cuda = native_ext.slingshot_principal_component_native(torch.as_tensor(x, device="cuda"), True)
    assert all(value.device.type == "cuda" for value in cuda)
    for name, left, right in zip(("sdev", "loading", "singular values", "vt"), cpu, cuda):
        assert tuple(left.shape) == tuple(right.shape), name
        assert np.array_equal(_bits(left), _bits(right)), name


@pytest.mark.skipif(not CUDA, reason="CUDA is unavailable")
def test_cuda_principal_component_rejects_nonfinite_rows(native_ext):
    x = np.random.default_rng(3).normal(size=(30, 4))
    x[4, 2] = np.inf
    for device in ("cpu", "cuda"):
        with pytest.raises(RuntimeError, match="coordinates must be finite"):
            native_ext.slingshot_principal_component_native(torch.as_tensor(x, device=device), False)


@pytest.mark.skipif(not CUDA, reason="CUDA is unavailable")
@pytest.mark.parametrize("shape", [(400, 4), (60, 150), (90, 120)])
def test_single_cluster_slingshot_cuda_equals_cpu(shape):
    x = _rows(shape, "trajectory", seed=5)
    labels = np.array(["c"] * shape[0], dtype=object)
    options = dict(start_cluster="c", approx_points=40, max_iterations=2, return_result=True)
    cpu = tp.slingshot(x, labels, device="cpu", **options)
    cuda = tp.slingshot(x, labels, device="cuda", **options)
    assert np.array_equal(_bits(cpu.pseudotime), _bits(cuda.pseudotime))
    assert np.array_equal(_bits(cpu.curves[0].s), _bits(cuda.curves[0].s))


@pytest.mark.source_tree
def test_cuda_principal_component_reads_back_only_its_status_record():
    source = (ROOT / "tenex" / "csrc" / "slingshot_pc1" / "pc1_cuda.cu").read_text()
    kernels = (ROOT / "tenex" / "csrc" / "slingshot_pc1" / "pc1_device.cuh").read_text()
    assert source.count("torch::kCPU") == 1
    assert "dtype(torch::kInt32)).to(torch::kCPU)" in source
    for text in (source, kernels):
        for forbidden in ("cudaMemcpy", ".item<", "dgesdd(", "linalg_svd"):
            assert forbidden not in text

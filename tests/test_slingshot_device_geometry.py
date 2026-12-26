"""Cluster distances, cluster graph and curve-stage scalars of Slingshot on CUDA.

The CPU and CUDA paths evaluate the same code (tenex/csrc/slingshot_geometry/), so every
output must be equal bit for bit. The compiled check compares that code on the host with
the host modules it follows (the OpenBLAS 0.3.34 reproduction and the cluster tree
module) on random inputs.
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
    if array.dtype.kind == "f":
        return np.ascontiguousarray(array, dtype=np.float64).view(np.uint64)
    return np.ascontiguousarray(array)


def _assert_same(cpu, cuda, name):
    left, right = _bits(cpu), _bits(cuda)
    assert left.shape == right.shape, name
    assert np.array_equal(left, right), name


def _clusters(seed, k=6, per=18, d=4, spread=0.5, singular=False):
    rng = np.random.default_rng(seed)
    centers = np.cumsum(rng.normal(0.0, 3.0, size=(k, d)), axis=0)
    rows, labels = [], []
    for cluster in range(k):
        noise = rng.normal(0.0, spread, size=(per, d))
        if singular and cluster % 2 == 0:
            noise[:, -1] = noise[:, 0]
        rows.append(centers[cluster] + noise)
        labels.extend([cluster] * per)
    return np.vstack(rows), np.asarray(labels, dtype=np.int64)


@pytest.mark.source_tree
def test_shared_geometry_code_matches_host_modules(tmp_path):
    compiler = os.environ.get("CXX") or shutil.which("c++") or shutil.which("g++")
    if compiler is None:
        pytest.skip("no C++ compiler available")
    csrc = ROOT / "tenex" / "csrc"
    blas = csrc / "openblas_native" / "src"
    sources = [ROOT / "tests" / "native" / "geometry_shared_test.cpp",
               csrc / "trajectory" / "cluster_tree" / "cluster_tree.cpp"]
    sources += [blas / name for name in (
        "ob033_level1.cpp", "ob033_level2.cpp", "ob033_level3.cpp", "ob033_lapack.cpp",
        "ob033_api.cpp", "ob033_simd_scalar.cpp", "ob033_simd_avx2.cpp", "ob033_simd_avx512.cpp",
        "ob_variants.cpp", "ob_blas_extra.cpp", "ob_lapack_aux.cpp", "ob_lapack_householder.cpp",
        "ob_lapack_bdsdc.cpp", "ob_lapack_gesdd.cpp")]
    target = tmp_path / "geometry_shared_test"
    env = dict(os.environ, PATH=os.defpath + os.pathsep + os.environ.get("PATH", ""))
    build = subprocess.run(
        [compiler, "-pthread", "-std=c++17", "-O2", "-ffp-contract=off", "-frounding-math",
         "-I", str(csrc), *map(str, sources), "-o", str(target)],
        env=env, capture_output=True, text=True, timeout=900,
    )
    assert build.returncode == 0, build.stderr
    run = subprocess.run([str(target), "2000", "8000", "20261017"], capture_output=True,
                         text=True, timeout=900)
    assert run.returncode == 0, run.stdout + run.stderr
    assert "TOTAL 0 mismatches" in run.stdout, run.stdout


@pytest.mark.skipif(not CUDA, reason="CUDA is unavailable")
@pytest.mark.parametrize("policy", [0, 1])
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_cluster_geometry_cuda_equals_cpu(native_ext, policy, seed):
    x, labels = _clusters(seed, singular=policy == 1)
    results = []
    for device in ("cpu", "cuda"):
        results.append(native_ext.slingshot_cluster_geometry_native(
            torch.as_tensor(x, device=device), torch.as_tensor(labels, device=device),
            int(labels.max()) + 1, policy))
    for index, name in enumerate(("centers", "counts", "raw", "floored", "reciprocal",
                                  "regularized", "rule")):
        _assert_same(results[0][index], results[1][index], name)
    if policy == 1:
        assert bool(results[0][5].any())


@pytest.mark.skipif(not CUDA, reason="CUDA is unavailable")
def test_reference_solve_pair_order_on_cuda(native_ext):
    """Pairs are reported in the order of the host loop: the first failing pair raises."""
    x, labels = _clusters(4, k=4, per=3, d=5)
    for device in ("cpu", "cuda"):
        with pytest.raises(RuntimeError, match="Slingshot reference covariance"):
            native_ext.slingshot_cluster_geometry_native(
                torch.as_tensor(x, device=device), torch.as_tensor(labels, device=device),
                4, 0)


# (seed, dimension) inputs of _sixty_clusters in which the CUDA reciprocal condition numbers of 1 to 7 pairs
# differed from the CPU before the sign fix of the condition estimate (sm_75 and sm_89).
SIXTY_CLUSTER_CASES = [(1, 6), (2, 5), (2, 12), (4, 8), (6, 4), (11, 5)]


def _distances(native_ext, centers, covariance, device, kind=0, full=False):
    return native_ext.slingshot_cluster_distances_native(
        torch.as_tensor(centers, device=device), torch.as_tensor(covariance, device=device),
        torch.full((centers.shape[0],), 10, dtype=torch.int64, device=device), full, kind)


def _assert_distances_same(native_ext, centers, covariance, name, kind=0, full=False):
    cpu = _distances(native_ext, centers, covariance, "cpu", kind, full)
    cuda = _distances(native_ext, centers, covariance, "cuda", kind, full)
    assert all(value.is_cuda for value in cuda)
    for index, label in enumerate(("raw", "floored", "reciprocal", "regularized")):
        _assert_same(cpu[index], cuda[index], f"{name} {label}")


@pytest.mark.skipif(not CUDA, reason="CUDA is unavailable")
def test_reference_solve_sign_cases_cuda_equals_cpu(native_ext):
    """Pairs whose reciprocal condition number once differed on CUDA (the device stored a wrong sign of the
    DLACN2 estimator, so the estimate stopped one step early). Each case is one pair of 60 generated clusters
    (dimension 5 and 12), given as two clusters with centers (0, delta) and covariances (0, S)."""
    cases = np.load(ROOT / "tests" / "data" / "slingshot_sign_cases.npz")
    names = sorted(name[2:] for name in cases.files if name.startswith("S_"))
    assert names
    for name in names:
        matrix, delta = cases["S_" + name], cases["delta_" + name]
        d = delta.size
        centers = np.stack([np.zeros(d), delta])
        covariance = np.stack([np.zeros((d, d)), matrix])
        _assert_distances_same(native_ext, centers, covariance, name)


def _sixty_clusters(seed, d, k=60):
    """Centers and covariances of k clusters; the covariances are accumulated element by element (no BLAS),
    so every host builds the same bits."""
    rng = np.random.default_rng([20261113, seed, d])
    centers = rng.standard_normal((k, d))
    a = rng.standard_normal((k, d, d))
    covariance = np.zeros((k, d, d))
    for column in range(d):
        covariance = covariance + a[:, :, column][:, :, None] * a[:, :, column][:, None, :]
    return centers, covariance / d + 1e-3 * np.eye(d)


@pytest.mark.skipif(not CUDA, reason="CUDA is unavailable")
@pytest.mark.parametrize("seed, d", SIXTY_CLUSTER_CASES)
def test_cluster_distances_sixty_clusters_cuda_equals_cpu(native_ext, seed, d):
    """All 1,770 pairs of 60 clusters: reference solve, and regularized policy with full covariances."""
    centers, covariance = _sixty_clusters(seed, d)
    _assert_distances_same(native_ext, centers, covariance, f"seed {seed} d {d} reference", 0)
    _assert_distances_same(native_ext, centers, covariance, f"seed {seed} d {d} regularized", 1, True)


OPTION_CASES = [
    {},
    {"end_cluster": ["5"]},
    {"end_cluster": ["2", "5"]},
    {"omega": True},
    {"omega": 4.0},
    {"omega": True, "end_cluster": ["5"]},
    {"dist_method": "scaled.diag"},
    {"dist_method": "scaled.full"},
    {"dist_method": "simple"},
    {"dist_method": "simple", "use_median": True},
    {"singular_policy": "regularized"},
    {"approx_points": False},
    {"shrink": 0.5, "stretch": 1.0},
]


@pytest.mark.skipif(not CUDA, reason="CUDA is unavailable")
@pytest.mark.parametrize("options", OPTION_CASES, ids=[str(case) for case in OPTION_CASES])
def test_slingshot_options_cuda_equals_cpu(options):
    x, labels = _clusters(11, k=6, per=30, d=3)
    names = np.asarray([str(label) for label in labels])
    results = {}
    for device in ("cpu", "cuda"):
        arguments = {"start_cluster": "0", "approx_points": 40, "max_iterations": 3,
                     "device": device, "return_details": True}
        arguments.update(options)
        results[device] = tp.slingshot(x, names, **arguments)
    cpu_pt, cpu = results["cpu"]
    cuda_pt, cuda = results["cuda"]
    _assert_same(cpu_pt, cuda_pt, "pseudotime")
    for key in ("weights", "curves", "raw_pseudotime", "squared_projection_distances",
                "mst_edges", "mst_gains", "lineage_cluster_codes", "lineage_lengths",
                "raw_cluster_distances", "cluster_distances", "topology_distances",
                "reciprocal_condition_numbers", "regularized_cluster_pairs",
                "averaged_pseudotime", "probability_weights"):
        _assert_same(cpu[key], cuda[key], key)


@pytest.mark.skipif(not CUDA, reason="CUDA is unavailable")
def test_dense_membership_cuda_equals_cpu():
    x, labels = _clusters(21, k=4, per=25, d=3)
    membership = np.zeros((len(labels), 4))
    membership[np.arange(len(labels)), labels] = 0.8
    membership[np.arange(len(labels)), (labels + 1) % 4] = 0.2
    results = {}
    for device in ("cpu", "cuda"):
        results[device] = tp.slingshot(x, membership, start_cluster=1, approx_points=30,
                                       max_iterations=2, device=device, return_details=True)
    _assert_same(results["cpu"][0], results["cuda"][0], "pseudotime")
    for key in ("weights", "curves", "mst_edges", "cluster_distances",
                "reciprocal_condition_numbers"):
        _assert_same(results["cpu"][1][key], results["cuda"][1][key], key)


@pytest.mark.skipif(not CUDA, reason="CUDA is unavailable")
def test_endpoint_failure_message_cuda_equals_cpu():
    x, labels = _clusters(5, k=3, per=10, d=2)
    names = np.asarray([str(label) for label in labels])
    messages = []
    for device in ("cpu", "cuda"):
        with pytest.raises(RuntimeError) as error:
            tp.slingshot(x, names, start_cluster="0", end_cluster=["0", "1", "2"],
                         device=device)
        messages.append(str(error.value).splitlines()[0])
    assert messages[0] == messages[1]

"""Explicit reference settings of the exact kNN, the single-call DPT details,
and the PAGA details flag.

The settings contract covers sort_variant, the extended ddot names and the
value checks. The DPT and PAGA computation runs through dpt_core with the
Arnaud eigsh replay on every device.
"""
import os
import subprocess
from pathlib import Path
import sys
import textwrap

import numpy as np
import pytest
import torch

tp = pytest.importorskip("tenex.pseudotime")
from tenex.pseudotime._ext import ext as _ext  # noqa: E402
from tenex.pseudotime._knn import _ddot_kernel_code  # noqa: E402
from tenex.pseudotime._knn import sklearn_parallel_config  # noqa: E402

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
# (the settings of the kNN of DPT and PAGA, whose worker count is knn_threads there, and n_threads, the workers of the
# UMAP reductions)
EXPLICIT = {"ddot_kernel": "skylakex", "knn_threads": 1, "chunk_size": 256, "strategy": "parallel_on_Y",
            "sort_variant": 1, "n_threads": 1}
# (the same kNN settings for the step functions, whose worker count is n_threads)
KNN = {"ddot_kernel": "skylakex", "n_threads": 1, "chunk_size": 256, "strategy": "parallel_on_Y", "sort_variant": 1}
STAGES = ("knn", "scanpy_post", "smooth_knn", "fuzzy_graph", "transitions_sym", "symmetric_eigen_arnaud",
          "symmetric_eigen_native", "components", "dpt")


@pytest.fixture(scope="module")
def ext():
    return _ext()


def _curve(n=300, d=10, seed=23, dtype=np.float32):
    rng = np.random.default_rng(seed)
    s = np.sort(rng.uniform(0, 1, n))
    basis = rng.normal(size=(3, d))
    x = np.stack([s, np.sin(5 * s), s ** 2], 1) @ basis + rng.normal(scale=0.05, size=(n, d))
    return x.astype(dtype)


def _bits(a):
    a = np.ascontiguousarray(a)
    return a.view({8: np.uint64, 4: np.uint32}[a.dtype.itemsize]) if a.dtype.kind == "f" else a


def test_ddot_kernel_names_and_rejection():
    # family (bit 0) | tail << 1, the codes of _blas
    names = {"skylakex": 0, "haswell": 1, "skylakex_scalar": 2, "haswell_scalar": 3,
             "skylakex_vectorized": 4, "haswell_vectorized": 5}
    for name, code in names.items():
        assert _ddot_kernel_code(name) == code
    for bad in ("bogus", "SkylakeX"):
        with pytest.raises(ValueError, match="ddot_kernel"):
            _ddot_kernel_code(bad)
    for bad in (0, b"skylakex"):
        with pytest.raises(TypeError, match="ddot_kernel"):
            _ddot_kernel_code(bad)


def test_parallel_config_validates_explicit_values():
    assert sklearn_parallel_config(5000, n_threads=1, chunk_size=256, strategy="auto",
                                   sort_variant=0) == (False, 1, 256, 0)
    assert sklearn_parallel_config(100, n_threads=np.int64(2), chunk_size=64, strategy="parallel_on_X",
                                   sort_variant=1) == (False, 2, 64, 1)
    # A wrong type raises TypeError, a value outside the accepted ones ValueError.
    bad = [(dict(n_threads=True), TypeError), (dict(n_threads=0), ValueError),
           (dict(n_threads=2.0), TypeError), (dict(chunk_size=0), ValueError),
           (dict(chunk_size=True), TypeError), (dict(sort_variant=2), ValueError),
           (dict(sort_variant=True), TypeError), (dict(strategy="bogus"), ValueError),
           (dict(strategy="parallel_on_y"), ValueError), (dict(strategy=1), TypeError)]
    for override, error in bad:
        settings = dict(n_threads=1, chunk_size=256, strategy="auto", sort_variant=1)
        settings.update(override)
        with pytest.raises(error):
            sklearn_parallel_config(1000, **settings)


@pytest.mark.parametrize("device", DEVICES)
def test_dpt_details_come_from_one_native_call(ext, device, monkeypatch):
    X = _curve()
    calls = {}
    for name in STAGES + ("dpt_pipeline_details_native",):
        original = getattr(ext, name)

        def counted(*args, _name=name, _f=original, **kwargs):
            calls[_name] = calls.get(_name, 0) + 1
            return _f(*args, **kwargs)
        monkeypatch.setattr(ext, name, counted)
    pt, details = tp.dpt(X, 0, device=device, return_details=True, **EXPLICIT)
    assert calls == {"dpt_pipeline_details_native": 1}
    monkeypatch.undo()
    assert sorted(details) == ["connectivities", "eigenvalues", "eigenvectors", "knn_distances",
                               "knn_indices", "transitions_sym"]
    assert details["connectivities"].layout == torch.sparse_csr
    assert details["transitions_sym"].layout == torch.sparse_csr
    assert {t.device.type for t in details.values()} == {torch.device(device).type}
    plain = tp.dpt(X, 0, device=device, **EXPLICIT)
    assert torch.equal(plain.cpu(), pt.cpu())

    # The same tensors as the staged building blocks.
    idx, dist = tp.steps.scanpy_neighbors(X, 15, device=device, **KNN)
    conn = tp.steps.umap_connectivities(idx, dist, n_neighbors=15, n_threads=1)
    T = tp.steps.transitions_sym(conn)
    evals, evecs = tp.steps.diffusion_map(T, 15, random_state=0)
    staged = {"knn_indices": idx, "knn_distances": dist, "eigenvalues": evals, "eigenvectors": evecs}
    for key, value in staged.items():
        assert np.array_equal(_bits(details[key].cpu().numpy()), _bits(value.cpu().numpy())), key
    for key, value in (("connectivities", conn), ("transitions_sym", T)):
        got = details[key]
        for a, b in ((got.crow_indices(), value.crow_indices()), (got.col_indices(), value.col_indices()),
                     (got.values(), value.values())):
            assert np.array_equal(_bits(a.cpu().numpy()), _bits(b.cpu().numpy())), key
    pt_staged = tp.steps.dpt_from_diffmap(evals, evecs, 0, 10, conn)
    assert np.array_equal(_bits(pt.cpu().numpy()), _bits(pt_staged.cpu().numpy()))


@pytest.mark.parametrize("device", DEVICES)
def test_paga_without_details_returns_only_the_pseudotime(ext, device):
    X = _curve(seed=29)
    clusters = np.arange(len(X), dtype=np.int64) % 5
    plain = tp.paga(X, clusters, 0, device=device, **EXPLICIT)
    assert isinstance(plain, torch.Tensor) and plain.dtype == torch.float32
    staged, details = tp.paga(X, clusters, 0, device=device, return_details=True, **EXPLICIT)
    assert torch.equal(plain.cpu(), staged.cpu())
    assert details["cluster_connectivities"].shape == (5, 5)
    # the cluster graph is still built without details: Scanpy's failure stays
    with pytest.raises(ValueError, match="two different clusters"):
        tp.paga(X, np.zeros(len(X), dtype=np.int64), 0, device=device, **EXPLICIT)


@pytest.mark.parametrize("device", DEVICES)
def test_n_threads_zero_is_the_default_and_negative_is_rejected(ext, device):
    X = _curve(seed=31)
    clusters = np.arange(len(X), dtype=np.int64) % 4
    settings = {k: v for k, v in EXPLICIT.items() if k != "n_threads"}
    for fn in (lambda **kw: tp.dpt(X, 0, device=device, **kw),
               lambda **kw: tp.paga(X, clusters, 0, device=device, **kw)):
        assert torch.equal(fn(n_threads=0, **settings).cpu(), fn(n_threads=None, **settings).cpu())
        with pytest.raises(ValueError, match="n_threads"):
            fn(n_threads=-1, **settings)
        # (the worker count of the kNN is knn_threads there; zero workers are refused)
        with pytest.raises(ValueError, match="knn_threads"):
            fn(**dict(settings, knn_threads=0))
    dist = torch.ones(8, 3, device=device)
    with pytest.raises(ValueError, match="n_threads"):
        ext.smooth_knn(dist, 1.0, 64, 1.0, True, 0)


def _child_environment():
    """Environment of a child interpreter that imports the tenex of this test session: its
    folder first on the import path (the child runs in an empty folder, so the current folder
    holds no other tenex)."""
    import tenex
    environment = os.environ.copy()
    root = str(Path(tenex.__file__).resolve().parents[1])
    environment["PYTHONPATH"] = os.pathsep.join(
        [root] + ([environment["PYTHONPATH"]] if environment.get("PYTHONPATH") else []))
    return environment


def test_explicit_settings_import_no_reference_library(tmp_path):
    program = textwrap.dedent(f"""
        import builtins, importlib.abc, os, pathlib, sys
        denied = {{"scipy", "sklearn", "numba", "joblib", "threadpoolctl"}}
        attempts = []
        original = builtins.__import__
        def guarded(name, globals=None, locals=None, fromlist=(), level=0):
            if level == 0 and name.split(".")[0] in denied:
                attempts.append(name)
                raise ImportError(name)
            return original(name, globals, locals, fromlist, level)
        builtins.__import__ = guarded
        class Finder(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split(".")[0] in denied:
                    attempts.append(fullname)
                    raise ImportError(fullname)
        sys.meta_path.insert(0, Finder())
        import numpy as np, torch
        import tenex, tenex.pseudotime as tp
        assert str(pathlib.Path(tenex.__file__).resolve()) == sys.argv[1]
        rng = np.random.default_rng(3)
        X = rng.normal(size=(150, 8)).astype(np.float32)
        clusters = np.arange(150) % 3
        settings = {EXPLICIT!r}
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            tp.dpt(X, 0, device=device, **settings)
            tp.dpt(X, 0, device=device, return_details=True, **settings)
            tp.paga(X, clusters, 0, device=device, **settings)
            tp.paga(X, clusters, 0, device=device, return_details=True, **settings)
        loaded = sorted(m for m in sys.modules if m.split(".")[0] in denied)
        assert not attempts and not loaded, (attempts, loaded)
        print("ok", len(devices))
    """)
    import tenex
    completed = subprocess.run([sys.executable, "-c", program, str(Path(tenex.__file__).resolve())],
                               capture_output=True, text=True, env=_child_environment(), cwd=tmp_path, timeout=900)
    assert completed.returncode == 0, completed.stderr[-2000:]
    assert completed.stdout.strip().startswith("ok")

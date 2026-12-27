"""Failures must not substitute a build, numerical profile or implementation."""
import builtins
import importlib
import sys
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pytest


def _forbid(*args, **kwargs):
    pytest.fail("an automatic fallback was invoked")


@pytest.mark.parametrize("failure", [ImportError("missing AOT"), OSError("broken AOT")])
def test_missing_aot_does_not_compile(monkeypatch, hooks, failure):
    loader = importlib.import_module("tenex.pseudotime._ext")
    monkeypatch.setattr(loader, "_module", None)
    hooks(pseudotime_jit=None)
    def broken(name):
        raise failure
    monkeypatch.setattr(loader.importlib, "import_module", broken)
    monkeypatch.setattr(loader, "_jit", _forbid)
    with pytest.raises((RuntimeError, OSError)):
        loader.ext("cpu")
    assert loader._module is None


def test_explicit_jit_still_selectable(monkeypatch, hooks):
    loader = importlib.import_module("tenex.pseudotime._ext")
    import torch
    expected = SimpleNamespace(_tenex_pseudotime_abi=loader._PSEUDOTIME_ABI,
                               _tenex_torch_version=torch.__version__, with_cuda=lambda: False)
    monkeypatch.setattr(loader, "_module", None)
    hooks(pseudotime_jit="1")
    monkeypatch.setattr(loader.importlib, "import_module", _forbid)
    monkeypatch.setattr(loader, "_jit", lambda **kwargs: expected)
    assert loader.ext("cpu") is expected


@pytest.mark.parametrize("mode", ["yes", "auto", "invalid"])
def test_invalid_build_selection_is_not_ignored(monkeypatch, hooks, mode):
    loader = importlib.import_module("tenex.pseudotime._ext")
    monkeypatch.setattr(loader, "_module", None)
    hooks(pseudotime_jit=mode)
    monkeypatch.setattr(loader, "_jit", _forbid)
    with pytest.raises(ValueError, match="pseudotime_jit"):
        loader.ext("cpu")


def test_missing_cuda_python_package_never_searches_the_system(monkeypatch):
    import torch
    loader = importlib.import_module("tenex.pseudotime._ext")
    monkeypatch.setattr(loader, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(torch.version, "cuda", "13.2")
    def missing(name):
        raise loader.importlib.metadata.PackageNotFoundError(name)
    monkeypatch.setattr(loader.importlib.metadata, "distribution", missing)
    monkeypatch.setattr(loader.ctypes, "CDLL", _forbid)
    with pytest.raises(RuntimeError, match="System CUDA fallback is disabled"):
        loader._validate_cuda_runtime_packages()


def test_missing_cuda_python_package_file_never_searches_the_system(monkeypatch, tmp_path):
    import torch
    loader = importlib.import_module("tenex.pseudotime._ext")
    monkeypatch.setattr(loader, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(torch.version, "cuda", "13.2")
    dependency = SimpleNamespace(files=[Path("nvidia/cu13/lib/libcudart.so.13")],
                                 locate_file=lambda path: tmp_path / path)
    monkeypatch.setattr(loader.importlib.metadata, "distribution", lambda name: dependency)
    monkeypatch.setattr(loader.ctypes, "CDLL", _forbid)
    with pytest.raises(RuntimeError, match="System CUDA fallback is disabled"):
        loader._validate_cuda_runtime_packages()


@pytest.fixture
def blas(monkeypatch):
    module = importlib.import_module("tenex.pseudotime._blas")
    module.blas_profile.cache_clear()
    yield module
    module.blas_profile.cache_clear()


def test_unmatched_blas_never_selects_code_zero(blas, monkeypatch):
    monkeypatch.setattr(blas, "_ours", lambda *args: float("nan"))
    monkeypatch.setattr(blas, "_threadpool", _forbid)
    with pytest.raises(RuntimeError, match="matches no supported"):
        blas.blas_profile("numpy")


def test_unmatched_long_dot_never_returns_guessed_profile(blas, monkeypatch):
    monkeypatch.setattr(blas, "_threadpool", lambda which: (1, True))
    monkeypatch.setattr(blas, "_ours", lambda x, y, *args: float(np.dot(x, y)) if len(x) < 10000 else float("nan"))
    with pytest.raises(RuntimeError, match="thread split"):
        blas.blas_profile("numpy")


def test_threadpool_never_uses_another_provider(blas, monkeypatch):
    fake = SimpleNamespace(threadpool_info=lambda: [{
        "internal_api": "openblas", "filepath": "/env/numpy.libs/libscipy_openblas.so",
        "num_threads": 1, "prefix": "libscipy_openblas",
    }])
    monkeypatch.setitem(sys.modules, "threadpoolctl", fake)
    assert blas._threadpool("numpy") == (1, True)
    with pytest.raises(RuntimeError, match="Cannot uniquely identify"):
        blas._threadpool("scipy")


@pytest.mark.parametrize("which", ["numpy", "scipy"])
def test_empty_threadpool_is_not_replaced_with_cpu_count(blas, monkeypatch, which):
    monkeypatch.setitem(sys.modules, "threadpoolctl", SimpleNamespace(threadpool_info=lambda: []))
    with pytest.raises(RuntimeError, match="Cannot uniquely identify"):
        blas._threadpool(which)


def _deny_import(monkeypatch, package):
    original = builtins.__import__
    def guarded(name, *args, **kwargs):
        if name == package or name.startswith(package + "."):
            raise ImportError("blocked dependency: " + name)
        return original(name, *args, **kwargs)
    monkeypatch.setattr(builtins, "__import__", guarded)


@pytest.mark.parametrize("missing", ["n_threads", "chunk_size", "strategy", "sort_variant"])
def test_native_defaults_do_not_attempt_discovery(monkeypatch, missing):
    module = importlib.import_module("tenex.pseudotime._knn")
    values = dict(n_threads=1, chunk_size=256, strategy="auto", sort_variant=1)
    values[missing] = None
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    _deny_import(monkeypatch, "joblib" if missing == "n_threads" else "sklearn")
    assert module.sklearn_parallel_config(100, **values) == (True, 1, 256, 1)


def test_native_reduction_does_not_discover_numba(monkeypatch):
    module = importlib.import_module("tenex.pseudotime._connectivity")
    _deny_import(monkeypatch, "numba")
    assert module.reduction_threads(None) == module.DEFAULT_REDUCTION_THREADS == 1

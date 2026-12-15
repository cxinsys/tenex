"""Base-install calls must not discover optional reference configuration."""
import builtins
import importlib
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

from tenex import pseudotime as tp


@pytest.fixture
def block_reference_packages(monkeypatch):
    original = builtins.__import__
    forbidden = {"sklearn", "numba", "joblib", "threadpoolctl"}
    def guarded(name, *args, **kwargs):
        if name.split(".")[0] in forbidden:
            raise AssertionError("native execution imported an optional reference package: " + name)
        return original(name, *args, **kwargs)
    monkeypatch.setattr(builtins, "__import__", guarded)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
def test_default_calls_need_no_optional_reference_packages(device, block_reference_packages):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    t = np.linspace(0., 1., 180)
    x = np.column_stack([t, np.sin(2*np.pi*t), np.cos(2*np.pi*t),
                         t*t, np.sin(4*np.pi*t), np.cos(4*np.pi*t)])
    for result in (
        tp.dpt(x, 0, device=device),
        tp.paga(x, np.arange(len(x)) % 4, 0, device=device),
    ):
        assert result.shape == (len(x),)
        assert result.device.type == device
        assert torch.isfinite(result).all()


def test_native_profile_does_not_depend_on_environment(monkeypatch, block_reference_packages):
    from tenex.pseudotime._knn import _ddot_kernel_code, numpy_blas, sklearn_parallel_config
    from tenex.pseudotime._connectivity import reduction_threads
    for threads in ("1", "64", "bad-value"):
        monkeypatch.setenv("OMP_NUM_THREADS", threads)
        monkeypatch.setenv("OPENBLAS_NUM_THREADS", threads)
        assert _ddot_kernel_code(None) == 0
        assert numpy_blas() == (0, 1, True)
        assert reduction_threads(None) == 1
        assert sklearn_parallel_config(100) == (True, 1, 256, 1)


def test_cpu_module_has_no_cuda_dependency_or_package_check(monkeypatch):
    loader = importlib.import_module("tenex.pseudotime._ext")
    monkeypatch.setattr(loader, "_module", None)
    def forbidden():
        pytest.fail("CPU load consulted CUDA runtime packages")
    monkeypatch.setattr(loader, "_validate_cuda_runtime_packages", forbidden)
    module = loader.ext("cpu")
    assert not module.with_cuda()
    if sys.platform.startswith("linux"):
        dynamic = subprocess.check_output(["readelf", "-d", module.__file__], text=True)
        needed = [line for line in dynamic.splitlines() if "(NEEDED)" in line]
        assert not any(token in line for token in ("cudart", "cublas", "cusolver", "cusparse", "torch_cuda", "c10_cuda") for line in needed)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux dladdr identity check")
def test_wrong_preloaded_cuda_provider_is_rejected(monkeypatch, tmp_path):
    from types import SimpleNamespace
    loader = importlib.import_module("tenex.pseudotime._ext")
    class Dladdr:
        def __call__(self, address, info):
            info._obj.filename = b"/usr/local/cuda/lib64/libcusolver.so.12"
            return 1
    monkeypatch.setattr(loader.ctypes, "CDLL", lambda *args, **kwargs: SimpleNamespace(dladdr=Dladdr()))
    module = SimpleNamespace(_cuda_library_addresses=lambda: {"cusolver": 123})
    with pytest.raises(RuntimeError, match="CUDA library conflict"):
        loader._validate_bound_cuda_libraries(module, {"cusolver": str(tmp_path / "packaged.so")})

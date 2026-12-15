"""Device contract — an explicitly requested device must never silently fall back.

``device='auto'`` selects CUDA if available else CPU. Any explicit unavailable
or invalid device raises an error instead of falling back silently.
"""

import numpy as np
import pytest
import torch

import tenex as tnx
from tenex._device import resolve_device


def _sample(n_genes=12, n_time=80, seed=0):
    rng = np.random.RandomState(seed)
    data = rng.randn(n_genes, n_time).astype(np.float32)
    names = np.array([f"g{i}" for i in range(n_genes)])
    return data, names


@pytest.mark.skipif(torch.cuda.is_available(), reason="needs a CUDA-less host")
def test_explicit_gpu_without_cuda_raises():
    data, names = _sample()
    with pytest.raises((RuntimeError, ValueError)):
        tnx.HistogramTE(tau=1)(data, variable_names=names, device="cuda")


@pytest.mark.skipif(torch.cuda.is_available(), reason="needs a CUDA-less host")
def test_explicit_gpu_device_index_without_cuda_raises():
    data, names = _sample()
    with pytest.raises((RuntimeError, ValueError)):
        tnx.HistogramTE(tau=1)(data, variable_names=names, device=0)


def test_explicit_cpu_always_works():
    data, names = _sample()
    scores = tnx.HistogramTE(tau=1)(data, variable_names=names, device="cpu")
    assert scores.device == torch.device("cpu")
    assert scores.shape == (12, 12)
    mat = scores.matrix_numpy()
    assert np.all(np.diag(mat) == 0)
    assert not np.any(np.isnan(mat))


def test_auto_works_on_any_platform():
    data, names = _sample()
    scores = tnx.HistogramTE(tau=1)(data, variable_names=names, device="auto")
    assert scores.shape == (12, 12)
    assert not torch.isnan(scores.matrix).any()


@pytest.mark.parametrize("bad_device", ["gpu", "tpu", "npu", ""])
def test_unknown_device_raises(bad_device):
    data, names = _sample()
    with pytest.raises(ValueError, match="device"):
        tnx.HistogramTE(tau=1)(data, variable_names=names, device=bad_device)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_integer_device_is_a_gpu_index():
    from tenex.utils import get_device_list

    gpus = get_device_list()
    assert resolve_device(gpus[-1]).device_ids == [gpus[-1]]
    assert resolve_device(np.int64(gpus[0])).device_ids == [gpus[0]]
    assert resolve_device([gpus[0]]).device_ids == [gpus[0]]
    assert resolve_device("cuda:all").device_ids == gpus
    with pytest.raises(ValueError, match="not available"):
        resolve_device(-1)
    with pytest.raises(ValueError, match="not available"):
        resolve_device(max(gpus) + 1)
    with pytest.raises(ValueError, match="repeat"):
        resolve_device([gpus[0], gpus[0]])
    with pytest.raises(ValueError, match="empty"):
        resolve_device([])
    with pytest.raises(TypeError):
        resolve_device(True)

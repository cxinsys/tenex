"""GEMM-B2 with exact int8 tensor-core counts gives the TE of the float32 GEMMs bit for bit (single GPU, chunked,
several GPUs)."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.cuda
if not torch.cuda.is_available():
    pytest.skip("CUDA is not available", allow_module_level=True)

from tenex import _hooks  # noqa: E402
from tenex.kernels import gemm_b2  # noqa: E402

if not gemm_b2._int8_counts_available(torch.device("cuda:0")):
    pytest.skip("no int8 tensor-core GEMMs on this device", allow_module_level=True)


def _bins(n, T, p, seed=0):
    return (np.random.default_rng(seed).random((n, T)) < p).astype(np.int32)


def _float32(fn, *args, **kw):
    with _hooks.override(gemm_b2_int8="0"):
        return fn(*args, **kw)


def _same(a, b):
    return a.shape == b.shape and np.array_equal(a.view(np.uint32), b.view(np.uint32))


@pytest.mark.parametrize("n,T,p", [(77, 517, 0.5), (300, 2000, 0.05), (1000, 1999, 0.3)])
@pytest.mark.parametrize("tau", [1, 3])
@pytest.mark.parametrize("kw", [{}, {"chunk_size": 100}])
def test_int8_counts_equal_float32_counts(n, T, p, tau, kw):
    b = _bins(n, T, p)
    dev = torch.device("cuda:0")
    ref = _float32(gemm_b2.compute_te_gemm_b2, b, tau=tau, device=dev, **kw)
    new = gemm_b2.compute_te_gemm_b2(b, tau=tau, device=dev, **kw)
    assert _same(ref, new)


def test_int8_counts_three_d_and_tensor_input():
    b = _bins(200, 800, 0.2)
    dev = torch.device("cuda:0")
    ref = _float32(gemm_b2.compute_te_gemm_b2, b, tau=1, device=dev)
    assert _same(ref, gemm_b2.compute_te_gemm_b2(torch.as_tensor(b[:, :, None]), tau=1, device=dev))


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
def test_int8_counts_multi_gpu():
    b = _bins(500, 1500, 0.1)
    ids = list(range(min(3, torch.cuda.device_count())))
    ref = _float32(gemm_b2.compute_te_gemm_b2_multi_gpu, b, tau=1, device_ids=ids)
    new = gemm_b2.compute_te_gemm_b2_multi_gpu(b, tau=1, device_ids=ids)
    assert _same(ref, new)
    assert _same(new, gemm_b2.compute_te_gemm_b2(b, tau=1, device=torch.device(f"cuda:{ids[0]}")))

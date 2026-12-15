"""GEMM-B2 counts one 0/1 value of each sample (K = 1). Binary bins of several components (FSBW-B with kp = 0: three
equal grids, two states for every gene) have b_max = 2, but GEMM-B2 cannot count them. The automatic kernel choice
skips GEMM-B2 for K > 1 (the histogram kernels count the K components), and a request of kernel='GEMM-B2' for such
bins raises ValueError before any work."""
import warnings

import numpy as np
import pytest

import tenex as tnx
from tenex.kernels import ORDER_SHARED_BYTES
from tenex.kernels import component_exclusions
from tenex.kernels import compute_smem_bytes
from tenex.kernels import get_kernel
from tenex.kernels import select_kernel
from tenex.transferentropy import TransferEntropyEngine


def test_automatic_choice_skips_gemm_b2_for_several_components():
    """The registry choice alone (no device): binary bins of one component take GEMM-B2, of three components the
    first histogram kernel that supports them."""
    smem = compute_smem_bytes(2, 300, 3, 1)
    assert select_kernel(2, True, ORDER_SHARED_BYTES, smem, None, False).name == "GEMM-B2"
    assert component_exclusions(1) is None
    assert select_kernel(2, True, ORDER_SHARED_BYTES, smem, None, False,
                         exclude=component_exclusions(1)).name == "GEMM-B2"
    assert component_exclusions(3, {"Full-SMEM"}) == {"GEMM-B2", "Full-SMEM"}
    for components in (2, 3):
        assert component_exclusions(components) == {"GEMM-B2"}
        chosen = select_kernel(2, True, ORDER_SHARED_BYTES, smem, None, False,
                               exclude=component_exclusions(components))
        assert chosen.name == "Full-SMEM"
        assert chosen.supports_components(components)
    assert not get_kernel("GEMM-B2").supports_components(3)
    assert get_kernel("GEMM-B2").supports_components(1)


def test_requested_gemm_b2_for_several_components_raises():
    smem = compute_smem_bytes(2, 300, 3, 1)
    with pytest.raises(ValueError, match=r"kernel='GEMM-B2' takes one component for each sample \(K=1\).*K=3"):
        TransferEntropyEngine._select_kernel("GEMM-B2", 2, True, ORDER_SHARED_BYTES, smem, None, False,
                                             n_components=3)
    assert TransferEntropyEngine._select_kernel(None, 2, True, ORDER_SHARED_BYTES, smem, None, False,
                                                n_components=3).name == "Full-SMEM"
    assert TransferEntropyEngine._select_kernel("GEMM-B2", 2, True, ORDER_SHARED_BYTES, smem, None, False,
                                                n_components=1).name == "GEMM-B2"


def _binary(n=12, t=300, seed=1):
    rng = np.random.default_rng(seed)
    return (rng.random((n, t)) < 0.4).astype(np.float32)


def _compute(x, **options):
    """HistogramTE on the first GPU (host input, so the call reports the kernel that it ran)."""
    names = np.array([f"g{i}" for i in range(x.shape[0])])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return tnx.HistogramTE(**options)(x, variable_names=names, device="cuda:0")


def _bits(scores):
    return np.ascontiguousarray(scores.matrix.detach().cpu().numpy().astype(np.float32)).view(np.uint32)


@pytest.mark.cuda
def test_binary_bins_of_three_components_on_the_torch_backend():
    x = _binary()
    torch_auto = _compute(x, backend="torch", binning="FSBW-B", kp=0.0)
    assert int(torch_auto.bins.shape[2]) == 3 and int(torch_auto.bin_max) == 2
    assert torch_auto.kernel == "Full-SMEM"
    histogram = _compute(x, backend="torch", binning="FSBW-B", kp=0.0, kernel="Full-SMEM")
    native = _compute(x, backend="native", binning="FSBW-B", kp=0.0)
    assert native.kernel == "Full-SMEM"
    assert np.array_equal(_bits(torch_auto), _bits(histogram))
    assert np.array_equal(_bits(torch_auto), _bits(native))
    with pytest.raises(ValueError, match=r"takes one component for each sample \(K=1\).*K=3"):
        _compute(x, backend="torch", binning="FSBW-B", kp=0.0, kernel="GEMM-B2")
    # one component: GEMM-B2 as before
    assert _compute(x, backend="torch", binarization="median").kernel == "GEMM-B2"

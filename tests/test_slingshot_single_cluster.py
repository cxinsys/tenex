"""Slingshot single-cluster centers, reference NaN payloads and the native PC1 of a wide single cluster.

The Slingshot 2.20.0 hashes below are stored reference digests (OpenBLAS 0.3.34)
of the synthetic inputs generated here.
"""

import hashlib

import numpy as np
import pytest
import torch

tp = pytest.importorskip("tenex.pseudotime")

CUDA = torch.cuda.is_available()


def _bits(values):
    return np.ascontiguousarray(np.asarray(values, dtype=np.float64)).view(np.uint64)


def _sha(values):
    return hashlib.sha256(
        np.ascontiguousarray(np.asarray(values, dtype="<f8")).tobytes()
    ).hexdigest()


def _numpy(value):
    return value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)


def _single_cluster_inputs():
    rng = np.random.default_rng(20261013)
    t = rng.uniform(0, 4, 80)
    from ._trajectory_inputs import vector
    x = np.c_[t, vector("single"), 0.1 * rng.normal(size=80)]
    return x


_SINGLE_CLUSTER_N80_REFERENCE = {
    "pseudotime": "fbd002285f2ab9ed28bb81e204561e62735269a6d46a35c5f70f91ed6e68b4c7",
    "weights": "7bde89d1b0e34ae250ffb3f72ccae3b287b7d64aa70e5190bccccd243354bd36",
}
_SINGLE_CLUSTER_UNCLUSTERED_N80_REFERENCE = {
    "pseudotime": "ddf1a06d406b763be0df8a40488060a8606de7beaa84ab2b50b2394fafaed87c",
    "weights": "5cb4b95d22542faca68f1963afae16fc2f3d60c00d47496c2d45428533df9423",
    "probability": "960563c68b6a04ddf75ff3d6e0985f80a6c6e6d14d9ed5c79b1307ea5376dd62",
    "average": "3c4caeceae3c65f14a795a9222ff9c5751edd0f20ac35b7203ae3cff702ab333",
}


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if CUDA else []))
def test_unclustered_probability_keeps_default_nan_payload(device):
    # The reference returns the default NaN 0xfff8000000000000 for 0/0, and that payload
    # survives the division of the weights by their row sums and slingAvgPseudotime.
    x = _single_cluster_inputs()
    labels = np.array(["1"] * 80, dtype=object)
    labels[::9] = "-1"
    result = tp.slingshot(x, labels, start_cluster="1", device=device, return_result=True)
    expected = _SINGLE_CLUSTER_UNCLUSTERED_N80_REFERENCE
    assert _sha(_numpy(result.pseudotime)[:, 0]) == expected["pseudotime"]
    assert _sha(_numpy(result.weights)[:, 0]) == expected["weights"]
    assert _sha(_numpy(result.probability_weights)[:, 0]) == expected["probability"]
    assert _sha(_numpy(result.averaged_pseudotime)) == expected["average"]


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if CUDA else []))
def test_single_cluster_center_uses_weighted_column_means(device):
    x = _single_cluster_inputs()
    result = tp.slingshot(x, np.array(["1"] * 80, dtype=object), start_cluster="1",
                          device=device, return_result=True)
    assert _sha(_numpy(result.pseudotime)[:, 0]) == _SINGLE_CLUSTER_N80_REFERENCE["pseudotime"]
    assert _sha(_numpy(result.weights)[:, 0]) == _SINGLE_CLUSTER_N80_REFERENCE["weights"]


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_wide_single_cluster_pc1_runs_native_on_the_cpu_without_cuda_fallback(device):
    # The native CPU DGESDD covers every shape. On CUDA, a PC1 input with more than
    # 128 rows and more than 128 columns has no native CUDA SVD and must be rejected
    # rather than solved on the CPU.
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    rng = np.random.default_rng(7)
    x = rng.normal(size=(129, 129))
    options = dict(start_cluster="1", device=device, max_iterations=1, approx_points=40)
    labels = np.array(["1"] * 129, dtype=object)
    if device == "cuda":
        with pytest.raises(RuntimeError, match="CPU fallback is disabled"):
            tp.slingshot(x, labels, **options)
    else:
        result = tp.slingshot(x, labels, **options)
        assert torch.isfinite(result).all()

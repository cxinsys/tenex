"""The 4-way hash fusion of TRACE on the GPU (one hash of the future and one of the past of the partners, from which
the four joint-state hashes of OutTE and InTE are derived) against the NumPy reference of every variable."""
import numpy as np
import pytest

# The hashes wrap around in int64 like the C++ kernels.
pytestmark = pytest.mark.filterwarnings("ignore:overflow encountered:RuntimeWarning")


@pytest.mark.cuda
def test_cuda_4way_vs_cpu_reference():
    """End-to-end: the 4-way CUDA pipeline matches the NumPy reference of every variable."""
    import torch
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")

    from tenex.inference.trace import TRACEMethod
    from tenex.inference.trace import build_causal_network
    from tenex.inference.trace import compute_in_te_cpu
    from tenex.inference.trace import compute_out_te_cpu

    rng = np.random.default_rng(7)
    n, T = 50, 200
    bin_data = rng.integers(0, 10, size=(n, T)).astype(np.int32)

    # Fake TE matrix for causal network
    te_matrix = rng.random((n, n)).astype(np.float32) * 0.1
    for i in range(n):
        for j in rng.choice(n, size=5, replace=False):
            if i != j:
                te_matrix[i, j] = 0.5 + rng.random() * 0.5

    network = build_causal_network(te_matrix, n_cutoff_draws=50, z_threshold=1.5)
    outgoing = {i: [] for i in range(n)}
    for j, sources in network.items():
        for i in sources:
            outgoing[i].append(j)

    device = torch.device('cuda:0')
    method = TRACEMethod()
    out_te_4w, in_te_4w = method._compute_cuda(
        bin_data, None, outgoing, network, n, tau=1, K=1, device=device)

    out_te_ref = np.array([compute_out_te_cpu(bin_data, i, outgoing[i], tau=1) for i in range(n)])
    in_te_ref = np.array([compute_in_te_cpu(bin_data, i, list(network[i]), tau=1) for i in range(n)])
    assert out_te_ref.max() > 0 and in_te_ref.max() > 0
    np.testing.assert_allclose(out_te_4w, out_te_ref, atol=1e-6,
                               err_msg="OutTE mismatch between 4-way and the CPU reference")
    np.testing.assert_allclose(in_te_4w, in_te_ref, atol=1e-6,
                               err_msg="InTE mismatch between 4-way and the CPU reference")

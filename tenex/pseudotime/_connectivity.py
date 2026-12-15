"""UMAP fuzzy connectivities of a kNN graph.

Reproduces ``smooth_knn_dist``, ``compute_membership_strengths`` and the
fuzzy union of ``fuzzy_simplicial_set`` in umap-learn (McInnes et al., 2018,
BSD-3-Clause, Copyright (c) 2017, Leland McInnes; license text in
THIRD_PARTY_NOTICES and ``tenex/csrc/third_party/umap_learn/LICENSE``),
which Scanpy calls for
``sc.pp.neighbors(method="umap")``. The C++/CUDA kernels
(``tenex/csrc/pseudotime*``) evaluate the same float32 operations as the
numba code, with the ``expf`` of the C library that numba calls (the Arm
Optimized Routines algorithm, which glibc 2.28 and later ships), and the
float32 sparse arithmetic of SciPy for the union.
"""

from __future__ import annotations

import warnings

import torch

from tenex.pseudotime._arguments import LARGEST_INTEGER
from tenex.pseudotime._arguments import array_argument
from tenex.pseudotime._arguments import flag
from tenex.pseudotime._arguments import integer
from tenex.pseudotime._arguments import real
from tenex.pseudotime._ext import ext
from tenex._device_copy import to_device

_EXPF_FUSED = None


def expf_fused() -> bool:
    """Whether the C library of this process evaluates expf with fused
    multiply-adds (the FMA build of the Arm Optimized Routines expf that glibc
    ships)."""
    global _EXPF_FUSED
    if _EXPF_FUSED is None:
        _EXPF_FUSED = bool(ext().host_expf_fused())
    return _EXPF_FUSED


# The fixed native reduction profile of the UMAP connectivities: the reductions of a umap-learn run on one worker,
# found without importing Numba. A reference run with another reduction tree gives its worker count explicitly
# (``n_threads``).
DEFAULT_REDUCTION_THREADS = 1

# Largest reduction worker count (2^22, the largest thread count of a 64-bit Linux system).
_LARGEST_REDUCTION_THREADS = 4_194_304


def reduction_threads(value) -> int:
    """The reduction workers ``n_threads`` of the umap-learn run to reproduce: None or 0 selects the fixed one-thread
    profile (DEFAULT_REDUCTION_THREADS), an integer in [1, 4,194,304] the workers of that run. Another type raises
    ``TypeError`` and a value outside [0, 4,194,304] raises ``ValueError``."""
    if value is None:
        return DEFAULT_REDUCTION_THREADS
    return integer(value, "n_threads", 0, _LARGEST_REDUCTION_THREADS) or DEFAULT_REDUCTION_THREADS


def _csr(indptr, indices, data, n) -> torch.Tensor:
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='Sparse CSR tensor support is in beta')
        # The native kNN builds a valid CSR, so the invariant checks are not needed.
        with torch.sparse.check_sparse_tensor_invariants(enable=False):
            return torch.sparse_csr_tensor(indptr, indices, data, size=(n, n))


def smooth_knn_dist(dist: torch.Tensor, k: float, *, n_iter: int = 64,
                    local_connectivity: float = 1.0, bandwidth: float = 1.0,
                    n_threads: int | None = None):
    """sigma and rho of every cell, as umap-learn ``smooth_knn_dist``.

    ``dist`` is the (n, k) float32 distance matrix (sorted rows, the cell
    itself first). ``n_threads`` are the numba workers of the run to
    reproduce (None or 0: the fixed one-thread profile). Returns two float32
    tensors on the device of ``dist``.

    ``k`` (the neighbor count of umap-learn) and ``bandwidth`` are finite
    real numbers above zero, ``local_connectivity`` a finite real number of
    at least zero and ``n_iter`` (the steps of the bandwidth search) an
    integer from 1 to 2**63 - 1. A worker count that is not an integer
    raises ``TypeError``, and one outside [0, 4,194,304] raises
    ``ValueError``. Another type of these arguments (a boolean, a string)
    raises ``TypeError`` and another value (NaN, an infinite or negative
    value) ``ValueError``, before any computation. Distances that are not
    finite, negative or not two-dimensional raise ``ValueError``.
    """
    array_argument(dist, "dist")
    k = real(k, "k", 0.0, exclusive_minimum=True)
    n_iter = integer(n_iter, "n_iter", 1, LARGEST_INTEGER)
    local_connectivity = real(local_connectivity, "local_connectivity", 0.0)
    bandwidth = real(bandwidth, "bandwidth", 0.0, exclusive_minimum=True)
    threads = reduction_threads(n_threads)
    target = ext().host_log2(float(k)) * bandwidth          # np.log2(k) * bandwidth in numba
    return ext().smooth_knn(ext().to_float32(torch.as_tensor(dist)), float(target),
                            int(n_iter), float(local_connectivity), expf_fused(), threads)


def umap_connectivities(knn_indices, knn_distances, *, n_neighbors: int | None = None,
                        local_connectivity: float = 1.0, set_op_mix_ratio: float = 1.0,
                        n_threads: int | None = None, return_sigma_rho: bool = False):
    """Symmetric fuzzy connectivity matrix (n x n float32 sparse CSR tensor).

    ``knn_indices`` (int64) and ``knn_distances`` (float32) are (n, k)
    tensors as Scanpy passes them to umap-learn. The result lives on their
    device. Indices outside ``[0, n)``, distances that are not finite or
    negative and arrays of different shapes raise ``ValueError``.

    ``n_neighbors`` is None (the number of columns of ``knn_indices``) or an
    integer from 1 to that number, ``local_connectivity`` a finite real
    number of at least zero, ``set_op_mix_ratio`` a real number in [0, 1]
    and ``return_sigma_rho`` a boolean. Another type raises ``TypeError``
    and another value ``ValueError``, before any computation.
    """
    array_argument(knn_indices, "knn_indices")
    array_argument(knn_distances, "knn_distances")
    # The settings are checked before the arrays are converted (no device work before a refusal).
    idx = torch.as_tensor(knn_indices)
    if idx.ndim != 2:
        raise ValueError("knn_indices must be two-dimensional (one row for each cell)")
    if n_neighbors is not None:
        n_neighbors = integer(n_neighbors, "n_neighbors", 1, int(idx.shape[1]))
    local_connectivity = real(local_connectivity, "local_connectivity", 0.0)
    set_op_mix_ratio = real(set_op_mix_ratio, "set_op_mix_ratio", 0.0, 1.0)
    return_sigma_rho = flag(return_sigma_rho, "return_sigma_rho")
    reduction_threads(n_threads)
    idx = idx.to(torch.int64).contiguous()
    dist = ext().to_float32(to_device(knn_distances, idx.device))      # (from another GPU through the host)
    n = idx.shape[0]
    sigma, rho = smooth_knn_dist(dist, float(n_neighbors or idx.shape[1]),
                                 local_connectivity=local_connectivity, n_threads=n_threads)
    indptr, indices, data = ext().fuzzy_graph(idx, dist, sigma, rho, float(set_op_mix_ratio),
                                              expf_fused())
    conn = _csr(indptr, indices, data, n)
    if return_sigma_rho:
        return conn, sigma, rho
    return conn

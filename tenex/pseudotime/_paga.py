"""Native CPU and CUDA implementation of PAGA v1.2 with DPT.

PAGA itself is a cluster-level graph abstraction, not a cell-level
pseudotime estimator.  This module computes the PAGA graph from the directed
exact-neighbor graph and returns the DPT ordering used with PAGA in Scanpy.
Cluster label coding, the neighbor graph, the cluster edge counts, null-model
scaling, spanning forest, diffusion map, and DPT run in one native call on
the selected device; this wrapper only passes the inputs and receives the
final tensors. Without ``return_details`` the native call returns only the
pseudotime. The cluster graph is still built, because its Scanpy checks
(self column, an edge between two clusters) apply to every call.

Cluster labels follow ``sc.tl.paga`` (Scanpy 1.12.4), which reads
``adata.obs[groups].cat.codes``:

* a pandas ``Categorical`` (or category ``Series``) keeps its category order
  and codes; the PAGA matrix has ``max(code) + 1`` rows, so an unused
  interior category keeps an empty row and unused trailing categories are
  dropped, as in the PAGA result of Scanpy
* strings are ordered as anndata sanitizes them: ``pd.Categorical`` followed
  by ``natsort.natsorted`` (``"c2"`` before ``"c10"``); they must be ASCII
* numbers or booleans are ordered as ``pd.Categorical(values)``: ascending

Missing labels (NaN, None, code -1) are rejected.
"""

from __future__ import annotations

import numpy as np
import torch

from tenex.pseudotime._connectivity import _csr
from tenex.pseudotime._connectivity import expf_fused
from tenex.pseudotime._connectivity import reduction_threads
from tenex.pseudotime._diffmap import _dpt_arguments
from tenex.pseudotime._diffmap import _eigensolver_kind
from tenex.pseudotime._diffmap import _native_seed
from tenex.pseudotime._diffmap import _subspace_dim
from tenex.pseudotime._arguments import cell_index
from tenex.pseudotime._arguments import choice
from tenex.pseudotime._arguments import coordinates
from tenex.pseudotime._arguments import default_device
from tenex.pseudotime._arguments import flag
from tenex.pseudotime._arguments import gpu_array
from tenex.pseudotime._arguments import host_array
from tenex.pseudotime._arguments import input_device
from tenex.pseudotime._arguments import require_cupy_device
from tenex.pseudotime._arguments import label_dtype_error
from tenex.pseudotime._arguments import type_name
from tenex.pseudotime._arguments import require_finite_before_device
from tenex.pseudotime._arguments import require_label_dtype
from tenex.pseudotime._arguments import copy_bytes
from tenex.pseudotime._arguments import require_copy_room
from tenex.pseudotime._ext import call_memory
from tenex.pseudotime._ext import ext
from tenex.pseudotime._knn import _native_knn_options
from tenex.pseudotime._knn import FINITE_MESSAGE
from tenex.pseudotime._knn import require_cuda_neighbors
from tenex.pseudotime._knn import scanpy_n_neighbors

# the unsigned label types wider than 8 bits (torch.uint16, uint32 and uint64 exist from PyTorch 2.3)
_WIDE_UNSIGNED = tuple(getattr(torch, name) for name in ("uint16", "uint32", "uint64") if hasattr(torch, name))
# label kinds of paga_labels.h
_CATEGORY_CODES = 0
_STRINGS = 1
_NUMERIC = 2


def _categorical_parts(clusters):
    """(codes, categories) of a pandas Categorical or category Series."""
    accessor = getattr(clusters, "cat", None)
    if accessor is not None and hasattr(accessor, "codes"):
        return np.asarray(accessor.codes), list(accessor.categories)
    if hasattr(clusters, "codes") and hasattr(clusters, "categories"):
        return np.asarray(clusters.codes), list(clusters.categories)
    return None


def _numeric_labels(values: torch.Tensor) -> torch.Tensor:
    """Numeric labels in a type of the native coding: unsigned integers wider than 8 bits as
    int64 (values up to 2**63 - 1), float16 and bfloat16 as float32 (exact). Another type than
    bool, integer, float16, bfloat16, float32 and float64 raises ``TypeError``. A tensor with the
    negative bit set gives the values it stands for."""
    require_label_dtype(values)
    if values.device.type == "cpu" and values.layout == torch.strided:
        # Converted and made contiguous by NumPy on the calling thread, which starts no thread
        # pool of the host (also before a call on CUDA).
        array = host_array(values)
        if array.dtype == np.uint64 and bool((array > np.uint64(2**63 - 1)).any()):
            raise ValueError("unsigned cluster labels above 2**63 - 1 are not supported. Pass them "
                             "as strings or a pandas Categorical")
        if array.dtype in (np.uint16, np.uint32, np.uint64):
            array = array.astype(np.int64)
        elif array.dtype == np.float16:
            array = array.astype(np.float32)
        return torch.from_numpy(np.ascontiguousarray(array))
    if values.dtype in _WIDE_UNSIGNED:
        # A uint64 value above 2**63 - 1 has the sign bit set in its int64 view.
        if values.dtype == getattr(torch, "uint64", None) and bool((values.view(torch.int64) < 0).any()):
            raise ValueError("unsigned cluster labels above 2**63 - 1 are not supported. Pass them "
                             "as strings or a pandas Categorical")
        return values.to(torch.int64)
    if values.dtype in (torch.float16, torch.bfloat16):
        return values.to(torch.float32)
    return values.resolve_neg()


def _cluster_input(clusters, device: torch.device):
    """Label kind and payload for the native coding (no computation here)."""
    clusters = gpu_array(clusters, "clusters")
    if isinstance(clusters, (str, bytes, dict, set, frozenset)) or (
            clusters.ndim == 0 if isinstance(clusters, (np.ndarray, torch.Tensor))
            else np.ndim(clusters) == 0):
        raise TypeError("clusters must be a sequence of labels (an array, a list, a tensor, a "
                        f"pandas Categorical or Series), got {type_name(clusters)}")
    parts = _categorical_parts(clusters)
    if parts is not None:
        codes, categories = parts
        codes = np.require(codes, requirements="W")  # pandas exposes read-only codes
        return _CATEGORY_CODES, torch.as_tensor(codes, device=device), None, categories
    if isinstance(clusters, torch.Tensor):
        if clusters.ndim != 1:
            raise ValueError("clusters must be one-dimensional")
        return _NUMERIC, _numeric_labels(clusters).to(device=device), None, None
    values = np.asarray(clusters)
    if values.ndim != 1:
        raise ValueError("clusters must be one-dimensional")
    if values.dtype.kind in "biuf":
        # A contiguous copy for an array with a negative stride (the same values).
        values = np.ascontiguousarray(values)
        return _NUMERIC, _numeric_labels(torch.as_tensor(values)).to(device=device), None, None
    if values.dtype.kind in "UO":
        return _STRINGS, torch.empty(0, dtype=torch.int64, device=device), values.tolist(), None
    if values.dtype.kind == "c":
        raise label_dtype_error(values.dtype)
    raise TypeError(
        "clusters must be a pandas Categorical, strings, numbers, or booleans, "
        f"got an array of dtype {values.dtype}")


def _cluster_labels(clusters, kind, categories, n_clusters, numeric_categories,
                    string_categories):
    """Ordered cluster labels, in the container type of the input."""
    if kind == _CATEGORY_CODES:
        return categories[:n_clusters]
    if kind == _STRINGS:
        return np.asarray(string_categories, dtype=object)
    if isinstance(clusters, torch.Tensor):
        return numeric_categories
    return numeric_categories.cpu().numpy()


def paga(data, clusters, root: int, *, n_neighbors: int = 15,
         n_comps: int = 15, n_dcs: int = 10,
         device: str | torch.device | None = None, random_state=0,
         n_threads: int | None = None, eigensolver: str = "native",
         subspace_dim: int | None = None, output: str = "torch",
         return_details: bool = False, **knn_kwargs):
    """PAGA graph abstraction and its associated DPT cell ordering.

    Parameters
    ----------
    data : (n_cells, n_dims) array or tensor
        Low-dimensional representation, normally principal components, as
        :func:`dpt` takes it.
    clusters : (n_cells,) Categorical, strings, numbers, or tensor
        Cluster membership used to construct the PAGA graph, coded as
        ``sc.tl.paga`` codes it (see the module documentation). A string, a
        dict, a scalar or None raises ``TypeError``.
    root : int
        Index of the root cell for diffusion pseudotime, in
        ``[0, n_cells)``, with the checks of :func:`dpt`.
    n_neighbors, n_comps, n_dcs : int
        Exact neighbors, diffusion components, and components used by DPT,
        with the checks of :func:`dpt`.
    device : ``None`` (default), ``"auto"``, ``"cpu"`` or a CUDA device
        Selected and checked as in :func:`dpt`, for ``data`` and ``clusters``:
        inputs on a GPU must lie on one GPU. ``None`` runs on the device of
        the inputs (that GPU, without a copy, else the CPU), and ``"auto"``
        keeps inputs on their GPU and runs inputs on the CPU on the current
        GPU when CUDA is available, else on the CPU. A given ``"cuda"``
        without an index is the current GPU, and an input on another GPU
        than a given CUDA device raises ``ValueError`` (no copy between
        GPUs).
    eigensolver : ``"native"``, ``"lanczos"`` or ``"arpack"``
        ``"native"`` (default) is the C++/CUDA replay of SciPy 1.18.1
        ``eigsh`` used by ``sc.tl.diffmap``, as in :func:`dpt`.
        ``"lanczos"`` is an unrestarted Lanczos solver (the only
        one that uses ``subspace_dim``). Its bits depend on the GPU model
        (cuBLAS and cuSOLVER), so it cannot be pinned. ``"native"`` gives
        the same bits on every GPU model and CPU. Both run in the single
        native call. ``"arpack"`` names the eigsh call of Scanpy and runs the
        native replay, as ``"native"`` does.
    random_state
        Integer seed, as in :func:`dpt`.
    n_threads
        Reduction workers of the umap-learn run to reproduce. None or 0
        selects the fixed native one-thread profile, as in :func:`dpt`.
    output : ``"torch"`` or ``"cupy"``
        As in :func:`dpt`: ``"cupy"`` needs a call on a CUDA device.
    return_details : bool
        A boolean, as in :func:`dpt`. Also return the cluster connectivity matrix,
        maximum-connectivity spanning forest, cluster sizes, cluster codes and
        labels, the kNN graph, connectivities, transition matrix, and diffusion
        components.
    knn_kwargs
        Settings of the reference scikit-learn run, as in :func:`dpt`
        (``ddot_kernel``, ``knn_threads``, ``chunk_size``, ``strategy``,
        ``sort_variant``). Omitted settings select the fixed native profile.
        Native calls do not discover configuration through SciPy,
        scikit-learn, joblib, threadpoolctl or numba.

    Returns
    -------
    pseudotime : (n_cells,) float32 tensor
        DPT values in [0, 1], with infinity outside the root component.
    """
    device = input_device(data, device, others=((clusters, "clusters"),))
    choice(output, "output", ("torch", "cupy"))
    require_cupy_device(output, device)
    return_details = flag(return_details, "return_details")
    solver_kind = _eigensolver_kind(eigensolver, subspace_dim)
    # The inputs stay where they are (a NumPy array on the CPU) until every argument check has
    # run, so a refused call does no device work.
    x = coordinates(data, None)
    n_cells = int(x.shape[0])
    root = cell_index(root, n_cells)
    n_neighbors, n_comps, n_dcs = _dpt_arguments(n_cells, n_neighbors, n_comps, n_dcs,
                                                  solver_kind, device)
    seed = _native_seed(random_state, solver_kind)
    subspace = _subspace_dim(subspace_dim, solver_kind)
    threads = reduction_threads(n_threads)
    kind, values, strings, categories = _cluster_input(clusters, None)
    if kind != _STRINGS and int(values.numel()) != n_cells:
        raise ValueError("clusters must contain one label per cell")
    if kind == _STRINGS and len(strings) != n_cells:
        raise ValueError("clusters must contain one label per cell")

    n_neighbors = scanpy_n_neighbors(n_cells, n_neighbors)
    k = min(n_cells - 1, n_neighbors)
    config = _native_knn_options(n_cells, k + 1, knn_kwargs)
    require_cuda_neighbors(k + 1, n_cells, device)
    if torch.device(device).type == "cuda" and x.device.type == "cpu" and values.device.type == "cpu":
        # The label checks of the native coding (missing labels, codes and types), made on the
        # host before any device work. The native call codes the labels again on the device with
        # the same rules.
        ext().paga_cluster_codes(kind, values, strings, x)
    require_finite_before_device(x, device, FINITE_MESSAGE)
    require_copy_room(f"the copy of the coordinates of {n_cells} cells x {x.shape[1]} dimensions and of the "
                      "cluster labels", [copy_bytes(x, device), copy_bytes(values, device)], device)
    # (the call memory of the call on a device, from its first copy: _ext.call_memory)
    with call_memory(device):
        x = x.to(device)
        values = values.to(device)
        # Without the details flag only the pseudotime leaves the native call.
        outputs, n_clusters, numeric_categories, string_categories = ext().paga_pipeline_native(
            x, kind, values, strings, root, n_neighbors, n_comps, n_dcs,
            seed, subspace, *config,
            float(ext().host_log2(float(n_neighbors))), expf_fused(), threads,
            int(solver_kind), bool(return_details))
    if not return_details:
        (pseudotime,) = outputs
        if output == "cupy":
            from tenex.pseudotime.steps import to_cupy
            return to_cupy(pseudotime)
        return pseudotime
    (pseudotime, cluster_conn, cluster_tree, cluster_sizes, idx, dist, dist64,
     conn_indptr, conn_indices, conn_data, trans_indptr, trans_indices, trans_data,
     evals, evecs, codes) = outputs
    cell_conn = _csr(conn_indptr, conn_indices, conn_data, n_cells)
    transition = _csr(trans_indptr, trans_indices, trans_data, n_cells)

    details = {
        "cluster_connectivities": cluster_conn,
        "cluster_connectivities_tree": cluster_tree,
        "cluster_sizes": cluster_sizes,
        "cluster_codes": codes,
        "cluster_labels": _cluster_labels(
            clusters, kind, categories, int(n_clusters), numeric_categories, string_categories),
        "knn_indices": idx,
        "knn_distances": dist,
        "knn_distances64": dist64,
        "connectivities": cell_conn,
        "transitions_sym": transition,
        "eigenvalues": evals,
        "eigenvectors": evecs,
    }
    if output == "cupy":
        from tenex.pseudotime.steps import to_cupy
        return to_cupy(pseudotime), to_cupy(details)
    return pseudotime, details

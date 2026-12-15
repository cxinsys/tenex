"""Pseudotime inference inside TENEX.

TENEX takes the order of the cells along a trajectory as input. This module
implements widely used pseudotime methods in C++ and CUDA, with Python
wrappers that return final torch tensors. Reference-equivalent paths and
native iterative paths have separate numerical tests because independent
eigensolvers and smoothers are not generally bit-identical.

Implemented
  dpt       diffusion pseudotime (Haghverdi et al., 2016) as computed by
            Scanpy with exact neighbors: kNN, UMAP connectivities,
            density-normalized diffusion map, DPT
  paga      PAGA v1.2 cluster graph (Wolf et al., 2019) combined with DPT;
            cluster edge counting, null-model scaling, and graph construction
            run on the CPU or CUDA
  slingshot Slingshot cluster MST and lineage-specific simultaneous curves
  monocle3  exact Monocle 3 1.4.27 learn_graph + order_cells on the CPU
            (native C++ stages), and its main results on a GPU (native
            CUDA stages); monocle3_simpleppt_approximate is a separate
            approximate SimplePPT core

``run(method, data, ...)`` calls any of them on NumPy, torch, CuPy (DLPack)
or AnnData input and returns a ``PseudotimeResult`` with lineage masks and
the cell order; ``tenex.trajectory_grn`` passes such a result to the native
TE pipeline on the GPU. The steps of DPT and PAGA (neighbors, UMAP
connectivities, diffusion map, ...) are separate calls in
``tenex.pseudotime.steps``.

Example
-------
>>> import tenex as tnx
>>> pt = tnx.pseudotime.dpt(pca, root=0)          # torch tensor, values in [0, 1]
>>> order = torch.argsort(pt, stable=True)
>>> result = tnx.pseudotime.run("dpt", pca, root=0, device="cuda")
>>> order = result.order()                        # load_scrna order, on the GPU
"""

from __future__ import annotations

import torch

from tenex.pseudotime._arguments import cell_index
from tenex.pseudotime._arguments import choice as _choice
from tenex.pseudotime._arguments import coordinates
from tenex.pseudotime._arguments import copy_bytes
from tenex.pseudotime._arguments import flag as _flag
from tenex.pseudotime._arguments import input_device as _input_device
from tenex.pseudotime._arguments import require_copy_room
from tenex.pseudotime._arguments import require_cupy_device as _require_cupy_device
from tenex.pseudotime._arguments import require_finite_before_device as _require_finite
from tenex.pseudotime._calls import wrap_module as _wrap_module
from tenex.pseudotime._connectivity import _csr
from tenex.pseudotime._connectivity import expf_fused
from tenex.pseudotime._connectivity import reduction_threads as _reduction_threads
from tenex.pseudotime._diffmap import _dpt_arguments
from tenex.pseudotime._diffmap import _eigensolver_kind
from tenex.pseudotime._diffmap import _native_seed
from tenex.pseudotime._diffmap import _subspace_dim
from tenex.pseudotime._ext import call_memory
from tenex.pseudotime._ext import ext
from tenex.pseudotime._knn import FINITE_MESSAGE as _FINITE_MESSAGE
from tenex.pseudotime._knn import _native_knn_options
from tenex.pseudotime._knn import require_cuda_neighbors as _require_cuda_neighbors
from tenex.pseudotime._knn import scanpy_n_neighbors as _scanpy_n_neighbors
from tenex.pseudotime._monocle3 import monocle3
from tenex.pseudotime._monocle3 import monocle3_simpleppt_approximate
from tenex.pseudotime._paga import paga
from tenex.pseudotime._slingshot import slingshot
from tenex.pseudotime._api import PseudotimeResult
from tenex.pseudotime._api import run

__all__ = ['run', 'PseudotimeResult', 'dpt', 'paga', 'slingshot', 'monocle3', 'monocle3_simpleppt_approximate']


def dpt(data, root: int, *, n_neighbors: int = 15, n_comps: int = 15, n_dcs: int = 10,
        device: str | torch.device | None = None, random_state=0,
        n_threads: int | None = None, eigensolver: str = "native",
        subspace_dim: int | None = None, output: str = 'torch',
        return_details: bool = False, **knn_kwargs):
    """Diffusion pseudotime from a root cell.

    Follows ``sc.pp.neighbors(n_neighbors=n_neighbors, use_rep=...)``,
    ``sc.tl.diffmap(n_comps=n_comps)``, and ``sc.tl.dpt(n_dcs=n_dcs)``.
    The default ``eigensolver="native"`` is a C++/CUDA replay of SciPy 1.18.1
    ``eigsh`` (Arnaud implicitly restarted Lanczos, ``numpy.random.RandomState
    (random_state)`` start vector, libscipy_openblas 0.3.31 SkylakeX kernel
    arithmetic at one BLAS thread); under that contract it reproduces Scanpy
    1.12.4 bit for bit on the validated suite. ``eigensolver="lanczos"`` is
    an unrestarted Lanczos solver (numerically equivalent, not
    bit-exact; the only solver that uses ``subspace_dim``). Its cuBLAS and
    cuSOLVER calls make its bits depend on the GPU model, so it cannot be
    pinned; ``"native"`` gives the same bits on every GPU model and CPU.
    ``eigensolver="arpack"`` names the same eigsh call as Scanpy's ARPACK
    path and runs the native replay, so it gives the results of
    ``"native"`` (SciPy is not called). The replay needs at least four
    cells: with three cells the Krylov subspace of eigsh becomes invariant,
    and SciPy restarts it from a random vector drawn from operating-system
    entropy (``numpy.random.default_rng()``), which cannot be replayed, so
    such a call raises ``ValueError`` before any computation. Neighbors are exact,
    matching Scanpy below 8,192 cells or with ``transformer="sklearn"``.
    Scanpy switches to approximate neighbors above that size by default.

    Parameters
    ----------
    data : (n_cells, n_dims) array or tensor
        Low-dimensional representation, typically principal components: a
        tensor, a NumPy array (any strides), nested sequences or a data
        frame. float32 and float64 keep their dtype. Integer, boolean and
        float16 values are converted to float64, as scikit-learn converts
        them. Complex values raise ``TypeError``. At least one coordinate is
        required, and at least four cells with ``eigensolver="native"`` or
        ``"arpack"`` (three with ``"lanczos"``).
    root : int
        Index of the root cell, in ``[0, n_cells)``. Another type raises
        ``TypeError`` and an index outside that range raises ``ValueError``
        (an ``IndexError`` as well) with every eigensolver, before any
        computation.
    n_neighbors, n_comps, n_dcs : int
        Neighbors (the cell included, at least 2), diffusion components, and
        components used for the pseudotime (Scanpy defaults 15, 15, 10).
        ``n_dcs`` lies in [1, min(n_cells - 1, n_comps)]. With ``"native"``
        ``n_comps`` must be above 2, as in ``sc.tl.diffmap``. With
        ``"lanczos"`` it is at least 1, and at most 64 on CUDA. On CUDA the neighbor search keeps at most 63
        neighbors (``n_neighbors`` at most 62). Values outside these ranges
        raise ``ValueError`` before any computation.
    device : ``None`` (default), ``"auto"``, ``"cpu"`` or a CUDA device
        ``None`` runs on the device of the input: the GPU of an input on a
        GPU (a CUDA tensor or an array with ``__cuda_array_interface__``, no
        copy), else the CPU (NumPy arrays, CPU tensors, sequences).
        ``"auto"`` keeps an input on its GPU and runs an input on the CPU on
        the current GPU when CUDA is available, else on the CPU. A
        given ``"cuda"`` without an index is the current GPU, and an input
        on another GPU than a given CUDA device raises ``ValueError`` (no
        copy between GPUs).
        Both backends are supported. With ``eigensolver="native"`` they give
        the same bits. With ``"lanczos"`` the results can differ in their
        least significant bits. A string, a ``torch.device`` or a CUDA
        index. Another type raises ``TypeError``. A string that names no CPU
        or CUDA device, CUDA when it is not available and a CUDA index that
        is not below the number of visible GPUs raise ``ValueError``.
    random_state
        Integer seed of the start vector (Scanpy default 0): in
        [0, 2**32 - 1] for ``numpy.random.RandomState`` with ``"native"``,
        in [0, 2**63 - 1] with ``"lanczos"``. ``None`` is treated as 0
        because Scanpy's global random state cannot be reproduced natively.
        Another type raises ``TypeError`` and another value ``ValueError``.
    subspace_dim : int, optional
        Krylov dimension of ``"lanczos"`` (None or 0: automatic), above
        ``n_comps``. Another type raises ``TypeError``, a negative value or
        a value with another eigensolver ``ValueError``.
    n_threads
        Reduction workers of the umap-learn run to reproduce. None or 0
        selects the fixed native one-thread profile. They matter for cells
        whose neighbors are all at distance zero. Another type raises
        ``TypeError`` and a value outside [0, 4,194,304] raises
        ``ValueError``.
    output : ``"torch"`` (default) or ``"cupy"``
        Another type raises ``TypeError`` and another string ``ValueError``.
        ``"cupy"`` returns arrays in GPU memory, so it needs a call on a CUDA
        device: with the CPU it raises ``ValueError`` before any computation.
    return_details : bool
        A boolean (``bool`` or ``numpy.bool_``, another type raises
        ``TypeError``). Also return the stage outputs. With every eigensolver (``"native"``,
        ``"lanczos"`` and ``"arpack"``) they come from the same single native
        call as the pseudotime, which
        exports them only after every stage has completed.
    knn_kwargs
        Settings of the reference scikit-learn run (``n_candidates``,
        ``ddot_kernel``, ``knn_threads``, ``chunk_size``, ``strategy``,
        ``sort_variant``; see :func:`tenex.pseudotime.steps.knn`, whose
        ``n_threads`` is ``knn_threads`` here). Omitted settings select the
        fixed native profile. Native calls do not import SciPy, scikit-learn,
        joblib, threadpoolctl or numba to discover configuration.

    Returns
    -------
    pseudotime : (n_cells,) float32 tensor scaled to [0, 1] (``inf`` for
        cells disconnected from the root). With ``return_details`` also a
        dict with the neighbors, connectivities, transition matrix,
        eigenvalues and eigenvectors.
    """
    device = _input_device(data, device)
    _choice(output, "output", ("torch", "cupy"))
    _require_cupy_device(output, device)
    return_details = _flag(return_details, "return_details")
    kind = _eigensolver_kind(eigensolver, subspace_dim)
    x = coordinates(data, None)
    n = int(x.shape[0])
    root = cell_index(root, n)
    n_neighbors, n_comps, n_dcs = _dpt_arguments(n, n_neighbors, n_comps, n_dcs, kind, device)
    n_neighbors = _scanpy_n_neighbors(n, n_neighbors)
    k = min(n - 1, n_neighbors)
    config = _native_knn_options(n, k + 1, knn_kwargs)
    seed = _native_seed(random_state, kind)
    subspace = _subspace_dim(subspace_dim, kind)
    # None and zero select the fixed one-thread native reduction profile.
    threads = _reduction_threads(n_threads)
    _require_cuda_neighbors(k + 1, n, device)
    _require_finite(x, device, _FINITE_MESSAGE)
    # The coordinates go to the device after every argument check, so a refused call does no
    # device work.
    require_copy_room(f"the copy of the coordinates of {n} cells x {x.shape[1]} dimensions",
                      [copy_bytes(x, device)], device)
    # (the call memory of the call on a device, from its first copy: _ext.call_memory)
    with call_memory(device):
        x = x.to(device)
        arguments = (x, root, n_neighbors, n_comps, n_dcs, seed, subspace, *config,
                     float(ext().host_log2(float(n_neighbors))), expf_fused(), threads, int(kind))
        if not return_details:
            pt = ext().dpt_pipeline_native(*arguments)
            return steps.to_cupy(pt) if output == 'cupy' else pt
        # Single native call for the details (dpt_pipeline_details_native),
        # computed by the same dpt_core stages and eigensolvers as
        # dpt_pipeline_native. Python only wraps the two final CSR outputs.
        (pt, idx, dist, conn_indptr, conn_indices, conn_data, trans_indptr, trans_indices,
         trans_data, evals, evecs) = ext().dpt_pipeline_details_native(*arguments)
        details = {'knn_indices': idx, 'knn_distances': dist,
                   'connectivities': _csr(conn_indptr, conn_indices, conn_data, n),
                   'transitions_sym': _csr(trans_indptr, trans_indices, trans_data, n),
                   'eigenvalues': evals, 'eigenvectors': evecs}
        if output == 'cupy':
            return steps.to_cupy(pt), steps.to_cupy(details)
        return pt, details


_wrap_module(globals(), __all__)

from tenex.pseudotime import steps  # noqa: E402  (the documented submodule of the steps of DPT and PAGA)
from tenex.pseudotime import ops  # noqa: E402  (alias submodule for low-level pseudotime building blocks)
__all__ = [*__all__, 'steps', 'ops']

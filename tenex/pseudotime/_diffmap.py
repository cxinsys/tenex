"""Diffusion map and diffusion pseudotime (DPT).

Follows ``Neighbors.compute_transitions``, ``Neighbors.compute_eigen``,
``DPT._get_dpt_row`` and ``DPT._set_pseudotime`` of Scanpy (Wolf et al.,
2018, BSD-3-Clause, Copyright (c) 2025 scverse and (c) 2017 F. Alexander
Wolf, P. Angerer, Theis Lab; license text in THIRD_PARTY_NOTICES and
``tenex/csrc/third_party/scanpy/LICENSE``), which implement the DPT of
Haghverdi et al. (2016).

The transition matrix, its leading eigenspace, connected components and the
pseudotime are computed by the C++/CUDA operators in ``tenex/csrc``.  The
default eigensolver (``"native"``) replays SciPy 1.18.1 ``eigsh`` (the Arnaud
implicitly restarted Lanczos method) in C++ and CUDA without SciPy; the CUDA
replay keeps every intermediate in device memory.  ``"lanczos"`` is an
unrestarted Lanczos solver.  ``"arpack"`` names the same eigsh call and runs
the native replay as well.
"""

from __future__ import annotations

import torch

from tenex.pseudotime._arguments import LARGEST_INTEGER
from tenex.pseudotime._arguments import array_argument
from tenex.pseudotime._arguments import cell_index
from tenex.pseudotime._arguments import flag
from tenex.pseudotime._arguments import integer
from tenex.pseudotime._arguments import seed as _seed
from tenex.pseudotime._connectivity import _csr
from tenex.pseudotime._ext import ext
from tenex._device_copy import to_device

# Largest number of eigenpairs of the Lanczos solver on CUDA.
_CUDA_LANCZOS_COMPONENTS = 64


def _parts(matrix: torch.Tensor, name: str = "conn"):
    if not isinstance(matrix, torch.Tensor):
        raise TypeError(f"{name} must be a torch tensor (a CSR matrix), got {type(matrix).__name__}")
    if matrix.ndim != 2:
        raise ValueError(f"{name} must be a two-dimensional (square CSR) matrix, got {matrix.ndim} "
                         "dimensions")
    if int(matrix.shape[0]) != int(matrix.shape[1]):
        raise ValueError(f"{name} must be a square CSR matrix, got shape {tuple(int(size) for size in matrix.shape)}")
    if matrix.layout in (torch.sparse_bsr, torch.sparse_bsc):
        # Every entry of every stored block is a stored entry of the CSR matrix (also a zero).
        matrix = matrix.to_sparse()
    if matrix.layout != torch.sparse_csr:
        matrix = matrix.to_sparse_csr()
    return (matrix.crow_indices().to(torch.int64).contiguous(), matrix.col_indices().to(torch.int64).contiguous(),
            ext().to_float32(matrix.values()))


def transitions_sym(conn: torch.Tensor) -> torch.Tensor:
    """Density-normalized symmetric transition matrix (Coifman et al., 2005).

    ``conn`` is the symmetric float32 CSR connectivity matrix (sorted
    indices), as returned by :func:`umap_connectivities`. Row pointers or
    column indices that do not describe a square CSR matrix raise
    ``ValueError``.
    """
    parts = _parts(conn)
    n = conn.shape[0]
    indptr, indices, data = ext().transitions_sym(*parts)
    return _csr(indptr, indices, data, n)


def _eigensolver_kind(solver: str, subspace_dim=None):
    """0: native eigsh replay, 1: unrestarted Lanczos. ``"arpack"`` names the eigsh call of
    Scanpy (SciPy ARPACK), which the native replay computes without SciPy."""
    if not isinstance(solver, str):
        raise TypeError("eigensolver must be 'native', 'lanczos' or 'arpack'")
    if solver in ("native", "arpack"):
        if subspace_dim is not None and integer(subspace_dim, "subspace_dim") != 0:
            raise ValueError("subspace_dim applies only to eigensolver='lanczos'. The native eigsh "
                             "replay uses SciPy's default Krylov dimension")
        return 0
    if solver == "lanczos":
        return 1
    raise ValueError("eigensolver must be 'native', 'lanczos' or 'arpack'")


def _component_count(n_cells: int, n_comps, kind: int, device, scanpy: bool = False) -> int:
    """The number of eigenpairs that the solver computes (n_comps capped at n_cells - 1),
    after the limits of the solvers and, with ``scanpy``, the check of sc.tl.diffmap."""
    n_comps = integer(n_comps, "n_comps", maximum=LARGEST_INTEGER)
    if scanpy and n_comps <= 2:
        raise ValueError("Provide any value greater than 2 for `n_comps` (as sc.tl.diffmap)")
    if n_comps < 1:
        raise ValueError(f"n_comps must be at least 1, got {n_comps}")
    count = min(n_cells - 1, n_comps)
    if kind == 1 and torch.device(device).type == "cuda" and count > _CUDA_LANCZOS_COMPONENTS:
        raise ValueError(
            f"eigensolver='lanczos' computes at most {_CUDA_LANCZOS_COMPONENTS} diffusion "
            f"components on CUDA, got n_comps={n_comps}. Use device='cpu' for more")
    return count


def _dpt_arguments(n_cells: int, n_neighbors, n_comps, n_dcs, kind: int, device):
    """Checked counts of dpt and paga: (n_neighbors, n_comps, n_dcs) as integers.

    Mirrors the checks of sc.tl.diffmap and DPT(n_dcs) (Scanpy raises in both cases) and the
    limits of the solvers, before any computation."""
    if n_cells < 3:
        raise ValueError(f"at least three cells are required, got {n_cells}")
    if kind == 0 and n_cells < 4:
        # (with three cells the Krylov subspace of eigsh is invariant, and SciPy restarts it from a vector of
        # numpy.random.default_rng(), seeded from operating-system entropy, which the replay cannot reproduce)
        raise ValueError(
            f"eigensolver='native' (and 'arpack') needs at least four cells, got {n_cells}: with three cells the "
            "Krylov subspace of SciPy eigsh becomes invariant and SciPy restarts it from a random vector drawn from "
            "operating-system entropy, which the native replay cannot reproduce. Use eigensolver='lanczos'")
    n_neighbors = integer(n_neighbors, "n_neighbors", 2, LARGEST_INTEGER)
    count = _component_count(n_cells, n_comps, kind, device, scanpy=kind == 0)
    n_dcs = integer(n_dcs, "n_dcs")
    if n_dcs < 1:
        raise ValueError(f"n_dcs must be at least 1, got {n_dcs}")
    if n_dcs > count:
        raise ValueError(f"Cannot instantiate using `n_dcs`={n_dcs}: only {count} "
                         "diffusion components are computed (as Scanpy DPT)")
    return n_neighbors, integer(n_comps, "n_comps"), n_dcs


def _subspace_dim(subspace_dim, kind: int) -> int:
    """The Lanczos subspace dimension: None or 0 selects it automatically."""
    if subspace_dim is None:
        return 0
    value = integer(subspace_dim, "subspace_dim", 0, LARGEST_INTEGER)
    if kind == 0 and value != 0:
        raise ValueError("subspace_dim applies only to eigensolver='lanczos'")
    return value


def _native_seed(random_state, kind: int) -> int:
    """Integer seed of the native solvers. Scanpy's random_state=None uses the
    global NumPy random state, which cannot be reproduced natively; it maps to
    0 (the Scanpy default). eigensolver='native' reproduces
    numpy.random.RandomState(random_state) and takes [0, 2**32 - 1]; the Lanczos
    solver takes [0, 2**63 - 1]."""
    if kind == 1:
        return _lanczos_seed(random_state)
    return _seed(random_state, 2**32 - 1)


def _lanczos_seed(random_state) -> int:
    """Seed of diffusion_map(solver="lanczos"): a non-negative integer (None: 0)."""
    return _seed(random_state, 2**63 - 1)


def diffusion_map(transitions: torch.Tensor, n_comps: int = 15, *, random_state=0,
                  subspace_dim: int | None = None, return_residuals: bool = False,
                  solver: str = "native"):
    """Leading eigenvalues and eigenvectors of ``transitions`` in decreasing order.

    Returns float32 tensors ``(n_comps,)`` and ``(n, n_comps)`` on the device
    of ``transitions``. ``solver="native"`` (default) is the C++ or CUDA replay of SciPy
    1.18.1 ``eigsh(transitions, k=n_comps, which='LM', v0=RandomState(random_state)
    .standard_normal(n))``, without SciPy. ``solver="lanczos"`` is an
    unrestarted Lanczos solver: by default it selects a conservative
    Krylov dimension from the matrix size and expands it when the Ritz
    residual exceeds the convergence threshold; ``subspace_dim`` fixes that
    dimension (Lanczos only). ``solver="arpack"`` names the same eigsh call
    as ``"native"`` and runs the native replay (SciPy is not called). With
    ``return_residuals=True`` a float64 tensor with one value for each pair is
    also returned: the Ritz residual estimates of the solver with ``"native"``
    and ``"lanczos"``, and with ``"arpack"`` the residual norms
    ``||transitions v - lambda v||`` of the returned pairs, computed natively in float64
    from the float32 matrix values, eigenvalues and eigenvectors.

    ``transitions`` is a square CSR matrix with finite values. Row pointers or column
    indices that do not describe one, or values that are not finite, raise
    ``ValueError`` with every solver. ``n_comps`` is an integer of at least
    one (capped at the number of rows minus one). The native solver computes
    as many eigenpairs as the matrix allows on both devices, and the Lanczos
    solver at most 64 eigenpairs on CUDA (more raise ``ValueError``).
    ``random_state`` is an integer seed (``None``: 0) in [0, 2**32 - 1] for
    the native solver and in [0, 2**63 - 1] for the Lanczos solver.
    ``n_comps`` and ``subspace_dim`` are at most 2**63 - 1, ``solver`` is a
    string and ``return_residuals`` a boolean. Another type raises
    ``TypeError`` and another value ``ValueError``, before any computation.
    """
    if not isinstance(transitions, torch.Tensor):
        raise TypeError(f"transitions must be a torch tensor (a CSR matrix), got {type(transitions).__name__}")
    if transitions.ndim != 2:
        raise ValueError(f"transitions must be a two-dimensional (square CSR) matrix, got {transitions.ndim} "
                         "dimensions")
    if int(transitions.shape[0]) != int(transitions.shape[1]):
        raise ValueError("transitions must be a square CSR matrix, got shape "
                         f"{tuple(int(size) for size in transitions.shape)}")
    # The settings are checked before the matrix is converted (no device work before a refusal).
    n = transitions.shape[0]
    return_residuals = flag(return_residuals, "return_residuals")
    kind = _eigensolver_kind(solver, subspace_dim)
    if n < 2:
        raise ValueError("the matrix must have at least two rows")
    n_comps = _component_count(n, n_comps, kind, transitions.device)
    if kind == 0:
        seed = _native_seed(random_state, kind)
    else:
        seed = _lanczos_seed(random_state)
        subspace = _subspace_dim(subspace_dim, kind)
    indptr, indices, data = _parts(transitions, "transitions")
    ext().csr_check(indptr, indices, data)
    if kind == 0:
        ev, vec, residuals = ext().symmetric_eigen_arnaud(indptr, indices, data, int(n_comps), seed)
    else:
        ev, vec, residuals = ext().symmetric_eigen_native(
            indptr, indices, data, int(n_comps), seed, subspace)
    out = (ext().to_float32(ev), ext().to_float32(vec))
    if return_residuals and solver == "arpack":
        # The residual norms of the returned float32 pairs, as for Scanpy's ARPACK call.
        residuals = ext().eigen_residual_norms(indptr, indices, data, *out)
    return (*out, residuals) if return_residuals else out


def connected_components(conn: torch.Tensor) -> torch.Tensor:
    """Component label (the smallest member) of every cell.

    ``conn`` is a square CSR matrix. Row pointers or column indices that do
    not describe one raise ``ValueError``.
    """
    indptr, indices, _ = _parts(conn)
    return ext().components(indptr, indices)


def dpt_from_diffmap(evals: torch.Tensor, evecs: torch.Tensor, root: int, n_dcs: int = 10,
                     conn: torch.Tensor | None = None) -> torch.Tensor:
    """Diffusion pseudotime from the root, scaled to a maximum of 1 (float32).

    Components with eigenvalue >= 0.9994 (the stationary state) enter with
    weight one, as in Scanpy. With ``conn``, cells outside the connected
    component of the root get ``inf``.

    ``evecs`` has one row for each cell and one column for each eigenvalue of
    ``evals``. The first ``n_dcs`` columns are used: ``n_dcs`` is an integer
    from one to the number of columns. ``root`` is an integer cell index in
    ``[0, n_cells)``, and ``conn`` has one row for each cell. A wrong type
    raises ``TypeError``, and a value outside these ranges or arrays whose
    shapes do not agree raise ``ValueError``.
    """
    array_argument(evals, "evals")
    array_argument(evecs, "evecs")
    # The arguments are checked before the arrays are converted or moved (no device work before
    # a refusal).
    evecs = torch.as_tensor(evecs)
    if evecs.ndim != 2:
        raise ValueError("evecs must be two-dimensional (one row for each cell)")
    dev = evecs.device
    ev = torch.as_tensor(evals)
    if ev.ndim != 1:
        raise ValueError("evals must be one-dimensional")
    if ev.shape[0] != evecs.shape[1]:
        raise ValueError(f"evals must hold one eigenvalue for each column of evecs, got "
                         f"{ev.shape[0]} eigenvalues for {evecs.shape[1]} columns")
    n_dcs = integer(n_dcs, "n_dcs", 1, int(evecs.shape[1]))
    n_cells = int(evecs.shape[0])
    # The root is checked before the components of ``conn`` are computed.
    root = cell_index(root, n_cells)
    if conn is not None and not isinstance(conn, torch.Tensor):
        raise TypeError(f"conn must be None or a torch tensor, got {type(conn).__name__}")
    if conn is not None and conn.ndim != 2:
        raise ValueError(f"conn must be a two-dimensional (square CSR) matrix, got {conn.ndim} "
                         "dimensions")
    if conn is not None and int(conn.shape[0]) != n_cells:
        raise ValueError(f"conn must have one row for each row of evecs, got {int(conn.shape[0])} "
                         f"rows for {n_cells} cells")
    ev = ext().to_float32(to_device(ev, dev))[:n_dcs].contiguous()      # (from another GPU through the host)
    B = ext().to_float32(evecs)[:, :n_dcs].contiguous()
    labels = to_device(connected_components(conn), dev) if conn is not None else torch.empty(0, dtype=torch.int64)
    return ext().dpt(ev, B, root, labels)

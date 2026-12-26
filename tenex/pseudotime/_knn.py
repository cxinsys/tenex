"""Exact k nearest neighbors, bit-identical to scikit-learn brute force.

Scanpy finds the neighbors of up to 8,191 cells (and of any number of cells
with ``transformer="sklearn"``) with ``KNeighborsTransformer(
algorithm="brute")``. scikit-learn (``EuclideanArgKmin``, BSD-3-Clause)
computes, for every pair,

    d2 = max(0, (|x|^2 + (-2 x.y)) + |y|^2)          in float64

where ``|x|^2`` is the BLAS ``ddot`` of the row and ``-2 x.y`` an element of
BLAS ``dgemm`` with alpha = -2. It keeps the k smallest d2 in a heap, sorts
them, and returns their square roots.

The C++/CUDA implementation (``tenex/csrc/pseudotime*``) reproduces these
numbers. On the GPU, a float32 search proposes candidates, the candidates are
scored with the formula above, and a rigorous error bound certifies that no
other point can enter the k nearest; rows that the bound cannot certify are
scored against every point. ``ddot`` follows the accumulation order of the
OpenBLAS kernel of this CPU (SkylakeX or Haswell, kernel/x86_64/ddot*.c), and
each element of ``dgemm`` is accumulated in feature order. When distances tie
at the boundary of the k nearest (duplicated cells), the heaps of
scikit-learn, including its split of the points across OpenMP threads, are
replayed so that the same tied neighbor is kept.
"""

from __future__ import annotations

import operator
import sys

import numpy as np
import torch

from tenex.pseudotime._arguments import LARGEST_INTEGER
from tenex.pseudotime._arguments import coordinates
from tenex.pseudotime._arguments import input_device
from tenex.pseudotime._arguments import integer
from tenex.pseudotime._arguments import require_finite_before_device
from tenex.pseudotime._arguments import copy_bytes
from tenex.pseudotime._arguments import require_copy_room

from tenex.pseudotime._ext import call_memory
from tenex.pseudotime._ext import ext

# Explicit reference settings: the extended ddot names, the integer and
# strategy checks, and an explicit sort_variant. With ddot_kernel, n_threads,
# chunk_size, strategy and sort_variant all given, no reference library
# (SciPy, scikit-learn, joblib, threadpoolctl) is imported.
# Codes as in _blas._CODES: family (bit 0: SkylakeX 0, Haswell 1) | tail << 1
# (0 scalar FMA, 1 scalar, 2 GCC-vectorized).
_DDOT_KERNELS = {
    'skylakex': 0,
    'haswell': 1,
    'skylakex_scalar': 2,
    'haswell_scalar': 3,
    'skylakex_vectorized': 4,
    'haswell_vectorized': 5,
    **({'apple_dot': 6} if sys.platform == 'darwin' else {}),
}
_STRATEGIES = ('auto', 'parallel_on_X', 'parallel_on_Y')

# The CUDA neighbor search scores at most 64 candidates of a cell: the k_heap neighbors and the
# next one (the cell itself included).
_CUDA_CANDIDATES = 64
# The message of the native search for coordinates that are not finite.
FINITE_MESSAGE = "kNN input must contain only finite values"


def require_cuda_neighbors(k_heap: int, n_cells: int, device) -> None:
    """The limit of the CUDA neighbor search (the native search checks it as well), before any
    device work."""
    if torch.device(device).type == "cuda" and min(k_heap + 1, n_cells) > _CUDA_CANDIDATES:
        raise ValueError(
            f"the CUDA neighbor search keeps at most {_CUDA_CANDIDATES - 1} neighbors of a cell "
            f"(the cell itself included), got {k_heap} (dpt, paga and scanpy_neighbors search "
            'n_neighbors + 1). Use device="cpu" for more neighbors.')


def _ddot_kernel_code(name) -> int:
    """Code of a reference ddot contract; None selects TENEX's fixed profile.

    The family names use scalar FMA tails, ``_scalar`` selects an unfused
    scalar tail and ``_vectorized`` the GCC-vectorized tail. The name
    describes the reference run; it does not select a CPU fallback.
    """
    if name is None:
        return _DDOT_KERNELS['skylakex']
    if not isinstance(name, str):
        raise TypeError(f'ddot_kernel must be None or a string, got {type(name).__name__}')
    if name not in _DDOT_KERNELS:
        raise ValueError('ddot_kernel must be None or one of ' + ', '.join(_DDOT_KERNELS))
    return _DDOT_KERNELS[name]


def _config_integer(value, name: str, *, minimum: int = 1, maximum: int | None = None) -> int:
    """An integer setting in [minimum, maximum]: a boolean, a float or another type raises
    ``TypeError``, a value outside the range ``ValueError``."""
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f'{name} must be an integer, not a boolean')
    try:
        result = operator.index(value)
    except TypeError as error:
        raise TypeError(f'{name} must be an integer, got {type(value).__name__}') from error
    if result < minimum or (maximum is not None and result > maximum):
        bound = f'[{minimum}, {maximum}]' if maximum is not None else f'>= {minimum}'
        raise ValueError(f'{name} must be an integer {bound}, got {result}')
    return int(result)


def _candidates(n_candidates, k_heap: int) -> int:
    """The float32 candidates of a row on the GPU: ``k_heap + 17`` for None, otherwise a
    positive integer (at most the int64 range)."""
    if n_candidates is None:
        return k_heap + 17
    return _config_integer(n_candidates, 'n_candidates', maximum=LARGEST_INTEGER)


def numpy_blas():
    """Native ddot profile: SkylakeX order, one thread, LP64 split table.

    This specifies TENEX arithmetic, not the installed NumPy provider.
    ``_blas.blas_profile`` is only called explicitly, to profile a reference environment.
    """
    return 0, 1, True


def sklearn_parallel_config(n_samples: int, *, n_threads: int | None = None,
                            chunk_size: int | None = None, strategy: str | None = None,
                            sort_variant: int | None = None, threads_name: str = "n_threads"):
    """Strategy, OpenMP threads, chunk size and final sort that scikit-learn
    ArgKmin would use.

    They only matter for rows with tied distances. Omitted settings select
    TENEX's fixed native profile, independently of optional packages and
    environment variables.
    The final sort is the introsort of scikit-learn >= 1.9 (1) or the
    quicksort of earlier versions (0). A setting that is given is validated
    and used as is. No joblib or scikit-learn discovery is performed.
    ``threads_name`` is the name of the worker count in the messages (``knn_threads`` of DPT and PAGA).
    """
    if n_threads is None:
        n_threads = 1
    if chunk_size is None:
        chunk_size = 256
    if strategy is None:
        strategy = 'auto'
    if sort_variant is None:
        sort_variant = 1
    n_threads = _config_integer(n_threads, threads_name, maximum=LARGEST_INTEGER)
    chunk_size = _config_integer(chunk_size, 'chunk_size', maximum=LARGEST_INTEGER)
    sort_variant = _config_integer(sort_variant, 'sort_variant', minimum=0, maximum=1)
    if not isinstance(strategy, str):
        raise TypeError(f'strategy must be a string, got {type(strategy).__name__}')
    if strategy not in _STRATEGIES:
        raise ValueError('strategy must be one of ' + ', '.join(_STRATEGIES) + f', got {strategy!r}')
    if strategy == 'auto':
        # the same samples are queried and searched (n_samples_X == n_samples_Y)
        on_y = not (4 * chunk_size * n_threads < n_samples)
    else:
        on_y = strategy == 'parallel_on_Y'
    return bool(on_y), int(n_threads), int(chunk_size), int(sort_variant)


def _as_tensor(data, device) -> torch.Tensor:
    return coordinates(data, device)


def _knn(data, k_heap: int, n_out: int, *, device=None, n_candidates: int | None = None,
         ddot_kernel: str | None = None, n_threads: int | None = None,
         chunk_size: int | None = None, strategy: str | None = None,
         sort_variant: int | None = None, metric: int = 0):
    device = input_device(data, device)
    # The coordinates go to the device after every argument check, so a refused call does no
    # device work.
    Xt = _as_tensor(data, None)
    n = Xt.shape[0]
    k_heap = integer(k_heap, "n_neighbors", 1, n)
    if metric == 1:
        # KDTree uses dimension-ordered squared differences, not BLAS ddot.
        kern = 0
    else:
        kern = _ddot_kernel_code(ddot_kernel)
    on_y, thr, chunk, sort_variant = sklearn_parallel_config(n, n_threads=n_threads, chunk_size=chunk_size,
                                                             strategy=strategy, sort_variant=sort_variant)
    m = _candidates(n_candidates, k_heap)
    require_cuda_neighbors(k_heap, n, device)
    require_finite_before_device(Xt, device, FINITE_MESSAGE)
    require_copy_room(f"the copy of the coordinates of {n} cells x {Xt.shape[1]} dimensions",
                      [copy_bytes(Xt, device)], device)
    # (the call memory of the call on a device, from its first copy: _ext.call_memory)
    with call_memory(device):
        Xt = Xt.to(device)
        idx, dist, d2, stats, tie_rows = ext().knn(Xt, int(k_heap), int(n_out), int(m), kern, on_y, thr, chunk,
                                                   sort_variant, int(metric))
    return idx, dist, d2, stats


def _native_knn_options(n_samples: int, k_heap: int, kwargs: dict):
    """Scalar kNN configuration passed to a composite native pipeline (DPT, PAGA): the settings of :func:`knn`, with
    its worker count ``n_threads`` named ``knn_threads`` there (``n_threads`` of those functions is the worker count of
    the UMAP reductions)."""
    options = dict(kwargs)
    n_candidates = options.pop("n_candidates", None)
    ddot_kernel = options.pop("ddot_kernel", None)
    n_threads = options.pop("knn_threads", None)
    chunk_size = options.pop("chunk_size", None)
    strategy = options.pop("strategy", None)
    sort_variant = options.pop("sort_variant", None)
    if options:
        names = ", ".join(sorted(options))
        raise TypeError(f"unsupported kNN keyword arguments: {names}")
    kernel = _ddot_kernel_code(ddot_kernel)
    on_y, threads, chunk, sort_variant = sklearn_parallel_config(
        n_samples, n_threads=n_threads, chunk_size=chunk_size, strategy=strategy,
        sort_variant=sort_variant, threads_name="knn_threads")
    candidates = _candidates(n_candidates, k_heap)
    return candidates, int(kernel), on_y, threads, chunk, sort_variant


def knn(data, n_neighbors: int, *, device: str | torch.device | None = None,
        n_candidates: int | None = None, ddot_kernel: str | None = None,
        n_threads: int | None = None, chunk_size: int | None = None,
        strategy: str | None = None,
        sort_variant: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """k nearest neighbors of every row of ``data`` among all rows, like
    ``sklearn.neighbors.NearestNeighbors(n_neighbors, algorithm="brute").kneighbors(data)``.

    Parameters
    ----------
    data : (n, d) array or tensor
        float32 and float64 keep their dtype. Integer, boolean and float16
        values become float64, as scikit-learn converts them, and nested
        sequences and data frames are accepted. Complex values raise
        ``TypeError``.
    n_neighbors : int
        Number of neighbors, the point itself included, in [1, n]. On CUDA
        at most 63. Another type raises ``TypeError`` and another value
        ``ValueError``, before any computation.
    device : ``None`` (default), ``"auto"``, ``"cpu"`` or a CUDA device
        The device that computes and holds the outputs, for every form of
        ``data``: a string, a ``torch.device`` or a CUDA index. ``None`` runs
        on the device of the input: the GPU of an input on a GPU (a CUDA
        tensor or an array with ``__cuda_array_interface__``, no copy), else
        the CPU. ``"auto"`` keeps an input on its GPU and runs an input on
        the CPU on the current GPU when CUDA is available, else on the CPU.
        A given ``"cuda"`` without an
        index is the current GPU, and an input on another GPU than a given CUDA
        device raises ``ValueError`` (no copy between GPUs). Another type
        raises ``TypeError``. A string that names no CPU or CUDA device, CUDA
        when it is not available and a CUDA index that is not below the number
        of visible GPUs raise ``ValueError``, before any computation.
    n_candidates : int, optional
        float32 candidates of a row scored exactly on the GPU (default
        ``n_neighbors + 17``), an integer from 1 to 2**63 - 1. Any value
        gives the same result. A larger value lets fewer rows fall back to a
        full scan.
    ddot_kernel : str, optional
        Summation order of the squared norms in the reference run.
        ``"skylakex"`` and ``"haswell"`` select the OpenBLAS kernel family
        with scalar FMA tails; append ``"_scalar"`` for unfused scalar tails
        or ``"_vectorized"`` for GCC-vectorized tails. None selects the
        fixed SkylakeX FMA reference order, without detecting SciPy's BLAS.
        On macOS, ``"apple_dot"`` uses PyTorch CPU double dot for the row
        norms when comparing with an Accelerate reference.
    n_threads, chunk_size, strategy
        OpenMP threads and ``pairwise_dist_chunk_size`` (integers from 1 to
        2**63 - 1) and ``pairwise_dist_parallel_strategy`` (``"auto"``,
        ``"parallel_on_X"`` or ``"parallel_on_Y"``) of the scikit-learn run
        to reproduce (they decide which of several tied neighbors is kept).
        None selects one thread, chunk size 256, and strategy ``"auto"``,
        respectively.
        For these settings, ``n_candidates``, ``ddot_kernel`` and
        ``sort_variant`` another type (a boolean or a float for an integer, a
        non-string for a name) raises ``TypeError`` and another value
        ``ValueError``, before any computation.
    sort_variant : 0 | 1 | None
        Final sort of the reference run: 0 the quicksort of scikit-learn
        before 1.9, 1 the introsort of scikit-learn 1.9 and later. None
        selects 1. Native calls never import reference packages to discover
        omitted settings. To replay a reference environment, pass its
        settings explicitly.

    Returns
    -------
    indices : (n, n_neighbors) int64 tensor, ordered by distance
    distances : (n, n_neighbors) float32 tensor

    Raises
    ------
    ValueError
        If ``data`` is not finite, if the squared norm of a row (float64) is
        above about 4.49e307, a length of about 6.7e153 (squared distances can then
        exceed the largest float64 number although ``data`` is finite), or if a
        distance exceeds the float32 range of the output (about 3.4e38).
        Shift or rescale such coordinates. The same limits hold on the CPU
        and on CUDA, and for every function that searches neighbors.
    """
    idx, dist, _, _ = _knn(data, n_neighbors, n_neighbors, device=device, n_candidates=n_candidates,
                           ddot_kernel=ddot_kernel, n_threads=n_threads, chunk_size=chunk_size,
                           strategy=strategy, sort_variant=sort_variant)
    ext().require_float32_distances(dist)
    return idx, dist


def _is_f32(data) -> bool:
    return getattr(data, 'dtype', None) not in (np.float64, torch.float64)


def scanpy_n_neighbors(n_cells: int, n_neighbors: int) -> int:
    """``n_neighbors`` as ``sc.pp.neighbors`` adjusts it for very small datasets.

    ``n_cells`` and ``n_neighbors`` are integers from 1 to 2**63 - 1. Another type raises
    ``TypeError`` and another value ``ValueError``.
    """
    n_cells = integer(n_cells, "n_cells", 1, LARGEST_INTEGER)
    n_neighbors = integer(n_neighbors, "n_neighbors", 1, LARGEST_INTEGER)
    if n_neighbors > n_cells:
        return 1 + int(0.5 * n_cells)
    return n_neighbors


def scanpy_neighbors(data, n_neighbors: int = 15, *, device=None, **kwargs):
    """``knn_indices`` and ``knn_distances`` of ``sc.pp.neighbors`` with exact
    neighbors (the brute-force ``KNeighborsTransformer`` that Scanpy uses
    below 8,192 cells or with ``transformer="sklearn"``).

    The transformer asks scikit-learn for ``n_neighbors + 1`` neighbors
    (``n_neighbors`` is capped at ``n_cells - 1``) and Scanpy keeps the first
    ``n_neighbors``. Scanpy then sets the distance of each cell to itself to
    zero. ``device`` is selected and checked as in :func:`knn` (``None``: the
    device of the input).
    """
    idx, dist, _ = scanpy_neighbors64(data, n_neighbors, device=device, **kwargs)
    ext().require_float32_distances(dist)
    return idx, dist


def scanpy_neighbors64(data, n_neighbors: int = 15, *, device=None, **kwargs):
    """As :func:`scanpy_neighbors`, plus the distances in float64 as Scanpy
    stores them (``Neighbors.distances``): the float32 distances of
    scikit-learn for float32 input, the float64 square roots for float64."""
    device = input_device(data, device)
    data = _as_tensor(data, None)
    n = data.shape[0]
    if n < 2:
        raise ValueError(f"at least two cells are required, got {n}")
    n_neighbors = scanpy_n_neighbors(n, integer(n_neighbors, "n_neighbors", 1, LARGEST_INTEGER))
    k = min(n - 1, n_neighbors)
    idx, dist, d2, _ = _knn(data, k + 1, min(k + 1, n_neighbors), device=device, **kwargs)
    dist, dist64 = ext().scanpy_post(idx, dist, d2, _is_f32(data), True)
    return idx, dist, dist64

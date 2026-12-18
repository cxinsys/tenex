"""Monocle 3 principal graph and pseudotime.

``monocle3`` runs Monocle 3 1.4.27 ``learn_graph`` + ``order_cells`` on a UMAP
embedding in one native call. On the CPU (the default) it is exact: the partition loop with its
Hartigan-Wong k-means initialization, SimplePPT, ``connect_tips`` loop closure
(including the Louvain random draws), ``prune_tree``, the projection of the
cells onto the principal graph and the geodesic ordering. The stages are
native C++ implementations (``tenex/csrc/trajectory/reference_rng``,
``principal_graph``, ``monocle3_graph`` and ``louvain_rng``) that use the
Mersenne-Twister random number stream of the reference. Their results equal
Monocle 3 1.4.27 with OpenBLAS 0.3.33 at one thread on the Cooperlake/SkylakeX
dispatch, whose BLAS and LAPACK routines the extension reproduces natively.
The default CUDA path accelerates cell-level work including SimplePPT
(``tenex/csrc/monocle3_cuda.cu``, ``trajectory/monocle3_graph/monocle3_device_pipeline.cpp``).
Rounding in SimplePPT can change the graph and cell order. On CUDA,
``reference=True`` selects the reference CPU arithmetic for SimplePPT and
retains GPU searches and nearest-point assignments.

``monocle3_simpleppt_approximate`` is a SimplePPT-style approximation
(linspace-seeded Lloyd initialization, projection on every tree edge,
continuous tree geodesic). It is not Monocle 3.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from tenex.pseudotime._arguments import CellIndexError
from tenex.pseudotime._arguments import LARGEST_INTEGER
from tenex.pseudotime._arguments import cell_index
from tenex.pseudotime._arguments import choice
from tenex.pseudotime._arguments import coordinates
from tenex.pseudotime._arguments import default_device
from tenex.pseudotime._arguments import device as device_argument
from tenex.pseudotime._arguments import flag
from tenex.pseudotime._arguments import gpu_array
from tenex.pseudotime._arguments import host_array
from tenex.pseudotime._arguments import input_device
from tenex.pseudotime._arguments import integer
from tenex.pseudotime._arguments import is_auto
from tenex.pseudotime._arguments import REAL_DTYPES
from tenex.pseudotime._arguments import real
from tenex.pseudotime._arguments import require_cupy_device
from tenex.pseudotime._arguments import require_finite_before_device
from tenex.pseudotime._arguments import type_name
from tenex.pseudotime._arguments import copy_bytes
from tenex.pseudotime._arguments import require_copy_room

from tenex.pseudotime._ext import ext


def _count(value, name: str, minimum: int = 1) -> int:
    """An integer count from ``minimum`` to 2**63 - 1."""
    return integer(value, name, minimum, LARGEST_INTEGER)


def _positive(value, name: str, zero: bool = False) -> float:
    """A finite positive real number (gamma, sigma, tolerance), or a finite one of at least 0 with
    ``zero`` (eps, which Monocle 3 takes as 0 too: no early stop)."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer,
                                                                     np.floating)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    rule = "finite and at least 0" if zero else "finite and positive"
    try:
        result = float(value)
    except OverflowError as error:   # (an integer beyond the binary64 range)
        raise ValueError(f"{name} must be {rule}, got an integer beyond the binary64 range") from error
    if not (math.isfinite(result) and (result >= 0.0 if zero else result > 0.0)):
        raise ValueError(f"{name} must be {rule}, got {result}")
    return result


def _state_words(state: torch.Tensor) -> None:
    """The rule of the native generator state (kind 10403, a position from 0 to 624 or above 625,
    words not all zero), checked before the scope rules on every device, with the message of the
    native check."""
    words = state.tolist()
    if words[0] != 10403 or words[1] < 0 or words[1] == 625 or not any(words[2:]):
        raise ValueError("rng_state is not a Mersenne-Twister state with inversion normals and rejection "
                         "sampling (kind 10403, position from 0 to 624 or above 625, Mersenne-Twister words "
                         "not all zero)")


def _codes(labels, n_cells: int, name: str) -> torch.Tensor:
    """One-based integer codes of the factor levels (level order)."""
    if isinstance(labels, (str, bytes, dict, set, frozenset)) or (
            labels.ndim == 0 if isinstance(labels, (np.ndarray, torch.Tensor))
            else np.ndim(labels) == 0):
        raise TypeError(f"{name} must be one-based integer codes of the factor levels or a "
                        f"pandas Categorical, got {type_name(labels)}")
    codes = getattr(labels, "codes", None)  # pandas Categorical or Series.cat
    if codes is None and hasattr(labels, "cat"):
        codes = labels.cat.codes
    if codes is not None:
        values = np.asarray(codes, dtype=np.int64)
        if (values < 0).any():
            raise ValueError(f"{name} must not contain missing categories")
        values = values + 1
    else:
        labels = gpu_array(labels, name)
        tensor = isinstance(labels, torch.Tensor)
        values = None if tensor and labels.dtype not in REAL_DTYPES else (
            host_array(labels.cpu()) if tensor else np.asarray(labels))
        if values is None or values.dtype.kind not in "iu":
            raise TypeError(
                f"{name} must be one-based integer codes of the factor levels "
                "or a pandas Categorical")
        values = values.astype(np.int64)
    if values.ndim != 1 or values.size != n_cells:
        raise ValueError(f"{name} must contain one label per cell")
    if (values < 1).any() or (values > 2**31 - 1).any():
        raise ValueError(f"{name} must be one-based integer codes (1 to 2**31 - 1)")
    return torch.as_tensor(values, dtype=torch.int64)


def _root_cells(root_cells, n_cells: int) -> np.ndarray:
    """Zero-based root cell indices (a tensor, also on a GPU, is read on the host; the CUDA path checks its GPU)."""
    roots = np.atleast_1d(root_cells.cpu().numpy() if isinstance(root_cells, torch.Tensor) else np.asarray(root_cells))
    if roots.dtype == object and roots.ndim == 1 and roots.size and all(
            isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))
            for value in roots.tolist()):
        # Python integers outside the 64-bit range (an integer array holds the others).
        raise CellIndexError("root_cells must be valid cell indices")
    if roots.dtype.kind not in "iu" or roots.ndim != 1 or roots.size == 0:
        raise TypeError("root_cells must be one or more zero-based integer cell indices")
    if ((roots < 0) | (roots >= n_cells)).any():
        raise CellIndexError("root_cells must be valid cell indices")
    return roots


def _generator_state(rng_state, random_seed):
    """The generator state at learn_graph entry: (the int32[626] state, 0) for ``rng_state``, else (an empty state,
    the seed of ``random_seed``, 0 when it is None)."""
    if rng_state is not None and random_seed is not None:
        raise ValueError("rng_state and random_seed are mutually exclusive")
    if rng_state is not None:
        state = torch.as_tensor(rng_state, device="cpu")
        if state.dtype != torch.int32 or state.ndim != 1 or state.numel() != 626:
            raise TypeError("rng_state must be the one-dimensional int32[626] generator state")
        state = state.contiguous()
        _state_words(state)
        return state, 0
    seed = 0 if random_seed is None else random_seed
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise TypeError("random_seed must be a signed 32-bit integer")
    if not -(2**31) < int(seed) <= 2**31 - 1:
        raise ValueError("random_seed must fit int32 and cannot be INT32_MIN")
    return torch.empty(0, dtype=torch.int32), seed


def monocle3(
    embedding=None,
    root_cells=None,
    *,
    counts=None,
    preprocess_options: dict | None = None,
    clusters=None,
    partitions=None,
    reduce_dimension: bool | None = None,
    umap_options: dict | None = None,
    cluster_options: dict | None = None,
    cell_names=None,
    random_seed: int | None = None,
    rng_state=None,
    use_partition: bool = True,
    close_loop: bool = True,
    prune_graph: bool = True,
    ncenter: int | None = None,
    minimal_branch_len: int = 10,
    euclidean_distance_ratio: float = 1.0,
    geodesic_distance_ratio: float = 1.0 / 3.0,
    maxiter: int = 10,
    eps: float = 1e-5,
    gamma: float = 0.5,
    sigma: float = 0.01,
    partition_qval: float = 0.05,
    device: str | torch.device = "cpu",
    return_details: bool = False,
    neighbor_search: str | None = None,
    louvain_draws: bool = True,
    reference: bool = False,
):
    """Monocle 3 1.4.27 ``learn_graph`` + ``order_cells`` (see ``reference`` for CUDA arithmetic), from the
    UMAP coordinates, from the principal components or from raw counts.

    Three starting points, in the order of the Monocle 3 pathway:

    - ``counts`` (raw counts, cells x genes): the whole pathway runs here: the size factors and
      ``preprocess_cds`` (:func:`tenex.pseudotime.steps.preprocess_cds`), ``reduce_dimension``,
      ``cluster_cells``, ``learn_graph`` and ``order_cells``.
    - ``embedding`` with principal components: from ``reduce_dimension`` on.
    - ``embedding`` with the UMAP coordinates: ``learn_graph`` and ``order_cells`` (and ``cluster_cells`` when no
      clusters are given).

    Parameters
    ----------
    embedding : array-like, shape (n_cells, 2) or (n_cells, n_dims)
        The float64 UMAP coordinates that ``learn_graph`` consumes
        (the UMAP coordinates of the cell data set). Integer, boolean and
        float16 values are converted to float64, and a float32 embedding raises
        ``TypeError``. Arrays of any strides, nested sequences and data frames
        are accepted. Or the principal components (``reduce_dimension``): the
        UMAP step then runs first (:func:`tenex.pseudotime.steps.umap_embedding`,
        on the device of the call), and float32 components are accepted.
        Mutually exclusive with ``counts`` (one of them is required).
    root_cells : int or sequence of int
        Zero-based indices of the root cells passed to ``order_cells`` (required).
    counts : cells x genes matrix, optional
        Raw counts (a SciPy sparse matrix, a torch tensor, a NumPy array; see
        :func:`tenex.pseudotime.steps.estimate_size_factors`), one row for each cell and one column for each gene
        (the transpose of the genes x cells matrix of Monocle 3). The pathway then starts with
        ``new_cell_data_set`` (the size factors) and ``preprocess_cds`` with their defaults, on the device of the
        call, and continues with the UMAP step from the principal components (or from the LSI matrix with
        ``preprocess_options={"method": "LSI"}``, as ``reduce_dimension(preprocess_method = "LSI")``;
        ``reduce_dimension=False`` raises ``ValueError``). On the CPU the pseudotime of the whole pathway is that of
        Monocle 3 bit for bit; on a CUDA device ``preprocess_cds`` gives the same bits as on the CPU (see
        :func:`tenex.pseudotime.steps.preprocess_cds`), and the later steps those of their CUDA paths. Mutually
        exclusive with ``embedding``.
    preprocess_options : dict, optional
        Keyword arguments of :func:`tenex.pseudotime.steps.preprocess_cds` for the step that runs here with
        ``counts`` (for example ``num_dim``, ``norm_method``, ``use_genes`` with ``gene_names``, ``size_factors``;
        ``device`` and ``return_details`` are those of this call).
    clusters, partitions : array-like or pandas Categorical
        ``clusters(cds)`` and ``partitions(cds)`` from ``cluster_cells``: one-based
        integer codes in the order of the factor levels (from 1 to ``2**31 - 1``) or
        Categoricals (their codes are used). ``partitions`` may be omitted with
        ``use_partition=False``. Both omitted: ``cluster_cells`` with its defaults runs
        on the UMAP coordinates first (:func:`tenex.pseudotime.steps.cluster_cells`, on
        the device of the call). ``partitions`` without ``clusters`` raises
        ``ValueError``.
    reduce_dimension : bool or None
        Whether ``embedding`` holds principal components, from which the UMAP step runs
        first: ``None`` (default) when it has other than 2 columns, ``True`` always
        (two principal components too), ``False`` never (the UMAP coordinates).
    umap_options, cluster_options : dict, optional
        Keyword arguments of :func:`tenex.pseudotime.steps.umap_embedding` and
        :func:`tenex.pseudotime.steps.cluster_cells` for the steps that run here
        (``device`` and ``return_details`` are those of this call). When the UMAP step
        runs here and neither ``rng_state`` nor ``random_seed`` is given,
        ``learn_graph`` starts from the generator state after the UMAP step, as in the
        Monocle 3 pathway (``cluster_cells`` draws no numbers).
    cell_names : sequence of str, optional
        The cell names (for example ``adata.obs_names``). They name
        the principal points before renaming and the projected graph vertices, as in
        Monocle. Omitted: ``"c0"``, ``"c1"``, ... Names must be distinct, non-empty,
        without newlines and different from ``"Y_<k>"``.
    random_seed : int, optional
        The integer seed at ``learn_graph`` entry, from ``-2**31 + 1`` to ``2**31 - 1``.
        If omitted with no ``rng_state``, use the state after UMAP when it runs here,
        or seed 0 for a supplied UMAP. Set the Leiden seed in ``cluster_options``.
    rng_state : int32 tensor or array, optional
        The int32[626] generator state at ``learn_graph`` entry instead (word 0 the kind
        code 10403, word 1 the position, then the 624 Mersenne-Twister words, not all
        zero), for a replay after upstream stages advanced the stream. The position:

        - p from 1 to 623: the Mersenne-Twister word p (word p + 2 of the state) for the
          next draw, as R reads such a position.
        - 0, 624 and 626 or above: the regeneration of the words at the next draw, as R
          reads such a position.
        - A negative position (which R reads outside the Mersenne-Twister words) and 625
          (for which R seeds the words from a fixed seed) raise ``ValueError``.

        Mutually exclusive with ``random_seed``.
    use_partition, close_loop : bool
        ``learn_graph`` arguments, with Monocle's defaults.
    prune_graph : bool
        A ``learn_graph_control`` entry, with Monocle's default.
    ncenter : int or None
        A ``learn_graph_control`` entry, with Monocle's default: ``None`` or from 2 to
        ``2**63 - 1``.
    minimal_branch_len : int
        A ``learn_graph_control`` entry, with Monocle's default: from 0 to
        ``2**63 - 1``.
    euclidean_distance_ratio, geodesic_distance_ratio : float
        ``learn_graph_control`` entries, with Monocle's defaults: finite and at least 0.
    maxiter : int
        A ``learn_graph_control`` entry, with Monocle's default: from 1 to
        ``2**63 - 1``.
    eps : float
        A ``learn_graph_control`` entry, with Monocle's default: finite and at least 0
        (0: no early stop, as in Monocle 3).
    gamma, sigma : float
        The ``learn_graph_control`` entries ``L1.gamma`` and ``L1.sigma``, with
        Monocle's defaults: finite and above 0.
    partition_qval : float
        The q-value threshold ``qval_thresh`` of ``connect_tips``, in [0, 1] (0.05 in
        Monocle 3, whose ``learn_graph`` does not pass it; not the ``partition_qval``
        of ``cluster_cells``).
    device : ``"cpu"`` (default), a CUDA device, ``None`` or ``"auto"``
        ``"cpu"`` runs the exact path. ``None`` runs on the device of the inputs
        (the CUDA path for inputs on a GPU, the exact path otherwise), and ``"auto"``
        keeps inputs on their GPU and runs inputs on the CPU on the current GPU when
        CUDA is available (the CUDA path), else on the CPU (the rule of :func:`dpt`).
        By default a CUDA device (``"cuda"``, ``"cuda:1"``, a
        ``torch.device`` or an index) runs the CUDA path: the same steps, arguments
        and random stream (its draws in the same order), with the nearest-cell search
        (by default the search of the Annoy index, see ``neighbor_search``), the soft
        assignments of SimplePPT, the spanning trees, the k-means
        assignments and the nearest principal points on the GPU, and the sequential
        steps (the build of the Annoy index, which ``neighbor_search="exact"`` skips; the k-means transfers, the
        Louvain draws, the loop closure, the pruning and the ordering) on the host in the same native
        call, with the steps that do not depend on each other overlapping (the k-means
        of a later partition of at most 2**22 cell-center pairs assigns its cells on the
        host, with the same values, on every number of threads). The call uses at most
        ``torch.get_num_threads()`` host threads: the calling thread, one helper thread
        when there are at least two and the call has Louvain draws or a k-means to run
        ahead, and the others (at most one for each index to build) for the Annoy
        builds.
        With the default ``reference=False`` its results are the main results of the
        exact path, not its bits: the summation order and types differ, the linear
        system of the center update is solved along its spanning tree (no pivoting is
        needed: the matrix is diagonally dominant). The Annoy index, the k-means, the
        spanning trees, the loop closure and the ordering give the values of the exact
        path. With the default search of the Annoy index (that of the exact path) the
        pseudotime agrees with the exact path as closely as Monocle 3 in R with 16
        OpenBLAS threads agrees with one thread; with ``neighbor_search="exact"`` it agrees
        only within the variation of Monocle 3 across the seeds of its Annoy index (see
        ``neighbor_search``). The same input on
        the same GPU gives the same bits on every run, for every memory plan and every
        number of host threads. SimplePPT of a partition that Monocle 3 with a
        multi-threaded OpenBLAS computes on one thread (2 m K <= 1,000,000
        cell-point products and K < 100 principal points) runs the exact
        host arithmetic, and so do these cases, with the values of the exact path:

        - SimplePPT of a partition, from the start, in these cases:

          - The squared norms of its cells or principal points come near the overflow:
            eight times the largest of the cells, four times the largest of the initial
            points or eight times that of later ones, times 1 + 2**-50, overflows.
          - Its principal points are not finite.
          - A step on the values of the CUDA path would stop with a status of the
            checks of the exact path.
          - The center update meets a zero pivot, the condition threshold of its
            inverse or a product that is not finite.

        - The spanning tree when equal weights let another tree be minimal (the heap of
          the exact path decides).
        - The Annoy search of a partition with a binary32 coordinate that is not finite
          or exceeds 2**62 in magnitude.
        - The projection when a principal point is not finite.

        When the device memory is short, every step splits into batches. The data that
        all batches of a step read (for example the Annoy trees of a partition, the
        principal points and their grid) does not split, and a device without room for
        it raises ``MemoryRefusalError`` before the step. The returned tensors lie on
        that GPU. Inputs on a GPU (``rng_state`` too) must lie on that GPU (no copy
        between GPUs) and are read on the host. A device of another type than a string,
        a ``torch.device`` or a CUDA index raises ``TypeError``, a string that names no
        CPU or CUDA device ``ValueError``, and so does a CUDA device when CUDA is not
        available or the index names no visible GPU. Every
        device gets the same input checks first, so inputs outside the supported scope
        raise the same error on every device.
    return_details : bool
        Also return the per-partition stages (k-means, SimplePPT, loop closure,
        pruning, random-number state at each core entry). On the CUDA path the
        SimplePPT assignment ``P`` of a partition is empty, and the state after
        ``learn_graph`` is computed only with the details (the Louvain draws of the
        last partition change nothing else).
    neighbor_search : ``None`` (default), ``"annoy"`` or ``"exact"``
        ``None`` is ``"annoy"`` on every device, as ``learn_graph`` of Monocle 3 1.4.27 searches
        its Annoy index by default (``nn.method = "annoy"``; its exact search ``"nn2"`` is an
        option there too).
        The nearest cells of each partition (the density of the medoids and the
        graph of ``connect_tips``). ``"annoy"`` searches the Annoy index of Monocle 3
        (the same trees and neighbors as the exact path). ``"exact"`` (CUDA path
        only, an option and the faster one) takes the exact nearest cells by the binary32 distances of
        that index on the GPU, without building the index, for every partition whose
        binary32 coordinates are finite and at most 2**62 in magnitude (another partition
        searches the Annoy index, as ``"annoy"`` does). It is deterministic. Annoy finds nearly
        but not always the exact nearest cells, so ``"exact"`` agrees with the exact path only
        within the variation of Monocle 3 across the seeds of its Annoy index, not as
        closely as ``"annoy"``. Of the 40 data sets of the acceptance set, it gave the
        bits of ``"annoy"`` on the 27 of up to 10,000 cells and on 10 of the 13 larger
        ones. On the other 3 its results lay within the variation of the Annoy index
        across the seeds 1 to 5, and on 500,000 atlas cells they were the results of the
        Annoy seed 3 (pseudotime Spearman 0.896 to the default seed 42, and one more loop
        in the principal graph), so there it did not agree with the exact path as
        closely as Monocle 3 in R with 16 against one OpenBLAS thread. On one
        RTX PRO 6000 GPU a native call on all 1,136,218 atlas cells took 5.00 s against
        27.75 s for ``"annoy"``. Each is the wall-clock time of one call with the same
        build, not a benchmark.
    louvain_draws : bool
        ``True`` (default) runs the Louvain clustering of ``connect_tips``, whose only
        effect on the results of Monocle 3 is to advance the random stream. ``False``
        (CUDA path only, an opt-in) skips it (its size limits still apply): the later
        partitions then draw the jitter of their k-means from another state, as Monocle
        3 with another seed would, and ``rng_state_after`` of the details is None (with
        loop closure; without it no draw is skipped). On the 40 data sets of the
        acceptance set it gave the bits of ``True``.
    reference : bool
        Select the arithmetic of the CPU reference before the call. On CUDA this
        keeps the GPU neighbor searches and nearest-point assignments, uses Annoy
        and the serial UMAP layout at every size, and runs SimplePPT in native CPU
        code with the reference reduction order and linear solve. This can use
        substantially more host time and memory. Requires ``louvain_draws=True``.
        On the CPU the reference arithmetic is already the default.

    Raises
    ------
    TypeError
        For an argument of another type, before any computation: for example a flag
        that is not ``bool`` or ``numpy.bool_``, a count that is not an integer (also
        ``2.0``), a real setting that is not a real number (a string, ``None``, a
        complex number).
    ValueError
        For an argument outside its range, before any computation, and for inputs
        outside the supported scope. The scope rules that the inputs decide run before
        any numerical work, for example a partition (all cells with
        ``use_partition=False``) with fewer than four cells: ``"Monocle 3: input outside
        the supported reference scope: partition 3 contains 2 cells, and learn_graph
        needs at least 4 cells in each partition (...)"``. The others stop the
        computation where they arise, for example a cell name equal to the name of a
        principal point, partition codes that are not consecutive from 1 when each
        partition has one component, a principal point without edges and the numerical
        limits of the computation.
    RuntimeError
        Where Monocle 3 itself stops with an error, for example a partition with a
        single principal point.
    MemoryError
        With ``counts``: before any work of ``preprocess_cds`` when the host memory does
        not hold its plan (see :func:`tenex.pseudotime.steps.preprocess_cds`). The
        memory refusals of the device (MemoryRefusalError, a ValueError) come before
        the work of the step that they refuse.

    Returns
    -------
    pseudotime : torch.Tensor, shape (n_cells,)
        ``pseudotime(cds)`` (``inf`` for cells not reachable from a root).
    details : dict (with ``return_details=True``)
        ``principal_points`` (K x 2), ``principal_point_names``,
        ``principal_graph_vertices``, ``principal_graph_edges`` (name pairs),
        ``closest_vertex`` (one-based, ``pr_graph_cell_proj_closest_vertex``),
        ``projection`` (n_cells x 2), ``projected_graph_vertices``,
        ``projected_graph_edges`` (zero-based) and ``..._edge_weights``,
        ``root_pr_nodes``, ``rng_state_after`` (the generator state after
        ``learn_graph``) and ``partitions``; and ``preprocess_cds``
        (:class:`~tenex.pseudotime.steps.PrincipalComponents` or
        :class:`~tenex.pseudotime.steps.LatentSemanticIndexing`), ``reduce_dimension``
        (:class:`~tenex.pseudotime.steps.UMAPEmbedding`) and ``cluster_cells``
        (:class:`~tenex.pseudotime.steps.CellClusters`) for the steps that ran here.
    """
    if counts is not None and embedding is not None:
        raise ValueError("counts and embedding are mutually exclusive: give the raw counts (the pathway from "
                         "preprocess_cds) or the UMAP coordinates or principal components")
    if counts is None and embedding is None:
        raise TypeError("monocle3 needs embedding (the UMAP coordinates or the principal components) or counts")
    if root_cells is None:
        raise TypeError("monocle3 needs root_cells (zero-based indices of the root cells)")
    if counts is None and preprocess_options is not None:
        raise ValueError("preprocess_options apply to the pathway from counts; give counts or leave them out")
    cell_input, cell_name = (embedding, "embedding") if counts is None else (counts, "counts")
    if device is None or is_auto(device):
        # (the device rule of every pseudotime function: None the device of the inputs, "auto" their GPU or the
        # current GPU when CUDA is available)
        device = input_device(cell_input, device, cell_name,
                              ((clusters, "clusters"), (partitions, "partitions"), (rng_state, "rng_state"),
                               (root_cells, "root_cells")))
    device = device_argument(device, available=False)
    use_partition = flag(use_partition, "use_partition")
    close_loop = flag(close_loop, "close_loop")
    prune_graph = flag(prune_graph, "prune_graph")
    return_details = flag(return_details, "return_details")
    if neighbor_search is None:
        # (the Annoy index on every device, the default nn.method of learn_graph in Monocle 3 1.4.27; the exact
        # search is an explicit option of the CUDA path)
        neighbor_search = "annoy"
    neighbor_search = choice(neighbor_search, "neighbor_search", ("annoy", "exact"))
    louvain_draws = flag(louvain_draws, "louvain_draws")
    reference = flag(reference, "reference")
    euclidean_distance_ratio = real(euclidean_distance_ratio, "euclidean_distance_ratio", 0.0)
    geodesic_distance_ratio = real(geodesic_distance_ratio, "geodesic_distance_ratio", 0.0)
    partition_qval = real(partition_qval, "partition_qval", 0.0, 1.0)
    # Every setting is checked here, before the scope rules and the device, so that every
    # device gets the same errors.
    minimal_branch_len = _count(minimal_branch_len, "minimal_branch_len", 0)
    eps = _positive(eps, "eps", zero=True)
    gamma = _positive(gamma, "gamma")
    sigma = _positive(sigma, "sigma")
    if reduce_dimension is not None:
        reduce_dimension = flag(reduce_dimension, "reduce_dimension")
    for name, options in (("umap_options", umap_options), ("cluster_options", cluster_options),
                          ("preprocess_options", preprocess_options)):
        if options is not None and not isinstance(options, dict):
            raise TypeError(f"{name} must be a dict of keyword arguments, got {type_name(options)}")
        for key in ("device", "return_details"):
            if options and key in options:
                raise ValueError(f"{name} must not set {key!r}: the step takes that of this call")
    if reference:
        if neighbor_search != "annoy" or not louvain_draws:
            raise ValueError("reference=True requires neighbor_search='annoy' and louvain_draws=True")
        umap_options = _reference_options("umap_options", umap_options, neighbor_search="annoy", layout="serial")
        cluster_options = _reference_options("cluster_options", cluster_options, neighbor_search="annoy")
    if clusters is None and cluster_options and "random_seed" in cluster_options:
        # Check before an expensive preprocess_cds or UMAP run.
        integer(cluster_options["random_seed"], "cluster_options['random_seed']", 1, 2**31 - 1)
    # The binding is checked before the UMAP and cluster_cells steps, so that an installation
    # without it fails at once with this error instead of after those steps have run.
    native = ext("cpu")
    if not (hasattr(native, "monocle3_exact_cpu_native")
            and hasattr(native, "monocle3_exact_check_scope")):
        raise RuntimeError(
            "this TENEX extension lacks the exact Monocle 3 binding. Rebuild or reinstall")
    # The arguments that the input alone decides are checked here too, before the UMAP and cluster_cells steps
    # (which keep the cells and their order): the root cells, the labels given, the generator state, the cell names
    # and the counts.
    counts_data = None
    if counts is not None:
        from tenex.pseudotime._monocle3_preprocess import counts_of

        if reduce_dimension is False:
            raise ValueError("the pathway from counts runs the UMAP step from the principal components: "
                             "reduce_dimension=False does not apply")
        counts_data = counts_of(counts)
        n_cells = counts_data.n_cells
        if n_cells < 3:
            raise ValueError("counts must contain at least three cells")
    else:
        n_cells = int(coordinates(embedding, None, "embedding").shape[0])
        if n_cells < 3:
            raise ValueError("embedding must contain at least three cells")
    if clusters is None and partitions is not None:
        raise ValueError("partitions were given without clusters: give both, or neither to run cluster_cells")
    if clusters is not None and partitions is None and use_partition:
        raise ValueError("partitions are required with use_partition=True: give the partitions of cluster_cells "
                         "with the clusters, use_partition=False, or neither clusters nor partitions to run "
                         "cluster_cells")
    roots = _root_cells(root_cells, n_cells)
    cluster_codes = None if clusters is None else _codes(clusters, n_cells, "clusters")
    partition_codes = None if partitions is None else _codes(partitions, n_cells, "partitions")
    state, seed = _generator_state(rng_state, random_seed)
    if cell_names is not None and (isinstance(cell_names, (str, bytes, dict, set, frozenset))
                                   or np.ndim(cell_names) == 0):
        raise TypeError(f"cell_names must be a sequence of names, got {type(cell_names).__name__}")
    names = None if cell_names is None else [str(name) for name in cell_names]
    if names is not None and len(names) != n_cells:
        raise ValueError("cell_names must contain one name per cell")
    if ncenter is None:
        ncenter_value = 0
    else:
        ncenter_value = _count(ncenter, "ncenter", 2)
    maxiter_value = _count(maxiter, "maxiter", 1)
    principal = None
    if counts_data is not None:
        from tenex.pseudotime._monocle3_preprocess import preprocess_cds

        principal = preprocess_cds(counts_data, device=device, return_details=return_details,
                                   **(preprocess_options or {}))
        # (reduce_dimension with the preprocess_method of the step: the PCA or the LSI matrix)
        embedding = principal.lsi if hasattr(principal, "lsi") else principal.pca
        reduce_dimension = True
    upstream = _upstream_steps(embedding, clusters, partitions, reduce_dimension, umap_options, cluster_options,
                               device, return_details)
    if principal is not None:
        upstream["preprocess_cds"] = principal
    if upstream is not None:
        embedding = upstream["embedding"]
        if upstream["clusters"] is not None:
            clusters, partitions = upstream["clusters"], upstream["partitions"]
            cluster_codes = _codes(clusters, n_cells, "clusters")
            partition_codes = _codes(partitions, n_cells, "partitions")
        if upstream["rng_state"] is not None and rng_state is None and random_seed is None:
            rng_state = upstream["rng_state"]
            state, seed = _generator_state(rng_state, None)
    x = coordinates(embedding, "cpu", "embedding")
    if x.shape[1] != 2:
        raise ValueError("embedding must be an n_cells x 2 UMAP matrix")
    if x.dtype != torch.float64:
        raise TypeError("the exact Monocle 3 path requires a float64 embedding")
    if partition_codes is None:
        partition_codes = torch.ones(n_cells, dtype=torch.int64)
    if device.type != "cpu":
        # The native calls apply the same scope rules before any numerical work; they run here
        # first, before the device checks, so an input outside the scope fails alike on every device.
        native.monocle3_exact_check_scope(x, cluster_codes, partition_codes, names,
                                          bool(use_partition), bool(close_loop),
                                          ncenter_value, maxiter_value)
        value = _monocle3_cuda(device, embedding, clusters, partitions, rng_state, root_cells, x, cluster_codes,
                               partition_codes, roots, state, seed, names, use_partition, close_loop, prune_graph,
                               ncenter_value, minimal_branch_len, euclidean_distance_ratio,
                               geodesic_distance_ratio, maxiter_value, eps, gamma, sigma, partition_qval,
                               return_details, neighbor_search == "exact", louvain_draws, reference)
        return (value[0], _with_upstream(value[1], upstream)) if return_details else value
    if neighbor_search != "annoy" or not louvain_draws:
        # (the scope rules first, as on every device)
        native.monocle3_exact_check_scope(x, cluster_codes, partition_codes, names, bool(use_partition),
                                          bool(close_loop), ncenter_value, maxiter_value)
        raise ValueError("neighbor_search='exact' and louvain_draws=False are options of the CUDA path; the "
                         "exact path on the CPU searches the Annoy index and runs the Louvain draws of Monocle 3")
    result = native.monocle3_exact_cpu_native(
        x, cluster_codes, partition_codes, torch.as_tensor(roots, dtype=torch.int64), state,
        int(seed), names, bool(use_partition), bool(close_loop), bool(prune_graph),
        ncenter_value, minimal_branch_len,
        float(euclidean_distance_ratio), float(geodesic_distance_ratio),
        maxiter_value, eps, gamma, sigma,
        float(partition_qval), bool(return_details))
    pseudotime = result.pop("pseudotime")
    return (pseudotime, _with_upstream(dict(result), upstream)) if return_details else pseudotime


def _reference_options(name, options, **required):
    """Resolve size-dependent defaults without changing the caller's options."""
    result = dict(options or {})
    for key, value in required.items():
        if result.get(key) is not None and result[key] != value:
            raise ValueError(f"reference=True requires {name}[{key!r}]={value!r}")
        result[key] = value
    return result


def _upstream_steps(embedding, clusters, partitions, reduce_dimension, umap_options, cluster_options, device,
                    return_details):
    """The UMAP step (from principal components) and cluster_cells (without clusters and partitions) that run before
    learn_graph, on the device of the call; None when neither runs."""
    from tenex.pseudotime._monocle3_cells import cluster_cells
    from tenex.pseudotime._monocle3_cells import umap_embedding

    if reduce_dimension is None:
        reduce_dimension = int(coordinates(embedding, None, "embedding").shape[1]) != 2
    run_clusters = clusters is None and partitions is None
    if not reduce_dimension and not run_clusters:
        return None
    reduced = None
    coordinates_of_cells = embedding
    if reduce_dimension:
        reduced = umap_embedding(embedding, device=device, return_details=return_details, **(umap_options or {}))
        coordinates_of_cells = reduced.embedding
    grouped = None
    if run_clusters:
        grouped = cluster_cells(coordinates_of_cells, device=device, return_details=return_details,
                                **(cluster_options or {}))
    return {"embedding": coordinates_of_cells, "reduce_dimension": reduced, "cluster_cells": grouped,
            "clusters": None if grouped is None else grouped.clusters,
            "partitions": None if grouped is None else grouped.partitions,
            "rng_state": None if reduced is None else reduced.rng_state}


def _with_upstream(details, upstream):
    """The details of learn_graph + order_cells with the results of the upstream steps that ran in the call."""
    if upstream is not None:
        if upstream.get("preprocess_cds") is not None:
            details["preprocess_cds"] = upstream["preprocess_cds"]
        if upstream["reduce_dimension"] is not None:
            details["reduce_dimension"] = upstream["reduce_dimension"]
        if upstream["cluster_cells"] is not None:
            details["cluster_cells"] = upstream["cluster_cells"]
    return details


def _monocle3_cuda(device, embedding, clusters, partitions, rng_state, root_cells, x, cluster_codes, partition_codes,
                   roots,
                   state, seed, names, use_partition, close_loop, prune_graph, ncenter_value,
                   minimal_branch_len, euclidean_distance_ratio, geodesic_distance_ratio, maxiter_value,
                   eps, gamma, sigma, partition_qval, return_details, exact_search, louvain_draws, reference):
    """The CUDA path of :func:`monocle3` (the checked arguments of the call)."""
    from tenex.pseudotime._arguments import device as checked_device

    # (a CUDA device that exists, and every input on a GPU on that GPU: TENEX copies no input between GPUs)
    device = checked_device(device)
    device = input_device(embedding, device, "embedding",
                          ((clusters, "clusters"), (partitions, "partitions"), (rng_state, "rng_state"),
                           (root_cells, "root_cells")))
    index = device.index if device.index is not None else torch.cuda.current_device()
    native = ext("cuda")
    if not hasattr(native, "monocle3_cuda_native"):
        raise RuntimeError("this TENEX extension lacks the CUDA Monocle 3 binding. Rebuild or reinstall")
    result = native.monocle3_cuda_native(
        x, cluster_codes, partition_codes, torch.as_tensor(roots, dtype=torch.int64), state,
        int(seed), names, bool(use_partition), bool(close_loop), bool(prune_graph),
        ncenter_value, minimal_branch_len,
        float(euclidean_distance_ratio), float(geodesic_distance_ratio),
        maxiter_value, eps, gamma, sigma,
        float(partition_qval), bool(return_details), int(index), bool(exact_search), bool(louvain_draws),
        bool(reference))
    target = torch.device("cuda", index)

    def sizes(value):
        if isinstance(value, torch.Tensor):
            return [int(value.numel()) * int(value.element_size())]
        if isinstance(value, (list, tuple)):
            return [size for item in value for size in sizes(item)]
        if isinstance(value, dict):
            return [size for item in value.values() for size in sizes(item)]
        return []

    # (the outputs go to the GPU at once: a device without room for them refuses them before the copies)
    require_copy_room("the outputs of Monocle 3 (CUDA)",
                      sizes([result["pseudotime"]] + ([v for k, v in result.items() if k != "pseudotime"]
                                                      if return_details else [])), target)

    def to_device(value):
        if isinstance(value, torch.Tensor):
            return value.to(target)
        if isinstance(value, list):
            return [to_device(item) for item in value]
        if isinstance(value, dict):
            return {key: to_device(item) for key, item in value.items()}
        return value

    pseudotime = result.pop("pseudotime").to(target)
    if not return_details:
        return pseudotime
    return pseudotime, to_device(dict(result))


_CHUNK_CELLS = 256

def _require_dense_room(n_cells: int, n_dims: int, n_nodes: int, device) -> None:
    """Refuses a dense call whose matrices do not fit the memory available, before any work.

    The dense path holds several cells x nodes float64 matrices at once (the distances, their shifted
    form, the soft assignment and the temporaries of its log-sum-exp; measured peak about 49 bytes for
    each pair of a cell and a node) beside a float64 copy of the embedding. Its products over the cells
    (the center update and the distances) run in the order of the matrix library, which differs between a
    product over all cells and one over a part, so the dense path does not split without changing its
    result. The tiled path splits into tiles of the memory that is available.
    """
    from tenex._memory_plan import room

    # (the 49 bytes of a cell and a node as six float64 matrices and a mask, and the copy of the embedding and the
    # node matrices, a tensor each, in the segments of the PyTorch allocator on a CUDA device)
    pairs = n_cells * n_nodes
    if torch.device(device).type == 'cuda':
        # (the native call refuses a CUDA device with the blocks of its largest step in the segments of the
        # allocator, beside the free blocks of its segments and the workspace of cuBLAS, before any work)
        return
    need = 49 * pairs + 8 * n_cells * (n_dims + 16) + 64 * n_nodes * n_nodes
    available = room(device)
    if available is not None and need > available:
        from tenex._memory_plan import refusal
        raise refusal("the dense path", need, available, device,
                      detail=f" ({need / 2**30:.3g} GiB) for its cells x nodes matrices of {n_cells} x {n_nodes} values",
                      prefix="principal graph: ",
                      suffix=". Use path='tiled' (the default), which splits into tiles of the memory that is available")


def monocle3_simpleppt_approximate(
    embedding,
    root: int,
    *,
    clusters=None,
    n_nodes: int | None = None,
    kmeans_iterations: int = 100,
    max_iterations: int = 10,
    tolerance: float = 1e-5,
    gamma: float = 0.5,
    sigma: float = 0.01,
    device: str | torch.device | None = None,
    output: str = "torch",
    return_details: bool = False,
    path: str = "auto",
    tile_cells: int | None = None,
):
    """Approximate SimplePPT graph and tree geodesic (not Monocle 3).

    It differs from Monocle 3 by design: rounded linspace seeds with Lloyd
    iterations instead of jittered Hartigan-Wong seeds and density medoids, no
    partitions, loop closure or pruning, projection onto every tree edge and a
    continuous geodesic from the projected root. It is not Monocle 3.

    ``path`` selects the implementation of the same algorithm. ``"tiled"`` (and
    ``"auto"``, the default) keeps memory linear in the cells and nodes
    (passes over tiles of whole 256-cell chunks, a spanning tree computed from
    the principal points, a tree-structured solve) and gives the same bits on
    the CPU and on every GPU model for every ``tile_cells``. ``"dense"`` forms
    the cells x nodes and nodes x nodes matrices with PyTorch operations; it is
    kept as a reference, and its results depend on the GPU model by rounding.
    On a GPU it takes the column sums of the soft assignment as one product
    with a vector of ones, whose memory its plan counts (a reduction over the
    cells takes a workspace that depends on its launch); against that
    reduction, on 20,000 cells with 100 nodes, the pseudotime moves by at most
    6.5e-15 of its largest value, the principal points by 1.5e-15 and the
    objectives by 1.0e-15 relative, the projection fractions by 1.3e-12, with
    the same principal graph and the closest edge of 2 cells changed.
    It gives the same bits on every run on one GPU and, with one ATen thread
    for its CPU stages, at every CPU thread count. A dense call also runs the
    tiled path on its device and returns only when its pseudotime differs from
    the tiled one by at most 2^-25 of the largest tiled pseudotime, so the
    pseudotimes of two devices that both return differ by at most 2^-24 of it.
    Only the pseudotime is bounded: the principal points, the closest edge of
    a cell and its projection fraction in ``details`` can differ more (in a
    sweep of 1,629 inputs that both devices returned, principal points by up
    to 9.3e-8 of the largest tiled pseudotime, and the closest edge of up to
    94 cells in 233 inputs, whose projection fractions then differ by up to
    1). Otherwise it raises ``ValueError`` and recommends ``path="tiled"``.
    ``details["path"]`` names the path.

    The tiled path needs finite squared distances: the embedding must be
    finite, and the squared diagonal of its bounding box must be at most about
    1.8e308, a length of about 1.3e154. A larger box raises ``ValueError``, and
    principal points that leave this range or are not finite raise
    ``RuntimeError``. The dense path adds the squared norms of two rows, so it
    needs a finite embedding and the squared norm of every cell to be at most
    about 2.25e307, a length of about 4.7e153, and raises ``ValueError``
    otherwise (``RuntimeError`` for a principal point above this limit).
    Principal points that all coincide raise ``ValueError`` on both paths. On
    the dense path (its spanning tree is built from the squared coordinate
    differences) so do principal points whose positive squared distances do
    not join them all (coordinate differences below about 1.5e-162 have a
    zero square), and an error of the tiled path that it runs for the
    comparison is raised with its class and message. A ``sigma`` so large
    that every soft weight of the first soft assignment rounds to 1 (far
    above the squared distances) leaves that assignment without information
    and puts every principal point at the mean of the cells: it raises
    ``ValueError`` on both paths. A smaller ``sigma`` that is still above the
    squared distances passes and pulls the principal points toward the mean.
    ``root`` is an integer cell index, ``gamma``, ``sigma`` and ``tolerance``
    are finite positive numbers, and the counts are integers: another type
    raises ``TypeError`` and another value ``ValueError``. ``clusters`` is
    not used (this core forms no clusters or partitions). It is ``None`` or
    one label for each cell: a string, a dict, a set or a scalar raises
    ``TypeError`` and another length ``ValueError``. Labels on a GPU take part
    in the device rule of :func:`dpt` as the labels of :func:`paga` do (one
    GPU for every input on a GPU).

    The embedding is converted as :func:`dpt` converts its input: float32 and
    float64 keep their dtype, integer, boolean and float16 values become
    float64, and arrays of any strides, nested sequences (float64) and data
    frames are accepted. Complex values raise ``TypeError``.

    The counts (``kmeans_iterations``, ``max_iterations``, ``n_nodes`` and
    ``tile_cells``) are at most 2**63 - 1. ``output`` and ``path`` are
    strings, ``return_details`` is a boolean (``bool`` or ``numpy.bool_``),
    and ``device`` is selected and checked as in :func:`dpt` (``None``: the
    device of the input; ``output="cupy"`` needs a CUDA device). Another type raises
    ``TypeError`` and another value ``ValueError``, before any computation
    and before the embedding is copied to the device.
    """
    device = input_device(embedding, device, "embedding", ((clusters, "clusters"),))
    choice(output, "output", ("torch", "cupy"))
    require_cupy_device(output, device)
    return_details = flag(return_details, "return_details")
    choice(path, "path", ("auto", "dense", "tiled"))
    # The embedding stays where it is (a NumPy array on the CPU) until every argument check has
    # run, so a refused call does no device work.
    x = coordinates(embedding, None, "embedding")
    n_cells = int(x.shape[0])
    root = cell_index(root, n_cells)
    tolerance = _positive(tolerance, "tolerance")
    gamma = _positive(gamma, "gamma")
    sigma = _positive(sigma, "sigma")
    kmeans_iterations = _count(kmeans_iterations, "kmeans_iterations", 1)
    max_iterations = _count(max_iterations, "max_iterations", 1)
    if n_nodes is None:
        raise ValueError("n_nodes is required (this approximate core has no Monocle default)")
    n_nodes = _count(n_nodes, "n_nodes", 2)
    if n_nodes >= n_cells:
        raise ValueError("n_nodes must be in [2, n_cells - 1]")
    if tile_cells is not None:
        if path == "dense":
            raise ValueError("tile_cells applies to path='tiled'")
        tile_cells = _count(tile_cells, "tile_cells", _CHUNK_CELLS)
        if tile_cells % _CHUNK_CELLS:
            raise ValueError("tile_cells must be a multiple of 256")
    if clusters is not None:
        # Not used by this core (it has no partitions), checked as the labels of the other methods.
        if isinstance(clusters, (str, bytes, dict, set, frozenset)) or (
                clusters.ndim == 0 if isinstance(clusters, (np.ndarray, torch.Tensor))
                else np.ndim(clusters) == 0):
            raise TypeError("clusters must be None or a sequence of one label per cell, got "
                            f"{type_name(clusters)}")
        if np.ndim(clusters) != 1 or len(clusters) != n_cells:
            raise ValueError("clusters must contain one label per cell")
    chosen = "tiled" if path == "auto" else path
    require_finite_before_device(x, device, "the embedding must be finite" if chosen == "tiled"
                                 else "principal graph: the embedding must be finite")
    if chosen == "dense":
        _require_dense_room(n_cells, int(x.shape[1]) if x.ndim == 2 else 1, n_nodes, device)
    require_copy_room(f"the copy of the embedding of {n_cells} cells", [copy_bytes(x, device)], device)
    x = x.to(device)
    if chosen == "dense":
        result = ext().monocle3_principal_graph_native(
            x, int(root), n_nodes, int(kmeans_iterations), int(max_iterations),
            float(tolerance), float(gamma), float(sigma))
    else:
        result = ext().monocle3_principal_graph_tiled_native(
            x, int(root), n_nodes, int(kmeans_iterations), int(max_iterations),
            float(tolerance), float(gamma), float(sigma), int(tile_cells or 0))
    pseudotime, points, edges, closest_edges, fractions, distances, objectives, iterations = result
    details = {
        "principal_points": points,
        "principal_graph_edges": edges,
        "closest_graph_edge": closest_edges,
        "projection_fraction": fractions,
        "squared_projection_distance": distances,
        "objective_values": objectives,
        "n_iterations": int(iterations.cpu()),
        "n_nodes": n_nodes,
        "path": chosen,
    }
    if output == "cupy":
        from tenex.pseudotime.steps import to_cupy

        pseudotime = to_cupy(pseudotime)
        details = to_cupy(details)
    return (pseudotime, details) if return_details else pseudotime

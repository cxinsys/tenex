"""The UMAP step and the cell clusters of the Monocle 3 pathway.

:func:`umap_embedding` runs Monocle 3 1.4.27 ``reduce_dimension(reduction_method = "UMAP")`` with its defaults on
principal components, and :func:`cluster_cells` runs ``cluster_cells()`` with its defaults on the UMAP coordinates
(Leiden communities with the CPM quality, and the partitions). On the CPU (the default) both are exact: the native
C++ stages give the results of the reference bit for bit, including the random-number state after the UMAP step that
``learn_graph`` starts from. On a CUDA device the stages over every cell run on the GPU and give the main results of
the exact path (see the functions).
"""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import field

import numpy as np
import torch

from tenex._dtype import FLOAT_DTYPES
from tenex._dtype import resolve_dtype
from tenex.pseudotime._arguments import LARGEST_INTEGER
from tenex.pseudotime._arguments import choice
from tenex.pseudotime._arguments import coordinates
from tenex.pseudotime._arguments import device as device_argument
from tenex.pseudotime._arguments import flag
from tenex.pseudotime._arguments import input_device
from tenex.pseudotime._arguments import is_auto
from tenex.pseudotime._arguments import integer
from tenex.pseudotime._arguments import real
from tenex.pseudotime._arguments import require_copy_room
from tenex.pseudotime._ext import ext


@dataclass(frozen=True)
class UMAPEmbedding:
    """The result of :func:`umap_embedding`.

    Attributes
    ----------
    embedding : torch.Tensor
        ``(n_cells, 2)``: the UMAP coordinates that Monocle 3 stores (binary32 values, in ``dtype``), on ``device``.
    rng_state : torch.Tensor
        ``int32[626]``: the state of the random-number generator after the step (the seed, then the draws of the
        placement), which ``learn_graph`` starts from in the Monocle 3 pathway (``rng_state`` of
        :func:`tenex.pseudotime.monocle3`). On the host.
    start : str
        The initial coordinates of the layout: ``"spectral"``, ``"pca"`` (a disconnected neighbor graph) or
        ``"random"``.
    device : torch.device
    details : dict
        ``components`` (of the neighbor graph), ``n_epochs`` and ``n_epochs_placement``, ``seconds`` (the stages)
        and, with ``return_details``, the neighbor lists (``knn_index``, ``knn_distance``, the cosine distances),
        ``sigma``, ``rho``, ``placement_sigma``, ``placement_rho``, the fuzzy graph (``graph_row``, ``graph_col``,
        ``graph_weight``), ``initial_coordinates`` and the centered ``layout`` (host tensors).
    """

    embedding: torch.Tensor
    rng_state: torch.Tensor
    start: str
    device: torch.device
    details: dict = field(default_factory=dict)


@dataclass(frozen=True)
class CellClusters:
    """The result of :func:`cluster_cells`.

    Attributes
    ----------
    clusters, partitions : torch.Tensor
        ``(n_cells,)`` int64, one-based (the codes of the factor levels of ``clusters(cds)`` and ``partitions(cds)``),
        on ``device``.
    n_clusters, n_partitions : int
    modularity : float
        The modularity of the Leiden partition (as Monocle 3 keeps it).
    device : torch.device
    details : dict
        ``quality`` (CPM), ``k`` (the neighbor count used) and, with ``return_details``, the edges of the neighbor
        graph (``edge_from``, ``edge_to``, zero-based), ``knn_distance`` and the link statistics of the partitions
        (``partition_num_links``, ``partition_qvalues``; ``None`` for one cluster), host tensors.
    """

    clusters: torch.Tensor
    partitions: torch.Tensor
    n_clusters: int
    n_partitions: int
    modularity: float
    device: torch.device
    details: dict = field(default_factory=dict)


def _device_index(device: torch.device) -> int:
    if device.type != "cuda":
        return -1
    return device.index if device.index is not None else torch.cuda.current_device()


def _resolve(device, x, name):
    """The device of the call: ``"cpu"`` by default (the exact path); a CUDA device runs the CUDA path. ``None`` and
    ``"auto"`` follow the rule of every pseudotime function (input_device: None the device of the input, "auto" its
    GPU or the current GPU when CUDA is available). Inputs on a GPU must lie on that GPU (no copy between GPUs) and
    are read on the host."""
    if device is None or is_auto(device):
        device = input_device(x, device, name)
    requested = device_argument(device, available=False)
    if requested.type == "cuda":
        requested = device_argument(requested)
        return input_device(x, requested, name)
    return requested


# The cells up to which the CUDA path runs, by default, the serial layout of the exact path and the search of its Annoy
# index (so its bits); above, the parallel layout and the exact nearest cells (no index to build on the host).
_SERIAL_CELLS = 200_000


def _default_search(target: torch.device, n_cells: int) -> str:
    """The neighbor search of ``neighbor_search=None``: the Annoy index of the exact path on the CPU and on a CUDA
    device up to 200,000 cells, the exact nearest cells on a CUDA device above (measured on 1,136,218 atlas cells: 8 s
    against 54 s to build the index and 6 s to search it; the index finds 79% to 99% of the exact lists, and the
    layout above 200,000 cells is the parallel one, not the bits of the exact path)."""
    return "exact" if target.type == "cuda" and n_cells > _SERIAL_CELLS else "annoy"


def _host_float64(x, name: str) -> torch.Tensor:
    values = coordinates(x, None, name)
    if values.device.type != "cpu":
        values = values.cpu()
    if values.dtype != torch.float64:
        values = values.to(torch.float64)
    return values.contiguous()


def umap_embedding(
    pcs,
    *,
    n_neighbors: int = 15,
    n_trees: int = 50,
    search_k: int | None = None,
    seed: int = 2016,
    n_epochs: int | None = None,
    dtype="float64",
    device: str | torch.device = "cpu",
    neighbor_search: str | None = None,
    layout: str | None = None,
    return_details: bool = False,
) -> UMAPEmbedding:
    """Monocle 3 1.4.27 ``reduce_dimension(reduction_method = "UMAP")`` with its defaults (exact on the CPU).

    The steps of the reference: the random-number generator set from ``seed`` (Monocle sets 2016), the angular
    Annoy neighbors of every cell (the cell included; ``n_trees`` trees, ``search_k`` candidates), the fuzzy
    neighbor graph, the spectral initial coordinates (the principal components of the input when the graph is
    disconnected), the layout by stochastic gradient descent (500 epochs for at most 10,000 cells, else 200), the
    generator set from the seed again, and the placement of the same cells into that layout, whose coordinates
    Monocle 3 stores as the UMAP coordinates. The curve parameters are those of the defaults (min_dist 0.1,
    spread 1), the metric is the cosine distance.

    Parameters
    ----------
    pcs : array-like, shape (n_cells, n_dims)
        The principal components (``reducedDims(cds)$PCA``). float32 values are widened to float64 exactly, as R
        reads them; other real types are converted as :func:`tenex.pseudotime.dpt` converts them. Every value must
        be finite. A disconnected neighbor graph needs at least 6 dimensions (the principal-component start).
    n_neighbors : int
        From 2 to ``n_cells - 1`` (at most 64 on a GPU).
    n_trees, search_k : int
        The Annoy index (search_k ``None``: ``2 * n_neighbors * n_trees``).
    seed : int
        The seed of the generator of the step (Monocle 3 sets 2016), a signed 32-bit integer other than
        ``-2**31``.
    n_epochs : int, optional
        The epochs of the layout (``None``: the rule above); the placement runs ``max(2, round(n_epochs / 3))``.
    dtype : float dtype
        ``"float64"`` (default, the type of the reference) or ``"float32"`` (the same values: the coordinates are
        binary32 numbers), as a name or a NumPy, PyTorch or CuPy dtype.
    device : ``"cpu"`` (default), a CUDA device, ``None`` or ``"auto"``
        ``None`` and ``"auto"`` select the device by the rule of :func:`tenex.pseudotime.dpt` (``None`` the device of
        the input, ``"auto"`` its GPU or the current GPU when CUDA is available).
        ``"cpu"`` runs the exact path: the results of the reference bit for bit, on any number of host threads
        (``torch.get_num_threads()``). A CUDA device runs the CUDA path, whose results are the main results of the
        exact path, not its bits: the exact nearest cells by the angular distance of the index (the lists of the
        exact path wherever its Annoy index found the nearest cells), the spectral start from a Lanczos method on
        the GPU, and the layout and the placement by a deterministic parallel gradient descent (every node moves by
        an Adam step from the forces of its edges and negative samples at the start of the epoch). The same input
        gives the same bits on every run on one GPU model, for every memory plan; the memory of each stage is
        planned from its need and the room of the device, and a stage that does not fit runs in batches.
    neighbor_search : ``None`` (default), ``"annoy"`` or ``"exact"``
        ``None`` is ``"annoy"`` on the CPU and on a CUDA device up to 200,000 cells, ``"exact"`` on a CUDA device
        above. ``"annoy"``: the Annoy index of the exact path (built on the host, one core; on a CUDA device searched
        on the GPU, with the same walk, so the neighbor lists and distances of the exact path).
        ``"exact"`` (CUDA path only, an option and the faster one at millions of cells: no index to build) takes the
        exact nearest cells by the binary32 angular distance of that index on the GPU; Annoy finds most but not all
        of them (on the reference sets, 99.4% of the lists of up to 10,000 cells, 98.6% on 100,000 atlas cells and
        79% on 100,000 cells of a drug-screen cell line), so ``"exact"`` agrees with the exact path only within the
        variation of Monocle 3 across its seeds.
    layout : ``None`` (default), ``"serial"`` or ``"parallel"``
        The gradient descent of the layout and of the placement on a CUDA device. ``"serial"`` runs the serial method
        of the exact path on the host (with its start, so with ``neighbor_search="annoy"`` the coordinates and the
        generator state are those of the exact path bit for bit). ``"parallel"`` runs the deterministic parallel
        descent on the GPU (the arithmetic of the serial method on edges colored so that the edges of a color move
        distinct cells, the negative samples from a counter-based generator), whose results are another sample of the
        same distribution, not the bits of the exact path. ``None`` is ``"serial"`` up to 200,000 cells (about 20 s on
        one core for 100,000 cells) and ``"parallel"`` above. On the CPU only ``"serial"`` (and ``None``) apply.
    return_details : bool
        Keep the intermediates in ``details``.

    Returns
    -------
    UMAPEmbedding
    """
    return_details = flag(return_details, "return_details")
    precision = resolve_dtype(dtype, name="dtype", allowed=("float32", "float64"))
    target = _resolve(device, pcs, "pcs")
    x = _host_float64(pcs, "pcs")
    n_cells = int(x.shape[0])
    n_neighbors = integer(n_neighbors, "n_neighbors", 2, LARGEST_INTEGER)
    if n_neighbors >= n_cells:
        raise ValueError(f"n_neighbors must be smaller than the number of cells ({n_cells}), got {n_neighbors}")
    if target.type == "cuda" and n_neighbors > 64:
        raise ValueError("the CUDA path keeps at most 64 neighbors (n_neighbors <= 64)")
    n_trees = integer(n_trees, "n_trees", 1, 2**31 - 1)
    search_k = -1 if search_k is None else integer(search_k, "search_k", 1, 2**31 - 1)
    seed = integer(seed, "seed", -(2**31) + 1, 2**31 - 1)
    n_epochs = -1 if n_epochs is None else integer(n_epochs, "n_epochs", 1, 2**31 - 1)
    neighbor_search = choice(_default_search(target, n_cells) if neighbor_search is None else neighbor_search,
                             "neighbor_search", ("annoy", "exact"))
    if neighbor_search == "exact" and target.type != "cuda":
        raise ValueError("neighbor_search='exact' is an option of the CUDA path; the exact path on the CPU searches "
                         "the Annoy index of Monocle 3")
    layout = choice("auto" if layout is None else layout, "layout", ("auto", "serial", "parallel"))
    if layout == "parallel" and target.type != "cuda":
        raise ValueError("layout='parallel' is an option of the CUDA path; the exact path runs the serial method")
    if not bool(torch.isfinite(x).all()):
        raise ValueError("pcs must be finite")
    native = ext(target)
    result = native.monocle3_reduce_dimension_native(x, n_neighbors, n_trees, search_k, seed, n_epochs,
                                                     bool(return_details), _device_index(target),
                                                     neighbor_search == "exact",
                                                     {"auto": -1, "serial": 0, "parallel": 1}[layout])
    embedding = result.pop("umap").to(FLOAT_DTYPES[precision])
    if target.type == "cuda":
        require_copy_room("the UMAP coordinates", [int(embedding.numel()) * int(embedding.element_size())], target)
        embedding = embedding.to(target)
    rng_state = result.pop("rng_state")
    start = result.pop("start")
    return UMAPEmbedding(embedding, rng_state, start, target, dict(result))


def cluster_cells(
    embedding,
    *,
    k: int = 20,
    resolution: float = 1e-4,
    num_iter: int = 2,
    random_seed: int = 42,
    partition_qval: float = 0.05,
    device: str | torch.device = "cpu",
    neighbor_search: str | None = None,
    return_details: bool = False,
) -> CellClusters:
    """Monocle 3 1.4.27 ``cluster_cells()`` with its defaults (exact on the CPU).

    The steps of the reference: the Euclidean Annoy index of the UMAP coordinates (50 trees, seed 42) searched by
    every cell for ``k + 1`` neighbors (``search_k = 100 k``), Monocle's self-first placement, the graph of the
    ``k`` neighbors of every cell (unweighted; ``k`` becomes ``n_cells - 2`` when larger, with a warning), the
    Leiden communities with the CPM quality (``resolution``, ``num_iter`` repetitions, the generator seeded with
    ``random_seed``), and the partitions: the components of the graph of the links between clusters that an
    upper-tail normal test with Holm's adjustment finds significant at ``partition_qval``.

    Parameters
    ----------
    embedding : array-like, shape (n_cells, 2)
        The UMAP coordinates (:attr:`UMAPEmbedding.embedding`); real values, read as float64.
    k, resolution, num_iter, random_seed, partition_qval
        ``cluster_cells`` arguments with Monocle's defaults (``num_iter`` 2 is the default of its code).
        Use a positive Leiden seed (default 42). Monocle 3 passes zero to Leiden as
        ``NULL``, which does not fix the seed.
    device : ``"cpu"`` (default), a CUDA device, ``None`` or ``"auto"``
        ``None`` and ``"auto"`` select the device by the rule of :func:`tenex.pseudotime.dpt` (``None`` the device of
        the input, ``"auto"`` its GPU or the current GPU when CUDA is available).
        On a CUDA device the self search of the same Annoy index runs on the GPU (the neighbors of the exact path),
        and the communities and partitions run on the host, so the results equal those of the exact path for the
        same coordinates. The tensors of the result lie on that device.
    neighbor_search : ``None`` (default), ``"annoy"`` or ``"exact"``
        ``None`` is ``"annoy"`` (the Annoy index of Monocle 3) on the CPU and on a CUDA device up to 200,000 cells,
        ``"exact"`` on a CUDA device above. ``"exact"`` (CUDA path only, the faster one at millions of cells: no
        index to build) takes the exact nearest cells by the binary32 distances of that index on the GPU, as the
        option of the same name of :func:`tenex.pseudotime.monocle3` does; the graph then differs from that of the
        exact path where the index misses a nearest cell.
    return_details : bool

    Returns
    -------
    CellClusters
    """
    return_details = flag(return_details, "return_details")
    target = _resolve(device, embedding, "embedding")
    x = _host_float64(embedding, "embedding")
    if x.shape[1] != 2:
        raise ValueError("embedding must be an n_cells x 2 UMAP matrix")
    n_cells = int(x.shape[0])
    if n_cells < 3:
        raise ValueError("cluster_cells needs at least 3 cells")
    if not bool(torch.isfinite(x).all()):
        raise ValueError("embedding must be finite")
    k = integer(k, "k", 1, LARGEST_INTEGER)
    resolution = real(resolution, "resolution")
    if not (np.isfinite(resolution) and resolution > 0.0):
        raise ValueError(f"resolution must be finite and positive, got {resolution}")
    num_iter = integer(num_iter, "num_iter", 1, 2**31 - 1)
    random_seed = integer(random_seed, "random_seed", 1, 2**31 - 1)
    partition_qval = real(partition_qval, "partition_qval", 0.0, 1.0)
    neighbor_search = choice(_default_search(target, n_cells) if neighbor_search is None else neighbor_search,
                             "neighbor_search", ("annoy", "exact"))
    if neighbor_search == "exact" and target.type != "cuda":
        raise ValueError("neighbor_search='exact' is an option of the CUDA path; the exact path on the CPU searches "
                         "the Annoy index of Monocle 3")
    native = ext(target)
    result = native.monocle3_cluster_cells_native(x, k, float(resolution), num_iter, random_seed,
                                                  float(partition_qval), bool(return_details), _device_index(target),
                                                  neighbor_search == "exact")
    clusters = result.pop("clusters").to(torch.int64)
    partitions = result.pop("partitions").to(torch.int64)
    if target.type == "cuda":
        require_copy_room("the clusters and partitions", [8 * n_cells, 8 * n_cells], target)
        clusters, partitions = clusters.to(target), partitions.to(target)
    n_clusters = int(result.pop("n_clusters"))
    n_partitions = int(result.pop("n_partitions"))
    modularity = float(result.pop("modularity"))
    return CellClusters(clusters, partitions, n_clusters, n_partitions, modularity, target, dict(result))

"""The steps of the pseudotime methods, as separate calls.

``tenex.pseudotime.dpt`` and ``tenex.pseudotime.paga`` run these steps inside one native call. The functions of this
module run one step each, with the same native code, so that a pipeline can be assembled or inspected step by step
(the DPT steps reproduce the corresponding stages of Scanpy, umap-learn and SciPy bit for bit, as the methods do):

  knn                   exact k nearest neighbors (scikit-learn NearestNeighbors, brute force)
  scanpy_neighbors      the neighbors of ``sc.pp.neighbors`` (the cell itself first)
  scanpy_n_neighbors    the neighbor count that Scanpy uses for a number of cells
  smooth_knn_dist       sigma and rho of every cell (umap-learn smooth_knn_dist)
  umap_connectivities   the fuzzy connectivity matrix of a kNN graph (umap-learn)
  transitions_sym       the symmetric transition matrix of ``sc.tl.diffmap``
  diffusion_map         the diffusion components (eigenvalues and eigenvectors)
  connected_components  the connected components of a graph
  dpt_from_diffmap      DPT from a diffusion map
  estimate_size_factors the size factors of Monocle 3 estimate_size_factors from raw counts (exact on the CPU and GPU)
  preprocess_cds        the principal components or the LSI matrix of Monocle 3 preprocess_cds (method "PCA" or
                        "LSI") from raw counts (exact on the CPU and on a CUDA device)
  umap_embedding        the UMAP coordinates of Monocle 3 reduce_dimension from principal components (exact on the CPU)
  cluster_cells         the clusters and partitions of Monocle 3 cluster_cells from UMAP coordinates (exact on the CPU)
  to_cupy               a tensor (or the dict of details of a call) as CuPy arrays, sharing the GPU memory

Example
-------
>>> from tenex.pseudotime import steps
>>> idx, dist = steps.scanpy_neighbors(pca, 15)
>>> conn = steps.umap_connectivities(idx, dist)
>>> evals, evecs = steps.diffusion_map(steps.transitions_sym(conn), 15)
>>> pt = steps.dpt_from_diffmap(evals, evecs, 0, 10, conn)

Each function keeps the current CUDA device of the caller and holds its GPU for the whole call, as the methods of
``tenex.pseudotime`` do.
"""

from __future__ import annotations

import torch

from tenex.pseudotime._calls import wrap_module
from tenex.pseudotime._connectivity import smooth_knn_dist
from tenex.pseudotime._connectivity import umap_connectivities
from tenex.pseudotime._diffmap import connected_components
from tenex.pseudotime._diffmap import diffusion_map
from tenex.pseudotime._diffmap import dpt_from_diffmap
from tenex.pseudotime._diffmap import transitions_sym
from tenex.pseudotime._knn import knn
from tenex.pseudotime._knn import scanpy_n_neighbors
from tenex.pseudotime._knn import scanpy_neighbors
from tenex.pseudotime._monocle3_cells import CellClusters
from tenex.pseudotime._monocle3_cells import UMAPEmbedding
from tenex.pseudotime._monocle3_cells import cluster_cells
from tenex.pseudotime._monocle3_cells import umap_embedding
from tenex.pseudotime._monocle3_preprocess import LatentSemanticIndexing
from tenex.pseudotime._monocle3_preprocess import PrincipalComponents
from tenex.pseudotime._monocle3_preprocess import SizeFactors
from tenex.pseudotime._monocle3_preprocess import estimate_size_factors
from tenex.pseudotime._monocle3_preprocess import preprocess_cds

__all__ = ["knn", "scanpy_neighbors", "scanpy_n_neighbors", "smooth_knn_dist", "umap_connectivities",
           "transitions_sym", "diffusion_map", "connected_components", "dpt_from_diffmap", "estimate_size_factors",
           "preprocess_cds", "umap_embedding", "cluster_cells", "SizeFactors", "PrincipalComponents",
           "LatentSemanticIndexing", "UMAPEmbedding", "CellClusters", "to_cupy"]


def to_cupy(x):
    """A torch tensor (dense or sparse CSR) as a CuPy array or CuPy sparse
    matrix, sharing the GPU memory.

    A dict (the details of a call) is converted value by value: its tensors
    and the dicts it holds, while its other values (counts, names, label
    arrays) are kept. Another type of ``x`` raises ``TypeError``.
    """
    if not isinstance(x, (torch.Tensor, dict)):
        raise TypeError(f"to_cupy takes a torch tensor or a dict, got {type(x).__name__}")
    return _to_cupy(x)


def _to_cupy(x):
    import cupy
    if isinstance(x, torch.Tensor) and x.layout == torch.sparse_csr:
        from cupyx.scipy.sparse import csr_matrix
        return csr_matrix((cupy.from_dlpack(x.values()), cupy.from_dlpack(x.col_indices()),
                           cupy.from_dlpack(x.crow_indices())), shape=tuple(x.shape))
    if isinstance(x, dict):
        return {k: _to_cupy(v) for k, v in x.items()}
    if isinstance(x, torch.Tensor):
        return cupy.from_dlpack(x.contiguous())
    return x


# (the result types are documented as members of this module)
UMAPEmbedding.__module__ = CellClusters.__module__ = __name__
SizeFactors.__module__ = PrincipalComponents.__module__ = LatentSemanticIndexing.__module__ = __name__

wrap_module(globals(), __all__)

"""Abstract base class for score-matrix and edge-weight transforms."""

from __future__ import annotations

from abc import ABC, abstractmethod


class Transform(ABC):
    """Base class for composable score or edge-weight transforms.

    Supports both eager invocation (``scores = transform(scores)``) and
    pipeline composition via ``Pipeline`` or the ``|`` operator.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Short canonical transform identifier."""

    @property
    def supports_graph(self) -> bool:
        """Whether this transform can reweight edges of a selected :class:`~tenex.inference.GRN`."""
        return False

    @abstractmethod
    def __call__(self, target, *, device=None):
        """Apply this transform to a :class:`~tenex.te.ScoreMatrix`, tensor, or graph."""

    def __or__(self, other):
        from tenex.pipeline import Pipeline

        return Pipeline((self,)).add(other)


def require_square_scores(target, name: str) -> None:
    """ValueError before any work for a ScoreMatrix that holds only the (n_sources, n) rows of its sources (a
    multivariate estimator with a subset of the variables as sources): the score transforms read the full (n, n)
    matrix."""
    shape = tuple(target.shape)
    n = len(target.variable_names)
    if shape != (n, n):
        raise ValueError(
            f"{name} needs the square (n, n) score matrix; this ScoreMatrix holds the {shape} rows of its sources "
            f"(estimator {target.estimator!r}). Select its edges with FDR (an edge transform such as "
            f"NetworkDeconvolution may follow FDR), or give every variable as a source"
        )


def gene_ordered_scores(target):
    """Align source rows with target columns before a square matrix transform.

    Return the aligned matrix and an index to restore the original source order.
    The index is None if the rows are already aligned.
    """
    import numpy as np
    import torch

    matrix = target.matrix
    index = target.source_indices
    n = len(target.variable_names)
    if index is None or len(index) != n or list(index) == list(range(n)):
        return matrix, None
    restore = torch.as_tensor(np.asarray(index, dtype=np.int64), device=matrix.device)
    position = torch.as_tensor(np.argsort(np.asarray(index, dtype=np.int64)), device=matrix.device)
    return matrix.index_select(0, position), restore

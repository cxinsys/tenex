"""Context Likelihood of Relatedness (CLR) score transform (Faith et al., 2007)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch

from tenex._device import metal_requested
from tenex._device import DeviceSpec, detect_input_device, resolve_device
from tenex.inference.clr import STATISTICS, _library_scores, clr_scores
from tenex.te.result import ScoreMatrix
from tenex.transforms._base import Transform
from tenex.transforms._base import gene_ordered_scores
from tenex.transforms._base import require_square_scores


@dataclass(frozen=True)
class CLR(Transform):
    """Context Likelihood of Relatedness score transform.

    Computes row and column z-scores clamped at zero and combines them as
    ``sqrt(max(z_row, 0)^2 + max(z_col, 0)^2)`` with zero diagonal.

    ``statistics="fixed"`` (default) uses exact integer-sum moments and IEEE
    operations for bit-identical outputs across every GPU model and CPU.
    ``statistics="library"`` uses PyTorch float32 reductions.
    """

    statistics: Literal["fixed", "library"] = "fixed"

    def __post_init__(self):
        if self.statistics not in STATISTICS:
            raise ValueError(f"statistics must be one of {STATISTICS}; got {self.statistics!r}")

    @property
    def name(self) -> str:
        return "clr"

    def _transform_tensor(self, scores: torch.Tensor | np.ndarray, device: DeviceSpec | None) -> torch.Tensor:
        input_dev = detect_input_device(scores)
        metal = metal_requested(device)
        if metal:
            from tenex.kernels.backends import backends
            backends.get("metal").capabilities(())
            if self.statistics != "fixed":
                raise ValueError("Metal CLR requires statistics='fixed'")
        resolved = resolve_device(
            "cpu" if metal else device,
            input_device=input_dev,
            allow_multi=False,
            allow_cpu=True,
            allow_cuda=True,
            prefer_input_device=True,
            context="CLR",
        )
        if isinstance(scores, torch.Tensor):
            matrix = scores.detach().to(device=resolved.primary, dtype=torch.float32)
        else:
            matrix = torch.as_tensor(np.asarray(scores, dtype=np.float32), device=resolved.primary)
        if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
            raise ValueError("CLR requires a square 2-D score matrix")
        if matrix.shape[0] < 2:
            raise ValueError("CLR needs at least two variables")
        if self.statistics == "fixed":
            return clr_scores(matrix, metal=metal)
        return _library_scores(matrix)

    def __call__(self, target, *, device: DeviceSpec | None = None):
        """Apply CLR to a :class:`~tenex.te.ScoreMatrix` or 2-D score tensor/array."""
        if isinstance(target, ScoreMatrix):
            require_square_scores(target, "CLR")
            matrix, restore = gene_ordered_scores(target)
            out = self._transform_tensor(matrix, device)
            if restore is not None:
                out = out.index_select(0, restore.to(out.device))
            return target.with_matrix(out, transform="clr")
        if isinstance(target, (torch.Tensor, np.ndarray)):
            return self._transform_tensor(target, device)
        raise TypeError(
            "CLR expects a ScoreMatrix, torch.Tensor, or numpy.ndarray "
            "(apply CLR before edge selection, not to a GRN); "
            f"got {type(target).__name__}"
        )

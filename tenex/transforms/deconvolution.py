"""Directed Network Deconvolution transform (Feizi et al., 2013)."""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch

from tenex._device import metal_requested
from tenex._device import DeviceSpec, detect_input_device, resolve_device
from tenex.inference.grn import GRN
from tenex.inference.nd import (
    DEFAULT_ND_SCALE,
    SOLVES,
    SPECTRAL_NORMS,
    _choose_solve,
    _validate_nd_scale,
    deconvolve,
)
from tenex.inference.results import NetworkResult
from tenex.te.result import ScoreMatrix
from tenex.transforms._base import Transform
from tenex.transforms._base import gene_ordered_scores
from tenex.transforms._base import require_square_scores


@dataclass(frozen=True)
class NetworkDeconvolution(Transform):
    """Directed Network Deconvolution on a score matrix or selected GRN edges.

    Solves ``G_dir = (I + G)^-1 G`` where ``G`` is the score matrix with zeroed
    diagonal scaled to spectral norm ``scale`` (default ``0.99``).

    - Applied **before** a selector (on a :class:`~tenex.te.ScoreMatrix` or
      2-D tensor), deconvolves the full score matrix on its device.
    - Applied **after** a selector (on a :class:`~tenex.inference.GRN` or
      :class:`~tenex.inference.NetworkResult`), reweights exactly the selected
      directed edges on their device with zero host copies.

    ``spectral_norm="auto"`` consistently selects ``"lanczos"`` (``O(n^2)``,
    bit-identical across GPUs and CPU) in every execution path. Pass
    ``spectral_norm="svd"`` explicitly for cuSOLVER SVD (``O(n^3)``) and
    single-call C++ workflow fusion.
    """

    scale: float = DEFAULT_ND_SCALE
    spectral_norm: Literal["auto", "lanczos", "svd"] = "auto"
    solve: Literal["auto", "library", "fixed"] = "auto"

    def __post_init__(self):
        if self.spectral_norm not in SPECTRAL_NORMS:
            raise ValueError(
                f"spectral_norm must be one of {SPECTRAL_NORMS}; got {self.spectral_norm!r}"
            )
        if self.solve not in SOLVES:
            raise ValueError(f"solve must be one of {SOLVES}; got {self.solve!r}")
        object.__setattr__(self, "scale", _validate_nd_scale(self.scale))

    @property
    def name(self) -> str:
        return "deconvolution"

    @property
    def nd_scale(self) -> float:
        """Alias for :attr:`scale`."""
        return self.scale

    @property
    def supports_graph(self) -> bool:
        return True

    def _transform_tensor(self, scores: torch.Tensor | np.ndarray, device: DeviceSpec | None) -> torch.Tensor:
        input_dev = detect_input_device(scores)
        metal = metal_requested(device)
        if metal:
            from tenex.kernels.backends import backends
            backends.get("metal").capabilities(())
        resolved = resolve_device(
            "cpu" if metal else device,
            input_device=input_dev,
            allow_multi=False,
            allow_cpu=True,
            allow_cuda=True,
            prefer_input_device=True,
            context="NetworkDeconvolution",
        )
        if isinstance(scores, torch.Tensor):
            matrix = scores.detach().to(device=resolved.primary, dtype=torch.float32)
        else:
            matrix = torch.as_tensor(np.asarray(scores, dtype=np.float32), device=resolved.primary)
        if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
            raise ValueError("NetworkDeconvolution requires a square 2-D edge-score matrix")
        _choose_solve(self.solve, matrix.device)
        if not bool(torch.isfinite(matrix).all()):
            raise ValueError("NetworkDeconvolution requires finite edge scores")
        if matrix.numel() == 0:
            return matrix.clone()
        return deconvolve(matrix, self.spectral_norm, self.solve, scale=self.scale, metal=metal).contiguous()

    def _transform_grn(self, grn: GRN, device: DeviceSpec | None) -> GRN:
        metal = metal_requested(device)
        if metal:
            from tenex.kernels.backends import backends
            backends.get("metal").capabilities(())
        resolved = resolve_device(
            "cpu" if metal else device,
            input_device=grn.device,
            allow_multi=False,
            allow_cpu=True,
            allow_cuda=True,
            prefer_input_device=True,
            context="NetworkDeconvolution",
        )
        dev = resolved.primary
        _choose_solve(self.solve, dev)
        pairs = grn.pairs.detach().to(device=dev, dtype=torch.int64)
        weights = grn.edge_scores.detach().to(device=dev, dtype=torch.float32)
        if weights.ndim != 1 or pairs.ndim != 2 or pairs.shape != (weights.numel(), 2) or bool((pairs < 0).any()):
            raise ValueError("GRN must have two nonnegative indices and one score per edge")
        if not bool(torch.isfinite(weights).all()):
            raise ValueError("NetworkDeconvolution requires finite edge scores")
        if weights.numel() == 0:
            return grn.with_scores(weights.clone())

        # Compress incident nodes purely on the target device (no host copy!).
        nodes, inverse = torch.unique(pairs.reshape(-1), sorted=True, return_inverse=True)
        edge_indices = inverse.reshape(-1, 2)
        n_nodes = int(nodes.numel())
        flat_keys = edge_indices[:, 0] * n_nodes + edge_indices[:, 1]
        if int(torch.unique(flat_keys).numel()) != int(weights.numel()):
            raise ValueError("NetworkDeconvolution requires unique directed edges")

        src = edge_indices[:, 0]
        dst = edge_indices[:, 1]
        matrix = torch.zeros((n_nodes, n_nodes), dtype=torch.float32, device=dev)
        matrix[src, dst] = weights
        scores = deconvolve(matrix, self.spectral_norm, self.solve, scale=self.scale, metal=metal)
        return grn.with_scores(scores[src, dst])

    def __call__(self, target, *, device: DeviceSpec | None = None):
        """Apply directed ND to a :class:`ScoreMatrix`, :class:`GRN`, :class:`NetworkResult`, or 2-D array."""
        if isinstance(target, ScoreMatrix):
            require_square_scores(target, "NetworkDeconvolution")
            matrix, restore = gene_ordered_scores(target)
            out = self._transform_tensor(matrix, device)
            if restore is not None:
                out = out.index_select(0, restore.to(out.device))
            return target.with_matrix(out, transform="deconvolution")
        if isinstance(target, GRN):
            return self._transform_grn(target, device)
        if isinstance(target, NetworkResult):
            reweighted = self._transform_grn(target.grn, device)
            updated = copy(target)
            updated.raw_grn = target.grn if target.raw_grn is None else target.raw_grn
            updated.grn = reweighted
            updated.plan = {
                **target.plan,
                "edge_deconvolution": {
                    "stage": "selected_edges",
                    "device": "metal" if metal_requested(device) else str(reweighted.device),
                    "spectral_norm": self.spectral_norm,
                    "solve": self.solve,
                    "scale": self.scale,
                },
            }
            return updated
        if isinstance(target, (torch.Tensor, np.ndarray)):
            return self._transform_tensor(target, device)
        raise TypeError(
            "NetworkDeconvolution expects a ScoreMatrix, GRN, NetworkResult, torch.Tensor, or numpy.ndarray; "
            f"got {type(target).__name__}"
        )

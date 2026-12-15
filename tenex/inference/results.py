"""Unified device-native result containers for network inference."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from tenex._dtype import host_array, host_indices, output_precision
from tenex._result import ensure_tensor
from tenex.inference.grn import GRN
from tenex.te.result import ScoreMatrix


@dataclass
class NetworkResult:
    """Unified result container for all TENEX network inference methods and pipelines.

    Attributes
    ----------
    method : str
        Inference procedure (``"fdr"``, ``"surrogate_test"``, ``"trace"``, ``"point"``).
    grn : GRN
        Final inferred directed network (device-native).
    pre_trim_grn : GRN or None
        Selected edges prior to DPI trimming (when ``dpi_trim=True``).
    raw_grn : GRN or None
        Selected edges prior to post-selection edge transforms (e.g. edge ND).
    scores : ScoreMatrix or None
        Optional retained TE/score matrix.
    intermediates : dict[str, ScoreMatrix | GRN] or None
        Per-stage GPU/CPU intermediate results when ``return_intermediates=True``.
    plan : dict
        Execution plan and hardware provenance.
    timings : dict
        Per-stage durations in seconds (when profiling is enabled or available).
    backend : str
        Implementation identifier (``"native"``, ``"torch"``, ``"cpu"``).
    """

    method: str
    grn: GRN
    pre_trim_grn: GRN | None = None
    raw_grn: GRN | None = None
    scores: ScoreMatrix | None = None
    intermediates: dict[str, ScoreMatrix | GRN] | None = None
    plan: dict[str, Any] = field(default_factory=dict)
    timings: dict[str, float] = field(default_factory=dict)
    backend: str = "native"

    @property
    def device(self) -> torch.device:
        return self.grn.device

    def __len__(self) -> int:
        return len(self.grn)

    def to_numpy(self, *, dtype=None, index_dtype=None) -> dict[str, Any]:
        """Explicitly export network arrays to host NumPy dictionaries."""
        prec = output_precision(dtype)
        opts = dict(dtype=prec, index_dtype=index_dtype)
        out: dict[str, Any] = {
            "grn": self.grn.to_numpy(**opts),
        }
        if self.pre_trim_grn is not None:
            out["pre_trim_grn"] = self.pre_trim_grn.to_numpy(**opts)
        if self.raw_grn is not None:
            out["raw_grn"] = self.raw_grn.to_numpy(**opts)
        if self.scores is not None:
            out["scores"] = self.scores.to_numpy(**opts)
        return out

    def release_device(self) -> None:
        """Move device tensors to CPU and release VRAM."""
        self.grn.release_device()
        if self.pre_trim_grn is not None:
            self.pre_trim_grn.release_device()
        if self.raw_grn is not None:
            self.raw_grn.release_device()
        if self.scores is not None:
            self.scores.release_device()
        if self.intermediates is not None:
            for item in self.intermediates.values():
                if hasattr(item, "release_device"):
                    item.release_device()

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(method='{self.method}', edges={len(self.grn)}, "
            f"device='{self.device}', backend='{self.backend}')"
        )


@dataclass
class SurrogateResult(NetworkResult):
    """Result of :class:`~tenex.inference.SurrogateTest`."""

    observed_te: torch.Tensor | None = None
    mean_surrogate_te: torch.Tensor | None = None
    std_surrogate_te: torch.Tensor | None = None
    effective_te: torch.Tensor | None = None
    p_values: torch.Tensor | None = None
    n_surrogates: int = 0
    shuffle: str = "mirror"
    block_length: int | None = None
    p_method: str = "pooled"
    alpha: float = 0.01
    path: str = "native"
    path_reason: str | None = None

    def __post_init__(self):
        self.observed_te = ensure_tensor(self.observed_te)
        self.mean_surrogate_te = ensure_tensor(self.mean_surrogate_te)
        self.std_surrogate_te = ensure_tensor(self.std_surrogate_te)
        self.effective_te = ensure_tensor(self.effective_te)
        self.p_values = ensure_tensor(self.p_values)

    def to_numpy(self, *, dtype=None, index_dtype=None) -> dict[str, Any]:
        prec = output_precision(dtype)
        out = super().to_numpy(dtype=prec, index_dtype=index_dtype)
        for name in ("observed_te", "mean_surrogate_te", "std_surrogate_te", "effective_te"):
            val = getattr(self, name)
            if val is not None:
                out[name] = host_array(val, prec)
        if self.p_values is not None:
            out["p_values"] = host_array(self.p_values)
        return out

    def release_device(self) -> None:
        super().release_device()
        for name in ("observed_te", "mean_surrogate_te", "std_surrogate_te", "effective_te", "p_values"):
            val = getattr(self, name)
            if isinstance(val, torch.Tensor) and val.is_cuda:
                setattr(self, name, val.detach().cpu())


@dataclass
class TRACEResult(NetworkResult):
    """Result of :class:`~tenex.inference.TRACE` (key-driver OutTE/InTE analysis)."""

    out_te: torch.Tensor = field(default_factory=lambda: torch.empty(0, dtype=torch.float32))
    in_te: torch.Tensor = field(default_factory=lambda: torch.empty(0, dtype=torch.float32))
    variable_names: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=str))
    n_surrogates: int = 100
    significance: float = 2.0

    def __post_init__(self):
        self.out_te = ensure_tensor(self.out_te, dtype=torch.float32)
        self.in_te = ensure_tensor(self.in_te, dtype=torch.float32)
        self.variable_names = np.asarray(self.variable_names)

    def top_drivers(self, k: int = 10) -> list[tuple[str, float]]:
        """Top ``k`` regulators ranked by outgoing marginal transfer entropy (OutTE)."""
        vals = self.out_te.detach().cpu().numpy()
        idx = np.argsort(-vals)[:k]
        return [(str(self.variable_names[i]), float(vals[i])) for i in idx]

    def top_receivers(self, k: int = 10) -> list[tuple[str, float]]:
        """Top ``k`` regulated variables ranked by incoming marginal transfer entropy (InTE)."""
        vals = self.in_te.detach().cpu().numpy()
        idx = np.argsort(-vals)[:k]
        return [(str(self.variable_names[i]), float(vals[i])) for i in idx]

    def to_numpy(self, *, dtype=None, index_dtype=None) -> dict[str, Any]:
        prec = output_precision(dtype)
        out = super().to_numpy(dtype=prec, index_dtype=index_dtype)
        out["out_te"] = host_array(self.out_te, prec)
        out["in_te"] = host_array(self.in_te, prec)
        return out

    def release_device(self) -> None:
        super().release_device()
        if isinstance(self.out_te, torch.Tensor) and self.out_te.is_cuda:
            self.out_te = self.out_te.detach().cpu()
        if isinstance(self.in_te, torch.Tensor) and self.in_te.is_cuda:
            self.in_te = self.in_te.detach().cpu()


@dataclass
class POINTResult(NetworkResult):
    """Result of :class:`~tenex.inference.POINT` (stepwise conditional TE)."""

    density: str = "histogram"
    selected_sources: dict[int, list[int]] = field(default_factory=dict)
    target_p_values: dict[int, float] = field(default_factory=dict)
    selection_log: list[tuple] = field(default_factory=list)
    n_surrogates: int = 100
    alpha: float = 0.05

    def to_numpy(self, *, dtype=None, index_dtype=None) -> dict[str, Any]:
        out = super().to_numpy(dtype=dtype, index_dtype=index_dtype)
        out["selected_sources"] = self.selected_sources
        out["target_p_values"] = self.target_p_values
        out["selection_log"] = self.selection_log
        return out


@dataclass
class TrajectoryResult(NetworkResult):
    """Result of end-to-end pseudotime-to-GRN inference (:func:`tenex.trajectory_grn` or :class:`tenex.Pipeline`)."""

    trajectory: Any = None                           # PseudotimeResult
    lineage: str | None = None
    cell_order: torch.Tensor | None = None           # (n_selected_cells,) int64 on device
    observed_te: torch.Tensor | None = None
    mean_surrogate_te: torch.Tensor | None = None
    std_surrogate_te: torch.Tensor | None = None
    effective_te: torch.Tensor | None = None
    p_values: torch.Tensor | None = None

    def __post_init__(self):
        self.cell_order = ensure_tensor(self.cell_order, dtype=torch.int64)
        self.observed_te = ensure_tensor(self.observed_te)
        self.mean_surrogate_te = ensure_tensor(self.mean_surrogate_te)
        self.std_surrogate_te = ensure_tensor(self.std_surrogate_te)
        self.effective_te = ensure_tensor(self.effective_te)
        self.p_values = ensure_tensor(self.p_values)

    def to_numpy(self, *, dtype=None, index_dtype=None) -> dict[str, Any]:
        prec = output_precision(dtype)
        out = super().to_numpy(dtype=prec, index_dtype=index_dtype)
        out["lineage"] = self.lineage
        if self.cell_order is not None:
            out["cell_order"] = host_indices(self.cell_order, index_dtype)
        if self.trajectory is not None:
            out["trajectory"] = self.trajectory.to_numpy(output_dtype=prec)
        for name in ("observed_te", "mean_surrogate_te", "std_surrogate_te", "effective_te"):
            val = getattr(self, name)
            if val is not None:
                out[name] = host_array(val, prec)
        if self.p_values is not None:
            out["p_values"] = host_array(self.p_values)
        return out

    def release_device(self) -> None:
        super().release_device()
        for name in ("cell_order", "observed_te", "mean_surrogate_te", "std_surrogate_te", "effective_te", "p_values"):
            val = getattr(self, name)
            if isinstance(val, torch.Tensor) and val.is_cuda:
                setattr(self, name, val.detach().cpu())

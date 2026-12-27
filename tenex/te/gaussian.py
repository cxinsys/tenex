"""Pairwise linear Gaussian Transfer Entropy estimator."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal, Union

import numpy as np
import torch

from tenex._device import apple_group, metal_requested
from tenex._device import DeviceSpec, detect_input_device, maybe_warn_small_cuda, resolve_device
from tenex._log import verbose_mode
from tenex.io import normalize_input
from tenex.te._base import TEEstimator
from tenex.te.histogram import _from_legacy_te_result
from tenex.te.result import ScoreMatrix


@dataclass(frozen=True)
class GaussianTE(TEEstimator):
    """Pairwise linear Gaussian Transfer Entropy estimator (Granger causality / (2 ln 2), in bits).

    Computes ``TE(y -> x) = -0.5 log2(1 - r^2)`` (or block ``R^2`` with
    ``source_lags``) from continuous expression or time-series values, with
    optional target history lags, conditioning variables (including
    ``conditions="log_total_counts"``), and segment boundaries.

    Instances are immutable and reusable.
    """

    tau: int = 1
    history: int = 1
    history_step: int = 1
    source_lags: Sequence[int] | None = None
    conditions: Any = None
    segments: Any = None
    segment_ids: Any = None
    segment_standardize: bool = True
    gemm_path: str = "auto"
    gemm_precision: Union[str, np.dtype, type, torch.dtype] = "float64"
    target_tile: int | None = None
    sparse: Union[Literal["auto"], bool] = "auto"
    outputs: tuple[str, ...] = ("te", "partial_correlation", "p_values")
    output_dtype: Union[str, np.dtype, type, torch.dtype, None] = None

    def __post_init__(self):
        if isinstance(self.tau, bool) or not isinstance(self.tau, (int, np.integer)) or self.tau < 1:
            raise ValueError(f"tau must be an integer >= 1; got {self.tau!r}")
        if self.source_lags is not None:
            if isinstance(self.source_lags, (str, bytes)) or not isinstance(self.source_lags, (Sequence, np.ndarray)):
                raise TypeError(f"source_lags must be a sequence of integers or None; got {self.source_lags!r}")
            if any(isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, np.integer)) for x in self.source_lags):
                raise TypeError(f"source_lags must hold integers; got {self.source_lags!r}")
            object.__setattr__(self, "source_lags", tuple(int(x) for x in self.source_lags))
        if not isinstance(self.outputs, tuple):
            object.__setattr__(self, "outputs", tuple(self.outputs))

    @property
    def name(self) -> str:
        return "gaussian"

    def _compute_options(self) -> dict:
        return dict(
            density="gaussian",
            tau=int(self.tau),
            history=int(self.history),
            history_step=int(self.history_step),
            source_lags=self.source_lags,
            conditions=self.conditions,
            segments=self.segments,
            segment_ids=self.segment_ids,
            segment_standardize=bool(self.segment_standardize),
            gemm_path=self.gemm_path,
            gemm_precision=self.gemm_precision,
            batch_targets=self.target_tile,
            sparse_sources=self.sparse,
            outputs=self.outputs,
            output_dtype=self.output_dtype,
        )

    def __call__(
        self,
        data,
        *,
        variable_names=None,
        sources=None,
        layout: str | None = None,
        total_counts=None,
        total_counts_over_given_genes: bool | None = None,
        device: DeviceSpec = "auto",
        profile: bool = False,
        storage: str = "inmem",
        storage_dir=None,
        max_host_memory: int | str | None = None,
        verbose: bool | None = None,
    ) -> ScoreMatrix:
        """Compute Gaussian TE in memory by default (``storage="inmem"``).

        With ``storage="mmap"``, the score tensors use memory-mapped files on the host.
        """
        from tenex._storage import storage_options
        expr = normalize_input(
            data,
            variable_names=variable_names,
            sources=sources,
            layout=layout,
            segments=self.segments,
            segment_ids=self.segment_ids,
            total_counts=total_counts,
            total_counts_over_given_genes=total_counts_over_given_genes,
        )
        input_dev = detect_input_device(expr.values)
        group = apple_group(device)
        metal = metal_requested(device)
        resolved = resolve_device(
            "cpu" if metal or group else device,
            input_device=input_dev,
            allow_multi=True,
            allow_cpu=True,
            allow_cuda=True,
            context="GaussianTE",
        )

        with storage_options(storage, storage_dir, max_host_memory), verbose_mode(verbose):
            maybe_warn_small_cuda(
                expr.n_vars,
                expr.n_samples,
                device=resolved,
                n_sources=None if expr.sources is None else len(expr.sources),
                input_on_cuda=(input_dev is not None and input_dev.type == "cuda"),
                context="GaussianTE",
            )

            from tenex.transferentropy import TransferEntropyEngine

            raw_data = expr._anndata if expr._anndata is not None else expr.values
            if isinstance(raw_data, torch.Tensor):
                raw_data = raw_data.detach().cpu().numpy()

            engine = TransferEntropyEngine(
                data=raw_data,
                variable_names=expr.variable_names,
                sources=expr.sources,
                accelerator="metal" if metal else ("cuda" if resolved.is_cuda else "cpu"),
                devices=resolved.device_ids if resolved.is_cuda else "auto",
                backend="native",
                layout=expr.layout,
                total_counts=expr.total_counts,
                total_counts_over_given_genes=expr.total_counts_over_given_genes,
            )
            engine._apple_group = group
            opts = self._compute_options()
            if expr.segments is not None and opts["segments"] is None:
                opts["segments"] = expr.segments
            if expr.segment_ids is not None and opts["segment_ids"] is None:
                opts["segment_ids"] = expr.segment_ids
            res = engine.compute(profile=profile, verbose=None, **opts)
            return _from_legacy_te_result(res, target_device=resolved.primary)

"""Multivariate (conditional) Histogram Transfer Entropy estimator (TNX-mHTE)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Union

import numpy as np
import torch

from tenex._device import metal_requested
from tenex._device import DeviceSpec, detect_input_device, resolve_device
from tenex._log import verbose_mode
from tenex.io import ExpressionData
from tenex.multivariate_histogram import multivariate_histogram_te as _run_mv_histogram_te
from tenex.te._base import TEEstimator
from tenex.te.multivariate import _resolve_source_indices
from tenex.te.result import ScoreMatrix


@dataclass(frozen=True)
class MultivariateHistogramTE(TEEstimator):
    """Native CUDA/CPU conditional histogram Transfer Entropy (TNX-mHTE) for segmented count series.

    Computes ``I(x_i(t); F_g | y_hat, x_hat)`` in bits for each candidate source
    ``i`` and target ``g`` using exact quantile binning and linear summary
    conditioning (or ``conditioning="target"`` for pairwise histogram TE on the
    same rows). Produces identical bit-exact results across GPU models, CPU,
    and batch plans.

    Instances are immutable and reusable.
    """

    tau: int = 1
    half_life: float | None = None
    n_components: int = 0
    burn_in: int = 0
    num_bins: int = 2
    target_form: Literal["change", "level"] = "change"
    conditioning: Literal["summaries", "target"] = "summaries"
    clr: bool = False
    pca_sample_indices: object = None
    batch_cells: int | None = None
    batch_targets: int | None = None
    output_dtype: Union[str, np.dtype, type, torch.dtype] = "float32"

    @property
    def name(self) -> str:
        return "multivariate_histogram"

    def __call__(
        self,
        data,
        *,
        sources=None,
        variable_names=None,
        device: DeviceSpec = "auto",
        profile: bool = False,
        verbose: bool | None = None,
    ) -> ScoreMatrix:
        """Compute multivariate histogram TE on a 3-D ``(cells, time, genes)`` count tensor/array."""
        if isinstance(data, ExpressionData):
            counts = data.values
            if variable_names is None:
                variable_names = data.variable_names
            if sources is None:
                sources = data.sources
        else:
            counts = data

        metal = metal_requested(device)
        input_dev = detect_input_device(counts)
        resolved = resolve_device(
            "cpu" if metal else device,
            input_device=input_dev,
            allow_multi=True,
            allow_cpu=True,
            allow_cuda=True,
            context="MultivariateHistogramTE",
        )

        shape = tuple(int(s) for s in counts.shape) if hasattr(counts, "shape") else ()
        if len(shape) != 3:
            raise ValueError(
                f"MultivariateHistogramTE expects a 3-D (cells, time, genes) array/tensor; got shape {shape}"
            )
        n_genes = shape[2]
        var_names = (
            np.array([f"v{i}" for i in range(n_genes)])
            if variable_names is None
            else np.asarray(variable_names)
        )
        if var_names.ndim != 1 or len(var_names) != n_genes:
            raise ValueError(
                f"variable_names length ({len(var_names)}) must match n_genes ({n_genes})"
            )

        src_indices, src_names = _resolve_source_indices(sources, var_names, n_genes, "MultivariateHistogramTE")

        with verbose_mode(verbose):
            mv = _run_mv_histogram_te(
                counts,
                src_indices,
                variable_names=var_names,
                tau=self.tau,
                half_life=self.half_life,
                n_components=self.n_components,
                burn_in=self.burn_in,
                num_bins=self.num_bins,
                target_form=self.target_form,
                conditioning=self.conditioning,
                clr=self.clr,
                pca_sample_indices=self.pca_sample_indices,
                device="metal" if metal else resolved,
                batch_cells=self.batch_cells,
                batch_targets=self.batch_targets,
                output_dtype=self.output_dtype,
            )

        return ScoreMatrix(
            mv.matrix_device,
            var_names,
            sources=src_names,
            source_indices=mv.source_indices,
            estimator="multivariate_histogram",
            tau=int(self.tau),
            backend="native",
            kernel=mv.estimator,
            clr=mv.clr_matrix_device,
        )

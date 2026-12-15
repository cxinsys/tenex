"""Multivariate (conditional) Gaussian Transfer Entropy estimator on CUDA."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Union

import numpy as np
import torch

from tenex._device import DeviceSpec, detect_input_device, resolve_device
from tenex._log import verbose_mode
from tenex.inference.nd import DEFAULT_ND_SCALE
from tenex.io import ExpressionData
from tenex.multivariate import multivariate_gaussian_te as _run_mv_gaussian_te
from tenex.te._base import TEEstimator
from tenex.te.result import ScoreMatrix


def _resolve_source_indices(
    sources, variable_names: np.ndarray | None, n_genes: int, context: str = "MultivariateGaussianTE"
) -> tuple[np.ndarray, np.ndarray | None]:
    """Accept either integer indices or string variable names for multivariate sources (``context``: the estimator
    named in the errors)."""
    if sources is None:
        raise ValueError(f"{context} requires 'sources' (variable names or integer gene indices)")
    arr = np.atleast_1d(np.asarray(sources))
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("sources must be a non-empty 1-D sequence of variable names or integer indices")
    if arr.dtype.kind in "iu":
        indices = arr.astype(np.int64)
        outside = [int(i) for i in indices.tolist() if not 0 <= i < n_genes]
        if outside:
            raise ValueError(
                f"{context}: source indices {outside[:5]} lie outside [0, {n_genes}) for the {n_genes} genes"
            )
        names_out = None if variable_names is None else variable_names[indices]
        return indices, names_out
    if variable_names is None:
        raise ValueError("variable_names is required when sources are given as names")
    lookup = {str(name): i for i, name in enumerate(variable_names.tolist())}
    missing = [str(s) for s in arr.tolist() if str(s) not in lookup]
    if missing:
        raise ValueError(f"source names not found in variable_names: {missing[:5]}")
    indices = np.array([lookup[str(s)] for s in arr.tolist()], dtype=np.int64)
    return indices, arr


@dataclass(frozen=True)
class MultivariateGaussianTE(TEEstimator):
    """Native CUDA conditional Gaussian Transfer Entropy for segmented count series.

    Estimates each candidate source's contribution conditioned on the target's
    own lag, all other candidate sources at lag ``t``, and optional PCA
    components. All output matrices stay on the target CUDA GPU.

    Set ``exact_form=True`` with ``gemm_precision="float64"`` for reproducible
    scores across GPU models. With ``p_values=True``, the result includes
    two-sided p-values for each source and target. The test treats cells
    as independent and uses a Bartlett adjustment for small samples.
    SciPy evaluates the t distribution on the CPU. Use
    ``FDR(use_p_values=True)`` before any score transform to select edges.
    """

    tau: int = 1
    half_life: float | None = None
    n_components: int = 0
    burn_in: int = 0
    pca_sample_indices: object = None
    deconvolve: bool = False
    nd_scale: float = DEFAULT_ND_SCALE
    batch_cells: int | None = None
    gemm_precision: Union[str, np.dtype, type, torch.dtype] = "float64"
    output_dtype: Union[str, np.dtype, type, torch.dtype] = "float32"
    exact_form: bool = False
    p_values: bool = False

    @property
    def name(self) -> str:
        return "multivariate_gaussian"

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
        """Compute multivariate Gaussian TE on a 3-D ``(cells, time, genes)`` count tensor/array."""
        if isinstance(data, ExpressionData):
            counts = data.values
            if variable_names is None:
                variable_names = data.variable_names
            if sources is None:
                sources = data.sources
        else:
            counts = data

        input_dev = detect_input_device(counts)
        resolved = resolve_device(
            device,
            input_device=input_dev,
            allow_multi=False,
            allow_cpu=False,
            allow_cuda=True,
            context="MultivariateGaussianTE",
        )

        shape = tuple(int(s) for s in counts.shape) if hasattr(counts, "shape") else ()
        if len(shape) != 3:
            raise ValueError(
                f"MultivariateGaussianTE expects a 3-D (cells, time, genes) array/tensor; got shape {shape}"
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

        src_indices, src_names = _resolve_source_indices(sources, var_names, n_genes)

        with verbose_mode(verbose):
            mv = _run_mv_gaussian_te(
                counts,
                src_indices,
                variable_names=var_names,
                tau=self.tau,
                half_life=self.half_life,
                n_components=self.n_components,
                burn_in=self.burn_in,
                deconvolve=self.deconvolve,
                deconvolution_scale=self.nd_scale,
                pca_sample_indices=self.pca_sample_indices,
                device=resolved.primary,
                batch_cells=self.batch_cells,
                output_dtype=self.output_dtype,
                gemm_precision=self.gemm_precision,
                exact_form=self.exact_form,
                p_values=self.p_values,
            )

        return ScoreMatrix(
            mv.matrix_device,
            var_names,
            sources=src_names,
            source_indices=mv.source_indices,
            estimator="multivariate_gaussian",
            tau=int(self.tau),
            backend="native",
            kernel="multivariate_gaussian",
            partial_correlation=mv.partial_correlation_device,
            p_values=mv.p_values_device,
            deconvolved=mv.deconvolved_matrix_device,
        )

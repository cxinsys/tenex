"""Histogram transfer entropy with optional bin coarsening."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

import numpy as np
import torch

from tenex._device import apple_group, apple_silicon, automatic_device, metal_requested
from tenex._device import DeviceSpec, detect_input_device, maybe_warn_small_cuda, resolve_device
from tenex._log import verbose_mode
from tenex.io import normalize_input
from tenex.io import series_from_segments
from tenex.result import _PairRows
from tenex.te._base import TEEstimator
from tenex.te.result import ScoreMatrix
from tenex.te.result import _SourceRowsOutput


BINARIZATION_KWARGS = ("q",)


def check_binarization_kwargs(kwargs) -> dict:
    """``binarization_kwargs`` as a new dict: its only key is ``"q"``, the quantile of ``binarization="quantile"``
    (a number in [0, 1]). Another key raises ValueError, a value that is not a mapping TypeError."""
    if not isinstance(kwargs, dict):
        raise TypeError(f"binarization_kwargs must be a dict such as {{'q': 0.75}} or None; got {kwargs!r}")
    unknown = sorted(str(key) for key in kwargs if key not in BINARIZATION_KWARGS)
    if unknown:
        raise ValueError(
            f"unknown binarization_kwargs keys {unknown}; the only key is 'q' (the quantile of "
            "binarization='quantile', for example {'q': 0.75})"
        )
    return dict(kwargs)


@dataclass(frozen=True)
class HistogramTE(TEEstimator):
    """Estimate histogram transfer entropy using FastTENET binning.

    Discretizes (or binarizes) each variable's time series, remaps occupied bins
    densely, optionally coarsens high-cardinality genes to fit on-chip GPU
    shared memory, and computes all pairwise (or source-filtered) TE values.

    Coarsening can change scores across GPUs. Set ``coarsening=False`` to
    preserve the original bin partition.

    On Apple silicon, pass ``device="mps"`` to use host binning and the Metal
    scoring kernel. With default binning backends, FSBW-L, detection, median
    and quantile use the native Metal build. Other MPS settings use the
    staged torch path. The score matrix stays on MPS. Use ``scores.cpu()`` for
    CPU network selection.
    """

    tau: int = 1
    binning: str = "FSBW-L"
    kp: float = 0.5
    num_bins: int | None = None
    binarization: str | None = None
    binarization_kwargs: dict | None = None
    coarsening: bool | None = None
    bin_max_fix: int | None = None
    backend: Literal["auto", "native", "torch"] = "auto"
    kernel: str | None = None
    binning_backend: Literal["auto", "cuda", "numpy"] = "auto"
    binarization_backend: Literal["numpy", "torch", "cupy", "cuda"] | None = None

    def __post_init__(self):
        if isinstance(self.tau, bool) or not isinstance(self.tau, (int, np.integer)) or self.tau < 1:
            raise ValueError(f"tau must be an integer >= 1; got {self.tau!r}")
        if self.backend not in ("auto", "native", "torch"):
            raise ValueError(f"backend must be 'auto', 'native', or 'torch'; got {self.backend!r}")
        if self.binning_backend not in ("auto", "cuda", "numpy"):
            raise ValueError(f"binning_backend must be 'auto', 'cuda', or 'numpy'; got {self.binning_backend!r}")
        if self.binarization_kwargs is not None:
            object.__setattr__(self, "binarization_kwargs", check_binarization_kwargs(self.binarization_kwargs))

    @property
    def name(self) -> str:
        return "histogram"

    def _supports_native_cuda_input(self) -> bool:
        if self.backend == "torch":
            return False
        if self.kernel is not None or self.binning_backend == "numpy" or self.binarization_backend is not None:
            return False
        return True

    def _compute_options(self) -> dict:
        quantile = float((self.binarization_kwargs or {}).get("q", 0.5))
        return dict(
            binning_method=self.binning,
            binarization=self.binarization,
            binarization_backend=self.binarization_backend,
            quantile=quantile,
            kp=self.kp,
            num_bins=self.num_bins,
            tau=int(self.tau),
            kernel=self.kernel,
            coarsening=True if self.coarsening is None else bool(self.coarsening),
            bin_max_fix=self.bin_max_fix,
            binning_backend=self.binning_backend,
            density="histogram",
        )

    def __call__(
        self,
        data,
        *,
        variable_names=None,
        sources=None,
        device: DeviceSpec = "auto",
        profile: bool = False,
        verbose: bool | None = None,
    ) -> ScoreMatrix:
        """Compute histogram Transfer Entropy and return a device-native :class:`ScoreMatrix`."""
        expr = normalize_input(data, variable_names=variable_names, sources=sources)
        if isinstance(expr.values, torch.Tensor) and expr.values.device.type == "mps":
            # The host discretizer also handles the per-series views before taking lag pairs.
            expr = replace(expr, values=expr.values.detach().cpu())
        expr = series_from_segments(expr, "HistogramTE")
        input_dev = detect_input_device(expr.values)
        # Metal computes TE from host bins and returns a host ScoreMatrix.
        group = apple_group(device)
        if group and (self.backend == "native" or self.kernel is not None or expr.sources is not None):
            raise ValueError("Apple device groups require all sources, no kernel override and backend='auto' or 'torch'")
        metal = metal_requested(device)
        if metal and self.backend == 'native':
            raise ValueError("Metal requires backend='torch' or 'auto'")
        resolved = resolve_device(
            "cpu" if metal or group else device,
            input_device=input_dev,
            allow_multi=True,
            allow_cpu=True,
            allow_cuda=True,
            allow_mps=True,
            context="HistogramTE",
        )

        with verbose_mode(verbose):
            maybe_warn_small_cuda(
                expr.n_vars,
                expr.n_samples,
                device=resolved,
                n_sources=None if expr.sources is None else len(expr.sources),
                input_on_cuda=(input_dev is not None and input_dev.type == "cuda"),
                context="HistogramTE",
            )

            # Zero-copy CUDA input fast path: consume GPU tensor in place without touching host memory.
            if (
                isinstance(expr.values, torch.Tensor)
                and expr.values.is_cuda
                and resolved.is_cuda
                and not resolved.is_multi
                and self._supports_native_cuda_input()
            ):
                from tenex.native import _run_device
                from tenex.transferentropy import _device_bins, _release_cached_device_memory

                if expr.layout == "samples_first":
                    tensor = expr.values.T
                elif expr.layout in ("auto", "variables_first"):
                    tensor = expr.values
                else:
                    raise ValueError(f"HistogramTE does not support layout {expr.layout!r}")
                if tensor.ndim != 2:
                    raise ValueError(f"HistogramTE requires a 2-D matrix; got shape {tuple(tensor.shape)}")
                if len(expr.variable_names) != int(tensor.shape[0]):
                    raise ValueError(
                        f"variable_names length ({len(expr.variable_names)}) must match "
                        f"n_vars ({int(tensor.shape[0])})"
                    )
                _release_cached_device_memory(resolved.index)
                quantile = float((self.binarization_kwargs or {}).get("q", 0.5))
                raw, _ = _run_device(
                    tensor,
                    None,
                    None,
                    expr.variable_names,
                    expr.sources,
                    device=resolved.index,
                    binning_method=self.binning,
                    binarization=self.binarization,
                    num_bins=self.num_bins,
                    quantile=quantile,
                    kp=self.kp,
                    tau=int(self.tau),
                    coarsening=True if self.coarsening is None else bool(self.coarsening),
                    bin_max_fix=self.bin_max_fix,
                    infer_network=False,
                    return_te=True,
                    return_bins=True,
                    device_outputs=True,
                )
                bins = raw.bin_arrs
                if isinstance(bins, torch.Tensor):
                    bins = _device_bins(bins, int(raw.bin_max))
                return ScoreMatrix(
                    raw.matrix,
                    expr.variable_names,
                    sources=expr.sources,
                    estimator="histogram",
                    tau=int(self.tau),
                    backend="native",
                    kernel="",
                    timings=dict(raw.timings) if profile else None,
                    bins=bins,
                    n_per_var=raw.n_per_var,
                    bin_max=int(raw.bin_max),
                    bin_max_alg=int(raw.bin_max_alg),
                )

            # Standard host / multi-GPU / CPU / torch-backend path via internal engine (exact algorithm parity)
            from tenex.transferentropy import TransferEntropyEngine

            if isinstance(expr.values, torch.Tensor) and expr.values.is_cuda:
                raise ValueError(
                    "HistogramTE with CUDA tensor input requires single-GPU native execution; "
                    "pass backend='auto'/'native' and a single CUDA device, or move input to CPU first"
                )
            raw_data = expr._anndata if expr._anndata is not None else expr.values
            engine_layout = "variables_first" if expr._anndata is not None else expr.layout
            if isinstance(raw_data, torch.Tensor):
                raw_data = raw_data.detach().cpu().numpy()
            if engine_layout == "samples_first" and not isinstance(raw_data, (list, tuple)):
                # one (T, n_vars) matrix: its (n_vars, T) view, as the CUDA tensor route takes it
                raw_data = raw_data.T
                engine_layout = "variables_first"

            engine_backend = "torch" if metal or group else self.backend
            if engine_backend == "auto":
                engine_backend = "native"
                if resolved.type == "mps":
                    from tenex.kernels.mps import supports_native
                    if not supports_native(self.binning, self.binarization, self.binning_backend,
                                           self.binarization_backend):
                        engine_backend = "torch"
            apple_auto = resolved.is_cpu and automatic_device(device) and apple_silicon()
            engine = TransferEntropyEngine(
                data=raw_data,
                variable_names=expr.variable_names,
                sources=expr.sources,
                accelerator="auto" if apple_auto else "metal" if metal else resolved.type,
                devices=resolved.device_ids if resolved.is_cuda else "auto",
                layout=engine_layout,
                **({} if apple_auto and self.backend == "auto" else {"backend": engine_backend}),
            )
            engine._apple_group = group
            res = engine.compute(
                profile=profile,
                verbose=None,
                **self._compute_options(),
            )
            return _from_legacy_te_result(res, target_device=resolved.primary)


def _device_output(held):
    """The device tensor of an output of an internal result, or its host array. The device rows of the sources of
    a Gaussian run with sources (SourceRows) stay (s, n) rows on their device (_SourceRowsOutput, whose (n, n)
    tensor has the shape, row order and values of the host array of the CPU run), also when a host copy of the
    output exists."""
    from tenex.gaussian_te import SourceRows

    if isinstance(held, SourceRows) and isinstance(held.rows, np.memmap):
        from tenex._storage import current
        return _SourceRowsOutput(torch.from_numpy(held.rows), held.src_idx, held.n, held.fill, current.get())
    if isinstance(held, SourceRows) and held.device is not None:
        return _SourceRowsOutput(held.device, held.src_idx, held.n, held.fill)
    return held.device if held.device is not None else held.get()


def _from_legacy_te_result(res, *, target_device: torch.device) -> ScoreMatrix:
    """Convert an internal ``TransferEntropyResult`` to a device-native :class:`ScoreMatrix` without host copies."""
    if isinstance(res._matrix, _PairRows) and res._matrix.device is None and res._matrix.pairs is not None:
        matrix_obj = res._matrix.pairs
    else:
        matrix_obj = _device_output(res._matrix)

    bins_obj = res._bins.device if res._bins.device is not None else res._bins.get()
    pc_obj = _device_output(res._partial_correlation)
    pv_obj = _device_output(res._p_values)

    return ScoreMatrix(
        matrix_obj,
        res.variable_names,
        sources=res.sources,
        estimator=res.density,
        tau=res.tau,
        backend=res.backend,
        backend_reason=res.backend_reason,
        kernel=res.kernel,
        timings=res.timings,
        bins=bins_obj,
        n_per_var=res.n_bins,
        bin_max=res.bin_max,
        bin_max_alg=res.bin_max_alg,
        partial_correlation=pc_obj,
        p_values=pv_obj,
        n_samples=res.n_samples,
        history=res.history,
        history_step=res.history_step,
        source_lags=res.source_lags,
        condition_names=res.condition_names,
        condition_sources=res.condition_sources,
        path_choice=res.path_choice,
        segments=getattr(res, "segments", None),
    )

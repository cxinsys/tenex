"""Unified composable Pipeline with automatic C++/CUDA native fusion."""

from __future__ import annotations

import contextlib
from collections.abc import Iterable, Sequence
from dataclasses import replace
from typing import Any

import numpy as np
import torch

from tenex._device import (DeviceSpec, apple_group, apple_silicon, automatic_device, detect_input_device,
                           metal_requested, resolve_device)
from tenex._log import verbose_mode, vprint
from tenex.inference import bh_fdr_gpu, make_grn
from tenex.inference.grn import GRN
from tenex.inference.results import NetworkResult, SurrogateResult
from tenex.inference.selectors import FDR, POINT, Selector, SurrogateTest, TRACE
from tenex.io import ExpressionData, normalize_input
from tenex.te._base import TEEstimator
from tenex.te.gaussian import GaussianTE
from tenex.te.histogram import HistogramTE
from tenex.te.multivariate import MultivariateGaussianTE
from tenex.te.multivariate_histogram import MultivariateHistogramTE
from tenex.te.result import ScoreMatrix
from tenex.transforms import CLR, NetworkDeconvolution, Transform

PipelineStep = TEEstimator | Transform | Selector


def _flatten_steps(steps: Iterable) -> tuple[PipelineStep, ...]:
    flat: list[PipelineStep] = []
    for item in steps:
        if isinstance(item, Pipeline):
            flat.extend(item._steps)
        elif isinstance(item, (TEEstimator, Transform, Selector)):
            flat.append(item)
        else:
            raise TypeError(
                "Pipeline steps must be TEEstimator, Transform, Selector, or Pipeline instances; "
                f"got {type(item).__name__}"
            )
    return tuple(flat)


class Pipeline:
    """Immutable, composable TENEX workflow with automatic native C++/CUDA fusion.

    A pipeline is an ordered sequence of:

    ``[Estimator?, *ScoreTransforms, Selector?, *EdgeTransforms]``

    Examples
    --------
    >>> pipe = tnx.Pipeline([
    ...     tnx.HistogramTE(tau=1),
    ...     tnx.transforms.NetworkDeconvolution(scale=0.99),
    ...     tnx.transforms.CLR(),
    ...     tnx.inference.FDR(alpha=0.01, dpi_trim=True),
    ... ])
    >>> # Equivalent pipe-operator syntax:
    >>> pipe = tnx.HistogramTE(tau=1) | tnx.NetworkDeconvolution() | tnx.CLR() | tnx.FDR(alpha=0.01)
    >>> result = pipe(data, device="cuda")

    When all stages match a native single-call CUDA pattern, ``Pipeline``
    executes them inside one C++/CUDA call with zero intermediate Python
    allocations and zero host copies. Otherwise, stages execute sequentially
    with all intermediate :class:`~tenex.te.ScoreMatrix` and :class:`~tenex.inference.GRN`
    objects staying resident on the target device.
    """

    def __init__(self, steps: Sequence[PipelineStep] = ()):
        if isinstance(steps, (TEEstimator, Transform, Selector, Pipeline)):
            steps = (steps,)
        self._steps: tuple[PipelineStep, ...] = _flatten_steps(steps)
        self._estimator: TEEstimator | None = None
        self._pre_transforms: tuple[Transform, ...] = ()
        self._selector: Selector | None = None
        self._post_transforms: tuple[Transform, ...] = ()
        self._parse_and_validate()

    def _parse_and_validate(self) -> None:
        est: TEEstimator | None = None
        pre: list[Transform] = []
        sel: Selector | None = None
        post: list[Transform] = []

        for idx, step in enumerate(self._steps):
            if isinstance(step, TEEstimator):
                if idx != 0 or est is not None:
                    raise ValueError("A TEEstimator must be the first step and appear at most once in a Pipeline")
                est = step
            elif isinstance(step, Transform):
                if sel is None:
                    pre.append(step)
                else:
                    if not step.supports_graph:
                        raise ValueError(
                            f"Transform {step.name!r} operates on full score matrices and cannot run after "
                            f"selector {sel.name!r}"
                        )
                    post.append(step)
            elif isinstance(step, Selector):
                if sel is not None:
                    raise ValueError("A Pipeline may contain at most one Selector")
                sel = step

        # Cross-stage semantic compatibility checks (fail fast before GPU work)
        if sel is not None:
            if isinstance(sel, (SurrogateTest, TRACE, POINT)) and pre:
                raise ValueError(
                    f"Selector {sel.name!r} operates directly on TE/expression inputs and cannot follow "
                    f"score transforms {[t.name for t in pre]}"
                )
            if isinstance(est, GaussianTE) and isinstance(sel, TRACE):
                raise ValueError("TRACE requires histogram bins and cannot follow GaussianTE")
            if (
                isinstance(sel, SurrogateTest)
                and sel.taus is not None
                and est is not None
                and not isinstance(est, HistogramTE)
            ):
                raise ValueError(
                    "SurrogateTest(taus=...) recomputes the histogram TE at each lag and needs HistogramTE "
                    f"as the estimator; got {type(est).__name__}. With GaussianTE, set the lag with "
                    "GaussianTE(tau=...) and use SurrogateTest without taus"
                )
            if isinstance(est, (MultivariateGaussianTE, MultivariateHistogramTE)) and isinstance(
                sel, (SurrogateTest, TRACE, POINT)
            ):
                raise ValueError(
                    f"Selector {sel.name!r} is not supported after {type(est).__name__}; use FDR on the "
                    "multivariate ScoreMatrix (NetworkDeconvolution may follow FDR as an edge transform; CLR and "
                    "NetworkDeconvolution before FDR need every variable as a source)"
                )

        self._estimator = est
        self._pre_transforms = tuple(pre)
        self._selector = sel
        self._post_transforms = tuple(post)

    @property
    def steps(self) -> tuple[PipelineStep, ...]:
        return self._steps

    @property
    def estimator(self) -> TEEstimator | None:
        return self._estimator

    @property
    def pre_transforms(self) -> tuple[Transform, ...]:
        return self._pre_transforms

    @property
    def selector(self) -> Selector | None:
        return self._selector

    @property
    def post_transforms(self) -> tuple[Transform, ...]:
        return self._post_transforms

    def add(self, *steps: PipelineStep) -> "Pipeline":
        """Return a new :class:`Pipeline` with additional steps appended."""
        return Pipeline((*self._steps, *steps))

    def __or__(self, other: PipelineStep | "Pipeline") -> "Pipeline":
        return self.add(other)

    def __len__(self) -> int:
        return len(self._steps)

    def __iter__(self):
        return iter(self._steps)

    def __getitem__(self, index):
        return self._steps[index]

    def __repr__(self) -> str:
        inner = ", ".join(repr(s) for s in self._steps)
        return f"Pipeline([{inner}])"

    # ── Fusion Planner ───────────────────────────────────────────────────

    def _can_use_native_surrogate(self, resolved_device, expr: ExpressionData | None = None) -> bool:
        est, sel = self._estimator, self._selector
        if not resolved_device.is_cuda or resolved_device.is_multi:
            return False
        if expr is not None:
            # one series as a 2-D matrix: a list of series, a 3-D array and segments go through the staged route,
            # which keeps the lag pairs and the surrogate shifts within each series
            values = expr._anndata.X if expr._anndata is not None else expr.values
            if isinstance(values, (list, tuple)) or len(getattr(values, "shape", ())) != 2:
                return False
            if expr.segments is not None or expr.segment_ids is not None:
                return False
        if not isinstance(est, HistogramTE) or not isinstance(sel, SurrogateTest):
            return False
        if self._pre_transforms or not est._supports_native_cuda_input():
            return False
        if sel.taus is not None or sel.block_length is not None or sel.strata_key is not None:
            return False
        return sel.shuffle in ("auto", "mirror", "circular") and sel.p_method in ("auto", "pooled")

    def _apple_group(self, device, trajectory):
        group = apple_group(device)
        if group:
            point = isinstance(self._selector, POINT)
            if isinstance(self._estimator, (GaussianTE, MultivariateGaussianTE)):
                if trajectory or point:
                    raise ValueError("Apple Gaussian groups support scoring and host selection, without POINT")
                return group
            if (not (isinstance(self._estimator, HistogramTE) or
                                   (point and self._estimator is None)) or
                    (point and self._selector.density == "gaussian")):
                raise ValueError("Apple device groups support binary HistogramTE and histogram POINT")
        return group

    def _metal_pipeline(self, device, trajectory=False):
        if not metal_requested(device):
            return False
        histogram = isinstance(self._estimator, HistogramTE)
        allowed = (FDR, TRACE, SurrogateTest) if histogram else (FDR, SurrogateTest) if isinstance(self._estimator, GaussianTE) else (FDR,)
        if ((trajectory and not histogram) or not isinstance(self._estimator, (HistogramTE, GaussianTE, MultivariateHistogramTE))
                or (self._selector is not None and not isinstance(self._selector, allowed))):
            raise ValueError("Metal supports HistogramTE with FDR, TRACE or SurrogateTest and GaussianTE with FDR or SurrogateTest and MultivariateHistogramTE with FDR")
        return True

    def explain(self, *, device: DeviceSpec = "auto", trajectory: bool = False) -> dict[str, Any]:
        """Describe the resolved execution strategy without running any computation."""
        allow_cpu = apple_silicon() or (not trajectory and not isinstance(self._selector, POINT))
        allow_multi = not trajectory
        group = self._apple_group(device, trajectory)
        metal = self._metal_pipeline(device, trajectory)
        resolved = resolve_device(
            "cpu" if metal or group else device,
            allow_multi=allow_multi,
            allow_cpu=allow_cpu,
            allow_cuda=True,
            context="Pipeline.explain",
        )
        if trajectory:
            mode = "staged_trajectory" if resolved.is_cpu else "native_trajectory"
        elif isinstance(self._selector, POINT):
            mode = "native_point"
        elif isinstance(self._estimator, GaussianTE) and isinstance(self._selector, SurrogateTest):
            mode = "host_gaussian_surrogate" if resolved.is_cpu else "native_gaussian_surrogate"
        elif self._can_use_native_surrogate(resolved):
            mode = "native_surrogate"
        else:
            mode = "staged_device"

        return {
            "mode": "metal_te_host_result" if metal and mode == "staged_device" else mode,
            "device": list(group) if group else "metal" if metal else str(resolved),
            "estimator": None if self._estimator is None else self._estimator.name,
            "pre_transforms": [t.name for t in self._pre_transforms],
            "selector": None if self._selector is None else self._selector.name,
            "post_transforms": [t.name for t in self._post_transforms],
        }

    # ── Execution ────────────────────────────────────────────────────────

    def _run_native_histogram_surrogate(
        self,
        expr: ExpressionData,
        resolved,
        *,
        keep_scores: bool,
        keep_statistics: bool,
        return_intermediates: bool,
    ) -> SurrogateResult:
        from tenex.inference.fdr import _trim
        from tenex.inference.surrogate_testing import _resolve_surrogates, _surrogates_used
        from tenex.native import _bin_columns, _run_device, _run_native_pipeline
        from tenex.transferentropy import _device_bins, _release_cached_device_memory

        est = self._estimator
        sel = self._selector
        assert isinstance(est, HistogramTE) and isinstance(sel, SurrogateTest)
        sel._check_n_surrogates("histogram")

        index = resolved.index
        dev = resolved.primary
        _release_cached_device_memory(index)
        quantile = float((est.binarization_kwargs or {}).get("q", 0.5))
        keep_te = bool(keep_scores or keep_statistics or return_intermediates)

        if isinstance(expr.values, torch.Tensor) and expr.values.is_cuda:
            tensor = expr.values.T if expr.layout == "samples_first" else expr.values
            n_time = int(tensor.shape[1])
            n_vars = int(tensor.shape[0])
            raw_host = None
        else:
            tensor = None
            raw = expr._anndata.X if expr._anndata is not None else expr.values
            if expr._anndata is not None or expr.layout == "samples_first":
                raw = raw.T
            if isinstance(raw, torch.Tensor):
                raw = raw.detach().cpu().numpy()
            raw_host = raw
            n_time = int(raw_host.shape[1])
            n_vars = int(raw_host.shape[0])

        n_columns = _bin_columns(n_time, est.binning, -1 if est.binarization is None else 0)
        auto_shuffle = sel.shuffle == "auto"
        shuffle = "mirror" if auto_shuffle else sel.shuffle
        n_surr_req = _resolve_surrogates(sel.n_surrogates, n_columns, shuffle, None)
        # the count of the shift with the most offsets before the run, the count of the shift it takes after it
        sel._check_surrogates_used(sel._surrogates_used(n_columns, None if auto_shuffle else shuffle), n_columns)

        common_kwargs = dict(
            binning_method=est.binning,
            binarization=est.binarization,
            num_bins=est.num_bins,
            quantile=quantile,
            kp=est.kp,
            tau=int(est.tau),
            coarsening=True if est.coarsening is None else bool(est.coarsening),
            bin_max_fix=est.bin_max_fix,
            fdr=float(sel.alpha),
            dpi=False,
            trim_threshold=0.0,
            n_surrogates=max(3, int(n_surr_req)),
            seed=int(sel.seed),
            n_strata=sel._resolved_n_strata("histogram"),
            min_distinct=int(sel.min_distinct),
            return_te=keep_te,
            return_bins=keep_scores,
            infer_network=True,
            device_outputs=True,
            mirror=None if auto_shuffle else (shuffle == "mirror"),
        )

        if tensor is not None:
            native, _ = _run_device(
                tensor, None, None, expr.variable_names, expr.sources, device=index, **common_kwargs
            )
        else:
            native = _run_native_pipeline(
                raw_host, expr.variable_names, expr.sources, device=index, **common_kwargs
            )

        if auto_shuffle:
            shuffle = "mirror" if native.timings.get("pooled_mirror", 1.0) == 1.0 else "circular"
        n_used = int(_surrogates_used(n_surr_req, n_columns, shuffle, None))
        sel._check_surrogates_used(n_used, n_columns)

        src = np.asarray(native.edge_sources, dtype=np.int64)
        tgt = np.asarray(native.edge_targets, dtype=np.int64)
        order = np.lexsort((tgt, src))
        pairs_np = np.stack((src[order], tgt[order]), axis=1)
        scores_np = np.asarray(native.edge_scores, dtype=np.float32)[order]
        pairs = torch.as_tensor(pairs_np, dtype=torch.int64, device=dev)
        edge_scores = torch.as_tensor(scores_np, device=dev)
        grn = GRN._from_pairs(expr.variable_names, pairs, edge_scores)
        pre_trim_grn = None
        if sel.dpi_trim:
            # the edges before trimming, also when there is none (as on the staged route)
            pre_trim_grn = grn
            if len(grn) > 0:
                grn = _trim(
                    np.empty((n_vars, 0), dtype=np.float32),
                    expr.variable_names,
                    pairs_np,
                    scores_np,
                    dev,
                    512,
                    float(sel.dpi_trim_threshold),
                ).to(dev)

        te_sm = None
        if keep_scores or return_intermediates:
            bins = native.bin_arrs
            if isinstance(bins, torch.Tensor):
                bins = _device_bins(bins, int(native.bin_max))
            te_sm = ScoreMatrix(
                native.matrix,
                expr.variable_names,
                sources=expr.sources,
                estimator="histogram",
                tau=int(est.tau),
                backend="native",
                bins=bins,
                n_per_var=native.n_per_var,
                bin_max=int(native.bin_max),
                bin_max_alg=int(native.bin_max_alg),
            )

        result = SurrogateResult(
            method="surrogate_test",
            grn=grn,
            pre_trim_grn=pre_trim_grn,
            scores=te_sm if keep_scores else None,
            observed_te=native.matrix if keep_statistics else None,
            mean_surrogate_te=native.mean_surrogate_te if keep_statistics else None,
            std_surrogate_te=native.std_surrogate_te if keep_statistics else None,
            effective_te=native.effective_te if keep_statistics else None,
            p_values=native.p_values if keep_statistics else None,
            n_surrogates=n_used,
            shuffle=shuffle,
            p_method="pooled",
            alpha=float(sel.alpha),
            path="native",
            plan={"mode": "native_surrogate", "device": str(dev), "shuffle_method": shuffle},
            timings=dict(native.timings),
            backend="native",
        )
        return self._apply_post_transforms(
            result,
            dev,
            return_intermediates=return_intermediates,
            initial_intermediates=({"te": te_sm, "surrogate_test": grn} if return_intermediates and te_sm is not None else None),
        )

    def _run_gaussian_surrogate(
        self,
        expr: ExpressionData,
        resolved,
        *,
        group, metal,
        keep_scores: bool,
        keep_statistics: bool,
        return_intermediates: bool,
        verbose: bool | None,
    ) -> SurrogateResult:
        from tenex.te.histogram import _from_legacy_te_result
        from tenex.transferentropy import TransferEntropyEngine

        est = self._estimator
        sel = self._selector
        assert isinstance(est, GaussianTE) and isinstance(sel, SurrogateTest)
        sel._check_n_surrogates("gaussian")

        raw = expr._anndata if expr._anndata is not None else expr.values
        if isinstance(raw, torch.Tensor):
            raw = raw.detach().cpu().numpy()

        engine = TransferEntropyEngine(
            data=raw,
            variable_names=expr.variable_names,
            sources=expr.sources,
            accelerator="metal" if metal else resolved.type,
            devices=resolved.device_ids if resolved.is_cuda else None,
            backend="native",
            layout=expr.layout,
            total_counts=expr.total_counts,
            total_counts_over_given_genes=expr.total_counts_over_given_genes,
        )
        engine._apple_group = group
        outputs = ["edges"]
        if keep_scores or return_intermediates or (resolved.is_cpu and keep_statistics):
            outputs.append("te")
        if keep_statistics:
            outputs.append("statistics")

        te_opts = est._compute_options()
        te_opts.pop("density", None)
        te_opts.pop("outputs", None)
        if expr.segments is not None and te_opts["segments"] is None:
            te_opts["segments"] = expr.segments
        if expr.segment_ids is not None and te_opts["segment_ids"] is None:
            te_opts["segment_ids"] = expr.segment_ids

        gauss_shuffle = sel._resolved_shuffle("gaussian")
        gauss_n_surr = sel._resolved_n_surrogates_for_gaussian()
        net = engine.infer_network(
            "surrogate_test",
            density="gaussian",
            devices=resolved.device_ids if resolved.is_cuda else None,
            outputs=tuple(outputs),
            verbose=None,
            fdr=float(sel.alpha),
            n_surrogates=gauss_n_surr,
            seed=int(sel.seed),
            shuffle_method=gauss_shuffle,
            p_method=sel._resolved_p_method("gaussian"),
            n_strata=sel._resolved_n_strata("gaussian"),
            min_distinct=int(sel.min_distinct),
            shift_targets=sel.shift_targets,
            dpi_trim=bool(sel.dpi_trim),
            dpi_trim_threshold=float(sel.dpi_trim_threshold),
            **te_opts,
        )
        dev = resolved.primary
        grn = net.grn.to(dev)
        pre_trim_grn = None if net.pre_trim_grn is None else net.pre_trim_grn.to(dev)
        te_sm = None if net.te_result is None else _from_legacy_te_result(net.te_result, target_device=dev)

        def _stat(dev_val, host_val):
            if not keep_statistics:
                return None
            val = dev_val if dev_val is not None else host_val
            if val is None:
                return None
            t = torch.as_tensor(val)
            return t.to(dev) if dev.type == "cuda" and not t.is_cuda else t

        n_used = net.n_surrogates_used if net.n_surrogates_used is not None else gauss_n_surr
        obs_te = None
        if keep_statistics:
            if te_sm is not None:
                obs_te = te_sm.matrix
            else:
                obs_te = _stat(net.observed_te_device, net.observed_te)

        result = SurrogateResult(
            method="surrogate_test",
            grn=grn,
            pre_trim_grn=pre_trim_grn,
            scores=te_sm if keep_scores else None,
            observed_te=obs_te,
            mean_surrogate_te=_stat(net.mean_surrogate_te_device, net.mean_surrogate_te),
            std_surrogate_te=_stat(net.std_surrogate_te_device, net.std_surrogate_te),
            effective_te=_stat(net.effective_te_device, net.effective_te),
            p_values=_stat(net.p_values_device, net.p_values),
            n_surrogates=int(n_used),
            shuffle=str(net.shuffle_method or gauss_shuffle),
            p_method=str(net.p_method or sel._resolved_p_method("gaussian")),
            alpha=float(sel.alpha),
            path="native",
            plan=dict(net.plan),
            timings=dict(net.timings),
            backend="native",
        )
        return self._apply_post_transforms(
            result,
            dev,
            return_intermediates=return_intermediates,
            initial_intermediates=({"te": te_sm, "surrogate_test": grn} if return_intermediates and te_sm is not None else None),
        )

    def _run_multi_lag_surrogate(
        self,
        expr: ExpressionData,
        resolved,
        *,
        keep_scores: bool,
        keep_statistics: bool,
        return_intermediates: bool,
        profile: bool,
        verbose: bool | None,
        metal: bool = False,
    ) -> SurrogateResult:
        from tenex.inference import check_sources
        from tenex.inference.fdr import _trim

        est = self._estimator
        sel = self._selector
        assert isinstance(est, HistogramTE) and isinstance(sel, SurrogateTest) and sel.taus is not None

        taus = sel.taus
        # every lag runs the single-lag test without trimming; the combined edges are trimmed once below
        single_sel = replace(sel, taus=None, dpi_trim=False)
        per_tau: list[SurrogateResult] = []
        for tau in taus:
            sub_pipe = Pipeline((replace(est, tau=tau), single_sel))
            vprint(f"[TENEX] multi_lag: computing tau={tau}")
            per_tau.append(
                sub_pipe(
                    expr,
                    device="metal" if metal else resolved,
                    keep_statistics=True,
                    keep_scores=True,
                    profile=profile,
                    verbose=verbose,
                )
            )

        dev = resolved.primary
        K = len(taus)
        alpha = float(sel.alpha)
        obs_stack = np.stack([r.observed_te.detach().cpu().numpy() for r in per_tau], axis=0)
        eff_stack = np.stack([r.effective_te.detach().cpu().numpy() for r in per_tau], axis=0)
        mean_stack = np.stack([r.mean_surrogate_te.detach().cpu().numpy() for r in per_tau], axis=0)
        std_stack = np.stack([r.std_surrogate_te.detach().cpu().numpy() for r in per_tau], axis=0)
        pval_stack = np.stack([r.p_values.detach().cpu().numpy() for r in per_tau], axis=0)

        # the tested pairs: the rows of the sources (every row without sources), without the diagonal
        n_vars = obs_stack.shape[1]
        src_idx = check_sources(expr.variable_names, expr.sources)
        tested = ~np.eye(n_vars, dtype=bool)
        if src_idx is not None:
            source_rows = np.zeros(n_vars, dtype=bool)
            source_rows[src_idx] = True
            tested &= source_rows[:, None]

        combine = sel.lag_combine
        if combine == "max":
            sel_idx = np.argmax(eff_stack, axis=0, keepdims=True)
            effective_te = np.take_along_axis(eff_stack, sel_idx, axis=0)[0]
        elif combine == "adaptive_select":
            sel_idx = np.argmin(pval_stack, axis=0, keepdims=True)
            effective_te = np.take_along_axis(eff_stack, sel_idx, axis=0)[0]
        else:
            eps = 1e-12
            passed = (pval_stack < alpha) & tested[None]
            weights = np.where(passed, -np.log(pval_stack + eps), 0.0).astype(np.float32)
            if not np.any(weights > 0):
                raise ValueError(
                    f"weighted_sum: no tested pair has p < alpha ({alpha}) at any lag in taus={taus}; "
                    "raise n_surrogates or alpha, add lags, or use lag_combine='max'"
                )
            effective_te = np.sum(eff_stack * weights, axis=0)
            sel_idx = np.argmin(pval_stack, axis=0, keepdims=True)

        observed_te = np.take_along_axis(obs_stack, sel_idx, axis=0)[0]
        mean_surr = np.take_along_axis(mean_stack, sel_idx, axis=0)[0]
        std_surr = np.take_along_axis(std_stack, sel_idx, axis=0)[0]

        p_values = np.minimum(1.0, pval_stack.min(axis=0) * K).astype(np.float32)
        p_values[~tested] = 1.0

        # Benjamini-Hochberg over the tested pairs only
        pvals_t = torch.from_numpy(np.ascontiguousarray(p_values[tested])).to(dev)
        fdr_adj = bh_fdr_gpu(pvals_t, alpha).cpu().numpy()
        sig_full = np.zeros((n_vars, n_vars), dtype=bool)
        sig_full[tested] = fdr_adj < alpha
        sig_full &= effective_te > 0

        pairs = np.argwhere(sig_full).astype(np.int64)
        te_vals = np.ascontiguousarray(effective_te[pairs[:, 0], pairs[:, 1]], dtype=np.float32)
        grn = make_grn(expr.variable_names, pairs, te_vals)
        if dev.type == "cuda":
            grn = grn.to(dev)
        pre_trim_grn = None
        if sel.dpi_trim:
            pre_trim_grn = grn
            if len(grn) > 0:
                grn = _trim(
                    np.empty((n_vars, 0), dtype=np.float32),
                    expr.variable_names,
                    pairs,
                    te_vals,
                    dev,
                    512,
                    float(sel.dpi_trim_threshold),
                ).to(dev)

        def _maybe(a):
            return torch.as_tensor(a.astype(np.float32), device=dev) if keep_statistics else None

        combined_scores = None
        if keep_scores or return_intermediates:
            # the observed TE of every pair at its selected lag; it carries no bins (no single lag), so the
            # surrogate test and TRACE do not take it
            first = per_tau[0].scores
            combined_scores = ScoreMatrix(
                torch.as_tensor(np.ascontiguousarray(observed_te, dtype=np.float32), device=dev),
                expr.variable_names,
                sources=expr.sources,
                estimator="histogram",
                transforms=("lag_combine",),
                tau=int(taus[0]),
                backend=first.backend if first is not None else "native",
            )
        result = SurrogateResult(
            method="surrogate_test",
            grn=grn,
            pre_trim_grn=pre_trim_grn,
            scores=combined_scores if keep_scores else None,
            observed_te=_maybe(observed_te),
            mean_surrogate_te=_maybe(mean_surr),
            std_surrogate_te=_maybe(std_surr),
            effective_te=_maybe(effective_te),
            p_values=_maybe(p_values),
            n_surrogates=int(per_tau[0].n_surrogates),
            shuffle=str(per_tau[0].shuffle),
            block_length=sel.block_length,
            p_method=per_tau[0].p_method,
            alpha=alpha,
            plan={"mode": "multi_lag", "taus": list(taus), "lag_combine": combine, "device": str(dev)},
        )
        initial = None
        if return_intermediates:
            initial = {f"te_tau{int(t)}": r.scores for t, r in zip(taus, per_tau)}
            initial["te"] = combined_scores
            initial["surrogate_test"] = grn
        return self._apply_post_transforms(
            result, dev, return_intermediates=return_intermediates, initial_intermediates=initial, metal=metal
        )

    def _apply_post_transforms(
        self,
        result: NetworkResult,
        dev: torch.device,
        *,
        return_intermediates: bool,
        initial_intermediates: dict[str, ScoreMatrix | GRN] | None = None,
        metal: bool = False,
    ):
        inter = dict(initial_intermediates) if (return_intermediates and initial_intermediates) else (
            {} if return_intermediates else None
        )
        cur = result
        for tr in self._post_transforms:
            on_metal = metal and isinstance(tr, NetworkDeconvolution) and tr.solve == "library"
            cur = tr(cur, device="metal" if on_metal else dev)
            if inter is not None:
                key = f"edge_{tr.name}" if tr.name in inter else tr.name
                inter[key] = cur.grn
        if inter is not None:
            cur.intermediates = inter
        return cur

    def __call__(
        self,
        data,
        *,
        variable_names=None,
        sources=None,
        trajectory=None,
        lineage: int | str | None = None,
        device: DeviceSpec = "auto",
        keep_scores: bool = False,
        keep_statistics: bool = False,
        return_intermediates: bool = False,
        profile: bool = False,
        storage: str = "inmem",
        storage_dir=None,
        max_host_memory: int | str | None = None,
        verbose: bool | None = None,
    ) -> ScoreMatrix | NetworkResult:
        """Run on expression data or a ScoreMatrix.

        The default is in-memory storage (``storage="inmem"``).
        With ``storage="mmap"``, GaussianTE writes scores to private files in
        ``storage_dir`` (a folder on disk; by default the system temporary
        folder, or the TENEX cache folder when that is held in memory) and
        FDR(use_p_values=True) uses external sorting and host DPI. The working
        blocks take the available host memory, at most ``max_host_memory``
        bytes when it is given. CUDA runs return GRNs on the GPU and any
        retained score tensors on the host.
        """
        from tenex._storage import storage_options
        if not self._steps:
            raise ValueError("Cannot run an empty Pipeline; add at least one estimator, transform, or selector")

        with storage_options(storage, storage_dir, max_host_memory) as workspace, verbose_mode(verbose):
            if workspace is not None and (
                trajectory is not None or self._pre_transforms or self._post_transforms
                or (self._estimator is not None and not isinstance(self._estimator, GaussianTE))
                or (self._selector is not None and
                    (not isinstance(self._selector, FDR) or not self._selector.use_p_values))
            ):
                raise ValueError("storage='mmap' supports GaussianTE and FDR(use_p_values=True) "
                                 "without transforms or trajectory")
            group = self._apple_group(device, trajectory is not None)
            if group and isinstance(data, ScoreMatrix):
                raise ValueError("Apple device groups require raw data")
            metal = self._metal_pipeline(device, trajectory is not None)
            # 1. Trajectory -> GRN end-to-end GPU route
            if trajectory is not None:
                from tenex.trajectory import trajectory_grn

                return trajectory_grn(
                    data,
                    trajectory,
                    lineage=lineage,
                    pipeline=self,
                    variable_names=variable_names,
                    sources=sources,
                    device=device,
                    keep_scores=keep_scores,
                    keep_statistics=keep_statistics,
                    profile=profile,
                    verbose=verbose,
                )

            # 2. Starting from an already-computed ScoreMatrix
            if isinstance(data, ScoreMatrix):
                if self._estimator is not None:
                    raise ValueError(
                        "This Pipeline starts with a TEEstimator, so it expects expression data, not a ScoreMatrix"
                    )
                resolved = resolve_device(
                    device,
                    input_device=data.device,
                    allow_multi=isinstance(self._selector, (SurrogateTest, TRACE)),
                    allow_cpu=True,
                    allow_cuda=True,
                    prefer_input_device=True,
                    context="Pipeline",
                )
                dev = resolved.primary
                inter: dict[str, ScoreMatrix | GRN] | None = {"input": data} if return_intermediates else None
                cur_scores = data
                for tr in self._pre_transforms:
                    cur_scores = tr(cur_scores, device=dev)
                    if inter is not None:
                        inter[tr.name] = cur_scores
                if self._selector is None:
                    return cur_scores
                if isinstance(self._selector, FDR):
                    res = self._selector(
                        cur_scores, sources=sources, device=dev, keep_scores=keep_scores, verbose=verbose
                    )
                elif isinstance(self._selector, SurrogateTest):
                    res = self._selector(
                        cur_scores,
                        sources=sources,
                        device=resolved,
                        keep_scores=keep_scores,
                        return_statistics=keep_statistics,
                        verbose=verbose,
                    )
                elif isinstance(self._selector, TRACE):
                    res = self._selector(cur_scores, device=resolved, keep_scores=keep_scores, verbose=verbose)
                else:
                    raise ValueError(f"Selector {self._selector.name!r} requires raw expression data")
                if inter is not None:
                    inter[self._selector.name] = res.grn
                return self._apply_post_transforms(
                    res, dev, return_intermediates=return_intermediates, initial_intermediates=inter
                )

            # 3. Starting from raw expression data / AnnData / ExpressionData
            if self._estimator is None and not isinstance(self._selector, POINT):
                raise ValueError(
                    "A Pipeline starting with expression data must begin with a TEEstimator or POINT"
                )

            expr = normalize_input(data, variable_names=variable_names, sources=sources)
            input_dev = detect_input_device(expr.values)
            allow_cpu = apple_silicon() or not isinstance(self._selector, POINT)
            resolved = resolve_device(
                "cpu" if metal or group else device,
                input_device=input_dev,
                allow_multi=True,
                allow_cpu=allow_cpu,
                allow_cuda=True,
                context="Pipeline",
            )

            # 3a. POINT (standalone or paired with HistogramTE / GaussianTE)
            if isinstance(self._selector, POINT):
                density_override, te_override = _point_estimator_options(self._estimator, self._selector)
                res = self._selector._run_on_data(
                    expr,
                    device=group or (device if automatic_device(device) and resolved.type == "cpu" else resolved),
                    density_override=density_override,
                    te_options_override=te_override,
                    verbose=verbose,
                )
                return self._apply_post_transforms(
                    res,
                    resolved.primary,
                    return_intermediates=return_intermediates,
                    initial_intermediates={"point": res.grn} if return_intermediates else None,
                )

            # 3b. Multi-lag Histogram SurrogateTest
            if (
                isinstance(self._estimator, HistogramTE)
                and isinstance(self._selector, SurrogateTest)
                and self._selector.taus is not None
            ):
                return self._run_multi_lag_surrogate(
                    expr,
                    resolved,
                    metal=metal,
                    keep_scores=keep_scores,
                    keep_statistics=keep_statistics,
                    return_intermediates=return_intermediates,
                    profile=profile,
                    verbose=verbose,
                )

            # 3c. Single-call native histogram SurrogateTest
            if self._can_use_native_surrogate(resolved, expr):
                return self._run_native_histogram_surrogate(
                    expr,
                    resolved,
                    keep_scores=keep_scores,
                    keep_statistics=keep_statistics,
                    return_intermediates=return_intermediates,
                )

            # 3e. Native Gaussian SurrogateTest
            if isinstance(self._estimator, GaussianTE) and isinstance(self._selector, SurrogateTest):
                if not resolved.is_cuda and not apple_silicon():
                    raise ValueError("Gaussian SurrogateTest requires CUDA or Apple Silicon")
                return self._run_gaussian_surrogate(
                    expr,
                    resolved, group=group, metal=metal,
                    keep_scores=keep_scores,
                    keep_statistics=keep_statistics,
                    return_intermediates=return_intermediates,
                    verbose=verbose,
                )

            # 3f. Staged device-resident execution (zero unnecessary host copies!)
            before = contextlib.nullcontext()
            if isinstance(self._selector, FDR) and self._selector.use_p_values:
                # the checks of the selection from p-values before the estimator runs: its arguments here, its host
                # plan (beside the host outputs that the estimator keeps while the selection runs) after the runtime
                # of a Gaussian estimator is initialized (gaussian_te.before_work), so that the plan reads the memory
                # that the runtime keeps for the process as taken
                selector = self._selector
                selector._check_before_scores(self._estimator, self._pre_transforms)

                def plan(resident, kernels=0, estimator=self._estimator):
                    # (beside the host outputs, the kernels that the estimator may still load after this check:
                    # gaussian_te.before_work)
                    if workspace is not None:
                        n = expr.n_vars
                        s = n if expr.sources is None else len(np.atleast_1d(expr.sources))
                        # Upper bound on the score files kept through selection and any
                        # float64 TE conversion for the selector.
                        retained = (_itemsize(estimator.output_dtype, "float32") + 8
                                    + ("partial_correlation" in estimator.outputs) *
                                    _itemsize(estimator.output_dtype, "float64"))
                        if _itemsize(estimator.output_dtype, "float32") == 8:
                            retained += 4
                        workspace.check_fdr(n, s, selector.top_k, selector.dpi_trim, retained * s * n,
                                            held=int(kernels))
                        return
                    held = _held_host_outputs(estimator, expr, resolved, resident) + int(kernels)
                    selector._check_plan_before_scores(expr.n_vars, expr.sources, held)

                if isinstance(self._estimator, GaussianTE):
                    from tenex import gaussian_te
                    before = gaussian_te.before_work(plan)
                else:
                    plan(False)
            # Preserve an unpinned Apple request until histogram states are known.
            target = group or ("metal" if metal else resolved)
            if (isinstance(self._estimator, HistogramTE) and resolved.is_cpu
                    and automatic_device(device) and apple_silicon()):
                target = "auto"
            with before:
                scores = self._estimator(expr, device=target, profile=profile, verbose=verbose)
            inter = {"te": scores} if return_intermediates else None
            dev = scores.device if workspace is None else resolved.primary
            cur_scores = scores
            for tr in self._pre_transforms:
                on_metal = metal and ((isinstance(tr, CLR) and tr.statistics == "fixed") or
                                      (isinstance(tr, NetworkDeconvolution) and tr.solve == "library"))
                cur_scores = tr(cur_scores, device="metal" if on_metal else dev)
                if inter is not None:
                    inter[tr.name] = cur_scores
            if self._selector is None:
                return cur_scores

            if isinstance(self._selector, FDR):
                res = self._selector(cur_scores, device=dev, keep_scores=keep_scores, verbose=verbose)
            elif isinstance(self._selector, SurrogateTest):
                res = self._selector(
                    cur_scores,
                    device="metal" if metal else resolved,
                    keep_scores=keep_scores,
                    return_statistics=keep_statistics,
                    verbose=verbose,
                )
            elif isinstance(self._selector, TRACE):
                res = self._selector(cur_scores, device=resolved, keep_scores=keep_scores, verbose=verbose)
            else:
                raise ValueError(f"Unsupported selector {self._selector.name!r}")

            if inter is not None:
                inter[self._selector.name] = res.grn
            return self._apply_post_transforms(
                res, dev, return_intermediates=return_intermediates, initial_intermediates=inter, metal=metal
            )

    run = __call__


def _itemsize(dtype, default: str) -> int:
    """Bytes of one value of an output dtype given as a NumPy or PyTorch dtype or a name (``default`` for None)."""
    if dtype is None:
        dtype = default
    if isinstance(dtype, torch.dtype):
        return torch.empty((), dtype=dtype).element_size()
    return int(np.dtype(dtype).itemsize)


def _held_host_outputs(estimator, expr, resolved, resident: bool = False) -> int:
    """The host bytes of the outputs that ``estimator`` keeps in its ScoreMatrix after a call on ``expr``: the (n, n)
    arrays (also with sources: the ScoreMatrix of a CPU run makes them from the rows of the sources, and the rows of a
    GPU run are at most these) of the TE (output_dtype, float32 by default), the partial correlation (output_dtype,
    float64 by default) and the float64 p-values that it returns, for a Gaussian TE on the CPU or on a GPU whose
    outputs go to the host (``resident`` False); 0 when the outputs stay on the device, where the selection plans the
    copies of its rows."""
    if isinstance(estimator, MultivariateGaussianTE) and resolved.is_cpu:
        n = int(expr.n_vars)
        k = n if expr.sources is None else len(np.atleast_1d(expr.sources))
        return k * n * (2 * _itemsize(estimator.output_dtype, "float32") + 8 * estimator.p_values
                        + 4 * estimator.deconvolve) + 256 * n
    if not isinstance(estimator, GaussianTE) or (resolved.is_cuda and resident):
        return 0
    n = int(expr.n_vars)
    cells = n * n
    # (and the vectors of one value for each variable that the ScoreMatrix keeps with them: the names, the source
    # indices and their copies, 100 to 160 bytes for each variable measured above the arrays, counted at 256)
    outputs = tuple(estimator.outputs)
    held = cells * _itemsize(estimator.output_dtype, "float32")
    if "partial_correlation" in outputs:
        held += cells * _itemsize(estimator.output_dtype, "float64")
    if "p_values" in outputs:
        held += cells * 8
    return int(held + 256 * n)


_HISTOGRAM_POINT_UNUSED = ("bin_max_fix", "kernel", "binarization_backend")
_GAUSSIAN_POINT_UNUSED = (
    "history",
    "history_step",
    "source_lags",
    "gemm_path",
    "gemm_precision",
    "target_tile",
    "sparse",
    "outputs",
    "output_dtype",
)
_POINT_HISTOGRAM_FIELDS = ("binning", "kp", "num_bins", "binarization", "binarization_kwargs")
_POINT_SEGMENT_FIELDS = ("segments", "segment_ids")
_POINT_GAUSSIAN_FIELDS = (*_POINT_SEGMENT_FIELDS, "segment_standardize")


def _resolved_field(value):
    """A field value in the form that compares by meaning: a float dtype given as a name, a NumPy, PyTorch or CuPy
    dtype or a scalar type becomes its canonical name (tenex._dtype.resolve_dtype), a list or tuple a tuple of resolved
    items, and any other value stays as given."""
    from tenex._dtype import _canonical

    if isinstance(value, (list, tuple)):
        return tuple(_resolved_field(item) for item in value)
    if isinstance(value, (str, torch.dtype, np.dtype)) or value is float or (
        isinstance(value, type) and issubclass(value, np.generic)
    ):
        name = _canonical(value, "float")
        if name is not None:
            return name
    return value


def _changed_fields(obj, names) -> list[str]:
    """The fields among ``names`` whose value differs from the default of the dataclass of ``obj``, compared after
    resolution (_resolved_field): ``np.float64``, ``torch.float64`` and ``"float64"`` are the same value."""
    from dataclasses import fields

    defaults = {f.name: f.default for f in fields(obj)}
    changed = []
    for name in names:
        value, default = _resolved_field(getattr(obj, name)), _resolved_field(defaults[name])
        if value is None or default is None:
            same = value is default
        elif isinstance(value, (str, tuple)) or isinstance(default, (str, tuple)):
            same = type(value) is type(default) and value == default
        else:
            same = bool(np.all(value == default))
        if not same:
            changed.append(name)
    return changed


def _point_estimator_options(est, point: POINT):
    """(density, TE options) that POINT takes from the estimator before it in a Pipeline (None, None without one).
    An option of the estimator that POINT does not use, a POINT option that the estimator sets (the lag, the
    discretization or the segments) given with another value, and a density that differs from the estimator raise
    ValueError: no setting is dropped."""
    if est is None:
        return None, None
    if isinstance(est, HistogramTE):
        if point.density != "histogram":
            raise ValueError(f"POINT(density={point.density!r}) cannot follow HistogramTE; use GaussianTE or drop it")
        unused = [name for name in _HISTOGRAM_POINT_UNUSED if getattr(est, name) is not None]
        if est.coarsening:
            # POINT runs on the native bins before coarsening: coarsening=False states that, True asks for more
            unused.append("coarsening")
        if est.backend == "torch":
            unused.append("backend")
        if est.binning_backend != "auto":
            unused.append("binning_backend")
        if unused:
            raise ValueError(
                f"Pipeline([HistogramTE, POINT]): POINT runs on the native bins before coarsening and does not use "
                f"HistogramTE settings {unused}; leave them at their defaults"
            )
        segment_fields = _changed_fields(point, _POINT_SEGMENT_FIELDS)
        if segment_fields:
            raise ValueError(
                f"Pipeline([HistogramTE, POINT]): POINT settings {segment_fields} do not apply after HistogramTE; "
                "give the series starts with the input, tnx.ExpressionData(values, segments=...), or a list of "
                "series"
            )
        own = _changed_fields(point, _POINT_HISTOGRAM_FIELDS + ("segment_standardize",))
        if own:
            raise ValueError(
                f"Pipeline([HistogramTE, POINT]): POINT settings {own} are taken from the estimator; set the "
                "discretization on HistogramTE"
            )
        if point.tau is not None and int(point.tau) != int(est.tau):
            raise ValueError(f"POINT(tau={point.tau}) conflicts with HistogramTE(tau={est.tau}); give the lag once")
        options: dict[str, Any] = dict(tau=est.tau, binning_method=est.binning, kp=est.kp)
        if est.num_bins is not None:
            options["num_bins"] = est.num_bins
        if est.binarization is not None:
            options["binarization"] = est.binarization
        if est.binarization_kwargs is not None and "q" in est.binarization_kwargs:
            options["quantile"] = est.binarization_kwargs["q"]
        return "histogram", options
    if isinstance(est, GaussianTE):
        unused = _changed_fields(est, _GAUSSIAN_POINT_UNUSED)
        if unused:
            raise ValueError(
                f"Pipeline([GaussianTE, POINT]): Gaussian POINT scores one lag of each source and target and does "
                f"not use GaussianTE settings {unused}; leave them at their defaults"
            )
        own = _changed_fields(point, _POINT_HISTOGRAM_FIELDS + _POINT_GAUSSIAN_FIELDS)
        if own:
            raise ValueError(
                f"Pipeline([GaussianTE, POINT]): POINT settings {own} are taken from the estimator; set the "
                "segments on GaussianTE or on the input"
            )
        if point.tau is not None and int(point.tau) != int(est.tau):
            raise ValueError(f"POINT(tau={point.tau}) conflicts with GaussianTE(tau={est.tau}); give the lag once")
        options = dict(tau=est.tau, segment_standardize=est.segment_standardize)
        if est.segments is not None:
            options["segments"] = est.segments
        if est.segment_ids is not None:
            options["segment_ids"] = est.segment_ids
        if est.conditions is not None:
            if point.conditions is not None:
                raise ValueError(
                    "Pipeline([GaussianTE, POINT]): conditions are given on both GaussianTE and POINT; give them once"
                )
            options["conditions"] = est.conditions
        return "gaussian", options
    raise ValueError(f"POINT cannot follow {type(est).__name__}")

"""Infer a GRN along a trajectory on CUDA or Apple Silicon.

CUDA runs a fused pipeline on one GPU. Apple Silicon orders cells on the
CPU and dispatches the ordered matrix through the selected TE pipeline.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace

import numpy as np
import torch

from tenex._device import DeviceSpec, apple_group, apple_silicon, metal_requested, detect_input_device, resolve_device
from tenex._log import verbose_mode
from tenex.inference.grn import GRN
from tenex.inference.results import TrajectoryResult
from tenex.inference.selectors import FDR, SurrogateTest
from tenex.io import ExpressionData
from tenex.native import _run_device
from tenex.pseudotime._api import PseudotimeResult, _is_anndata, _to_device, as_tensor, run
from tenex.te.histogram import HistogramTE
from tenex.te.result import ScoreMatrix


def _expression_tensor(expression, target: torch.device):
    """Return ``(gene-by-cell CUDA tensor, variable_names or None, sources or None)`` without unnecessary copies."""
    if isinstance(expression, ExpressionData):
        if expression._anndata is not None:
            mat, names, _ = _expression_tensor(expression._anndata, target)
            return mat, expression.variable_names if expression.variable_names is not None else names, expression.sources
        tensor = as_tensor(expression.values, device=target, name="expression")
        if tensor.ndim != 2:
            raise ValueError("expression must be a two-dimensional matrix")
        if expression.layout == "samples_first":
            tensor = tensor.T
        return tensor, expression.variable_names, expression.sources

    if _is_anndata(expression):
        values = expression.X
        if values is None:
            raise ValueError("adata.X is empty")
        if hasattr(values, "tocsr") and hasattr(values, "nnz"):
            raise TypeError("trajectory_grn needs a dense expression matrix; adata.X is sparse")
        cells_by_genes = as_tensor(values, device=target, name="adata.X")
        if cells_by_genes.ndim != 2:
            raise ValueError("adata.X must be two-dimensional")
        return cells_by_genes.T, np.asarray(expression.var_names), None

    tensor = as_tensor(expression, device=target, name="expression")
    if tensor.ndim != 2:
        raise ValueError("expression must be a two-dimensional gene-by-cell matrix")
    return tensor, None, None


def _trajectory_result(
    trajectory, expression, target: torch.device, explicit: bool, n_cells: int
) -> PseudotimeResult:
    if isinstance(trajectory, PseudotimeResult):
        result = trajectory
        if result.device != target:
            if not explicit:
                raise ValueError(
                    f"the trajectory is on {result.device} and the expression on {target}; "
                    "pass device=... to move CPU inputs to the target GPU"
                )
            weights = None if result.weights is None else _to_device(result.weights, target, "weights")
            result = replace(
                result,
                pseudotime=_to_device(result.pseudotime, target, "pseudotime"),
                weights=weights,
                device=target,
            )
    else:
        if isinstance(trajectory, str):
            method, settings = trajectory, {}
        elif isinstance(trajectory, tuple) and len(trajectory) == 2 and isinstance(trajectory[0], str):
            method, settings = trajectory[0], dict(trajectory[1])
        elif isinstance(trajectory, Mapping):
            settings = dict(trajectory)
            if "method" not in settings:
                raise ValueError("a trajectory mapping needs a 'method' entry")
            method = settings.pop("method")
        else:
            raise TypeError(
                "trajectory must be a PseudotimeResult, a method name, a (method, options) "
                "pair, or a mapping with 'method'"
            )
        if "device" in settings:
            raise ValueError("the trajectory runs on the device of trajectory_grn; drop 'device'")
        data = settings.pop("data", None)
        if data is None:
            if not _is_anndata(expression):
                raise ValueError(
                    "the pseudotime method needs its input: give 'data' with the method "
                    "settings, or pass an AnnData expression"
                )
            data = expression
        result = run(method, data, device=target, **settings)
    if result.n_cells != n_cells:
        raise ValueError(f"the trajectory has {result.n_cells} cells and the expression {n_cells}")
    return result


def _host_options(*, binning="FSBW-L", binning_method=None, binarization=None, num_bins=None,
                  quantile=0.5, kp=0.5, tau=1, coarsening=None, bin_max_fix=None,
                  alpha=None, fdr=0.01, dpi=None, dpi_trim=None, trim_threshold=0.0,
                  dpi_trim_threshold=None, n_surrogates=0, seed=42, n_strata=10,
                  min_distinct=10, mirror=None):
    est = HistogramTE(binning=binning_method or binning, binarization=binarization, num_bins=num_bins,
                      binarization_kwargs={"q": quantile} if binarization else None,
                      kp=kp, tau=tau, coarsening=coarsening, bin_max_fix=bin_max_fix)
    trim = dpi if dpi_trim is None else dpi_trim
    common = dict(alpha=fdr if alpha is None else alpha, dpi_trim=n_surrogates == 0 if trim is None else trim,
                  dpi_trim_threshold=trim_threshold if dpi_trim_threshold is None else dpi_trim_threshold)
    if not n_surrogates:
        return est, FDR(**common)
    return est, SurrogateTest(n_surrogates=n_surrogates, seed=seed, n_strata=n_strata, min_distinct=min_distinct,
                              shuffle="auto" if mirror is None else "mirror" if mirror else "circular", **common)


def trajectory_grn(
    expression,
    trajectory,
    *,
    lineage: int | str | None = None,
    pipeline=None,
    variable_names=None,
    sources=None,
    device: DeviceSpec = "auto",
    keep_scores: bool = False,
    keep_statistics: bool = False,
    profile: bool = False,
    verbose: bool | None = None,
    **options,
) -> TrajectoryResult:
    """Infer a GRN along a trajectory on CUDA or Apple Silicon.

    Parameters
    ----------
    expression : array-like, torch.Tensor, CuPy, ExpressionData, or AnnData
        Gene-by-cell expression (or AnnData ``cells x genes`` read via a
        zero-copy transposed view).
    trajectory : PseudotimeResult, str, tuple, or mapping
        A :class:`~tenex.pseudotime.PseudotimeResult`, or a method spec passed
        to :func:`tenex.pseudotime.run` on the selected CUDA GPU or the Apple CPU.
    lineage : int or str, optional
        Lineage index or name (required when ``trajectory`` has multiple lineages).
        The cells of the lineage are ordered as :meth:`PseudotimeResult.order` orders
        them: a cell with a NaN pseudotime raises ``ValueError`` before any computation,
        and cells with an infinite pseudotime (cells that the root does not reach) come
        last with a ``UserWarning``, as in :func:`tenex.load_scrna`.
    pipeline : Pipeline, optional
        Optional :class:`~tenex.Pipeline` configuring :class:`~tenex.te.HistogramTE`,
        :class:`~tenex.inference.FDR` / :class:`~tenex.inference.SurrogateTest`, and
        optional post-selection edge transforms (e.g. :class:`~tenex.transforms.NetworkDeconvolution`).
        Histogram TE has no analytic p-values, so FDR requires ``use_p_values=False``.
    variable_names : array-like, optional
        Gene names (default: ``var_names`` of AnnData, or ``["v0", ...]``).
    sources : array-like, optional
        Optional source genes, given as items of ``variable_names`` (names
        of the same type; integer positions are not accepted for string
        names).
    device : DeviceSpec
        Use automatic selection, a single CUDA GPU, or on Apple Silicon
        ``"cpu"``, ``"metal"`` or a supported binary TE device group.
    keep_scores : bool
        If ``True``, retain the device-resident :class:`~tenex.te.ScoreMatrix`
        in ``result.scores``.
    keep_statistics : bool
        If ``True`` (for surrogate tests), retain device-resident surrogate
        statistics tensors.
    **options
        Direct native pipeline options when ``pipeline`` is omitted
        (``binning``, ``tau``, ``alpha``, ``dpi_trim``, ``n_surrogates``, ...).
    """
    from tenex.pipeline import Pipeline
    from tenex.transferentropy import _device_bins, _release_cached_device_memory

    if isinstance(pipeline, Pipeline) and isinstance(pipeline.selector, FDR) and pipeline.selector.use_p_values:
        raise ValueError(
            "trajectory_grn uses HistogramTE, which has no analytic p-values for FDR(use_p_values=True). "
            "Use FDR(use_p_values=False) or SurrogateTest."
        )

    raw_val = expression.values if isinstance(expression, ExpressionData) else expression
    input_dev = detect_input_device(raw_val)
    explicit = device is not None and not (isinstance(device, str) and device.strip().lower() == "auto")
    group = apple_group(device)
    metal = metal_requested(device)
    resolved = resolve_device(
        "cpu" if group or metal else device,
        input_device=input_dev,
        allow_multi=False,
        allow_cpu=apple_silicon(),
        allow_cuda=True,
        context="trajectory_grn",
    )
    target = resolved.primary

    with verbose_mode(verbose):
        matrix, inferred_names, inferred_sources = _expression_tensor(expression, target)
        if variable_names is None:
            variable_names = inferred_names
        if variable_names is None:
            variable_names = np.array([f"v{i}" for i in range(int(matrix.shape[0]))])
        else:
            variable_names = np.asarray(variable_names)
        if sources is None:
            sources = inferred_sources

        pt_result = _trajectory_result(trajectory, expression, target, explicit, int(matrix.shape[1]))
        index = pt_result.lineage_index(lineage)
        if resolved.is_cpu:
            order = pt_result.order(lineage)
            if order.numel() < 2:
                raise ValueError("trajectory_grn requires at least two selected cells")
            if pipeline is not None:
                if not isinstance(pipeline, Pipeline) or options:
                    raise TypeError("pass a Pipeline and set trajectory options on its stages")
                if pipeline.pre_transforms or not isinstance(pipeline.estimator, (HistogramTE, type(None))):
                    raise ValueError("trajectory_grn requires HistogramTE without pre-selection transforms")
                est = pipeline.estimator or HistogramTE()
                sel = pipeline.selector or FDR()
                if not isinstance(sel, (FDR, SurrogateTest)):
                    raise ValueError("trajectory_grn supports FDR or SurrogateTest")
                post = pipeline.post_transforms
            else:
                est, sel = _host_options(**options)
                post = ()
            if not group and not metal and explicit and est.backend == "auto":
                est = replace(est, backend="torch")
            ordered = matrix.index_select(1, order).contiguous()
            run = (est | sel)(ordered, variable_names=variable_names, sources=sources, device=device,
                              keep_scores=keep_scores or keep_statistics, keep_statistics=keep_statistics,
                              profile=profile, verbose=verbose)
            stats = {key: getattr(run, key, None) if keep_statistics else None for key in
                     ("mean_surrogate_te", "std_surrogate_te", "effective_te", "p_values")}
            res = TrajectoryResult(method=run.method, grn=run.grn, pre_trim_grn=run.pre_trim_grn,
                scores=run.scores if keep_scores else None, trajectory=pt_result,
                lineage=None if index is None else pt_result.lineages[index], cell_order=order,
                observed_te=run.scores.matrix if keep_statistics else None, **stats,
                plan=dict(run.plan, mode="staged_trajectory", device=list(group) if group else "metal" if metal else "cpu"),
                timings=run.timings, backend=run.backend)
            for tr in post:
                res = tr(res, device=target)
            return res
        pseudotime, selector_vec = pt_result._selector(lineage)

        # Resolve native options from Pipeline or direct kwargs
        post_transforms = ()
        method_name = "fdr"
        native_kwargs: dict = {}
        surrogate_check = None

        if pipeline is not None:
            if not isinstance(pipeline, Pipeline):
                raise TypeError(f"pipeline must be a Pipeline instance; got {type(pipeline).__name__}")
            if options:
                raise TypeError(f"pass options on the Pipeline rather than trajectory_grn kwargs: {sorted(options)}")
            if pipeline.pre_transforms:
                raise ValueError("trajectory_grn does not support pre-selection score transforms in the fused device call")
            est = pipeline.estimator
            if est is not None and not isinstance(est, HistogramTE):
                raise ValueError(f"trajectory_grn supports HistogramTE; got {est.name!r}")
            if isinstance(est, HistogramTE):
                if not est._supports_native_cuda_input():
                    raise ValueError("trajectory_grn requires native-compatible HistogramTE settings")
                native_kwargs.update(
                    binning_method=est.binning,
                    binarization=est.binarization,
                    num_bins=est.num_bins,
                    quantile=float((est.binarization_kwargs or {}).get("q", 0.5)),
                    kp=est.kp,
                    tau=int(est.tau),
                    coarsening=True if est.coarsening is None else bool(est.coarsening),
                    bin_max_fix=est.bin_max_fix,
                )
            sel = pipeline.selector
            if isinstance(sel, FDR):
                if sel.top_k != 0:
                    raise ValueError("trajectory_grn native path uses alpha (FDR); top_k > 0 is not supported here")
                method_name = "fdr"
                native_kwargs.update(
                    fdr=float(sel.alpha),
                    dpi=bool(sel.dpi_trim),
                    trim_threshold=float(sel.dpi_trim_threshold),
                    n_surrogates=0,
                )
            elif isinstance(sel, SurrogateTest):
                if sel.shuffle not in ("auto", "mirror", "circular") or sel.p_method not in ("auto", "pooled") or sel.taus is not None:
                    raise ValueError(
                        "trajectory_grn native surrogate test requires shuffle in ('auto', 'mirror', 'circular') and pooled null"
                    )
                from tenex.inference.surrogate_testing import _resolve_surrogates
                from tenex.native import _bin_columns

                sel._check_n_surrogates("histogram")

                n_sel_cells = int(pseudotime.numel()) if selector_vec is None else int((selector_vec > 0).sum().item())
                n_cols = _bin_columns(
                    n_sel_cells,
                    native_kwargs.get("binning_method", "FSBW-L"),
                    -1 if native_kwargs.get("binarization") is None else 0,
                )
                auto_shuffle = sel.shuffle == "auto"
                eff_shuffle = "mirror" if auto_shuffle else sel.shuffle
                n_surr = max(3, int(_resolve_surrogates(sel.n_surrogates, n_cols, eff_shuffle, None)))
                # the count of the shift with the most offsets before the run (the default rule chooses after
                # binning), the count of the shift it takes after it
                sel._check_surrogates_used(sel._surrogates_used(n_cols, None if auto_shuffle else eff_shuffle), n_cols)
                surrogate_check = (sel, n_cols, None if auto_shuffle else eff_shuffle)
                method_name = "surrogate_test"
                native_kwargs.update(
                    fdr=float(sel.alpha),
                    dpi=bool(sel.dpi_trim),
                    trim_threshold=float(sel.dpi_trim_threshold),
                    n_surrogates=n_surr,
                    seed=int(sel.seed),
                    n_strata=sel._resolved_n_strata("histogram"),
                    min_distinct=int(sel.min_distinct),
                    mirror=None if auto_shuffle else (eff_shuffle == "mirror"),
                )
            elif sel is not None:
                raise ValueError(f"trajectory_grn supports FDR or SurrogateTest; got {sel.name!r}")
            post_transforms = pipeline.post_transforms
        else:
            native_kwargs = dict(options)
            if "binning" in native_kwargs:
                native_kwargs["binning_method"] = native_kwargs.pop("binning")
            if "alpha" in native_kwargs:
                native_kwargs["fdr"] = native_kwargs.pop("alpha")
            if "dpi_trim" in native_kwargs:
                native_kwargs["dpi"] = native_kwargs.pop("dpi_trim")
            if "dpi_trim_threshold" in native_kwargs:
                native_kwargs["trim_threshold"] = native_kwargs.pop("dpi_trim_threshold")
            if native_kwargs.get("n_surrogates", 0) > 0:
                method_name = "surrogate_test"

        need_te = bool(keep_scores or keep_statistics)
        _release_cached_device_memory(resolved.index)
        native, cell_order = _run_device(
            matrix,
            pseudotime,
            selector_vec,
            variable_names,
            sources,
            device=resolved.index,
            return_te=need_te,
            return_bins=keep_scores,
            infer_network=True,
            device_outputs=True,
            **native_kwargs,
        )

        if surrogate_check is not None:
            from tenex.inference.surrogate_testing import _surrogates_used

            sel, n_cols, shuffle = surrogate_check
            if shuffle is None:
                shuffle = "mirror" if native.timings.get("pooled_mirror", 1.0) == 1.0 else "circular"
            sel._check_surrogates_used(_surrogates_used(int(native_kwargs["n_surrogates"]), n_cols, shuffle), n_cols)

        src = np.asarray(native.edge_sources, dtype=np.int64)
        tgt = np.asarray(native.edge_targets, dtype=np.int64)
        pairs = torch.as_tensor(np.stack((src, tgt), axis=1), dtype=torch.int64, device=target)
        edge_scores = torch.as_tensor(np.asarray(native.edge_scores, dtype=np.float32), device=target)
        grn = GRN._from_pairs(variable_names, pairs, edge_scores)

        te_sm = None
        if keep_scores:
            bins = native.bin_arrs
            if isinstance(bins, torch.Tensor):
                bins = _device_bins(bins, int(native.bin_max))
            te_sm = ScoreMatrix(
                native.matrix,
                variable_names,
                sources=sources,
                estimator="histogram",
                tau=int(native_kwargs.get("tau", 1)),
                backend="native",
                bins=bins,
                n_per_var=native.n_per_var,
                bin_max=int(native.bin_max),
                bin_max_alg=int(native.bin_max_alg),
                timings=dict(native.timings) if profile else None,
            )

        res = TrajectoryResult(
            method=method_name,
            grn=grn,
            scores=te_sm,
            trajectory=pt_result,
            lineage=None if index is None else pt_result.lineages[index],
            cell_order=cell_order,
            observed_te=native.matrix if keep_statistics else None,
            mean_surrogate_te=native.mean_surrogate_te if keep_statistics else None,
            std_surrogate_te=native.std_surrogate_te if keep_statistics else None,
            effective_te=native.effective_te if keep_statistics else None,
            p_values=native.p_values if keep_statistics else None,
            plan={"mode": "native_trajectory", "device": str(target)},
            timings=dict(native.timings),
            backend="native",
        )
        for tr in post_transforms:
            res = tr(res, device=target)
        return res

"""Private benchmark helpers for repeated in-memory workflows on Apple Silicon."""
from __future__ import annotations

from dataclasses import dataclass, replace
from statistics import median
from time import perf_counter

import torch

from tenex.inference.results import NetworkResult
from tenex.inference.selectors import FDR
from tenex.io import normalize_input
from tenex.pipeline import Pipeline
from tenex.te.gaussian import GaussianTE
from tenex.te.histogram import HistogramTE
from tenex.te.multivariate_histogram import MultivariateHistogramTE
from tenex.transforms.clr import CLR
from tenex.transforms.deconvolution import NetworkDeconvolution


def _workload(expr):
    if expr.device.type != "cpu":
        raise ValueError("Apple calibration needs host input")
    return (expr.shape, expr.layout, None if expr.sources is None else len(expr.sources))


@dataclass(frozen=True)
class _BenchmarkPlan:
    """A measured choice for one input shape. Calling it does no further tuning."""
    pipeline: Pipeline
    device: str | tuple[str, ...]
    route: str
    workload: tuple
    measurements: tuple[tuple[str, tuple[float, ...]], ...]
    exact: bool
    threadgroups: tuple = ()

    def explain(self):
        return dict(self.pipeline.explain(device=self.device), route=self.route, exact=self.exact,
                    workload=self.workload, threadgroups=self.threadgroups, seconds=dict(self.measurements),
                    median_seconds={k: median(v) for k, v in self.measurements})

    def __call__(self, data, *, variable_names=None, sources=None, keep_scores=False,
                 return_intermediates=False, profile=False, verbose=None):
        expr = normalize_input(data, variable_names=variable_names, sources=sources)
        if _workload(expr) != self.workload:
            raise ValueError("Input shape, layout or source count changed. Repeat calibration on the new input.")
        from tenex.kernels.metal import metal_groups
        with metal_groups(dict(self.threadgroups)):
            return self.pipeline(expr, device=self.device, keep_scores=keep_scores,
                                 return_intermediates=return_intermediates, profile=profile, verbose=verbose)


def _routes(pipe, expr, exact, coreml):
    est = pipe.estimator
    if not isinstance(est, (HistogramTE, GaussianTE, MultivariateHistogramTE)):
        raise ValueError("Apple calibration requires histogram, Gaussian or multivariate histogram TE")
    if pipe.selector is not None and not isinstance(pipe.selector, FDR):
        raise ValueError("Apple calibration supports deterministic FDR or score-only workflows")
    if any(not isinstance(step, (CLR, NetworkDeconvolution))
           or (isinstance(step, NetworkDeconvolution) and step.solve == "library")
           for step in (*pipe.pre_transforms, *pipe.post_transforms)):
        raise ValueError("Use CLR or NetworkDeconvolution with solve='auto' or 'fixed' for Apple calibration")
    if coreml and (not isinstance(est, HistogramTE) or est.binarization is None or expr.sources is not None):
        raise ValueError("Core ML calibration requires HistogramTE with explicit binarization and all sources")
    if not exact and not isinstance(est, HistogramTE):
        raise ValueError("Only histogram TE has a fast floating-point mode")
    if isinstance(est, HistogramTE):
        if est.kernel is not None or est.backend == "native" or est.coarsening is True:
            raise ValueError("Apple calibration requires unpinned histogram kernels and no coarsening")
        # Keep exactly the same host bins for every candidate.
        est = replace(est, coarsening=False, backend="torch")
        pipe = Pipeline((est, *pipe.steps[1:]))
    routes = {"cpu": (pipe, "cpu")}
    metal = pipe
    if isinstance(est, HistogramTE) and exact:
        metal = Pipeline((replace(est, kernel="Metal-Exact"), *pipe.steps[1:]))
    routes["metal"] = (metal, "metal")
    if (isinstance(est, HistogramTE) and est.binarization is not None
            and expr.sources is None and expr.segments is None and expr.segment_ids is None
            and not isinstance(expr.values, (list, tuple)) and len(expr.shape) == 2
            and 3 <= expr.n_vars <= 46340 and expr.n_vars * expr.n_samples <= 2**31 - 1):
        from tenex.kernels.cpu_kernel import _load_module
        from tenex._cpu_math import cpu_math
        if cpu_math() == "fixed" and hasattr(_load_module(), "apple_grouped_scores"):
            routes["cpu+metal"] = (pipe, ("cpu", "metal"))
            if coreml:
                routes["cpu+coreml"] = (pipe, ("cpu", "coreml"))
                routes["metal+coreml"] = (pipe, ("metal", "coreml"))
                routes["cpu+metal+coreml"] = (pipe, ("cpu", "metal", "coreml"))
    if coreml:
        binary = replace(est, kernel="CoreML-Binary")
        routes["coreml"] = (Pipeline((binary, *pipe.steps[1:])), "cpu")
    return routes


def _check(a, b, name, exact):
    if a is None and b is None:
        return
    if a is None or b is None or a.shape != b.shape or a.dtype != b.dtype:
        raise RuntimeError(f"Apple calibration disagrees with CPU on {name} shape or dtype")
    for x, y in zip(a.split(256), b.split(256)):
        if exact:
            matches = torch.equal(x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8))
        else:
            matches = torch.allclose(x, y, rtol=1e-5, atol=8e-7)
        if not matches:
            raise RuntimeError(f"Apple calibration disagrees with CPU on {name}")


def _verify(reference, result, exact):
    if isinstance(reference, NetworkResult):
        for name in ("pre_trim_grn", "raw_grn", "grn"):
            left, right = getattr(reference, name), getattr(result, name)
            if left is None and right is None:
                continue
            if left is None or right is None:
                raise RuntimeError(f"Apple calibration disagrees with CPU on {name}")
            _check(left.pairs, right.pairs, name + " edges", True)
            _check(left.edge_scores, right.edge_scores, name + " scores", exact)
        reference, result = reference.scores, result.scores
    for field in ("matrix", "bins", "partial_correlation", "p_values", "clr"):
        _check(getattr(reference, field), getattr(result, field), field, exact or field == "bins")


def _calibrate(pipe, data, *, variable_names=None, sources=None, exact=True, coreml=False, repeats=3):
    """Check outputs once, then time the complete workflow in rotating order."""
    from tenex.kernels.backends import backends
    if type(repeats) is not int or repeats < 1:
        raise ValueError("repeats must be a positive integer")
    if type(exact) is not bool or type(coreml) is not bool:
        raise TypeError("exact and coreml must be booleans")
    expr = normalize_input(data, variable_names=variable_names, sources=sources)
    workload = _workload(expr)
    routes = _routes(pipe, expr, exact, coreml)
    backends.get("metal").capabilities(())
    from tenex.kernels.metal import metal_groups
    groups = {}
    reference = None
    for key, (candidate, device) in routes.items():
        with metal_groups(groups, calibrate=key == "metal" and not exact):
            result = candidate(expr, device=device, keep_scores=True)
        if key == "cpu":
            reference = result
        else:
            _verify(reference, result, exact or key != "metal")
        del result
    del reference
    times = {name: [] for name in routes}
    order = list(routes)
    for _ in range(repeats):
        for name in order:
            candidate, device = routes[name]
            start = perf_counter()
            with metal_groups(groups):
                result = candidate(expr, device=device)
            times[name].append(perf_counter() - start)
            del result
        order = order[1:] + order[:1]
    winner = min(times, key=lambda name: median(times[name]))
    return _BenchmarkPlan(*routes[winner], winner, workload,
                     tuple((k, tuple(v)) for k, v in times.items()), exact, tuple(groups.items()))


def _benchmark_network(data, *, mode="histogram", route="cpu", tau=1, alpha=0.01, variable_names=None):
    """One native call from dense ordered rows through FDR and DPI on Apple Silicon.

    Pass one float32 series per variable. Modes are histogram (FSBW-L),
    binary (detection), and gaussian (one history lag, analytic p-values).
    Routes are cpu and metal, plus metal_exact for histogram/binary and
    coreml, cpu_coreml, hybrid or triple for binary. No automatic conversion between estimators.
    """
    from pathlib import Path
    import numpy as np
    from tenex.inference.grn import GRN
    from tenex.kernels.cpu_kernel import _load_module
    from tenex.te.result import ScoreMatrix

    expr = normalize_input(data, variable_names=variable_names)
    if (expr.device.type != "cpu" or expr.is_sparse or expr.sources is not None or
            expr.segments is not None or expr.segment_ids is not None or
            isinstance(expr.values, (list, tuple)) or len(expr.shape) != 2):
        raise ValueError("apple_network requires one dense CPU series with all variables as sources")
    values = torch.as_tensor(expr.values)
    if expr.layout == "samples_first":
        values = values.T
    if values.dtype != torch.float32:
        raise TypeError("apple_network expects float32 input")
    if type(tau) is not int or isinstance(alpha, bool):
        raise ValueError("expected integer tau and numeric alpha")
    names = expr.variable_names
    if names is None:
        names = np.arange(len(values)).astype(str)
    if len(names) != len(values):
        raise ValueError("variable_names must match the variable count")
    module = _load_module()
    if not hasattr(module, "apple_network"):
        raise RuntimeError("apple_network requires an Apple Silicon wheel with the native bridge")
    if mode == "gaussian":
        from tenex.gaussian_te import _module
        _module(False)  # Register the native Gaussian operator.
    matrix, a, b, maximum, pre, weights, kept, trimmed = module.apple_network(
        values, mode, route, tau, alpha, str(Path(__file__).resolve().parent))
    fields = (dict(partial_correlation=a, p_values=b, history=1, source_lags=(0,))
              if mode == "gaussian" else dict(bins=a, n_per_var=b, bin_max=maximum))
    scores = ScoreMatrix(matrix, names, tau=tau, backend="native", kernel=route,
                         estimator="gaussian" if mode == "gaussian" else "histogram",
                         n_samples=values.shape[1]-tau, **fields)
    return NetworkResult(method="fdr", scores=scores, backend="native",
                         grn=GRN._from_pairs(names, kept, trimmed),
                         pre_trim_grn=GRN._from_pairs(names, pre, weights),
                         plan=dict(mode=mode, route=route, alpha=alpha, dpi_trim=True))

"""Explicit calibration for repeated, in-memory workflows on Apple Silicon."""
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
class ApplePlan:
    """A measured choice for one input shape. Calling it does no further tuning."""
    pipeline: Pipeline
    device: str
    route: str
    workload: tuple
    measurements: tuple[tuple[str, tuple[float, ...]], ...]
    exact: bool

    def explain(self):
        return dict(self.pipeline.explain(device=self.device), route=self.route, exact=self.exact,
                    workload=self.workload, seconds=dict(self.measurements),
                    median_seconds={k: median(v) for k, v in self.measurements})

    def __call__(self, data, *, variable_names=None, sources=None, keep_scores=False,
                 return_intermediates=False, profile=False, verbose=None):
        expr = normalize_input(data, variable_names=variable_names, sources=sources)
        if _workload(expr) != self.workload:
            raise ValueError("Input shape, layout or source count changed. Run tune_apple again.")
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


def tune_apple(pipe, data, *, variable_names=None, sources=None, exact=True, coreml=False, repeats=3):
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
    reference = None
    for key, (candidate, device) in routes.items():
        result = candidate(expr, device=device, keep_scores=True)
        if key == "cpu":
            reference = result
        else:
            _verify(reference, result, exact or key == "coreml")
        del result
    del reference
    times = {name: [] for name in routes}
    order = list(routes)
    for _ in range(repeats):
        for name in order:
            candidate, device = routes[name]
            start = perf_counter()
            result = candidate(expr, device=device)
            times[name].append(perf_counter() - start)
            del result
        order = order[1:] + order[:1]
    winner = min(times, key=lambda name: median(times[name]))
    return ApplePlan(*routes[winner], winner, workload,
                     tuple((k, tuple(v)) for k, v in times.items()), exact)

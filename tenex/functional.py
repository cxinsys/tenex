"""Concise functional shortcuts mirroring the modular OOP API."""

from __future__ import annotations

from typing import Any, Literal

from tenex._device import DeviceSpec
from tenex.inference.results import NetworkResult
from tenex.inference.selectors import FDR, POINT, Selector, SurrogateTest, TRACE
from tenex.pipeline import Pipeline
from tenex.te._base import TEEstimator
from tenex.te.gaussian import GaussianTE
from tenex.te.histogram import HistogramTE
from tenex.te.multivariate import MultivariateGaussianTE
from tenex.te.multivariate_histogram import MultivariateHistogramTE
from tenex.te.result import ScoreMatrix
from tenex.transforms._base import Transform
from tenex.transforms.clr import CLR
from tenex.transforms.deconvolution import NetworkDeconvolution

_ESTIMATORS = {
    "histogram": HistogramTE,
    "gaussian": GaussianTE,
    "multivariate": MultivariateGaussianTE,
    "multivariate_gaussian": MultivariateGaussianTE,
    "multivariate_histogram": MultivariateHistogramTE,
}

_SELECTORS = {
    "fdr": FDR,
    "surrogate_test": SurrogateTest,
    "surrogate": SurrogateTest,
    "trace": TRACE,
    "point": POINT,
}

_TRANSFORMS = {
    "nd": NetworkDeconvolution,
    "deconvolution": NetworkDeconvolution,
    "clr": CLR,
}


def _resolve_transform(item) -> Transform:
    if isinstance(item, Transform):
        return item
    if isinstance(item, str):
        key = item.strip().lower()
        if key not in _TRANSFORMS:
            raise ValueError(f"Unknown transform {item!r}; choose from {sorted(_TRANSFORMS)}")
        return _TRANSFORMS[key]()
    raise TypeError(f"Transform must be a Transform instance or name; got {type(item).__name__}")


def transfer_entropy(
    data,
    *,
    method: Literal["histogram", "gaussian", "multivariate", "multivariate_gaussian", "multivariate_histogram"] | TEEstimator = "histogram",
    variable_names=None,
    sources=None,
    device: DeviceSpec = "auto",
    profile: bool = False,
    verbose: bool | None = None,
    **kwargs,
) -> ScoreMatrix:
    """Functional shortcut for computing a Transfer Entropy :class:`~tenex.te.ScoreMatrix`.

    Parameters
    ----------
    data : ExpressionData, AnnData, array-like, torch.Tensor, CuPy, or scipy.sparse
        Input expression or multivariate time-series data.
    method : str or TEEstimator
        Choose ``"histogram"`` (default), ``"gaussian"``, ``"multivariate_histogram"``
        or ``"multivariate_gaussian"`` (alias ``"multivariate"``).
    variable_names, sources : optional
        Variable labels and optional source subset.
    device : DeviceSpec
        Target device (``"auto"``, ``"cpu"``, ``"cuda"``, ``"cuda:i"``, ``[0, 1]``, ``"cuda:all"``).
        See the device guide for estimator-specific Metal support.
    **kwargs
        Estimator keyword arguments forwarded to :class:`~tenex.te.HistogramTE`,
        :class:`~tenex.te.GaussianTE`, :class:`~tenex.te.MultivariateHistogramTE`
        or :class:`~tenex.te.MultivariateGaussianTE`.
    """
    if isinstance(method, TEEstimator):
        if kwargs:
            raise TypeError(f"Unexpected kwargs when passing an estimator instance: {sorted(kwargs)}")
        estimator = method
    elif isinstance(method, str):
        key = method.strip().lower()
        if key not in _ESTIMATORS:
            raise ValueError(f"Unknown method {method!r}; choose from {', '.join(_ESTIMATORS)}")
        estimator = _ESTIMATORS[key](**kwargs)
    else:
        raise TypeError(f"method must be a string or TEEstimator; got {type(method).__name__}")

    return estimator(
        data,
        variable_names=variable_names,
        sources=sources,
        device=device,
        profile=profile,
        verbose=verbose,
    )


def _point_density(selector, estimator, estimator_kwargs, selector_kwargs):
    """The POINT selector of infer_network when it runs by itself (a POINT selector and an estimator named by a
    string without estimator_kwargs): POINT with the Gaussian density when the estimator name or POINT asks for
    it. Any other selector is returned as given."""
    if not isinstance(estimator, str) or estimator_kwargs:
        return selector
    if isinstance(selector, str) and selector.strip().lower() == "point":
        if selector_kwargs is not None and not isinstance(selector_kwargs, dict):
            raise TypeError(f"selector_kwargs must be a dict or None; got {type(selector_kwargs).__name__}")
        selector = POINT(**(selector_kwargs or {}))
    elif not isinstance(selector, POINT):
        return selector
    elif selector_kwargs:
        raise TypeError("selector_kwargs cannot be passed with a selector instance")
    key = estimator.strip().lower()
    if key not in ("histogram", "gaussian"):
        raise ValueError(f"estimator must be 'histogram' or 'gaussian'; got {estimator!r}")
    if key == "gaussian" and selector.density != "gaussian":
        from dataclasses import replace

        selector = replace(selector, density="gaussian")
    return selector


def infer_network(
    data,
    *,
    estimator: Literal["histogram", "gaussian"] | TEEstimator | None = "histogram",
    selector: Literal["fdr", "surrogate_test", "trace", "point"] | Selector = "fdr",
    transforms: tuple[Transform | str, ...] = (),
    edge_transforms: tuple[Transform | str, ...] = (),
    variable_names=None,
    sources=None,
    trajectory=None,
    lineage: int | str | None = None,
    device: DeviceSpec = "auto",
    keep_scores: bool = False,
    keep_statistics: bool = False,
    return_intermediates: bool = False,
    profile: bool = False,
    verbose: bool | None = None,
    estimator_kwargs: dict[str, Any] | None = None,
    selector_kwargs: dict[str, Any] | None = None,
) -> NetworkResult:
    """Functional shortcut for end-to-end GRN inference via :class:`~tenex.Pipeline`.

    With ``selector="point"`` (or a :class:`~tenex.inference.POINT` instance) and the estimator given by name
    without ``estimator_kwargs``, POINT runs on the data by itself with its own ``tau`` and discretization:
    ``estimator="gaussian"`` or ``POINT(density="gaussian")`` selects the Gaussian density. An estimator instance
    or ``estimator_kwargs`` builds ``Pipeline([estimator, POINT])``, where POINT takes the lag and the
    discretization of the estimator.
    """
    selector = _point_density(selector, estimator, estimator_kwargs, selector_kwargs)
    if isinstance(selector, POINT) and isinstance(estimator, str) and not estimator_kwargs:
        estimator = None
        selector_kwargs = None
    steps: list[Any] = []
    if not isinstance(data, ScoreMatrix) and estimator is not None:
        if isinstance(estimator, TEEstimator):
            if estimator_kwargs:
                raise TypeError("estimator_kwargs cannot be passed with an estimator instance")
            steps.append(estimator)
        elif isinstance(estimator, str):
            key = estimator.strip().lower()
            if key not in ("histogram", "gaussian"):
                raise ValueError(f"estimator must be 'histogram' or 'gaussian'; got {estimator!r}")
            steps.append(_ESTIMATORS[key](**(estimator_kwargs or {})))
        else:
            raise TypeError(f"estimator must be a string, TEEstimator, or None; got {type(estimator).__name__}")

    for tr in transforms:
        steps.append(_resolve_transform(tr))

    if isinstance(selector, Selector):
        if selector_kwargs:
            raise TypeError("selector_kwargs cannot be passed with a selector instance")
        steps.append(selector)
    elif isinstance(selector, str):
        key = selector.strip().lower()
        if key not in _SELECTORS:
            raise ValueError(f"Unknown selector {selector!r}; choose from 'fdr', 'surrogate_test', 'trace', 'point'")
        steps.append(_SELECTORS[key](**(selector_kwargs or {})))
    else:
        raise TypeError(f"selector must be a string or Selector; got {type(selector).__name__}")

    for tr in edge_transforms:
        steps.append(_resolve_transform(tr))

    pipe = Pipeline(steps)
    return pipe(
        data,
        variable_names=variable_names,
        sources=sources,
        trajectory=trajectory,
        lineage=lineage,
        device=device,
        keep_scores=keep_scores,
        keep_statistics=keep_statistics,
        return_intermediates=return_intermediates,
        profile=profile,
        verbose=verbose,
    )

"""TENEX — GPU-accelerated Transfer Entropy & GRN inference framework.

Submodules
----------
- :mod:`tenex.io` — data containers and loaders (:class:`ExpressionData`, :func:`~tenex.io.load_scrna`, :func:`~tenex.io.log_total_counts`, :func:`~tenex.io.binarize`)
- :mod:`tenex.te` — Transfer Entropy estimators (:class:`HistogramTE`, :class:`GaussianTE`, :class:`MultivariateGaussianTE`, :class:`MultivariateHistogramTE`, :class:`ScoreMatrix`)
- :mod:`tenex.transforms` — score & edge transforms (:class:`NetworkDeconvolution`, :class:`CLR`)
- :mod:`tenex.inference` — link selectors & results (:class:`FDR`, :class:`SurrogateTest`, :class:`TRACE`, :class:`POINT`, :class:`GRN`, :class:`NetworkResult`)
- :mod:`tenex.pseudotime` — native trajectory/pseudotime inference (DPT, PAGA, Slingshot, Monocle 3)
- :mod:`tenex.kernels` — TE compute kernel registry and extensibility (:class:`~tenex.kernels.TEKernel`)
"""

import os as _os

from tenex import inference, io, kernels, pseudotime, te, transforms
from tenex._cpu_threads import _initialize_cpu_threads, set_cpu_threads
from tenex._device import SmallDataCUDAWarning
from tenex._log import is_verbose, set_verbose, verbose_mode
from tenex.functional import infer_network, transfer_entropy
from tenex.inference import (
    FDR,
    GRN,
    NetworkResult,
    POINT,
    POINTResult,
    SurrogateResult,
    SurrogateTest,
    TRACE,
    TRACEResult,
    TrajectoryResult,
)
from tenex.io import ExpressionData, load_scrna, log_total_counts
from tenex.pipeline import Pipeline
from tenex.te import (
    GaussianTE,
    HistogramTE,
    MultivariateGaussianTE,
    MultivariateHistogramTE,
    ScoreMatrix,
)
from tenex.trajectory import trajectory_grn
from tenex.transforms import CLR, NetworkDeconvolution

_initialize_cpu_threads()
del _initialize_cpu_threads

# Ensure children of os.fork() run host pseudotime loops on the package host pool.
if hasattr(_os, "register_at_fork"):
    from tenex.pseudotime import _ext as _pseudotime_ext

    _os.register_at_fork(after_in_child=_pseudotime_ext.mark_forked_child)
    del _pseudotime_ext
del _os

__version__ = "0.2.1rc3"

__all__ = [
    # Submodules
    "io",
    "te",
    "transforms",
    "inference",
    "pseudotime",
    "kernels",
    # Data & containers
    "ExpressionData",
    "ScoreMatrix",
    "GRN",
    "NetworkResult",
    "SurrogateResult",
    "TRACEResult",
    "POINTResult",
    "TrajectoryResult",
    # Composable modules
    "HistogramTE",
    "GaussianTE",
    "MultivariateGaussianTE",
    "MultivariateHistogramTE",
    "NetworkDeconvolution",
    "CLR",
    "FDR",
    "SurrogateTest",
    "TRACE",
    "POINT",
    "Pipeline",
    # Functional shortcuts & I/O
    "load_scrna",
    "log_total_counts",
    "transfer_entropy",
    "infer_network",
    "trajectory_grn",
    # Diagnostics & runtime control
    "SmallDataCUDAWarning",
    "set_cpu_threads",
    "set_verbose",
    "is_verbose",
    "verbose_mode",
    "__version__",
]

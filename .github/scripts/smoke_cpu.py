"""Run with python -I to exercise installed native modules without the source tree."""

from importlib import import_module
from importlib.metadata import version
from importlib.util import find_spec

import numpy as np
import torch

import tenex
from tenex.kernels._loader import check_build
from tenex.pseudotime._ext import ext


def main():
    print("TENEX", tenex.__version__, tenex.__file__, "PyTorch", torch.__version__)
    assert version("tnx") == tenex.__version__
    assert torch.version.cuda is None
    for name in ("te_cpu", "gaussian_te_cpu", "histogram_te_cpu",
                 "network_deconvolution_cpu", "pseudotime_cpu"):
        module = "tenex._ext." + name
        spec = find_spec(module)
        assert spec and spec.origin, f"Missing {module}"
        check_build(name, spec.origin)
        import_module(module)
    assert not ext("cpu").with_cuda()

    x = np.random.default_rng(42).normal(size=(6, 96)).astype(np.float32)
    for estimator in (tenex.HistogramTE(), tenex.GaussianTE()):
        result = estimator(x, device="cpu")
        scores = result.matrix
        assert scores.shape == (len(x), len(x))
        assert torch.isfinite(scores).all() and torch.any(scores > 0)
        assert torch.all(scores.diagonal() == 0)
        print(result.kernel, "OK")


if __name__ == "__main__":
    main()

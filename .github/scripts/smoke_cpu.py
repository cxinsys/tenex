"""Run with python -I to exercise installed native modules without the source tree."""

import os
from importlib import import_module
from importlib.metadata import version
from importlib.util import find_spec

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

    if os.environ.get("TENEX_METAL") == "1":
        from tenex.kernels import get_kernel

        assert callable(import_module("tenex._ext.te_cpu").te_matrix_metal)
        for name in ("MTL-HTE", "MTL-HTE-B2", "MTL-HTE-EX", "MTL-HTE-MPS"):
            assert get_kernel(name).name == name
        print("Metal entry point and kernel names OK")
    print("Native imports and build tags OK")


if __name__ == "__main__":
    main()

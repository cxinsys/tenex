"""Single-cluster CPU PC1 beyond the reproduced unblocked SVD domain."""

import numpy as np
import pytest
import torch

from tenex.pseudotime import slingshot


@pytest.mark.parametrize("shape", [(151, 129), (129, 151)])
def test_wide_cpu_pc1_has_finite_repeatable_outputs(shape):
    x = np.random.default_rng(174).normal(size=shape)
    options = dict(start_cluster="only", end_cluster="only", device="cpu",
                   approx_points=40, max_iterations=1, return_result=True)
    labels = np.repeat("only", len(x))
    first = slingshot(x, labels, **options)
    second = slingshot(x, labels, **options)
    assert torch.isfinite(first.pseudotime).all()
    assert torch.equal(first.pseudotime, second.pseudotime)
    assert torch.equal(first.curves[0].s, second.curves[0].s)

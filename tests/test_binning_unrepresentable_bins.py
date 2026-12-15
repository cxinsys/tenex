"""Raw bins that the float32 binning cannot represent raise ValueError on every route.

A raw bin is floor((x - origin) / width) in float32. Near the float32 limits the shifted boundary (the minimum less kp
standard deviations) or the difference x - origin overflows to infinity, and a very large kp (or a very small one for
FSBW) gives quotients beyond 2^24, which float32 no longer resolves to one unit, and beyond the int32 range. Such bins
would put distinct values into one bin, so every route raises the same ValueError for a gene of more than one value
whose floored quotients at its minimum and maximum are not finite or exceed 2^24 in magnitude. A gene of one value
keeps one bin. Under a bin limit every quotient above the largest raw bin takes that bin on every route.
Representable inputs keep their bins."""
import warnings

import numpy as np
import pytest
import torch

import tenex as tnx
from tenex.fasttenet_discretizer import discretize as reference_discretize

MESSAGE = r"the {} bins of the gene in row {}( of the binned rows)? are not representable.*change kp"


def _extreme():
    """Gene 0 spans most of the float32 range, gene 1 holds the same values in another order, gene 2 is ordinary."""
    row = np.linspace(-1.6e38, 1.6e38, 200, dtype=np.float32)
    rng = np.random.default_rng(0)
    return np.stack([row, rng.permutation(row), np.linspace(0, 1, 200, dtype=np.float32)])


def _scaled(x):
    """The extreme genes times 1e-30 (the same partition in exact arithmetic, no overflow)."""
    scaled = (x.astype(np.float64) * 1e-30).astype(np.float32)
    scaled[2] = x[2]
    return scaled


def _routes():
    routes = [("cpu", "native", {}), ("cpu", "torch", {})]
    if torch.cuda.is_available():
        routes += [("cuda", "native", {}), ("cuda", "torch", {"binning_backend": "numpy"}),
                   ("cuda", "torch", {"binning_backend": "cuda"}), ("cuda-tensor", "native", {})]
    return routes


def _compute(x, accelerator, backend, **options):
    """HistogramTE on the CPU or the first GPU. A NumPy input on a GPU runs the engine route of ``backend``; a CUDA
    tensor input (``accelerator="cuda-tensor"``) runs the native route that reads the input in device memory."""
    names = np.array([f"g{i}" for i in range(x.shape[0])])
    device = "cpu" if accelerator == "cpu" else "cuda:0"
    data = torch.as_tensor(x, device=device) if accelerator == "cuda-tensor" else x
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return tnx.HistogramTE(backend=backend, **options)(data, variable_names=names, device=device)


def _dense(result):
    return result.bins.detach().cpu().numpy()[..., 0].astype(np.int64)


def test_reference_reproduction_and_refusal():
    """The scaled genes have four FSBW-L bins with kp = 2; the extreme genes overflow (their shifted boundary is
    -infinity) and are refused instead of getting one bin."""
    x = _extreme()
    bins, _ = reference_discretize(_scaled(x), "fsbw-l", kp=2.0)
    assert [len(np.unique(bins[g])) for g in range(3)] == [4, 4, 4]
    with pytest.raises(ValueError, match=MESSAGE.format("FSBW-L", 0)):
        reference_discretize(x, "fsbw-l", kp=2.0)
    with pytest.raises(ValueError, match=MESSAGE.format("FSBW-L", 0)):
        reference_discretize(x, "fsbw-l", kp=1.0)          # a finite boundary, overflowing differences x - origin
    # a very large kp: quotients beyond 2^24 (and beyond the int32 range) for every gene
    for kp in (3e7, 3e9):
        with pytest.raises(ValueError, match=MESSAGE.format("FSBW-L", 0)):
            reference_discretize(_scaled(x), "fsbw-l", kp=kp)


@pytest.mark.parametrize("method,kp", [("fsbw", 1e-30), ("fsbw-r", 3e9), ("fsbw-b", 3e9), ("fsbw-t", 3e9),
                                       ("fsbw-b", 2.0), ("fsbw-t", 2.0), ("fsbw-r", 6.0)])
def test_reference_refuses_every_shifted_method(method, kp):
    x = _extreme() if kp in (2.0, 6.0) else _scaled(_extreme())
    with pytest.raises(ValueError, match=MESSAGE.format(method.upper(), 0)):
        reference_discretize(x, method, kp=kp)


def test_gene_of_one_value_keeps_one_bin_for_any_kp():
    x = np.full((2, 50), 7.0, dtype=np.float32)
    x[1] = 3e38
    for method in ("fsbw-l", "fsbw-r", "fsbw-b", "fsbw-t"):
        for kp in (0.5, 3e9, 1e38):
            bins, _ = reference_discretize(x, method, kp=kp)
            assert all(len(np.unique(bins[g])) == 1 for g in range(2)), (method, kp)


@pytest.mark.parametrize("kp", [2.0, 1.0, 3e9])
def test_every_route_refuses_the_extreme_genes(kp):
    x = _extreme() if kp != 3e9 else _scaled(_extreme())
    for accelerator, backend, options in _routes():
        with pytest.raises(ValueError, match=MESSAGE.format("FSBW-L", 0)):
            _compute(x, accelerator, backend, kp=kp, **options)


@pytest.mark.parametrize("method,kp", [("FSBW", 1e-30), ("FSBW-R", 3e9), ("FSBW-B", 3e9), ("FSBW-T", 2.0)])
def test_every_route_refuses_the_shifted_methods(method, kp):
    x = _extreme() if kp == 2.0 else _scaled(_extreme())
    routes = [("cpu", "torch", {})] + ([("cuda", "native", {}), ("cuda", "torch", {}), ("cuda-tensor", "native", {})]
                                        if torch.cuda.is_available() else [])
    for accelerator, backend, options in routes:
        with pytest.raises(ValueError, match=MESSAGE.format(method, 0)):
            _compute(x, accelerator, backend, binning=method, kp=kp, **options)


@pytest.mark.parametrize("kp", [0.0, 0.5, 1.0, 1e6])
def test_representable_inputs_keep_their_bins_on_every_route(kp):
    """Ordinary genes, the scaled extreme genes and a gene near the float32 limits whose bins are representable: the
    bins of every route are the dense ranks of the NumPy raw bins (unchanged formula)."""
    rng = np.random.default_rng(3)
    x = rng.negative_binomial(2, 0.3, size=(6, 300)).astype(np.float32)
    x[1] = rng.normal(size=300).astype(np.float32) * 1e-3 + 7.0
    limit = 1e38 if kp <= 1.0 else 1e30                                # max - (min - kp std) stays finite
    x[2] = rng.uniform(-limit, limit, size=300).astype(np.float32)
    x[3] = 5.0
    x[4, :3] = _scaled(_extreme())[0, :3]
    raw, _ = reference_discretize(x, "fsbw-l", kp=kp)
    expected = np.stack([np.unique(raw[g, :, 0], return_inverse=True)[1] for g in range(x.shape[0])])
    for accelerator, backend, options in _routes():
        result = _compute(x, accelerator, backend, kp=kp, coarsening=False, **options)
        assert np.array_equal(_dense(result), expected), (accelerator, backend, options, kp)


def test_bin_limit_caps_overflowing_quotients_on_every_route():
    """A gene whose limited geometry (width (max - min) / (limit - 1)) overflows in x - origin while its FSBW-L
    geometry does not: every quotient above the largest raw bin takes that bin on every route, so the bins are 0
    below the boundary and 1 above it (the overflowing values among them)."""
    x = np.stack([np.linspace(-1.3e38, 1.3e38, 200, dtype=np.float32),
                  np.linspace(0, 1, 200, dtype=np.float32)])
    raw, _ = reference_discretize(x, "fsbw-l", kp=0.5, bin_limit=2)
    values = raw[0, :, 0]
    assert sorted(np.unique(values).tolist()) == [0, 1]
    assert np.all(np.diff(values) >= 0)                       # monotone in x: no value outside the two bins
    expected = (values > 0).astype(np.int64)
    for accelerator, backend, options in _routes():
        result = _compute(x, accelerator, backend, kp=0.5, coarsening=False, bin_max_fix=2, **options)
        assert np.array_equal(_dense(result)[0], expected), (accelerator, backend, options)

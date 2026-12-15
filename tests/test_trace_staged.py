from tenex.transferentropy import TransferEntropyEngine as _TransferEntropyEngine
"""TRACE in one call (trace_run): the staged descriptor hashes and the entropies from counted distinct keys give
the bits of the window-major hash kernels and of the full sort of every segment, which the same build keeps
behind trace_hash=window and trace_entropy=sort."""
import numpy as np
import pytest
import torch

from tenex import _hooks

pytestmark = pytest.mark.cuda

_HOOKS = ("trace_hash", "trace_entropy", "trace_list_cap", "trace_edges", "trace_workspace_bytes")


def _module():
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    from tenex.inference.trace import _get_trace_sort_module
    module = _get_trace_sort_module()
    if not hasattr(module, "trace_run"):
        pytest.skip("trace_run not available")
    return module


def _case(rng, n, length, kind, n_states, sparse, density):
    values = rng.integers(0, n_states, size=(n, length))
    if sparse:
        values = np.where(rng.random((n, length)) < rng.uniform(0.3, 0.97, size=(n, 1)), 0, values)
    if kind == "uint8":
        bins = values.astype(np.uint8)
    elif kind == "int16":
        bins = (values % 600 - 300).astype(np.int16)
    else:
        bins = (values * 7).astype(np.int32)
    te = rng.random((n, n)).astype(np.float32)
    return torch.from_numpy(te).cuda(), torch.from_numpy(bins).cuda(), float(1.0 - density)


def _run(module, te, bins, cutoff, tau, **values):
    """The outputs of trace_run with the test hooks ``values`` set (the others unset)."""
    with _hooks.override(**{**dict.fromkeys(_HOOKS), **values}):
        return [t.cpu() for t in module.trace_run(te, bins, cutoff, tau)]


def _same(a, b):
    assert len(a) == len(b)
    for x, y in zip(a, b):
        assert x.dtype == y.dtype and x.shape == y.shape
        assert torch.equal(x, y)


@pytest.mark.parametrize("kind,n_states,sparse,length,tau", [
    ("uint8", 2, True, 3000, 1),
    ("uint8", 5, True, 700, 2),
    ("uint8", 28, False, 1500, 1),
    ("uint8", 255, True, 260, 3),
    ("int16", 1000, True, 900, 1),
    ("int32", 40000, False, 500, 2),
])
def test_staged_hashes_and_counted_entropies_match_the_window_kernels_and_sort(kind, n_states, sparse, length,
                                                                              tau):
    module = _module()
    rng = np.random.default_rng(n_states + length)
    for density in (0.02, 0.2, 0.6):
        te, bins, cutoff = _case(rng, 70, length, kind, n_states, sparse, density)
        ref = _run(module, te, bins, cutoff, tau, trace_hash="window",
                   trace_entropy="sort")
        staged = _run(module, te, bins, cutoff, tau)
        _same(ref, staged)
        # each part alone, and the tensor-core and staged hashes on any device (one-byte data; others: staged)
        _same(ref, _run(module, te, bins, cutoff, tau, trace_entropy="sort"))
        _same(ref, _run(module, te, bins, cutoff, tau, trace_hash="window"))
        _same(ref, _run(module, te, bins, cutoff, tau, trace_hash="tensor"))
        _same(ref, _run(module, te, bins, cutoff, tau, trace_hash="staged"))
        assert float(staged[3].max()) >= 0.0


def test_repeat_lists_over_capacity_take_the_full_sort():
    module = _module()
    rng = np.random.default_rng(3)
    te, bins, cutoff = _case(rng, 40, 2000, "uint8", 3, True, 0.3)
    ref = _run(module, te, bins, cutoff, 1, trace_entropy="sort")
    for cap in ("1", "2", "17"):
        _same(ref, _run(module, te, bins, cutoff, 1, trace_list_cap=cap))


def test_short_series_rows_with_offset_and_no_edges():
    module = _module()
    rng = np.random.default_rng(11)
    # fewer than 64 time steps (entropies by the full sort) and a view with an odd row offset
    te, bins, cutoff = _case(rng, 33, 40, "uint8", 4, True, 0.3)
    _same(_run(module, te, bins, cutoff, 1, trace_hash="window", trace_entropy="sort"),
          _run(module, te, bins, cutoff, 1))
    te, bins, cutoff = _case(rng, 51, 997, "uint8", 6, True, 0.25)
    shifted = torch.cat([bins[:1], bins])[1:]
    assert shifted.storage_offset() == 997 and shifted.is_contiguous()
    _same(_run(module, te, shifted, cutoff, 2, trace_hash="window", trace_entropy="sort"),
          _run(module, te, shifted, cutoff, 2))
    _same(_run(module, te, shifted, cutoff, 2, trace_hash="window", trace_entropy="sort"),
          _run(module, te, shifted, cutoff, 2, trace_hash="tensor"))
    empty = _run(module, te, bins, 2.0, 1)
    assert empty[0].numel() == 0 and float(empty[3].abs().sum()) == 0.0 and float(empty[4].abs().sum()) == 0.0


def test_staged_trace_on_engine_bins_matches_the_window_kernels():
    import tenex as tnx
    module = _module()
    rng = np.random.default_rng(5)
    data = np.log1p(rng.poisson(rng.gamma(0.4, 2.0, size=(60, 1)) * (rng.random((60, 1800)) < 0.3)))
    names = np.array([f"g{i}" for i in range(60)])
    result = _TransferEntropyEngine(data.astype(np.float32), names).compute(accelerator="cuda", devices=[0])
    te = result.matrix_device.contiguous()
    bins = result.bins_device
    bins = (bins[:, :, 0] if bins.ndim == 3 else bins).contiguous()
    cutoff = float(torch.quantile(te.flatten(), 0.8))
    _same(_run(module, te, bins, cutoff, 1, trace_hash="window", trace_entropy="sort"),
          _run(module, te, bins, cutoff, 1))
    _same(_run(module, te, bins, cutoff, 1, trace_hash="window", trace_entropy="sort"),
          _run(module, te, bins, cutoff, 1, trace_hash="tensor"))


def _same_values(a, b):
    """The same outputs, the edge indices compared as values (int32 edges against the int64 nonzero lists)."""
    assert len(a) == len(b)
    for x, y in zip(a, b):
        assert x.shape == y.shape
        if x.is_floating_point():
            assert x.dtype == y.dtype and torch.equal(x, y)
        else:
            assert torch.equal(x.to(torch.int64), y.to(torch.int64))


def test_int32_edges_match_the_nonzero_lists_of_the_mask():
    """The edges from two passes over the TE matrix (int32, n^2 < 2^31) are the int64 nonzero lists of
    te.gt(cutoff) without the diagonal, in both orders: ties with the cutoff, cutoffs between two float32
    values, a negative cutoff (every off-diagonal entry, never the diagonal) and no edges."""
    module = _module()
    rng = np.random.default_rng(29)
    for n, length, density in ((1, 50, 0.5), (2, 120, 0.9), (37, 600, 0.3), (300, 400, 0.05), (257, 300, 0.6)):
        te, bins, cutoff = _case(rng, n, length, "uint8", 6, True, density)
        values = te.flatten()[torch.randint(0, n * n, (1,), generator=torch.Generator().manual_seed(n))].item()
        for cut in (cutoff, float(values), float(values) + 1e-12, float(values) - 1e-12, -0.5, 2.0):
            ref = _run(module, te, bins, cut, 1, trace_edges="nonzero")
            out = _run(module, te, bins, cut, 1)
            assert ref[0].dtype == torch.int64 and out[0].dtype == torch.int32
            _same_values(ref, out)
            assert not bool((out[0] == out[1]).any())
            if cut < 0:
                assert out[0].numel() == n * n - n


def test_trace_network_keeps_int64_pairs_and_lists_and_prints_without_the_names():
    """infer_network(method='trace'): int64 pairs (edges, 2) whose columns are the int64 network lists; printing
    and comparing the GRN do not make its name arrays."""
    import tenex as tnx
    _module()
    rng = np.random.default_rng(7)
    data = np.log1p(rng.poisson(rng.gamma(0.4, 2.0, size=(260, 1)) * (rng.random((260, 1200)) < 0.3)))
    names = np.array([f"g{i}" for i in range(260)])
    engine = _TransferEntropyEngine(data.astype(np.float32), names)
    net = engine.infer_network(method="trace", devices=[0])
    grn = net.grn
    assert grn.pairs.dtype == torch.int64 and grn.pairs.ndim == 2 and grn.pairs.shape[1] == 2
    assert grn.edge_scores.dtype == torch.float32 and len(grn) > 1000
    network = net.trace.causal_network
    for t in range(len(names)):
        sources = network[t]
        if len(sources):
            assert np.asarray(sources).dtype == np.int64
            np.testing.assert_array_equal(sources, grn.pairs[grn.pairs[:, 1] == t, 0])
    text = repr(grn)
    assert "source" not in grn.__dict__ and "target" not in grn.__dict__
    assert f"edges={len(grn)}" in text
    assert grn == net.grn and "source" not in grn.__dict__

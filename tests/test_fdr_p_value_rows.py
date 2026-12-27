"""Check FDR selection and score transforms with reordered or partial source rows on the CPU."""

import sys
import warnings

import numpy as np
import pytest
import torch

import tenex as tnx
from tenex.inference.selectors import FDR
from tenex.te.result import ScoreMatrix

NAMES = np.array(["g0", "g1", "g2", "g3"])


def test_trajectory_rejects_analytic_selection_before_computing_pseudotime():
    pipe = tnx.HistogramTE() | FDR(use_p_values=True)
    with pytest.raises(ValueError, match="no analytic p-values"):
        tnx.trajectory_grn(np.ones((4, 12)), "dpt", pipeline=pipe)


def _edges(result):
    return [(a, b, float(v)) for a, b, v in result.grn.to_edge_list()]


def _multivariate_like(order, te_true=0.5, p_true=1e-10, names=NAMES, sources=True):
    """A ScoreMatrix as the multivariate estimators make it: the (n_sources, n) rows in the order of the sources, with
    the true edge g2 -> g3."""
    n = len(names)
    te = np.full((len(order), n), 0.01, np.float32)
    p = np.full((len(order), n), 0.5, np.float64)
    for k, g in enumerate(order):
        te[k, g] = 0.0
        p[k, g] = 1.0
        if g == 2:
            te[k, 3] = te_true
            p[k, 3] = p_true
    return ScoreMatrix(torch.from_numpy(te), names, sources=names[list(order)] if sources else None,
                       source_indices=tuple(order), estimator="multivariate_gaussian", p_values=torch.from_numpy(p))


@pytest.mark.parametrize("order", [[0, 1, 2, 3], [2, 0, 1, 3], [3, 2, 1, 0], [2, 0, 1]])
@pytest.mark.parametrize("options", [dict(use_p_values=True, alpha=0.05), dict(use_p_values=True, top_k=1),
                                     dict(use_p_values=False, top_k=1), dict(use_p_values=False, alpha=0.5)])
def test_rows_follow_source_indices_before_the_shape(order, options):
    scores = _multivariate_like(order)
    edges = _edges(FDR(dpi_trim=False, **options)(scores, device="cpu"))
    assert edges[0][:2] == ("g2", "g3")
    reference = _edges(FDR(dpi_trim=False, **options)(_multivariate_like([0, 1, 2, 3]), device="cpu"))
    if len(order) == 4:
        assert edges == reference


def test_sorted_sources_of_unsorted_names_end_to_end():
    names = np.array(["TF_b", "TF_a", "G_c", "G_d"])
    rng = np.random.default_rng(0)
    x = rng.poisson(5.0, size=(40, 60, 4)).astype(np.float32)
    x[:, 1:, 3] = x[:, :-1, 0] + rng.poisson(0.5, size=(40, 59))
    found = []
    for sources in (list(names), sorted(names), ["G_d", "TF_a", "TF_b", "G_c"]):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            scores = tnx.MultivariateHistogramTE(tau=1, conditioning="target")(
                x, sources=sources, variable_names=names, device="cpu")
            selected = FDR(top_k=1, dpi_trim=False)(scores, device="cpu")
            after_clr = FDR(top_k=1, dpi_trim=False)(tnx.CLR()(scores, device="cpu"), device="cpu")
            after_nd = FDR(top_k=3, dpi_trim=False)(tnx.NetworkDeconvolution()(scores, device="cpu"), device="cpu")
        found.append((_edges(selected), _edges(after_clr), _edges(after_nd)))
        assert _edges(selected)[0][:2] == ("TF_b", "G_d")
        assert _edges(after_clr)[0][:2] == ("TF_b", "G_d")
    assert found[0] == found[1] == found[2]


def test_transformed_scores_refuse_use_p_values():
    scores = _multivariate_like([0, 1, 2, 3])
    transformed = tnx.CLR()(scores, device="cpu")
    assert transformed.transforms == ("clr",)
    with pytest.raises(ValueError, match="transformed scores"):
        FDR(use_p_values=True)(transformed, device="cpu")
    assert _edges(FDR(top_k=1, dpi_trim=False)(transformed, device="cpu"))[0][:2] == ("g2", "g3")


@pytest.mark.parametrize("value", [-0.5, np.nan, 1.5, -np.inf, np.inf])
@pytest.mark.parametrize("options", [dict(alpha=0.05), dict(top_k=2)])
def test_p_values_outside_the_unit_interval_raise(value, options):
    scores = _multivariate_like([0, 1, 2])
    p = scores.p_values.clone()
    p[0, 1] = value
    bad = ScoreMatrix(scores.matrix, NAMES, sources=scores.sources, source_indices=scores.source_indices,
                      estimator="multivariate_gaussian", p_values=p)
    with pytest.raises(ValueError, match="outside \\[0, 1\\]"):
        FDR(use_p_values=True, dpi_trim=False, **options)(bad, device="cpu")
    # the value of a pair that is not tested (the source itself) is not read
    p = scores.p_values.clone()
    p[0, 0] = value
    fine = ScoreMatrix(scores.matrix, NAMES, sources=scores.sources, source_indices=scores.source_indices,
                       estimator="multivariate_gaussian", p_values=p)
    assert _edges(FDR(use_p_values=True, dpi_trim=False, **options)(fine, device="cpu"))[0][:2] == ("g2", "g3")


@pytest.mark.parametrize("use", [True, False])
def test_rows_without_names_check_the_requested_sources(use):
    scores = _multivariate_like([2, 0], sources=False)
    assert scores.sources is None
    with pytest.raises(ValueError, match="were not computed"):
        FDR(use_p_values=use, dpi_trim=False)(scores, sources=["g3"], device="cpu")
    assert _edges(FDR(use_p_values=use, dpi_trim=False, top_k=1)(scores, device="cpu"))[0][:2] == ("g2", "g3")
    assert _edges(FDR(use_p_values=use, dpi_trim=False, top_k=1)(scores, sources=["g2"], device="cpu"))[0][:2] == (
        "g2", "g3")


def test_top_k_orders_by_p_value_then_by_te():
    scores = _multivariate_like([0, 1, 2])
    te, p = scores.matrix.clone(), scores.p_values.clone()
    te[0, 1], p[0, 1] = 5.0, 0.01         # largest TE, larger p-value
    te[1, 3], p[1, 3] = 0.2, 1e-10         # the p-value of g2 -> g3, smaller TE
    data = ScoreMatrix(te, NAMES, sources=scores.sources, source_indices=scores.source_indices,
                       estimator="multivariate_gaussian", p_values=p)
    assert _edges(FDR(top_k=1, dpi_trim=False)(data, device="cpu"))[0][:2] == ("g0", "g1")
    assert _edges(FDR(top_k=1, use_p_values=True, dpi_trim=False)(data, device="cpu"))[0][:2] == ("g2", "g3")
    top2 = _edges(FDR(top_k=2, use_p_values=True, dpi_trim=False)(data, device="cpu"))
    assert [e[:2] for e in top2] == [("g2", "g3"), ("g1", "g3")]   # equal p-values; top_k=1 took the larger TE
    assert FDR(use_p_values=np.True_).use_p_values
    plans = (FDR(dpi_trim=False)(data, device="cpu").plan,
             FDR(use_p_values=True, dpi_trim=False)(data, device="cpu").plan)
    assert plans[0].keys() == plans[1].keys() and plans[0]["use_p_values"] is False


def _bh_reference(p_rows, te_rows, src_idx, alpha, top_k):
    """Benjamini-Hochberg (or top_k) on the flattened tested pairs, with every array at once."""
    s_count, n = p_rows.shape
    valid = np.ones((s_count, n), dtype=bool)
    valid[np.arange(s_count), src_idx] = False
    row_i, col_j = np.nonzero(valid)
    p_flat, te_flat = p_rows[row_i, col_j], te_rows[row_i, col_j]
    m = p_flat.size
    if top_k:
        chosen = np.lexsort((-te_flat, p_flat))[:min(top_k, m)]
    else:
        order = np.argsort(p_flat, kind="stable")
        passed = np.nonzero(p_flat[order] <= (np.arange(1, m + 1) / m) * alpha)[0]
        chosen = np.nonzero(p_flat <= p_flat[order][passed[-1]])[0] if passed.size else np.empty(0, dtype=np.int64)
    final = np.argsort(-te_flat[chosen], kind="stable")
    return [(f"v{src_idx[row_i[c]]}", f"v{col_j[c]}", float(te_flat[c])) for c in chosen[final]]


@pytest.mark.parametrize("top_k", [0, 7, 40])
def test_blocked_selection_matches_the_flat_reference(top_k):
    rng = np.random.default_rng(4)
    n = 30
    names = np.array([f"v{i}" for i in range(n)])
    p = rng.choice([1e-6, 1e-4, 1e-3, 0.02, 0.5], size=(n, n)) * rng.choice([1.0, 1.0, 0.5], size=(n, n))
    te = rng.choice([0.1, 0.2, 0.3], size=(n, n)).astype(np.float32)
    np.fill_diagonal(p, 1.0)
    np.fill_diagonal(te, 0.0)
    scores = ScoreMatrix(torch.from_numpy(te), names, estimator="gaussian", p_values=torch.from_numpy(p))
    expected = _bh_reference(p, te, np.arange(n), 0.05, top_k)
    assert expected
    whole = _edges(FDR(alpha=0.05, top_k=top_k, use_p_values=True, dpi_trim=False)(scores, device="cpu"))
    assert whole == expected
    # the hook fdr_host_bytes emulates a host that holds the plan with blocks of 1, 2 and 7 rows, and one byte less
    # than the plan with one row
    # (Benjamini-Hochberg plans for the pairs with a p-value at most alpha, top_k for min(top_k, m) edges)
    from tenex import _hooks
    from tenex.inference.selectors import _fdr_p_value_plan
    selectable = None if top_k else int((p <= 0.05).sum())
    for rows in (1, 2, 7):
        with _hooks.override(fdr_host_bytes=_fdr_p_value_plan(n, n, top_k, rows, False, selectable)):
            blocked = _edges(FDR(alpha=0.05, top_k=top_k, use_p_values=True, dpi_trim=False)(scores, device="cpu"))
        assert blocked == expected, rows
    with _hooks.override(fdr_host_bytes=_fdr_p_value_plan(n, n, top_k, 1, False, selectable) - 1):
        with pytest.raises(ValueError, match="FDR\\(use_p_values=True\\): the rows of the p-values"):
            FDR(alpha=0.05, top_k=top_k, use_p_values=True, dpi_trim=False)(scores, device="cpu")


def _dense_scores(n, fraction, rng, tied=False):
    """A ScoreMatrix of n genes whose p-values select about ``fraction`` of the pairs (tiny p-values, all equal at
    2^-149 with ``tied``) and whose TE holds many equal values."""
    names = np.array([f"v{i}" for i in range(n)])
    te = rng.choice([0.1, 0.2, 0.3, 0.4], size=(n, n)).astype(np.float32)
    small = 2.0 ** -149 if tied else 1e-12
    p = np.where(rng.random((n, n)) < fraction, small, 0.9)
    np.fill_diagonal(p, 1.0)
    return ScoreMatrix(torch.from_numpy(te), names, estimator="gaussian", p_values=torch.from_numpy(p))


@pytest.mark.parametrize("fraction,top_k,tied", [(0.0, 0, False), (0.5, 0, False), (1.0, 0, False),
                                                 (1.0, 30000, True), (0.5, 50000, True), (1.0, 10 ** 9, False)])
def test_the_host_peak_of_the_selection_stays_within_the_plan(fraction, top_k, tied):
    """The selection from p-values holds no more host memory than its plan, which counts the selected edges at their
    largest number, also when every pair is selected or many pairs share the k-th p-value (tracemalloc counts the
    NumPy arrays; the rows of the score matrix are float32 and float64 CPU tensors, so no conversion allocates). The
    plan counts what the selection takes after the runtime that it initializes before its check."""
    import tracemalloc

    from tenex import _hooks
    from tenex.inference.selectors import _fdr_p_value_plan
    from tenex.inference.selectors import _initialize_selection

    n = 300
    scores = _dense_scores(n, fraction, np.random.default_rng(11), tied)
    # (the plan of the selection: for Benjamini-Hochberg the pairs with a p-value at most alpha)
    selectable = None if top_k else int((scores.p_values.numpy() <= 0.05).sum())
    plan = _fdr_p_value_plan(n, n, top_k, 1, False, selectable)
    _initialize_selection()             # (the runtime that a selection initializes before its check, once)
    with _hooks.override(fdr_host_bytes=plan):
        tracemalloc.start()
        try:
            tracemalloc.reset_peak()
            base = tracemalloc.get_traced_memory()[0]
            result = FDR(alpha=0.05, top_k=top_k, use_p_values=True, dpi_trim=False)(scores, device="cpu")
            peak = tracemalloc.get_traced_memory()[1] - base
        finally:
            tracemalloc.stop()
    edges = int(result.grn.pairs.shape[0])
    if fraction == 1.0 and not top_k:
        assert edges == n * (n - 1)
    if top_k:
        assert edges == min(top_k, n * (n - 1))
    assert peak <= plan, (peak, plan, edges)


def test_the_pipeline_checks_the_selection_before_the_estimator(monkeypatch):
    """A pipeline with FDR(use_p_values=True) refuses before its estimator works: a host that does not hold the plan of
    the selection (MemoryRefusal, checked after the runtime of the estimator is initialized and before its native
    compute on the data), an estimator without p-values and a score transform before the selection (before the
    estimator is called)."""
    from tenex import _hooks
    from tenex import gaussian_te
    from tenex._memory_plan import MemoryRefusal
    from tenex.inference import surrogate_testing
    from tenex.inference.selectors import _fdr_p_value_plan
    from tenex.inference.surrogate_testing import _charge_batches

    calls = []
    original = tnx.GaussianTE.__call__

    def counted(self, *args, **kwargs):
        calls.append(1)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(tnx.GaussianTE, "__call__", counted)
    scored = []                                     # the native computes on the data (not the small input of the runtime)
    module = gaussian_te._module(False)

    class Counted:
        def __getattr__(self, name):
            return getattr(module, name)

        def compute(self, x, *args, **kwargs):
            if x.shape[0] == 20:
                scored.append(1)
            return module.compute(x, *args, **kwargs)

    real_module = gaussian_te._module
    monkeypatch.setattr(gaussian_te, "_module", lambda gpu=False, *a, **k: real_module(gpu, *a, **k) if gpu else Counted())
    data = np.random.default_rng(2).normal(size=(20, 200)).astype(np.float32)
    pipe = tnx.GaussianTE() | FDR(use_p_values=True, dpi_trim=False)
    # (the room of a host without a cgroup limit: no charge batches, see the end of the test for a limit)
    monkeypatch.setattr(surrogate_testing, "_cgroup_room_bytes", lambda *args, **kwargs: None)
    with _hooks.override(fdr_host_bytes=_fdr_p_value_plan(20, 20, 0, 1) - 1):
        with pytest.raises(MemoryRefusal, match="FDR\\(use_p_values=True\\): the rows of the p-values"):
            pipe(data, device="cpu")
    named = tnx.ExpressionData(data, variable_names=np.array([f"v{i}" for i in range(20)]),
                               sources=["v0", "v4", "v7"])
    with _hooks.override(fdr_host_bytes=_fdr_p_value_plan(20, 3, 5, 1) - 1):
        with pytest.raises(MemoryRefusal):
            (tnx.GaussianTE() | FDR(use_p_values=True, top_k=5, dpi_trim=False))(named, device="cpu")
    assert not scored
    calls.clear()
    with pytest.raises(ValueError, match="requires scores.p_values"):
        (tnx.GaussianTE(outputs=("te",)) | FDR(use_p_values=True))(data, device="cpu")
    with pytest.raises(ValueError, match="follows the score transforms"):
        (tnx.GaussianTE() | tnx.CLR() | FDR(use_p_values=True))(data, device="cpu")
    assert not calls
    # the check counts the host outputs that the CPU estimator keeps while the selection runs: the (20, 20) float32
    # TE, float64 partial correlation and float64 p-values, and 256 bytes for each variable (its vectors); without a
    # cgroup limit no charge batches (MemAvailable holds none)
    held = 20 * 20 * (4 + 8 + 8) + 256 * 20
    with _hooks.override(fdr_host_bytes=_fdr_p_value_plan(20, 20, 0, 1) + held - 1):
        with pytest.raises(MemoryRefusal, match="the estimator keeps until the selection runs"):
            pipe(data, device="cpu")
    assert not scored
    with _hooks.override(fdr_host_bytes=_fdr_p_value_plan(20, 20, 0, 1) + held):
        assert pipe(data, device="cpu").grn is not None
    assert len(scored) == 1
    # under a cgroup limit, with the charge batches that the CPUs of the process can take before the check of the
    # selection
    monkeypatch.setattr(surrogate_testing, "_cgroup_room_bytes", lambda *args, **kwargs: 1 << 50)
    batches = _charge_batches()
    with _hooks.override(fdr_host_bytes=_fdr_p_value_plan(20, 20, 0, 1) + held + batches - 1):
        with pytest.raises(MemoryRefusal, match="the estimator keeps until the selection runs"):
            pipe(data, device="cpu")
    assert len(scored) == 1
    with _hooks.override(fdr_host_bytes=_fdr_p_value_plan(20, 20, 0, 1) + held + batches):
        assert pipe(data, device="cpu").grn is not None
    assert len(scored) == 2


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs a CUDA device"))])
def test_the_selection_plans_for_the_pairs_with_a_p_value_at_most_alpha(device, monkeypatch):
    """Benjamini-Hochberg selects no pair whose p-value exceeds alpha, so the check of the selection plans for the
    tested pairs at most alpha (_count_at_most, counted where the rows lie; p-values equal to alpha among them), not
    for every tested pair: it runs with the host memory of that plan and refuses one byte below it, with the edges of
    a host without a limit. top_k keeps its plan of min(top_k, m) edges."""
    from tenex import _hooks
    from tenex._memory_plan import MemoryRefusal
    from tenex.inference import selectors
    rng = np.random.default_rng(12)
    n, alpha = 40, 0.01
    names = np.array([f"v{i}" for i in range(n)])
    te = torch.from_numpy(rng.random((n, n)).astype(np.float32))
    p = np.where(rng.random((n, n)) < 0.05, rng.random((n, n)) * 1e-4, 0.2 + 0.8 * rng.random((n, n)))
    p[rng.random((n, n)) < 0.02] = alpha
    np.fill_diagonal(p, 1.0)
    assert (p == alpha).sum() > 0
    scores = ScoreMatrix(te.to(device), names, estimator="gaussian", p_values=torch.from_numpy(p).to(device))
    seen = []
    real = selectors._fdr_block_rows
    # (the selections of n genes: not the small selections that initialize the selection in a process)
    monkeypatch.setattr(selectors, "_fdr_block_rows", lambda *args, **kwargs: (
        seen.append(kwargs.get("selectable")) if args[0] == n else None) or real(*args, **kwargs))
    selector = FDR(alpha=alpha, use_p_values=True)
    reference = _edges(selector(scores, device=device))
    count = int((p <= alpha).sum())
    assert seen == [count] and 0 < count < n * (n - 1)
    least = selectors._fdr_p_value_plan(n, n, 0, 1, True, count)
    assert least < selectors._fdr_p_value_plan(n, n, 0, 1, True)
    with _hooks.override(fdr_host_bytes=least):
        assert _edges(selector(scores, device=device)) == reference
    with _hooks.override(fdr_host_bytes=least - 1):
        with pytest.raises(MemoryRefusal):
            selector(scores, device=device)
    seen.clear()
    FDR(top_k=7, use_p_values=True)(scores, device=device)
    assert seen == [None]


def test_the_selection_plans_for_no_more_edges_than_the_tested_pairs():
    """With alpha = 1 every entry of the p-value rows is at most alpha, the self pairs included (n^2 entries for
    m = n(n - 1) tested pairs): the check of the selection plans for m edges, the most that Benjamini-Hochberg can
    select, so the selection runs with the host memory of the plan of m edges and with the edges of a host without a
    limit."""
    from tenex import _hooks
    from tenex.inference import selectors
    rng = np.random.default_rng(13)
    n = 30
    names = np.array([f"v{i}" for i in range(n)])
    te = torch.from_numpy(rng.random((n, n)).astype(np.float32))
    p = rng.random((n, n)) * 0.5
    scores = ScoreMatrix(te, names, estimator="gaussian", p_values=torch.from_numpy(p))
    selector = FDR(alpha=1.0, use_p_values=True)
    reference = selector(scores, device="cpu")
    assert len(reference.pre_trim_grn.edge_scores) == n * (n - 1)
    with _hooks.override(fdr_host_bytes=selectors._fdr_p_value_plan(n, n, 0, 1, True)):
        assert _edges(selector(scores, device="cpu")) == _edges(reference)


def test_bfloat16_cpu_rows_select_the_edges_of_their_float32_values():
    rng = np.random.default_rng(5)
    n = 30
    names = np.array([f"v{i}" for i in range(n)])
    te = torch.from_numpy(rng.random((n, n)).astype(np.float32)).to(torch.bfloat16)
    p = torch.from_numpy(np.where(rng.random((n, n)) < 0.3, 1e-6, 0.5)).to(torch.bfloat16)
    for top_k in (0, 9):
        options = dict(alpha=0.2, top_k=top_k, use_p_values=True, dpi_trim=False)
        half = _edges(FDR(**options)(ScoreMatrix(te, names, estimator="gaussian", p_values=p), device="cpu"))
        full = _edges(FDR(**options)(ScoreMatrix(te.float(), names, estimator="gaussian", p_values=p.double()),
                                     device="cpu"))
        assert half and half == full


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_device_rows_select_the_edges_of_their_host_copy():
    """A Gaussian run with sources on a CUDA device keeps the TE of its pairs (PairBlock) and the source rows of its
    p-values (_SourceRowsOutput): the selection copies the requested rows in runs (slices, or a gather for reordered
    sources) and selects the edges of the same values on the host."""
    from tenex import _hooks
    from tenex.inference.selectors import _fdr_p_value_plan
    from tenex.result import PairBlock
    from tenex.te.result import _SourceRowsOutput

    rng = np.random.default_rng(3)
    n = 40
    names = np.array([f"v{i}" for i in range(n)])
    data = rng.normal(size=(n, 400)).astype(np.float32)
    data[7, 1:] += 0.9 * data[3, :-1]
    data[12, 1:] += 0.8 * data[5, :-1]
    sources = names[[5, 0, 9, 3, 21, 30]]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        scores = tnx.GaussianTE(tau=1)(tnx.ExpressionData(data, variable_names=names, sources=sources), device="cuda")
    assert isinstance(scores._pair_block, PairBlock) and isinstance(scores._p_values, _SourceRowsOutput)
    host = ScoreMatrix(scores.matrix.cpu(), names, sources=sources, estimator="gaussian",
                       p_values=scores.p_values.cpu())
    for picked in (None, list(names[[9, 5, 30]])):
        s = len(sources) if picked is None else len(picked)
        for top_k in (0, 11):
            options = dict(alpha=0.2, top_k=top_k, use_p_values=True, dpi_trim=False)
            expected = _edges(FDR(**options)(host, sources=picked, device="cpu"))
            assert expected
            for rows in (1, 2, s):
                with _hooks.override(fdr_host_bytes=_fdr_p_value_plan(n, s, top_k, rows)):
                    got = _edges(FDR(**options)(scores, sources=picked, device="cuda"))
                assert got == expected, (picked, top_k, rows)


def test_selection_reads_the_source_rows_of_a_pair_block():
    """A run with sources keeps the TE of its computed pairs (PairBlock): the selection from p-values reads the rows of
    the requested sources from it and selects the same edges as from the dense matrix."""
    from tenex.result import PairBlock

    rng = np.random.default_rng(8)
    n = 12
    names = np.array([f"v{i}" for i in range(n)])
    src = np.array([5, 0, 9, 3])
    te = rng.choice([0.1, 0.2, 0.3], size=(n, n)).astype(np.float32)
    p = rng.choice([1e-6, 1e-4, 0.02, 0.5], size=(n, n))
    np.fill_diagonal(te, 0.0)
    np.fill_diagonal(p, 1.0)
    dense_te = np.zeros_like(te)
    dense_te[src] = te[src]
    keep = np.ones((len(src), n), dtype=bool)
    keep[np.arange(len(src)), src] = False
    block = PairBlock(torch.from_numpy(te[src][keep]), src, n)
    options = dict(alpha=0.05, use_p_values=True, dpi_trim=False)
    from_block = ScoreMatrix(block, names, sources=names[src], estimator="gaussian", p_values=torch.from_numpy(p))
    from_dense = ScoreMatrix(torch.from_numpy(dense_te), names, sources=names[src], estimator="gaussian",
                             p_values=torch.from_numpy(p))
    from_dense64 = ScoreMatrix(torch.from_numpy(dense_te.astype(np.float64)), names, sources=names[src],
                               estimator="gaussian", p_values=torch.from_numpy(p))
    edges = _edges(FDR(**options)(from_block, device="cpu"))
    assert edges and edges == _edges(FDR(**options)(from_dense, device="cpu"))
    assert edges == _edges(FDR(**options)(from_dense64, device="cpu"))


_PEAK_SCRIPT = r"""
import gc, json, sys
import numpy as np, torch
from tenex import _hooks
from tenex.inference import selectors
from tenex.inference.selectors import FDR, _fdr_p_value_plan
from tenex.te.result import ScoreMatrix

n, kind, dpi, rule = int(sys.argv[1]), sys.argv[2], sys.argv[3] == "1", sys.argv[4]
rng = np.random.default_rng(0)
names = np.array([f"g{i}" for i in range(n)])
p = np.full((n, n), 1e-12)
if kind == "tied":                                  # every pair selected, every edge kept by the trim
    te = np.full((n, n), 0.3)
elif kind == "quarter":                             # every pair selected, a quarter of the edges kept
    te = rng.choice([0.1, 0.2, 0.3, 0.4], size=(n, n))
else:                                               # constant genes: their pairs have TE 0 and p = 1
    te = np.full((n, n), 0.3)
    te[:, -n // 30:] = 0.0
    p[:, -n // 30:] = 1.0
np.fill_diagonal(p, 1.0)
scores = ScoreMatrix(torch.from_numpy(te.astype(np.float32)), names, estimator="gaussian", p_values=torch.from_numpy(p))
m = n * (n - 1)
top_k = m if rule == "top_k" else 0
alpha = 1.0 if rule == "alpha1" else 0.05
# (the plan of the selection: for Benjamini-Hochberg the pairs with a p-value at most alpha)
plan = _fdr_p_value_plan(n, n, top_k, 1, dpi, None if top_k else int((p <= alpha).sum()))
gc.collect()
peak = CgroupPeak().__enter__()
real = selectors._fdr_host_bytes
def checked():
    value = real()
    peak.reset()                                    # the selection works after its last check
    return value
selectors._fdr_host_bytes = checked
with _hooks.override(fdr_host_bytes=plan):          # blocks of one row
    result = FDR(alpha=alpha, top_k=top_k, use_p_values=True, dpi_trim=dpi)(scores, device="cpu")
print(json.dumps({"peak": peak.read(), "plan": plan, "edges": int(result.grn.pairs.shape[0])}))
"""


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads the cgroup of a systemd scope")
@pytest.mark.parametrize("kind,dpi,rule", [("tied", False, "bh"), ("tied", True, "bh"), ("quarter", True, "bh"),
                                           ("zero", True, "top_k"), ("zero", True, "alpha1")])
def test_the_peak_of_the_selection_after_its_check_stays_within_the_plan(kind, dpi, rule):
    """The host memory that a selection from p-values takes after its check stays within the host plan of the
    selector and the charge batches that the room of the check leaves for the CPUs, with blocks of one row (the plan
    of one row as the host memory): every pair selected, without the DPI
    trim, with the trim keeping every edge or a quarter of them, and with selected pairs of TE 0 (constant genes,
    reached by top_k = m and by alpha = 1), whose trim takes no n x n matrix. A fresh process in a cgroup of its own
    reads the exact peak of the cgroup (memory.peak) from the last check of the selection, after the runtime that the
    selection initializes before it (child_hooks.CGROUP_PEAK)."""
    import json
    import child_hooks
    reason = child_hooks.cgroup_scope_reason()
    if reason:
        pytest.skip(reason)
    from tenex.inference.surrogate_testing import _charge_batches
    done = child_hooks.run_in_scope(_PEAK_SCRIPT, 600, kind, int(dpi), rule, timeout=600)
    assert done.returncode == 0, done.stderr[-3000:]
    out = json.loads(done.stdout.strip().splitlines()[-1])
    assert out["edges"] > 0
    # (the peak of the cgroup counts the charge batches of the CPUs on which the child ran, which the room of each check
    # leaves for them: a loaded host spreads the threads of the child over more CPUs, 3.5 MB above the plan measured)
    assert out["peak"] <= out["plan"] + _charge_batches(), out


_SWEEP_SCRIPT = r"""
import json, os, sys
import numpy as np, torch
import tenex as tnx
from tenex import gaussian_te
from tenex.inference import selectors
from tenex._memory_plan import MemoryRefusal
from tenex.te.result import ScoreMatrix

case, n = sys.argv[1], int(sys.argv[2])
out = {"case": case}
real_rows = selectors._fdr_block_rows
def rows(n_, s_, top_k, *args, **kwargs):
    rows = real_rows(n_, s_, top_k, *args, **kwargs)
    if n_ == n and "current" not in out:            # the first check (not the small selection of the runtime)
        out["current"] = cgroup_current()
        out["least"] = selectors._fdr_p_value_plan(n_, s_, top_k, 1, kwargs.get("dpi_trim", False)) + kwargs.get("held", 0)
        print("check passed", flush=True)
    return rows
selectors._fdr_block_rows = rows
scored = []
if case == "pipeline":
    real_module = gaussian_te._module
    class Counted:
        def __init__(self, module):
            self.module = module
        def __getattr__(self, name):
            return getattr(self.module, name)
        def compute(self, x, *args, **kwargs):
            if x.shape[0] == n:                     # (not the small input of the runtime)
                scored.append(1)
                print("scores", flush=True)
            return self.module.compute(x, *args, **kwargs)
    gaussian_te._module = lambda gpu=False, *a, **k: real_module(gpu, *a, **k) if gpu else Counted(real_module(gpu))
    rng = np.random.default_rng(4)
    x = rng.normal(size=(n, int(sys.argv[3]))).astype(np.float32)
    names = np.array([f"g{i}" for i in range(n)])
    call = lambda: (tnx.GaussianTE(outputs=("te", "p_values")) | tnx.FDR(alpha=0.05, use_p_values=True))(
        tnx.ExpressionData(x, variable_names=names), device="cpu")
else:
    # The sweep measures FDR on existing inputs. Return unused import-time
    # heap pages before creating them, as the memory check does later.
    # Otherwise the cgroup can kill NumPy before the first call to FDR.
    from tenex.inference.surrogate_testing import _release_free_heap
    _release_free_heap()
    names = np.array([f"g{i}" for i in range(n)])
    te = np.full((n, n), 0.3, dtype=np.float32)
    p = np.full((n, n), 1e-12)
    top_k = 0
    if case == "constant_genes":                    # 20 sources, 50 constant genes (TE 0, p = 1), top_k = m
        te[:, -50:] = 0.0
        p[:, -50:] = 1.0
        top_k = 20 * (n - 1)
    np.fill_diagonal(p, 1.0)
    sources = names[:20] if case == "constant_genes" else None
    scores = ScoreMatrix(torch.from_numpy(te), names, sources=sources, estimator="gaussian",
                         p_values=torch.from_numpy(p))
    call = lambda: tnx.FDR(alpha=0.05, top_k=top_k, use_p_values=True)(scores, device="cpu")
try:
    result = call()
    out["outcome"] = "ran"
    out["edges"] = int(result.grn.pairs.shape[0])
except MemoryRefusal as error:
    out["outcome"] = "refused after the scores" if scored else "refused before the scores"
    out["text"] = str(error)[-200:]
print(json.dumps(out), flush=True)
"""


def _sweep(case, n, *more, steps=10, step=2 << 20):
    """Runs _SWEEP_SCRIPT for ``case`` in cgroups whose memory limits lie around the limit at which its check passes
    with no room to spare (the memory of the cgroup at the check, the least plan and the charge batches that the room
    of a cgroup leaves for the CPUs, and for a pipeline those that its check holds, from a run without a limit), in
    steps of ``step`` bytes, and returns {limit:
    (return code, the result of the child, its output)}."""
    import json
    import child_hooks
    from tenex.inference import surrogate_testing
    free = child_hooks.run_in_scope(_SWEEP_SCRIPT, case, n, *more, timeout=900)
    assert free.returncode == 0, free.stderr[-3000:]
    first = json.loads(free.stdout.strip().splitlines()[-1])
    assert first["outcome"] == "ran", first
    batches = getattr(surrogate_testing, "_charge_batches", lambda: 0)()
    # (the room of a check leaves the batches once; the check of a pipeline holds them once more beside the outputs of
    # its estimator under a cgroup limit, and the run without a limit counts none of them in its least)
    edge = first["current"] + first["least"] + batches + (batches if case == "pipeline" else 0)
    results = {}
    for k in range(-steps, steps + 1):
        limit = edge + k * step
        done = child_hooks.run_in_scope(_SWEEP_SCRIPT, case, n, *more, memory_max=limit, timeout=900)
        last = done.stdout.strip().splitlines()[-1] if done.stdout.strip() else ""
        out = json.loads(last) if last.startswith("{") else {}
        results[limit] = (done.returncode, out, done.stdout[-600:] + done.stderr[-600:])
    return first, results


@pytest.mark.slow
@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="runs children in cgroups of systemd scopes")
@pytest.mark.parametrize("case,args", [("pipeline", (2000, 100)), ("dense", (1500,)), ("constant_genes", (4000,))])
def test_a_selection_from_p_values_refuses_before_its_work_in_a_cgroup(case, args):
    """In cgroups whose memory limits lie around the limit at which the check of the selection passes with no room to
    spare (steps of 2 MiB, 20 MiB on each side), a fresh process (no call before) either refuses before the scores and before the work of
    the selection with a ValueError or runs with the edges of a run without a limit, never refuses after the scores
    and is never ended by the out-of-memory killer: GaussianTE on the CPU with FDR(use_p_values=True) (the runtime of
    the first call of the estimator and of the selection is taken before the check of the pipeline), a selection that
    keeps every pair, and a top_k selection that reaches the pairs of constant genes (TE 0)."""
    import child_hooks
    reason = child_hooks.cgroup_scope_reason()
    if reason:
        pytest.skip(reason)
    first, results = _sweep(case, *args)
    ran = 0
    for limit, (code, out, text) in results.items():
        assert not child_hooks.killed(code), (limit, first, text)
        assert code == 0, (limit, text)
        assert out.get("outcome") in ("ran", "refused before the scores"), (limit, out, text)
        if out["outcome"] == "ran":
            ran += 1
            assert out["edges"] == first["edges"], (limit, out)
    assert ran and ran < len(results), results

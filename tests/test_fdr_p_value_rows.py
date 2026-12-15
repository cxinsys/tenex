"""Check FDR selection and score transforms with reordered or partial source rows on the CPU."""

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
def test_blocked_selection_matches_the_flat_reference(monkeypatch, top_k):
    import tenex.inference.surrogate_testing as surrogate_testing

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
    monkeypatch.setattr(surrogate_testing, "_available_host_bytes", lambda: 0)
    blocked = _edges(FDR(alpha=0.05, top_k=top_k, use_p_values=True, dpi_trim=False)(scores, device="cpu"))
    assert whole == expected and blocked == expected

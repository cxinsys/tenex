"""Compare TNX-mGTE p-values with direct NumPy regressions, check that the CPU and CUDA modules give the same bits, and
check memory plans on CPU and CUDA."""

import hashlib
import math

import numpy as np
import pytest
import torch
from scipy.special import stdtr

import tenex.multivariate as mv
from tenex import _hooks
from tenex.gaussian_te import SMALLEST_P_VALUE


def _standardize(v):
    """Within-cell standardization; a series whose values are all the same is 0."""
    mean = v.mean(axis=1, keepdims=True)
    sd = v.std(axis=1, keepdims=True)
    varies = (v != v[:, :1]).any(axis=1, keepdims=True)
    return np.where(varies & (sd > 0), (v - mean) / np.where(sd > 0, sd, 1.0), 0.0)


def _design(counts, sources, tau, half_life, n_components, rows):
    """(future, present, source columns, PC columns, rows of a cell) of the model of the scores."""
    cells, steps, genes = counts.shape
    x = counts.astype(np.float64)
    u = _standardize(np.log1p(x))
    if half_life is None:
        s = u[:, :, sources]
    else:
        decay = math.exp(-math.log(2.0) / half_life)
        filt = x[:, :, sources].copy()
        for t in range(1, steps):
            filt[:, t] += decay * filt[:, t - 1]
        s = _standardize(np.log1p(filt))
    future = u[:, tau:, :].reshape(-1, genes)
    now = u[:, :steps - tau, :].reshape(-1, genes)
    source_now = s[:, :steps - tau, :].reshape(-1, len(sources))
    if n_components:
        flat = u.reshape(cells * steps, genes)[rows]
        mean = flat.mean(axis=0)
        values, vectors = np.linalg.eigh((flat - mean).T @ (flat - mean) / len(rows))
        axes = vectors[:, ::-1][:, :n_components]
        pcs = (now - mean) @ axes
    else:
        pcs = np.zeros((now.shape[0], 0))
    return future, now, source_now, pcs, steps - tau


def _target(future, now, source_now, pcs, g, sources):
    keep = [j for j, sg in enumerate(sources) if sg != g]
    x = np.concatenate([now[:, g:g + 1], source_now[:, keep], pcs], axis=1)
    inverse = np.linalg.inv(x.T @ x)
    beta = inverse @ (x.T @ future[:, g])
    return x, keep, beta, future[:, g] - x @ beta, inverse


def _reference(counts, sources, *, tau=1, half_life=None, n_components=0, rows=None, cluster=True):
    """(partial correlations, p-values) of explicit regressions: the cell-cluster test, or with cluster=False the
    Bartlett adjustment of each target with independent cells."""
    cells, steps, genes = counts.shape
    future, now, source_now, pcs, t_eff = _design(counts, sources, tau, half_life, n_components, rows)
    n_obs = future.shape[0]
    r = np.zeros((len(sources), genes))
    p = np.ones((len(sources), genes))
    length = 1 << max(0, 2 * t_eff - 1).bit_length()
    weights = np.full(length // 2 + 1, 2.0)
    weights[0] = weights[-1] = 1.0
    for g in range(genes):
        x, keep, beta, e, inverse = _target(future, now, source_now, pcs, g, sources)
        n_cols = x.shape[1]
        q = x @ inverse
        e_cells = e.reshape(cells, t_eff)
        for a, j in enumerate(keep):
            col = 1 + a
            contribution = beta[col] / math.sqrt(inverse[col, col])
            r[j, g] = contribution / math.sqrt(e @ e + contribution * contribution)
            if cluster:
                q_cells = q[:, col].reshape(cells, t_eff)
                u = (q_cells * e_cells).sum(axis=1)
                w = (q_cells * q_cells).sum(axis=1) * (e_cells * e_cells).sum(axis=1)
                variance = cells / (cells - n_cols) * (u * u).sum()
                nu = max(1.0, (cells - n_cols) / cells * (w.sum() ** 2 / (w * w).sum() - 1.0))
                p[j, g] = 2.0 * stdtr(nu, -abs(beta[col]) / math.sqrt(variance))
            else:
                residual = (q[:, col] / inverse[col, col]).reshape(cells, t_eff)
                pe = np.abs(np.fft.rfft(e_cells, n=length, axis=1)) ** 2
                ps = np.abs(np.fft.rfft(residual, n=length, axis=1)) ** 2
                x_c = (weights * pe * ps).sum(axis=1) / length
                y_c = (weights * (pe * ps) ** 2).sum(axis=1) / length
                ee, ss = (e_cells ** 2).sum(axis=1), (residual ** 2).sum(axis=1)
                f = cells * x_c.sum() / (ee.sum() * ss.sum())
                if cells == 1:
                    nu = 2.0 * f * f / (y_c[0] / (ee[0] ** 2 * ss[0] ** 2 * t_eff))
                else:
                    f = max(f, (x_c / (ee * ss)).max())
                    nu = (2.0 * x_c * x_c * t_eff / y_c).min()
                if tau >= 2:
                    nu /= tau
                df_r = max(1.0, n_obs / max(1.0, f) - n_cols)
                df = max(1.0, min(df_r, nu))
                r2 = min(r[j, g] ** 2, 1.0 - 1e-15)
                p[j, g] = 2.0 * stdtr(df, -math.sqrt(df_r * r2 / (1.0 - r2)))
    return r, p


def _p_values(counts, sources, r, *, tau=1, half_life=None, n_components=0, rows=None, batch_cells=None,
              report=None, device="cpu"):
    pca_rows = torch.from_numpy(np.asarray(rows, dtype=np.int64)) if n_components else torch.empty(0, dtype=torch.int64)
    dev = torch.device(device)
    return mv._multivariate_gaussian_p_values(
        torch.from_numpy(np.ascontiguousarray(counts)), tuple(sources),
        torch.from_numpy(np.asarray(r, np.float64)).to(dev), tau=tau, burn_in=0, half_life=half_life,
        n_components=n_components, pca_rows=pca_rows, batch_cells=batch_cells, dev=dev,
        plan_report=report).cpu().numpy()


def _ar_counts(rng, cells, steps, genes, phi=0.7, scale=0.5, shift=1.5):
    lat = np.zeros((cells, steps, genes))
    for t in range(1, steps):
        lat[:, t] = phi * lat[:, t - 1] + rng.normal(size=(cells, genes))
    return lat, lambda latent: np.round(np.exp(scale * latent + shift)).astype(np.int32)


@pytest.mark.parametrize("n_components, half_life", [(0, None), (3, 8.0)])
def test_cluster_p_values_match_explicit_regressions(n_components, half_life):
    """Non-TF and TF targets (actual columns of each design, the Frisch-Waugh-Lovell influence column in the weights)
    agree with explicit regressions to 1e-10 in log p."""
    rng = np.random.default_rng(3)
    lat, to_counts = _ar_counts(rng, 40, 60, 12)
    lat[:, 1:, 7] += 0.5 * lat[:, :-1, 0]
    counts = to_counts(lat)
    sources = [0, 1, 2, 5]
    rows = mv._default_pca_rows(40 * 60).numpy() if n_components else None
    r, expected = _reference(counts, sources, half_life=half_life, n_components=n_components, rows=rows)
    report = {}
    got = _p_values(counts, sources, r, half_life=half_life, n_components=n_components, rows=rows, report=report)
    assert report["cluster_targets"] == 12 and report["bartlett_targets"] == 0
    for k, g in enumerate(sources):
        expected[k, g] = 1.0
    np.testing.assert_allclose(np.log(got), np.log(expected), rtol=0, atol=1e-10)


def test_bartlett_p_values_match_explicit_reference():
    """Fewer cells than max(20, p + 2): the Bartlett adjustment of TNX-GTE with the conditioning set of each target,
    independent cells (no product of two cells), the larger F of a cell and the smallest nu of a cell."""
    rng = np.random.default_rng(11)
    lat, to_counts = _ar_counts(rng, 4, 90, 9, phi=0.8)
    lat[0] = 0.97 * np.roll(lat[0], 1, axis=0) + 0.1 * rng.normal(size=lat[0].shape)
    counts = to_counts(lat)
    sources = [0, 3, 4]
    for tau in (1, 2):
        r, expected = _reference(counts, sources, tau=tau, cluster=False)
        report = {}
        got = _p_values(counts, sources, r, tau=tau, report=report)
        assert report["bartlett_targets"] == 9
        for k, g in enumerate(sources):
            expected[k, g] = 1.0
        np.testing.assert_allclose(np.log(got), np.log(expected), rtol=0, atol=1e-9)
    single = counts[:1]
    r, expected = _reference(single, sources, cluster=False)
    got = _p_values(single, sources, r)
    for k, g in enumerate(sources):
        expected[k, g] = 1.0
    np.testing.assert_allclose(np.log(got), np.log(expected), rtol=0, atol=1e-9)


def test_a_constant_series_of_a_cell_is_zero():
    """A gene whose counts are the same at every time point of a cell (here 2, whose log1p summed over 201 steps does
    not divide back to itself) has no deviation in that cell: its series there is 0, as in the scores, not the
    rounding of the mean scaled to unit deviations."""
    rng = np.random.default_rng(21)
    lat, to_counts = _ar_counts(rng, 30, 201, 8)
    lat[:, 1:, 6] += 0.5 * lat[:, :-1, 0]
    counts = to_counts(lat)
    counts[:6, :, 6] = 2
    counts[3:9, :, 1] = 2
    sources = [0, 1, 2]
    r, expected = _reference(counts, sources)
    for k, g in enumerate(sources):
        expected[k, g] = 1.0
    got = _p_values(counts, sources, r)
    np.testing.assert_allclose(np.log(got), np.log(expected), rtol=0, atol=1e-9)


def test_near_duplicate_sources_follow_the_pivot_rule_of_the_scores():
    """Two sources that differ by about 1e-5 of their scale are kept (relative pivot near 1e-10, above 1e-12) and get
    moderate p-values, as their small partial correlations; an exact duplicate is dropped and the source it depends
    on is not identifiable (both p = 1); the other pairs keep the p-values of the exact inverse."""
    rng = np.random.default_rng(7)
    cells, steps, genes, n_tf = 40, 100, 30, 10
    lat = np.zeros((cells, steps, genes))
    for t in range(1, steps):
        lat[:, t, :n_tf] = 0.8 * lat[:, t - 1, :n_tf] + 0.6 * rng.normal(size=(cells, n_tf))
        lat[:, t, n_tf:] = 0.5 * lat[:, t - 1, n_tf:] + 0.6 * rng.normal(size=(cells, genes - n_tf))
        lat[:, t, n_tf:2 * n_tf] += 0.6 * lat[:, t - 1, 0:1]
    sources = list(range(n_tf))
    for eps, kept in ((1e-5, True), (0.0, False)):
        x = lat.copy()
        x[:, :, 1] = x[:, :, 0] + eps * rng.normal(size=(cells, steps))
        counts = np.ascontiguousarray(np.expm1(x + 8.0))
        report = {}
        if kept:
            r, expected = _reference(counts, sources)
            got = _p_values(counts, sources, r, report=report)
        else:
            # As a target, gene 1 would have its identical copy as a predictor
            # alongside its own history. Fit the unique genes and restore both
            # axes before testing TENEX on the original, singular design.
            r, _ = _reference(np.delete(counts, 1, axis=2), list(range(n_tf - 1)))
            r = np.insert(r, 1, r[:, 0], axis=1)
            r = np.insert(r, 1, 0.0, axis=0)
            got = _p_values(counts, sources, r, report=report)
        driven = slice(n_tf, 2 * n_tf)
        tested = report["tested"].numpy().astype(bool)
        if kept:
            assert tested[:2, driven].all()
            assert got[:2, driven].min() > 1e-3
            others = np.ones_like(got, dtype=bool)
            others[:2] = False
            for k, g in enumerate(sources):
                others[k, g] = False
            np.testing.assert_allclose(np.log10(got[others]), np.log10(expected[others]), rtol=0, atol=1e-2)
        else:
            assert not tested[:2].any()
            assert (got[:2] == 1.0).all()


def test_identical_cells_give_one_and_exact_fit_gives_the_smallest_p_value():
    """Identical cells: every cell score vanishes while the residual does not, so the cells carry no information on
    the spread (p = 1). A target that is a linear function of its design (|r| = 1) gets the smallest p-value."""
    rng = np.random.default_rng(3)
    one = rng.poisson(5.0, size=(1, 200, 20)).astype(np.float64)
    copies = np.ascontiguousarray(np.repeat(one, 25, axis=0))
    sources = list(range(5))
    r, _ = _reference(copies[:1], sources, cluster=False)
    p = _p_values(copies, sources, r)
    assert (p == 1.0).all()
    lat = rng.poisson(6.0, (30, 47, 4)).astype(np.float64)
    lat[:, 1:, 2] = lat[:, :-1, 0]
    lat[:, 0, 2] = lat[:, -1, 0]
    r = np.zeros((2, 4))
    r[0, 2] = 1.0
    r[1, 2] = 0.0
    r[:, 3] = 0.02
    p = _p_values(np.ascontiguousarray(lat), [0, 1], r)
    assert p[0, 2] == SMALLEST_P_VALUE and p[1, 2] == 1.0
    assert (p >= SMALLEST_P_VALUE).all() and (p <= 1.0).all()


@pytest.mark.parametrize("cells,steps", [(25, 80), (1, 8)])
def test_rounding_correlation_to_one_does_not_certify_exact_fit(cells, steps):
    """Repeated noisy cells have no cluster spread. A short single series has a finite Bartlett tail."""
    rng = np.random.default_rng(301)
    z = rng.normal(size=(1, steps, 2))
    z[:, :, 1] = np.roll(z[:, :, 0], 1, axis=1) + 1e-4 * rng.normal(size=(1, steps))
    counts = np.repeat(np.expm1(z + 6.), cells, axis=0)
    r, expected = _reference(counts[:1], [0], cluster=False)
    assert 0 < r[0, 1] < 1 and np.float32(r[0, 1]) == 1.
    full = _p_values(counts, [0], r)
    rounded = _p_values(counts, [0], r.astype(np.float32))
    np.testing.assert_array_equal(full, rounded)
    if cells == 25:
        assert rounded[0, 1] == 1.
    else:
        assert SMALLEST_P_VALUE < rounded[0, 1] < 1.
        np.testing.assert_allclose(rounded[0, 1], expected[0, 1], rtol=1e-5, atol=0.)


def test_smallest_p_value_is_that_of_gaussian_te():
    assert SMALLEST_P_VALUE == float(np.nextafter(np.float32(0), np.float32(1)))
    rng = np.random.default_rng(5)
    lat, to_counts = _ar_counts(rng, 60, 80, 6, phi=0.3)
    lat[:, 1:, 4] += 4.0 * lat[:, :-1, 0]
    counts = to_counts(lat)
    r, _ = _reference(counts, [0, 1])
    p = _p_values(counts, [0, 1], r)
    assert p[0, 4] == SMALLEST_P_VALUE


def test_heterogeneous_null_with_few_cells_holds_the_level():
    """Five cells, one of them slow (AR 0.99) and four white: the segment rule (largest F and smallest nu of a cell)
    keeps the share of null pairs at p <= 0.01 near or below 0.01."""
    shares = []
    for rep in range(4):
        rng = np.random.default_rng(100 + rep)
        cells, steps, genes = 5, 400, 16
        lat = np.empty((cells, steps, genes))
        slow = np.zeros((steps, genes))
        for t in range(1, steps):
            slow[t] = 0.99 * slow[t - 1] + rng.normal(size=genes)
        lat[0] = 0.5 * slow + 0.3 * rng.normal(size=(steps, genes))
        lat[1:] = rng.normal(size=(cells - 1, steps, genes))
        counts = np.ascontiguousarray(np.expm1(lat + 40.0))
        sources = list(range(6))
        r, _ = _reference(counts, sources, cluster=False)
        p = _p_values(counts, sources, r)
        off = np.ones_like(p, dtype=bool)
        for k, g in enumerate(sources):
            off[k, g] = False
        shares.append(np.mean(p[off] <= 0.01))
    assert np.mean(shares) <= 0.02


def _digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
@pytest.mark.parametrize("n_components, half_life, cells", [(2, None, 30), (3, 8.0, 30), (0, None, 6)])
def test_available_memory_changes_no_bit_and_the_least_unit_is_refused(device, n_components, half_life, cells):
    """Every sum runs over the cells in their order, so every available memory (the hook multivariate_p_value_bytes,
    from the plan of all cells in one launch down to launches of one cell) and every batch_cells give the same bits
    (sha256), and they agree with explicit regressions; a memory below the least unit refuses before any work. Six
    cells take the Bartlett spectra."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    rng = np.random.default_rng(9)
    lat, to_counts = _ar_counts(rng, cells, 50, 10)
    lat[:, 1:, 6] += 0.4 * lat[:, :-1, 1]
    counts = to_counts(lat)
    sources = [0, 1, 2]
    rows = mv._default_pca_rows(cells * 50).numpy() if n_components else None
    r, expected = _reference(counts, sources, half_life=half_life, n_components=n_components, rows=rows,
                             cluster=cells >= 20)
    for k, g in enumerate(sources):
        expected[k, g] = 1.0

    def run(report=None, batch_cells=None):
        return _p_values(counts, sources, r, half_life=half_life, n_components=n_components, rows=rows,
                         batch_cells=batch_cells, report=report, device=device)

    whole = {}
    reference_bits = run(whole)
    assert whole["launch_cells"] == cells and whole["launches"] == 1
    assert (whole["cluster_targets"], whole["bartlett_targets"]) == ((10, 0) if cells >= 20 else (0, 10))
    np.testing.assert_allclose(np.log(reference_bits), np.log(expected), rtol=0, atol=1e-9)
    digests = {_digest(reference_bits)}
    launches = {whole["launch_cells"]}
    least = whole["least_bytes"]
    for step in range(0, 41):
        report = {}
        with _hooks.override(multivariate_p_value_bytes=least + (whole["planned_bytes"] - least) * step // 40):
            got = run(report)
        assert report["planned_bytes"] <= report["available_bytes"]
        launches.add(report["launch_cells"])
        digests.add(_digest(got))
    # (on a CUDA device these small buffers share the segments of the caching allocator, so every plan may hold all
    # cells; host memory is counted in bytes, so the plans there range down to launches of one cell)
    assert device == "cuda" or 1 in launches
    for batch_cells in (1, 2, 5, cells - 1):
        report = {}
        digests.add(_digest(run(report, batch_cells=batch_cells)))
        assert report["launch_cells"] == batch_cells
        launches.add(report["launch_cells"])
    assert len(digests) == 1 and len(launches) >= 3
    with _hooks.override(multivariate_p_value_bytes=least - 1):
        with pytest.raises(ValueError, match="TNX-mGTE p-values"):
            run()


_CPU_CUDA_CASES = {
    "cluster": dict(seed=3, cells=40, steps=60, genes=12, sources=[0, 1, 2, 5], n_components=0, half_life=None),
    "cluster_pcs_half_life": dict(seed=3, cells=40, steps=60, genes=12, sources=[0, 1, 2, 5], n_components=3,
                                  half_life=8.0),
    "bartlett": dict(seed=11, cells=4, steps=90, genes=9, sources=[0, 3, 4], n_components=0, half_life=None, tau=2),
    "single_cell": dict(seed=11, cells=1, steps=90, genes=9, sources=[0, 3, 4], n_components=2, half_life=None),
    "duplicate_sources": dict(seed=7, cells=30, steps=50, genes=16, sources=[0, 1, 2, 3], n_components=2,
                              half_life=None, duplicate=True),
}


@pytest.mark.cuda
@pytest.mark.parametrize("case", sorted(_CPU_CUDA_CASES))
def test_cpu_and_cuda_give_the_same_bits(case):
    """The CPU module and the CUDA module run the same element functions in the same order: the same bits (sha256) for
    the cell-cluster test (with PCs and a half-life), the Bartlett adjustment, a single cell, and duplicate sources
    (the targets of the fallback factorization and of the design without their source)."""
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    spec = dict(_CPU_CUDA_CASES[case])
    rng = np.random.default_rng(spec["seed"])
    lat, to_counts = _ar_counts(rng, spec["cells"], spec["steps"], spec["genes"])
    lat[:, 1:, -1] += 0.5 * lat[:, :-1, 0]
    if spec.get("duplicate"):
        lat[:, :, 1] = lat[:, :, 0]
    counts = to_counts(lat)
    sources, pcs, tau = spec["sources"], spec["n_components"], spec.get("tau", 1)
    rows = mv._default_pca_rows(spec["cells"] * spec["steps"]).numpy() if pcs else None
    r = np.random.default_rng(1).uniform(-0.5, 0.5, (len(sources), spec["genes"]))
    results = {}
    for device in ("cpu", "cuda"):
        report = {}
        results[device] = _p_values(counts, sources, r, tau=tau, half_life=spec["half_life"], n_components=pcs,
                                    rows=rows, report=report, device=device)
        if spec.get("duplicate"):
            assert report["own_targets"] > 0
    assert _digest(results["cpu"]) == _digest(results["cuda"])


@pytest.mark.cuda
def test_a_call_refuses_its_p_values_before_the_scores(monkeypatch):
    """The plan of the p-values runs before the scores, with the outputs of the scores counted as held: a device without
    room for one cell of the p-values (the hook multivariate_p_value_bytes) refuses before the native scores run; with
    room the same call runs both, and the p-values are those of the p-value stage alone."""
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    rng = np.random.default_rng(12)
    lat, to_counts = _ar_counts(rng, 30, 40, 8)
    lat[:, 1:, 5] += 0.6 * lat[:, :-1, 0]
    counts = to_counts(lat)
    real = mv.selected_aot
    calls = []

    class Spy:
        def __init__(self, module):
            self._module = module

        def __getattr__(self, name):
            if name == "multivariate":
                calls.append(name)
            return getattr(self._module, name)

    monkeypatch.setattr(mv, "selected_aot", lambda *args, **kwargs: Spy(real(*args, **kwargs)))
    with _hooks.override(multivariate_p_value_bytes=1000):
        with pytest.raises(ValueError, match="TNX-mGTE p-values"):
            mv.multivariate_gaussian_te(counts, [0, 1, 2], p_values=True, device=0)
    assert calls == []
    result = mv.multivariate_gaussian_te(counts, [0, 1, 2], p_values=True, device=0)
    assert calls == ["multivariate"] and result.memory_plan["p_value_cells_per_launch"] == 30
    alone = _p_values(counts, [0, 1, 2], result.partial_correlation.astype(np.float64), device="cuda")
    assert _digest(result.p_values) == _digest(alone)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
def test_blocks_of_genes_change_no_bit(device):
    """Few cells with long series take the Bartlett spectra, whose arrays grow with the genes: plans down to the least
    unit (one cell with the tests of one gene) split the genes of a launch into blocks, and every plan gives the same
    bits (sha256) as the plan of all cells and genes at once."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    rng = np.random.default_rng(33)
    lat, to_counts = _ar_counts(rng, 2, 400, 40)
    lat[:, 1:, 30] += 0.5 * lat[:, :-1, 0]
    counts = to_counts(lat)
    sources = [0, 1, 2, 3]
    r = np.random.default_rng(2).uniform(-0.5, 0.5, (len(sources), 40))

    def run(report):
        return _p_values(counts, sources, r, n_components=2, rows=mv._default_pca_rows(2 * 400).numpy(),
                         report=report, device=device)

    whole = {}
    reference_bits = _digest(run(whole))
    assert whole["genes_per_block"] == 40 and whole["bartlett_targets"] == 40
    blocks = set()
    for step in range(0, 21):
        report = {}
        room = whole["least_bytes"] + (whole["planned_bytes"] - whole["least_bytes"]) * step // 20
        with _hooks.override(multivariate_p_value_bytes=room):
            assert _digest(run(report)) == reference_bits
        assert report["planned_bytes"] <= report["available_bytes"]
        blocks.add(report["genes_per_block"])
    assert min(blocks) < 40 and len(blocks) >= 2


_TWO_GPU_SCRIPT = """
import hashlib, json, sys
import numpy as np, torch
import tenex.multivariate as mv

def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

counts = np.random.default_rng(3).poisson(3.0, (40, 60, 12)).astype(np.int32)
sources = [0, 1, 2, 5]
out = {"current": [], "p": []}
correlation = None
for device in json.loads(sys.argv[1]):
    result = mv.multivariate_gaussian_te(counts, sources, p_values=True, n_components=3, device=device)
    out["current"].append(torch.cuda.current_device())
    out["p"].append(digest(result.p_values))
    correlation = result.partial_correlation
rows = mv._default_pca_rows(40 * 60)
p = mv._multivariate_gaussian_p_values(torch.from_numpy(counts), tuple(sources),
                                       torch.from_numpy(correlation.astype(np.float64)), tau=1, burn_in=0,
                                       half_life=None, n_components=3, pca_rows=rows, batch_cells=None,
                                       dev=torch.device("cpu"))
out["cpu"] = digest(p.numpy())
print(json.dumps(out))
"""


@pytest.mark.cuda
def test_p_values_on_a_second_gpu_while_the_first_is_current():
    """A call on cuda:1 while cuda:0 is current runs every kernel on cuda:1 (the calls in a process alternate between
    the GPUs) and leaves cuda:0 current; a process that sees only the second GPU gives the same bits; every result has
    the bits of the CPU module. New processes run the calls (a kernel on the wrong device would end the context)."""
    import json
    import os
    import subprocess
    import sys
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        pytest.skip("two CUDA devices required")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    second = visible.split(",")[1].strip() if visible else "1"

    def run(sequence, devices=None):
        env = dict(os.environ)
        if devices is not None:
            env["CUDA_VISIBLE_DEVICES"] = devices
        done = subprocess.run([sys.executable, "-c", _TWO_GPU_SCRIPT, json.dumps(sequence)], capture_output=True,
                              text=True, timeout=600, env=env)
        assert done.returncode == 0, done.stderr[-2000:]
        return json.loads(done.stdout.strip().splitlines()[-1])

    both = run([1, 0, 1, 1])
    assert both["current"] == [0, 0, 0, 0]
    assert set(both["p"]) == {both["cpu"]}
    alone = run([0, 0], devices=second)
    assert set(alone["p"]) == {both["cpu"]} and alone["cpu"] == both["cpu"]


_FILL_SCRIPT = """
import json, sys
import numpy as np, torch
import tenex.multivariate as mv

counts = np.random.default_rng(4).poisson(2.0, (2, 1500, 1500)).astype(np.int32)
sources = list(range(60))
if sys.argv[1] == "least":
    plan = mv._p_value_shape(torch.from_numpy(counts), len(sources), tau=1, burn_in=0, n_components=0,
                             pca_rows=torch.empty(0, dtype=torch.int64), batch_cells=None, dev=torch.device("cuda", 0),
                             held=len(sources) * 1500 * 8)
    print(json.dumps({"least": plan["least_bytes"]}))
    raise SystemExit
leave = int(sys.argv[1])
free = torch.cuda.mem_get_info(0)[0]
filler = torch.empty(max(0, free - leave), dtype=torch.uint8, device=0)
calls = []
real = mv.selected_aot

class Spy:
    def __init__(self, module):
        self._module = module

    def __getattr__(self, name):
        if name == "multivariate":
            calls.append(name)
        return getattr(self._module, name)

mv.selected_aot = lambda *args, **kwargs: Spy(real(*args, **kwargs))
try:
    mv.multivariate_gaussian_te(counts, sources, p_values=True, device=0)
    outcome = "ran"
except ValueError as error:
    outcome = "p_values refused" if "TNX-mGTE p-values" in str(error) else "scores refused"
print(json.dumps({"outcome": outcome, "scores": len(calls)}))
"""


@pytest.mark.cuda
def test_the_p_values_refuse_before_the_scores_on_a_nearly_full_device():
    """The first call of a process makes the setup that its scores keep (their kernels and a cuBLAS handle with its
    workspace) before the plan of its p-values reads the free memory: with a device filled to a little more than the
    least unit of the p-values, a call refuses before its scores (no native scores run) or runs both stages, never
    the scores and then a refusal of the p-values. New processes run the calls (the first call of each)."""
    import json
    import os
    import subprocess
    import sys
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")

    def run(argument):
        done = subprocess.run([sys.executable, "-c", _FILL_SCRIPT, str(argument)], capture_output=True, text=True,
                              timeout=600, env=dict(os.environ))
        assert done.returncode == 0, done.stderr[-2000:]
        return json.loads(done.stdout.strip().splitlines()[-1])

    least = run("least")["least"]
    mib = 1 << 20
    outcomes = [run(least + extra * mib) for extra in (8, 30, 50, 90, 400)]
    for outcome in outcomes:
        assert outcome["outcome"] != "p_values refused" or outcome["scores"] == 0, outcomes
    assert outcomes[-1]["outcome"] == "ran", outcomes
    assert any(outcome["outcome"] != "ran" for outcome in outcomes), outcomes


def test_flags_accept_numpy_bools():
    counts = np.ones((2, 6, 3), dtype=np.int32)
    with pytest.raises(TypeError, match="p_values must be a bool"):
        mv.multivariate_gaussian_te(counts, [0], p_values="yes", device="cpu")
    with pytest.raises(ValueError, match="requires a CUDA device"):
        mv.multivariate_gaussian_te(counts, [0], p_values=np.True_, deconvolve=np.False_, exact_form=np.False_,
                                    device="cpu")

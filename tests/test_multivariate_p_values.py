"""Compare TNX-mGTE p-values with direct NumPy regressions and check memory plans on CPU and CUDA."""

import hashlib
import math

import numpy as np
import pytest
import torch
from scipy.special import stdtr

import tenex.multivariate as mv
from tenex.gaussian_te import SMALLEST_P_VALUE


def _standardize(v):
    mean = v.mean(axis=1, keepdims=True)
    sd = v.std(axis=1, keepdims=True)
    return np.where(sd > 0, (v - mean) / np.where(sd > 0, sd, 1.0), 0.0)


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
              report=None):
    pca_rows = torch.from_numpy(np.asarray(rows, dtype=np.int64)) if n_components else torch.empty(0, dtype=torch.int64)
    return mv._multivariate_gaussian_p_values(
        torch.from_numpy(np.ascontiguousarray(counts)), tuple(sources), torch.from_numpy(np.asarray(r, np.float64)),
        tau=tau, burn_in=0, half_life=half_life, n_components=n_components, pca_rows=pca_rows,
        batch_cells=batch_cells, dev=torch.device("cpu"), plan_report=report).numpy()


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
        captured = {}
        original = mv._target_fits

        def spy(*args, **kwargs):
            captured.update(original(*args, **kwargs))
            return captured

        mv._target_fits = spy
        try:
            if kept:
                r, expected = _reference(counts, sources)
                got = _p_values(counts, sources, r)
            else:
                # As a target, gene 1 would have its identical copy as a predictor
                # alongside its own history. Fit the unique genes and restore both
                # axes before testing TENEX on the original, singular design.
                r, _ = _reference(np.delete(counts, 1, axis=2), list(range(n_tf - 1)))
                r = np.insert(r, 1, r[:, 0], axis=1)
                r = np.insert(r, 1, 0.0, axis=0)
                got = _p_values(counts, sources, r)
        finally:
            mv._target_fits = original
        driven = slice(n_tf, 2 * n_tf)
        tested = captured["tested"].T.numpy()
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
    """The canonical blocks follow from the shape only: every available memory (all, some or none of the blocks of
    cells keeping their series) gives the same bits (sha256), and they agree with explicit regressions; a memory below
    one block refuses before any work. Six cells take the Bartlett spectra in blocks of genes."""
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
    pca_rows = torch.from_numpy(np.asarray(rows, dtype=np.int64)) if n_components else torch.empty(0, dtype=torch.int64)

    def run(report=None):
        return mv._multivariate_gaussian_p_values(
            torch.from_numpy(np.ascontiguousarray(counts)), tuple(sources), torch.from_numpy(r),
            tau=1, burn_in=0, half_life=half_life, n_components=n_components, pca_rows=pca_rows, batch_cells=None,
            dev=torch.device(device), plan_report=report).cpu().numpy()

    saved = mv._BLOCK_ELEMENTS
    try:
        # blocks of 3 to 4 cells (500 to 735 values of a cell) and, for six cells, of single genes of the spectra
        mv._BLOCK_ELEMENTS = 4 * 50 * 10
        whole = {}
        reference_bits = run(whole)
        block = whole["cells_per_block"]
        assert 1 < block < cells and whole["cell_blocks"] == -(-cells // block) and whole["cached"]
        if cells < 20:
            assert whole["genes_per_block"] < 10
        np.testing.assert_allclose(np.log(reference_bits), np.log(expected), rtol=0, atol=1e-9)
        digests = {_digest(reference_bits)}
        cached_seen = {whole["cached_blocks"]}
        # from the plan of all blocks down to the least unit, in steps smaller than the series of one block
        for step in range(1, 60):
            mv._AVAILABLE_BYTES = whole["planned_bytes"] - step * whole["planned_bytes"] // 60
            report = {}
            try:
                got = run(report)
            except ValueError:
                break
            assert report["planned_bytes"] <= mv._AVAILABLE_BYTES
            assert (report["cells_per_block"], report["genes_per_block"], report["targets_per_block"]) == (
                whole["cells_per_block"], whole["genes_per_block"], whole["targets_per_block"])
            cached_seen.add(report["cached_blocks"])
            digests.add(_digest(got))
        assert len(digests) == 1
        assert 0 in cached_seen and len(cached_seen) >= 2
        mv._AVAILABLE_BYTES = 1000
        with pytest.raises(ValueError, match="TNX-mGTE p-values"):
            run()
    finally:
        mv._AVAILABLE_BYTES = None
        mv._BLOCK_ELEMENTS = saved


def test_batch_cells_sets_the_blocks_of_cells():
    rng = np.random.default_rng(10)
    lat, to_counts = _ar_counts(rng, 30, 50, 10)
    counts = to_counts(lat)
    sources = [0, 1, 2]
    rows = mv._default_pca_rows(30 * 50).numpy()
    r, expected = _reference(counts, sources, n_components=2, rows=rows)
    for k, g in enumerate(sources):
        expected[k, g] = 1.0
    report = {}
    got = _p_values(counts, sources, r, n_components=2, rows=rows, batch_cells=7, report=report)
    assert report["cells_per_block"] == 7 and report["cell_blocks"] == 5
    np.testing.assert_allclose(np.log(got), np.log(expected), rtol=0, atol=1e-10)


def test_flags_accept_numpy_bools():
    counts = np.ones((2, 6, 3), dtype=np.int32)
    with pytest.raises(TypeError, match="p_values must be a bool"):
        mv.multivariate_gaussian_te(counts, [0], p_values="yes", device="cpu")
    with pytest.raises(ValueError, match="requires a CUDA device"):
        mv.multivariate_gaussian_te(counts, [0], p_values=np.True_, deconvolve=np.False_, exact_form=np.False_,
                                    device="cpu")

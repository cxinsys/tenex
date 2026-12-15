"""The streamed pooled surrogate test (store in host memory, read back in tiles; pooled counts by ranking the
nulls against the sorted observed z of each stratum; BH cutoff from histograms of the p-value bits) gives the
outputs of the in-memory path bit for bit, for any tile size and stratum grouping."""
import numpy as np
import pytest
import torch

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _data(n, T, seed):
    rng = np.random.default_rng(seed)
    x = rng.gamma(0.6, 1.0, size=(n, T)).astype(np.float32)
    x[rng.random((n, T)) < 0.6] = 0.0
    for g in range(1, n, 3):
        x[g, 1:] += 0.8 * x[g - 1, :-1]
    return x


# The test hooks (tenex._hooks) of the routes of the pooled test, all unset before each run.
SWITCHES = ("native_pooled_streamed", "native_pooled_tile_pairs", "native_pooled_group_bytes", "native_bh",
            "native_pooled_store", "native_pooled_counters", "native_pooled_buckets", "native_pooled_staged_sort",
            "native_pooled_staged_items", "native_pooled_ring", "native_pooled_recompute_rank",
            "native_pooled_recompute_select", "native_pooled_block_pairs", "native_pooled_statistics_gather",
            "native_pooled_stored_surrogates")


def _run(data, switches, **kw):
    from tenex import _hooks
    from tenex.native import _run_native_pipeline
    names = [f"g{i}" for i in range(data.shape[0])]
    with _hooks.override(**{**dict.fromkeys(SWITCHES), **switches}):
        return _run_native_pipeline(data, names, kw.pop("sources", None), device=0,
                                    return_te=kw.pop("return_te", True), infer_network=True, **kw)


def _same(a, b):
    for key in ("matrix", "mean_surrogate_te", "std_surrogate_te", "effective_te", "p_values"):
        x = np.asarray(getattr(a, key).cpu() if isinstance(getattr(a, key), torch.Tensor) else getattr(a, key))
        y = np.asarray(getattr(b, key).cpu() if isinstance(getattr(b, key), torch.Tensor) else getattr(b, key))
        assert x.dtype == y.dtype and x.shape == y.shape, key
        assert np.array_equal(x.view(np.uint32), y.view(np.uint32)), key
    for key in ("edge_sources", "edge_targets", "edge_scores"):
        assert np.array_equal(np.asarray(getattr(a, key)), np.asarray(getattr(b, key))), key


_SOURCES = ["g0", "g3", "g5", "g8", "g13", "g21"]


@cuda
@pytest.mark.slow
@pytest.mark.parametrize("series", ["one", "two"])
@pytest.mark.parametrize("fdr, dpi, sources, n_surrogates", [
    (0.5, True, None, 5), (0.5, True, _SOURCES, 20), (0.99, True, None, 20), (0.99, True, _SOURCES, 5),
    (0.5, False, None, 5), (0.5, False, _SOURCES, 20), (0.01, True, None, 20), (0.01, True, _SOURCES, 5)])
def test_streamed_equals_in_memory(fdr, dpi, sources, n_surrogates, series):
    data = _data(40, 700, seed=n_surrogates)
    kw = dict(n_surrogates=n_surrogates, fdr=fdr, dpi=dpi, sources=sources, n_strata=4, min_distinct=3)
    if series == "two":
        kw["segments"] = [0, 350]
    # The pooled null of one series takes the symmetric guard (the default mirror shift), which standardizes every
    # surrogate value of a pair with the others at once; two series rotate their sources without it.
    guarded = series == "one"
    reference = _run(data, {"native_pooled_streamed": "0"}, **dict(kw))
    assert reference.timings.get("pooled_streamed", 0.0) == 0.0
    for env in ({"native_pooled_streamed": "1", "native_pooled_store": "host"},
                {"native_pooled_streamed": "1", "native_pooled_store": "host",
                 "native_pooled_tile_pairs": "97", "native_pooled_group_bytes": "1"},
                {"native_pooled_streamed": "1", "native_pooled_store": "recompute"},
                {"native_pooled_streamed": "1", "native_pooled_store": "recompute",
                 "native_pooled_tile_pairs": "97", "native_pooled_group_bytes": "1"},
                {"native_pooled_streamed": "1", "native_pooled_store": "host",
                 "native_pooled_counters": "64", "native_pooled_group_bytes": "1"},
                {"native_pooled_streamed": "1", "native_pooled_store": "recompute",
                 "native_pooled_counters": "64", "native_pooled_tile_pairs": "211"},
                {"native_pooled_streamed": "1", "native_pooled_store": "host",
                 "native_pooled_buckets": "0", "native_pooled_ring": "0"},
                {"native_pooled_streamed": "1", "native_pooled_store": "host",
                 "native_pooled_buckets": "0", "native_pooled_tile_pairs": "131"},
                {"native_pooled_streamed": "1", "native_pooled_store": "host",
                 "native_pooled_staged_sort": "1", "native_pooled_staged_items": "7"},
                {"native_pooled_streamed": "1", "native_pooled_store": "recompute",
                 "native_pooled_staged_sort": "1", "native_pooled_staged_items": "50",
                 "native_pooled_tile_pairs": "97"},
                {"native_pooled_streamed": "1", "native_pooled_store": "recompute",
                 "native_pooled_recompute_rank": "tiles", "native_pooled_tile_pairs": "97",
                 "native_pooled_group_bytes": "1"},
                {"native_pooled_streamed": "1", "native_pooled_store": "recompute",
                 "native_pooled_recompute_select": "0", "native_pooled_block_pairs": "100",
                 "native_pooled_group_bytes": "1"},
                {"native_pooled_streamed": "1", "native_pooled_store": "recompute",
                 "native_pooled_buckets": "0", "native_pooled_block_pairs": "50",
                 "native_pooled_group_bytes": "1"},
                {"native_pooled_streamed": "1", "native_pooled_store": "recompute",
                 "native_pooled_statistics_gather": "1", "native_pooled_tile_pairs": "97",
                 "native_pooled_block_pairs": "200"},
                {"native_pooled_streamed": "1", "native_pooled_store": "recompute",
                 "native_pooled_stored_surrogates": "2", "native_pooled_tile_pairs": "97",
                 "native_pooled_block_pairs": "200", "native_pooled_group_bytes": "1"},
                {"native_pooled_streamed": "1", "native_pooled_store": "recompute",
                 "native_pooled_stored_surrogates": "100"}):
        streamed = _run(data, env, **dict(kw))
        assert streamed.timings.get("pooled_streamed", 0.0) == 1.0
        # One group of strata unless the group size is forced down (then one group per stratum).
        groups = 4.0 if env.get("native_pooled_group_bytes") == "1" else 1.0
        assert streamed.timings.get("pooled_groups", 0.0) == groups
        assert streamed.timings.get("pooled_rank_merge", 0.0) == (
            0.0 if env.get("native_pooled_buckets") == "0" else 1.0)
        assert streamed.timings.get("pooled_staged_sort", 0.0) == (
            1.0 if env.get("native_pooled_staged_sort") == "1" else streamed.timings.get("pooled_staged_sort", 0.0))
        # Recomputation stores nothing: by classes for all pairs, from full surrogate passes for a source subset
        # (every tile takes its pairs out of each pass, and the ranking sweeps over the tiles). Under the symmetric
        # guard the recomputation by classes ranks over the tiles (every surrogate of a pair at once).
        expected = 1.0 if env["native_pooled_store"] == "recompute" else 0.0
        assert streamed.timings.get("pooled_recompute", 0.0) == expected
        by_passes = expected and sources is not None
        assert streamed.timings.get("pooled_recompute_passes", 0.0) == (1.0 if by_passes else 0.0)
        if by_passes:
            n_pairs = (data.shape[0] if sources is None else len(sources)) * (data.shape[0] - 1)
            tile = min(n_pairs, int(env.get("native_pooled_tile_pairs", n_pairs)))
            n_tiles = -(-n_pairs // tile)
            assert streamed.timings.get("pooled_block_ranking", 0.0) == 0.0
            assert streamed.timings.get("pooled_ranking_passes", 0.0) == n_surrogates * n_tiles * groups
        elif expected:
            # Ranking by blocks recomputes every pair once over all groups when the strata of single genes select
            # the pairs of each group; the tiles (and blocks without the selection) recompute all pairs per group.
            blocks = not guarded and env.get("native_pooled_recompute_rank") != "tiles"
            assert streamed.timings.get("pooled_block_ranking", 0.0) == (1.0 if blocks else 0.0)
            selected = blocks and env.get("native_pooled_recompute_select") != "0"
            assert streamed.timings.get("pooled_recompute_selection", 0.0) == (1.0 if selected else 0.0)
            stored = min(n_surrogates, int(env.get("native_pooled_stored_surrogates", "0"))) if blocks else 0
            assert streamed.timings.get("pooled_stored_surrogates", 0.0) == stored
            passes = (n_surrogates - stored) * (1.0 if selected else groups)
            assert streamed.timings.get("pooled_ranking_passes", 0.0) == pytest.approx(passes, rel=1e-9, abs=1e-12)
        _same(reference, streamed)


@cuda
def test_guarded_recomputation_passes_do_not_grow_with_the_tiles():
    """One series without a host store (the symmetric guard): the ranking recomputes the surrogates of each tile for
    its targets by classes, S passes over all pairs for each sweep whatever the number of tiles, with the outputs of
    the in-memory path."""
    n, S = 40, 12
    data = _data(n, 700, seed=9)
    kw = dict(n_surrogates=S, fdr=0.5, dpi=False, n_strata=4, min_distinct=3)
    reference = _run(data, {"native_pooled_streamed": "0"}, **dict(kw))
    n_pairs = n * (n - 1)
    for tiles in (1, 20):
        env = {"native_pooled_streamed": "1", "native_pooled_store": "recompute",
               "native_pooled_tile_pairs": str(-(-n_pairs // tiles))}
        streamed = _run(data, env, **dict(kw))
        t = streamed.timings
        assert t["pooled_streamed"] == 1.0 and t["pooled_recompute"] == 1.0
        assert t.get("pooled_recompute_passes", 0.0) == 0.0 and t["pooled_block_ranking"] == 0.0
        assert t["pooled_statistics_tile"] == -(-n_pairs // tiles)
        assert t["pooled_ranking_passes"] == S * t["pooled_groups"]
        _same(reference, streamed)


@cuda
@pytest.mark.parametrize("store", ["host", "recompute"])
@pytest.mark.parametrize("dpi", [True, False])
def test_streamed_edges_without_dense_outputs(store, dpi):
    # Without the dense outputs the streamed test keeps no host mean or std; the edges are those of the
    # in-memory path.
    data = _data(40, 700, seed=3)
    kw = dict(n_surrogates=10, fdr=0.5, dpi=dpi, n_strata=4, min_distinct=3)
    reference = _run(data, {"native_pooled_streamed": "0"}, **dict(kw))
    streamed = _run(data, {"native_pooled_streamed": "1", "native_pooled_store": store},
                    return_te=False, **dict(kw))
    assert streamed.timings.get("pooled_streamed", 0.0) == 1.0
    assert len(reference.edge_scores) > 0
    for key in ("edge_sources", "edge_targets", "edge_scores"):
        x = np.asarray(getattr(reference, key))
        y = np.asarray(getattr(streamed, key))
        assert x.dtype == y.dtype and np.array_equal(x.view(np.uint32) if x.dtype == np.float32 else x,
                                                     y.view(np.uint32) if y.dtype == np.float32 else y), key


@cuda
@pytest.mark.parametrize("fdr", [0.01, 0.2, 0.5, 0.99, 1.0])
def test_histogram_bh_equals_sorted_bh(fdr):
    data = _data(36, 500, seed=7)
    kw = dict(n_surrogates=12, fdr=fdr, dpi=False, n_strata=3, min_distinct=3)
    reference = _run(data, {"native_pooled_streamed": "0"}, **dict(kw))
    histogram = _run(data, {"native_pooled_streamed": "0", "native_bh": "histogram"},
                     **dict(kw))
    _same(reference, histogram)


@cuda
@pytest.mark.parametrize("fdr", [0.01, 0.3, 1.0])
def test_histogram_bh_without_surrogates(fdr):
    data = _data(50, 400, seed=11)
    kw = dict(n_surrogates=0, fdr=fdr, dpi=True)
    reference = _run(data, {}, **dict(kw))
    histogram = _run(data, {"native_bh": "histogram"}, **dict(kw))
    for key in ("edge_sources", "edge_targets", "edge_scores"):
        assert np.array_equal(np.asarray(getattr(reference, key)), np.asarray(getattr(histogram, key))), key

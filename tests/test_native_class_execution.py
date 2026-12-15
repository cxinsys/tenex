"""The class execution of the native histogram TE gives the bits of the established single launch."""

import importlib.util

import numpy as np
import pytest

from tenex import _hooks

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or importlib.util.find_spec("tenex._ext.native_pipeline") is None,
    reason="the native CUDA extension is not installed",
)


def _sparse(seed=11, n=96, t=1200, zeros=0.85):
    """Counts with mostly zeros, as in scRNA-seq, so that most samples fall in each gene's dominant bin."""
    rng = np.random.default_rng(seed)
    data = rng.lognormal(0.0, 1.0, size=(n, t)).astype(np.float32)
    data[rng.random(data.shape) < zeros] = 0.0
    data[:, ::7] += rng.lognormal(0.0, 0.5, size=(n, data[:, ::7].shape[1])).astype(np.float32)
    return np.ascontiguousarray(data)


def _run(mode, data, sources=None, *, devices=None, env=None, **options):
    from tenex.native import _run_native_pipeline, _run_native_te_multi

    names = np.array([f"g{i}" for i in range(data.shape[0])])
    switches = dict(env or {}, histogram_te="established" if mode == "established" else None)
    with _hooks.override(**switches):
        if devices is None:
            return _run_native_pipeline(data, names, sources, device=0, return_te=True, return_bins=True,
                                       infer_network=False, **options)
        return _run_native_te_multi(data, names, sources, devices=devices, return_bins=True, **options)


def _assert_same(a, b):
    assert a.timings["te_class_execution"] == 0.0 and b.timings["te_class_execution"] == 1.0
    x = np.asarray(a.matrix, dtype=np.float32)
    y = np.asarray(b.matrix, dtype=np.float32)
    assert np.array_equal(x.view(np.uint32), y.view(np.uint32))
    np.testing.assert_array_equal(np.asarray(a.bin_arrs), np.asarray(b.bin_arrs))


# The default (two-sided class_masked_te_kernel from 16,384 samples on, class_te_kernel below) and every forced choice.
_KERNELS = [{}, {"histogram_class_kernel": "masked", "histogram_two_sided": "0"},
            {"histogram_class_kernel": "class"},
            {"histogram_class_kernel": "masked", "histogram_two_sided": "1"}]


@pytest.mark.parametrize("kernel", _KERNELS)
@pytest.mark.parametrize("options", [
    {},
    {"tau": 2},
    {"bin_max_fix": 6},
    {"binning_method": "FSBW-B"},           # three components for each time step
    {"binning_method": "FSBN", "num_bins": 40, "coarsening": False},
    {"binning_method": "FSBW", "kp": 0.1},  # many raw bins, coarsened: not the full order
])
def test_class_execution_matches_established_kernels(options, kernel):
    data = _sparse()
    _assert_same(_run("established", data, **options),
                 _run("class", data, env=kernel, **options))


@pytest.mark.parametrize("kernel", _KERNELS)
@pytest.mark.parametrize("t", [100, 300, 2000, 17000])
def test_class_execution_block_sizes(kernel, t):
    """Replayed blocks of 128 to 1024 threads (the block follows the series length)."""
    data = _sparse(seed=7, t=t)
    _assert_same(_run("established", data), _run("class", data, env=kernel))


@pytest.mark.parametrize("kernel", _KERNELS)
def test_class_execution_source_filter(kernel):
    data = _sparse(seed=3)
    names = np.array([f"g{i}" for i in range(data.shape[0])])
    sources = names[::5]
    _assert_same(_run("established", data, sources),
                 _run("class", data, sources, env=kernel))


@pytest.mark.parametrize("kernel", _KERNELS)
@pytest.mark.parametrize("bound", ["0", "0.01", "100000"])
def test_class_execution_does_not_depend_on_the_list_bound(bound, kernel):
    data = _sparse(seed=5)
    reference = _run("established", data)
    _assert_same(reference, _run("class", data, env=dict(kernel, histogram_list_bound_mb=bound)))


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="two CUDA devices required")
def test_class_execution_multi_gpu():
    data = _sparse(seed=9)
    _assert_same(_run("established", data, devices=[0, 1]),
                 _run("class", data, devices=[0, 1]))


def test_returned_bins_use_the_narrowest_exact_type():
    data = _sparse(seed=13, n=24, t=600)
    result = _run("class", data)
    bins = np.asarray(result.bin_arrs)
    assert bins.dtype == np.uint8 and bins.shape == (24, 600, 1)
    many = _run("class", np.random.default_rng(2).standard_normal((12, 6000)).astype(np.float32),
               binning_method="FSBN", num_bins=400, coarsening=False)
    many_bins = np.asarray(many.bin_arrs)
    assert many_bins.dtype == np.uint16 and int(many_bins.max()) == int(many.bin_max) - 1 >= 255


def _mixed(seed=17, n=40, t=1500, wide=6):
    """Sparse counts of a few distinct values next to a few genes of continuous values: binned without coarsening,
    the pairs among the continuous genes need more shared memory than a block offers, the others fit (a mixed plan
    of shared- and global-memory pairs)."""
    data = np.minimum(np.round(_sparse(seed=seed, n=n, t=t)), 8.0)
    rng = np.random.default_rng(seed + 1)
    data[:wide] = rng.lognormal(0.0, 1.0, size=(wide, t))
    data[1:wide:2] *= rng.random((len(range(1, wide, 2)), t)) < 0.4
    return np.ascontiguousarray(data, dtype=np.float32)


_WIDE = {"binning_method": "FSBW", "kp": 0.1, "coarsening": False}


def _assert_mixed(reference, result):
    _assert_same(reference, result)
    assert result.global_memory_pairs > 0 and result.shared_memory_pairs > 0
    assert (result.global_memory_pairs, result.shared_memory_pairs) == \
        (reference.global_memory_pairs, reference.shared_memory_pairs)


@pytest.mark.parametrize("two_sided", [False, True])
@pytest.mark.parametrize("kernel", [None, "class", "masked", "global"])
@pytest.mark.parametrize("t", [120, 300, 1500])
def test_mixed_plan_classes_match_established_kernels(kernel, t, two_sided):
    """The class execution of a mixed plan (shared-memory pairs replaying adaptive_te_kernel, global-memory pairs
    replaying exact_gmem_te_kernel) gives the bits of the established kernels with every kernel choice."""
    data = _mixed(t=t)
    env = {} if kernel is None else {"histogram_mixed_kernel": kernel}
    env["histogram_two_sided"] = "1" if two_sided else "0"
    _assert_mixed(_run("established", data, **_WIDE),
                  _run("class", data, env=env, **_WIDE))


@pytest.mark.parametrize("options", [{"tau": 2}, {"tau": 3}, {"kp": 0.05}])
@pytest.mark.parametrize("kernel", [None, "global"])
def test_mixed_plan_classes_options(options, kernel):
    data = _mixed(seed=23, t=900)
    merged = dict(_WIDE, **options)
    env = {} if kernel is None else {"histogram_mixed_kernel": kernel}
    _assert_mixed(_run("established", data, **merged),
                  _run("class", data, env=env, **merged))


@pytest.mark.parametrize("bound", ["0", "0.01"])
@pytest.mark.parametrize("kernel", [None, "masked", "global"])
def test_mixed_plan_classes_source_filter_and_list_bound(bound, kernel):
    data = _mixed(seed=29, t=700)
    names = np.array([f"g{i}" for i in range(data.shape[0])])
    env = {"histogram_list_bound_mb": bound}
    if kernel is not None:
        env["histogram_mixed_kernel"] = kernel
    for sources in (names[::3], names[[1, 0, 7, 3, 30]]):
        _assert_mixed(_run("established", data, sources, **_WIDE),
                      _run("class", data, sources, env=env, **_WIDE))


def test_mixed_plan_classes_all_pairs_in_global_memory():
    """Continuous values with many bins: every pair is a global-memory pair, most targets keep all rows."""
    data = np.random.default_rng(31).standard_normal((10, 800)).astype(np.float32)
    reference = _run("established", data, binning_method="FSBN", num_bins=48, coarsening=False)
    result = _run("class", data, binning_method="FSBN", num_bins=48, coarsening=False)
    _assert_same(reference, result)
    assert result.shared_memory_pairs == 0 and result.global_memory_pairs == 10 * 9


def _many_bins(seed=43, n=24, t=1500, wide=5):
    """Sparse counts next to a few genes of uniform values: with 170 equal-width bins (FSBN, no coarsening) the
    uniform genes occupy all 170, so b_max^2 int32 counters (115,600 bytes) exceed the shared memory of a block on
    every supported GPU, and the other genes keep few bins (a mixed plan)."""
    data = np.minimum(np.round(_sparse(seed=seed, n=n, t=t)), 8.0)
    rng = np.random.default_rng(seed + 1)
    data[:wide] = rng.random((wide, t))
    data[1:wide:2] *= rng.random((len(range(1, wide, 2)), t)) < 0.5
    return np.ascontiguousarray(data, dtype=np.float32)


_MANY = {"binning_method": "FSBN", "num_bins": 170, "coarsening": False}


@pytest.mark.parametrize("two_sided", [False, True])
@pytest.mark.parametrize("kernel", [None, "class", "masked", "global"])
@pytest.mark.parametrize("options", [{}, {"tau": 2}])
def test_mixed_plan_classes_with_more_bins_than_shared_counters(kernel, two_sided, options):
    """b_max between 160 and 181: the target pair counts of the class preparation exceed the shared memory of a
    block and are counted in global memory, and the classes whose layout does not fit run in a global workspace;
    the bits are those of the established kernels."""
    data = _many_bins()
    env = {} if kernel is None else {"histogram_mixed_kernel": kernel}
    env["histogram_two_sided"] = "1" if two_sided else "0"
    merged = dict(_MANY, **options)
    reference = _run("established", data, **merged)
    result = _run("class", data, env=env, **merged)
    assert 160 <= result.bin_max <= 181
    _assert_mixed(reference, result)


@pytest.mark.parametrize("two_sided", [False, True])
@pytest.mark.parametrize("kernel", [None, "class", "masked", "global"])
@pytest.mark.parametrize("num_bins", [182, 240, 255])
def test_mixed_plan_classes_up_to_255_bins(kernel, two_sided, num_bins):
    """182 to 255 bins (8-bit bins): occupied rows and row slots in uint16; class_te_kernel only for targets with at
    most 181 bins, whatever the forced kernel; the bits are those of the established kernels."""
    data = _many_bins(t=3000)
    env = {} if kernel is None else {"histogram_mixed_kernel": kernel}
    env["histogram_two_sided"] = "1" if two_sided else "0"
    options = dict(_MANY, num_bins=num_bins)
    reference = _run("established", data, **options)
    result = _run("class", data, env=env, **options)
    assert 182 <= result.bin_max <= 255
    _assert_mixed(reference, result)


def test_classes_with_more_bins_than_shared_counters_all_global():
    data = np.random.default_rng(47).random((8, 1200)).astype(np.float32)
    reference = _run("established", data, **_MANY)
    result = _run("class", data, **_MANY)
    assert 160 <= result.bin_max <= 181
    _assert_same(reference, result)
    assert result.shared_memory_pairs == 0 and result.global_memory_pairs == 8 * 7


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="two CUDA devices required")
def test_mixed_plan_classes_multi_gpu():
    data = _mixed(seed=37, t=900)
    _assert_same(_run("established", data, devices=[0, 1], **_WIDE),
                 _run("class", data, devices=[0, 1], **_WIDE))


@pytest.mark.parametrize("env", [
    {"native_pooled_streamed": "0"},
    {"native_pooled_streamed": "1", "native_pooled_store": "host"},
    {"native_pooled_streamed": "1", "native_pooled_store": "recompute",
     "native_pooled_tile_pairs": "117"},
])
def test_mixed_plan_classes_pooled_surrogate_test(env):
    """Every surrogate pass of a mixed plan runs by classes; the statistics, p-values and edges are those of the
    established kernels (recomputed surrogate tiles included)."""
    from tenex.native import _run_native_pipeline

    data = _mixed(seed=41, n=30, t=600)
    names = [f"g{i}" for i in range(data.shape[0])]
    options = dict(_WIDE, n_surrogates=6, fdr=0.5, dpi=True, n_strata=3, min_distinct=3)
    results = []
    for mode, extra in (("established", {"native_pooled_streamed": "0"}), ("class", env)):
        switches = dict(histogram_te="established" if mode == "established" else None, native_pooled_streamed=None,
                        native_pooled_store=None, native_pooled_tile_pairs=None)
        with _hooks.override(**dict(switches, **extra)):
            results.append(_run_native_pipeline(data, names, None, device=0, return_te=True, infer_network=True,
                                                **options))
    reference, result = results
    assert reference.timings["te_class_execution"] == 0.0 and result.timings["te_class_execution"] == 1.0
    expected = 1.0 if env.get("native_pooled_store") == "recompute" else 0.0
    assert result.timings.get("pooled_recompute", 0.0) == expected
    for key in ("matrix", "mean_surrogate_te", "std_surrogate_te", "effective_te", "p_values"):
        x = getattr(reference, key)
        y = getattr(result, key)
        x = np.asarray(x.cpu() if isinstance(x, torch.Tensor) else x, dtype=np.float32)
        y = np.asarray(y.cpu() if isinstance(y, torch.Tensor) else y, dtype=np.float32)
        assert np.array_equal(x.view(np.uint32), y.view(np.uint32)), key
    for key in ("edge_sources", "edge_targets", "edge_scores"):
        assert np.array_equal(np.asarray(getattr(reference, key)), np.asarray(getattr(result, key))), key


def _short(seed=53, n=40, t=459):
    """Fewer samples than the 1,024 threads of the global-memory block (the adaptive block has 512), so that a pair
    replayed by the block of the shared-memory kernel and the same pair replayed by the block of the global-memory
    kernel would sum its TE terms in different orders; a few genes of uniform values occupy every bin."""
    data = _sparse(seed=seed, n=n, t=t, zeros=0.7)
    data[:6] = np.random.default_rng(seed + 1).random((6, t))
    return np.ascontiguousarray(data, dtype=np.float32)


@pytest.mark.parametrize("limit", ["65536", "49152"])
@pytest.mark.parametrize("mode", ["class", "established"])
@pytest.mark.parametrize("options", [
    {"binning_method": "FSBW", "kp": 0.1, "coarsening": False},      # mixed plan, pairs up to 99 KB replayed alike
    {"binning_method": "FSBN", "num_bins": 28, "coarsening": False},  # Full-SMEM layout above 64 KB
])
def test_order_does_not_depend_on_the_shared_memory_of_the_gpu(limit, mode, options):
    """The plan (Full-SMEM or Adaptive-SMEM layout, and which pairs replay the shared- or the global-memory block)
    follows kOrderSharedBytes (99 KB): a GPU with less shared memory (the test hook shared_memory_limit) keeps the
    counts of such pairs in global memory with the same order, through the class execution and the established
    kernels."""
    data = _short()
    reference = _run("class", data, **options)
    with _hooks.override(shared_memory_limit=limit):
        result = _run(mode, data, **options)
    x = np.asarray(reference.matrix, dtype=np.float32)
    y = np.asarray(result.matrix, dtype=np.float32)
    assert np.array_equal(x.view(np.uint32), y.view(np.uint32))
    np.testing.assert_array_equal(np.asarray(reference.bin_arrs), np.asarray(result.bin_arrs))
    assert (reference.shared_memory_pairs, reference.global_memory_pairs) == \
        (result.shared_memory_pairs, result.global_memory_pairs)
    if options["binning_method"] == "FSBN":
        assert 25 <= reference.bin_max_alg <= 28     # Full-SMEM layout within 99 KB, above 64 KB

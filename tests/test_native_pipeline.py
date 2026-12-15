from tenex.transferentropy import TransferEntropyEngine as _TransferEntropyEngine
from tenex.inference.netweaver import NetWeaver as _NetWeaver
"""Correctness checks for the opt-in device-resident native pipeline."""

import builtins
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


def _data(seed=7, n=14, t=193):
    rng = np.random.default_rng(seed)
    data = rng.lognormal(0.0, 0.8, size=(n, t)).astype(np.float32)
    data[rng.random(data.shape) < 0.55] = 0.0
    return np.ascontiguousarray(data)


def _canonical_edges(sources, targets, values):
    sources = np.asarray(sources, dtype=np.int64)
    targets = np.asarray(targets, dtype=np.int64)
    values = np.asarray(values)
    order = np.lexsort((targets, sources))
    return np.column_stack((sources[order], targets[order])), values[order]


def test_native_te_matches_established_cuda_path():
    import tenex as tnx

    data = _data()
    names = np.asarray([f"g{i}" for i in range(data.shape[0])])
    reference = _TransferEntropyEngine(data, names).compute(
        backend="torch",
        accelerator="cuda",
        devices=[0],
        binning_backend="cuda",
        coarsening=False,
    )
    native = tnx.native._run_native_pipeline(
        data,
        names,
        device=0,
        coarsening=False,
        dpi=False,
        return_bins=True,
    )

    np.testing.assert_array_equal(native.bin_arrs, np.asarray(reference.bins))
    np.testing.assert_array_equal(native.matrix, reference.matrix)
    assert native.bin_max == reference.bin_max
    assert all(isinstance(value, np.ndarray) for value in (
        native.matrix, native.edge_sources, native.edge_targets, native.edge_scores
    ))


def test_native_bins_match_fasttenet_at_cengen_series_length():
    """The native CUDA reduction must match the actual aligned NumPy path."""
    import tenex as tnx

    rng = np.random.default_rng(20261010)
    data = rng.lognormal(0.1, 1.0, size=(3, 100_955)).astype(np.float32)
    data[0, ::97] = data[0, 0]
    names = np.asarray([f"g{i}" for i in range(data.shape[0])])
    reference = _TransferEntropyEngine(data, names).compute(
        backend="torch",
        accelerator="cuda", devices=[0], binning_backend="numpy",
        coarsening=False,
    )
    native = tnx.native._run_native_pipeline(
        data, names, device=0, coarsening=False, dpi=False, return_bins=True,
    )

    np.testing.assert_array_equal(native.bin_arrs, np.asarray(reference.bins))


def test_native_source_filter_keeps_other_rows_structurally_zero():
    import tenex as tnx

    data = _data(n=11, t=127)
    names = np.asarray([f"g{i}" for i in range(data.shape[0])])
    sources = names[[1, 4, 8]]
    native = tnx.native._run_native_pipeline(
        data,
        names,
        sources,
        device=0,
        coarsening=False,
        dpi=False,
    )
    non_sources = np.setdiff1d(np.arange(len(names)), [1, 4, 8])
    assert np.count_nonzero(native.matrix[non_sources]) == 0
    assert np.all(np.diag(native.matrix) == 0)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="two CUDA devices required")
def test_native_multi_gpu_te_matches_single_gpu_bitwise():
    import tenex as tnx

    data = _data(seed=11, n=13, t=211)
    names = np.asarray([f"g{i}" for i in range(data.shape[0])])
    sources = names[[0, 2, 5, 8, 12]]
    single = tnx.native._run_native_pipeline(
        data,
        names,
        sources,
        device=0,
        coarsening=False,
        infer_network=False,
    )
    multi = tnx.native._run_native_te_multi(
        data,
        names,
        sources,
        devices=[0, 1],
        coarsening=False,
    )

    np.testing.assert_array_equal(multi.matrix, single.matrix)
    assert multi.shared_memory_pairs == single.shared_memory_pairs


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="two CUDA devices required")
@pytest.mark.parametrize("devices", [[0, 1], [1, 0]])
def test_native_multi_gpu_engine_matches_single_gpu_on_the_first_device(devices):
    import tenex as tnx

    data = _data(seed=19, n=61, t=541)
    names = np.asarray([f"g{i}" for i in range(data.shape[0])])
    single_engine = _TransferEntropyEngine(data, names)
    single = single_engine.compute(accelerator="cuda", devices=devices[0])
    multi_engine = _TransferEntropyEngine(data, names)
    multi = multi_engine.compute(accelerator="cuda", devices=devices)

    # The bins are made in blocks of genes on both devices and the TE matrix is assembled on the first device.
    assert multi.matrix_device is not None
    assert multi.matrix_device.device == torch.device("cuda", devices[0])
    assert np.array_equal(np.asarray(multi.matrix).view(np.uint32), np.asarray(single.matrix).view(np.uint32))
    np.testing.assert_array_equal(np.asarray(multi.bins), np.asarray(single.bins))
    np.testing.assert_array_equal(np.asarray(multi_engine._last_n_per_var),
                                  np.asarray(single_engine._last_n_per_var))
    assert multi.bin_max == single.bin_max


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="two CUDA devices required")
@pytest.mark.parametrize("options", [
    {},
    {"binning_method": "FSBW-B"},
    {"binning_method": "FSBW-I"},
    {"bin_max_fix": 5},
    {"coarsening": False, "bin_max_fix": 7},
    {"binarization": "median"},
])
def test_native_multi_gpu_block_binning_matches_single_gpu(options):
    from tenex.native import _run_native_pipeline, _run_native_te_multi

    data = _data(seed=23, n=37, t=389)
    names = np.asarray([f"g{i}" for i in range(data.shape[0])])
    # Sources out of order: the blocks of sources follow the given order.
    sources = list(names[[30, 2, 3, 4, 17, 0, 36]])
    single = _run_native_pipeline(data, names, sources, device=0, return_te=True, return_bins=True,
                                  infer_network=False, **options)
    multi = _run_native_te_multi(data, names, sources, devices=[0, 1], return_bins=True, **options)
    assert isinstance(multi.matrix, np.ndarray)
    assert np.array_equal(np.asarray(multi.matrix).view(np.uint32), np.asarray(single.matrix).view(np.uint32))
    np.testing.assert_array_equal(np.asarray(multi.bin_arrs), np.asarray(single.bin_arrs))
    assert (multi.bin_max_alg, multi.bin_max, multi.bin_max_dev) == (
        single.bin_max_alg, single.bin_max, single.bin_max_dev)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="two CUDA devices required")
def test_native_multi_gpu_host_matrix_when_the_first_device_lacks_memory(hooks):
    import tenex as tnx

    data = _data(seed=37, n=29, t=317)
    names = np.asarray([f"g{i}" for i in range(data.shape[0])])
    single_engine = _TransferEntropyEngine(data, names)
    single = single_engine.compute(accelerator="cuda", devices=0)
    hooks(native_multi_host_matrix="1")
    multi_engine = _TransferEntropyEngine(data, names)
    multi = multi_engine.compute(accelerator="cuda", devices=[0, 1])
    assert np.array_equal(np.asarray(multi.matrix).view(np.uint32), np.asarray(single.matrix).view(np.uint32))
    np.testing.assert_array_equal(np.asarray(multi.bins), np.asarray(single.bins))
    np.testing.assert_array_equal(np.asarray(multi_engine._last_n_per_var),
                                  np.asarray(single_engine._last_n_per_var))


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="two CUDA devices required")
def test_native_multi_gpu_bins_above_255_values_take_the_host_route():
    from tenex.native import _run_native_pipeline, _run_native_te_multi

    rng = np.random.default_rng(29)
    data = np.ascontiguousarray(rng.random((5, 3000)).astype(np.float32))
    names = np.asarray([f"g{i}" for i in range(data.shape[0])])
    options = dict(binning_method="FSBN", num_bins=300, coarsening=False)
    single = _run_native_pipeline(data, names, None, device=0, return_te=True, return_bins=True,
                                  infer_network=False, **options)
    multi = _run_native_te_multi(data, names, None, devices=[0, 1], return_bins=True, **options)
    assert multi.bin_max > 255
    assert multi.timings.get("multi_host_route") == 1.0
    assert np.array_equal(np.asarray(multi.matrix).view(np.uint32), np.asarray(single.matrix).view(np.uint32))
    np.testing.assert_array_equal(np.asarray(multi.bin_arrs), np.asarray(single.bin_arrs))


def test_shared_memory_limit_entries_for_single_devices(hooks):
    """Entries "<device>:<bytes>" of the test hook shared_memory_limit lower the shared memory of the named device
    only, in the native backend and in the plans of backend="torch". The limits follow the shared memory that the
    device opts in to (99 KB: 28 bins, 64 KB: 24) and the lowered one (48 KB: 22), on every GPU."""
    from tenex.kernels import query_smem_optin
    from tenex.kernels.adaptive_smem import compute_smem_bin_limit
    from tenex.native import _run_native_pipeline

    rng = np.random.default_rng(32)
    data = np.ascontiguousarray(rng.random((6, 600)).astype(np.float32))
    names = np.asarray([f"g{i}" for i in range(data.shape[0])])
    options = dict(device=0, return_te=True, infer_network=False, binning_method="FSBN", num_bins=60)
    hooks(shared_memory_limit=None)
    optin = query_smem_optin(0)
    low = 48 * 1024                                     # below the opt-in of every supported GPU
    assert optin > low
    limits = {}
    for value in ("", f"0:{low}", f"1:{low}", f"1:50000,0:{low}", f"{low}"):
        hooks(shared_memory_limit=value)
        limits[value] = (_run_native_pipeline(data, names, None, **options).bin_max_dev, query_smem_optin(0))
    assert limits[""] == limits[f"1:{low}"] == (compute_smem_bin_limit(optin), optin)
    assert limits[f"0:{low}"] == limits[f"1:50000,0:{low}"] == limits[f"{low}"] == (compute_smem_bin_limit(low), low)
    assert limits[f"0:{low}"][0] < limits[""][0]


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="two CUDA devices required")
@pytest.mark.parametrize("devices", [[0, 1], [1, 0]])
def test_native_multi_gpu_coarsening_takes_the_limit_of_the_smallest_device(hooks, devices):
    """Automatic coarsening on GPUs of different shared memory (the test hook shared_memory_limit lowers it for
    device 1): every device merges the bins to the smallest limit, so the matrix, the bins and bin_max_dev are those
    of one run on the smaller device, and no source block keeps bins merged to another limit."""
    from tenex.native import _run_native_pipeline, _run_native_te_multi

    rng = np.random.default_rng(31)
    data = np.ascontiguousarray(rng.random((12, 3000)).astype(np.float32))
    names = np.asarray([f"g{i}" for i in range(data.shape[0])])
    options = dict(binning_method="FSBN", num_bins=60)
    from tenex.kernels import query_smem_optin
    from tenex.kernels.adaptive_smem import compute_smem_bin_limit
    hooks(shared_memory_limit=None)
    optins = (query_smem_optin(0), query_smem_optin(1))
    low = 48 * 1024                                     # below the opt-in of every supported GPU
    full = _run_native_pipeline(data, names, None, device=1, return_te=True, return_bins=True, infer_network=False,
                                **options)
    hooks(shared_memory_limit=f"1:{low}")
    small = _run_native_pipeline(data, names, None, device=1, return_te=True, return_bins=True, infer_network=False,
                                 **options)
    other = _run_native_pipeline(data, names, None, device=0, return_te=True, return_bins=True, infer_network=False,
                                 **options)
    # the limits of the opt-in shared memory of each device (99 KB: 28, 64 KB: 24) and of the lowered one (22)
    assert (full.bin_max_dev, small.bin_max_dev, other.bin_max_dev) == (
        compute_smem_bin_limit(optins[1]), compute_smem_bin_limit(low), compute_smem_bin_limit(optins[0]))
    assert small.bin_max_dev < min(full.bin_max_dev, other.bin_max_dev)
    assert full.bin_max_alg > full.bin_max_dev                       # the two limits merge to different counts
    multi = _run_native_te_multi(data, names, None, devices=devices, return_bins=True, **options)
    assert "multi_host_route" not in multi.timings
    assert (multi.bin_max_alg, multi.bin_max, multi.bin_max_dev) == (
        small.bin_max_alg, small.bin_max, small.bin_max_dev)
    assert np.array_equal(np.asarray(multi.matrix).view(np.uint32), np.asarray(small.matrix).view(np.uint32))
    np.testing.assert_array_equal(np.asarray(multi.bin_arrs), np.asarray(small.bin_arrs))


@pytest.mark.two_gpu
@pytest.mark.parametrize("value, method, message", [
    (np.nan, "FSBW-L", "NaN or infinite"),
    (np.inf, "FSBW-L", "NaN or infinite"),
    (0.0, "log", "requires positive values"),
])
def test_native_host_input_values_are_checked_on_the_device(value, method, message):
    from tenex.native import _run_native_pipeline, _run_native_te_multi

    data = _data(seed=31) + 1.0
    data[3, 17] = value
    names = np.asarray([f"g{i}" for i in range(data.shape[0])])
    with pytest.raises(ValueError, match=message):
        _run_native_pipeline(data, names, None, device=0, infer_network=False, binning_method=method)
    if torch.cuda.device_count() >= 2:
        with pytest.raises(ValueError, match=message):
            _run_native_te_multi(data, names, None, devices=[0, 1], binning_method=method)


@pytest.mark.two_gpu
@pytest.mark.parametrize("options", [{}, {"binning_method": "FSBW-B"}])
def test_native_upload_ring_gives_the_same_bins_and_te(hooks, options):
    import tenex as tnx

    data = _data(seed=41, n=23, t=5003)
    names = np.asarray([f"g{i}" for i in range(data.shape[0])])
    hooks(upload_ring_min_mb=None)
    reference = tnx.native._run_native_pipeline(data, names, None, device=0, infer_network=False, return_bins=True,
                                        **options)
    # The page-locked ring for every input size, with pieces of 32 MiB (one piece here) and with forced chunks.
    hooks(upload_ring_min_mb="0")
    for env in ({}, {"fsbw_force_chunked": "1", "fsbw_chunk_genes": "5"}):
        with _hooks.override(**env):
            ring = tnx.native._run_native_pipeline(data, names, None, device=0, infer_network=False, return_bins=True,
                                           **options)
        assert np.array_equal(ring.matrix.view(np.uint32), reference.matrix.view(np.uint32))
        np.testing.assert_array_equal(ring.bin_arrs, reference.bin_arrs)
    if torch.cuda.device_count() >= 2:
        multi = tnx.native._run_native_te_multi(data, names, None, devices=[0, 1], return_bins=True, **options)
        assert np.array_equal(multi.matrix.view(np.uint32), reference.matrix.view(np.uint32))


def test_native_fdr_and_dpi_edges_match_established_pipeline():
    import tenex as tnx

    rng = np.random.default_rng(13)
    data = rng.normal(size=(7, 1025)).astype(np.float32)
    data[1, 1:] = data[0, :-1] + rng.normal(0.0, 0.02, 1024).astype(np.float32)
    data = np.ascontiguousarray(data)
    names = np.asarray([f"g{i}" for i in range(data.shape[0])])
    reference_te = _TransferEntropyEngine(data, names).compute(
        backend="torch",
        accelerator="cuda",
        devices=[0],
        binning_backend="cuda",
        coarsening=False,
    )
    reference = _NetWeaver(
        reference_te,
        fdr=0.01,
        dpi_trim=True,
    ).infer(method="fdr", devices="cuda:0").grn
    native = tnx.native._run_native_pipeline(
        data,
        names,
        device=0,
        coarsening=False,
        fdr=0.01,
        dpi=True,
    )

    reference_pairs, reference_values = _canonical_edges(
        reference.pairs[:, 0], reference.pairs[:, 1], reference.edge_scores
    )
    native_pairs, native_values = _canonical_edges(
        native.edge_sources, native.edge_targets, native.edge_scores
    )
    assert (0, 1) in set(map(tuple, reference_pairs.tolist()))
    np.testing.assert_array_equal(native_pairs, reference_pairs)
    np.testing.assert_array_equal(native_values, reference_values)


@pytest.mark.parametrize(
    "method",
    ["FSBW", "FSBW-L", "FSBW-R", "FSBW-B", "FSBW-I", "FSBW-T",
     "FSBN", "FSBQ", "log"],
)
def test_native_registered_discretizers_match_established_path(method):
    import tenex as tnx

    # FSBW-I interleaves original observations and midpoints, so use a
    # shorter series that keeps the exact (uncoarsened) TE histogram within
    # the device shared-memory limit exercised by this integration test.
    time_points = 61 if method == "FSBW-I" else 101
    data = _data(seed=19, n=7, t=time_points)
    # The logarithmic discretizer is defined for positive expression values.
    if method == "log":
        data = data + np.float32(1.0e-3)
    names = np.asarray([f"g{i}" for i in range(data.shape[0])])
    reference = _TransferEntropyEngine(data, names).compute(
        backend="torch",
        accelerator="cuda",
        devices=[0],
        binning_method=method,
        binning_backend="numpy",
        coarsening=False,
    )
    native = tnx.native._run_native_pipeline(
        data,
        names,
        device=0,
        binning_method=method,
        coarsening=False,
        dpi=False,
        return_bins=True,
    )

    np.testing.assert_array_equal(native.bin_arrs, np.asarray(reference.bins))
    np.testing.assert_array_equal(native.matrix, reference.matrix)



@pytest.mark.parametrize("method", ["FSBN", "FSBQ", "k-means", "log"])
def test_native_fixed_num_bins_matches_fasttenet_reference(method):
    import tenex as tnx

    data = _data(seed=23, n=7, t=129) + np.float32(1.0e-3)
    names = np.asarray([f"g{i}" for i in range(data.shape[0])])
    reference = _TransferEntropyEngine(data, names).compute(
        backend="torch",
        accelerator="cuda",
        devices=[0],
        binning_method=method,
        num_bins=4,
        binning_backend="numpy",
        coarsening=False,
    )
    native = tnx.native._run_native_pipeline(
        data,
        names,
        device=0,
        binning_method=method,
        num_bins=4,
        coarsening=False,
        dpi=False,
        return_bins=True,
    )

    np.testing.assert_array_equal(native.bin_arrs, np.asarray(reference.bins))
    np.testing.assert_array_equal(native.matrix, reference.matrix)


def test_native_fixed_edge_discretizers_match_reference_at_boundaries():
    import tenex as tnx

    data = np.ascontiguousarray([
        np.linspace(np.float32(0.1), np.float32(1.3), 257, dtype=np.float32),
        np.linspace(np.float32(1.0e-4), np.float32(1.0e4), 257, dtype=np.float32),
        np.linspace(np.float32(0.03), np.float32(37.0), 257, dtype=np.float32),
        np.linspace(np.float32(1.0), np.float32(10.0), 257, dtype=np.float32),
    ])
    decimal_powers = np.asarray(
        [np.float32(10.0 ** exponent) for exponent in range(-10, 11)],
        dtype=np.float32,
    )
    decimal_neighbors = np.concatenate((
        np.nextafter(decimal_powers, np.float32(0.0)),
        decimal_powers,
        np.nextafter(decimal_powers, np.float32(np.inf)),
    ))
    data = np.ascontiguousarray(np.vstack((
        data,
        np.resize(decimal_neighbors, data.shape[1]),
    )))
    names = np.asarray([f"g{i}" for i in range(data.shape[0])])
    for num_bins in (3, 4, 7, 11):
        for method in ("FSBN", "FSBQ", "log"):
            reference = _TransferEntropyEngine(data, names).compute(
                backend="torch",
                accelerator="cuda", devices=[0], binning_method=method,
                num_bins=num_bins, binning_backend="numpy", coarsening=False,
            )
            native = tnx.native._run_native_pipeline(
                data, names, device=0, binning_method=method,
                num_bins=num_bins, coarsening=False, dpi=False, return_bins=True,
            )
            np.testing.assert_array_equal(
                native.bin_arrs, np.asarray(reference.bins)
            )


def test_native_exact_mode_uses_global_memory_for_large_histograms():
    import tenex as tnx

    data = _data(seed=29, n=5, t=257)
    names = np.asarray([f"g{i}" for i in range(data.shape[0])])
    reference = _TransferEntropyEngine(data, names).compute(
        backend="torch",
        accelerator="cuda",
        devices=[0],
        binning_method="FSBW",
        kp=0.1,
        binning_backend="numpy",
        coarsening=False,
    )
    native = tnx.native._run_native_pipeline(
        data,
        names,
        device=0,
        binning_method="FSBW",
        kp=0.1,
        coarsening=False,
        dpi=False,
        return_bins=True,
    )

    assert native.bin_max > 28
    assert native.bin_max > native.bin_max_dev >= 2
    assert native.global_memory_pairs > 0
    np.testing.assert_array_equal(native.bin_arrs, np.asarray(reference.bins))
    np.testing.assert_array_equal(native.matrix, reference.matrix)


def _mixed_bins_data(seed=41, n=12, t=257):
    """Variables with few bins (a handful of values) next to variables with many (continuous values), so that
    without coarsening some pairs fit the shared-memory kernel and others need the global-memory kernel."""
    rng = np.random.default_rng(seed)
    data = rng.lognormal(0.0, 0.8, size=(n, t)).astype(np.float32)
    data[::3] = rng.integers(0, 4, size=data[::3].shape).astype(np.float32)
    return np.ascontiguousarray(data)


@pytest.mark.parametrize("sources", [None, [0, 1, 4, 7, 11], [5, 2, 9]])
def test_native_mixed_plan_matches_torch_backend(sources):
    """The shared-memory pairs of a mixed plan are enumerated by target on the device (no list of every pair);
    every pair keeps the bits of the torch backend, with all variables as sources and with source subsets."""
    import tenex as tnx

    data = _mixed_bins_data()
    names = np.asarray([f"g{i}" for i in range(data.shape[0])])
    chosen = None if sources is None else names[sources]
    reference = _TransferEntropyEngine(data, names, sources=chosen).compute(
        backend="torch", accelerator="cuda", devices=[0], binning_method="FSBW", kp=0.1,
        binning_backend="numpy", coarsening=False,
    )
    native = tnx.native._run_native_pipeline(
        data, names, chosen, device=0, binning_method="FSBW", kp=0.1, coarsening=False, dpi=False,
        return_bins=True,
    )
    assert native.global_memory_pairs > 0 and native.shared_memory_pairs > 0
    n = data.shape[0]
    n_sources = n if sources is None else len(sources)
    assert native.global_memory_pairs + native.shared_memory_pairs == n_sources * (n - 1)
    np.testing.assert_array_equal(native.bin_arrs, np.asarray(reference.bins))
    np.testing.assert_array_equal(native.matrix, reference.matrix)


def test_native_bin_max_fix_matches_established_coarsening():
    import tenex as tnx

    data = _data(seed=31, n=7, t=257)
    names = np.asarray([f"g{i}" for i in range(data.shape[0])])
    reference = _TransferEntropyEngine(data, names).compute(
        backend="torch",
        accelerator="cuda",
        devices=[0],
        binning_method="FSBW",
        kp=0.1,
        binning_backend="numpy",
        bin_max_fix=7,
    )
    native = tnx.native._run_native_pipeline(
        data,
        names,
        device=0,
        binning_method="FSBW",
        kp=0.1,
        bin_max_fix=7,
        dpi=False,
        return_bins=True,
    )

    assert native.bin_max <= 7
    np.testing.assert_array_equal(native.bin_arrs, np.asarray(reference.bins))
    np.testing.assert_array_equal(native.matrix, reference.matrix)


@pytest.mark.parametrize("method", ["detection", "mean", "median", "quantile"])
def test_native_binarization_matches_established_cuda_path(method):
    import tenex as tnx

    data = _data(seed=37, n=8, t=129)
    names = np.asarray([f"g{i}" for i in range(data.shape[0])])
    reference = _TransferEntropyEngine(data, names).compute(
        backend="torch",
        accelerator="cuda",
        devices=[0],
        binarization=method,
        binarization_backend="cuda",
        quantile=0.5,
        kernel="Adaptive-SMEM",
        coarsening=False,
    )
    native = tnx.native._run_native_pipeline(
        data,
        names,
        device=0,
        binarization=method,
        quantile=0.5,
        coarsening=False,
        dpi=False,
        return_bins=True,
    )

    np.testing.assert_array_equal(native.bin_arrs, np.asarray(reference.bins))
    np.testing.assert_array_equal(native.matrix, reference.matrix)


def test_native_kmeans_matches_established_path():
    import tenex as tnx

    rng = np.random.default_rng(41)
    data = rng.poisson(3.0, size=(32, 459)).astype(np.float32)
    data[rng.random(data.shape) < 0.6] = 0.0
    data = np.ascontiguousarray(data)
    names = np.asarray([f"g{i}" for i in range(data.shape[0])])
    reference = _TransferEntropyEngine(data, names).compute(
        backend="torch",
        accelerator="cuda",
        devices=[0],
        binning_method="k-means",
        binning_backend="numpy",
        coarsening=False,
    )
    native = tnx.native._run_native_pipeline(
        data,
        names,
        device=0,
        binning_method="k-means",
        coarsening=False,
        dpi=False,
        return_bins=True,
    )

    np.testing.assert_array_equal(
        native.bin_arrs,
        np.asarray(reference.bins),
    )
    np.testing.assert_array_equal(native.matrix, reference.matrix)


def test_native_kmeans_does_not_import_sklearn(monkeypatch):
    """The timed native k-means path has no scikit-learn dependency."""
    import tenex as tnx

    original_import = builtins.__import__

    def reject_sklearn(name, *args, **kwargs):
        if name == "sklearn" or name.startswith("sklearn."):
            raise AssertionError("native k-means attempted to import scikit-learn")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", reject_sklearn)
    result = tnx.native._run_native_pipeline(
        _data(seed=42, n=8, t=129),
        device=0,
        binning_method="k-means",
        coarsening=False,
        dpi=False,
        infer_network=False,
        return_bins=True,
    )
    assert result.bin_arrs.shape == (8, 129, 1)


def test_native_pooled_surrogate_matches_established_path(hooks):
    import tenex as tnx

    # Force several independently sorted null chunks so the exact-counting
    # path used beyond CUB's int32 item limit is covered on a small fixture.
    hooks(native_pooled_sort_chunk="17")

    data = _data(n=9, t=97)
    names = np.asarray([f"g{i}" for i in range(data.shape[0])])
    reference_te = _TransferEntropyEngine(data, names).compute(
        backend="torch",
        accelerator="cuda",
        devices=[0],
        binning_backend="cuda",
        coarsening=False,
    )
    reference = _NetWeaver(
        reference_te,
        fdr=0.5,
        dpi_trim=False,
    ).infer(
        "surrogate_test",
        n_surrogates=12,
        shuffle_method="mirror",
        p_method="pooled",
        seed=123,
        n_strata=3,
        min_distinct=3,
        devices=[0],
    )
    kwargs = dict(
        device=0,
        coarsening=False,
        dpi=False,
        fdr=0.5,
        n_surrogates=12,
        seed=123,
        n_strata=3,
        min_distinct=3,
        mirror=True,
    )
    native = tnx.native._run_native_pipeline(data, names, **kwargs)

    np.testing.assert_array_equal(native.matrix, reference.observed_te)
    np.testing.assert_array_equal(
        native.mean_surrogate_te, reference.mean_surrogate_te)
    np.testing.assert_array_equal(
        native.std_surrogate_te, reference.std_surrogate_te)
    np.testing.assert_array_equal(native.effective_te, reference.effective_te)
    np.testing.assert_array_equal(native.p_values, reference.p_values)
    reference_pairs, reference_values = _canonical_edges(
        reference.grn.pairs[:, 0], reference.grn.pairs[:, 1], reference.grn.edge_scores
    )
    native_pairs, native_values = _canonical_edges(
        native.edge_sources, native.edge_targets, native.edge_scores
    )
    np.testing.assert_array_equal(native_pairs, reference_pairs)
    np.testing.assert_array_equal(native_values, reference_values)


def test_native_pooled_surrogate_and_dpi_match_cuda_trimming():
    """The complete surrogate-to-trimmed-edge path stays numerically exact."""
    import tenex as tnx
    from tenex.inference.fdr import _trim

    data = _data(seed=43, n=9, t=193)
    names = np.asarray([f"g{i}" for i in range(data.shape[0])])
    reference_te = _TransferEntropyEngine(data, names).compute(
        backend="torch",
        accelerator="cuda",
        devices=[0],
        binning_backend="cuda",
        coarsening=False,
    )
    reference = _NetWeaver(
        reference_te,
        fdr=0.5,
        dpi_trim=False,
    ).infer(
        "surrogate_test",
        n_surrogates=12,
        shuffle_method="mirror",
        p_method="pooled",
        seed=123,
        n_strata=3,
        min_distinct=3,
        devices=[0],
    )
    trimmed = _trim(
        reference.effective_te,
        names,
        reference.grn.pairs,
        reference.grn.edge_scores,
        device=torch.device("cuda:0"),
        batch_size=512,
        dpi_trim_threshold=0.0,
    )
    native = tnx.native._run_native_pipeline(
        data,
        names,
        device=0,
        coarsening=False,
        fdr=0.5,
        dpi=True,
        n_surrogates=12,
        seed=123,
        n_strata=3,
        min_distinct=3,
        mirror=True,
    )

    reference_pairs, reference_values = _canonical_edges(
        trimmed.pairs[:, 0], trimmed.pairs[:, 1], trimmed.edge_scores
    )
    native_pairs, native_values = _canonical_edges(
        native.edge_sources, native.edge_targets, native.edge_scores
    )
    np.testing.assert_array_equal(native.mean_surrogate_te, reference.mean_surrogate_te)
    np.testing.assert_array_equal(native.std_surrogate_te, reference.std_surrogate_te)
    np.testing.assert_array_equal(native.effective_te, reference.effective_te)
    np.testing.assert_array_equal(native.p_values, reference.p_values)
    np.testing.assert_array_equal(native_pairs, reference_pairs)
    np.testing.assert_array_equal(native_values, reference_values)


def test_native_can_return_only_the_compact_network():
    import tenex as tnx

    result = tnx.native._run_native_pipeline(
        _data(seed=47, n=8, t=101),
        device=0,
        coarsening=False,
        dpi=True,
        return_te=False,
    )

    assert result.matrix is None
    assert result.mean_surrogate_te is None
    assert isinstance(result.edge_sources, np.ndarray)
    assert isinstance(result.edge_targets, np.ndarray)
    assert isinstance(result.edge_scores, np.ndarray)


def test_native_te_only_stops_before_network_inference():
    import tenex as tnx

    data = _data(seed=53, n=9, t=137)
    full = tnx.native._run_native_pipeline(
        data,
        device=0,
        coarsening=False,
        dpi=True,
    )
    te_only = tnx.native._run_native_pipeline(
        data,
        device=0,
        coarsening=False,
        infer_network=False,
    )

    np.testing.assert_array_equal(te_only.matrix, full.matrix)
    assert te_only.edge_sources.size == 0
    assert te_only.edge_targets.size == 0
    assert te_only.edge_scores.size == 0
    assert te_only.timings["statistics"] == 0.0
    assert te_only.timings["fdr"] == 0.0
    assert te_only.timings["dpi"] == 0.0


@pytest.mark.parametrize("n_surrogates", [3, 7, 16, 17, 32, 33])
@pytest.mark.parametrize("streamed", [False, True])
@pytest.mark.parametrize("shuffle", ["mirror", "circular"])
def test_native_pooled_statistics_by_lane_groups_match_established_path(hooks, n_surrogates, streamed, shuffle):
    """Up to 32 surrogates the per-pair statistics run with 4 to 32 lanes per pair (several pairs in a warp);
    the moments, the distinct counts and every output equal the established path, for the default shift (mirror)
    and the circular shift. Three expression levels and min_distinct = n_surrogates make ties among the surrogate
    values decide the validity of many pairs."""
    import tenex as tnx
    if streamed:
        hooks(native_pooled_streamed="1")
        hooks(native_pooled_tile_pairs="13")
    rng = np.random.default_rng(5)
    data = rng.integers(0, 3, size=(11, 40)).astype(np.float32)
    data[rng.random(data.shape) < 0.6] = 0.0
    data = np.ascontiguousarray(data)
    names = np.asarray([f"g{i}" for i in range(data.shape[0])])
    options = dict(n_surrogates=n_surrogates, seed=7, n_strata=3, min_distinct=n_surrogates)
    reference_te = _TransferEntropyEngine(data, names).compute(
        backend="torch", accelerator="cuda", devices=[0], binning_backend="cuda", coarsening=False)
    reference = _NetWeaver(reference_te, fdr=0.5, dpi_trim=False).infer(
        "surrogate_test", shuffle_method=shuffle, p_method="pooled", devices=[0], **options)
    native = tnx.native._run_native_pipeline(data, names, device=0, coarsening=False, dpi=False, fdr=0.5,
                                     mirror=shuffle == "mirror", **options)
    np.testing.assert_array_equal(native.mean_surrogate_te, reference.mean_surrogate_te)
    np.testing.assert_array_equal(native.std_surrogate_te, reference.std_surrogate_te)
    np.testing.assert_array_equal(native.effective_te, reference.effective_te)
    np.testing.assert_array_equal(native.p_values, reference.p_values)
    np.testing.assert_array_equal(
        _canonical_edges(native.edge_sources, native.edge_targets, native.edge_scores)[0],
        _canonical_edges(reference.grn.pairs[:, 0], reference.grn.pairs[:, 1], reference.grn.edge_scores)[0])

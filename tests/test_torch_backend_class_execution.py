from tenex.transferentropy import TransferEntropyEngine as _TransferEntropyEngine
"""The class execution of the torch-backend histogram kernels (Full-SMEM, Adaptive-SMEM, and the GMEM overflow
kernel with dominant-bin skipping) gives the bits of the established kernels."""

import importlib.util

import numpy as np
import pytest

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or importlib.util.find_spec("tenex._ext.te_adaptive_smem") is None
    or importlib.util.find_spec("tenex._ext.te_smem") is None,
    reason="the torch-backend CUDA extensions are not installed",
)


def _sparse(seed=11, n=72, t=1100, zeros=0.85):
    """Counts with mostly zeros, as in scRNA-seq, so that most samples fall in each gene's dominant bin."""
    rng = np.random.default_rng(seed)
    data = rng.lognormal(0.0, 1.0, size=(n, t)).astype(np.float32)
    data[rng.random(data.shape) < zeros] = 0.0
    data[:, ::7] += rng.lognormal(0.0, 0.5, size=(n, data[:, ::7].shape[1])).astype(np.float32)
    return np.ascontiguousarray(data)


def _heavy(seed=5, n=24, t=2400):
    """Heavy-tailed values with many occupied bins, so that some pairs overflow the shared memory without
    coarsening and run on the GMEM kernel."""
    rng = np.random.default_rng(seed)
    data = rng.lognormal(0.0, 2.2, size=(n, t)).astype(np.float32)
    data[rng.random(data.shape) < 0.5] = 0.0
    return np.ascontiguousarray(data)


def _te(mode, data, sources=None, **options):
    import tenex as tnx
    from tenex import _hooks

    names = np.array([f"g{i}" for i in range(data.shape[0])])
    with _hooks.override(histogram_te="established" if mode == "established" else None):
        engine = _TransferEntropyEngine(data=data, variable_names=names, sources=sources)
        result = engine.compute(accelerator="cuda", devices=0, backend="torch", **options)
    return np.asarray(result.matrix, dtype=np.float32)


def _assert_same(a, b):
    assert np.array_equal(a.view(np.uint32), b.view(np.uint32))


@pytest.mark.parametrize("kernel", ["Adaptive-SMEM", "Full-SMEM"])
@pytest.mark.parametrize("options", [{}, {"tau": 2}, {"bin_max_fix": 6}, {"binning_method": "FSBW-B"}])
def test_class_execution_matches_established_kernels(kernel, options):
    data = _sparse()
    _assert_same(_te("established", data, kernel=kernel, **options),
                 _te("class", data, kernel=kernel, **options))


@pytest.mark.parametrize("kernel", ["Adaptive-SMEM", "Full-SMEM"])
def test_class_execution_source_filter(kernel):
    data = _sparse(seed=3)
    names = np.array([f"g{i}" for i in range(data.shape[0])])
    sources = names[::5]
    _assert_same(_te("established", data, sources, kernel=kernel),
                 _te("class", data, sources, kernel=kernel))


@pytest.mark.parametrize("bound", ["0", "0.01", "100000"])
def test_class_execution_does_not_depend_on_the_list_bound(hooks, bound):
    data = _sparse(seed=7)
    reference = _te("established", data, kernel="Adaptive-SMEM")
    hooks(histogram_list_bound_mb=bound)
    _assert_same(reference, _te("class", data, kernel="Adaptive-SMEM"))


def test_gmem_overflow_skipping_matches_established_kernel():
    data = _heavy()
    _assert_same(_te("established", data, kernel="Adaptive-SMEM", coarsening=False),
                 _te("class", data, kernel="Adaptive-SMEM", coarsening=False))


def test_class_kernels_match_established_launchers_directly():
    """The four launchers of the extensions, called with the arguments of the Python wrappers."""
    from tenex import _hooks
    from tenex.kernels.adaptive_smem import _load_module as load_adaptive
    from tenex.kernels.full_smem import _load_module as load_full

    rng = np.random.default_rng(1)
    n, t, k = 40, 700, 3
    bins = np.minimum(rng.geometric(0.55, size=(n, t, k)) - 1, 9).astype(np.int8)
    device = torch.device("cuda:0")
    b = torch.from_numpy(bins).to(device)
    npv = torch.from_numpy(bins.reshape(n, -1).max(axis=1).astype(np.int32) + 1).to(device)
    b_max = int(npv.max())
    tau = 2
    block = 1024
    smem = int((b_max ** 3 + 2 * b_max ** 2 + b_max) * 4 + (block // 32) * 4)
    tt, ss = np.meshgrid(np.arange(n), np.arange(0, n, 3), indexing="ij")
    keep = tt != ss
    pairs = torch.from_numpy(np.stack([tt[keep], ss[keep]], 1).astype(np.int64)).to(device)
    adaptive, full = load_adaptive(), load_full()

    def both(call):
        with _hooks.override(histogram_te="established"):
            x = call().cpu().numpy()
        y = call().cpu().numpy()
        _assert_same(x, y)

    both(lambda: adaptive.te_adaptive_smem_launch_pairfree(b, npv, t, k, tau, block, smem, n, 101, 900))
    both(lambda: adaptive.te_adaptive_smem_launch(b, pairs, npv, t, k, tau, block, smem))
    both(lambda: full.te_smem_launch_pairfree(b, t, k, tau, b_max, b_max ** 2, b_max ** 3, block, n, 7, 1200))
    both(lambda: full.te_smem_launch(b, pairs, t, k, tau, b_max, b_max ** 2, b_max ** 3, block))
    n_tgt = 15
    both(lambda: adaptive.te_adaptive_smem_launch_cross(b, npv, t, k, tau, block, smem, n_tgt, n - n_tgt, 3,
                                                        n_tgt * (n - n_tgt) - 5))


def test_gmem_overflow_classes_with_sources():
    """Overflow pairs of a source subset (the GMEM launcher by classes) keep the bits of the established kernel."""
    data = _heavy(seed=9)
    names = np.array([f"g{i}" for i in range(data.shape[0])])
    for sources in (names[::3], names[[4, 0, 17, 9]]):
        _assert_same(_te("established", data, sources, kernel="Adaptive-SMEM", coarsening=False),
                     _te("class", data, sources, kernel="Adaptive-SMEM", coarsening=False))


@pytest.mark.parametrize("k,tau", [(1, 1), (1, 2), (3, 1)])
def test_gmem_launcher_by_classes_matches_established_kernel(k, tau):
    """te_gmem_launch called with the arguments of the Python wrapper: the class execution of the overflow pairs
    and the established GMEM kernel give the same bits."""
    from tenex import _hooks
    from tenex.kernels.gmem import _load_module as load_gmem

    rng = np.random.default_rng(3)
    n, t = 16, 900
    bins = np.minimum(rng.geometric(0.08, size=(n, t, k)) - 1, 59).astype(np.uint8)
    bins[::4] = np.minimum(bins[::4], 3)
    device = torch.device("cuda:0")
    b = torch.from_numpy(bins.reshape(n, t * k)).to(device)
    npv = torch.from_numpy(bins.reshape(n, -1).max(axis=1).astype(np.int32) + 1).to(device)
    b_max = int(npv.max())
    tt, ss = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    keep = tt != ss
    pairs = torch.from_numpy(np.stack([tt[keep], ss[keep]], 1).astype(np.int64)).to(device)
    mod = load_gmem()
    offsets = mod.compute_cnt3_offsets(pairs, npv)
    total = int(offsets[-1].item())
    block = max(128, min(1024, 1 << (max((t - tau) * k, 2 * b_max * b_max) - 1).bit_length()))
    smem = (b_max * b_max + b_max * b_max + b_max + block // 32) * 4

    def run():
        return mod.te_gmem_launch(b, pairs, npv, offsets, total, t, k, tau, block, smem).cpu().numpy()

    with _hooks.override(histogram_te="established"):
        reference = run()
    _assert_same(reference, run())


def _mixed(seed=17, n=36, t=1500, wide=6):
    """Counts of a few distinct values next to a few genes of continuous values: binned (FSBW, kp 0.1) without
    coarsening, the pairs among the continuous genes exceed the shared memory and the others fit (a mixed plan)."""
    data = np.minimum(np.round(_sparse(seed=seed, n=n, t=t)), 8.0)
    rng = np.random.default_rng(seed + 1)
    data[:wide] = rng.lognormal(0.0, 1.0, size=(wide, t))
    data[1:wide:2] *= rng.random((len(range(1, wide, 2)), t)) < 0.4
    return np.ascontiguousarray(data, dtype=np.float32)


@pytest.mark.parametrize("t,by_classes", [(150, True), (300, True), (1000, True), (2400, True)])
def test_mixed_plan_pairfree_classes_match_established_path(t, by_classes):
    """A mixed Adaptive-SMEM plan (no coarsening, some pairs above the shared memory) runs by classes in one
    pair-free call; the Adaptive-SMEM pairs and the GMEM pairs keep their block geometry (256 to 1024 threads), so
    the matrix equals that of the pair-based path with the established kernels. At 1,000 and 2,400 samples (53 and
    67 bins) some classes exceed the shared memory of a block and run in the global workspace."""
    import tenex as tnx
    from tenex import _hooks

    data = _mixed(t=t)
    names = np.array([f"g{i}" for i in range(data.shape[0])])
    results = {}
    for mode in ("established", "class"):
        with _hooks.override(histogram_te="established" if mode == "established" else None):
            engine = _TransferEntropyEngine(data=data, variable_names=names)
            matrix = engine.compute(accelerator="cuda", devices=0, backend="torch", kernel="Adaptive-SMEM",
                                    binning_method="FSBW", kp=0.1, coarsening=False).matrix
        info = engine._last_run_info
        results[mode] = (np.asarray(matrix, dtype=np.float32), info.get("mixed_classes", False), info["mode"])
    assert results["established"][1:] == (False, "pair-based")
    if by_classes is not None:
        assert results["class"][1:] == ((True, "pair-free") if by_classes else (False, "pair-based"))
    _assert_same(results["established"][0], results["class"][0])


def test_mixed_plan_with_sources_runs_overflow_pairs_by_classes():
    """With a source subset the mixed plan stays pair-based; its GMEM pairs run by classes, with the same values."""
    data = _mixed(seed=19, t=900)
    names = np.array([f"g{i}" for i in range(data.shape[0])])
    sources = names[[0, 1, 2, 5, 9, 20]]
    options = dict(kernel="Adaptive-SMEM", binning_method="FSBW", kp=0.1, coarsening=False)
    _assert_same(_te("established", data, sources, **options),
                 _te("class", data, sources, **options))


def _many_bins(seed=43, n=24, t=1500, wide=5):
    """Sparse counts next to a few genes of uniform values: with many equal-width bins (FSBN, no coarsening) the
    uniform genes occupy them all, so the marginals of the established overflow kernel (2 b_max^2 floats) exceed
    the shared memory of a block on every GPU from 129 bins on, and the other genes keep few bins."""
    data = np.minimum(np.round(_sparse(seed=seed, n=n, t=t)), 8.0)
    rng = np.random.default_rng(seed + 1)
    data[:wide] = rng.random((wide, t))
    data[1:wide:2] *= rng.random((len(range(1, wide, 2)), t)) < 0.5
    return np.ascontiguousarray(data, dtype=np.float32)


@pytest.mark.parametrize("num_bins", [130, 175])
@pytest.mark.parametrize("sources", [False, True])
def test_no_coarsening_above_the_shared_marginals_runs_by_classes(hooks, num_bins, sources):
    """Without coarsening, plans whose established overflow kernel would need more shared memory for its marginals
    than a block offers run by classes, which keep no marginals in shared memory, with the bits of the native
    backend (one pair-free call; with a source subset the overflow pairs of the pair-based path)."""
    import tenex as tnx

    data = _many_bins()
    names = np.array([f"g{i}" for i in range(data.shape[0])])
    subset = names[::3] if sources else None
    options = dict(binning_method="FSBN", num_bins=num_bins, coarsening=False)
    hooks(histogram_te=None)
    results = {}
    for backend in ("torch", "native"):
        engine = _TransferEntropyEngine(data=data, variable_names=names, sources=subset)
        results[backend] = engine.compute(accelerator="cuda", devices=0, backend=backend, **options)
        if backend == "torch" and not sources:
            assert engine._last_run_info.get("mixed_classes")
    assert 129 <= results["torch"].bin_max <= 181
    _assert_same(np.asarray(results["torch"].matrix, dtype=np.float32),
                 np.asarray(results["native"].matrix, dtype=np.float32))
    np.testing.assert_array_equal(np.asarray(results["torch"].bins), np.asarray(results["native"].bins))


def _short(seed=53, n=40, t=459):
    """Fewer samples than the 1,024 threads of the GMEM block (the Adaptive-SMEM block has 512): a pair summed in the
    Adaptive-SMEM order and in the GMEM order would differ; a few uniform genes occupy every bin."""
    data = _sparse(seed=seed, n=n, t=t, zeros=0.7)
    data[:6] = np.random.default_rng(seed + 1).random((6, t))
    return np.ascontiguousarray(data, dtype=np.float32)


@pytest.mark.parametrize("limit", ["65536", "49152"])
@pytest.mark.parametrize("sources", [False, True])
@pytest.mark.parametrize("options", [
    {"binning_method": "FSBW", "kp": 0.1, "coarsening": False},      # Adaptive-SMEM, pairs up to 99 KB
    {"binning_method": "FSBN", "num_bins": 28, "coarsening": False},  # Full-SMEM layout above 64 KB
])
def test_torch_order_does_not_depend_on_the_shared_memory_of_the_gpu(limit, sources, options):
    """The kernel layout and which pairs replay the Adaptive-SMEM block follow ORDER_SHARED_BYTES (99 KB): on a GPU
    with less shared memory (the test hook shared_memory_limit) the same pairs run the GMEM kernel with the same block
    and layout, so the values equal those of the full shared memory and of the native backend."""
    import tenex as tnx
    from tenex import _hooks

    data = _short()
    names = np.array([f"g{i}" for i in range(data.shape[0])])
    subset = names[::3] if sources else None

    def run(backend):
        engine = _TransferEntropyEngine(data=data, variable_names=names, sources=subset)
        return engine.compute(accelerator="cuda", devices=0, backend=backend, **options)

    reference = run("torch")
    native = run("native")
    with _hooks.override(shared_memory_limit=limit):
        limited = run("torch")
    if options["binning_method"] == "FSBN":
        assert reference.kernel == limited.kernel == "Full-SMEM" and 25 <= reference.bin_max_alg <= 28
    for result in (limited, native):
        _assert_same(np.asarray(reference.matrix, dtype=np.float32), np.asarray(result.matrix, dtype=np.float32))


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="two CUDA devices required")
@pytest.mark.parametrize("sources", [False, True])
def test_torch_order_on_two_gpus_does_not_depend_on_the_shared_memory(sources):
    """The pair-based partition of several GPUs follows ORDER_SHARED_BYTES too (its warm-up launch takes a pair of
    the shared-memory group)."""
    import tenex as tnx
    from tenex import _hooks

    data = _short()
    names = np.array([f"g{i}" for i in range(data.shape[0])])
    subset = names[::3] if sources else None
    options = {"binning_method": "FSBW", "kp": 0.1, "coarsening": False}

    def run(devices):
        engine = _TransferEntropyEngine(data=data, variable_names=names, sources=subset)
        return np.asarray(engine.compute(accelerator="cuda", devices=devices, backend="torch", **options).matrix,
                          dtype=np.float32)

    reference = run(0)
    with _hooks.override(shared_memory_limit="65536"):
        limited = run([0, 1])
    _assert_same(reference, limited)

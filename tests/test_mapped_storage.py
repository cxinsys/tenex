"""Bitwise comparisons of the mapped and in-memory Gaussian / analytic FDR routes."""

import gc
import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import tenex as tnx
from tenex import _storage
from tenex.te.result import ScoreMatrix


def _equal(left, right):
    assert (left is None) == (right is None)
    if left is not None:
        assert left.dtype == right.dtype and left.shape == right.shape
        assert left.cpu().numpy().tobytes() == right.cpu().numpy().tobytes()


def _networks(a, b):
    for x, y in ((a.grn, b.grn), (a.pre_trim_grn, b.pre_trim_grn)):
        assert (x is None) == (y is None)
        if x is not None:
            assert x.device == y.device
            _equal(x.pairs, y.pairs)
            _equal(x.edge_scores, y.edge_scores)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
@pytest.mark.parametrize("subset,dtype,pc", [(False, None, True), (True, "float64", False),
                                             (True, "float32", True), (False, "float64", True)])
def test_mapped_gaussian_pipeline(tmp_path, device, subset, dtype, pc):
    names = np.array([f"x{i}" for i in range(29)])
    data = np.random.default_rng(751).normal(size=(len(names), 110))
    data[4, 1:] += data[1, :-1]
    sources = names[[13, 4, 2, 1]] if subset else None
    outputs = ("te", "p_values") + (("partial_correlation",) if pc else ())
    pipe = tnx.GaussianTE(outputs=outputs, output_dtype=dtype) | tnx.FDR(use_p_values=True, top_k=47)
    kwargs = dict(variable_names=names, sources=sources, device=device, keep_scores=True)
    ref = pipe(data, **kwargs)
    result = pipe.run(data, storage="mmap", storage_dir=tmp_path, max_host_memory="256MiB", **kwargs)
    assert result.plan["storage"] == "mmap"
    assert result.scores.device.type == "cpu"
    if subset:
        assert result.scores._te_rows.rows.shape == (len(sources), len(names))
        assert result.scores._p_values.rows.shape == (len(sources), len(names))
    _networks(ref, result)
    for key in ("matrix", "p_values", "partial_correlation"):
        _equal(getattr(ref.scores, key), getattr(result.scores, key))
    assert _storage.current.get() is None


@pytest.mark.parametrize("standardize", [False, True])
def test_mapped_scores_without_p_values(tmp_path, standardize):
    data = np.random.default_rng(17).normal(size=(12, 75))
    te = tnx.GaussianTE(segment_standardize=standardize, outputs=("te",))
    ref = te(data, device="cpu")
    scores = te(data, device="cpu", storage="mmap", storage_dir=tmp_path)
    assert scores.partial_correlation is None and scores.p_values is None
    view = scores.matrix[2:]
    del scores
    gc.collect()
    _equal(ref.matrix[2:], view)
    del view
    gc.collect()
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("top_k", [0, 1, 235, 5000])
@pytest.mark.parametrize("trim,threshold", [(False, 0), (True, 0.2), (True, -0.25)])
@pytest.mark.parametrize("kind", ["mixed", "ties", "empty", "zeros"])
@pytest.mark.parametrize("plan", [None, (3, 2, 16), (7, 3, 5)], ids=["planned", "runs-3", "runs-7"])
def test_mapped_external_merge(tmp_path, top_k, trim, threshold, kind, plan, monkeypatch):
    """The mapped selection gives the networks of the in-memory one bit for bit, with the plans of the host memory
    and with forced sort plans of a few records in each run, merges of two or three runs and buffers of a few
    records (many merge passes, every write flushed), for BH and top-k selections, ties of p-values and TE at the
    cutoff, NaN and infinite TE, signed zeros and the DPI trim with a dense and a sparse lookup."""
    n = 57
    names = np.array([f"g{i}" for i in range(n)])
    rng = np.random.default_rng(572)
    order = rng.permutation(n)[:39]
    p = rng.choice([0., 1e-10, .01, .05, .06, .5, 1.], size=(len(order), n))
    te = rng.choice([np.nan, np.inf, -np.inf, 0, -.3, .1, .7, .7, .9], size=p.shape)
    if kind == "ties":
        p.fill(.05)
        te.fill(.5)
    if kind == "empty":
        p.fill(1)
        te.fill(0)
    if kind == "zeros":
        p = rng.choice([0., -0., .01, .05], size=p.shape)
        te = rng.choice([0., -0., .5, .5, np.nan], size=p.shape)
    p[np.arange(len(order)), order] = np.nan
    scores = ScoreMatrix(torch.from_numpy(te), names, source_indices=order, estimator="gaussian",
                         p_values=torch.from_numpy(p))
    fdr = tnx.FDR(use_p_values=True, alpha=.05, top_k=top_k, dpi_trim=trim, dpi_trim_threshold=threshold)
    ref = fdr(scores, device="cpu")
    if plan is not None:
        run, fan, records = plan
        monkeypatch.setattr(_storage.Workspace, "sort_plan",
                            lambda self, count, record, held=0: (run, fan, records * record))
    result = fdr(scores, device="cpu", storage="mmap", storage_dir=tmp_path)
    _networks(ref, result)
    assert result.scores is None
    del result
    gc.collect()
    assert not list(tmp_path.iterdir())


def _cached_bytes(array):
    """The bytes of the file of a Workspace array in the file cache (mincore of a mapping of its own)."""
    import ctypes
    import mmap
    libc = ctypes.CDLL(None, use_errno=True)
    libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_ubyte)]
    mapping = mmap.mmap(_storage.file_descriptor(array), array.nbytes, prot=mmap.PROT_READ)
    view = np.frombuffer(mapping, dtype=np.uint8)
    pages = (ctypes.c_ubyte * ((array.nbytes + mmap.PAGESIZE - 1) // mmap.PAGESIZE))()
    assert libc.mincore(ctypes.c_void_p(view.ctypes.data), array.nbytes, pages) == 0
    cached = sum(page & 1 for page in pages) * mmap.PAGESIZE
    del view
    mapping.close()
    return cached


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads the file cache through mincore")
@pytest.mark.parametrize("plan", [(140_000, 20, 80_004), (3_000_000, 2, 262_140)], ids=["merges", "one-run"])
def test_the_native_passes_leave_their_files_out_of_the_file_cache(tmp_path, plan):
    """The native passes of the mapped selection (cutoff, order, network) read and write their files in order through
    buffers, write each one back and drop the pages they are done with from the file cache: after them the file
    cache holds at most a buffer of each file and about a row of the score files (sorts in one run, and in runs with
    many merges), and the passes give the network of the edges in their order."""
    import mmap
    from tenex import gaussian_te
    native = gaussian_te._module(False)
    s, n = 600, 700
    rng = np.random.default_rng(31)
    p, te = rng.random((s, n)), rng.random((s, n)).astype(np.float32)
    src = torch.from_numpy(np.arange(s, dtype=np.int64))
    count = s * (n - 1)
    run, fan, window = plan
    with _storage.storage_options("mmap", tmp_path, None) as ws:
        # (the scores in files of the workspace, as a pipeline leaves them, which the passes read row by row)
        p_file, te_file = ws.array(p.shape, np.float64), ws.array(te.shape, np.float32)
        p_file[:], te_file[:] = p, te
        p_file.flush()
        te_file.flush()
        scores = (torch.from_numpy(p_file), *_storage.file_of(p_file))
        values = ws.array((2, count), np.float64)
        cutoff, left, through = native.mapped_cutoff(*scores, src, torch.from_numpy(values),
                                                     _storage.file_descriptor(values), 1.0, 0, run, fan, window)
        assert (left, through) == (count, count) and _cached_bytes(values) <= window, _cached_bytes(values)
        edges = ws.array((2, count * 12), np.uint8)
        half, selected = native.mapped_order(*scores, torch.from_numpy(te_file), *_storage.file_of(te_file), src,
                                             torch.from_numpy(edges), _storage.file_descriptor(edges), cutoff, 0, 0,
                                             count, run, fan, window)
        assert selected == count and _cached_bytes(edges) <= window, _cached_bytes(edges)
        # (the score files written through the mapping hold folios of up to 512 pages, which a pass drops whole)
        assert max(_cached_bytes(p_file), _cached_bytes(te_file)) <= 512 * mmap.PAGESIZE + 2 * n * 8, \
            (_cached_bytes(p_file), _cached_bytes(te_file))
        pairs, weights = ws.array((count, 2), np.int64), ws.array((count,), np.float32)
        native.mapped_edges(torch.from_numpy(edges), _storage.file_descriptor(edges), half, False, count, src, n,
                            torch.from_numpy(pairs), _storage.file_descriptor(pairs), torch.from_numpy(weights),
                            _storage.file_descriptor(weights), window)
        assert max(_cached_bytes(edges), _cached_bytes(pairs), _cached_bytes(weights)) <= window
        order = np.lexsort((np.arange(count), -te[np.arange(s)[:, None] != np.arange(n)[None, :]].reshape(-1)))
        rows, cols = np.nonzero(np.arange(s)[:, None] != np.arange(n)[None, :])
        assert np.array_equal(pairs[:, 0], rows[order]) and np.array_equal(pairs[:, 1], cols[order])
        assert np.array_equal(weights, te[rows, cols][order])


def test_the_sort_plan_takes_the_available_host_memory(tmp_path, monkeypatch):
    """The plan of an external sort (Workspace.sort_plan) takes the host memory available beside its held bytes: runs
    of as many records as it holds beside two windows, merges of sqrt(bytes / page) runs through buffers of the bytes
    over fan + 3,
    and a ValueError below sort_least; the least room holds runs few enough for two merge passes."""
    monkeypatch.setattr(_storage, "mapped_cache", lambda: 0)     # (no file cache that the process maps)
    from tenex.inference import surrogate_testing
    page = _storage.PAGE
    for room in (64 << 30, 100 << 20, 3 << 20, 300 << 10):
        monkeypatch.setattr(surrogate_testing, "_available_host_bytes", lambda room=room: room)
        with _storage.storage_options("mmap", tmp_path, None) as ws:
            for count, record in ((10 ** 9, 20), (10 ** 6, 8), (5, 12)):
                if room - 4096 < _storage.sort_least(count, record):
                    with pytest.raises(ValueError, match="to sort"):
                        ws.sort_plan(count, record, held=4096)
                    continue
                run, fan, window = ws.sort_plan(count, record, held=4096)
                # (the buffers beside the memory of the kernel and their page tables)
                space = (room - 4096 - _storage.KERNEL_IO) * page // (page + 8)
                assert fan == max(2, int((space // page) ** .5)) and window % record == 0, (run, fan, window)
                assert run == min(count, (space - 3 * window) // record) and (fan + 4) * window <= space
                assert 4096 + _storage.KERNEL_IO + space + space // page * 8 <= room
    for n, s, top_k in ((100, 100, 0), (3000, 40, 0), (2000, 2000, 5000)):
        tested = s * (n - 1)
        kept = top_k or tested
        for trim in (False, True):
            least = _storage.selection_least(n, s, top_k, trim)
            sorts = max(_storage.sort_least(tested, 8), _storage.sort_least(tested, 20 if top_k else 12))
            assert least >= max(32 * n, 12 * n + sorts)
            if trim:
                need, dense = _storage.trim_bytes(n, s, kept)
                assert least >= need + 2 * page and need >= 16 * n + 8 * kept + min(4 * s * n, 8 * kept)
                assert dense == (4 * s * n <= 8 * kept)
    for count, record in ((10 ** 9, 20), (10 ** 7, 12), (1000, 8)):
        least = _storage.sort_least(count, record)
        fan = max(2, int((least // page) ** .5))
        runs = -(-count * record // least)
        assert fan ** 2 >= runs or runs <= fan * fan + fan, (count, record, least, fan, runs)
        assert least >= 4 * page


def test_the_room_of_the_passes_leaves_out_the_mapped_file_cache(tmp_path, monkeypatch):
    """The blocks and passes of storage="mmap" take the available host memory less the file cache that the processes
    of the cgroup map (the code of the libraries in use, which the room of a check counts as clean cache; read from
    memory.stat on Linux, file_mapped less shmem), never less than their least; the checks read the room of the
    checks of the estimator, so that a selection whose check passed never refuses for the mapped cache."""
    from tenex.inference import surrogate_testing
    monkeypatch.setattr(surrogate_testing, "_available_host_bytes", lambda: 64 << 20)
    monkeypatch.setattr(_storage, "mapped_cache", lambda: 5 << 20)
    with _storage.storage_options("mmap", tmp_path, None) as ws:
        assert _storage.selection_room() == 59 << 20
        assert ws.write_rows(1 << 20, 1 << 10) == 59 and ws.block(1 << 20, 1 << 10) == 59
        ws.need(60 << 20, "the selection")
        with pytest.raises(ValueError, match="the selection"):
            ws.need(65 << 20, "the selection")
        run, fan, window = ws.sort_plan(10 ** 8, 8)
        space = ((59 << 20) - _storage.KERNEL_IO) * _storage.PAGE // (_storage.PAGE + 8)
        assert run == (space - 3 * window) // 8
        monkeypatch.setattr(_storage, "mapped_cache", lambda: 64 << 20)
        least = _storage.sort_least(10 ** 6, 8)
        run, fan, window = ws.sort_plan(10 ** 6, 8)               # (the least, not a refusal)
        space = (least - _storage.KERNEL_IO) * _storage.PAGE // (_storage.PAGE + 8)
        assert run == (space - 3 * window) // 8
    monkeypatch.undo()
    if sys.platform.startswith("linux") and os.path.isfile("/proc/self/cgroup"):
        path = open("/proc/self/cgroup").read().strip().split("::")[-1]
        stat = dict(line.split() for line in open(f"/sys/fs/cgroup{path}/memory.stat"))
        assert 0 <= _storage.mapped_cache() <= int(stat["file_mapped"])


def test_the_selection_checks_its_kernels_outside_max_host_memory(tmp_path, monkeypatch):
    """The check of the selection before the scores counts its least room within max_host_memory and the kernels
    that the estimator may still load against the available host memory alone (as the initialization of the
    runtime): kernels larger than max_host_memory do not refuse a selection whose least room fits, and a refusal for
    the kernels names them."""
    monkeypatch.setattr(_storage, "mapped_cache", lambda: 0)     # (no file cache that the process maps)
    from tenex.inference import surrogate_testing
    monkeypatch.setattr(surrogate_testing, "_available_host_bytes", lambda: 1 << 30)
    n = 70
    size = _storage.VECTOR_BYTES * n + _storage.selection_least(n, n, 0, True)
    with _storage.storage_options("mmap", tmp_path, "40MiB") as ws:
        ws.check_fdr(n, n, 0, True, held=50 << 20)
        with pytest.raises(ValueError, match="within max_host_memory"):
            with _storage.storage_options("mmap", tmp_path, size - 1):
                _storage.current.get().check_fdr(n, n, 0, True)
        ws.check_fdr(n, n, 0, True, held=(1 << 30) - size)
        with pytest.raises(ValueError, match="kernels that the estimator may still load"):
            ws.check_fdr(n, n, 0, True, held=(1 << 30) - size + 1)


def test_a_storage_folder_in_memory_is_refused(tmp_path, monkeypatch):
    """storage="mmap" refuses a storage_dir on a file system that keeps its files in host memory (tmpfs, ramfs) before
    it makes any file, and without storage_dir it takes the system temporary folder on a disk, else the cache folder
    of TENEX."""
    import tempfile
    from pathlib import Path
    from tenex import _hooks
    from tenex.utils import cache_root
    memory = {str(tmp_path / "ram")}
    real = _storage.memory_file_system
    monkeypatch.setattr(_storage, "memory_file_system",
                        lambda directory: "tmpfs" if str(directory) in memory else None)
    with pytest.raises(ValueError, match="tmpfs"):
        with _storage.storage_options("mmap", tmp_path / "ram", None):
            pass
    assert not (tmp_path / "ram").exists()
    temporary = Path(tempfile.gettempdir()).resolve()
    memory.add(str(temporary))
    with _hooks.override(cache_dir=str(tmp_path / "cache")):
        with _storage.storage_options("mmap", None, None) as ws:
            assert ws.directory == (Path(cache_root()) / "storage").resolve() == (tmp_path / "cache" / "storage")
        memory.clear()
        with _storage.storage_options("mmap", None, None) as ws:
            assert ws.directory == temporary
    if sys.platform.startswith("linux") and Path("/dev/shm").is_dir():
        assert real(Path("/dev/shm/tenex")) == "tmpfs"


def test_mapped_p_values_of_heavy_tailed_data_equal_those_in_memory(tmp_path):
    """On heavy-tailed data (Student t with 1.5 degrees of freedom and outlying samples) the p-values of pairs above
    the bound of the heavy tail (limit_p_values) are the same with storage="mmap" as in memory, bit for bit, and so
    are the TE and the networks of a pipeline."""
    from tenex import gaussian_te
    rng = np.random.default_rng(3)
    x = rng.standard_t(1.5, size=(80, 300))
    x[:, ::37] *= 50
    limited = []
    real = gaussian_te.limit_p_values

    def spy(*args, **kwargs):
        out = real(*args, **kwargs)
        limited.append(out)
        return out
    estimator = tnx.GaussianTE(outputs=("te", "p_values"))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(gaussian_te, "limit_p_values", spy)
        ref = estimator(x, device="cpu")
        mapped = estimator(x, device="cpu", storage="mmap", storage_dir=tmp_path)
    assert sum(limited) > 0, limited
    _equal(ref.p_values, mapped.p_values)
    _equal(ref.matrix, mapped.matrix)
    assert int((ref.p_values == 1).sum()) > 80
    pipe = estimator | tnx.FDR(use_p_values=True, alpha=.05, dpi_trim=True)
    _networks(pipe(x, device="cpu"), pipe(x, device="cpu", storage="mmap", storage_dir=tmp_path))


def test_mapped_bh_uses_all_tests_and_last_passing_rank(tmp_path):
    # Ranks 1 and 3 fail, ranks 2 and 4 pass. The two p-values above alpha
    # still contribute to the denominator of six.
    p = np.array([[np.nan, 0.019, 0.019], [.039, np.nan, .039], [.8, .9, np.nan]])
    scores = ScoreMatrix(torch.ones((3, 3)), np.arange(3), p_values=torch.from_numpy(p))
    pipe = tnx.Pipeline(tnx.FDR(use_p_values=True, alpha=.06, dpi_trim=False))
    kw = dict(storage="mmap", storage_dir=tmp_path, device="cpu")
    _networks(pipe(scores, device="cpu"), pipe(scores, **kw))
    p[0, 1] = -1
    with pytest.raises(ValueError, match="1 p-values.*0 -> 1"):
        pipe(scores, **kw)
    assert _storage.current.get() is None


def test_inmem_matches_default_storage():
    data = np.random.default_rng(12).normal(size=(8, 64))
    estimator = tnx.GaussianTE()
    rule = tnx.FDR(use_p_values=True, top_k=10)
    pipe = estimator | rule
    default = pipe(data, device="cpu")
    explicit = pipe.run(data, device="cpu", storage="inmem")
    scores = estimator(data, device="cpu", storage="inmem")
    separate = rule(scores, device="cpu", storage="inmem")
    for result in (default, explicit, separate):
        assert result.plan["storage"] == "inmem"
    _networks(default, explicit)
    _networks(default, separate)


def test_options_and_preflight(tmp_path, monkeypatch):
    x = np.ones((5, 32))
    pipe = tnx.GaussianTE() | tnx.FDR(use_p_values=True)
    kw = dict(storage="mmap", device="cpu", storage_dir=tmp_path)
    for invalid in ("auto", "memory"):
        with pytest.raises(ValueError, match="storage must be 'inmem' or 'mmap'"):
            pipe(x, storage=invalid, device="cpu")
    with pytest.raises(ValueError, match="storage_dir"):
        pipe(x, storage_dir=tmp_path)
    with pytest.raises(ValueError, match="require storage='mmap'"):
        pipe(x, storage="inmem", max_host_memory="1GiB", device="cpu")
    with pytest.raises(ValueError, match="max_host_memory"):
        pipe(x, max_host_memory=-1, **kw)
    with pytest.raises(ValueError, match="mmap"):
        (tnx.GaussianTE() | tnx.FDR())(x, **kw)
    with pytest.raises(ValueError, match="mmap"):
        (tnx.HistogramTE() | tnx.FDR())(x, **kw)
    with pytest.raises(ValueError, match="max_host_memory"):
        pipe(x, max_host_memory=1, **kw)
    monkeypatch.setattr(_storage.shutil, "disk_usage", lambda path: SimpleNamespace(free=1))
    with pytest.raises(OSError, match="disk space"):
        pipe(x, **kw)
    assert not list(tmp_path.iterdir())
    assert _storage.current.get() is None


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
def test_mapped_forced_write_blocks(tmp_path, device, monkeypatch):
    from tenex import gaussian_te

    # Force small blocks in the native CPU routine and host writes of CUDA results.
    data = np.random.default_rng(12).normal(size=(31, 128))
    data[3, 1:] = 2 * data[0, :-1]
    names = np.array([f"g{i}" for i in range(len(data))])
    pipe = tnx.GaussianTE(output_dtype="float32") | tnx.FDR(use_p_values=True, alpha=.05)
    kwargs = dict(device=device, keep_scores=True, variable_names=names, sources=names[::-1])
    expected = pipe(data, **kwargs)
    monkeypatch.setattr(_storage.Workspace, "write_rows", lambda self, width, total, held=0, room=None: 4)
    monkeypatch.setattr(gaussian_te, "RESULT_INLINE_BYTES", 1)
    result = pipe(data, storage="mmap", storage_dir=tmp_path, **kwargs)
    assert torch.isinf(result.scores.matrix[0, 3])
    _networks(expected, result)
    for key in ("matrix", "partial_correlation", "p_values"):
        _equal(getattr(expected.scores, key), getattr(result.scores, key))


def test_mapped_cleanup_on_native_error(tmp_path, monkeypatch):
    from tenex import gaussian_te

    scores = ScoreMatrix(torch.ones((4, 4)), np.arange(4), p_values=torch.zeros((4, 4)))
    native = gaussian_te._module(False)

    def fail(*args):
        raise RuntimeError("failed sort")

    monkeypatch.setattr(native, "mapped_cutoff", fail)
    rule = tnx.FDR(use_p_values=True)
    with pytest.raises(RuntimeError, match="failed sort"):
        rule(scores, device="cpu", storage="mmap", storage_dir=tmp_path)
    gc.collect()
    assert _storage.current.get() is None
    assert not list(tmp_path.iterdir())
    assert rule(scores, device="cpu").plan["storage"] == "inmem"


def test_the_blocks_take_the_available_host_memory(tmp_path, monkeypatch):
    """Without max_host_memory the blocks and writes of storage="mmap" take the host memory that is available (no
    limit of a fixed size): host_room within the storage is the available memory, a write step holds as many rows as
    it allows beside its held bytes (at least one row), and a block refuses only a room below one item. With
    max_host_memory the room is at most that."""
    monkeypatch.setattr(_storage, "mapped_cache", lambda: 0)     # (no file cache that the process maps)
    from tenex import _memory_plan
    from tenex.inference import surrogate_testing
    monkeypatch.setattr(surrogate_testing, "_available_host_bytes", lambda: 64 << 30)
    with _storage.storage_options("mmap", tmp_path, None) as ws:
        assert ws.limit is None and _memory_plan.host_room() == 64 << 30
        assert ws.write_rows(1 << 10, 1 << 40) == (64 << 30) >> 10
        assert ws.write_rows(1 << 10, 1 << 40, held=32 << 30) == (32 << 30) >> 10
        assert ws.write_rows(1 << 10, 1 << 40, room=1 << 20) == 1 << 10
        assert ws.write_rows(1 << 10, 5) == 5 and ws.write_rows(1 << 40, 5) == 1
        assert ws.block(1 << 10, 1 << 40, held=1 << 30) == (63 << 30) >> 10
        with pytest.raises(ValueError, match="one block"):
            ws.block(1 << 40, 5)
        least = _storage.VECTOR_BYTES * 100 + _storage.selection_least(100, 100, 0, True)
        ws.check_fdr(100, 100, 0, True, held=(64 << 30) - least)
        with pytest.raises(ValueError, match="the selection"):      # (the held bytes beside the least room)
            ws.check_fdr(100, 100, 0, True, held=(64 << 30) - least + 1)
    with _storage.storage_options("mmap", tmp_path, "2GiB") as ws:
        assert ws.limit == 2 << 30 and _memory_plan.host_room() == 2 << 30
    assert _storage.current.get() is None


def test_the_cpu_plan_of_mapped_outputs_counts_the_writes_of_a_source_row(tmp_path, monkeypatch):
    """With mapped outputs the CPU route of gaussian_te.compute plans no host outputs but the dirty pages of one source
    row of its three float64 outputs (24 bytes a variable), and sizes each part of the sources against the room beside
    the native work space of its block of targets (the fixed part and the work of the plan)."""
    from tenex import gaussian_te
    n, s, T = 23, 23, 90
    common = dict(sample_major=False, sparse_rows=False, n_sources=s, n_conditions=0, starts=np.array([0]), tau=1,
                  history=1, history_step=1, lags=(0,), lead=0, want=(True, True, True), segment_standardize=True,
                  te_dtype="float32")
    plain = gaussian_te.cpu_host_plan((n, T), np.float32, **common)
    with _storage.storage_options("mmap", tmp_path, None) as ws:
        out = tuple(ws.array((s, n), np.float64) for _ in range(3))
        plan = gaussian_te.cpu_host_plan((n, T), np.float32, out=out, **common)
        assert plan["outputs"] == 0 and plan["given"] == 0 and plan["dirty"] == 24 * n
        assert plan["least"] - plan["dirty"] < plain["least"]
        helds = []
        real = _storage.Workspace.write_rows

        def write_rows(self, width, total, held=0, room=None):
            helds.append((width, held))
            return real(self, width, total, held, room)
        monkeypatch.setattr(_storage.Workspace, "write_rows", write_rows)
        x = np.random.default_rng(5).normal(size=(n, T))
        gaussian_te.compute(x, np.arange(s), [], outputs=("te", "partial_correlation", "p_values"), out=out,
                            out_rows=np.arange(s), te_dtype="float64")
    assert any(w == 24 * n and h >= plan["fixed"] + plan["work"](1) for w, h in helds), helds


def test_the_heavy_tail_blocks_of_mapped_p_values_count_their_writes(tmp_path, monkeypatch):
    """With mapped p-values a block of the heavy-tail rule holds, beside its mask and float64 products (9 bytes a
    pair), the dirty pages of the p-values that it sets (8 bytes a pair)."""
    from tenex import _memory_plan, gaussian_te
    width = 50
    factor = np.full(width, 10.0)
    monkeypatch.setattr(_memory_plan, "host_room", lambda: 17 * width * 7 + 5)
    first = next(gaussian_te.heavy_tail_blocks(factor, np.arange(width), 10, 0.0))
    assert first[1] - first[0] == 7 * 17 // 9
    with _storage.storage_options("mmap", tmp_path, None):
        first = next(gaussian_te.heavy_tail_blocks(factor, np.arange(width), 10, 0.0))
    assert first[1] - first[0] == 7


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_the_mapped_pipeline_check_counts_the_kernels_of_the_estimator(tmp_path, monkeypatch):
    """The check of a pipeline with storage="mmap" on a GPU holds, beside the least block of the selection, the kernels
    that cuBLAS may load for the shapes of the products of the estimator after the check (as the check of the
    in-memory route does), so that the selection after the scores does not find less room than it checked."""
    from tenex import gaussian_te
    helds = []
    real = _storage.Workspace.check_fdr

    def check_fdr(self, n, s, top_k, trim, scores=0, held=0):
        helds.append(held)
        return real(self, n, s, top_k, trim, scores, held)
    monkeypatch.setattr(_storage.Workspace, "check_fdr", check_fdr)
    x = np.random.default_rng(3).normal(size=(40, 120))
    pipe = tnx.GaussianTE(gemm_precision="float32") | tnx.FDR(use_p_values=True)
    pipe(x, device="cuda", storage="mmap", storage_dir=tmp_path)
    assert helds and helds[0] >= gaussian_te.shape_kernel_bytes([0], "auto", "float32"), helds


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_the_writes_of_a_gpu_call_leave_its_reservations_their_room(tmp_path, monkeypatch):
    """The writes of the results of a GPU call into mapped outputs size their dirty pages against the room of the call
    less the reservations of the running calls (call_host_room: the kernels that the call may still load), not
    against the whole available memory, and the host plan of the call counts the result pieces of these host writes
    (the outputs never stay on the device)."""
    from tenex import gaussian_te
    rooms, writes = [], []
    real = _storage.Workspace.write_rows

    def write_rows(self, width, total, held=0, room=None):
        rooms.append(room)
        return real(self, width, total, held, room)
    monkeypatch.setattr(_storage.Workspace, "write_rows", write_rows)
    real_plan = gaussian_te.gpu_host_plan
    monkeypatch.setattr(gaussian_te, "gpu_host_plan",
                        lambda *a, **k: writes.append(k.get("host_writes")) or real_plan(*a, **k))
    monkeypatch.setattr(gaussian_te, "RESULT_INLINE_BYTES", 1)
    x = np.random.default_rng(6).normal(size=(40, 120))
    tnx.GaussianTE(outputs=("te", "p_values"))(x, device="cuda", storage="mmap", storage_dir=tmp_path)
    assert any(room is not None for room in rooms), rooms
    assert writes and all(writes), writes       # (the host plan counts the result pieces of the host writes)

def test_mapped_arrays_without_posix_fallocate(tmp_path, monkeypatch):
    """On a platform without posix_fallocate (macOS, Windows) the files of storage="mmap" are written as zeros before
    they are mapped: the network and the scores have the bits of the in-memory route and no file remains."""
    monkeypatch.delattr(_storage.os, "posix_fallocate", raising=False)
    data = np.random.default_rng(8).normal(size=(17, 90))
    pipe = tnx.GaussianTE(outputs=("te", "p_values")) | tnx.FDR(use_p_values=True, alpha=.2)
    ref = pipe(data, device="cpu", keep_scores=True)
    result = pipe(data, device="cpu", keep_scores=True, storage="mmap", storage_dir=tmp_path)
    _networks(ref, result)
    for key in ("matrix", "p_values"):
        _equal(getattr(ref.scores, key), getattr(result.scores, key))
    del result
    gc.collect()
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("error", [OSError(28, "No space left on device"), KeyboardInterrupt()])
def test_a_full_disk_or_an_interrupt_leaves_no_file(tmp_path, monkeypatch, error):
    """A file of storage="mmap" that the disk cannot hold (ENOSPC of the allocation) raises that OSError, and an
    interrupt in the middle of the selection goes to the caller; neither leaves a file in the storage folder or the
    storage of the call active."""
    from tenex import gaussian_te
    data = np.random.default_rng(9).normal(size=(13, 80))
    pipe = tnx.GaussianTE(outputs=("te", "p_values")) | tnx.FDR(use_p_values=True, alpha=1.0)
    if isinstance(error, OSError):
        def fallocate(*args):
            raise error
        monkeypatch.setattr(_storage.os, "posix_fallocate", fallocate, raising=False)
    else:
        def order(*args):
            raise error
        monkeypatch.setattr(gaussian_te._module(False), "mapped_order", order)
    with pytest.raises(type(error)):
        pipe(data, device="cpu", storage="mmap", storage_dir=tmp_path)
    gc.collect()
    assert not list(tmp_path.iterdir())
    assert _storage.current.get() is None


def test_the_fallback_files_hold_their_blocks_before_they_are_mapped(tmp_path, monkeypatch):
    """Without posix_fallocate the file of a mapped array has every block written before it is mapped (a sparse file
    could fault later when the disk is full)."""
    monkeypatch.delattr(_storage.os, "posix_fallocate", raising=False)
    allocated = []
    real = _storage.np.memmap

    def memmap(f, *args, **kwargs):
        allocated.append(_storage.os.fstat(f.fileno()).st_blocks * 512)
        return real(f, *args, **kwargs)
    monkeypatch.setattr(_storage.np, "memmap", memmap)
    with _storage.storage_options("mmap", tmp_path, None) as ws:
        array = ws.array((300, 1000), np.float64)
    assert allocated and allocated[0] >= array.nbytes, allocated


@pytest.mark.skipif(sys.platform.startswith("win"), reason="POSIX unlinks a temporary file at its creation")
def test_a_mapped_file_has_no_name_while_it_is_mapped(tmp_path):
    """A file of storage="mmap" has no name in the storage folder even while it is mapped (an unnamed temporary file),
    so no exit of the process, also one that runs no cleanup code, leaves it behind."""
    with _storage.storage_options("mmap", tmp_path, None) as ws:
        array = ws.array((64, 64), np.float64)
        array[:] = 1.0
        array.flush()
        assert not list(tmp_path.iterdir())
        assert float(array.sum()) == 64 * 64

def test_the_pipeline_checks_the_disk_of_the_selection_before_the_scores(tmp_path, monkeypatch):
    """The check of a pipeline with storage="mmap" refuses before the scores (OSError, no work of the estimator) when
    the free disk space holds the score files but not the sort runs and the networks of the selection at their
    largest number, and runs when it holds them."""
    from tenex import gaussian_te
    n, T = 21, 80
    data = np.random.default_rng(10).normal(size=(n, T))
    pipe = tnx.GaussianTE(outputs=("te", "p_values")) | tnx.FDR(use_p_values=True, alpha=1.0)
    scores = n * n * (4 + 8)
    tested = n * (n - 1)
    # (the sorts and networks of the selection: 44 bytes for each candidate pair, 64 with the DPI trim; with top_k 40
    # for each candidate and 20 for each kept edge, or 64 for each kept edge with the trim when that is more)
    cases = ((0, False), (0, True), (10, False), (10, True), (999, True))
    assert [_storage.selection_disk(1000, k, t) for k, t in cases] == [44_000, 64_000, 40_200, 40_200, 63_936]
    worst = scores + _storage.selection_disk(tested, 0, pipe.selector.dpi_trim)
    work = []
    real = gaussian_te.compute
    monkeypatch.setattr(gaussian_te, "compute",
                        lambda data, *a, **k: work.append(np.shape(data)) or real(data, *a, **k))
    monkeypatch.setattr(_storage.shutil, "disk_usage", lambda path: SimpleNamespace(free=worst - 1))
    with pytest.raises(OSError, match="disk space"):
        pipe(data, device="cpu", storage="mmap", storage_dir=tmp_path)
    assert not [shape for shape in work if n in shape], work      # (at most the small inputs of the route ran)
    monkeypatch.setattr(_storage.shutil, "disk_usage", lambda path: SimpleNamespace(free=10 * worst))
    pipe(data, device="cpu", storage="mmap", storage_dir=tmp_path)

_SWEEP_SCRIPT = r"""
import gc, hashlib, json, os, sys, time
import numpy as np, torch
import tenex as tnx
from tenex import _storage, gaussian_te
from tenex._memory_plan import MemoryRefusal, host_room
from tenex.inference import _mapped_fdr
from tenex.inference.surrogate_testing import _release_free_heap
os.sched_setaffinity(0, set(sorted(os.sched_getaffinity(0))[:2]))
device, case, warm, k, folder = sys.argv[1], sys.argv[2], sys.argv[3] == "warm", sys.argv[4], sys.argv[5]
n, T = (3000, 400) if device == "cuda" else (600, 300)
if device == "cpu" and case in ("selection", "sort"):
    n = 1500
out = {"case": case}
state = {"scores": False}
kept = []


room_of = host_room                                 # (the room of the checks)


def ballast(least):
    if k == "none":
        return
    gc.collect(); gaussian_te.release_host_pieces(); _release_free_heap()
    target = least + int(float(k) * (1 << 20))
    kept.append(np.ones(max(0, int(room_of() - target - (32 << 20))) // 8))
    for _ in range(12):                             # (the room moves with the ballast: top it up from above, by
        extra = int(room_of() - target)            # halves)
        if extra < 1 << 20:
            break
        kept.append(np.ones(extra // 16))
    out["room"], out["least"] = room_of() - least, least


if case == "estimator" and device == "cuda":
    real = gaussian_te.check_gpu_host
    def check(plan, what):
        if f"({n:,} variables" in what and "room" not in out:
            ballast(plan["need"])
        return real(plan, what)
    gaussian_te.check_gpu_host = check
elif case == "estimator":
    real = gaussian_te.cpu_target_block
    def check(plan, n_vars, what):
        if n_vars == n and "room" not in out:
            ballast(plan["least"])
        return real(plan, n_vars, what)
    gaussian_te.cpu_target_block = check
elif case == "pipeline":
    real = _storage.Workspace.check_fdr
    def check(self, n_, s_, top_k, trim, scores=0, held=0):
        if n_ == n and "room" not in out:
            ballast(_storage.VECTOR_BYTES * n_ + _storage.selection_least(n_, s_, top_k, trim) + int(held))
        return real(self, n_, s_, top_k, trim, scores, held)
    _storage.Workspace.check_fdr = check
else:
    # (at the check of the selection of the scores made before, after the first copy from the device)
    real = _storage.Workspace.need
    state["selecting"] = False
    def need(self, size, what, kernels=0):
        if what == "the selection" and state["selecting"] and "room" not in out:
            ballast(size)
        return real(self, size, what, kernels)
    _storage.Workspace.need = need
names = np.array([f"g{i}" for i in range(n)])
x = np.random.default_rng(4).normal(size=(n, T)).astype(np.float32)
x[7, 1:] = x[2, :-1]
estimator = tnx.GaussianTE(outputs=("te", "p_values"))
selector = tnx.FDR(alpha=1.0, use_p_values=True, dpi_trim=case != "sort")
storage = dict(storage="mmap", storage_dir=folder)
try:
    if warm:                                        # a small mapped pipeline of the route first
        small = tnx.ExpressionData(x[:30].copy(), variable_names=names[:30])
        (estimator | selector)(small, device=device, **storage)
    data = tnx.ExpressionData(x, variable_names=names)
    if case in ("selection", "sort"):
        scores = estimator(data, device=device)
        state["scores"] = state["selecting"] = True
        start = time.perf_counter()
        result = selector(scores, device=device, **storage)
        out["seconds"] = time.perf_counter() - start
    else:
        real_call = type(estimator).__call__
        def call(self, *args, **kwargs):
            r = real_call(self, *args, **kwargs)
            state["scores"] = True
            return r
        type(estimator).__call__ = call
        result = (estimator | selector)(data, device=device, **storage)
    grn = result.grn
    digest = hashlib.sha256()
    for values in (grn.pairs, grn.edge_scores):                 # (in pieces: the network can exceed the room)
        for a in range(0, len(values), 1 << 16):
            digest.update(np.ascontiguousarray(values[a:a + (1 << 16)].cpu().numpy()).tobytes())
    out["edges"] = digest.hexdigest()
    out["outcome"] = "ran"
except MemoryRefusal as error:
    out["outcome"] = "refused after the scores" if state["scores"] else "refused before the work"
    out["text"] = str(error)[-200:]
except ValueError as error:
    if "storage='mmap' needs" not in str(error):
        raise
    out["outcome"] = "refused after the scores" if state["scores"] else "refused before the work"
    out["text"] = str(error)[-200:]
gc.collect()
out["files"] = len(os.listdir(folder))
print(json.dumps(out), flush=True)
"""


@pytest.mark.slow
@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="runs children in cgroups of systemd scopes")
@pytest.mark.parametrize("warm", ["cold", "warm"])
@pytest.mark.parametrize("case", ["estimator", "pipeline", "selection", "sort"])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
def test_mapped_storage_runs_or_refuses_before_its_work_in_a_cgroup(tmp_path, device, case, warm):
    """GaussianTE | FDR(alpha=1, use_p_values=True, dpi_trim=True) with storage="mmap" (3,000 variables and 400 samples
    on a GPU, 600 and 300 on the CPU, 1,500 for the selection there, a process bound to 2 CPUs: every tested pair is
    selected), with ballast in a cgroup of 6 GiB that leaves 1 to 16 MiB above the least room of a check (and 2 MiB
    below it for the estimator): the host check of the estimator (its plan), the check of the pipeline before the
    scores (the least room of the selection beside the kernels of the estimator; the estimator then refuses a room
    below its plan), or the selection of scores made before (case selection; case sort without the DPI trim, whose
    least room is that of its external sorts, so that they run in many runs and merges). Below the least room of the
    estimator the call refuses before its work, above the least room of the estimator or the selection the call runs
    with the edges of a run without ballast; none refuses after the scores, none is ended by the out-of-memory
    killer, and no file stays in the storage folder. In the first call of a process (cold) and after a small mapped
    pipeline of the route (warm)."""
    import child_hooks
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    reason = child_hooks.cgroup_scope_reason()
    if reason:
        pytest.skip(reason)
    free = child_hooks.run_in_scope(_SWEEP_SCRIPT, device, case, warm, "none", str(tmp_path))
    assert free.returncode == 0, free.stderr[-3000:]
    first = json.loads(free.stdout.strip().splitlines()[-1])
    assert first["outcome"] == "ran" and first["files"] == 0, first
    # (offsets above the least room of the check of the pipeline and of the selection: below it the call refuses
    # with a ValueError before the scores, which the case estimator covers)
    offsets = (-2, 1, 2, 4, 8, 16) if case == "estimator" else (1, 2, 4, 8, 16)
    for k in offsets:
        done = child_hooks.run_in_scope(_SWEEP_SCRIPT, device, case, warm, k, str(tmp_path), memory_max=6 << 30)
        assert not child_hooks.killed(done.returncode), (k, done.stdout[-600:], done.stderr[-600:])
        assert done.returncode == 0, (k, done.stderr[-3000:])
        out = json.loads(done.stdout.strip().splitlines()[-1])
        assert out["files"] == 0, (k, out)
        assert out["outcome"] in ("ran", "refused before the work"), (k, out)
        if out["outcome"] == "ran":
            assert out["edges"] == first["edges"], (k, out)
        if k >= 0:
            assert abs(out["room"] - (k << 20)) < 1 << 20, (k, out)     # (the room of the case)
        if case != "pipeline":
            # (below the least room of the check the call refuses before its work; the check of the pipeline holds
            # the least block of the selection, and the estimator then refuses a room below its own plan)
            if k >= 0:
                assert out["outcome"] == "ran", (k, out)
            elif out["least"] > 2 << 20:            # (a least room below 2 MiB leaves ballast nothing to take)
                assert out["outcome"] == "refused before the work", (k, out)

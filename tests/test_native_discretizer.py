"""The native FSBW-L discretizer: the chunked one-pass form and the 32-genes-per-block statistics give the bins and
the TE of the one-thread-per-gene kernel and of the whole-matrix form bit for bit."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.cuda
if not torch.cuda.is_available():
    pytest.skip("CUDA is not available", allow_module_level=True)

from tenex import _hooks  # noqa: E402
from tenex.native import _run_native_pipeline# noqa: E402


def _data(n_vars, n_time, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.gamma(0.4, 2.0, size=(n_vars, n_time)).astype(np.float32)
    x[rng.random((n_vars, n_time)) < 0.7] = 0.0           # sparse rows, as single-cell counts
    x[0] = 1.0                                            # a constant gene
    return x, np.array([f"g{i}" for i in range(n_vars)])


def _run(x, names, env, **kw):
    switches = dict(dict.fromkeys(("fsbw_force_chunked", "fsbw_chunk_genes", "fsbw_stats_one_thread")), **env)
    with _hooks.override(**switches):
        r = _run_native_pipeline(x, names, None, device=0, return_te=True, return_bins=True,
                                infer_network=False, **kw)
        return np.asarray(r.matrix), np.asarray(r.bin_arrs).astype(np.int64)


def _same(a, b):
    return np.array_equal(a[0].view(np.uint32), b[0].view(np.uint32)) and np.array_equal(a[1], b[1])


@pytest.mark.parametrize("kw", [{}, {"bin_max_fix": 8}])
def test_chunked_one_pass_equals_whole_matrix(kw):
    x, names = _data(300, 517)
    whole = _run(x, names, {}, **kw)
    for genes in ("64", "7", "300"):
        chunked = _run(x, names, {"fsbw_force_chunked": "1", "fsbw_chunk_genes": genes}, **kw)
        assert _same(whole, chunked), genes


def test_block_statistics_equal_one_thread_statistics():
    x, names = _data(8300, 96, seed=1)                      # above the 8192 genes of the block form
    one = _run(x, names, {"fsbw_stats_one_thread": "1"})
    block = _run(x, names, {})
    assert _same(one, block)

"""The CPU binning is defined for every finite float32 matrix and for every kp.

A gene whose float32 sum of squared deviations overflows takes the float64
width, as with ``backend='torch'``. A kp that moves the bins below zero gives the bins of the NumPy formula, and a kp
whose raw bins leave the range that float32 represents (beyond 2^24 or the int32 range) raises the ValueError of
the NumPy formula. The inputs
run in a child process, so a fault in the extension fails the test instead of
ending the test session. The child process imports the package from the folder
that this process imported it from.
"""
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest
import torch

import tenex
from tenex.fasttenet_discretizer import bin_fsbw_l
from tenex.kernels.cpu_kernel import _load_module

_PRELUDE = f"""
import sys
sys.path.insert(0, {str(Path(tenex.__file__).resolve().parents[1])!r})
import warnings
import numpy as np
import torch
import tenex as tnx
warnings.simplefilter('ignore')
rng = np.random.default_rng(11)
x = rng.negative_binomial(2, 0.3, size=(8, 400)).astype(np.float32)
names = np.array([f'g{{i}}' for i in range(8)])


def run(data, **options):
    return tnx.HistogramTE(**options)(data, variable_names=names, device='cpu')


def same(a, b):
    assert np.array_equal(np.asarray(a.matrix).view(np.uint32), np.asarray(b.matrix).view(np.uint32))
    assert np.asarray(a.bins).dtype == np.asarray(b.bins).dtype
    assert np.array_equal(a.bins, b.bins)
    assert np.array_equal(a.n_per_var, b.n_per_var)
    assert (a.bin_max, a.bin_max_alg) == (b.bin_max, b.bin_max_alg)
"""


def _child(body):
    program = _PRELUDE + textwrap.dedent(body) + "\nprint('completed')\n"
    done = subprocess.run([sys.executable, "-c", program], capture_output=True, text=True, timeout=600)
    assert done.returncode == 0 and "completed" in done.stdout, (
        f"exit code {done.returncode}\n{done.stdout[-1500:]}\n{done.stderr[-1500:]}")


def test_gene_with_overflowing_spread_has_the_bins_of_the_torch_backend():
    _child("""
        outlier = x.copy()
        outlier[3, 40] = 1e25                           # the float32 sum of squared deviations is infinite
        native = run(outlier)
        assert native.backend == 'native'
        same(native, run(outlier, backend='torch'))
        # the float64 width: the outlier and the other values of the gene
        assert native.n_per_var.tolist()[3] == 2
        assert np.array_equal(np.asarray(native.bins)[3, :, 0], (outlier[3] == np.float32(1e25)).astype(int))
        same(run(outlier, bin_max_fix=6), run(outlier, backend='torch', bin_max_fix=6))
        scaled = run(x * np.float32(1e20))              # the squares of every gene overflow
        same(scaled, run(x * np.float32(1e20), backend='torch'))
        assert np.array_equal(scaled.bins, run(x).bins)
    """)


def test_gene_with_overflowing_spread_under_a_bin_limit():
    _child("""
        outlier = x.copy()
        outlier[3, 40] = 1e25
        for limit in (2, 6, 24):
            native = run(outlier, coarsening=False, bin_max_fix=limit)
            assert native.n_per_var.tolist()[3] == 2 and native.bin_max <= limit
            same(native, run(outlier, backend='torch', coarsening=False, bin_max_fix=limit))
    """)


def test_kp_outside_the_usual_range_does_not_leave_the_tables():
    _child("""
        for kp in (-0.5, -1e-3, -7.25, 3e9, 2147483648.0, 1e39):
            try:
                native = run(x, kp=kp)
            except (ValueError, RuntimeError) as error:
                assert 'kp' in str(error), error
                continue
            same(native, run(x, backend='torch', kp=kp))
        for kp in (float('nan'), float('inf'), float('-inf')):
            try:
                run(x, kp=kp)
            except (ValueError, RuntimeError) as error:
                assert 'kp' in str(error), error
            else:
                raise AssertionError(f'kp={kp} was accepted')
    """)


def _rank(raw):
    """The dense bins of raw bins: the rank of every value among the values of its row."""
    ranked = np.empty(raw.shape, dtype=np.int64)
    counts = []
    for row in range(raw.shape[0]):
        values, ranked[row] = np.unique(raw[row], return_inverse=True)
        counts.append(len(values))
    return ranked, counts


def _rows():
    rng = np.random.default_rng(11)
    x = rng.negative_binomial(2, 0.3, size=(8, 400)).astype(np.float32)
    x[5] = rng.normal(size=400) * 1e-3 + 7.0
    return x


# the extension alone, below the argument checks of the engine; the inputs run in a child process as above
_BINDING = """
from tenex.fasttenet_discretizer import bin_fsbw_l
from tenex.kernels.cpu_kernel import _load_module
x[5] = rng.normal(size=400) * 1e-3 + 7.0
x[2, 9] = 3e22
module = _load_module()
for kp in (-0.5, -7.25, 0.0, 0.5, 1e6, 2147483000.0, 3e9, 1e39):
    try:
        with np.errstate(over='ignore'):
            bin_fsbw_l(np.asfortranarray(x), kp=kp)
        refused = None
    except ValueError as error:
        refused = str(error)
    for bin_limit in (0, 4):
        if refused is not None:
            # the raw bins of a kp of 2^31 or above are not representable: the ValueError of the NumPy formula
            assert kp >= 2147483000.0, kp
            try:
                module.te_matrix(torch.from_numpy(x), kp, 1, bin_limit, 0, None, libm_log2=False)
            except ValueError as error:
                assert str(error) == refused, (str(error), refused)
            else:
                raise AssertionError(f'kp={kp} was accepted')
            continue
        out = module.te_matrix(torch.from_numpy(x), kp, 1, bin_limit, 0, None, libm_log2=False)
        bins, counts = out[1].numpy()[..., 0], out[2].numpy()
        if bin_limit and kp >= 0 and kp < 2147483000.0:
            assert counts.max() <= bin_limit
            continue
        if bin_limit:
            continue                                    # no NumPy counterpart: only the bounds are tested
        raw = bin_fsbw_l(np.asfortranarray(x), kp=kp)[0][..., 0]
        for row in range(x.shape[0]):
            values, ranked = np.unique(raw[row], return_inverse=True)
            assert np.array_equal(bins[row], ranked), (kp, row)
            assert counts[row] == len(values), (kp, row)
for kp in (float('nan'), float('inf'), float('-inf')):
    try:
        module.te_matrix(torch.from_numpy(x), kp, 1, 0, 0, None, libm_log2=False)
    except RuntimeError as error:
        assert 'kp' in str(error), error
    else:
        raise AssertionError(f'kp={kp} was accepted')
"""


def test_extension_binning_is_bounded_for_every_kp():
    _child(_BINDING)


def test_ordinary_rows_keep_the_bins_of_the_numpy_formula():
    x = _rows()
    module = _load_module()
    for kp in (0.25, 0.5, 1.0):
        out = module.te_matrix(torch.from_numpy(x), kp, 1, 0, 0, None, libm_log2=False)
        ranked, counts = _rank(bin_fsbw_l(np.asfortranarray(x), kp=kp)[0][..., 0])
        assert np.array_equal(out[1].numpy()[..., 0], ranked)
        assert out[2].numpy().tolist() == counts
        assert int(out[3]) == max(counts)


def test_large_kp_keeps_the_bins_of_the_numpy_formula_or_raises_its_error():
    # Two values far apart with a large kp: the raw bins lie near kp. Up to 2^24 they are the bins of the NumPy
    # formula; above it float32 no longer resolves them and both raise the same ValueError.
    x = np.zeros((2, 64), dtype=np.float32)
    x[0, ::2] = 1.0
    x[1] = np.arange(64, dtype=np.float32)
    x[1, 7] = 5e6
    module = _load_module()
    for kp in (5e8, 3e7):
        with pytest.raises(ValueError, match="row 0 are not representable") as numpy_error:
            bin_fsbw_l(np.asfortranarray(x), kp=kp)
        with pytest.raises(ValueError, match="row 0 are not representable") as native_error:
            module.te_matrix(torch.from_numpy(x), kp, 1, 0, 0, None, libm_log2=False)
        assert str(native_error.value) == str(numpy_error.value)
    for kp in (0.5, 1e5, 1e7):
        out = module.te_matrix(torch.from_numpy(x), kp, 1, 0, 0, None, libm_log2=False)
        with np.errstate(invalid='ignore'):
            ranked, counts = _rank(bin_fsbw_l(np.asfortranarray(x), kp=kp)[0][..., 0])
        assert np.array_equal(out[1].numpy()[..., 0], ranked)
        assert out[2].numpy().tolist() == counts

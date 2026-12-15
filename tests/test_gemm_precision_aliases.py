from tenex.transferentropy import TransferEntropyEngine as _TransferEntropyEngine
"""gemm_precision accepts the level names, the NumPy names half, single and double and the float types of NumPy,
torch and Python, with the bits of the level name on every route (the parsing itself is tested in test_resolve_dtype.py)."""
import numpy as np
import pytest
import torch

import tenex as tnx

LEVELS = {
    'float64': ['float64', 'double', ' Float64 ', 'FLOAT64', 'DOUBLE', np.float64, np.double,
                np.dtype('float64'), np.dtype('f8'), torch.float64, torch.double, float],
    'float32': ['float32', 'single', ' SINGLE', 'Float32 ', np.float32, np.single, np.dtype('float32'),
                np.dtype('f4'), torch.float32, torch.float],
    'float16': ['float16', 'half', 'HALF', np.float16, np.half, np.dtype('float16'), np.dtype('f2'),
                torch.float16, torch.half],
}


def make_engine(seed=0, n=8, n_time=400):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, n_time))
    x[1, 1:] += 0.8 * x[0, :-1]
    names = np.array([f'g{i}' for i in range(n)])
    return _TransferEntropyEngine(data=x, variable_names=names)


def test_compute_rejects_ambiguous_and_non_float_values():
    engine = make_engine()
    for value in ('float', 'fp64', 'fp32', 'f16', torch.bfloat16, np.int32, int, torch.int16):
        with pytest.raises(ValueError, match='gemm_precision'):
            engine.compute(accelerator='cpu', density='gaussian', gemm_precision=value)
        with pytest.raises(ValueError, match='gemm_precision'):
            engine.compute(accelerator='cpu', gemm_precision=value)


def test_float64_aliases_pass_the_histogram_check():
    """The value is resolved before the check of the histogram options, which compares with 'float64'."""
    engine = make_engine()
    ref = engine.compute(accelerator='cpu')
    for value in LEVELS['float64']:
        res = engine.compute(accelerator='cpu', gemm_precision=value)
        assert np.array_equal(res.matrix, ref.matrix)
    for value in ('float32', np.float16, torch.float32):
        with pytest.raises(ValueError, match="only to density='gaussian'"):
            engine.compute(accelerator='cpu', gemm_precision=value)


def test_cpu_results_identical_for_every_alias():
    engine = make_engine()
    ref = engine.compute(accelerator='cpu', density='gaussian', history=2)
    for value in LEVELS['float64']:
        res = engine.compute(accelerator='cpu', density='gaussian', history=2, gemm_precision=value)
        for a, b in ((res.matrix, ref.matrix), (res.partial_correlation, ref.partial_correlation),
                     (res.p_values, ref.p_values)):
            assert a.tobytes() == b.tobytes()


def outputs_of(res):
    return [np.asarray(res.matrix).tobytes(), np.asarray(res.partial_correlation).tobytes(),
            np.asarray(res.p_values).tobytes()]


@pytest.mark.cuda
@pytest.mark.parametrize('level', list(LEVELS))
def test_gpu_results_identical_to_the_level_name(level):
    """Bit-identical outputs and the level name in result.kernel and result.path_choice for every alias."""
    engine = make_engine(n=96, n_time=3000)
    kw = dict(accelerator='cuda', devices=[0], density='gaussian', tau=1, history=2)
    ref = engine.compute(gemm_precision=level, **kw)
    assert ref.kernel.split('/')[5] == level and ref.path_choice['precision'] == level
    for value in LEVELS[level]:
        res = engine.compute(gemm_precision=value, **kw)
        assert res.kernel == ref.kernel and res.path_choice['precision'] == level
        assert outputs_of(res) == outputs_of(ref), value


@pytest.mark.cuda
def test_infer_network_accepts_aliases():
    engine = make_engine(n=64, n_time=2000)
    ref = engine.infer_network('fdr', density='gaussian', devices=0, outputs=('edges', 'te'), gemm_precision='float32')
    for value in (np.float32, torch.float, 'FLOAT32', np.dtype('float32')):
        net = engine.infer_network('fdr', density='gaussian', devices=0, outputs=('edges', 'te'),
                                   gemm_precision=value)
        assert net.te_result.path_choice['precision'] == 'float32'
        assert outputs_of(net.te_result) == outputs_of(ref.te_result)
        assert np.array_equal(net.grn.pairs, ref.grn.pairs) and np.asarray(net.grn.edge_scores).tobytes() == np.asarray(ref.grn.edge_scores).tobytes()
    with pytest.raises(ValueError, match='ambiguous'):
        engine.infer_network('fdr', density='gaussian', devices=0, gemm_precision='float')

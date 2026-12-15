from tenex.transferentropy import TransferEntropyEngine as _TransferEntropyEngine
"""The TE matrix must not depend on the memory layout of the input array.

FastTENET's column-wise alignment produces an F-contiguous matrix whose gene
rows are reduced sequentially by numpy.std. TENEX canonicalizes both C- and
F-ordered caller inputs to those reference semantics, so layout cannot change
the bins or TE matrix.
"""
import numpy as np
import pytest

import tenex as tnx


def _data(n_genes=40, n_cells=20000, seed=0):
    rng = np.random.default_rng(seed)
    # normalized counts, log1p(count * size factor): many cells share a value,
    # so some values lie within float32 rounding of a bin edge
    rate = rng.lognormal(0.0, 1.0, size=(n_genes, 1))
    size = rng.uniform(0.5, 2.0, size=(1, n_cells))
    return np.log1p(rng.poisson(rate, size=(n_genes, n_cells)) * size).astype(np.float32)


@pytest.mark.parametrize('accelerator', ['cpu'])
def test_layout_does_not_change_te(accelerator):
    x = _data()
    order = np.random.default_rng(1).permutation(x.shape[1])
    gathered = x[:, order]                      # F-ordered, as align_data returns
    contiguous = np.ascontiguousarray(gathered)
    assert not gathered.flags['C_CONTIGUOUS']
    names = np.array([f'g{i}' for i in range(x.shape[0])])
    kw = dict(accelerator=accelerator, tau=1, backend='torch',
              binning_backend='numpy', coarsening=False)
    t_f = _TransferEntropyEngine(data=gathered, variable_names=names).compute(**kw).matrix
    t_c = _TransferEntropyEngine(data=contiguous, variable_names=names).compute(**kw).matrix
    np.testing.assert_array_equal(np.asarray(t_f), np.asarray(t_c))

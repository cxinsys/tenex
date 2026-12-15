"""The private hook cpu_math (tenex._hooks) selects the elementary functions of every CPU path; unset, the fixed
functions (the package default)."""
import numpy as np
import pytest

from tenex._cpu_math import cpu_math


@pytest.mark.parametrize('value', ['fixed', 'libm', 'numpy', ' LIBM '])
def test_values(hooks, value):
    hooks(cpu_math=value)
    assert cpu_math() == value.strip().lower()


def test_default_and_invalid(hooks):
    hooks(cpu_math=None)
    assert cpu_math() == 'fixed'
    hooks(cpu_math='')
    assert cpu_math() == 'fixed'
    hooks(cpu_math='fast')
    with pytest.raises(ValueError, match='cpu_math'):
        cpu_math()


def test_every_cpu_path_follows_the_hook(hooks):
    from tenex.gaussian_te import cpu_library_math
    from tenex.inference.trace import _entropy_terms
    from tenex.kernels.cpu_kernel import _load_module
    for value, library in (('fixed', False), ('libm', True), ('numpy', True)):
        hooks(cpu_math=value)
        assert cpu_library_math() is library
    hooks(cpu_math='numpy')
    p = np.arange(1, 301, dtype=np.int64) / 300
    assert np.array_equal(_entropy_terms(300), p * np.log2(p))
    hooks(cpu_math='libm')
    assert np.array_equal(_entropy_terms(300), _load_module().entropy_terms(300, libm_log2=True).numpy())
    hooks(cpu_math='fixed')
    assert np.array_equal(_entropy_terms(300), _load_module().entropy_terms(300).numpy())

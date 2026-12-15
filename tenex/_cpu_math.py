"""The elementary functions of the CPU paths: the private hook ``cpu_math`` (tenex._hooks), a test reference only.

- ``fixed`` (default, the hook unset): log2 of the CPU TE and TRACE, and log1p
  of the CPU Gaussian TE, come from fixed algorithms of IEEE basic operations,
  so the CPU results are the same bits on every host. The analytic p-values of
  the Gaussian TE take the fixed log1p and exp in every mode.
- ``libm``: these functions come from the C library, so the CPU results
  depend on the C library of the host.
- ``numpy``: as ``libm``, and the entropy terms p log2 p of the CPU TRACE come
  from NumPy's log2 (the values of the NumPy implementation on that host).

The libm and NumPy forms exist only as references for the tests
(``tenex._hooks.override(cpu_math="libm")``); no option of the package selects them.
"""
from tenex import _hooks

CPU_MATH = ('fixed', 'libm', 'numpy')


def cpu_math() -> str:
    """The CPU elementary functions: 'fixed' (default), 'libm' or 'numpy' (see the module docstring)."""
    value = (_hooks.get('cpu_math') or '').strip().lower() or 'fixed'
    if value not in CPU_MATH:
        raise ValueError(f"the hook cpu_math must be one of {CPU_MATH}; got {value!r}")
    return value

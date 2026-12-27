"""Explicit reference profile of BLAS ``ddot``, never native-default discovery.

Native production calls do not import this module to choose their settings.
A comparison run or test may explicitly call ``blas_profile`` to record a supported
reference environment and then pass that contract to a native API.

The result of OpenBLAS ``ddot`` depends on the kernel the library selected for
the CPU (SkylakeX or Haswell order), on how the compiler built the tail loop
of the kernel (scalar with or without fused multiply-adds, or vectorized by
GCC as in the conda-forge builds), and, above 10,000 elements, on the number
of threads and on the division that splits the vector. Instead of inferring
these from version strings, ``ddot`` of NumPy (``np.dot``) and of SciPy
(``scipy.linalg.blas.ddot``, which scikit-learn calls) is compared once with
every variant of the native C++ ddot on fixed vectors.
"""

from __future__ import annotations

from functools import lru_cache
import sys

import numpy as np
import torch

from tenex.pseudotime._ext import ext

# family (bit 0: 0 SkylakeX, 1 Haswell) | tail << 1 (0 scalar FMA, 1 scalar, 2 GCC-vectorized)
_CODES = (0, 4, 2, 1, 5, 3)
_PROFILE_SEED = 1           # (the random vectors on which blas_profile tells the ddot code apart)
_LENGTHS = (2, 3, 4, 5, 7, 8, 9, 12, 13, 15, 16, 17, 20, 21, 24, 28, 29, 31, 33, 36, 37, 44, 45, 47, 48, 50,
            63, 64, 65, 100, 127, 129, 255, 1000)


def _threadpool(which: str):
    try:
        from threadpoolctl import threadpool_info
        libs = [i for i in threadpool_info() if i.get('internal_api') == 'openblas']
        if which == 'scipy':
            own = [i for i in libs if '/scipy' in i.get('filepath', '')]
        else:
            own = [i for i in libs if '/numpy' in i.get('filepath', '')]
        if len(own) == 1 and int(own[0].get('num_threads') or 0) > 0:
            info = own[0]
            table = '64_' not in info.get('filepath', '') and '64_' not in (info.get('prefix') or '')
            return int(info['num_threads']), table
    except Exception as error:
        raise RuntimeError(
            f"Cannot identify the {which} BLAS thread configuration. "
            "Automatic fallback to guessed settings is disabled."
        ) from error
    raise RuntimeError(
        f"Cannot uniquely identify the {which} OpenBLAS provider and thread count. "
        "Automatic fallback to another provider or guessed settings is disabled."
    )


def _ours(x, y, code, threads, table):
    return ext().blas_ddot(torch.from_numpy(x), torch.from_numpy(y), code, threads, table)


@lru_cache(maxsize=2)
def blas_profile(which: str = 'numpy'):
    """(code, threads, table) of the ddot of NumPy (``"numpy"``) or SciPy (``"scipy"``)."""
    if which not in ('numpy', 'scipy'):
        raise ValueError("which must be 'numpy' or 'scipy'")
    if which == 'scipy':
        from scipy.linalg import blas

        def ref(x, y):
            return float(blas.ddot(x, y))
    else:
        def ref(x, y):
            return float(np.dot(x, y))
    rng = np.random.default_rng(_PROFILE_SEED)
    vecs = [(rng.standard_normal(n) * 10.0 ** rng.integers(-2, 3), rng.standard_normal(n)) for n in _LENGTHS]
    refs = [ref(x, y) for x, y in vecs]
    code = None
    # PyTorch's CPU dot on Apple can match Accelerate-backed NumPy and SciPy.
    # Accept it for explicit comparisons only, with the same bit probes.
    for c in _CODES + ((6,) if sys.platform == 'darwin' else ()):
        if all(_ours(x, y, c, 1, True) == r for (x, y), r in zip(vecs, refs)):
            code = c
            break
    if code is None:
        raise RuntimeError(
            f"The ddot of {which} matches no supported dot product profile. "
            "Automatic fallback to a different numerical profile is disabled."
        )
    threads, table = (1, False) if code == 6 else _threadpool(which)
    long = [(rng.standard_normal(n), rng.standard_normal(n)) for n in (10001, 20011, 100003)]
    for t, tb in ((threads, table), (threads, not table), (1, table)):
        if all(_ours(x, y, code, t, tb) == ref(x, y) for x, y in long):
            return code, t, tb
    raise RuntimeError(
        f"The thread split of the ddot of {which} is not reproduced for long vectors. "
        "Automatic fallback to unverified BLAS settings is disabled."
    )

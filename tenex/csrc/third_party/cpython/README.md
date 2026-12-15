# CPython statistics module (AS 241 coefficients)

Upstream: https://github.com/python/cpython, `Lib/statistics.py` of Python 3.13 (function `_normal_dist_inv_cdf`; file SHA256 `80b677e786418c299ced99993f4a89804d4532e0b5e26971286713a6de538c18`).

License: PSF-2.0 (Copyright (c) 2001-2024 Python Software Foundation; All Rights Reserved).

Files in this directory:

- `LICENSE`: the `LICENSE` file of the CPython 3.13.12 distribution (SHA256 `78b12c3a81360b357002334f0e70ea0e92eebf7a9b358805c03c48484945f3bb`)
- `README.md`: this file

TENEX files that port code from, or reproduce the numerical behavior of, this project:

- `tenex/csrc/trajectory/reference_rng/reference_rng.cpp`: the rational-approximation coefficients of the normal quantile of M. J. Wichura, "Algorithm AS 241", Applied Statistics 37(3), 477-484 (1988), as written in `_normal_dist_inv_cdf`

Summary of changes (PSF-2.0 clause 3): the coefficients are used as binary64 constants of the C++ function `quantile_as241`, which evaluates the AS 241 approximation for the inversion method of the normal generator of the exact Monocle 3 path. No other part of CPython is used.

No code of this project is linked or called at run time. The license applies to the derived portions only and does not change the license of TENEX. All third-party notices are collected in `THIRD_PARTY_NOTICES` at the top of the source distribution (installed as `tenex/THIRD_PARTY_NOTICES`).

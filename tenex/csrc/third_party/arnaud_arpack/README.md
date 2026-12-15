# ARNAUD (SciPy C translation of ARPACK)

Upstream: https://github.com/scipy/scipy (scipy/sparse/linalg/_eigen/arpack/arnaud), SciPy 1.18.1.

License: BSD-3-Clause (Copyright (C) 2025 SciPy developers).

ARNAUD is a translation of ARPACK, so the ARPACK license (Rice University) applies to the same files.

Files in this directory:

- `ARNAUD_LICENSE`: verbatim copy of `scipy/sparse/linalg/_eigen/arpack/arnaud/LICENSE` from the upstream source archive (SHA256 `f49da99252dee2c12dbd5c71762b0724063f4531de193fbcece550ad9a3b6354`)
- `ARPACK_LICENSE`: verbatim copy of `scipy/sparse/linalg/_eigen/arpack/arnaud/ARPACK_LICENSE.txt` from the upstream source archive (SHA256 `53c82c54b92d94ef8c2ffee82e12135c6c3fdf23c3949d7bf6315282b14d6b8b`)
- `README.md`: this file

TENEX files that port code from, or reproduce the numerical behavior of, this project:

- `tenex/csrc/dpt_arnaud/ (arnaud_state.h, arnaud_driver.h, dpt_arnaud_*.cpp/.cu, dense/)`: DSAUPD, DSAUP2, DSAITR, DSAPPS, DSEIGT, DSTQRB, DSGETS, DSCONV, DSEUPD

No code of this project is linked or called at run time. The license applies to the derived portions only and does not change the license of TENEX. All third-party notices are collected in `THIRD_PARTY_NOTICES` at the top of the source distribution (installed as `tenex/THIRD_PARTY_NOTICES`).

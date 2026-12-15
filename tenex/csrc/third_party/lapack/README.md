# LAPACK

Upstream: https://github.com/Reference-LAPACK/lapack, 3.12.0 (as distributed in OpenBLAS 0.3.34 lapack-netlib; for `tenex/csrc/openblas_native`: as distributed in OpenBLAS 0.3.33 lapack-netlib for `ob033_lapack.cpp`, and with the 3.12.1 DLARF1F and DLARFT as distributed in OpenBLAS 0.3.34 lapack-netlib for the DGESDD files. Both `LICENSE` files are byte identical to the copy below).

License: BSD-3-Clause-style modified BSD license (The University of Tennessee, The University of California Berkeley, The University of Colorado Denver).

Files in this directory:

- `LICENSE`: verbatim copy of `lapack-3.12.0/LICENSE` from the upstream source (SHA256 `978539245c405775bf347b1256c36df4daf8b69a64b099e94b1d53742201621e`)
- `README.md`: this file

TENEX files that port code from, or reproduce the numerical behavior of, this project:

- `tenex/csrc/dpt_arnaud/dense/ (projected.h, full_projected.h, shifts.h, restart.h)`: DLAEV2, DLARTG, DLARTGP, DLASR, DLASCL, DLANST, DSTEQR, DGEQR2, DORM2R
- `tenex/csrc/openblas_native/src/ob033_lapack.cpp`: DLANGE, DLASSQ, DGECON, DLACN2, DLATRS, DRSCL (and DLAMCH constants)
- `tenex/csrc/openblas_native/src/ob_lapack_aux.cpp, ob_lapack_householder.cpp, ob_lapack_bdsdc.cpp, ob_lapack_gesdd.cpp, ob_lapack_internal.h`: DGESDD (JOBZ = 'S'), DGEBRD, DLABRD, DGEBD2, DGEQRF, DGEQR2, DGELQF, DGELQ2, DORGQR, DORG2R, DORGLQ, DORGL2, DORMBR, DORMQR, DORM2R, DORMLQ, DORML2, DLARFG, DLARF1F, DLARFT, DLARFT_LVL2, DLARFB, DBDSDC, DLASD0 to DLASD5, DLASDT, DLAED6, DLAMRG, DLASDQ, DBDSQR, DLASR, DLASV2, DLAS2, DLARTG, DLASCL, DLASET, DLACPY, DLANGE, DLANST, DLAPY2, ILADLC, ILADLR, DLAMCH, DROUNDUP_LWORK

No code of this project is linked or called at run time. The license applies to the derived portions only and does not change the license of TENEX. All third-party notices are collected in `THIRD_PARTY_NOTICES` at the top of the source distribution (installed as `tenex/THIRD_PARTY_NOTICES`).

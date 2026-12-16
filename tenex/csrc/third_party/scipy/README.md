# SciPy

Upstream: https://github.com/scipy/scipy, 1.18.1.

License: BSD-3-Clause (Enthought, Inc., SciPy Developers).

Files in this directory:

- `LICENSE`: verbatim copy of `LICENSE.txt` from the upstream source archive (SHA256 `221e59f5e910fd7f94e44f0dac77436a11338c285c6346232e4a850a50da0e94`)
- `xsf_LICENSE`: verbatim copy of `subprojects/xsf/LICENSE` of the 1.18.1 source (SHA256 `632f86f8bd24a264ac49c002f39866f407a38e8cbd8a6568df7596cc7fbe0048`)
- `cephes_LICENSE`: the Cephes entry of `subprojects/xsf/LICENSES_bundled.txt` of the 1.18.1 source (that file: SHA256 `e28d89b1e6c248e98d1f02c946f52556e76e8757bec371cf5a67bffe7aa43cac`), verbatim
- `README.md`: this file

TENEX files that port code from, or reproduce the numerical behavior of, this project:

- `tenex/csrc/pseudotime.cpp`: pearson_normalized_dot (the scaled norms of scipy.stats.pearsonr; the dot product of the normalized vectors is a BLAS DDOT, not the vecdot of SciPy 1.18.1)
- `tenex/csrc/pseudotime_cuda.cu, tenex/csrc/pseudotime_trajectory.cpp`: PAGA spanning forest: union-by-rank tie rule of _min_spanning_tree.pyx
- `tenex/csrc/dpt_arnaud/`: csr_matvec operation order of SciPy sparsetools
- `tenex/csrc/fdr_select.h`: upper_tail_pvalue (ndtr, erf, erfc, polevl and p1evl of `subprojects/xsf/include/xsf/cephes/ndtr.h` and `polevl.h`, the arithmetic of scipy.stats.norm.cdf)

No code of this project is linked or called at run time. The license applies to the derived portions only and does not change the license of TENEX. All third-party notices are collected in `THIRD_PARTY_NOTICES` at the top of the source distribution (installed as `tenex/THIRD_PARTY_NOTICES`).

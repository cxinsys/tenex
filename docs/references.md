# References

For a software citation, use [CITATION.cff](https://github.com/cxinsys/tenex/blob/0.2.1rc1/CITATION.cff)
and record the release version or source commit you used. The sections below describe the methods used in
TENEX and the implementations used for comparison. See [licensing and
attribution](#licensing-and-attribution) for third-party code.

## Transfer entropy and network inference

- **TENET**: Kim J, Jakobsen ST, Natarajan KN, Won KJ. TENET: gene network
  reconstruction using transfer entropy reveals key regulatory factors from
  single cell transcriptomic data. *Nucleic Acids Research* 49(1), e1 (2021).
  [doi:10.1093/nar/gkaa1014](https://doi.org/10.1093/nar/gkaa1014). The FDR rule of `tenex.inference` follows its
  definition.
- **FastTENET**: Sung R, Kim H, Kim J, Lee D. FastTENET: an accelerated TENET
  algorithm based on manycore computing in Python. *Bioinformatics* 40(12),
  btae699 (2024). [doi:10.1093/bioinformatics/btae699](https://doi.org/10.1093/bioinformatics/btae699). Software:
  <https://github.com/cxinsys/fasttenet>. TENEX reproduces its results: the
  aligned cell matrix and its float32 reduction order, the TE pipeline, and
  the data-loading and `NetWeaver` interfaces (`tenex/utils.py`,
  `tenex/fasttenet_discretizer.py`, `tenex/preprocess.py`,
  `tenex/transferentropy.py`, `tenex/inference/`, and the native
  discretization in `tenex/csrc/numpy_discretizer.h`, `binning_cuda.cu`,
  `native_pipeline_cuda.cu` and `te_cpu.cpp`). TENEX follows its code in
  `load_exp_data`, `load_time_data` and `get_device_list` of
  `tenex/utils.py`, `align_data` of `tenex/preprocess.py`, the source indices
  of `tenex/transferentropy.py` and the name of the `NetWeaver` class
  (BSD-3-Clause, entry 13 of `THIRD_PARTY_NOTICES`).
- **MATE**: the discretizers of `mate/preprocess/discretizer.py`,
  <https://github.com/cxinsys/mate> (commit
  `e7108d5eb2bd3bc034d6afb28c62168b98d2dcd0`). TENEX follows their code in
  `tenex/fasttenet_discretizer.py` and their bin formulas in
  `tenex/csrc/numpy_discretizer.h`, `binning_cuda.cu`,
  `native_pipeline_cuda.cu` and `te_cpu.cpp` (BSD-3-Clause, entry 12 of
  `THIRD_PARTY_NOTICES`).

## Multiple testing

- Benjamini Y, Hochberg Y. Controlling the false discovery rate: a practical
  and powerful approach to multiple testing. *Journal of the Royal
  Statistical Society: Series B* 57(1), 289-300 (1995).
  [doi:10.1111/j.2517-6161.1995.tb02031.x](https://doi.org/10.1111/j.2517-6161.1995.tb02031.x).
- **statsmodels**: Seabold S, Perktold J. Statsmodels: econometric and
  statistical modeling with Python. *Proceedings of the 9th Python in Science
  Conference*, 92-96 (2010). [doi:10.25080/Majora-92bf1922-011](https://doi.org/10.25080/Majora-92bf1922-011). TENEX matches
  the arithmetic of `statsmodels.stats.multitest.multipletests(method="fdr_bh")`
  (version 0.14.6): the factor k / m rounded to float64 first, then the
  division of the p-value by it (`tenex/inference/__init__.py`,
  `tenex/inference/fdr.py`, `tenex/csrc/fdr_select.h`,
  `tenex/csrc/native_pipeline_cuda.cu`).

## Pseudotime

- **Slingshot**: Street K, Risso D, Fletcher RB, Das D, Ngai J, Yosef N,
  Purdom E, Dudoit S. Slingshot: cell lineage and pseudotime inference for
  single-cell transcriptomics. *BMC Genomics* 19, 477 (2018).
  [doi:10.1186/s12864-018-4772-0](https://doi.org/10.1186/s12864-018-4772-0). Software: the Bioconductor package
  slingshot 2.20.0. `tenex.pseudotime.slingshot` reproduces the results of
  its `getLineages` and `getCurves` stages. It implements only hard cluster
  labels, `smoother="smoothing_spline"` and `shrink_method="cosine"`, and adds
  a CUDA path, the `singular_policy="regularized"` option and the
  `shrinkage_profile` argument.
- **anndata**: Virshup I, Rybakov S, Theis FJ, Angerer P, Wolf FA. anndata:
  access and store annotated data matrices. *Journal of Open Source Software*
  9(101), 4371 (2024). [doi:10.21105/joss.04371](https://doi.org/10.21105/joss.04371). Version 0.13.4,
  `AnnData.strings_to_categoricals`.
- **pandas**: McKinney W. Data structures for statistical computing in
  Python. *Proceedings of the 9th Python in Science Conference*, 56-61
  (2010). [doi:10.25080/Majora-92bf1922-00a](https://doi.org/10.25080/Majora-92bf1922-00a). Version 3.0.6,
  `pd.Categorical` codes.
- **natsort**: Morton SM. natsort, version 8.4.0,
  <https://github.com/SethMMorton/natsort>. The `natsort_keygen(alg=ns.DEFAULT)`
  key.

  The PAGA cluster label coding of `tenex/csrc/paga_labels.cpp`,
  `paga_labels.h` and `paga_labels_cuda.cu` follows these three packages.

## Numerical methods

- Baglama J, Reichel L. Augmented implicitly restarted Lanczos bidiagonalization
  methods. *SIAM Journal on Scientific Computing* 27(1), 19-42 (2005).
  [doi:10.1137/04060593X](https://doi.org/10.1137/04060593X). The truncated SVD of `preprocess_cds` of the Monocle 3
  pathway (`tenex/csrc/trajectory/monocle3_preprocess/partial_svd.h` and the
  variant for a dense matrix in `preprocess.cpp`).
- Borges CF. Algorithm 1014: an improved algorithm for hypot(x,y). *ACM
  Transactions on Mathematical Software* 47(1), 1-12 (2021).
  [doi:10.1145/3428446](https://doi.org/10.1145/3428446). The corrected method of section 4.2 is used in
  `tenex/csrc/dpt_arnaud/dense/pair_length.h`.
- Cody WJ. Rational Chebyshev approximations for the error function.
  *Mathematics of Computation* 23(107), 631-637 (1969).
  [doi:10.1090/S0025-5718-1969-0247736-4](https://doi.org/10.1090/S0025-5718-1969-0247736-4). Cody WJ. Algorithm 715: SPECFUN, a
  portable FORTRAN package of special function routines and test drivers.
  *ACM Transactions on Mathematical Software* 19(1), 22-30 (1993).
  [doi:10.1145/151271.151273](https://doi.org/10.1145/151271.151273). The coefficients and evaluation scheme of the
  normal upper tail in
  `tenex/csrc/trajectory/principal_graph/normal_tail.cpp`.
- de Boor C. *A Practical Guide to Splines*. Springer (1978). The PPPACK
  routines BSPLVB, BSPLVD, BVALUE and INTERV
  (`tenex/csrc/trajectory/smoothing_spline/spline_bspline.h`).
- Dongarra JJ, Bunch JR, Moler CB, Stewart GW. *LINPACK Users' Guide*. SIAM
  (1979). The banded Cholesky routines DPBFA and DPBSL
  (`tenex/csrc/trajectory/smoothing_spline/spline_band.h`).
- Forsythe GE, Malcolm MA, Moler CB. *Computer Methods for Mathematical
  Computations*. Prentice-Hall (1977). The minimization routine FMIN
  (<https://www.netlib.org/fmm/fmin.f>), in
  `tenex/csrc/trajectory/smoothing_spline/spline_parameter_search.h`.
- Matsumoto M, Nishimura T. Mersenne twister: a 623-dimensionally
  equidistributed uniform pseudo-random number generator. *ACM Transactions on
  Modeling and Computer Simulation* 8(1), 3-30 (1998). [doi:10.1145/272991.272995](https://doi.org/10.1145/272991.272995).
  The MT19937 generator of `tenex/csrc/mt19937.h`, whose words of an integer
  seed are those of the `mersenne_twister_engine` of ISO/IEC 14882:2011.
- Salmon JK, Moraes MA, Dror RO, Shaw DE. Parallel random numbers: as easy as
  1, 2, 3. *Proceedings of the International Conference for High Performance
  Computing, Networking, Storage and Analysis (SC11)*, 16:1-16:12 (2011).
  [doi:10.1145/2063384.2063405](https://doi.org/10.1145/2063384.2063405). The Philox4x32-10 generator of
  `tenex/csrc/philox4x32.h`.

## Licensing and attribution

The original TENEX code and documentation use Apache-2.0. See
[Licensing](licensing.md) for commercial use, redistribution and the
terms of the bundled components.

Parts of TENEX contain code ported or derived from permissively licensed
projects. In `tenex.pseudotime` these are NumPy, SciPy, scikit-learn,
Scanpy, umap-learn, Numba, OpenBLAS, LAPACK, ARPACK, Arm Optimized Routines,
Berkeley SoftFloat, Monocle 3, Annoy, fdlibm, the CPython statistics module
and the PCG C library. Outside `tenex.pseudotime` they are SciPy xsf and
Cephes (the normal tail of the FDR rule), scikit-learn, NumPy (the k-means
discretizer and its random draws), PyTorch (the batched draws of
`randint` in POINT and in the surrogate tests), MATE (the discretizers) and
FastTENET (the data loading, the cell alignment and the source indices).
Methods and software whose behavior TENEX reproduces without including their
code, such as Slingshot and statsmodels, are cited above.
On Linux the pseudotime extension modules link the system OpenMP
runtime (libgomp, GPL-3.0 with the GCC Runtime Library Exception), which the
wheels do not bundle. The spectral start of the Monocle 3 UMAP step compiles
the headers of Eigen and Spectra, which keep their Mozilla Public License 2.0
(a few Eigen files carry Apache-2.0, BSD-3-Clause or other permissive notices).
Their notices and license texts are listed in
[THIRD_PARTY_NOTICES](https://github.com/cxinsys/tenex/blob/0.2.1rc1/THIRD_PARTY_NOTICES).

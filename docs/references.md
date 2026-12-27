# References

For a software citation, use [CITATION.cff](https://github.com/cxinsys/tenex/blob/v0.2.1dev/CITATION.cff)
and record the release version or source commit you used. See [licensing and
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
  <https://github.com/cxinsys/fasttenet>. TENEX reproduces FastTENET's cell
  alignment, float32 reduction order and TE pipeline. It adapts FastTENET's
  data loading, device discovery, cell alignment and source indexing, and
  retains the `NetWeaver` name
  (BSD-3-Clause, entry 13 of `THIRD_PARTY_NOTICES`).
- **MATE**: the discretizers of `mate/preprocess/discretizer.py`,
  <https://github.com/cxinsys/mate> (commit
  `e7108d5eb2bd3bc034d6afb28c62168b98d2dcd0`). TENEX adapts MATE's discretizers
  and bin formulas (BSD-3-Clause, entry 12 of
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
  (version 0.14.6). It rounds k / m to float64 before dividing the p-value
  by that factor.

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

  PAGA uses these three packages as references for encoding cluster labels.

## Numerical methods

- Baglama J, Reichel L. Augmented implicitly restarted Lanczos bidiagonalization
  methods. *SIAM Journal on Scientific Computing* 27(1), 19-42 (2005).
  [doi:10.1137/04060593X](https://doi.org/10.1137/04060593X). TENEX uses this method
  for truncated SVD in Monocle 3 preprocessing.
- Borges CF. Algorithm 1014: an improved algorithm for hypot(x,y). *ACM
  Transactions on Mathematical Software* 47(1), 1-12 (2021).
  [doi:10.1145/3428446](https://doi.org/10.1145/3428446). Diffusion pseudotime uses
  the corrected method in Section 4.2.
- Cody WJ. Rational Chebyshev approximations for the error function.
  *Mathematics of Computation* 23(107), 631-637 (1969).
  [doi:10.1090/S0025-5718-1969-0247736-4](https://doi.org/10.1090/S0025-5718-1969-0247736-4). Cody WJ. Algorithm 715: SPECFUN, a
  portable FORTRAN package of special function routines and test drivers.
  *ACM Transactions on Mathematical Software* 19(1), 22-30 (1993).
  [doi:10.1145/151271.151273](https://doi.org/10.1145/151271.151273). The principal graph calculation uses
  these coefficients and evaluation rules for the upper tail of the normal distribution.
- de Boor C. *A Practical Guide to Splines*. Springer (1978). Smoothing splines use
  the PPPACK routines BSPLVB, BSPLVD, BVALUE and INTERV.
- Dongarra JJ, Bunch JR, Moler CB, Stewart GW. *LINPACK Users' Guide*. SIAM
  (1979). Smoothing splines use DPBFA and DPBSL for banded Cholesky solves.
- Forsythe GE, Malcolm MA, Moler CB. *Computer Methods for Mathematical
  Computations*. Prentice-Hall (1977). The smoothing parameter search
  uses [FMIN](https://www.netlib.org/fmm/fmin.f).
- Matsumoto M, Nishimura T. Mersenne twister: a 623-dimensionally
  equidistributed uniform pseudo-random number generator. *ACM Transactions on
  Modeling and Computer Simulation* 8(1), 3-30 (1998). [doi:10.1145/272991.272995](https://doi.org/10.1145/272991.272995).
  MT19937 produces the same sequence for an integer seed as
  `mersenne_twister_engine` in ISO/IEC 14882:2011.
- Salmon JK, Moraes MA, Dror RO, Shaw DE. Parallel random numbers: as easy as
  1, 2, 3. *Proceedings of the International Conference for High Performance
  Computing, Networking, Storage and Analysis (SC11)*, 16:1-16:12 (2011).
  [doi:10.1145/2063384.2063405](https://doi.org/10.1145/2063384.2063405). TENEX uses Philox4x32-10.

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
[THIRD_PARTY_NOTICES](https://github.com/cxinsys/tenex/blob/v0.2.1dev/THIRD_PARTY_NOTICES).

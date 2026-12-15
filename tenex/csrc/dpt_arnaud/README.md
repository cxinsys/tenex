# Native SciPy 1.18.1 eigsh (Arnaud) replay for DPT

Default eigensolver of `tenex.pseudotime.dpt`, `paga` and `diffusion_map`
(`eigensolver="native"`). It replays `scipy.sparse.linalg.eigsh(T, k, which='LM',
ncv=None, v0=numpy.random.RandomState(seed).standard_normal(n))` as called by
Scanpy 1.12.4 `Neighbors.compute_eigen`, including the Arnaud C control flow
(dsaupd, dsaup2, dsaitr with DGKS refinement, dsapps, dseigt/dstqrb, dsgets,
dsconv, dseupd with dsteqr, dgeqr2 and dorm2r) and the operation order of the
libscipy_openblas 0.3.31.dev SkylakeX kernels of SciPy 1.18.1 (entry 4 of
THIRD_PARTY_NOTICES) at one BLAS thread (x87 binary80
dnrm2, dgemv, dger, daxpy, drot) and of SciPy csr_matvec.

* `dpt_arnaud_cpu.cpp`: CPU C++ twin, self-contained kernels, fails closed when
  the host rounding mode, subnormal handling, x87 arithmetic or binary80
  behavior differ from the contract.
* `dpt_arnaud_cuda.cu`: device-resident CUDA replay. Host code only launches
  kernels and reads integer control words. The binary80 dnrm2 is an exact
  integer emulation (`f80.h`) with a parallel exact accumulation without size
  limit.
* `arnaud_state.h`, `arnaud_driver.h`: shared control flow (host and device).
* `dense/`: verified small dense routines (dstqrb, dlartgp rotations, dsortr,
  dsteqr) and the NumPy RandomState replay with the Arm Optimized Routines
  log (the FMA variant, whose results equal those of the log of the GNU C
  library 2.39 on x86-64 with FMA). It holds the notices for SciPy ARNAUD and
  ARPACK (BSD-3), LAPACK (modified BSD), OpenBLAS (BSD-3) and Scanpy
  (BSD-3). The Arm Optimized Routines (MIT) notice is in
  `dense/random_state.h`, `dense/arm_log_data.inc` and
  `../third_party/arm_optimized_routines`. All notices are also in
  THIRD_PARTY_NOTICES.
* `dpt_arnaud_torch*.{h,cpp,cu}`: torch glue and the `symmetric_eigen_arnaud`
  binding.

Unsupported: the dgetv0 random restart after an exactly invariant Krylov
subspace (fails closed with status -20) and `random_state=None` semantics of
Scanpy (mapped to 0). Bit identity is a reproducibility contract for the
exact-neighbor DPT with SciPy 1.18.1 and one BLAS thread. Once the number of
cells times the Krylov dimension min(n, max(2 n_comps + 1, 20)) reaches about
460,800 (about 14,865 cells for n_comps 15 and 1,150 cells for n_comps 200),
the SciPy results can change with the OpenBLAS thread count.

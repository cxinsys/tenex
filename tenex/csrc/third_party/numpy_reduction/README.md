# NumPy reduction provenance

FastTENET's cell-alignment step returns an F-contiguous matrix. In the original
NumPy implementation, each gene is therefore a strided row and its float32 mean
and sample standard deviation are reduced sequentially. `numpy_discretizer.h`
reproduces that observed reduction order on CUDA so the NumPy and CUDA backends
assign identical bins.

The NumPy BSD 3-Clause license is retained here with the reduction-semantics
provenance. It also covers the other NumPy numerics reproduced by TENEX:
the pairwise summation of `np.add.reduce` (`npy_pairwise_sum` in
`pseudotime_numpy.h`, `npy_leaves` and `npy_combine` in `pseudotime_cuda.cu`).
The NumPy random notices (SeedSequence, PCG64, distributions) are in
`../numpy_random`. All notices are collected in `THIRD_PARTY_NOTICES`.

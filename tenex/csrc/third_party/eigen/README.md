# Eigen 3.4.0 (headers)

Upstream: https://gitlab.com/libeigen/eigen, release 3.4.0 (archive https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz, SHA256 `8586084f71f9bde545ee7fa6d00288b264a2b7ac3607b974e54d13e7162c1c72`).

License: MPL-2.0 (`COPYING.MPL2`) for Eigen itself. The headers are compiled with `EIGEN_MPL2_ONLY`, which excludes every LGPL file. Some copied files carry other permissive licenses or notices, as stated in `COPYING.README` of the release; they are listed under entry 23 of `THIRD_PARTY_NOTICES` ("Eigen files under other licenses").

Files in this directory:

- `Eigen/` contains unmodified headers for `Core`, `Jacobi`, `OrderingMethods`, `SparseCholesky` and `SparseCore`. The spectral solver runs on the host and uses SSE on x86-64. The subset retains portable CPU headers, including NEON on Apple silicon. It omits unused headers, external BLAS and MKL adapters, and the AVX, AVX512, CUDA, GPU, HIP and SYCL directories.
- `COPYING.MPL2`, `COPYING.APACHE`, `COPYING.BSD`, `COPYING.README`: the license files of the release
- `NOTICE.Half.txt` and `NOTICE.COLAMD.txt` reproduce the notices from `Eigen/src/Core/arch/Default/Half.h` and `Eigen/src/OrderingMethods/Eigen_Colamd.h`.
- `README.md`: this file

TENEX files that use these headers:

- `tenex/csrc/trajectory/monocle3_cells/spectral_start.cpp`: includes Eigen and Spectra (`../spectra`) for the implicitly restarted Lanczos solver of the spectral initial coordinates of the exact Monocle 3 UMAP step; compiled into the pseudotime extensions

The headers are compiled into the extensions; no Eigen library is linked or called at run time. The license applies to the copied headers only and does not change the license of TENEX. All third-party notices are collected in `THIRD_PARTY_NOTICES` at the top of the source distribution (installed as `tenex/THIRD_PARTY_NOTICES`).

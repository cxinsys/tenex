# Spectra 0.9.0 (headers)

Upstream: https://github.com/yixuan/spectra, release tag `v0.9.0` (archive https://github.com/yixuan/spectra/archive/refs/tags/v0.9.0.tar.gz, SHA256 `2966757d432e8fba5958c2a05ad5674ce34eaae3718dd546c1ba8760b80b7a3d`).

License: MPL-2.0 (`LICENSE`), Copyright (C) 2016-2019 Yixuan Qiu.

Files in this directory:

- `Spectra/`: copies of `include/Spectra` of the release without its `contrib/` folder (`contrib/LOBPCGSolver.h`, MIT, and `contrib/PartialSVDSolver.h`, which TENEX does not use, are excluded). The files are unmodified except `MatOp/internal/ArnoldiOp.h`, whose constructor of the specialization for the identity B operator is declared with the plain class name (line 108), as C++20 requires; the code is unchanged.
- `LICENSE`: the license file of the release
- `README.md`: this file

TENEX files that use these headers:

- `tenex/csrc/trajectory/monocle3_cells/spectral_start.cpp`: includes Spectra and Eigen (`../eigen`) for the implicitly restarted Lanczos solver of the spectral initial coordinates of the exact Monocle 3 UMAP step; compiled into the pseudotime extensions

The headers are compiled into the extensions; no Spectra library is linked or called at run time. The license applies to the copied headers only and does not change the license of TENEX. The notices are entry 23 of `THIRD_PARTY_NOTICES` at the top of the source distribution (installed as `tenex/THIRD_PARTY_NOTICES`).

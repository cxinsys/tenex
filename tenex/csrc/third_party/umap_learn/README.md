# umap-learn

Upstream: https://github.com/lmcinnes/umap, 0.5.12.

License: BSD-3-Clause (Copyright (c) 2017, Leland McInnes).

Files in this directory:

- `LICENSE`: verbatim copy of `LICENSE.txt` from the upstream source archive (SHA256 `46fc974145ef85e0992ac3173d03ffe6cdf2611292950e323c5a69b9ca35ff1e`)
- `README.md`: this file

TENEX files that port code from, or reproduce the numerical behavior of, this project:

- `tenex/csrc/pseudotime_common.h`: smooth_knn_row, membership (smooth_knn_dist, compute_membership_strengths)
- `tenex/csrc/pseudotime.cpp, tenex/csrc/pseudotime_cuda.cu`: smooth_knn, fuzzy_graph (fuzzy_simplicial_set union)
- `tenex/pseudotime/_connectivity.py`: Python wrapper

No code of this project is linked or called at run time. The license applies to the derived portions only and does not change the license of TENEX. All third-party notices are collected in `THIRD_PARTY_NOTICES` at the top of the source distribution (installed as `tenex/THIRD_PARTY_NOTICES`).

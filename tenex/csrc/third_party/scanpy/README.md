# Scanpy

Upstream: https://github.com/scverse/scanpy, 1.12.4.

License: BSD-3-Clause (scverse, F. Alexander Wolf, P. Angerer, Theis Lab).

Files in this directory:

- `LICENSE`: verbatim copy of `LICENSE` from the upstream source archive (SHA256 `fb02749e4f251401f2c4023b7a30e71f40a21e138b87025036f74c980cfa63b2`)
- `README.md`: this file

TENEX files that port code from, or reproduce the numerical behavior of, this project:

- `tenex/csrc/pseudotime.cpp, tenex/csrc/pseudotime_cuda.cu`: compute_transitions, compute_eigen post-processing (scanpy_eigpost), DPT (_get_dpt_row)
- `tenex/csrc/pseudotime_trajectory.cpp`: PAGA connectivities (paga_connectivities_cpu)
- `tenex/pseudotime/_diffmap.py, _paga.py, _knn.py`: Python wrappers following the Scanpy calls
- `tenex/csrc/dpt_arnaud/dpt_arnaud_cpu.cpp, dpt_arnaud_cuda.cu`: DPT post-processing
- `tenex/csrc/paga_labels.cpp, paga_labels_cuda.cu`: PAGA cluster label coding

No code of this project is linked or called at run time. The license applies to the derived portions only and does not change the license of TENEX. All third-party notices are collected in `THIRD_PARTY_NOTICES` at the top of the source distribution (installed as `tenex/THIRD_PARTY_NOTICES`).

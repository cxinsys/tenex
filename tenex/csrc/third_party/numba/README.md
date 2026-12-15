# Numba

Upstream: https://github.com/numba/numba, 0.68.0.

License: BSD-2-Clause (numba: Copyright (c) 2012, Anaconda, Inc.; gufunc_scheduler.cpp: Copyright (c) 2017 Intel Corporation).

Files in this directory:

- `LICENSE`: verbatim copy of `LICENSE` from the upstream source archive (SHA256 `3a70e0a21cad03147246f6363d07bf76fae216c72779707f4ae5db06bcacf067`)
- `GUFUNC_SCHEDULER_LICENSE`: license text assembled from the upstream file header (see the first lines of the file)
- `README.md`: this file

TENEX files that port code from, or reproduce the numerical behavior of, this project:

- `tenex/csrc/pseudotime.cpp`: guround, chunk, equalizing_chunk, divide_work, numba_schedule_2d (numba/np/ufunc/gufunc_scheduler.cpp)
- `tenex/csrc/pseudotime_ops.h`: declaration of numba_schedule_2d

No code of this project is linked or called at run time. The license applies to the derived portions only and does not change the license of TENEX. All third-party notices are collected in `THIRD_PARTY_NOTICES` at the top of the source distribution (installed as `tenex/THIRD_PARTY_NOTICES`).

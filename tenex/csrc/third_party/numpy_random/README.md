# NumPy random: SeedSequence, PCG64 and bounded integers

Upstream: https://github.com/numpy/numpy (numpy/random), 2.5.3.

License: SeedSequence: MIT (Copyright (c) 2015 Melissa E. O'Neill, Copyright (c) 2019 NumPy Developers); PCG64: MIT (Copyright 2014 Melissa O'Neill); numpy/random/src/distributions: BSD-3-Clause (NumPy Developers); NumPy: BSD-3-Clause.

Files in this directory:

- `LICENSE`: verbatim copy of `LICENSE.txt` from the upstream source archive (SHA256 `1be1df33863f97a7bc1c4d67980bd6c69c9a6fef0a5ee76e6ad6cb91e56e8491`)
- `SEEDSEQUENCE-LICENSE.txt`: license text assembled from the upstream file header (see the first lines of the file)
- `PCG64-LICENSE.md`: verbatim copy of `numpy/random/src/pcg64/LICENSE.md` from the upstream source archive (SHA256 `e7d4f4fb20358f314210a892ae17351e04993813646f697ec387385ca2a36918`)
- `DISTRIBUTIONS-LICENSE.md`: verbatim copy of `numpy/random/src/distributions/LICENSE.md` from the upstream source archive (SHA256 `469778be8f33d54e1bcaab28c281cc472916d2d273f835e55bc487d30503face`)
- `MT19937-LICENSE.md`: verbatim copy of `numpy/random/src/mt19937/LICENSE.md` from the upstream source archive (SHA256 `0e111337b25494a773106695f0e799f642b8567aaacca4f116a74a8177179156`): MT19937, Copyright (C) 1997-2002 Makoto Matsumoto and Takuji Nishimura (BSD-3-Clause), and the randomkit code of Jean-Sebastien Roy (MIT)
- `README.md`: this file

TENEX files that port code from, or reproduce the numerical behavior of, SeedSequence, PCG64 and the bounded integers (the "Used in" list of entry 6 of `THIRD_PARTY_NOTICES`):

- `tenex/csrc/pseudotime_numpy.h`: SeedSequence, Pcg64 (np.random.default_rng)
- `tenex/csrc/point_cuda.cu`: SeedSequence and Pcg64 streams (np.random.default_rng(seed).permutation) of the POINT permutations

TENEX files that reproduce the legacy RandomState draws (MT19937 and randomkit, `MT19937-LICENSE.md`; listed under entry 5, NumPy, of `THIRD_PARTY_NOTICES`):

- `tenex/csrc/dpt_arnaud/dense/random_state.h`: the legacy RandomState 53-bit uniform and polar normal (np.random.RandomState(seed).standard_normal)
- `tenex/csrc/dpt_arnaud/dpt_arnaud_cuda.cu`: the same legacy RandomState normal stream on CUDA (k_standard_normal)
- `tenex/csrc/native_pipeline_cuda.cu`, `tenex/csrc/kmeans_cpu.h`: the 53-bit uniform draws of RandomState(0).random_sample (the k-means discretizer)

No code of this project is linked or called at run time. The license applies to the derived portions only and does not change the license of TENEX. All third-party notices are collected in `THIRD_PARTY_NOTICES` at the top of the source distribution (installed as `tenex/THIRD_PARTY_NOTICES`).

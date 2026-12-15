# PCG random number generation (PCG C library)

Upstream: https://github.com/imneme/pcg-c, commit `83252d9c23df9c82ecb42210afed61a7b42402d7` (the head of the repository, which has no release tags), https://www.pcg-random.org.

License: MIT (the PCG C library of Melissa O'Neill is offered under the MIT License or the Apache License 2.0; TENEX uses it under the MIT License), Copyright (c) 2014-2017 Melissa O'Neill and PCG Project contributors.

Files in this directory:

- `LICENSE-MIT.txt`: verbatim copy of `LICENSE-MIT.txt` of the repository at the commit above (SHA256 `67cce7e631a9068dad37306bd8fbf51753c918bcbd3acaf312b8ecc4707a3dae`)
- `README.md`: this file

Upstream source file followed (SHA256):

- `include/pcg_variants.h` `d0fad6e1818868e565299859da9539073d63ea0c18101974f863b2abffdd546d`

TENEX files that port code from, or reproduce the numerical behavior of, this project:

- `tenex/csrc/trajectory/monocle3_cells/layout_optimizer.cpp`: Pcg32, the 64-bit linear congruential state step with the default multiplier and increment, the XSH-RR 64/32 output function, the seeding sequence and the bounded draw by rejection below (2^32 - bound) mod bound (the negative samples of each epoch of the exact Monocle 3 UMAP layout)

No code of this project is linked or called at run time. The license applies to the derived portions only and does not change the license of TENEX. All third-party notices are collected in `THIRD_PARTY_NOTICES` at the top of the source distribution (installed as `tenex/THIRD_PARTY_NOTICES`).

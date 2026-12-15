# MATE discretizer

Upstream: https://github.com/cxinsys/mate, commit `e7108d5eb2bd3bc034d6afb28c62168b98d2dcd0`.

License: BSD-3-Clause (Copyright (c) 2023, Complex Intelligent Systems Lab.).

Files in this directory:

- `LICENSE`: verbatim copy of `LICENSE` of the repository at the commit above (SHA256 `6a3fa51bbca690688630a9fc56f4d59f4dc6a919b45673469fe3c5163034bf62`)
- `README.md`: this file

Upstream source file followed (SHA256):

- `mate/preprocess/discretizer.py` `6be2420985c0ce5325083dbde6d6db3404d5547d49863530686516f3d89971d7`

TENEX files that follow the code of this project:

- `tenex/fasttenet_discretizer.py`: the discretizers of `mate/preprocess/discretizer.py` (`Discretizer`, `ShiftDiscretizer`, `InterpDiscretizer`, `TagDiscretizer`, `FixedWidthDiscretizer`, `QuantileDiscretizer`, `KmeansDiscretizer` and `LogDiscretizer`): their row statistics, bin formulas and bin counts
- `tenex/csrc/numpy_discretizer.h`, `tenex/csrc/binning_cuda.cu`, `tenex/csrc/native_pipeline_cuda.cu`, `tenex/csrc/te_cpu.cpp`: the same bin formulas in C++ and CUDA (the native discretization)

No code of this project is linked or called at run time. The license applies to the derived portions only and does not change the license of TENEX. The notice is entry 12 of `THIRD_PARTY_NOTICES` at the top of the source distribution (installed as `tenex/THIRD_PARTY_NOTICES`).

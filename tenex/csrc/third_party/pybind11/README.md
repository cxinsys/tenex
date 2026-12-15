# pybind11

Upstream: https://github.com/pybind/pybind11, the copy bundled with the PyTorch used for the build (pybind11 3.0.1 with PyTorch 2.12.1).

License: BSD-3-Clause (Copyright (c) 2016 Wenzel Jakob).

Files in this directory:

- `LICENSE`: verbatim copy of the `/pytorch/third_party/pybind11/LICENSE` section of the PyTorch 2.12.1 `LICENSE` file (SHA256 `83965b843b98f670d3a85bd041ed4b372c8ec50d7b4a5995a83ac697ba675dcb`)
- `README.md`: this file

Where it is used:

- all C++ and CUDA extension modules (`tenex/_ext/*.so`): Python bindings through `torch/extension.h`

The headers of this project are not part of the TENEX source tree. They come from the build environment and are compiled into the extension modules `tenex/_ext/*.so`, so the versions follow the build environment. The license applies to those portions only and does not change the license of TENEX. All third-party notices are collected in `THIRD_PARTY_NOTICES` at the top of the source distribution (installed as `tenex/THIRD_PARTY_NOTICES`).

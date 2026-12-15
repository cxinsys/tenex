# PyTorch (ATen, c10 and torch headers)

Upstream: https://github.com/pytorch/pytorch, the PyTorch used for the build (2.12.1 for the reference wheel).

License: BSD-3-Clause (Facebook, Inc. and the other copyright holders listed in the file).

Files in this directory:

- `LICENSE`: the first section (PyTorch and Caffe2 copyright notices and the BSD-3-Clause terms, lines 1-86) of the PyTorch 2.12.1 `LICENSE` file (SHA256 `bd018feef8825e88181c84eb7e3aa4eafb8f08a20d9fd6ef948569610c4a3e43`)
- `README.md`: this file

Where it is used:

- all C++ and CUDA extension modules (`tenex/_ext/*.so`): ATen, c10 and torch extension headers (tensor API, CUDA stream and guard utilities)

The headers of this project are not part of the TENEX source tree. They come from the build environment and are compiled into the extension modules `tenex/_ext/*.so`, so the versions follow the build environment. The license applies to those portions only and does not change the license of TENEX. All third-party notices are collected in `THIRD_PARTY_NOTICES` at the top of the source distribution (installed as `tenex/THIRD_PARTY_NOTICES`).

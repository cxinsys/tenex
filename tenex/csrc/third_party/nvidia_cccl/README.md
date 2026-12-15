# NVIDIA CCCL (libcu++, CUB, Thrust)

Upstream: https://github.com/NVIDIA/cccl, the CCCL headers of the CUDA Toolkit used for the build (cuda-cccl 13.2.75 for the reference wheel).

License: Apache-2.0 WITH LLVM-exception, with the additional notices for parts of Thrust listed in the file.

Files in this directory:

- `LICENSE`: verbatim copy of the CCCL `LICENSE` file as distributed with CuPy 14.1.1 (`cupy/_core/include/cupy/_cccl/LICENSE`, SHA256 `f96f51edda77fb9897de29d924d615e6bd153f4969db85fc6b7a22d7a624631e`)
- `README.md`: this file

Where it is used:

- CUDA extension modules (`tenex/_ext/*.so`): CUB device primitives (for example the radix sort and scan of `paga_labels_cuda.cu`) and the CUDA C++ headers reached through the PyTorch and CUDA headers

The headers of this project are not part of the TENEX source tree. They come from the build environment and are compiled into the extension modules `tenex/_ext/*.so`, so the versions follow the build environment. The license applies to those portions only and does not change the license of TENEX. All third-party notices are collected in `THIRD_PARTY_NOTICES` at the top of the source distribution (installed as `tenex/THIRD_PARTY_NOTICES`).

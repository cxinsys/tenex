# GNU OpenMP runtime library (libgomp)

Upstream: https://gcc.gnu.org/ (GNU Compiler Collection), the libgomp.so.1 shared library of the system where TENEX runs. It is not bundled with TENEX.

License: GPL-3.0-or-later with the GCC Runtime Library Exception 3.1 (Copyright (C) Free Software Foundation, Inc.).

Files in this directory:

- `COPYING3`: verbatim copy of the GNU General Public License, version 3 (SHA256 `3972dc9744f6499f0f9b2dbf76696f2ae7ad8af9b23dde66d6af86c9dfb36986`)
- `COPYING.RUNTIME`: verbatim copy of the GCC Runtime Library Exception, version 3.1 (SHA256 `9d6b43ce4d8de0c878bf16b54d8e7a10d9bd42b75178153e3af6a815bdc90f74`)
- `README.md`: this file

Where it is used:

- On Linux, `tenex/_ext/pseudotime*.so` and `tenex/_ext/pseudotime_cpu*.so` are compiled and linked with `-fopenmp` by GCC, call the OpenMP runtime and link the system `libgomp.so.1` dynamically (a NEEDED entry of each module; GCC Runtime Library Exception). No other extension module loads it.

No wheel bundles the library: the repair step of the CPU and of the CUDA wheels excludes `libgomp.so.1`, so the GCC runtime library of the system (installed with GCC or with the libgomp package of the distribution) is loaded at run time. The library is not part of the TENEX source tree or of a TENEX wheel, and no TENEX source file derives from it. The license texts are kept here because the extension modules require the library at run time. The license applies to the library only and does not change the license of TENEX. All third-party notices are collected in `THIRD_PARTY_NOTICES` at the top of the source distribution (installed as `tenex/THIRD_PARTY_NOTICES`).

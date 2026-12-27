"""Loader of the compiled pseudotime operators (``tenex/csrc/pseudotime*.{cpp,cu}``).

The wheel ships independent ``tenex._ext.pseudotime_cpu`` and CUDA
``tenex._ext.pseudotime`` modules. A missing or
incompatible AOT module raises an error. A source checkout requires an
explicit selection of the JIT build before the first call (the developer hook
``pseudotime_jit``: ``tenex._hooks.override(pseudotime_jit="1")``).
The flags keep every floating-point operation
separate (no fused multiply-add contraction, no fast math), which the
bit-identical results rely on.
"""

from __future__ import annotations

import contextlib
import importlib
import importlib.metadata
import ctypes
import os
from pathlib import Path
import sys
import threading
import platform

_module = None
_cuda_module = None
_cuda_runtime_handles = []
_lock = threading.Lock()
# 3: single-call DPT details and the PAGA details flag. A module of ABI 2 lacks
# or differs in these bindings and is therefore rejected.
# 4: the exact Monocle 3 bindings and a reduced set of Slingshot diagnostic
# bindings.
# 5: independent CPU loading, packaged-resource configuration, build ABI
# metadata and native CUDA function-address checks.
# 6: the Slingshot entry points also return the lineage groups of the curve
# fitting stage (two more tensors).
# 7: the Slingshot option entry points take the shrinkage profile (512 float64
# values, or an empty tensor for the computed profile).
# 8: no packaged LAPACK: the bindings that configured it are gone (every CPU
# path computes with the native kernels of TENEX).
_PSEUDOTIME_ABI = 8

# -fopenmp: at::parallel_for parallelizes through OpenMP pragmas compiled into
# this module, so the CPU path runs on one thread without it.
_OMP = ["-fopenmp"] if sys.platform.startswith("linux") else []
CXX_FLAGS = (["/O2", "/fp:strict", "/DTNX_TRAJ_WITH_LOUVAIN"] if sys.platform == "win32"
             else ["-O3", "-ffp-contract=off", "-frounding-math", "-DTNX_TRAJ_WITH_LOUVAIN"] + _OMP)
NVCC_FLAGS = (["-O3", "--fmad=false"] if sys.platform == "win32"
              else ["-O3", "--fmad=false", "-Xcompiler", "-ffp-contract=off", "-Xcompiler", "-frounding-math"])


def import_checked(name):
    """Import the compiled module tenex._ext.<name> after the build-tag check of the kernel loader
    (tenex.kernels._loader.check_build): a module built from other native sources than the ones of
    this package, or a truncated file, is refused before it is loaded."""
    import importlib.util
    from tenex.kernels._loader import check_build
    full_name = "tenex._ext." + name
    loaded = sys.modules.get(full_name)
    if loaded is not None:
        # Imported before: check the file it was loaded from.
        path = getattr(loaded, "__file__", None)
        if path and os.path.isfile(path):
            check_build(name, path)
    else:
        spec = importlib.util.find_spec(full_name)
        if spec is not None and spec.origin and os.path.isfile(spec.origin):
            check_build(name, spec.origin)
    module = importlib.import_module(full_name)
    # (the refusal of the preload of the code of its kernels, kernel_code.h, is typed)
    from tenex._kernel_code import register_code_refusal
    register_code_refusal(module)
    # (the developer and test switches of tenex._hooks, also those set before this load)
    from tenex import _hooks
    return _hooks.register(module)


def _validate_pseudotime_abi(module):
    observed = getattr(module, "_tenex_pseudotime_abi", None)
    if observed != _PSEUDOTIME_ABI:
        raise RuntimeError(
            "incompatible TENEX pseudotime extension ABI: "
            f"expected {_PSEUDOTIME_ABI}, found {observed!r}"
        )
    import torch
    built_torch = getattr(module, "_tenex_torch_version", "")
    if built_torch.split('.')[:2] != torch.__version__.split('.')[:2]:
        raise RuntimeError(f"TENEX was built for torch {built_torch}, not {torch.__version__}. Install a matching wheel")
    built_cuda = getattr(module, "_tenex_cuda_version", 0)
    if built_cuda:
        major, minor = built_cuda // 1000, (built_cuda % 1000) // 10
        if torch.version.cuda != f"{major}.{minor}":
            raise RuntimeError(f"TENEX was built for CUDA {major}.{minor}, not {torch.version.cuda}. Install a matching wheel")
    return module


def _validate_cuda_runtime_packages():
    """Load declared CUDA Python-package files by absolute path, without OS lookup."""
    import torch
    if torch.version.cuda is None:
        raise RuntimeError("CUDA execution requires a CUDA-enabled PyTorch package")
    if sys.platform == "win32":
        directory = Path(torch.__file__).resolve().parent / "lib"
        patterns = {"cuda-runtime": "cudart64_*.dll", "cublas": "cublas64_*.dll",
                    "cusparse": "cusparse64_*.dll", "cusolver": "cusolver64_*.dll"}
        paths = {}
        for component, pattern in patterns.items():
            files = {path.resolve() for path in directory.glob(pattern) if path.is_file()}
            if len(files) != 1:
                raise RuntimeError(f"Cannot uniquely identify packaged {component} in torch/lib, and no system library is used instead")
            paths[component] = str(next(iter(files)))
        _reject_preloaded_cuda_conflicts(paths)
        for path in paths.values():
            _cuda_runtime_handles.append(ctypes.WinDLL(path))
        return paths
    if not sys.platform.startswith("linux"):
        raise RuntimeError("CUDA pseudotime is supported only on Linux and Windows")
    major = int(torch.version.cuda.split('.')[0])
    paths = {}
    for component, library in (("cuda-runtime", "libcudart.so."),
                               ("cublas", "libcublas.so."),
                               ("cusparse", "libcusparse.so."),
                               ("cusolver", "libcusolver.so.")):
        name = f"nvidia-{component}" + (f"-cu{major}" if major < 13 else "")
        folder = (f"nvidia/cu{major}/lib/" if major >= 13
                  else f"nvidia/{component.replace('-', '_')}/lib/")
        try:
            dependency = importlib.metadata.distribution(name)
        except importlib.metadata.PackageNotFoundError as error:
            # Some PyTorch distributions carry their CUDA userspace libraries
            # inside torch/lib rather than in separate NVIDIA distributions.
            # This is another declared package layout, not OS library lookup.
            bundled = Path(torch.__file__).resolve().parent / "lib"
            libraries = list(bundled.glob(library + "*"))
            files = {path.resolve() for path in libraries if path.is_file()}
            if len(files) != 1:
                raise RuntimeError(
                    f"The selected CUDA build requires {name} or a uniquely identified "
                    "CUDA library bundled in torch/lib. System CUDA fallback is disabled."
                ) from error
        else:
            libraries = [path for path in dependency.files or ()
                         if str(path).startswith(folder + library)]
            files = {dependency.locate_file(path).resolve() for path in libraries}
        if not files or any(not path.is_file() for path in files):
            raise RuntimeError(
                f"CUDA runtime files are missing from the Python package {name}. "
                "Reinstall the matching package. System CUDA fallback is disabled."
            )
        if len(files) != 1:
            raise RuntimeError(f"Ambiguous CUDA runtime files in {name}. No provider will be guessed.")
        paths[component] = str(next(iter(files)))
    # Inspect the entire selection BEFORE loading anything. In particular,
    # cuSPARSE from CUDA 12 and CUDA 13 has the identical ELF SONAME. Loading
    # the expected absolute path first would introduce a second provider even
    # though the later native address check correctly rejects the process.
    _reject_preloaded_cuda_conflicts(paths)
    # Preloading also handles --target installations whose dependencies live
    # in another Python package directory. Relative ELF paths cover ordinary
    # colocated installs, but must never lead to a system-library replacement.
    for path in paths.values():
        try:
            handle = ctypes.CDLL(path, mode=ctypes.RTLD_LOCAL)
        except OSError as error:
            raise RuntimeError(
                f"Cannot load the declared CUDA Python-package library {path}. "
                "System CUDA fallback is disabled."
            ) from error
        _cuda_runtime_handles.append(handle)
    return paths


def _reject_preloaded_cuda_conflicts(expected):
    """Reject a conflicting SONAME before introducing any additional copy.

    Different SONAME majors may already be present because Torch imports
    ancillary packages. They do not satisfy the dependencies of this build.
    A matching SONAME must resolve to the selected package file, not merely
    have a matching component major version across CUDA toolkit families.
    """
    if sys.platform.startswith("linux"):
        try:
            mappings = Path("/proc/self/maps").read_text().splitlines()
        except OSError as error:
            raise RuntimeError("Cannot inspect loaded CUDA libraries before AOT loading") from error
        loaded = set()
        for mapping in mappings:
            fields = mapping.split(None, 5)
            if len(fields) == 6 and fields[5].startswith("/"):
                loaded.add(Path(fields[5].removesuffix(" (deleted)")).resolve())
        for component, filename in expected.items():
            selected = Path(filename).resolve()
            stem, separator, version = selected.name.partition(".so.")
            soname = stem + separator + version.split(".")[0]
            conflicts = sorted(str(path) for path in loaded
                               if (path.name == soname or path.name.startswith(soname + "."))
                               and path != selected)
            if conflicts:
                raise RuntimeError(
                    f"CUDA library conflict for {component}: already loaded {conflicts}, "
                    f"expected {selected}. No additional provider was loaded. "
                    "Remove the stale or conflicting package and restart Python. "
                    "Automatic provider fallback is disabled."
                )
    elif sys.platform == "win32":
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        identify = kernel32.GetModuleHandleW
        identify.argtypes, identify.restype = [ctypes.c_wchar_p], ctypes.c_void_p
        filename = kernel32.GetModuleFileNameW
        filename.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_uint]
        filename.restype = ctypes.c_uint
        for component, selected in expected.items():
            handle = identify(Path(selected).name)
            if handle:
                path = ctypes.create_unicode_buffer(32768)
                if not filename(handle, path, len(path)):
                    raise RuntimeError(f"Cannot inspect the loaded {component} DLL")
                if os.path.normcase(str(Path(path.value).resolve())) != os.path.normcase(selected):
                    raise RuntimeError(
                        f"CUDA library conflict for {component}: already loaded {path.value}, "
                        f"expected {selected}. No additional provider was loaded."
                    )


def _validate_bound_cuda_libraries(module, expected):
    """Verify the providers to which the native module actually binds."""
    if sys.platform == "win32":
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        identify = kernel32.GetModuleHandleExW
        identify.argtypes = [ctypes.c_uint, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
        identify.restype = ctypes.c_int
        filename = kernel32.GetModuleFileNameW
        filename.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_uint]
        filename.restype = ctypes.c_uint
        addresses = module._cuda_library_addresses()
        if set(addresses) != set(expected):
            raise RuntimeError("CUDA provider check is incomplete. Rebuild the AOT extension")
        for component, address in addresses.items():
            handle, path = ctypes.c_void_p(), ctypes.create_unicode_buffer(32768)
            if not identify(6, address, ctypes.byref(handle)) or not filename(handle, path, len(path)):
                raise RuntimeError(f"Cannot identify the bound {component} DLL")
            if os.path.normcase(str(Path(path.value).resolve())) != os.path.normcase(expected[component]):
                raise RuntimeError(f"CUDA library conflict for {component}: bound {path.value}, expected {expected[component]}")
        return
    if not sys.platform.startswith("linux"):
        raise RuntimeError("Unsupported platform for CUDA library identity checks")
    class DlInfo(ctypes.Structure):
        _fields_ = [("filename", ctypes.c_char_p), ("base", ctypes.c_void_p),
                    ("symbol", ctypes.c_char_p), ("address", ctypes.c_void_p)]
    dladdr = ctypes.CDLL(None).dladdr
    dladdr.argtypes = [ctypes.c_void_p, ctypes.POINTER(DlInfo)]
    dladdr.restype = ctypes.c_int
    addresses = module._cuda_library_addresses()
    if set(addresses) != set(expected):
        raise RuntimeError("CUDA provider check is incomplete. Rebuild the AOT extension")
    for component, address in addresses.items():
        info = DlInfo()
        if not dladdr(address, ctypes.byref(info)) or not info.filename:
            raise RuntimeError(f"Cannot identify the bound {component} library")
        actual = str(Path(os.fsdecode(info.filename)).resolve())
        if actual != expected[component]:
            raise RuntimeError(
                f"CUDA library conflict for {component}: bound {actual}, expected "
                f"{expected[component]}. Restart without the conflicting preloaded library. "
                "Automatic provider fallback is disabled."
            )


def _jit(with_cuda=False):
    from torch.utils.cpp_extension import CUDA_HOME
    from torch.utils.cpp_extension import load

    csrc = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "csrc"))
    sources = [os.path.join(csrc, "pseudotime.cpp"),
               os.path.join(csrc, "pseudotime_trajectory.cpp"),
               os.path.join(csrc, "slingshot_curves", "slingshot_curves.cpp"),
               os.path.join(csrc, "slingshot_curves", "lineage_groups.cpp"),
               os.path.join(csrc, "slingshot_geometry", "geometry_host.cpp"),
               os.path.join(csrc, "slingshot_shrinkage_profile.cpp"),
               os.path.join(csrc, "trajectory", "cluster_tree", "cluster_tree.cpp"),
               os.path.join(csrc, "tiled_principal_graph.cpp"),
               os.path.join(csrc, "tiled_soft_kernels.cpp"),
               os.path.join(csrc, "tiled_soft_kernels_avx2.cpp"),
               os.path.join(csrc, "tiled_soft_kernels_avx512.cpp"),
               os.path.join(csrc, "trajectory", "curve", "curve_reductions.cpp"),
               os.path.join(csrc, "trajectory", "curve", "curve_projection.cpp"),
               os.path.join(csrc, "trajectory", "curve", "curve_leaf.cpp"),
               os.path.join(csrc, "trajectory", "curve", "curve_leaf_avx2.cpp"),
               os.path.join(csrc, "trajectory", "curve", "curve_leaf_avx512.cpp"),
               os.path.join(csrc, "trajectory", "smoothing_spline", "smoothing_spline_host.cpp"),
               os.path.join(csrc, "trajectory", "labels", "labels.cpp"),
               os.path.join(csrc, "trajectory", "labels", "real_label_text.cpp"),
               os.path.join(csrc, "trajectory", "labels", "scale_powers.cpp"),
               os.path.join(csrc, "trajectory", "reference_rng", "reference_rng.cpp"),
               os.path.join(csrc, "trajectory", "reference_rng", "hartigan_wong_kmeans.cpp"),
               os.path.join(csrc, "trajectory", "reference_rng", "kmeans_scan_avx2.cpp"),
               os.path.join(csrc, "trajectory", "reference_rng", "graph_initialization.cpp"),
               os.path.join(csrc, "trajectory", "principal_graph", "matrix_ops.cpp"),
               os.path.join(csrc, "trajectory", "principal_graph", "simpleppt.cpp"),
               os.path.join(csrc, "trajectory", "principal_graph", "soft_window.cpp"),
               os.path.join(csrc, "trajectory", "principal_graph", "soft_window_avx2.cpp"),
               os.path.join(csrc, "trajectory", "principal_graph", "partition_stats.cpp"),
               os.path.join(csrc, "trajectory", "principal_graph", "normal_tail.cpp"),
               os.path.join(csrc, "trajectory", "monocle3_graph", "named_graph.cpp"),
               os.path.join(csrc, "trajectory", "monocle3_graph", "annoy_knn.cpp"),
               os.path.join(csrc, "trajectory", "monocle3_graph", "monocle3_pipeline.cpp"),
               os.path.join(csrc, "trajectory", "monocle3_graph", "monocle3_scope.cpp"),
               os.path.join(csrc, "trajectory", "monocle3_graph", "monocle3_device_pipeline.cpp"),
               os.path.join(csrc, "trajectory", "monocle3_graph", "annoy_build.cpp"),
               os.path.join(csrc, "trajectory", "louvain_rng", "louvain_rng.cpp"),
               os.path.join(csrc, "trajectory", "monocle3_cells", "angular_index.cpp"),
               os.path.join(csrc, "trajectory", "monocle3_cells", "embedding_graph.cpp"),
               os.path.join(csrc, "trajectory", "monocle3_cells", "layout_optimizer.cpp"),
               os.path.join(csrc, "trajectory", "monocle3_cells", "spectral_start.cpp"),
               os.path.join(csrc, "trajectory", "monocle3_cells", "pca_start.cpp"),
               os.path.join(csrc, "trajectory", "monocle3_cells", "leiden.cpp"),
               os.path.join(csrc, "trajectory", "monocle3_cells", "cell_clusters.cpp"),
               os.path.join(csrc, "trajectory", "monocle3_cells", "reduce_dimension.cpp"),
               os.path.join(csrc, "trajectory", "monocle3_cells", "lanczos_host.cpp"),
               os.path.join(csrc, "monocle3_cells_torch.cpp"),
               os.path.join(csrc, "monocle3_cells_device.cpp"),
               os.path.join(csrc, "monocle3_learn_graph_torch.cpp"),
               os.path.join(csrc, "monocle3_blas_provider.cpp"),
               os.path.join(csrc, "trajectory", "monocle3_preprocess", "preprocess.cpp"),
               os.path.join(csrc, "monocle3_preprocess_torch.cpp"),
               os.path.join(csrc, "openblas_native", "src", "ob033_level1.cpp"),
               os.path.join(csrc, "openblas_native", "src", "ob033_level2.cpp"),
               os.path.join(csrc, "openblas_native", "src", "ob033_level3.cpp"),
               os.path.join(csrc, "openblas_native", "src", "ob033_lapack.cpp"),
               os.path.join(csrc, "openblas_native", "src", "ob033_api.cpp"),
               os.path.join(csrc, "openblas_native", "src", "ob033_simd_scalar.cpp"),
               os.path.join(csrc, "openblas_native", "src", "ob033_simd_avx2.cpp"),
               os.path.join(csrc, "openblas_native", "src", "ob033_simd_avx512.cpp"),
               os.path.join(csrc, "openblas_native", "src", "ob_variants.cpp"),
               os.path.join(csrc, "openblas_native", "src", "ob_blas_extra.cpp"),
               os.path.join(csrc, "openblas_native", "src", "ob_lapack_aux.cpp"),
               os.path.join(csrc, "openblas_native", "src", "ob_lapack_householder.cpp"),
               os.path.join(csrc, "openblas_native", "src", "ob_lapack_bdsdc.cpp"),
               os.path.join(csrc, "openblas_native", "src", "ob_lapack_gesdd.cpp"),
               os.path.join(csrc, "paga_labels.cpp"),
               os.path.join(csrc, "dpt_arnaud", "dpt_arnaud_cpu.cpp"),
               os.path.join(csrc, "dpt_arnaud", "cpu_vector_avx2.cpp"),
               os.path.join(csrc, "dpt_arnaud", "dpt_arnaud_torch.cpp"),
               os.path.join(csrc, "knn_cpu", "knn_block.cpp"),
               os.path.join(csrc, "knn_cpu", "knn_block_scalar.cpp"),
               os.path.join(csrc, "knn_cpu", "knn_block_avx2.cpp"),
               os.path.join(csrc, "knn_cpu", "knn_block_avx512.cpp")]
    cflags = list(CXX_FLAGS)
    cuda_flags = list(NVCC_FLAGS)
    x86 = platform.machine().lower() in {"x86_64", "amd64"}
    if x86 and sys.platform.startswith("linux"):
        # Match the AOT build so Eigen uses SSE2 for spectral initialization.
        cflags.append("-march=x86-64")
    # (the developer hook jit_cpu_portable: the portable form of the JIT build, as TENEX_CPU_PORTABLE=1 of setup.py)
    from tenex import _hooks
    portable = not x86 or _hooks.get("jit_cpu_portable", "0") == "1"
    prefix = "/D" if sys.platform == "win32" else "-D"
    if portable:
        cflags.extend(prefix + name for name in (
            "TNX_FORCE_PORTABLE_FLOAT80", "TNX_DPT_FORCE_F80_EMULATION", "TNX_DISABLE_X86_SIMD"))
        sources = [source for source in sources if not source.endswith(
            ("ob033_simd_avx2.cpp", "ob033_simd_avx512.cpp", "knn_block_avx2.cpp", "knn_block_avx512.cpp"))]
    if with_cuda and CUDA_HOME is None:
        raise RuntimeError("Explicit CUDA JIT requires a CUDA toolkit (CPU fallback is disabled)")
    include_paths = [csrc, os.path.join(csrc, "third_party", "eigen"), os.path.join(csrc, "third_party", "spectra")]
    link_paths = []
    if with_cuda:
        from tenex._cuda_toolkit import cuda_toolkit_paths
        toolkit_includes, toolkit_libraries = cuda_toolkit_paths(CUDA_HOME)
        include_paths.extend(toolkit_includes)
        link_paths = [f"-L{path}" for path in toolkit_libraries]
        sources.extend([
            os.path.join(csrc, "pseudotime_cuda.cu"),
            os.path.join(csrc, "slingshot_linalg_cuda.cu"),
            os.path.join(csrc, "slingshot_geometry", "geometry_cuda.cu"),
            os.path.join(csrc, "slingshot_geometry", "geometry_cuda_host.cpp"),
            os.path.join(csrc, "slingshot_pc1", "pc1_cuda.cu"),
            os.path.join(csrc, "trajectory_curve_reductions_cuda.cu"),
            os.path.join(csrc, "trajectory_curve_projection_cuda.cu"),
            os.path.join(csrc, "tiled_principal_graph_cuda.cu"),
            os.path.join(csrc, "monocle3_cuda.cu"),
            os.path.join(csrc, "monocle3_cells_cuda.cu"),
            os.path.join(csrc, "monocle3_preprocess_cuda.cu"),
            os.path.join(csrc, "trajectory", "smoothing_spline", "smoothing_spline_cuda.cu"),
            os.path.join(csrc, "paga_labels_cuda.cu"),
            os.path.join(csrc, "dpt_arnaud", "dpt_arnaud_cuda.cu"),
            os.path.join(csrc, "dpt_arnaud", "dpt_arnaud_torch_cuda.cu"),
        ])
        cflags.extend([prefix + "TENEX_WITH_CUDA", prefix + "TNX_TRAJ_WITH_CUDA"])
        cuda_flags.extend(["-DTENEX_WITH_CUDA", "-DTNX_TRAJ_WITH_CUDA"])
    return load(
        name="tenex_pseudotime" + ("_cuda" if with_cuda else "_cpu"),
        sources=sources,
        extra_cflags=cflags,
        extra_cuda_cflags=cuda_flags,
        extra_include_paths=include_paths,
        extra_ldflags=list(_OMP) + link_paths + (
            ["-lcublas", "-lcusolver", "-lcusparse"] if with_cuda else []),
        verbose=False,
    )


# Set in a child of os.fork() of a process that imported tenex (mark_forked_child, registered by tenex/__init__.py).
_forked_child = False


def mark_forked_child():
    """os.register_at_fork(after_in_child=...): the loops of the host paths of the modules of this process, loaded now
    or later, run on the host pool of the package (host_loops.h)."""
    global _forked_child
    _forked_child = True
    for module in (_module, _cuda_module):
        if module is not None and hasattr(module, "mark_forked_child"):
            module.mark_forked_child()


def _load(device="cpu"):
    """Load the selected AOT or explicitly requested JIT module, without fallback."""
    global _module, _cuda_module
    from tenex._ext import TE_ONLY
    if TE_ONLY:
        raise RuntimeError("Pseudotime is unavailable in the Apple TE-only wheel. Install the full TENEX wheel.")
    cuda = device == "cuda"
    cached = _cuda_module if cuda else _module
    if cached is not None:
        return cached
    with _lock:
        cached = _cuda_module if cuda else _module
        if cached is not None:
            return cached
        from tenex import _hooks
        mode = (_hooks.get("pseudotime_jit") or "").lower()
        if mode not in ("", "0", "false", "1", "true"):
            raise ValueError("the hook pseudotime_jit must be 0, false, 1 or true")
        providers = _validate_cuda_runtime_packages() if cuda else None
        if mode not in ("1", "true"):
            try:
                mod = import_checked("pseudotime" if cuda else "pseudotime_cpu")
            except ImportError as error:
                raise RuntimeError(
                    "Cannot load the TENEX pseudotime AOT extension. "
                    "Automatic JIT fallback is disabled. Install a compatible AOT wheel "
                    "or, in a source checkout, explicitly select the JIT build "
                    "(tenex._hooks.override(pseudotime_jit=\"1\")) before the first call."
                ) from error
        else:
            mod = _jit(with_cuda=cuda)
            from tenex._kernel_code import register_code_refusal
            register_code_refusal(mod)
            _hooks.register(mod)
        mod = _validate_pseudotime_abi(mod)
        # (a child of fork() of a process that imported tenex runs the loops of the host paths on the host pool, also
        # when this module loads only after the fork: host_loops.h forked_child)
        if _forked_child and hasattr(mod, "mark_forked_child"):
            mod.mark_forked_child()
        # (the refusal of a unit that does not fit the memory of its device: the retry of a stage takes it as one)
        if hasattr(mod, "MemoryRefusalError"):
            from tenex._memory_plan import register_refusal_type
            register_refusal_type(mod.MemoryRefusalError)
        if bool(mod.with_cuda()) != cuda:
            raise RuntimeError("The selected pseudotime extension has incompatible device capabilities")
        if cuda:
            _validate_bound_cuda_libraries(mod, providers)
            # the memory plans of the module count on the share of the room of tenex._memory_plan (smaller while a
            # stage runs again after its device ran out of memory)
            if hasattr(mod, "set_plan_share"):
                from tenex import _memory_plan
                _memory_plan.add_share_hook(mod.set_plan_share)
            _cuda_module = mod
        else:
            _module = mod
        return mod


def _contains_cuda(value):
    import torch
    if isinstance(value, torch.Tensor):
        return value.is_cuda
    if isinstance(value, (tuple, list)):
        return any(_contains_cuda(item) for item in value)
    if isinstance(value, dict):
        return any(_contains_cuda(item) for item in value.values())
    return False


# The first uses of the CUDA entries of the extension beside its code, only those that their arguments reach: the
# libraries (the NVIDIA linear algebra diagnostic of Slingshot makes handles of cuBLAS and cuSOLVER of its own, the dense
# principal graph uses those of PyTorch; Slingshot otherwise, the tiled principal graph, the neighbors, DPT and PAGA run
# no library routine), and the stack groups that the stages of the entry launch (kernel_stack_stage.h).
_LIBRARIES = (("slingshot_nvidia_linalg_diagnostic", "own"), ("monocle3_principal_graph_native", "torch"))
_STACK_GROUPS = (("slingshot", ("curve_projection", "slingshot_geometry")), ("knn", ("knn",)),
                 ("dpt", ("knn",)), ("paga", ("knn",)), ("npy_sum", ("numpy_sum",)))


def _cuda_device(values):
    import torch
    for value in values:
        if isinstance(value, torch.Tensor) and value.is_cuda:
            return value.device.index
        if isinstance(value, (list, tuple)):
            found = _cuda_device(value)
            if found is not None:
                return found
        if isinstance(value, dict):
            found = _cuda_device(list(value.values()))
            if found is not None:
                return found
    return None


def _cuda_call(name, args, kwargs, merge=False):
    """A CUDA entry inside the code of a call: its first uses declared (tenex._kernel_code.declare_first_use), so that
    every refusal states the code of the extension and the libraries that the entry loads later, then the entry."""
    import torch
    from tenex._kernel_code import declare_first_use
    device = _cuda_device([args, kwargs])
    device = torch.cuda.current_device() if device is None else device
    libraries = next((kind for entry, kind in _LIBRARIES if name == entry), None)
    groups = next((groups for prefix, groups in _STACK_GROUPS if name.startswith(prefix)), ())
    declare_first_use([device], ("pseudotime",), blas=libraries, solver=libraries, stack=("pseudotime", groups),
                      merge=merge)
    return getattr(_load("cuda"), name)(*args, **kwargs)


class _Dispatch:
    """Select an AOT module from input storage before executing any operator.

    A failure never retries another device, build or solver. Tensor-free
    metadata operations and introspection use the common CPU binding surface
    without loading CUDA libraries. CUDA-only diagnostic bindings require
    ``ext("cuda")`` so capability checks refer to an actual selected module.
    """
    def __getattr__(self, name):
        attribute = getattr(_load("cpu"), name)  # Preserve AttributeError for hasattr.
        if not callable(attribute) or name.startswith("__"):
            return attribute
        def call(*args, **kwargs):
            device = "cuda" if _contains_cuda((args, kwargs)) else "cpu"
            if device == "cpu":
                return getattr(_load(device), name)(*args, **kwargs)
            from tenex._device_calls import hold_pending
            hold_pending()          # the first native work of a call on CUDA takes its pending GPUs
            # (the load of the module inside the code of the call: under eager loading its import loads its code,
            # which then counts for the call, tenex._kernel_code)
            from tenex._kernel_code import call_code_window
            from tenex._kernel_code import call_open
            if call_open():
                # (inside the call of a public entry: the first uses of this entry beside those that the call declared)
                return _cuda_call(name, args, kwargs, merge=True)
            return call_code_window(lambda: _cuda_call(name, args, kwargs))()
        return call


_dispatch = _Dispatch()


_call_memory_state = threading.local()


@contextlib.contextmanager
def call_memory(device):
    """The call memory of a pseudotime call on a CUDA device (pseudotime_memory.h call_held_bytes): begun before the
    first copy of the call to the device and ended when the call ends, also with an error, so that a refusal in the
    middle of the call states the memory that the call holds with its unit. Nothing for a call on the host, and
    nothing inside the call memory of an outer call of the same thread (which goes on and ends it)."""
    import torch
    target = torch.device(device)
    if target.type != "cuda" or getattr(_call_memory_state, "active", False):
        yield
        return
    module = ext("cuda")
    module.begin_call_memory(target.index if target.index is not None else torch.cuda.current_device())
    _call_memory_state.active = True
    try:
        yield
    finally:
        _call_memory_state.active = False
        module.end_call_memory()


def ext(device=None):
    """Return an input-dispatched facade, or an explicitly selected module."""
    if device is None:
        return _dispatch
    from tenex.pseudotime._arguments import device as device_argument
    kind = device_argument(device, available=False).type
    if kind == "cuda":
        from tenex._device_calls import hold_pending
        hold_pending()                  # the first native work of a call on CUDA takes its pending GPUs
    return _load(kind)

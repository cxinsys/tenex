"""
TENEX build script.

Builds the CUDA extensions ahead of time (AOT) into the wheel. This needs
PyTorch with CUDA and nvcc, so install PyTorch first and build with
``pip install . --no-build-isolation`` so the build sees your torch. Set
``TENEX_CPU_ONLY=1`` to build the CPU AOT extension without a CUDA toolkit.
On arm64 macOS, add ``TENEX_METAL=1`` to include the Metal kernels.
All builds require a compatible PyTorch Python package at build time.
"""
import os
import threading
import subprocess
import json
from pathlib import Path
import shutil
import sys
import platform
import re
import runpy
from setuptools import setup
from setuptools.command.build_py import build_py

# The version of the package is the __version__ of tenex/__init__.py, its one source: the build tag of the
# extensions and the loader that checks it (tenex/kernels/_loader.py) both read it. TENEX_VERSION sets the version
# of the distribution only. The PyPI release uses the plain version, and the self-hosted wheel-index CI sets a
# local-tagged string (for example "0.2.0+pt212cu132"). No CUDA tag is appended here, so the version is never
# doubled.
PACKAGE_VERSION = re.search(r'^__version__ = "([^"]+)"$',
                            (Path(__file__).resolve().parent / "tenex" / "__init__.py").read_text(encoding="utf-8"),
                            flags=re.M).group(1)
VERSION = os.environ.get("TENEX_VERSION", PACKAGE_VERSION)

# tools/build_apple_te.py creates this marker only in its isolated staging tree.
TE_ONLY = Path(__file__).resolve().with_name("tenex").joinpath("_ext", "_te_only.py").is_file()
CPU_ONLY = os.environ.get("TENEX_CPU_ONLY", "").lower() in ("1", "true", "yes")

if TE_ONLY:
    if not CPU_ONLY or sys.platform != "darwin" or platform.machine() != "arm64":
        raise RuntimeError("The TE-only build requires Apple Silicon and TENEX_CPU_ONLY=1")
    VERSION = PACKAGE_VERSION + "+applete"
METAL = os.environ.get("TENEX_METAL", "0").lower() in ("1", "true", "yes")
APPLE_SILICON = sys.platform == "darwin" and platform.machine().lower() == "arm64"
APPLE_BRIDGE = "tenex/csrc/apple_device.mm"
if METAL and (not APPLE_SILICON or not CPU_ONLY):
    raise RuntimeError("TENEX_METAL=1 requires native arm64 macOS and TENEX_CPU_ONLY=1 (no CUDA)")


# The extensions are built against the installed PyTorch. An isolated build environment (pip without
# --no-build-isolation) has none, and a PyTorch installed there could differ from the one that runs TENEX.
try:
    import torch
except ImportError as error:
    raise SystemExit(
        "TENEX builds its extensions against the installed PyTorch, and this build environment has none. "
        "Install PyTorch first (see INSTALL.md), then build without build isolation, for example "
        "pip install --no-build-isolation . or pip install -e \".[dev]\" --no-build-isolation") from error
DEFAULT_CUDA_ARCHITECTURES = "7.5;8.6;8.9;12.0"
X86_64 = platform.machine().lower() in {"x86_64", "amd64"}
PORTABLE_CPU = not X86_64 or os.environ.get("TENEX_CPU_PORTABLE", "0") == "1"


def configure_cuda_architectures():
    selected = os.environ.setdefault("TORCH_CUDA_ARCH_LIST", DEFAULT_CUDA_ARCHITECTURES)
    if not selected.strip():
        raise ValueError("TORCH_CUDA_ARCH_LIST must not be empty. Unset it for the multi-architecture default.")
    return selected


class TenexBuildPy(build_py):
    """Copy the third-party notices into the package and record the CUDA architectures of the build."""

    def run(self):
        super().run()
        if not self.editable_mode:
            shutil.copy2(Path(__file__).resolve().parent / "THIRD_PARTY_NOTICES",
                         Path(self.build_lib) / "tenex" / "THIRD_PARTY_NOTICES")
        if not CPU_ONLY and not self.editable_mode:
            architectures = os.environ["TORCH_CUDA_ARCH_LIST"]
            target = Path(self.build_lib) / "tenex" / "_ext"
            target.mkdir(parents=True, exist_ok=True)
            (target / "cuda_architectures.json").write_text(
                json.dumps({"torch_cuda_arch_list": architectures}, indent=2) + "\n")


def native_ext_modules(cpu_only=False):
    """Build CPU operators independently of CUDA and optional reference tools."""
    import torch
    from torch.utils.cpp_extension import CppExtension, CUDAExtension, CUDA_HOME

    if not cpu_only and torch.version.cuda is None:
        raise RuntimeError(
            "CUDA AOT builds require CUDA-enabled PyTorch. Install the matching "
            "PyTorch wheel or explicitly set TENEX_CPU_ONLY=1."
        )
    # A distributable build must not inherit only the GPU of the builder.
    # Explicit research builds may select a narrower list, recorded in-wheel.
    if not cpu_only:
        configure_cuda_architectures()
        toolkit_paths = runpy.run_path(str(Path(__file__).resolve().parent / "tenex" / "_cuda_toolkit.py"))["cuda_toolkit_paths"]
        cuda_includes, cuda_libraries = toolkit_paths(CUDA_HOME)
    else:
        cuda_includes, cuda_libraries = [], []

    cuda_flags = ["-O3", "--use_fast_math"]
    # The compiler flags of the Python build (sysconfig CFLAGS) include -g, which writes DWARF debug sections into
    # every extension with C++ sources. The linker leaves them out of the shipped binaries. Code and data are not
    # changed.
    strip_debug = ["-Wl,--strip-debug"] if sys.platform.startswith("linux") else []
    # Resolve CUDA userspace dependencies from Python wheels, never a build
    # machine's CUDA/Conda installation. CUDA 13 wheels share nvidia/cu13/lib.
    cuda_major = int(torch.version.cuda.split('.')[0]) if not cpu_only else 0
    if os.name != "nt":
        runtime_dirs = ["$ORIGIN/../../torch/lib"]
        if cuda_major >= 13:
            runtime_dirs.insert(0, f"$ORIGIN/../../nvidia/cu{cuda_major}/lib")
        else:
            runtime_dirs[:0] = [f"$ORIGIN/../../nvidia/{name}/lib" for name in
                               ("cublas", "cuda_runtime", "cusolver", "cusparse", "nvjitlink")]
        runtime_link_args = ["-Wl,--disable-new-dtags"] + strip_debug
    else:
        runtime_dirs, runtime_link_args = [], []
    trace_flags = ["-O3"]  # TRACE kernels use log2f, so no --use_fast_math
    # Bin boundaries are sensitive to floating-point contraction. Keep a fixed
    # operation sequence in the dedicated FSBW-L implementation.
    binning_flags = ["-O3", "--fmad=false"]

    def ext(name, source, flags, libraries=()):
        return CUDAExtension(
            name=f"tenex._ext.{name}",
            sources=[f"tenex/csrc/{source}"],
            extra_compile_args={"nvcc": flags},
            include_dirs=cuda_includes,
            library_dirs=cuda_libraries,
            libraries=list(libraries),
            runtime_library_dirs=runtime_dirs,
            extra_link_args=runtime_link_args,
        )

    # tenex.pseudotime reproduces reference implementations bit for bit, so
    # every multiply and add must stay a separate IEEE operation: no
    # --use_fast_math and no fused multiply-add contraction on either side.
    if os.name == "nt":
        pt_cxx = ["/O2", "/fp:strict", "/DTENEX_WITH_CUDA", "/DTNX_TRAJ_WITH_CUDA", "/DTNX_TRAJ_WITH_LOUVAIN"]
        pt_nvcc = ["-O3", "--fmad=false", "-DTENEX_WITH_CUDA", "-DTNX_TRAJ_WITH_CUDA"]
        pt_link = []
    else:
        # -fopenmp: at::parallel_for of the CPU path needs the OpenMP pragmas.
        # The trajectory sources (tenex/csrc/trajectory/) require exactly these
        # host and device flags as well: -ffp-contract=off and --fmad=false.
        pt_cxx = ["-O3", "-ffp-contract=off", "-frounding-math", "-DTENEX_WITH_CUDA",
                  "-DTNX_TRAJ_WITH_CUDA", "-DTNX_TRAJ_WITH_LOUVAIN"]
        pt_nvcc = ["-O3", "--fmad=false", "-Xcompiler", "-ffp-contract=off", "-Xcompiler", "-frounding-math",
                   "-DTENEX_WITH_CUDA", "-DTNX_TRAJ_WITH_CUDA"]
        pt_link = list(strip_debug)
        if sys.platform.startswith("linux"):
            if X86_64:
                # Eigen must use SSE2 for spectral initialization even on x86-64-v3 toolchains.
                # Individual SIMD kernels enable wider instructions through target attributes.
                pt_cxx.append("-march=x86-64")
            pt_cxx.append("-fopenmp")
            pt_link.append("-fopenmp")
    pt_libraries = ["cublas", "cusolver", "cusparse"]
    pt_sources = ["tenex/csrc/pseudotime.cpp", "tenex/csrc/pseudotime_trajectory.cpp",
                 "tenex/csrc/slingshot_curves/slingshot_curves.cpp",
                 "tenex/csrc/slingshot_curves/lineage_groups.cpp",
                 "tenex/csrc/slingshot_geometry/geometry_host.cpp",
                 "tenex/csrc/slingshot_shrinkage_profile.cpp",
                 "tenex/csrc/trajectory/cluster_tree/cluster_tree.cpp",
                 "tenex/csrc/tiled_principal_graph.cpp",
                 "tenex/csrc/tiled_soft_kernels.cpp",
                 "tenex/csrc/tiled_soft_kernels_avx2.cpp",
                 "tenex/csrc/tiled_soft_kernels_avx512.cpp",
                 "tenex/csrc/trajectory/curve/curve_reductions.cpp",
                 "tenex/csrc/trajectory/curve/curve_projection.cpp",
                 "tenex/csrc/trajectory/curve/curve_leaf.cpp",
                 "tenex/csrc/trajectory/curve/curve_leaf_avx2.cpp",
                 "tenex/csrc/trajectory/curve/curve_leaf_avx512.cpp",
                 "tenex/csrc/trajectory/smoothing_spline/smoothing_spline_host.cpp",
                 "tenex/csrc/trajectory/labels/labels.cpp",
                 "tenex/csrc/trajectory/labels/real_label_text.cpp",
                 "tenex/csrc/trajectory/labels/scale_powers.cpp",
                 "tenex/csrc/trajectory/reference_rng/reference_rng.cpp",
                 "tenex/csrc/trajectory/reference_rng/hartigan_wong_kmeans.cpp",
                 "tenex/csrc/trajectory/reference_rng/kmeans_scan_avx2.cpp",
                 "tenex/csrc/trajectory/reference_rng/graph_initialization.cpp",
                 "tenex/csrc/trajectory/principal_graph/matrix_ops.cpp",
                 "tenex/csrc/trajectory/principal_graph/simpleppt.cpp",
                 "tenex/csrc/trajectory/principal_graph/soft_window.cpp",
                 "tenex/csrc/trajectory/principal_graph/soft_window_avx2.cpp",
                 "tenex/csrc/trajectory/principal_graph/partition_stats.cpp",
                 "tenex/csrc/trajectory/principal_graph/normal_tail.cpp",
                 "tenex/csrc/trajectory/monocle3_graph/named_graph.cpp",
                 "tenex/csrc/trajectory/monocle3_graph/annoy_knn.cpp",
                 "tenex/csrc/trajectory/monocle3_graph/monocle3_pipeline.cpp",
                 "tenex/csrc/trajectory/monocle3_graph/monocle3_scope.cpp",
                 "tenex/csrc/trajectory/monocle3_graph/monocle3_device_pipeline.cpp",
                 "tenex/csrc/trajectory/monocle3_graph/annoy_build.cpp",
                 "tenex/csrc/trajectory/louvain_rng/louvain_rng.cpp",
                 "tenex/csrc/trajectory/monocle3_cells/angular_index.cpp",
                 "tenex/csrc/trajectory/monocle3_cells/embedding_graph.cpp",
                 "tenex/csrc/trajectory/monocle3_cells/layout_optimizer.cpp",
                 "tenex/csrc/trajectory/monocle3_cells/spectral_start.cpp",
                 "tenex/csrc/trajectory/monocle3_cells/pca_start.cpp",
                 "tenex/csrc/trajectory/monocle3_cells/leiden.cpp",
                 "tenex/csrc/trajectory/monocle3_cells/cell_clusters.cpp",
                 "tenex/csrc/trajectory/monocle3_cells/reduce_dimension.cpp",
                 "tenex/csrc/trajectory/monocle3_cells/lanczos_host.cpp",
                 "tenex/csrc/monocle3_cells_torch.cpp",
                 "tenex/csrc/monocle3_cells_device.cpp",
                 "tenex/csrc/monocle3_learn_graph_torch.cpp",
                 "tenex/csrc/monocle3_blas_provider.cpp",
                 "tenex/csrc/trajectory/monocle3_preprocess/preprocess.cpp",
                 "tenex/csrc/monocle3_preprocess_torch.cpp",
                 "tenex/csrc/openblas_native/src/ob033_level1.cpp",
                 "tenex/csrc/openblas_native/src/ob033_level2.cpp",
                 "tenex/csrc/openblas_native/src/ob033_level3.cpp",
                 "tenex/csrc/openblas_native/src/ob033_lapack.cpp",
                 "tenex/csrc/openblas_native/src/ob033_api.cpp",
                 "tenex/csrc/openblas_native/src/ob033_simd_scalar.cpp",
                 "tenex/csrc/openblas_native/src/ob033_simd_avx2.cpp",
                 "tenex/csrc/openblas_native/src/ob033_simd_avx512.cpp",
                 "tenex/csrc/openblas_native/src/ob_variants.cpp",
                 "tenex/csrc/openblas_native/src/ob_blas_extra.cpp",
                 "tenex/csrc/openblas_native/src/ob_lapack_aux.cpp",
                 "tenex/csrc/openblas_native/src/ob_lapack_householder.cpp",
                 "tenex/csrc/openblas_native/src/ob_lapack_bdsdc.cpp",
                 "tenex/csrc/openblas_native/src/ob_lapack_gesdd.cpp",
                 "tenex/csrc/paga_labels.cpp",
                 "tenex/csrc/dpt_arnaud/dpt_arnaud_cpu.cpp",
                 "tenex/csrc/dpt_arnaud/cpu_vector_avx2.cpp",
                 "tenex/csrc/dpt_arnaud/dpt_arnaud_torch.cpp",
                 "tenex/csrc/knn_cpu/knn_block.cpp",
                 "tenex/csrc/knn_cpu/knn_block_scalar.cpp",
                 "tenex/csrc/knn_cpu/knn_block_avx2.cpp",
                 "tenex/csrc/knn_cpu/knn_block_avx512.cpp",
                 "tenex/csrc/pseudotime_cuda.cu",
                 "tenex/csrc/slingshot_linalg_cuda.cu",
                 "tenex/csrc/slingshot_geometry/geometry_cuda.cu",
                 "tenex/csrc/slingshot_geometry/geometry_cuda_host.cpp",
                 "tenex/csrc/slingshot_pc1/pc1_cuda.cu",
                 "tenex/csrc/trajectory_curve_reductions_cuda.cu",
                 "tenex/csrc/trajectory_curve_projection_cuda.cu",
                 "tenex/csrc/tiled_principal_graph_cuda.cu",
                 "tenex/csrc/monocle3_cuda.cu",
                 "tenex/csrc/monocle3_cells_cuda.cu",
                 "tenex/csrc/monocle3_preprocess_cuda.cu",
                 "tenex/csrc/trajectory/smoothing_spline/smoothing_spline_cuda.cu",
                 "tenex/csrc/paga_labels_cuda.cu",
                 "tenex/csrc/dpt_arnaud/dpt_arnaud_cuda.cu",
                 "tenex/csrc/dpt_arnaud/dpt_arnaud_torch_cuda.cu"]
    host_sources = [source for source in pt_sources if not source.endswith('.cu')]
    host_flags = [flag for flag in pt_cxx if 'WITH_CUDA' not in flag]
    prefix = "/D" if os.name == "nt" else "-D"
    if PORTABLE_CPU:
        for flags in (host_flags, pt_cxx):
            flags.extend(prefix + name for name in (
                "TNX_FORCE_PORTABLE_FLOAT80", "TNX_DPT_FORCE_F80_EMULATION", "TNX_DISABLE_X86_SIMD"))
        avx_sources = [source for source in host_sources if source.endswith(
            ("ob033_simd_avx2.cpp", "ob033_simd_avx512.cpp", "knn_block_avx2.cpp", "knn_block_avx512.cpp"))]
        host_sources = [source for source in host_sources if source not in avx_sources]
        pt_sources = [source for source in pt_sources if source not in avx_sources]
    cpu_rpath = (["@loader_path/../../torch/lib"] if sys.platform == "darwin"
                 else ["$ORIGIN/../../torch/lib"] if sys.platform.startswith("linux") else [])
    # (the Eigen and Spectra headers of the spectral start of the UMAP step, trajectory/monocle3_cells/spectral_start.cpp)
    csrc_root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tenex", "csrc")
    eigen_includes = [os.path.join(csrc_root, "third_party", "eigen"), os.path.join(csrc_root, "third_party", "spectra")]
    cpu = CppExtension(
        name="tenex._ext.pseudotime_cpu", sources=host_sources,
        depends=["tenex/csrc/cell_order.h", "tenex/csrc/native_pipeline.h"],
        include_dirs=[csrc_root] + eigen_includes,
        extra_compile_args=host_flags,
        extra_link_args=pt_link,
        runtime_library_dirs=cpu_rpath,
    )
    te_cpu = CppExtension(
        name="tenex._ext.te_cpu", sources=["tenex/csrc/te_cpu.cpp"], depends=["tenex/csrc/thread_group.h"],
        extra_compile_args=(["/O2", "/fp:strict"] if os.name == "nt" else ["-O3", "-ffp-contract=off"])
        + ([prefix + "TNX_DISABLE_X86_SIMD"] if PORTABLE_CPU else []),
        extra_link_args=strip_debug,
        runtime_library_dirs=cpu_rpath,
    )
    if METAL:
        te_cpu.extra_compile_args.append("-DTENEX_METAL_AOT")
        te_cpu.depends.extend(["tenex/csrc/metal_hte.h", "tenex/csrc/metal_hte.mm", "tenex/csrc/metal_hte.metal"])
    gaussian_te_cpu = CppExtension(
        name="tenex._ext.gaussian_te_cpu", sources=["tenex/csrc/gaussian_te_cpu.cpp"],
        depends=["tenex/csrc/mapped_fdr.h"],
        include_dirs=[os.path.join(os.path.dirname(os.path.abspath(__file__)), "tenex", "csrc")],
        extra_compile_args=["/O2", "/fp:strict"] if os.name == "nt" else ["-O3", "-ffp-contract=off"],
        extra_link_args=strip_debug,
        runtime_library_dirs=cpu_rpath,
    )
    # the multivariate histogram TE on the CPU: a fixed order of IEEE operations, without contraction; -fopenmp on
    # Linux: at::parallel_for needs the OpenMP pragmas (each thread computes whole values, so the threads change no
    # value)
    openmp = ["-fopenmp"] if sys.platform.startswith("linux") else []
    histogram_te_cpu = CppExtension(
        name="tenex._ext.histogram_te_cpu", sources=["tenex/csrc/histogram_te_multivariate_cpu.cpp"],
        depends=["tenex/csrc/gaussian_te_multivariate_p_values.h", "tenex/csrc/gaussian_te_bartlett.h",
                 "tenex/csrc/histogram_te_eigen_host.h", "tenex/csrc/gaussian_te_multivariate_host.h"],
        include_dirs=[os.path.join(os.path.dirname(os.path.abspath(__file__)), "tenex", "csrc")],
        extra_compile_args=["/O2", "/fp:strict"] if os.name == "nt" else ["-O3", "-ffp-contract=off"] + openmp,
        extra_link_args=strip_debug + openmp,
        runtime_library_dirs=cpu_rpath,
    )
    if APPLE_SILICON:
        frameworks = ["-framework", "Metal", "-framework", "Foundation",
                      "-framework", "CoreML", "-framework", "CoreVideo"]
        for module in (te_cpu, gaussian_te_cpu, histogram_te_cpu):
            module.extra_compile_args = [*module.extra_compile_args, "-DTENEX_APPLE_NETWORK"]
            module.extra_link_args = [*module.extra_link_args, *frameworks]
            module.depends.extend([APPLE_BRIDGE, "tenex/csrc/apple_device.h"])
    # the Lanczos spectral norm of network deconvolution, with the operations of the CUDA module in its order
    network_deconvolution_cpu = CppExtension(
        name="tenex._ext.network_deconvolution_cpu", sources=["tenex/csrc/network_deconvolution_cpu.cpp"],
        include_dirs=[os.path.join(os.path.dirname(os.path.abspath(__file__)), "tenex", "csrc")],
        extra_compile_args=["/O2", "/fp:strict"] if os.name == "nt" else ["-O3", "-ffp-contract=off"],
        extra_link_args=strip_debug,
        runtime_library_dirs=cpu_rpath,
    )
    if cpu_only:
        modules = [te_cpu, gaussian_te_cpu, histogram_te_cpu, network_deconvolution_cpu]
        return add_build_tag(modules if TE_ONLY else [cpu, *modules])
    pseudotime = CUDAExtension(
        name="tenex._ext.pseudotime", sources=pt_sources,
        include_dirs=[csrc_root] + eigen_includes + cuda_includes,
        library_dirs=cuda_libraries,
        libraries=pt_libraries,
        extra_compile_args={"cxx": pt_cxx, "nvcc": pt_nvcc},
        extra_link_args=pt_link + runtime_link_args,
        runtime_library_dirs=runtime_dirs,
    )
    native_pipeline = CUDAExtension(
        name="tenex._ext.native_pipeline",
        sources=[
            "tenex/csrc/native_pipeline.cpp",
            "tenex/csrc/native_pipeline_cuda.cu",
            "tenex/csrc/network_workflow.cpp",
            "tenex/csrc/network_workflow_deconvolution.cu",
        ],
        depends=["tenex/csrc/cell_order.h", "tenex/csrc/native_pipeline.h", "tenex/csrc/fdr_select.h", "tenex/csrc/kernel_stack.h",
                 "tenex/csrc/kernel_stack_stage.h", "tenex/csrc/thread_group.h", "tenex/csrc/device_calls_api.h",
                 "tenex/csrc/device_leases_api.h",
                 "tenex/csrc/network_deconvolution.cu", "tenex/csrc/network_deconvolution_lanczos.h"],
        include_dirs=[os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "tenex", "csrc")] + cuda_includes,
        library_dirs=cuda_libraries, libraries=["cusolver"],
        # The FSBW-L boundary decisions need separately rounded products and
        # sums: --fmad=false keeps fused multiply-adds out of the device code
        # and -ffp-contract=off out of the C++ unit.
        extra_compile_args={"cxx": ["-O3", "-ffp-contract=off"],
                            "nvcc": ["-O3", "--fmad=false", "-Xcompiler", "-ffp-contract=off"]},
        runtime_library_dirs=runtime_dirs,
        extra_link_args=runtime_link_args,
    )

    # The lease table of the process (one TENEX call at a time on each GPU): host code only, in an extension of its
    # own, so that every extension that works on a GPU attaches to it without loading the native pipeline.
    device_leases = CppExtension(
        name="tenex._ext.device_leases", sources=["tenex/csrc/device_leases.cpp"],
        depends=["tenex/csrc/device_leases_api.h"],
        include_dirs=[os.path.join(os.path.dirname(os.path.abspath(__file__)), "tenex", "csrc")],
        extra_compile_args=["-O2"] if os.name != "nt" else ["/O2"],
        extra_link_args=strip_debug,
        runtime_library_dirs=cpu_rpath,
    )

    return add_build_tag([
        device_leases,
        ext("te_smem", "full_smem.cu", cuda_flags),
        ext("te_adaptive_smem", "adaptive_smem.cu", cuda_flags),
        ext("te_gmem", "gmem.cu", cuda_flags),
        ext("binning_cuda", "binning_cuda.cu", binning_flags),
        ext("binarize_cuda", "binarize_cuda.cu", cuda_flags),
        ext("full_smem_surrogate_test", "full_smem_surrogate_test.cu", cuda_flags),
        ext("adaptive_smem_surrogate_test", "adaptive_smem_surrogate_test.cu", cuda_flags),
        ext("trace_sort_entropy", "trace_sort_entropy.cu", trace_flags),
        ext("trace_remap", "trace_remap.cu", trace_flags),
        ext("trace_hash_entropy", "trace_hash_entropy.cu", trace_flags),
        # (cuSOLVER: the workspaces of the eigensolvers of the plan of the Gaussian POINT)
        ext("point_cuda", "point_cuda.cu", cuda_flags, libraries=["cusolver"]),
        pseudotime,
        cpu,
        te_cpu,
        gaussian_te_cpu,
        histogram_te_cpu,
        network_deconvolution_cpu,
        CUDAExtension(
            name="tenex._ext.gaussian_te_cuda", sources=["tenex/csrc/gaussian_te_cuda.cu"],
            depends=["tenex/csrc/kernel_stack.h", "tenex/csrc/kernel_stack_stage.h", "tenex/csrc/thread_group.h",
                     "tenex/csrc/gaussian_te_multivariate.cuh", "tenex/csrc/gaussian_te_multivariate_p_values.cuh",
                     "tenex/csrc/gaussian_te_multivariate_p_values.h", "tenex/csrc/gaussian_te_bartlett.h"],
            include_dirs=[os.path.join(os.path.dirname(os.path.abspath(__file__)), "tenex", "csrc")] + cuda_includes,
            library_dirs=cuda_libraries, libraries=["cublas"],
            # float64 moments without fast math or contraction, the arithmetic of the CPU path, in the device and in the
            # host code (the host computes the log table and the exact values of undecided series of mHTE); OpenMP on
            # Linux for the at::parallel_for of the host code (the exact values of undecided series, the zero test of
            # mHTE, the host eigensolver), where each thread computes whole values
            extra_compile_args={"cxx": ["-O3", "-ffp-contract=off"] + openmp,
                                "nvcc": ["-O3", "--fmad=false", "-Xcompiler", "-ffp-contract=off"] +
                                        (["-Xcompiler", "-fopenmp"] if openmp else [])},
            runtime_library_dirs=runtime_dirs, extra_link_args=runtime_link_args + openmp,
        ),
        CUDAExtension(
            name="tenex._ext.gaussian_surrogate_cuda", sources=["tenex/csrc/gaussian_surrogate_cuda.cu"],
            include_dirs=[os.path.join(os.path.dirname(os.path.abspath(__file__)), "tenex", "csrc")] + cuda_includes,
            library_dirs=cuda_libraries,
            # the float64 arithmetic of the Gaussian TE: no fast math and no contraction
            extra_compile_args={"cxx": ["-O3", "-ffp-contract=off"], "nvcc": ["-O3", "--fmad=false"]},
            runtime_library_dirs=runtime_dirs, extra_link_args=runtime_link_args,
        ),
        CUDAExtension(
            name="tenex._ext.network_deconvolution", sources=["tenex/csrc/network_deconvolution.cu"],
            include_dirs=cuda_includes, library_dirs=cuda_libraries, libraries=["cusolver"],
            # the IEEE division and addition of the PyTorch sequence and the fixed-order solve: no fast math and
            # no contraction, in the device and in the host code
            extra_compile_args={"cxx": ["-O3", "-ffp-contract=off"],
                                "nvcc": ["-O3", "--fmad=false", "-Xcompiler", "-ffp-contract=off"]},
            runtime_library_dirs=runtime_dirs, extra_link_args=runtime_link_args,
        ),
        native_pipeline,
    ])


local_headers = runpy.run_path(str(Path(__file__).resolve().parent / "tenex" / "_build_paths.py"))["local_headers"]


def add_build_tag(extensions):
    """Compile the build tag of tenex/_build_tag.py (version and digest of the native sources) into every
    extension. The loader of tenex/kernels/_loader.py refuses a module whose tag differs from its package. The
    version of the tag is the package version (tenex.__version__), which the loader expects, whatever
    TENEX_VERSION sets for the distribution."""
    root = Path(__file__).resolve().parent
    build_tag = runpy.run_path(str(root / "tenex" / "_build_tag.py"))
    source = build_tag["tag_source"](build_tag["tag_text"](PACKAGE_VERSION,
                                                           build_tag["source_digest"](root / "tenex")))
    path = root / "build" / "tenex_build_tag.cpp"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.is_file() or path.read_text() != source:
        path.write_text(source)
    for extension in extensions:
        # (every header of the package that the extension includes; the lists given above are kept)
        extension.depends = sorted(set(extension.depends) | set(local_headers(extension.sources, root)))
        extension.sources = list(extension.sources) + ["build/tenex_build_tag.cpp"]
        if os.name == "nt":
            # The linker keeps the unreferenced constant.
            extension.extra_link_args = list(extension.extra_link_args) + ["/INCLUDE:tenex_build_tag"]
    return extensions


from torch.utils.cpp_extension import BuildExtension

# The extensions built at once when build_ext gets no -j (--parallel).
_BUILD_JOBS = 8

# The MSVC options of the GCC options of the extensions: cl.exe ignores an option it does not know (warning D9002),
# so -O3 would leave a unit unoptimized and -ffp-contract=off would not be stated. /fp:strict is the option the CPU
# extensions use on Windows for the IEEE operation sequence (no contraction).
_MSVC_OPTIONS = {"-O3": "/O2", "-O2": "/O2", "-ffp-contract=off": "/fp:strict", "-frounding-math": "/fp:strict",
                 "-fopenmp": "/openmp"}


def windows_compiler_flags(flags, nvcc=False):
    """The flags of an extension for cl.exe (nvcc: the host options after -Xcompiler), each option once."""
    def host(flag):
        if flag.startswith("/"):
            return flag
        if flag.startswith("-D"):
            return "/D" + flag[2:]
        if flag not in _MSVC_OPTIONS:
            raise ValueError(f"no MSVC option for the compiler flag {flag!r} on Windows")
        return _MSVC_OPTIONS[flag]

    result, host_options = [], set()
    items = iter(flags)
    for flag in items:
        if nvcc and flag != "-Xcompiler":
            result.append(flag)
            continue
        option = host(next(items) if nvcc else flag)
        if option not in host_options:
            host_options.add(option)
            result += ["-Xcompiler", option] if nvcc else [option]
    return result


def compile_apple_bridge(extensions, build_temp):
    """Build the common Objective-C++ object before parallel extension builds."""
    consumers = [ext for ext in extensions if APPLE_BRIDGE in ext.depends]
    if not consumers:
        return
    target = Path(build_temp).resolve() / "apple"
    target.mkdir(parents=True, exist_ok=True)
    host = target / "apple_device.o"
    subprocess.run(["xcrun", "clang++", "-arch", "arm64", "-std=c++17", "-O3", "-ffp-contract=off",
                    "-fobjc-arc", "-fvisibility=hidden", "-mmacosx-version-min=11.0",
                    "-c", APPLE_BRIDGE, "-o", str(host)], check=True)
    for extension in consumers:
        extension.extra_objects = [*extension.extra_objects, str(host)]


def compile_metal(extension, build_temp):
    """Build every Metal shader and embed the native HTE library."""
    root = Path(__file__).resolve().parent
    src = root / "tenex" / "csrc"
    target = Path(build_temp).resolve()
    compile_libraries = runpy.run_path(str(root / "tenex" / "_metal_build.py"))["compile_libraries"]
    blob = compile_libraries(src, target)
    host = target / "metal_hte.o"
    tool = ["xcrun", "-sdk", "macosx"]
    with (target / "tenex_metallib.inc").open("w", encoding="ascii") as out:
        out.write("static const unsigned char metallib[] = {\n")
        for i in range(0, len(blob), 32):
            out.write(",".join(map(str, blob[i:i + 32])) + ",\n")
        out.write("};\n")
    flags = ["-I" + str(Path(folder).resolve()) for folder in extension.include_dirs]
    subprocess.run(tool + ["clang++", "-arch", "arm64", "-std=c++17", "-O3", "-fobjc-arc", "-fblocks",
                           "-fvisibility=hidden", "-I" + str(target), *flags, "-c", str(src / "metal_hte.mm"),
                           "-o", str(host)], check=True)
    extension.extra_objects = [*extension.extra_objects, str(host)]


class TenexBuildExtension(BuildExtension):
    """Build each extension in its own temporary directory, several extensions at once."""

    # The temporary directory of the extension a thread is building; the base directory otherwise. Extensions
    # are built in parallel threads (build_ext -j, default _BUILD_JOBS), so the directory cannot be shared state.
    _thread = threading.local()

    @property
    def build_temp(self):
        return getattr(self._thread, "build_temp", None) or self.__dict__.get("_build_temp_base")

    @build_temp.setter
    def build_temp(self, value):
        self.__dict__["_build_temp_base"] = value

    def finalize_options(self):
        super().finalize_options()
        if not self.parallel:
            self.parallel = _BUILD_JOBS

    def build_extension(self, extension):
        # CPU and CUDA use different macros for shared translation units.
        # Separate caches prevent them from replacing each other's objects.
        self._thread.build_temp = os.path.join(self.__dict__["_build_temp_base"], extension.name.replace(".", "_"))
        try:
            if extension.name == "tenex._ext.te_cpu" and METAL:
                compile_metal(extension, self.build_temp)
            super().build_extension(extension)
        finally:
            self._thread.build_temp = None
        # Compiler drivers can add an absolute -rpath of their own prefix after the
        # command-line flags; only the package-relative runtime paths are kept.
        if sys.platform.startswith("linux"):
            remove = runpy.run_path(str(Path(__file__).resolve().parent / "tenex" / "_build_paths.py"))["remove_absolute_runtime_paths"]
            remove(self.get_ext_fullpath(extension.name))

    def build_extensions(self):
        if APPLE_SILICON:
            compile_apple_bridge(self.extensions, self.build_temp)
        # Absolute runtime search paths of the build environment are removed from the
        # link commands, so that no build path is recorded in the extensions.
        if sys.platform.startswith("linux"):
            clean = runpy.run_path(str(Path(__file__).resolve().parent / "tenex" / "_build_paths.py"))["portable_runtime_linker_flags"]
            for name in ("linker_so", "linker_so_cxx"):
                arguments = getattr(self.compiler, name, None)
                if arguments is not None:
                    setattr(self.compiler, name, clean(arguments))
        if os.name != "nt":
            for extension in self.extensions:
                add_file_prefix_maps(extension)
                add_hidden_visibility(extension)
                # Python adds -g to every object. Release wheels keep no debug
                # sections. Respect explicit requests for debug information.
                if (sys.platform == "darwin" and CPU_ONLY and not self.debug
                        and not any("-g" in os.environ.get(key, "") for key in ("CFLAGS", "CXXFLAGS"))):
                    extension.extra_compile_args = [*extension.extra_compile_args, "-g0"]
        else:
            for extension in self.extensions:
                arguments = extension.extra_compile_args
                if isinstance(arguments, dict) and "nvcc" in arguments:
                    # A CUDA extension. The NVTX headers of CUB include <windows.h>, whose macros (near, far, OUT,
                    # ...) would replace names of the CUDA sources: on Windows CUB is compiled without its NVTX
                    # ranges. The thread support of the CUDA C++ library still includes <windows.h> in the host
                    # pass: NOMINMAX keeps min and max of it out of CUB and the sources, WIN32_LEAN_AND_MEAN the
                    # rarely used headers. USE_CUDA is the macro of the CUDA build of PyTorch: its headers select
                    # the declarations of that build (the device assertion registry of c10_cuda and the Windows
                    # branch of the compiled autograd packer, whose if-constexpr chain nvcc cannot compile).
                    defines = ["NOMINMAX", "WIN32_LEAN_AND_MEAN", "USE_CUDA"]
                    extension.extra_compile_args = dict(
                        arguments,
                        cxx=windows_compiler_flags(arguments.get("cxx", [])) + ["/D" + name for name in defines],
                        nvcc=windows_compiler_flags(arguments["nvcc"], nvcc=True) + ["-DCCCL_DISABLE_NVTX"]
                        + ["-D" + name for name in defines])
                elif isinstance(arguments, list):
                    extension.extra_compile_args = windows_compiler_flags(arguments)
        # Longest builds first (by the size of their CUDA sources), so that the parallel build is not left
        # waiting for one long extension started last.
        self.extensions.sort(key=lambda extension: -sum(os.path.getsize(source) for source in extension.sources
                                                        if source.endswith(".cu") and os.path.isfile(source)))
        super().build_extensions()


# Every symbol of an extension is local except its module init (PyInit_*, which pybind11 and PyTorch mark visible),
# so that no other object of the process can replace the internal symbols of TENEX: the static locals of inline
# functions are otherwise GNU unique symbols of the dynamic linker, shared by every object that defines them (a unit of
# the log2 header built with other flags then served the log2 of the CPU extension). The flags change no code of a
# function, only the binding of its symbols.
HIDDEN_VISIBILITY = ["-fvisibility=hidden", "-fvisibility-inlines-hidden"]


def add_hidden_visibility(extension):
    # New lists: several extensions share their flag lists.
    arguments = extension.extra_compile_args
    if isinstance(arguments, dict):
        arguments = dict(arguments)
        arguments["cxx"] = list(arguments.get("cxx", [])) + HIDDEN_VISIBILITY
        if "nvcc" in arguments:
            arguments["nvcc"] = list(arguments["nvcc"]) + [
                part for flag in HIDDEN_VISIBILITY for part in ("-Xcompiler", flag)]
        extension.extra_compile_args = arguments
    else:
        extension.extra_compile_args = list(arguments) + HIDDEN_VISIBILITY


def file_prefix_maps():
    """-ffile-prefix-map options that replace the source directory and the
    installation prefixes of the build environment (Python, CUDA toolkit) by fixed
    names in __FILE__ strings, so that the extensions record no build path. They do
    not change code generation."""
    from torch.utils.cpp_extension import CUDA_HOME
    prefixes = []
    for path, name in ((str(Path(__file__).resolve().parent), "tenex-src"),
                       (os.path.realpath(sys.prefix), "python-prefix"), (sys.prefix, "python-prefix"),
                       (os.path.realpath(CUDA_HOME) if CUDA_HOME else None, "cuda-toolkit")):
        if path and path not in (known for known, _ in prefixes):
            prefixes.append((path, name))
    # GCC uses the last matching option: list the longest (most specific) prefix last.
    prefixes.sort(key=lambda item: len(item[0]))
    return [f"-ffile-prefix-map={path}={name}" for path, name in prefixes]


def add_file_prefix_maps(extension):
    # New lists: several extensions share their flag lists.
    flags = file_prefix_maps()
    arguments = extension.extra_compile_args
    if isinstance(arguments, dict):
        arguments = dict(arguments)
        arguments["cxx"] = list(arguments.get("cxx", [])) + flags
        if "nvcc" in arguments:
            arguments["nvcc"] = list(arguments["nvcc"]) + [
                part for flag in flags for part in ("-Xcompiler", flag)]
        extension.extra_compile_args = arguments
    else:
        extension.extra_compile_args = list(arguments) + flags


ext_modules = native_ext_modules(cpu_only=CPU_ONLY)
cmdclass = {"build_ext": TenexBuildExtension, "build_py": TenexBuildPy}
# Lower bounds: the oldest versions that the release workflow tests (NumPy 1.26 in the Intel macOS job, SciPy 1.15
# with Python 3.10). Upper bounds: the next major versions, which no workflow tests. The package does not import
# pandas (FSBQ computes the rule of pandas.qcut itself). The tests use it, so the dev extra names it.
runtime_requirements = ["numpy>=1.26,<3", "scipy>=1.15,<2"]
torch_line = ".".join(torch.__version__.split("+")[0].split(".")[:2])
next_minor = str(int(torch_line.split(".")[1]) + 1)
# The extensions work with the PyTorch line they were built against only.
torch_requirement = f"torch>={torch_line},<{torch_line.split('.')[0]}.{next_minor}"
# Retain existing install spellings without repeating a base requirement.
torch_extra = [] if CPU_ONLY else [torch_requirement]
extras_require = {
    "cuda": torch_extra,
    "cpu": torch_extra,
    "kmeans": [],  # Native k-means needs no extra package.
    "dev": ["pytest", *torch_extra, "scikit-learn", "pandas>=2.3,<4"],
    "pseudotime-reference": ["threadpoolctl"],
}
if TE_ONLY:
    del extras_require["pseudotime-reference"]
if not CPU_ONLY:
    cuda_major = torch.version.cuda.split(".")[0]
    extras_require["cupy"] = [f"cupy-cuda{cuda_major}x>=13.0"]
else:
    runtime_requirements.append(torch_requirement)
    if sys.platform == "darwin" and X86_64:
        runtime_requirements[0] = "numpy>=1.26,<2"  # The upstream Intel Mac torch line uses NumPy 1.x.


def package_readme():
    """Keep repository links relative and resolve them for public package indexes."""
    text = Path(__file__).with_name("README.md").read_text(encoding="utf-8")
    sha = os.environ.get("GITHUB_SHA", "")
    if os.environ.get("GITHUB_REPOSITORY") != "cxinsys/tenex" or not re.fullmatch("[0-9a-f]{40}", sha):
        return text

    def link(match):
        path = match.group(1)
        kind = "tree" if path.startswith("data/") else "blob"
        return f"](https://github.com/cxinsys/tenex/{kind}/{sha}/{path})"

    return re.sub(r"\]\(([^:)\s#][^:)\s]*)\)", link, text)


setup(
    name="tnx",
    long_description=package_readme(),
    long_description_content_type="text/markdown",
    version=VERSION,
    install_requires=runtime_requirements,
    extras_require=extras_require,
    options={"build": {"build_base": os.path.join(
        "build", "metal" if METAL else "cpu-portable" if CPU_ONLY and PORTABLE_CPU else "cpu" if CPU_ONLY else "cuda")}},
    ext_modules=ext_modules,
    cmdclass=cmdclass,
)

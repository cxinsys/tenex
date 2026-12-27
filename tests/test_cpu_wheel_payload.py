"""Reject CPU wheels polluted by a previous CUDA build in a shared build tree."""
import importlib.util
from pathlib import Path
import zipfile

import pytest

pytestmark = pytest.mark.source_tree
SHADERS = ("binary", "histogram", "compact", "exact_counts", "moments", "joint_states",
           "histogram_te", "metal_hte", "point_counts")


def add_counts(archive, problem=None):
    package = "tenex/assets/Counts.mlpackage/"
    if problem != "missing_counts_manifest":
        archive.writestr(package + "Manifest.json", "{}")
    if problem != "missing_counts_model":
        archive.writestr(package + "Data/com.apple.CoreML/model.mlmodel", b"stub")
    if problem != "missing_counts_weights":
        archive.writestr(package + "Data/com.apple.CoreML/weights/empty", b"")


@pytest.fixture
def checker():
    source = Path(__file__).resolve().parents[1] / "benchmarks/verify_cpu_wheel.py"
    spec = importlib.util.spec_from_file_location("tenex_cpu_wheel_checker", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("problem", [
    None, "cuda", "duplicate", "missing_te", "missing_moments", "missing_histogram_te", "missing_metal_hte",
    "missing_point_counts", "empty_shader", "missing_counts_manifest", "missing_counts_model", "missing_counts_weights",
    "torch", "manifest", "vendored",
    "extra_torch", "extra_cupy", "test_dependency",
])
def test_cpu_wheel_contract(checker, tmp_path, problem):
    wheel = tmp_path / "cpu.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        add_counts(archive, problem)
        archive.writestr("tenex/_ext/pseudotime_cpu.so", b"stub")
        archive.writestr("tenex/_ext/gaussian_te_cpu.so", b"stub")
        archive.writestr("tenex/_ext/histogram_te_cpu.so", b"stub")
        archive.writestr("tenex/_ext/network_deconvolution_cpu.so", b"stub")
        for shader in SHADERS:
            if problem != f"missing_{shader}":
                archive.writestr(f"tenex/csrc/{shader}.metal",
                                 b"" if problem == "empty_shader" and shader == "binary" else b"stub")
        if problem != "missing_te":
            archive.writestr("tenex/_ext/te_cpu.so", b"stub")
        if problem == "cuda":
            archive.writestr("tenex/_ext/pseudotime.so", b"stub")
        if problem == "duplicate":
            archive.writestr("tenex/_ext/te_cpu.pyd", b"stub")
        if problem == "manifest":
            archive.writestr("tenex/_ext/cuda_architectures.json", "{}")
        if problem == "vendored":                  # (the packaged LAPACK of earlier builds)
            archive.writestr("tenex/_vendor/openblas/libscipy_openblas.so", b"stub")
        deps = ["numpy>=1.26,<3", "scipy>=1.15,<2", 'pytest; extra == "dev"']
        if problem != "torch":
            deps.append("torch>=2.12,<2.13")
        if problem == "extra_torch":
            deps.append('torch>=2.12,<2.13; extra == "dev"')
        if problem == "extra_cupy":
            deps.append('cupy-cuda13x>=13; extra == "cupy"')
        if problem == "test_dependency":
            deps.append("pandas")
        requires = "".join(f"Requires-Dist: {dep}\n" for dep in deps)
        archive.writestr("tnx-0.2.0.dist-info/METADATA", f"Name: tnx\nVersion: 0.2.0\n{requires}")
    if problem:
        with pytest.raises(RuntimeError):
            checker.inspect_wheel(wheel)
    else:
        report = checker.inspect_wheel(wheel)
        assert report["version"] == "0.2.0"
        assert len(report["native_modules"]) == 5


@pytest.mark.parametrize("extra", [None, "tenex/csrc/openblas_native/src/ob033.cpp",
                                   "tenex/csrc/pseudotime_common.h", "tenex/_ext/pseudotime_cpu.so",
                                   "tenex/csrc/linear.h"])
def test_apple_te_wheel_isolated(checker, tmp_path, extra):
    wheel = tmp_path / "apple.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        add_counts(archive)
        archive.writestr("tenex/_ext/_te_only.py", "")
        for module in ("gaussian_te_cpu", "histogram_te_cpu", "network_deconvolution_cpu", "te_cpu"):
            archive.writestr(f"tenex/_ext/{module}.so", b"stub")
        for shader in SHADERS:
            archive.writestr(f"tenex/csrc/{shader}.metal", b"stub")
        archive.writestr("tenex/csrc/third_party/openblas/LICENSE", b"OpenBLAS license")
        archive.writestr("tnx-0.2.1+applete.dist-info/METADATA",
                         "Name: tnx\nVersion: 0.2.1+applete\nRequires-Dist: numpy>=1.26,<3\n"
                         "Requires-Dist: scipy>=1.15,<2\nRequires-Dist: torch>=2.12,<2.13\n")
        if extra:
            archive.writestr(extra, b"tnx_ob033" if extra.endswith("linear.h") else b"stub")
    with pytest.raises(RuntimeError):
        checker.inspect_wheel(wheel)
    if extra:
        with pytest.raises(RuntimeError):
            checker.inspect_wheel(wheel, te_only=True)
    else:
        assert len(checker.inspect_wheel(wheel, te_only=True)["native_modules"]) == 4

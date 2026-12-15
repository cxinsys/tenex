"""Reject CPU wheels polluted by a previous CUDA build in a shared build tree."""
import importlib.util
from pathlib import Path
import zipfile

import pytest

pytestmark = pytest.mark.source_tree


@pytest.fixture
def checker():
    source = Path(__file__).resolve().parents[1] / "benchmarks/verify_cpu_wheel.py"
    spec = importlib.util.spec_from_file_location("tenex_cpu_wheel_checker", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("problem", [None, "cuda", "duplicate", "missing_te", "torch", "manifest", "vendored"])
def test_cpu_wheel_contract(checker, tmp_path, problem):
    wheel = tmp_path / "cpu.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr("tenex/_ext/pseudotime_cpu.so", b"stub")
        archive.writestr("tenex/_ext/gaussian_te_cpu.so", b"stub")
        archive.writestr("tenex/_ext/histogram_te_cpu.so", b"stub")
        archive.writestr("tenex/_ext/network_deconvolution_cpu.so", b"stub")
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
        dependency = "" if problem == "torch" else "Requires-Dist: torch>=2.12,<2.13\n"
        archive.writestr("tnx-0.2.0.dist-info/METADATA", f"Name: tnx\nVersion: 0.2.0\n{dependency}")
    if problem:
        with pytest.raises(RuntimeError):
            checker.inspect_wheel(wheel)
    else:
        report = checker.inspect_wheel(wheel)
        assert report["version"] == "0.2.0"
        assert len(report["native_modules"]) == 5

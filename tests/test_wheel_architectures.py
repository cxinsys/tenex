"""A build setting is not evidence that a binary covers the advertised GPUs."""
import ast
import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace
import zipfile

import pytest

pytestmark = pytest.mark.source_tree


@pytest.fixture
def checker():
    path = Path(__file__).resolve().parents[1] / "benchmarks/verify_wheel_architectures.py"
    spec = importlib.util.spec_from_file_location("tenex_wheel_arch_checker", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_default_build_does_not_target_only_builder_hardware():
    tree = ast.parse((Path(__file__).resolve().parents[1] / "setup.py").read_text())
    defaults = next(ast.literal_eval(node.value) for node in tree.body
                    if isinstance(node, ast.Assign) and any(
                        isinstance(target, ast.Name) and target.id == "DEFAULT_CUDA_ARCHITECTURES"
                        for target in node.targets))
    assert set(defaults.split(";")) >= {"7.5", "8.6", "8.9", "12.0"}


def test_default_cuda_build_does_not_silently_accept_cpu_only_torch(monkeypatch):
    import torch
    import torch.utils.cpp_extension  # Discover its build settings before mutating version metadata.
    source = Path(__file__).resolve().parents[1] / "setup.py"
    node = next(node for node in ast.parse(source.read_text()).body
                if isinstance(node, ast.FunctionDef) and node.name == "native_ext_modules")
    namespace = {"os": os}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), "exec"), namespace)
    monkeypatch.setattr(torch.version, "cuda", None)
    with pytest.raises(RuntimeError, match="CUDA-enabled PyTorch"):
        namespace["native_ext_modules"]()


@pytest.mark.parametrize("selection", [None, "12.0", ""])
def test_architecture_selection_never_uses_hardware_discovery(monkeypatch, selection):
    source = Path(__file__).resolve().parents[1] / "setup.py"
    tree = ast.parse(source.read_text())
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                    and node.name == "configure_cuda_architectures")
    namespace = {"os": os, "DEFAULT_CUDA_ARCHITECTURES": "7.5;8.6;8.9;12.0"}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), "exec"), namespace)
    if selection is None:
        monkeypatch.delenv("TORCH_CUDA_ARCH_LIST", raising=False)
        assert namespace["configure_cuda_architectures"]() == "7.5;8.6;8.9;12.0"
    else:
        monkeypatch.setenv("TORCH_CUDA_ARCH_LIST", selection)
        if selection:
            assert namespace["configure_cuda_architectures"]() == selection
        else:
            with pytest.raises(ValueError, match="must not be empty"):
                namespace["configure_cuda_architectures"]()


@pytest.mark.parametrize("missing", [True, False])
def test_checks_each_cuda_binary_not_just_one(checker, monkeypatch, tmp_path, missing):
    wheel = tmp_path / "test.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr("tenex/_ext/te_smem.so", b"stub")
        archive.writestr("tenex/_ext/pseudotime.so", b"stub")
        archive.writestr("tenex/_ext/pseudotime_cpu.so", b"stub")
        archive.writestr("tenex/_ext/te_cpu.so", b"stub")
    visits = []
    def inspect(command, **kwargs):
        visits.append(Path(command[-1]).name)
        architectures = ("120",) if missing and visits[-1] == "pseudotime.so" else ("75", "86", "89", "120")
        return SimpleNamespace(stdout="\n".join(f"ELF file 1: kernel.sm_{value}.cubin" for value in architectures))
    monkeypatch.setattr(checker.subprocess, "run", inspect)
    if missing:
        with pytest.raises(RuntimeError, match="pseudotime.so lacks CUDA cubins"):
            checker.inspect_wheel(wheel, "7.5;8.6;8.9;12.0", "cuobjdump")
    else:
        report = checker.inspect_wheel(wheel, "7.5;8.6;8.9;12.0", "cuobjdump")
        assert len(report["extensions"]) == 2
    assert visits == ["te_smem.so", "pseudotime.so"]


def test_cpu_wheel_is_not_certified_as_cuda(checker, tmp_path):
    wheel = tmp_path / "cpu.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr("tenex/_ext/pseudotime_cpu.so", b"stub")
    with pytest.raises(RuntimeError, match="no CUDA extensions"):
        checker.inspect_wheel(wheel, "7.5", "cuobjdump")


def test_host_only_modules_are_not_inspected_for_cubins(checker, tmp_path, monkeypatch):
    """The CPU modules and the lease table of the process (device_leases) hold host code only: the check reads the
    cubins of the CUDA extensions alone."""
    wheel = tmp_path / "tnx-0.2.0-cp313-cp313-linux_x86_64.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        for name in ("device_leases", "te_cpu", "histogram_te_cpu", "te_gmem"):
            archive.writestr(f"tenex/_ext/{name}.cpython-313-x86_64-linux-gnu.so", b"stub")
    inspected = []

    def listing(arguments, **kwargs):
        inspected.append(Path(arguments[-1]).name.split(".")[0])
        return SimpleNamespace(stdout="ELF file 1: x.sm_75.cubin\nELF file 2: x.sm_120.cubin\n", returncode=0)

    monkeypatch.setattr(checker.subprocess, "run", listing)
    report = checker.inspect_wheel(wheel, "7.5;12.0", "cuobjdump")
    assert inspected == ["te_gmem"]
    assert sorted(report["extensions"]) == ["te_gmem.cpython-313-x86_64-linux-gnu.so"]

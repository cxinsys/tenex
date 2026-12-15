"""Explicit CUDA toolkit layouts must work without compiler environment flags."""
import importlib.util
from pathlib import Path
import pytest

# The build helper is not installed with the wheel.
if not (Path(__file__).resolve().parents[1] / "setup.py").is_file():
    pytest.skip("needs the source checkout", allow_module_level=True)
path = Path(__file__).resolve().parents[1] / "tenex/_cuda_toolkit.py"
spec = importlib.util.spec_from_file_location("tenex_build_toolkit_test", path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def headers(directory):
    directory.mkdir(parents=True)
    for name in ("cuda_runtime.h", "cublas_v2.h", "cusolverDn.h", "cusparse.h"):
        (directory / name).touch()


def test_conventional_toolkit(tmp_path):
    headers(tmp_path / "include")
    (tmp_path / "lib64").mkdir()
    include, libraries = module.cuda_toolkit_paths(tmp_path)
    assert str(tmp_path / "include") in include
    assert str(tmp_path / "lib64") in libraries


def test_conda_target_layout(tmp_path, monkeypatch):
    monkeypatch.setattr(module.platform, "machine", lambda: "x86_64")
    if module.os.name == "nt": pytest.skip("Linux Conda target layout")
    base = tmp_path / "targets/x86_64-linux"
    headers(base / "include")
    (base / "include/cccl").mkdir()
    (base / "lib").mkdir()
    include, libraries = module.cuda_toolkit_paths(tmp_path)
    assert str(base / "include") in include
    assert str(base / "include/cccl") in include
    assert str(base / "lib") in libraries


def test_missing_toolkit_never_selects_cpu():
    with pytest.raises(RuntimeError, match="CPU fallback is disabled"):
        module.cuda_toolkit_paths(None)


def test_incomplete_toolkit_is_not_silently_replaced(tmp_path):
    headers(tmp_path / "include")
    (tmp_path / "include/cusolverDn.h").unlink()
    with pytest.raises(RuntimeError, match="cusolverDn.h"):
        module.cuda_toolkit_paths(tmp_path)

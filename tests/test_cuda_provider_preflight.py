"""Conflicting providers must be rejected before loading another library."""
import importlib
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def loader():
    return importlib.import_module("tenex.pseudotime._ext")


def maps(loader, monkeypatch, text):
    # These fixtures simulate the Linux loader and its /proc mappings on every host.
    monkeypatch.setattr(loader, "sys", SimpleNamespace(platform="linux"))
    original = Path.read_text
    def read(path, *args, **kwargs):
        return text if str(path) == "/proc/self/maps" else original(path, *args, **kwargs)
    monkeypatch.setattr(Path, "read_text", read)


def test_conflicting_soname_is_rejected_before_any_preload(loader, monkeypatch, tmp_path):
    import torch
    monkeypatch.setattr(torch.version, "cuda", "13.2")
    for component, library in (("cuda-runtime", "libcudart.so.13"),
                               ("cublas", "libcublas.so.13"),
                               ("cusolver", "libcusolver.so.12"),
                               ("cusparse", "libcusparse.so.12")):
        path = tmp_path / "nvidia/cu13/lib" / library
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    def package(name):
        library = {"cuda-runtime": "libcudart.so.13", "cublas": "libcublas.so.13",
                   "cusolver": "libcusolver.so.12", "cusparse": "libcusparse.so.12"}[name.removeprefix("nvidia-")]
        return SimpleNamespace(files=[Path("nvidia/cu13/lib") / library],
                               locate_file=lambda entry: tmp_path / entry)
    monkeypatch.setattr(loader.importlib.metadata, "distribution", package)
    maps(loader, monkeypatch, "0-1 r-xp 0 00:00 1 /old/libcusparse.so.12\n")
    def forbidden(*args, **kwargs):
        pytest.fail("conflict checking loaded an additional CUDA provider")
    monkeypatch.setattr(loader.ctypes, "CDLL", forbidden)
    with pytest.raises(RuntimeError, match="No additional provider was loaded"):
        loader._validate_cuda_runtime_packages()


def test_preflight_accepts_selected_file_and_ignores_other_sonames(loader, monkeypatch):
    maps(loader, monkeypatch, "0-1 r-xp 0 00:00 1 /pkg/libcudart.so.13\n"
                     "1-2 r-xp 0 00:00 2 /old/libcudart.so.12\n")
    loader._reject_preloaded_cuda_conflicts({"cuda-runtime": "/pkg/libcudart.so.13"})


def test_deleted_conflicting_mapping_is_still_rejected(loader, monkeypatch):
    maps(loader, monkeypatch, "0-1 r-xp 0 00:00 1 /old/libcusparse.so.12 (deleted)\n")
    with pytest.raises(RuntimeError, match="CUDA library conflict for cusparse"):
        loader._reject_preloaded_cuda_conflicts({"cusparse": "/pkg/libcusparse.so.12"})


def test_versioned_physical_filenames_cannot_hide_a_conflicting_soname(loader, monkeypatch):
    maps(loader, monkeypatch, "0-1 r-xp 0 00:00 1 /old/libcusparse.so.12.5.8\n")
    with pytest.raises(RuntimeError, match="CUDA library conflict for cusparse"):
        loader._reject_preloaded_cuda_conflicts({"cusparse": "/pkg/libcusparse.so.12.7.10"})


def test_preflight_cannot_silently_skip_map_inspection(loader, monkeypatch):
    monkeypatch.setattr(loader, "sys", SimpleNamespace(platform="linux"))
    def unreadable(*args, **kwargs):
        raise OSError("blocked")
    monkeypatch.setattr(Path, "read_text", unreadable)
    with pytest.raises(RuntimeError, match="Cannot inspect loaded CUDA"):
        loader._reject_preloaded_cuda_conflicts({"cusparse": "/pkg/libcusparse.so.12"})


def test_dispatch_hasattr_uses_real_bindings_without_loading_cuda(loader, monkeypatch):
    selected = []
    cpu = SimpleNamespace(available=lambda value: ("cpu", value), revision=5)
    cuda = SimpleNamespace(available=lambda value: ("cuda", value))
    def load(device):
        selected.append(device)
        return {"cpu": cpu, "cuda": cuda}[device]
    monkeypatch.setattr(loader, "_load", load)
    facade = loader._Dispatch()
    assert not hasattr(facade, "missing_binding")
    assert hasattr(facade, "available")
    assert facade.revision == 5
    assert set(selected) == {"cpu"}
    assert facade.available(3) == ("cpu", 3)
    import torch
    if not torch.cuda.is_available():
        # (the dispatch of a CUDA call takes the pending GPUs of the call, which needs a visible GPU)
        pytest.skip("the CUDA dispatch needs a visible GPU")
    monkeypatch.setattr(loader, "_contains_cuda", lambda value: True)
    assert facade.available(4) == ("cuda", 4)


def test_monocle_missing_binding_keeps_actionable_error(monkeypatch):
    module = importlib.import_module("tenex.pseudotime._monocle3")
    monkeypatch.setattr(module, "ext", lambda device: SimpleNamespace())
    # (a placeholder embedding: the binding check comes before the embedding is read)
    import numpy as np
    with pytest.raises(RuntimeError, match="lacks the exact Monocle 3 binding"):
        module.monocle3(np.zeros((3, 2)), 0, clusters=[1])

"""Missing or incomplete AOT kernels must never silently invoke a compiler."""
import importlib
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize("module,cache,load", [
    ("full_smem", "_te_smem_module", "_load_module"),
    ("adaptive_smem", "_te_adaptive_smem_module", "_load_module"),
    ("gmem", "_te_gmem_module", "_load_module"),
    ("binarize_kernel", "_module", "_load_module"),
    ("full_smem_surrogate_testing", "_module", "_load_module"),
    ("adaptive_smem_surrogate_testing", "_module", "_load_module"),
    ("trace", "_trace_remap_module", "_get_trace_remap_module"),
    ("trace", "_trace_sort_module", "_get_trace_sort_module"),
    ("trace", "_trace_fused_module", "_get_trace_fused_module"),
])
def test_missing_aot_never_invokes_jit(module, cache, load, monkeypatch, hooks):
    from tenex.kernels import _loader
    prefix = "tenex.inference." if module == "trace" else "tenex.kernels."
    selected = importlib.import_module(prefix + module)
    monkeypatch.setattr(selected, cache, None)
    hooks(kernel_jit=None)
    def missing(name):
        raise ImportError(name)
    monkeypatch.setattr(_loader.importlib, "import_module", missing)
    with pytest.raises(RuntimeError, match="Automatic JIT fallback is disabled"):
        getattr(selected, load)()
    assert getattr(selected, cache) is None


def test_incomplete_aot_is_not_replaced_with_jit(monkeypatch, hooks):
    from tenex.kernels import _loader
    hooks(kernel_jit=None)
    monkeypatch.setattr(_loader.importlib, "import_module", lambda name: SimpleNamespace())
    with pytest.raises(RuntimeError, match="Incompatible TENEX AOT"):
        _loader.selected_aot("broken", ["required_symbol"])


def test_jit_is_an_explicit_initial_selection(monkeypatch, hooks):
    from tenex.kernels import _loader
    hooks(kernel_jit="1")
    def forbidden(name):
        pytest.fail("explicit JIT attempted AOT before compiling")
    monkeypatch.setattr(_loader.importlib, "import_module", forbidden)
    assert _loader.selected_aot("te_smem") is None


@pytest.mark.parametrize("mode", ["auto", "yes", "invalid"])
def test_bad_build_mode_is_not_ignored(monkeypatch, hooks, mode):
    from tenex.kernels import _loader
    hooks(kernel_jit=mode)
    with pytest.raises(ValueError, match="kernel_jit"):
        _loader.selected_aot("te_smem")

"""CPU and CUDA compilation must not share object paths or build flags."""
import ast
import os
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.source_tree


def build_class(cache):
    source = Path(__file__).resolve().parents[1] / "setup.py"
    node = next(item for item in ast.parse(source.read_text()).body
                if isinstance(item, ast.ClassDef) and item.name == "TenexBuildExtension")

    class Base:
        def build_extension(self, extension):
            self.visited.append(self.build_temp)
            if self.fail:
                raise RuntimeError("compiler failure")

    # A platform other than Linux skips the runtime-path rewrite of the linked file,
    # which tests/test_build_runtime_paths.py checks on a real shared object.
    namespace = {"BuildExtension": Base, "os": os, "threading": threading,
                 "sys": SimpleNamespace(platform="unit-test")}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), "exec"), namespace)
    builder = namespace["TenexBuildExtension"]()
    builder.build_temp = str(cache)
    builder.visited = []
    builder.fail = False
    return builder


def test_independent_cpu_cuda_object_directories(tmp_path):
    builder = build_class(tmp_path)
    for name in ("tenex._ext.pseudotime", "tenex._ext.pseudotime_cpu"):
        builder.build_extension(SimpleNamespace(name=name))
    assert builder.visited == [
        str(tmp_path / "tenex__ext_pseudotime"),
        str(tmp_path / "tenex__ext_pseudotime_cpu")]
    assert builder.build_temp == str(tmp_path)


def test_compiler_error_does_not_leak_another_extension_cache(tmp_path):
    builder = build_class(tmp_path)
    builder.fail = True
    with pytest.raises(RuntimeError, match="compiler failure"):
        builder.build_extension(SimpleNamespace(name="tenex._ext.pseudotime"))
    assert builder.build_temp == str(tmp_path)

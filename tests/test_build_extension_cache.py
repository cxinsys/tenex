"""CPU and CUDA compilation must not share object paths or build flags."""
import ast
import os
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.source_tree


def build_class():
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
    builder.build_temp = "/tmp/tenex-test-build-cache"
    builder.visited = []
    builder.fail = False
    return builder


def test_independent_cpu_cuda_object_directories():
    builder = build_class()
    for name in ("tenex._ext.pseudotime", "tenex._ext.pseudotime_cpu"):
        builder.build_extension(SimpleNamespace(name=name))
    assert builder.visited == [
        os.path.join("/tmp/tenex-test-build-cache", "tenex__ext_pseudotime"),
        os.path.join("/tmp/tenex-test-build-cache", "tenex__ext_pseudotime_cpu")]
    assert builder.build_temp == "/tmp/tenex-test-build-cache"


def test_compiler_error_does_not_leak_another_extension_cache():
    builder = build_class()
    builder.fail = True
    with pytest.raises(RuntimeError, match="compiler failure"):
        builder.build_extension(SimpleNamespace(name="tenex._ext.pseudotime"))
    assert builder.build_temp == "/tmp/tenex-test-build-cache"

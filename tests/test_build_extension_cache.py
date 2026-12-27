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


def test_apple_bridge_compiled_once_for_all_consumers(tmp_path):
    source = Path(__file__).resolve().parents[1] / "setup.py"
    node = next(item for item in ast.parse(source.read_text()).body
                if isinstance(item, ast.FunctionDef) and item.name == "compile_apple_bridge")
    bridge = "tenex/csrc/apple_device.mm"
    commands = []

    def compile_object(cmd, *, check):
        assert check
        commands.append(cmd)
        Path(cmd[cmd.index("-o") + 1]).touch()

    namespace = {"APPLE_BRIDGE": bridge, "Path": Path, "subprocess": SimpleNamespace(run=compile_object)}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), "exec"), namespace)
    build = namespace["compile_apple_bridge"]
    other = SimpleNamespace(depends=[], extra_objects=[])
    build([other], tmp_path)
    assert not commands
    consumers = [SimpleNamespace(depends=[bridge], extra_objects=["existing.o"]) for _ in range(3)]
    build([other, *consumers], tmp_path)
    assert len(commands) == 1 and bridge in commands[0]
    assert "-ffp-contract=off" in commands[0]
    assert not other.extra_objects
    for module in consumers:
        assert module.extra_objects == ["existing.o", str(tmp_path.resolve() / "apple" / "apple_device.o")]

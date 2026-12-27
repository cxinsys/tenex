"""Exercise the isolated Apple wheel cache without requiring an Apple compiler."""
import importlib.util
from pathlib import Path

import pytest

pytestmark = pytest.mark.source_tree


@pytest.fixture
def builder():
    source = Path(__file__).resolve().parents[1] / "tools/build_apple_wheel.py"
    spec = importlib.util.spec_from_file_location("apple_wheel_builder", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_apple_build_inputs(builder):
    full, te = builder.inputs(False), builder.inputs(True)
    assert set(te) - set(full) == {"tenex/_ext/_te_only.py"}
    assert "tenex/csrc/pseudotime.cpp" in full and "tenex/csrc/pseudotime.cpp" not in te
    assert "tenex/csrc/torch_bindings.h" in te
    assert te["tenex/_metal_build.py"] == full["tenex/_metal_build.py"]
    assert not builder.runtime_file("tenex/_metal_build.py")
    for name in ("tenex/csrc/apple_binary_panels.h", "tenex/csrc/apple_device.mm", "tenex/csrc/apple_device.h", "tenex/csrc/point_counts.metal",
                 "tenex/assets/Counts.mlpackage/Manifest.json",
                 "tenex/assets/Counts.mlpackage/Data/com.apple.CoreML/model.mlmodel",
                 "tenex/assets/Counts.mlpackage/Data/com.apple.CoreML/weights/empty"):
        assert te[name] == full[name]
    for suffix in ("mm", "h", "metal"):
        name = f"tenex/csrc/metal_hte.{suffix}"
        assert te[name] == full[name]
        assert not builder.runtime_file(name)
    for name in ("LICENSE", "NOTICE", "THIRD_PARTY_NOTICES", "tenex/csrc/histogram.metal", "tenex/__init__.py"):
        assert te[name] == full[name]
    assert not any(path.endswith((".so", ".pyc", ".o")) for path in full)


def test_shader_cache_matches_native_build_tag(builder, tmp_path):
    source_digest = builder.runpy.run_path(str(builder.ROOT / "tenex/_build_tag.py"))["source_digest"]
    csrc = tmp_path / "tenex/csrc"
    csrc.mkdir(parents=True)
    runtime = csrc / "histogram.metal"
    embedded = csrc / "metal_hte.metal"
    runtime.write_bytes(b"runtime")
    embedded.write_bytes(b"compiled")
    original = source_digest(csrc.parent)
    runtime.write_bytes(b"updated runtime")
    assert builder.runtime_file("tenex/csrc/histogram.metal")
    assert source_digest(csrc.parent) == original
    embedded.write_bytes(b"recompile")
    assert not builder.runtime_file("tenex/csrc/metal_hte.metal")
    assert source_digest(csrc.parent) != original


@pytest.fixture
def fake_build(builder, monkeypatch, tmp_path):
    calls = []
    marker = tmp_path / "work/build/cpu-portable/temp.mock/native.o"

    def compile_wheel(cmd, cwd, env, check):
        assert env["TENEX_CPU_ONLY"] == "1" and check
        calls.append(marker.exists())
        marker.parent.mkdir(exist_ok=True, parents=True)
        marker.write_bytes(b"object")
        (cwd / "dist").mkdir(exist_ok=True)
        (cwd / "dist/package.whl").write_bytes((cwd / "module.py").read_bytes())

    def check_wheel(path, te_only):
        assert not te_only
        if path.read_bytes() == b"broken":
            raise RuntimeError("invalid wheel")

    monkeypatch.setattr(builder.subprocess, "run", compile_wheel)
    monkeypatch.setattr(builder.runpy, "run_path", lambda path: {"inspect_wheel": check_wheel})
    sources = {"setup.py": b"build", "pyproject.toml": b"config", "module.py": b"first"}

    def build(env="toolchain", fresh=False):
        return builder.build(sources, tmp_path, False, env, fresh)

    return build, sources, calls


def test_apple_cache_invalidation(fake_build):
    build, source, calls = fake_build
    assert build().read_bytes() == b"first"
    assert build().read_bytes() == b"first"
    assert calls == [False]
    source["module.py"] = b"other"
    assert build().read_bytes() == b"other"
    assert calls[-1]  # reuse native objects when only Python changed
    source["unused.h"] = b"new"
    build()
    assert not calls[-1]
    del source["unused.h"]
    build()
    assert not calls[-1]
    build("new compiler")
    assert not calls[-1]
    build("new compiler", fresh=True)
    assert calls == [False, True, False, False, False, False]


def test_apple_rejects_corrupt_and_unverified_wheels(fake_build):
    build, source, calls = fake_build
    build().write_bytes(b"corrupt")
    assert build().read_bytes() == b"first"
    source["module.py"] = b"broken"
    with pytest.raises(RuntimeError, match="invalid wheel"):
        build()
    source["module.py"] = b"first"
    assert build().read_bytes() == b"first"
    assert calls == [False, False, True, False]


def test_repack_updates_record_and_preserves_native_bytes(builder, tmp_path):
    from wheel.wheelfile import WheelFile
    path = tmp_path / "tnx-0.2.1-py3-none-any.whl"
    edits = {"tenex/apple.py": b"new", "tenex/csrc/test.metal": b"new shader"}
    with WheelFile(str(path), "w") as archive:
        archive.writestr("tenex/_ext/te_cpu.so", b"original")
        for name in edits:
            archive.writestr(name, b"old")
    assert all(map(builder.runtime_file, edits))
    builder.repack(path, set(edits), edits)
    with WheelFile(str(path)) as archive:
        # Reading through WheelFile validates each new digest.
        for name in edits:
            assert archive.read(name) == edits[name]
        assert archive.read("tenex/_ext/te_cpu.so") == b"original"
        assert archive.namelist().count(archive.record_path) == 1
    for name in ("setup.py", "tenex/__init__.py", "tenex/_build_tag.py",
                 "tenex/_build_paths.py", "tenex/csrc/te_cpu.cpp", "tenex/csrc/fdr_select.h", "tenex/csrc/metal_hte.metal"):
        assert not builder.runtime_file(name)


def test_all_metal_sources_are_compiled_and_linked(builder, tmp_path, monkeypatch):
    import subprocess
    from tenex import _metal_build

    src = builder.ROOT / "tenex/csrc"
    commands = []

    def xcrun(command, *, check):
        assert check and command[:3] == ["xcrun", "-sdk", "macosx"]
        commands.append(command)
        out = Path(command[-1])
        if command[3] == "metal":
            out.write_bytes(b"air")
        else:
            assert command[3] == "metallib"
            assert Path(command[4]).read_bytes() == b"air"
            out.write_bytes(b"MTLB" + out.stem.encode())

    monkeypatch.setattr(subprocess, "run", xcrun)
    blob = _metal_build.compile_libraries(src, tmp_path)
    assert blob == b"MTLBmetal_hte"
    compiles = [cmd for cmd in commands if cmd[3] == "metal"]
    sources = [Path(cmd[cmd.index("-c") + 1]) for cmd in compiles]
    assert {p.stem.split("-")[0] for p in sources} == {p.stem for p in src.glob("*.metal")}
    assert len(list(tmp_path.glob("*.metallib"))) == len(compiles)
    assert not any(arg.startswith("-DB=") for cmd in compiles for arg in cmd)
    texts = [p.read_text() for p in sources]
    assert all(t.startswith("#include <metal_stdlib>") for t in texts)
    assert any("#define B 1024u" in t and "#define ROWS 0u" in t for t in texts)
    assert any("#define TENEX_NATIVE_APPLE 1" in t for t in texts)
    point = [p.read_text() for p in sources if p.stem.startswith("point_counts-")]
    for planes in (1, 2):
        for targets in (1, 4):
            assert any(f"#define B {planes}u" in t and f"#define ROWS {targets}u" in t for t in point)


def test_unregistered_metal_source_fails_the_build(tmp_path):
    from tenex import _metal_build

    (tmp_path / "unknown.metal").write_text("unexpected")
    with pytest.raises(RuntimeError, match="unknown.metal"):
        _metal_build.compile_libraries(tmp_path, tmp_path / "out")


def test_metal_cache_recompiles_changed_shaders(fake_build, monkeypatch):
    build, source, calls = fake_build
    monkeypatch.setenv("TENEX_METAL", "1")
    source["tenex/csrc/point_counts.metal"] = b"original"
    build()
    build()
    assert len(calls) == 1
    source["tenex/csrc/point_counts.metal"] = b"updated"
    build()
    assert len(calls) == 2

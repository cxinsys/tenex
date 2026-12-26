"""A Conda build may use its libraries to link, not to locate wheel runtimes."""
import importlib.util
import os
import shutil
import subprocess
from pathlib import Path

import pytest

# The build helper is not installed with the wheel.
if not (Path(__file__).resolve().parents[1] / "setup.py").is_file():
    pytest.skip("needs the source checkout", allow_module_level=True)
path = Path(__file__).resolve().parents[1] / "tenex/_build_paths.py"
spec = importlib.util.spec_from_file_location("tenex_runtime_path_test", path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_conda_absolute_runtime_paths_are_removed():
    flags = ["g++", "-shared", "-Wl,-rpath,/build/conda/lib",
             "-Wl,-rpath-link,/build/conda/lib", "-L/build/conda/lib",
             "-Wl,-rpath=/another/build/lib", "-Wl,--rpath,/third/build/lib"]
    assert module.portable_runtime_linker_flags(flags) == [
        "g++", "-shared", "-Wl,-rpath-link,/build/conda/lib", "-L/build/conda/lib"]


def test_package_paths_and_unrelated_linker_options_are_preserved():
    flags = ["-Wl,-z,now,-rpath,/build/lib:$ORIGIN/../../torch/lib,--as-needed",
             "-Wl,-rpath=$ORIGIN/../../nvidia/cu13/lib", "-Wl,-R/build/lib"]
    assert module.portable_runtime_linker_flags(flags) == [
        "-Wl,-z,now,-rpath,$ORIGIN/../../torch/lib,--as-needed",
        "-Wl,-rpath=$ORIGIN/../../nvidia/cu13/lib"]


def test_incomplete_runtime_flag_is_not_accepted():
    with pytest.raises(ValueError, match="Incomplete"):
        module.portable_runtime_linker_flags(["-Wl,-rpath"])


def _readelf_runpath(so):
    out = subprocess.run(["readelf", "-d", str(so)], capture_output=True, text=True, check=True).stdout
    return [line.split("[", 1)[1].rstrip("]") for line in out.splitlines() if "RPATH" in line or "RUNPATH" in line]


@pytest.mark.parametrize("new_tags", [False, True])
def test_absolute_directories_are_removed_from_a_linked_object(tmp_path, new_tags):
    compiler = os.environ.get("CC") or shutil.which("cc") or shutil.which("gcc")
    if compiler is None or shutil.which("readelf") is None:
        pytest.skip("no C compiler or readelf")
    source = tmp_path / "f.c"
    source.write_text("int tenex_runtime_path_test(void) { return 1; }\n")
    so = tmp_path / "libf.so"
    tags = "-Wl,--enable-new-dtags" if new_tags else "-Wl,--disable-new-dtags"
    env = dict(os.environ, PATH=os.defpath + os.pathsep + os.environ.get("PATH", ""))
    subprocess.run([compiler, "-shared", "-fPIC", tags,
                    "-Wl,-rpath,/build/conda/lib:$ORIGIN/../../torch/lib:/opt/x",
                    "-o", str(so), str(source)], check=True, env=env)
    size = so.stat().st_size
    # (a compiler of a Conda environment appends the library folder of its environment to the runpath)
    linked = _readelf_runpath(so)
    assert len(linked) == 1 and (linked[0] + ":").startswith("/build/conda/lib:$ORIGIN/../../torch/lib:/opt/x:"), linked
    assert module.remove_absolute_runtime_paths(str(so)) is True
    assert _readelf_runpath(so) == ["$ORIGIN/../../torch/lib"]
    assert so.stat().st_size == size
    assert module.remove_absolute_runtime_paths(str(so)) is False


def test_non_elf_files_are_left_unchanged(tmp_path):
    other = tmp_path / "data.bin"
    other.write_bytes(b"not an ELF object")
    assert module.remove_absolute_runtime_paths(str(other)) is False
    assert other.read_bytes() == b"not an ELF object"

"""Local Apple Silicon wheel builds with separate full and TE-only caches."""
import argparse
from hashlib import sha256
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import runpy
import shutil
import subprocess
import sys
import sysconfig
import tempfile

ROOT = Path(__file__).resolve().parents[1]
CHECKER = ROOT / "benchmarks/verify_cpu_wheel.py"
SOURCES = ("te_cpu", "gaussian_te_cpu", "histogram_te_multivariate_cpu", "network_deconvolution_cpu")


def native_files():
    headers = runpy.run_path(str(ROOT / "tenex/_build_paths.py"))["local_headers"]
    sources = [f"tenex/csrc/{name}.cpp" for name in SOURCES]
    return set(map(Path, [*sources, *headers(sources, ROOT)]))


def inputs(te_only):
    """Snapshot exactly the source files that can enter this isolated build."""
    files = {Path(name) for name in ("setup.py", "pyproject.toml", "LICENSE", "NOTICE", "THIRD_PARTY_NOTICES", "README.md")}
    if te_only:
        files.update(native_files())
        # TENEX_METAL=1 compiles this Objective-C++ bridge outside CppExtension.
        files.add(Path("tenex/csrc/metal_hte.mm"))
        files.add(Path("tenex/csrc/apple_device.mm"))
    else:
        files.add(Path("MANIFEST.in"))
    for path in (ROOT / "tenex").rglob("*"):
        name = path.relative_to(ROOT)
        if not path.is_file() or any(p.startswith(".") or p == "__pycache__" for p in name.parts):
            continue
        if name.parts[1] != "csrc":
            if "Counts.mlpackage" in name.parts or path.suffix in (".py", ".png") or path.name == "THIRD_PARTY_NOTICES":
                files.add(name)
        elif not te_only or path.suffix == ".metal" or (
                name.parts[2] == "third_party" and len(name.parts) == 5
                and ("LICENSE" in path.name or path.name.startswith(("COPYING", "NOTICE", "README")))):
            files.add(name)
    result = {name.as_posix(): (ROOT / name).read_bytes() for name in sorted(files)}
    if te_only:
        result["tenex/_ext/_te_only.py"] = b'"""Apple TE-only wheel marker."""\n'
    return result


def toolchain():
    """Include the interpreter, Apple SDK, compiler, package installs and build flags."""
    env = {k: v for k, v in os.environ.items() if k in (
        "CC", "CXX", "CFLAGS", "CXXFLAGS", "CPPFLAGS", "LDFLAGS", "ARCHFLAGS", "CPATH", "PATH",
        "MACOSX_DEPLOYMENT_TARGET", "SDKROOT", "DEVELOPER_DIR", "LIBRARY_PATH", "CPLUS_INCLUDE_PATH",
        "PYTHONPATH", "SOURCE_DATE_EPOCH", "TENEX_VERSION", "TENEX_CPU_PORTABLE", "TENEX_METAL", "LDSHARED")}
    packages = {}
    for name in ("torch", "setuptools", "wheel", "ninja", "packaging"):
        try:
            dist = metadata.distribution(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
        else:
            record = dist.read_text("RECORD") or ""
            packages[name] = [str(dist.locate_file("")), dist.version, sha256(record.encode()).hexdigest()]
    sdk = subprocess.check_output(["xcrun", "--sdk", "macosx", "--show-sdk-path"], text=True).strip()
    compiler = subprocess.check_output(["xcrun", "--find", "clang++"], text=True).strip()
    return [sys.executable, sys.version, sysconfig.get_platform(), platform.mac_ver()[0],
            compiler, Path(compiler).stat().st_mtime_ns, sdk, Path(sdk).stat().st_mtime_ns, env, packages]


def digest(data):
    return sha256(data).hexdigest()


def repack(wheel, changed, source):
    """Refresh runtime files only. WheelFile recomputes every RECORD digest."""
    from wheel.wheelfile import WheelFile

    with tempfile.TemporaryDirectory(dir=wheel.parent) as tmp:
        updated = Path(tmp) / wheel.name
        with WheelFile(str(wheel)) as old, WheelFile(str(updated), "w") as new:
            if not changed.issubset(old.namelist()):
                raise RuntimeError("Missing runtime files in cached wheel. Rebuild with --fresh.")
            for entry in old.infolist():
                name = entry.filename
                if name != old.record_path:
                    new.writestr(entry, source[name] if name in changed else old.read(entry))
        updated.replace(wheel)


def runtime_file(name):
    # Version and build helpers affect the compiled ABI or packaging.
    return (name.startswith("tenex/") and name.endswith((".py", ".metal"))
            and name not in ("tenex/__init__.py", "tenex/_build_tag.py", "tenex/_build_paths.py",
                             "tenex/_cuda_toolkit.py", "tenex/_metal_build.py", "tenex/_ext/_te_only.py",
                             "tenex/csrc/metal_hte.metal"))


def build(source, directory, te_only, environment, fresh=False):
    """Called with the build lock held. Reuse only verified, byte-identical artifacts."""
    work = directory / "work"
    manifest = directory / "verified.json"
    previous = {}
    if not fresh and manifest.is_file():
        try:
            previous = json.loads(manifest.read_text())
        except ValueError:
            pass  # Treat a damaged cache index as a miss.
        if not isinstance(previous, dict) or not isinstance(previous.get("inputs"), dict):
            previous = {}
    hashes = {name: digest(value) for name, value in source.items()}
    # A changed toolchain, build recipe or source inventory needs a clean tree.
    # This also prevents removed files lingering in setuptools' build/lib.
    config = digest(json.dumps([environment, te_only, sorted(hashes), hashes["setup.py"],
                                hashes["pyproject.toml"], digest(Path(__file__).read_bytes()),
                                digest(CHECKER.read_bytes())], sort_keys=True).encode())
    wheels = list((work / "dist").glob("*.whl"))
    if (previous.get("config") != config or len(wheels) != 1 or wheels[0].name != previous.get("name")
            or previous.get("wheel") != digest(wheels[0].read_bytes())):
        if work.exists():
            shutil.rmtree(work)
        wheels = []
    elif previous.get("inputs") == hashes:
        print("Reusing verified wheel")
        return wheels[0]

    # A failed or interrupted build must never publish or reuse partial objects.
    manifest.unlink(missing_ok=True)
    changed = {name for name in hashes if hashes[name] != previous.get("inputs", {}).get(name)}
    # A Metal build must recompile edited shaders before accepting a cache update.
    metal = os.environ.get("TENEX_METAL", "0").lower() in ("1", "true", "yes")
    shader_changed = any(name.endswith(".metal") for name in changed)
    if wheels and changed and all(map(runtime_file, changed)) and not (metal and shader_changed):
        print("Repacking runtime files without native compilation")
        wheel = wheels[0]
        repack(wheel, changed, source)
    else:
        wheel = compile_wheel(source, work, wheels)
    runpy.run_path(str(CHECKER))["inspect_wheel"](wheel, te_only=te_only)
    stamp = {"config": config, "inputs": hashes, "name": wheel.name, "wheel": digest(wheel.read_bytes())}
    pending = manifest.with_suffix(".tmp")
    pending.write_text(json.dumps(stamp))
    pending.replace(manifest)
    return wheel


def compile_wheel(source, work, wheels):
    for name, content in source.items():
        path = work / name
        if not path.is_file() or path.read_bytes() != content:
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(content)
    for wheel in wheels:
        wheel.unlink()
    # Repackage from current sources even for edits within the same second.
    # Keep the Ninja dependency graph and compiled objects in temp.*.
    for path in (work / "build").glob("*/lib.*"):
        shutil.rmtree(path)
    env = dict(os.environ, TENEX_CPU_ONLY="1")
    # The full build uses four other Ninja processes, each compiling
    # one kernel alongside the many trajectory translation units.
    env.setdefault("MAX_JOBS", str(max(1, (os.cpu_count() or 1) - 4)))
    subprocess.run([sys.executable, "setup.py", "bdist_wheel"], cwd=work, env=env, check=True)
    wheel, = (work / "dist").glob("*.whl")
    return wheel


def main(te_only=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--fresh", action="store_true", help="Discard this variant's local build cache")
    parser.add_argument("--te-only", action="store_true", default=te_only, help="Omit native trajectory code")
    args = parser.parse_args()
    te_only = args.te_only
    if sys.platform != "darwin" or platform.machine() != "arm64":
        parser.error("Use arm64 Python on Apple Silicon")
    os.environ.setdefault("TENEX_METAL", "1")
    import fcntl
    directory = ROOT / "build/apple-wheels" / ("te-only" if te_only else "full")
    out = args.out or ROOT / ("dist/apple-te" if te_only else "dist")
    if out.resolve().is_relative_to(directory.resolve()):
        parser.error("--out must be outside the build cache")
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        wheel = build(inputs(te_only), directory, te_only, toolchain(), args.fresh)
        out.mkdir(parents=True, exist_ok=True)
        dest = out / wheel.name
        with tempfile.TemporaryDirectory(dir=out) as scratch:
            copy = Path(scratch) / wheel.name
            shutil.copy2(wheel, copy)
            copy.replace(dest)
        print(dest)


if __name__ == "__main__":
    main()

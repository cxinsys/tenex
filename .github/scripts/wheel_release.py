"""Validate the version, layout, requirements and license files of each TENEX distribution."""
import argparse
import hashlib
from email.parser import BytesParser
import os
from pathlib import Path
import re
import shutil
import tarfile
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
LICENSE_FILES = ("LICENSE", "NOTICE", "THIRD_PARTY_NOTICES")


def source_version(source):
    match = re.search(r'^__version__ = "(\d+\.\d+\.\d+(?:rc[1-9][0-9]*)?)"\r?$', source, re.MULTILINE)
    if not match:
        raise ValueError("Expected X.Y.Z or X.Y.ZrcN in tenex/__init__.py")
    return match[1]


def check_ref(version, ref, requested):
    if ref.startswith("refs/tags/") and "rc" in version:
        raise ValueError("Release candidates can only be published to TestPyPI from a branch")
    if ref.startswith("refs/tags/") and ref != f"refs/tags/v{version}":
        raise ValueError(f"{ref} does not match the checked-out TENEX version {version}")
    if requested and requested != version:
        raise ValueError(f"Requested {requested}, checked out {version}")


def verify_licenses(metadata, read, prefix, license_dir, members):
    """Compare distributed notices and third-party sources with the checkout."""
    fields = BytesParser().parsebytes(metadata, headersonly=True)
    licenses = set(fields.get("License-Expression", "").split())
    if not {"Apache-2.0", "MPL-2.0"}.issubset(licenses):
        raise ValueError("Expected Apache-2.0 and MPL-2.0 in License-Expression")
    if not set(LICENSE_FILES).issubset(fields.get_all("License-File", [])):
        raise ValueError("Incomplete License-File metadata")

    def compare(member, source):
        try:
            data = read(member)
        except KeyError as exc:
            raise ValueError(f"Missing distribution file: {member}") from exc
        if data.replace(b"\r\n", b"\n") != source.read_bytes().replace(b"\r\n", b"\n"):
            raise ValueError(f"Distribution file differs from source: {member}")

    for name in LICENSE_FILES:
        compare(license_dir + name, ROOT / name)
    compare(prefix + "tenex/THIRD_PARTY_NOTICES", ROOT / "THIRD_PARTY_NOTICES")
    # Incremental builds can leave deleted headers in build/lib. Extra
    # headers also change the native source digest checked at import time.
    bundled = {name for name in members if name.startswith(
        (prefix + "tenex/csrc/third_party/", prefix + "tenex/_vendor/")
    )}
    for source in (ROOT / "tenex/csrc/third_party").rglob("*"):
        if source.is_file():
            member = prefix + source.relative_to(ROOT).as_posix()
            compare(member, source)
            bundled.discard(member)
    if bundled:
        raise ValueError(f"Unexpected third-party files in distribution: {sorted(bundled)}")


def verify_layout(metadata, members, prefix="", dist_info=""):
    """Keep local files and direct dependency references out of release archives."""
    fields = BytesParser().parsebytes(metadata, headersonly=True)
    for requirement in fields.get_all("Requires-Dist", []):
        spec, _, marker = requirement.partition(";")
        if "@" in spec or "/" in spec or "\\" in spec:
            raise ValueError(f"Nonportable dependency: {requirement}")
        name = re.match(r"[A-Za-z0-9_.-]+", spec)
        if not re.search(r"\bextra\s*==", marker) and (
            not name or name.group().lower() not in {"numpy", "scipy", "torch"}
        ):
            raise ValueError(f"Unexpected runtime dependency: {requirement}")

    if prefix:
        allowed = {"tenex", "docs", "tnx.egg-info", *LICENSE_FILES, "CHANGELOG.md", "CITATION.cff",
                   "INSTALL.md", "MANIFEST.in", "PKG-INFO", "README.md", "mkdocs.yml", "pyproject.toml",
                   "setup.cfg", "setup.py"}
    else:
        allowed = {"tenex", dist_info, "tnx.libs"}
    for member in members:
        parts = member.removeprefix(prefix).split("/")
        if (not member.startswith(prefix) or parts[0] not in allowed
                or any(part in {"", ".", "..", "__pycache__"} for part in parts)
                or "\\" in member or member.endswith((".pyc", ".tenex_cache", ".jsonl", ".log", ".whl", ".zip"))):
            raise ValueError(f"Unexpected distribution path: {member}")


def verify(path, version, variant):
    if variant == "sdist":
        base = f"tnx-{version}"
        if path.name != base + ".tar.gz":
            raise ValueError(f"Expected {base}.tar.gz, got {path.name}")
        with tarfile.open(path, "r:gz") as archive:
            metadata = archive.extractfile(f"{base}/PKG-INFO").read()
            source = archive.extractfile(f"{base}/tenex/__init__.py").read()
            members = [item.name for item in archive.getmembers() if item.isfile()]
            verify_layout(metadata, members, prefix=f"{base}/")
            verify_licenses(metadata, lambda name: archive.extractfile(name).read(), f"{base}/", f"{base}/", members)
        expected = version
    else:
        expected = version if variant == "cpu" else f"{version}+{variant}"
        if not path.name.startswith(f"tnx-{expected}-cp") or not path.name.endswith(".whl"):
            raise ValueError(f"Expected a native tnx {expected} wheel, got {path.name}")
        with ZipFile(path) as archive:
            files = [name for name in archive.namelist() if name.endswith(".dist-info/METADATA")]
            if len(files) != 1:
                raise ValueError(f"Expected one METADATA in {path.name}")
            metadata = archive.read(files[0])
            source = archive.read("tenex/__init__.py")
            members = [item.filename for item in archive.infolist() if not item.is_dir()]
            verify_layout(metadata, members, dist_info=files[0].split("/")[0])
            verify_licenses(metadata, archive.read, "", files[0].removesuffix("METADATA") + "licenses/", members)
    fields = BytesParser().parsebytes(metadata, headersonly=True)
    if fields["Name"] != "tnx" or fields["Version"] != expected or source_version(source.decode()) != version:
        raise ValueError(f"Package source, metadata and filename disagree for {path.name}")


def distribution_variant(name, version):
    """Read the CPU/CUDA destination from a versioned, platform-specific wheel name."""
    if name == f"tnx-{version}.tar.gz":
        return "sdist"
    match = re.fullmatch(
        rf"tnx-{re.escape(version)}(?:\+(pt[0-9]+cu[0-9]+))?-(cp[0-9]+)-\2-"
        r"(?:manylinux[0-9_.a-z]+|macosx_[0-9_.a-z]+|win_amd64)\.whl", name
    )
    if not match:
        raise ValueError(f"Unexpected distribution for TENEX {version}: {name}")
    return match[1] or "cpu"


def prepare_bundle(directory, version, pypi, *, cpu_only=False):
    """Check the collected run, then stage the files for each publication channel."""
    files = {}
    for path in sorted(directory.iterdir()):
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"Expected a regular distribution file: {path}")
        variant = distribution_variant(path.name, version)
        files[path] = variant
    variants = set(files.values())
    if not {"cpu", "sdist"}.issubset(variants):
        raise ValueError("Expected CPU wheels and a source archive")
    cuda = variants - {"cpu", "sdist"}
    if bool(cuda) == cpu_only:
        raise ValueError("CUDA wheels do not match the requested build scope")
    checksums = []
    for path, variant in files.items():
        verify(path, version, variant)
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        checksums.append(f"{digest.hexdigest()}  {path.name}\n")

    # A new directory prevents stale files from entering a PyPI upload.
    pypi.mkdir()
    for path, variant in files.items():
        if variant in ("cpu", "sdist"):
            shutil.copyfile(path, pypi / path.name)
    (directory / "SHA256SUMS").write_text("".join(checksums), encoding="ascii")
    print(f"Checked {len(files)} distributions for GitHub, {len(list(pypi.iterdir()))} for PyPI")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--directory", type=Path)
    group.add_argument("--bundle", type=Path, help="Collected wheel and source archives for a single version")
    parser.add_argument("--pypi-dir", type=Path, help="New directory for PyPI files from --bundle")
    parser.add_argument("--cpu-only", action="store_true", help="Check a CPU-only rehearsal")
    parser.add_argument("--cuda")
    parser.add_argument("--torch")
    parser.add_argument("--sdist", action="store_true")
    args = parser.parse_args()
    version = source_version(Path("tenex/__init__.py").read_text(encoding="utf-8"))
    check_ref(version, os.environ.get("GITHUB_REF", ""), os.environ.get("REQUESTED_VERSION", ""))
    if (ROOT / "THIRD_PARTY_NOTICES").read_bytes() != (ROOT / "tenex/THIRD_PARTY_NOTICES").read_bytes():
        raise ValueError("The two copies of THIRD_PARTY_NOTICES differ")
    if args.bundle is not None:
        if args.pypi_dir is None:
            parser.error("--bundle needs --pypi-dir")
        prepare_bundle(args.bundle, version, args.pypi_dir, cpu_only=args.cpu_only)
        return
    if args.pypi_dir or args.cpu_only:
        parser.error("--pypi-dir and --cpu-only require --bundle")
    if args.directory is None:
        print(f"TENEX {version} at {os.environ.get('GITHUB_SHA', 'local checkout')}")
        if "GITHUB_OUTPUT" in os.environ:
            with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as output:
                print(f"version={version}", file=output)
        return
    variant = "sdist" if args.sdist else "cpu"
    if args.cuda:
        abi = "".join(args.torch.split(".")[:2])
        variant = f"pt{abi}{args.cuda}"
    files = list(args.directory.glob("*.tar.gz" if args.sdist else "*.whl"))
    if len(files) != 1:
        raise ValueError(f"Expected one {variant} distribution in {args.directory}, found {len(files)}")
    verify(files[0], version, variant)
    print(f"Verified {files[0].name}")


if __name__ == "__main__":
    main()

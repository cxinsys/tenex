"""Validate TENEX release inputs and the version embedded in each distribution."""
import argparse
from email.parser import BytesParser
import os
from pathlib import Path
import re
import tarfile
from zipfile import ZipFile


def source_version(source):
    match = re.search(r'^__version__ = "(\d+\.\d+\.\d+)"\r?$', source, re.MULTILINE)
    if not match:
        raise ValueError("Expected a three-part TENEX version in tenex/__init__.py")
    return match[1]


def check_ref(version, ref, requested):
    if ref.startswith("refs/tags/") and ref != f"refs/tags/v{version}":
        raise ValueError(f"{ref} does not match the checked-out TENEX version {version}")
    if requested and requested != version:
        raise ValueError(f"Requested {requested}, checked out {version}")


def verify(path, version, variant):
    if variant == "sdist":
        base = f"tnx-{version}"
        if path.name != base + ".tar.gz":
            raise ValueError(f"Expected {base}.tar.gz, got {path.name}")
        with tarfile.open(path, "r:gz") as archive:
            metadata = archive.extractfile(f"{base}/PKG-INFO").read()
            source = archive.extractfile(f"{base}/tenex/__init__.py").read()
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
    fields = BytesParser().parsebytes(metadata, headersonly=True)
    if fields["Name"] != "tnx" or fields["Version"] != expected or source_version(source.decode()) != version:
        raise ValueError(f"Package source, metadata and filename disagree for {path.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path)
    parser.add_argument("--cuda")
    parser.add_argument("--torch")
    parser.add_argument("--sdist", action="store_true")
    args = parser.parse_args()
    version = source_version(Path("tenex/__init__.py").read_text(encoding="utf-8"))
    check_ref(version, os.environ.get("GITHUB_REF", ""), os.environ.get("REQUESTED_VERSION", ""))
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

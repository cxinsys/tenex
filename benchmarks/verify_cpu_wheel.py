"""Check the CPU wheel payload and its PyTorch ABI dependency without importing it."""
import argparse
from email.parser import BytesParser
import json
from pathlib import Path
import zipfile

from packaging.requirements import Requirement


def inspect_wheel(wheel):
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
        native = [name for name in names if name.startswith("tenex/_ext/")
                  and name.endswith((".so", ".pyd", ".dylib"))]
        modules = [Path(name).name.split(".")[0] for name in native]
        expected = ["gaussian_te_cpu", "histogram_te_cpu", "network_deconvolution_cpu", "pseudotime_cpu", "te_cpu"]
        if sorted(modules) != expected:
            raise RuntimeError(f"CPU wheel must contain only {', '.join(expected)}: {native}")
        if "tenex/_ext/cuda_architectures.json" in names:
            raise RuntimeError("CPU wheel contains a stale CUDA architecture manifest")
        metadata_files = [name for name in names if name.endswith(".dist-info/METADATA")]
        if len(metadata_files) != 1:
            raise RuntimeError("wheel must contain one package METADATA")
        metadata = BytesParser().parsebytes(archive.read(metadata_files[0]))
        dependencies = [Requirement(value) for value in metadata.get_all("Requires-Dist", [])]
        base = [item for item in dependencies if item.marker is None]
        torch = [item for item in base if item.name == "torch"]
        if len(torch) != 1 or {item.operator for item in torch[0].specifier} != {">=", "<"}:
            raise RuntimeError("CPU wheel must declare a bounded PyTorch ABI dependency")
        if any(item.name.lower().startswith("nvidia-") for item in base):
            raise RuntimeError("CPU wheel must not require NVIDIA packages")
        if any(name.startswith("tenex/_vendor/") for name in names):
            raise RuntimeError("wheel contains a vendored library; TENEX computes with its own kernels")
        return {"wheel": str(wheel), "native_modules": sorted(native),
                "torch_dependency": str(torch[0]), "version": metadata["Version"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheels", nargs="+", type=Path)
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()
    output = json.dumps([inspect_wheel(wheel) for wheel in args.wheels], indent=2) + "\n"
    if args.json_out:
        args.json_out.write_text(output)
    print(output, end="")


if __name__ == "__main__":
    main()

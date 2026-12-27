"""Check the CPU wheel payload and its PyTorch ABI dependency without importing it."""
import argparse
from email.parser import BytesParser
import json
from pathlib import Path
import zipfile

from packaging.requirements import Requirement


def inspect_wheel(wheel, *, te_only=False):
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
        native = [name for name in names if name.startswith("tenex/_ext/")
                  and name.endswith((".so", ".pyd", ".dylib"))]
        modules = [Path(name).name.split(".")[0] for name in native]
        expected = ["gaussian_te_cpu", "histogram_te_cpu", "network_deconvolution_cpu", "pseudotime_cpu", "te_cpu"]
        if ("tenex/_ext/_te_only.py" in names) != te_only:
            raise RuntimeError("Unexpected TE-only wheel marker")
        if te_only:
            expected.remove("pseudotime_cpu")
            for name in names:
                if (name.startswith("tenex/csrc/third_party/") and len(Path(name).parts) == 5
                        and ("LICENSE" in Path(name).name or Path(name).name.startswith(("COPYING", "NOTICE", "README")))):
                    continue  # Retain third-party notices.
                if name.startswith("tenex/csrc/") or name in native:
                    content = archive.read(name).lower()
                    if any(key in name.lower().encode() or key in content
                           for key in (b"openblas", b"tnx_ob03", b"gotoblas", b"pseudotime", b"slingshot")):
                        raise RuntimeError(f"Unexpected trajectory code in TE-only wheel: {name}")
        if sorted(modules) != expected:
            raise RuntimeError(f"CPU wheel must contain only {', '.join(expected)}: {native}")
        if "tenex/_ext/cuda_architectures.json" in names:
            raise RuntimeError("CPU wheel contains a stale CUDA architecture manifest")
        shaders = ("binary", "histogram", "compact", "exact_counts", "moments", "joint_states",
                   "histogram_te", "metal_hte", "point_counts")
        missing = [name for name in shaders if f"tenex/csrc/{name}.metal" not in names
                   or not archive.getinfo(f"tenex/csrc/{name}.metal").file_size]
        if missing:
            raise RuntimeError(f"CPU wheel is missing Metal shaders: {missing}")
        package = "tenex/assets/Counts.mlpackage/"
        for part in ("Manifest.json", "Data/com.apple.CoreML/model.mlmodel"):
            if package + part not in names or not archive.getinfo(package + part).file_size:
                raise RuntimeError(f"CPU wheel is missing the Core ML count model file {part}")
        if not any(name.startswith(package + "Data/com.apple.CoreML/weights/") for name in names):
            raise RuntimeError("CPU wheel is missing the Core ML weights directory")
        metadata_files = [name for name in names if name.endswith(".dist-info/METADATA")]
        if len(metadata_files) != 1:
            raise RuntimeError("wheel must contain one package METADATA")
        metadata = BytesParser().parsebytes(archive.read(metadata_files[0]))
        if te_only and not metadata["Version"].endswith("+applete"):
            raise RuntimeError("TE-only wheel requires the +applete version suffix")
        dependencies = [Requirement(value) for value in metadata.get_all("Requires-Dist", [])]
        base = [item for item in dependencies if item.marker is None]
        torch = [item for item in base if item.name == "torch"]
        if len(torch) != 1 or {item.operator for item in torch[0].specifier} != {">=", "<"}:
            raise RuntimeError("CPU wheel must declare a bounded PyTorch ABI dependency")
        if sorted(item.name.lower() for item in base) != ["numpy", "scipy", "torch"]:
            raise RuntimeError("CPU wheel must require only NumPy, SciPy and PyTorch at runtime")
        for item in dependencies:
            name = item.name.lower().replace("_", "-")
            if name.startswith(("cupy", "nvidia-", "cuda-")):
                raise RuntimeError(f"CUDA dependency in CPU wheel: {item}")
            if item.marker is not None and name in {"numpy", "scipy", "torch"}:
                raise RuntimeError(f"Extra repeats a CPU runtime dependency: {item}")
        if any(name.startswith("tenex/_vendor/") for name in names):
            raise RuntimeError("wheel contains a vendored library; TENEX computes with its own kernels")
        return {"wheel": str(wheel), "native_modules": sorted(native),
                "torch_dependency": str(torch[0]), "version": metadata["Version"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheels", nargs="+", type=Path)
    parser.add_argument("--json-out", type=Path)
    parser.add_argument("--te-only", action="store_true")
    args = parser.parse_args()
    output = json.dumps([inspect_wheel(wheel, te_only=args.te_only) for wheel in args.wheels], indent=2) + "\n"
    if args.json_out:
        args.json_out.write_text(output)
    print(output, end="")


if __name__ == "__main__":
    main()

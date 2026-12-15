"""Verify the actual cubins of every CUDA extension, not just build settings."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import zipfile


def architecture_codes(architectures):
    return {"sm_" + item.removesuffix("+PTX").replace(".", "")
            for item in architectures.replace(" ", ";").split(";") if item}


def inspect_wheel(wheel, architectures, cuobjdump):
    required = architecture_codes(architectures)
    if not required:
        raise ValueError("at least one required CUDA architecture must be specified")
    report = {"wheel": str(wheel), "required": sorted(required), "extensions": {}}
    with zipfile.ZipFile(wheel) as archive, tempfile.TemporaryDirectory(prefix="tenex-fatbins-") as temporary:
        for entry in archive.namelist():
            if not entry.startswith("tenex/_ext/") or not entry.endswith((".so", ".pyd")):
                continue
            # (host code only: the CPU modules and the lease table of the process, device_leases)
            if Path(entry).name.split(".")[0] in {"pseudotime_cpu", "te_cpu", "gaussian_te_cpu", "histogram_te_cpu",
                                               "network_deconvolution_cpu", "device_leases"}:
                continue
            path = Path(temporary) / Path(entry).name
            path.write_bytes(archive.read(entry))
            result = subprocess.run([str(cuobjdump), "--list-elf", str(path)],
                                    capture_output=True, text=True, check=True)
            actual = set(re.findall(r"\bsm_\d+\b", result.stdout))
            report["extensions"][Path(entry).name] = sorted(actual)
            missing = required - actual
            if missing:
                raise RuntimeError(f"{entry} lacks CUDA cubins for {', '.join(sorted(missing))}")
        if not report["extensions"]:
            raise RuntimeError("wheel contains no CUDA extensions")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheels", nargs="+", type=Path)
    parser.add_argument("--architectures", default="7.5;8.6;8.9;12.0")
    parser.add_argument("--cuobjdump")
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()
    binary = args.cuobjdump or shutil.which("cuobjdump")
    if not binary:
        root = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
        if root:
            binary = str(Path(root) / "bin" / ("cuobjdump.exe" if os.name == "nt" else "cuobjdump"))
    if not binary:
        parser.error("cuobjdump is required to verify the actual AOT targets")
    reports = [inspect_wheel(path, args.architectures, binary) for path in args.wheels]
    text = json.dumps(reports, indent=2) + "\n"
    if args.json_out:
        args.json_out.write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()

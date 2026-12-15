"""Build-time paths inside one explicitly selected CUDA toolkit.

This does not locate runtime numerical providers or select another toolkit.
Conda keeps headers and linker inputs below targets rather than include/lib64.
"""
import os
from pathlib import Path
import platform


def cuda_toolkit_paths(cuda_home):
    if cuda_home is None:
        raise RuntimeError("CUDA builds require an explicitly available CUDA toolkit. CPU fallback is disabled.")
    root = Path(cuda_home).resolve()
    includes = [root / "include"]
    libraries = [root / "lib64", root / "lib"]
    if os.name == "nt":
        libraries.append(root / "lib" / "x64")
    else:
        machine = platform.machine().lower()
        targets = {"x86_64": ("x86_64-linux",), "amd64": ("x86_64-linux",),
                   "aarch64": ("sbsa-linux", "aarch64-linux"),
                   "arm64": ("sbsa-linux", "aarch64-linux")}.get(machine, ())
        for target in targets:
            includes.append(root / "targets" / target / "include")
            libraries.append(root / "targets" / target / "lib")
    includes = [path for path in includes if path.is_dir()]
    includes += [path / "cccl" for path in tuple(includes) if (path / "cccl").is_dir()]
    libraries = [path for path in libraries if path.is_dir()]
    missing = [header for header in ("cuda_runtime.h", "cublas_v2.h", "cusolverDn.h", "cusparse.h")
               if not any((path / header).is_file() for path in includes)]
    if missing:
        raise RuntimeError(f"Selected CUDA toolkit {root} is missing build headers: {', '.join(missing)}. "
                           "Provide a complete toolkit through CUDA_HOME. No alternative toolkit or CPU build is selected.")
    return list(dict.fromkeys(map(str, includes))), list(dict.fromkeys(map(str, libraries)))

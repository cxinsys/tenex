"""Compile Apple GPU sources without importing TENEX or PyTorch during setup."""

from pathlib import Path
import subprocess


def layout(bins, rows, group, *, native=False):
    flags = (f"B={bins}u", f"ROWS={rows}u", f"GROUP={group}u")
    return (*flags, "TENEX_NATIVE_APPLE=1") if native else flags


# The native HTE library is embedded. Other shaders specialize their argument
# layouts at runtime. Build representative layouts for each conditional path.
VARIANTS = {
    "metal_hte": [()],
    "binary": [layout(2, 0, 32), layout(2, 1, 32, native=True), layout(2, 2, 32, native=True)],
    "compact": [layout(16, 32, 64), layout(16, 32, 64, native=True)],
    "exact_counts": [layout(1024, 0, 128), layout(4, 64, 128), layout(8, 128, 128, native=True)],
    "histogram": [layout(3, 0, 32), layout(8, 1, 128, native=True),
                  layout(4, 3, 64), layout(5, 4, 128, native=True)],
    "histogram_te": [(f"TNX_BIN={dtype}", "TNX_THREADS=128", f"TNX_LOCAL={local}")
                     for dtype in ("char", "uchar", "short", "int") for local in (0, 512, 4096)],
    "joint_states": [layout(256, 0, 128)],
    "moments": [(), layout(0, 0, 32, native=True), layout(0, 1, 128, native=True),
                layout(0, 2, 32, native=True)],
    "point_counts": [layout(planes, targets, 128, native=True)
                     for planes in (1, 2) for targets in (1, 4)],
}


def compile_libraries(src, target):
    """Link each specialization separately because variants share entry names."""
    expected = {f"{name}.metal" for name in VARIANTS}
    sources = {path.name for path in src.glob("*.metal")}
    if expected != sources:
        raise RuntimeError(f"Metal source list mismatch: {sorted(expected ^ sources)}")
    tool = ["xcrun", "-sdk", "macosx"]
    target = Path(target)
    target.mkdir(parents=True, exist_ok=True)
    for name, variants in VARIANTS.items():
        path = src / (name + ".metal")
        if not path.stat().st_size:
            raise RuntimeError(f"Empty Metal source: {path}")
        print(f"Building {path.name} ({len(variants)} variants)", flush=True)
        for i, defines in enumerate(variants):
            stem = name if name == "metal_hte" else f"{name}-{i}"
            air = target / (stem + ".air")
            library = target / (stem + ".metallib")
            flags = ["-std=macos-metal2.3"] if name == "metal_hte" else []
            source = path
            if defines:
                # A command-line -DB also rewrites Apple's template <bool B>
                # in metal_type_traits. Scope these macros to the kernel body.
                header = "#include <metal_stdlib>"
                text = path.read_text(encoding="utf-8")
                if not text.startswith(header):
                    raise RuntimeError(f"Expected Metal standard library include in {path}")
                macros = "".join("#define " + d.replace("=", " ", 1) + "\n" for d in defines)
                source = target / (stem + ".metal")
                source.write_text(header + "\n" + macros + text[len(header):], encoding="utf-8")
            subprocess.run([*tool, "metal", *flags, "-c", str(source), "-o", str(air)], check=True)
            subprocess.run([*tool, "metallib", str(air), "-o", str(library)], check=True)
            with library.open("rb") as handle:
                if handle.read(4) != b"MTLB":
                    raise RuntimeError(f"Invalid Metal library: {library}")
    return (target / "metal_hte.metallib").read_bytes()

#!/usr/bin/env python3
"""Generate a C++/CUDA constant initializer from the upstream Arm source."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True,
                        help="folder of the Arm Optimized Routines source at commit "
                             "59afb6fed4275e2fc249df49fce43ee5e75af178 (it holds math/log_data.c)")
    parser.add_argument("--out", type=Path, required=True,
                        help="folder that receives arm_log_data.inc and source_manifest.json")
    args = parser.parse_args()
    source = args.source
    original = (source / "math/log_data.c").read_text()
    definitions = "\n".join(("#define LOG_TABLE_BITS 7", "#define LOG_POLY_ORDER 6",
                              "#define LOG_POLY1_ORDER 12", "#define HAVE_FAST_FMA 0"))
    translation = definitions + "\n" + original.replace('#include "math_config.h"', '')
    processed = subprocess.run(["cpp", "-P", "-"], input=translation, text=True,
                               check=True, capture_output=True).stdout
    initializer = processed[processed.index("= {") + 2:].strip().removesuffix(";")
    expected = ["ln2hi", "ln2lo", "poly1", "poly", "tab", "tab2"]
    actual = re.findall(r"\.([a-zA-Z0-9_]+)\s*=", initializer)
    if actual != expected:
        raise RuntimeError(f"Unexpected Arm initializer layout: {actual}")
    initializer = re.sub(r"\.[a-zA-Z0-9_]+\s*=\s*", "", initializer)
    args.out.mkdir(parents=True, exist_ok=True)
    target = args.out / "arm_log_data.inc"
    payload = ("// Generated from Arm optimized-routines 59afb6f math/log_data.c.\n"
               "// Copyright (c) 2018, Arm Limited. SPDX-License-Identifier: MIT\n"
               + initializer + "\n")
    if target.exists() and target.read_text() != payload:
        raise RuntimeError(f"Refusing to replace a different generated table: {target}")
    target.write_text(payload)
    manifest = {
        "commit": "59afb6fed4275e2fc249df49fce43ee5e75af178",
        "origin": "https://github.com/ARM-software/optimized-routines",
        "file_sha256": {str(path.relative_to(source)): hashlib.sha256(path.read_bytes()).hexdigest()
                        for path in sorted(source.rglob("*")) if path.is_file()},
        "generated_table_sha256": hashlib.sha256(payload.encode()).hexdigest(),
        "configuration": {"LOG_TABLE_BITS": 7, "LOG_POLY_ORDER": 6,
                          "LOG_POLY1_ORDER": 12, "HAVE_FAST_FMA": 0},
    }
    (args.out / "source_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

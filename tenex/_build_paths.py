"""Keep build-machine library search paths out of Linux wheel runtime paths."""
import os
import re
from pathlib import PurePosixPath


def portable_runtime_linker_flags(arguments):
    """Remove absolute rpaths injected by a build Python or Conda compiler.

    Link-time -L and -rpath-link flags remain intact. Each extension supplies
    its declared package-relative runtime paths separately.
    """
    result = []
    for argument in arguments:
        if not argument.startswith("-Wl,"):
            result.append(argument)
            continue
        values = argument[4:].split(",")
        retained = []
        index = 0
        while index < len(values):
            value = values[index]
            if value in ("-rpath", "--rpath", "-R"):
                if index + 1 >= len(values):
                    raise ValueError("Incomplete runtime linker search path")
                paths = values[index + 1].split(":")
                paths = [path for path in paths if not PurePosixPath(path).is_absolute()]
                if paths:
                    retained.extend((value, ":".join(paths)))
                index += 2
                continue
            if value.startswith(("-rpath=", "--rpath=")):
                key, paths = value.split("=", 1)
                paths = [path for path in paths.split(":") if not PurePosixPath(path).is_absolute()]
                if paths:
                    retained.append(key + "=" + ":".join(paths))
            elif value.startswith("-R/"):
                pass
            else:
                retained.append(value)
            index += 1
        if retained:
            result.append("-Wl," + ",".join(retained))
    return result


def remove_absolute_runtime_paths(path):
    """Remove absolute directories from DT_RPATH/DT_RUNPATH of a built ELF64 object.

    Some compiler drivers add an absolute -rpath of their own installation prefix at
    link time, after the command-line flags. The entry is rewritten in place in the
    dynamic string table: the retained (package-relative) directories followed by NUL
    bytes, so no offset or size changes. A string that another dynamic entry, symbol
    or version record shares is left unchanged and reported with ValueError. Returns
    True when the file was changed; other file types are left untouched.
    """
    import struct

    with open(path, "rb") as handle:
        data = bytearray(handle.read())
    if data[:4] != b"\x7fELF" or data[4] != 2 or data[5] != 1:
        return False
    shoff = struct.unpack_from("<Q", data, 0x28)[0]
    shentsize, shnum = struct.unpack_from("<HH", data, 0x3A)
    sections = [struct.unpack_from("<IIQQQQIIQQ", data, shoff + i * shentsize) for i in range(shnum)]
    dynamic = [s for s in sections if s[1] == 6]
    if not dynamic:
        return False
    _, _, _, _, dyn_offset, dyn_size, dyn_link, _, _, _ = dynamic[0]
    strtab = sections[dyn_link][4]
    entries = []
    for index in range(dyn_size // 16):
        tag, value = struct.unpack_from("<qQ", data, dyn_offset + 16 * index)
        if tag == 0:
            break
        entries.append((tag, value))
    references = [value for tag, value in entries if tag in (1, 14, 15, 29)]
    for section in sections:
        kind, offset, size, link = section[1], section[4], section[5], section[6]
        if link != dyn_link:
            continue
        if kind == 11:  # dynamic symbols
            references += [struct.unpack_from("<I", data, offset + 24 * k)[0] for k in range(size // 24)]
        elif kind == 0x6FFFFFFE:  # version needs
            position = offset
            while True:
                _, count, file_name, aux, following = struct.unpack_from("<HHIII", data, position)
                references.append(file_name)
                entry = position + aux
                for _ in range(count):
                    _, _, _, name, next_aux = struct.unpack_from("<IHHII", data, entry)
                    references.append(name)
                    entry += next_aux
                if not following:
                    break
                position += following
        elif kind == 0x6FFFFFFD:  # version definitions
            position = offset
            while True:
                _, _, _, count, _, aux, following = struct.unpack_from("<HHHHIII", data, position)
                entry = position + aux
                for _ in range(count):
                    name, next_aux = struct.unpack_from("<II", data, entry)
                    references.append(name)
                    entry += next_aux
                if not following:
                    break
                position += following
    changed = False
    for tag, value in entries:
        if tag not in (15, 29):
            continue
        start = strtab + value
        end = data.index(b"\0", start)
        old = data[start:end].decode()
        kept = ":".join(p for p in old.split(":") if p and not PurePosixPath(p).is_absolute())
        if kept == old:
            continue
        shared = [r for r in references if value < r <= value + len(old)]
        if shared:
            raise ValueError(f"{path}: the runtime path string is shared; not rewritten")
        data[start:end] = kept.encode() + b"\0" * (len(old) - len(kept))
        changed = True
    if changed:
        with open(path, "wb") as handle:
            handle.write(data)
    return changed


_LOCAL_INCLUDE = re.compile(r'^[ \t]*#[ \t]*include[ \t]*"([^"]+)"', re.MULTILINE)


def local_headers(sources, root):
    """The headers of the package that ``sources`` include, directly or through other such headers (each resolved
    next to the file that includes it, else in tenex/csrc), as paths relative to ``root``: the depends of an extension,
    so that a build without ninja compiles it again when one of them changed."""
    csrc = root / "tenex" / "csrc"
    found = set()
    stack = [root / source for source in sources]
    while stack:
        path = stack.pop()
        try:
            text = path.read_text(errors="replace")
        except OSError:
            continue
        for name in _LOCAL_INCLUDE.findall(text):
            for folder in (path.parent, csrc):
                header = (folder / name).resolve()
                if header.is_file():
                    if header not in found:
                        found.add(header)
                        stack.append(header)
                    break
    return sorted(str(header.relative_to(root)).replace(os.sep, "/") for header in found
                  if root in header.parents)

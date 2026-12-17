"""Per-call disk storage for Gaussian scores and analytical FDR."""

from __future__ import annotations

import contextlib
import math
import mmap
import os
import re
import shutil
import sys
import tempfile
import weakref
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path

import numpy as np


def _bytes(value) -> int:
    # Same binary units as max_gpu_memory.
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool) and value > 0:
        return int(value)
    if isinstance(value, str):
        match = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)\s*(?:([KMGT])(?:I?B)?|B)?", value.strip().upper())
        if match:
            size = float(match[1]) * 1024 ** (None, "K", "M", "G", "T").index(match[2])
            if math.isfinite(size) and size >= 1:
                return int(size)
    raise ValueError("max_host_memory must be a positive byte count or a size such as '4GB'")


@dataclass(frozen=True)
class Workspace:
    """The scratch directory of a call with storage="mmap" and the host bytes that its blocks may take: ``limit``
    when max_host_memory is given, else None (the available host memory alone)."""
    directory: Path
    limit: int | None

    def check_disk(self, size: int) -> None:
        free = shutil.disk_usage(self.directory).free
        if free < size:
            raise OSError(f"storage='mmap' needs up to {size:,} bytes of free disk space in "
                          f"{self.directory}, only {free:,} available")

    def array(self, shape, dtype):
        size = math.prod(map(int, shape)) * np.dtype(dtype).itemsize
        if not size:
            return np.empty(shape, dtype=dtype)
        self.check_disk(size)
        # A private, unnamed file for each allocation. NumPy keeps the mapping
        # alive through views and torch.from_numpy; the array keeps the file
        # open (storage_file), so that the native passes flush their writes
        # through it (file_descriptor), and closes it with the mapping.
        f = tempfile.TemporaryFile(dir=self.directory, prefix="tenex-")
        try:
            if hasattr(os, "posix_fallocate"):
                # A sparse truncate could raise SIGBUS on a later page fault.
                os.posix_fallocate(f.fileno(), 0, size)
            else:
                # (the blocks of the file written as zeros, one I/O buffer at a time)
                zeros = bytes(min(size, 1 << 20))
                for start in range(0, size, len(zeros)):
                    f.write(zeros[:size - start])
                f.flush()
            array = np.memmap(f, mode="r+", shape=shape, dtype=dtype)
        except BaseException:
            f.close()
            raise
        array.storage_file = f
        _FILES.append((weakref.ref(array), int(array.ctypes.data), size))
        return array

    def block(self, width: int, total: int, held: int = 0) -> int:
        """Items of ``width`` bytes of one block beside ``held`` bytes: as many as the available host memory holds
        (within max_host_memory when it is given; sized by selection_room), every item when it is unknown. A
        ValueError, before the work of the step, when it does not hold one item (host_room)."""
        from tenex._memory_plan import host_room

        room = host_room()
        if room is None:
            return max(1, int(total))
        if held + width > room:
            raise ValueError(f"storage='mmap' needs {held + width:,} host bytes for one block, "
                             f"only {room:,} available" + (" within max_host_memory" if self.limit else ""))
        return max(1, min(total, (max(int(selection_room()), held + width) - held) // width))

    def write_rows(self, width: int, total: int, held: int = 0, room=None) -> int:
        """Rows of one write into a mapped file, ``width`` bytes of dirty pages each: as many as the available host
        memory (``room`` when given, else selection_room) holds beside ``held`` bytes, at least one. Each write is
        flushed before the next, so its pages are clean file cache again (the room of a check counts dirty pages as
        taken)."""
        if room is None:
            room = selection_room()
        if room is None:
            return max(1, int(total))
        return max(1, min(total, (int(room) - int(held)) // max(1, width)))

    def copy(self, target, source, rows=None):
        step = self.write_rows(target.shape[1] * target.itemsize, len(source))
        for start in range(0, len(source), step):
            part = slice(start, start + step)
            target[part if rows is None else rows[part]] = source[part]
            target.flush()

    def need(self, size: int, what: str, kernels: int = 0) -> None:
        """A ValueError, before the work, when the host memory does not hold ``size`` bytes for ``what`` (within
        max_host_memory when it is given), or ``size`` bytes beside ``kernels`` bytes of kernels that the estimator
        may still load (these are checked against the available host memory alone, as the initialization of the
        runtime is: runtime_memory). The room of the check is that of the checks of the estimator (host_room)."""
        from tenex._memory_plan import host_room

        room = host_room()
        if room is not None and size > room:
            raise ValueError(f"storage='mmap' needs {size:,} host bytes for {what}, only {room:,} available"
                             + (" within max_host_memory" if self.limit else ""))
        if kernels:
            with runtime_memory():
                available = host_room()
            if available is not None and size + kernels > available:
                raise ValueError(f"storage='mmap' needs {size:,} host bytes for {what} beside {kernels:,} bytes of "
                                 f"the kernels that the estimator may still load, only {available:,} available")

    def sort_plan(self, count: int, record: int, held: int = 0) -> tuple[int, int, int]:
        """(run, fan, window) of an external sort of ``count`` records of ``record`` bytes (mapped_fdr.h) in the
        host memory available beside ``held`` bytes and the memory that the kernel takes for the passes (KERNEL_IO
        and the page tables of the buffers, 8 bytes for each page of them): the records of one run (sorted in
        memory), the most runs of one merge and the bytes of each buffer of a merge and of each read and write. A
        merge takes sqrt(bytes / page) runs, each through a buffer of the bytes over fan + 4: its runs, the output,
        the write in the file cache until it is on disk, the read in the file cache until it is dropped, and the
        pages at the ends of a write that stay in the file cache until the next one (at most a write: the file
        cache drops the pages that a written range holds whole). A run takes the bytes less three windows (its
        write, a read and those end pages). The sizes take selection_room, never below sort_least; a ValueError
        when host_room (the room of the checks) holds less than sort_least. Unknown host memory sorts all records in
        one run."""
        from tenex._memory_plan import host_room

        room = host_room()
        if room is None:
            return max(1, int(count)), 2, max(record, PAGE)
        least = sort_least(count, record)
        if int(room) - int(held) < least:
            raise ValueError(f"storage='mmap' needs {held + least:,} host bytes to sort {count:,} records "
                             f"of the selection, only {room:,} available"
                             + (" within max_host_memory" if self.limit else ""))
        room = max(int(selection_room()), int(held) + least)
        space = (int(room) - int(held) - KERNEL_IO) * PAGE // (PAGE + 8)
        fan = max(2, math.isqrt(space // PAGE))
        window = max(record, space // (fan + 4) // record * record)
        return max(1, min(int(count), (space - 3 * window) // record)), fan, window

    def check_fdr(self, n: int, s: int, top_k: int, trim: bool, scores: int = 0, held: int = 0) -> None:
        """Before the scores: the least host memory of the selection (selection_least), beside ``held`` bytes of
        the kernels that the estimator may still load, and the free disk space of the worst case."""
        tested = s * max(0, n - 1)
        self.need(VECTOR_BYTES * n + selection_least(n, s, top_k, trim), "the selection", kernels=int(held))
        self.check_disk(scores + selection_disk(tested, top_k, trim))


def mapped_cache() -> int:
    """The file cache that the processes of the cgroup of this process map (Linux cgroup v2: file_mapped less shmem
    of its memory.stat), 0 where it cannot be read: pages in use (the code of the libraries that the process runs),
    which the kernel reclaims only to read them again."""
    try:
        path = open("/proc/self/cgroup").read().strip().split("::")[-1]
        stat = dict(line.split() for line in open(f"/sys/fs/cgroup{path}/memory.stat"))
        return max(0, int(stat.get("file_mapped", 0)) - int(stat.get("shmem", 0)))
    except (OSError, ValueError):
        return 0


def selection_room():
    """The host memory that sizes the blocks and passes of storage="mmap" (tenex._memory_plan.host_room, within
    max_host_memory) less the file cache that the processes map (mapped_cache: host_room counts clean file cache as
    room), or None when it is unknown. The checks read host_room, so that the plans never refuse where a check
    passed; the sizes never go below their least."""
    from tenex._memory_plan import host_room
    room = host_room()
    return None if room is None else max(0, int(room) - mapped_cache())


# The page size of the mapped files.
PAGE = mmap.PAGESIZE
# The memory that the kernel takes for the reads and writes of a native pass beside the page tables of its buffers:
# its slab and the other kernel memory of the cgroup, at most 248 KiB in the passes of 3,000 x 3,000 scores with rooms
# of 2 to 64 MiB on the CPU and in a CUDA process (memory.stat of a cgroup of the pass), rounded up.
KERNEL_IO = 256 << 10
# Host bytes of the vectors of the selection for each gene (FDR(use_p_values=True)): one value for each gene and each
# source row (the source indices and positions of the rows, int64, and their Python lists, _FDR_VECTOR_BYTES = 64
# bytes for each item), with s <= n sources.
VECTOR_BYTES = 128


def sort_least(count: int, record: int) -> int:
    """The least host bytes of an external sort (Workspace.sort_plan): in B bytes the runs hold B / record records,
    so that count records make count x record / B runs, and a merge takes sqrt(B / page) of them at once. B =
    sqrt(count x record x page) gives sqrt(B / page) merge ways for about B / page runs: two merge passes. At least
    four pages, the buffers of a merge of two runs. Beside B, its page tables and the memory of the kernel for the
    reads and writes (KERNEL_IO)."""
    if count <= 0:
        return 0
    least = max(4 * PAGE, math.isqrt(int(count) * int(record) * PAGE) + 1)
    return least + least * 8 // PAGE + 8 + KERNEL_IO


def trim_bytes(n: int, s: int, edges: int) -> tuple[int, bool]:
    """The host bytes of the DPI trim of ``edges`` selected edges (mapped_fdr.h trim) and whether it looks the edges
    up in a dense table: the source row and the mediator row of each gene (16 n), the bounds, cursors and flags of the
    source rows (17 s + 8), the edges of each row in TE order (an int32 target and a float32 TE: 8 for each edge), and
    the lookup, a dense s x n table of float32 (4 s n) or the edges of each row sorted by target (8 for each edge),
    whichever is smaller."""
    dense = 4 * s * n <= 8 * edges
    return 16 * n + 17 * s + 8 + 8 * edges + min(4 * s * n, 8 * edges), dense


def selection_least(n: int, s: int, top_k: int, trim: bool) -> int:
    """The least host bytes of a selection from p-values over s source rows of n genes, beside VECTOR_BYTES x n: a
    row of the count of the tested pairs (32 n: a view of its p-values and the masks), the sort of the p-values
    (8 bytes each) or of the edges at the cutoff (20 bytes each for top_k, else 12; at most every tested pair) beside
    a row of the p-values and of the TE that it reads (12 n),
    and for the DPI trim its lookup (trim_bytes), a page of its reads and one of its writes and the sort of its kept
    edges (12 bytes each), with every edge of top_k, or every tested pair, selected."""
    tested = s * max(0, n - 1)
    kept = min(top_k, tested) if top_k else tested
    least = max(32 * n, 12 * n + max(sort_least(tested, 8), sort_least(tested, 20 if top_k else 12)))
    if trim:
        least = max(least, trim_bytes(n, s, kept)[0] + 2 * PAGE, sort_least(kept, 12))
    return least


def selection_disk(count: int, top_k: int, trim: bool) -> int:
    """The scratch and network files of a selection of ``count`` candidate pairs (every tested pair for top_k, else
    those with p <= alpha), with every candidate at the cutoff: the sort of the p-values (two runs of 8 bytes each),
    the sort of the edges (two runs of 20 bytes for top_k, else 12) beside the int64 pairs and float32 TE of the GRN
    (20 bytes each), and for the DPI trim the GRN before the trim, the sort of its kept edges (two runs of 12 bytes)
    and the trimmed GRN."""
    kept = min(top_k, count) if top_k else count
    size = max(16 * count, (40 if top_k else 24) * count + 20 * kept)
    return max(size, 64 * kept) if trim else size


def file_descriptor(array) -> int:
    """The descriptor of the file of an array of Workspace.array (its whole mapping, offset 0), -1 for another
    array."""
    f = getattr(array, "storage_file", None)
    return -1 if f is None else int(f.fileno())


# The arrays of Workspace.array: a weak reference to each, the address of its mapping and its bytes.
_FILES: list = []


def _address(array) -> int:
    if isinstance(array, np.ndarray):
        return int(array.__array_interface__["data"][0])
    return int(array.data_ptr())


def file_of(array) -> tuple[int, int]:
    """(descriptor, offset): the file of Workspace.array that holds ``array`` (a NumPy array or a CPU tensor, a view
    of such a file as well) and the offset of the first byte of ``array`` in it; (-1, 0) for other memory."""
    start = _address(array)
    found = (-1, 0)
    alive = []
    for ref, base, size in _FILES:
        mapped = ref()
        if mapped is None:
            continue
        alive.append((ref, base, size))
        if base <= start < base + size:
            found = (file_descriptor(mapped), start - base)
    _FILES[:] = alive
    return found


def drop(array, start: int, stop: int) -> None:
    """The bytes ``start`` .. ``stop`` of ``array`` (in a file of Workspace.array, written back before) that the caller
    is done with: unmapped from the process and dropped from the file cache (Linux), with the 512 pages before them
    (the cache drops the folios that a range holds whole; a folio is at most 512 pages, mapped_fdr.h drop). Nothing
    for other memory."""
    fd, offset = file_of(array)
    if fd < 0 or stop <= start or not sys.platform.startswith("linux"):
        return
    import ctypes
    begin = max(-offset, start - 512 * PAGE)
    address = (_address(array) + begin) & ~(PAGE - 1)
    end = _address(array) + stop
    libc = ctypes.CDLL(None, use_errno=True)
    libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    libc.madvise(ctypes.c_void_p(address), ctypes.c_size_t(end - address), 4)      # (MADV_DONTNEED)
    os.posix_fadvise(fd, offset + begin, stop - begin, os.POSIX_FADV_DONTNEED)


current: ContextVar[Workspace | None] = ContextVar("tenex_mapped_storage", default=None)


# File systems that keep their files in host memory.
_MEMORY_FILE_SYSTEMS = ("tmpfs", "ramfs")


def memory_file_system(directory: Path) -> str | None:
    """The type of the file system of ``directory`` when it keeps its files in host memory (tmpfs or ramfs, or a
    file system on a compressed RAM disk, /dev/zram), from the mount table of the process on Linux
    (/proc/self/mountinfo: the mount with the longest mount point that holds the folder, the last one when a point
    is mounted twice); None otherwise, and where the mount table cannot be read."""
    try:
        with open("/proc/self/mountinfo", encoding="utf-8", errors="surrogateescape") as f:
            lines = f.read().splitlines()
    except OSError:
        return None
    path = str(directory)
    best, found = -1, None
    for line in lines:
        fields = line.split(" ")
        if "-" not in fields[6:] or len(fields) < 5:
            continue
        rest = fields[fields.index("-", 6) + 1:]
        if len(rest) < 2:
            continue
        # (spaces, tabs, newlines and backslashes of the mount point are octal escapes)
        point = re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1], 8)), fields[4])
        inside = path == point or path.startswith(point.rstrip("/") + "/")
        if inside and len(point) >= best:
            best, found = len(point), (rest[0], rest[1])
    if found is None:
        return None
    kind, source = found
    if kind in _MEMORY_FILE_SYSTEMS:
        return kind
    if re.fullmatch(r"/dev/zram[0-9]+", source):
        return f"{kind} (on {source})"
    return None


@contextlib.contextmanager
def storage_options(storage, storage_dir, max_host_memory):
    """A pipeline's estimator, selector and memory planners share the same workspace."""
    if storage == "inmem":
        if storage_dir is not None or max_host_memory is not None:
            raise ValueError("storage_dir and max_host_memory require storage='mmap'")
        yield current.get()
        return
    if storage != "mmap":
        raise ValueError("storage must be 'inmem' or 'mmap'")
    limit = None if max_host_memory is None else _bytes(max_host_memory)
    if storage_dir is None:
        directory = Path(tempfile.gettempdir()).resolve()
        if memory_file_system(directory):
            # (a temporary folder in memory, as tmpfs on several Linux distributions: the cache folder of TENEX)
            from tenex.utils import cache_root
            directory = (Path(cache_root()) / "storage").expanduser().resolve()
    else:
        directory = Path(storage_dir).expanduser().resolve()
    kind = memory_file_system(directory)
    if kind:
        raise ValueError(f"storage='mmap' needs a folder on disk: {directory} lies on a {kind} file system, which "
                         "keeps its files in host memory; pass storage_dir on a disk")
    workspace = Workspace(directory, limit)
    directory.mkdir(parents=True, exist_ok=True)
    token = current.set(workspace)
    try:
        yield workspace
    finally:
        current.reset(token)


@contextlib.contextmanager
def runtime_memory():
    """Check initialization against the available host memory, without the limit of max_host_memory."""
    token = current.set(None)
    try:
        yield
    finally:
        current.reset(token)


def mapped_outputs(out):
    return current.get() is not None and out is not None and isinstance(out[0], np.memmap)

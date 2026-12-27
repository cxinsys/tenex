"""CPU compute budget shared by native TENEX loops and PyTorch."""
import os
import sys

import torch


def _capacity():
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0)) or 1
    return os.cpu_count() or 1


def _performance_cores():
    if sys.platform != "darwin" or os.uname().machine != "arm64":
        return None
    import ctypes

    count = ctypes.c_int()
    size = ctypes.c_size_t(ctypes.sizeof(count))
    status = ctypes.CDLL(None).sysctlbyname(
        b"hw.perflevel0.logicalcpu", ctypes.byref(count), ctypes.byref(size), None, 0
    )
    return count.value if status == 0 and count.value > 0 else None


def set_cpu_threads(threads: int | str = "all") -> int:
    """Set the process-wide PyTorch intra-op budget before starting work.

    Use a positive count, "all" for every available logical CPU, or "auto"
    for the performance-core count on Apple Silicon (one CPU reserved elsewhere).
    Return the configured count. No thread affinity is imposed.
    """
    total = _capacity()
    if isinstance(threads, str) and threads == "all":
        threads = total
    elif isinstance(threads, str) and threads == "auto":
        threads = min(total, _performance_cores() or max(1, total - 1))
    elif type(threads) is not int or not 1 <= threads <= total:
        raise ValueError(f'CPU threads must be in [1, {total}], "all" or "auto"')
    torch.set_num_threads(threads)
    return torch.get_num_threads()


def _initialize_cpu_threads():
    # Only override the Apple Silicon performance-core default. Preserve explicit
    # OpenMP settings and non-default PyTorch budgets set before importing TENEX.
    if "OMP_NUM_THREADS" in os.environ or "MKL_NUM_THREADS" in os.environ:
        return
    performance = _performance_cores()
    if performance and performance < _capacity() and torch.get_num_threads() == performance:
        set_cpu_threads("all")

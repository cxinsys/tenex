"""Helpers of the tests that set the free memory of GPU 0 to an exact boundary (exclusive_gpu). Each case runs in a
fresh child process, so that the state that earlier tests leave in the process (the cache of PyTorch, the CUDA context
of the device with its limits) does not move the boundary. The child finds a shared GPU in two ways. These are the
compute processes that NVML lists before the case and after the call (other than the child and the test process that
waits for it), and free memory more than one page off the plan right after the ballast and right after the call
(which also covers processes that NVML does not show). The case is then skipped with a message naming it, and the
pytest option --require-exclusive-gpu (release runs) turns that skip into a failure, so that a skip cannot hide a
regression.

The child also watches its own context (Watch): free memory that moved with the child's own use of the device (its
NVML usage beyond the planned allocations: a lazily loaded kernel module, a cuBLAS workspace) or a change of the stack
size limit of its context (cuCtxGetLimit) is reported as growth of the child itself, a defect of the test, and fails
the test whatever --require-exclusive-gpu says."""
import ctypes
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

PAGE = 2 << 20
TESTS = str(Path(__file__).resolve().parent)
# whether a shared GPU fails an exclusive_gpu test instead of skipping it (the pytest option --require-exclusive-gpu,
# set by conftest.pytest_configure)
REQUIRE_EXCLUSIVE_GPU = False


# --- the child process -----------------------------------------------------------------------------------------------

def report(result):
    """The result of the case for the test process (the last line of the output), and the end of the child."""
    print(json.dumps(result))
    sys.stdout.flush()
    os._exit(0)


def check_alone(stage, device=0):
    """Report a shared GPU when NVML lists a compute process of another program on it."""
    from tenex.gaussian_te_paths import other_processes
    # (other_processes counts the processes other than this child; the test process that waits for it holds a context
    # of its earlier tests and does no work meanwhile)
    others = other_processes([device])
    if others and others.get(device, 0) > 1:
        report({"shared": f"GPU {device} is shared ({others[device] - 1} other processes {stage})"})


def check_free(expected, stage, device=0):
    """Report a shared GPU when the free memory of the device is more than one page off ``expected``; returns the free
    memory."""
    import torch
    torch.cuda.synchronize()
    now = torch.cuda.mem_get_info(device)[0]
    if abs(now - expected) > PAGE:
        report({"shared": f"GPU {device} is shared (free memory moved by {now - expected} bytes {stage})"})
    return now


class OthersWatch:
    """The compute processes of other programs on GPU ``device`` while a call runs, listed by NVML every ``period``
    seconds from a thread (other_processes without this child and the test process that waits for it), so that a
    process that starts and ends during the call is seen too. check(stage) reports a shared GPU when one was listed."""

    def __init__(self, device=0, period=0.05):
        import threading
        self.device = device
        self.period = period
        self.most = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _count(self):
        from tenex.gaussian_te_paths import other_processes
        others = other_processes([self.device], exclude=(os.getppid(),))
        return 0 if not others else int(others.get(self.device, 0))

    def _run(self):
        while not self._stop.is_set():
            self.most = max(self.most, self._count())
            self._stop.wait(self.period)

    def __enter__(self):
        self.most = self._count()
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()
        self.most = max(self.most, self._count())
        return False

    def check(self, stage):
        if self.most:
            report({"shared": f"GPU {self.device} is shared ({self.most} processes of other programs {stage})"})


# The models on which the device alone may give one page more than the page rule counts (docs/compute.md, "Alone on its
# device the process can take what the plan counts, or one page more (the RTX PRO 6000 and the RTX A5000 give the last
# page)"), by compute capability. On these models the rule is exact or conservative by one page.
LAST_PAGE_MODELS = {(8, 6), (12, 0)}


def last_page_allowance(device=0):
    """The pages by which a call may run below the need it states on this model (0 or 1): one on the models that give
    the last page (LAST_PAGE_MODELS), else none. The one helper of the tests that compare a stated need with an edge."""
    import torch
    return 1 if tuple(torch.cuda.get_device_capability(device)) in LAST_PAGE_MODELS else 0


def _nvml_used(device):
    """The device memory that NVML counts for each compute process on CUDA device ``device`` ({pid: bytes}; a process
    whose use NVML does not know is left out), or None when NVML cannot tell."""
    import torch
    try:
        nvml = ctypes.CDLL("libnvidia-ml.so.1")
    except OSError:
        return None

    class Info(ctypes.Structure):
        _fields_ = [("pid", ctypes.c_uint), ("used", ctypes.c_ulonglong), ("gpu_instance", ctypes.c_uint),
                    ("compute_instance", ctypes.c_uint)]
    try:
        if nvml.nvmlInit_v2() != 0:
            return None
    except AttributeError:
        return None
    try:
        p = torch.cuda.get_device_properties(device)
        bus = f"{p.pci_domain_id:08x}:{p.pci_bus_id:02x}:{p.pci_device_id:02x}.0".encode()
        handle = ctypes.c_void_p()
        if nvml.nvmlDeviceGetHandleByPciBusId_v2(ctypes.c_char_p(bus), ctypes.byref(handle)) != 0:
            return None
        count = ctypes.c_uint(256)
        buffer = (Info * 256)()
        if nvml.nvmlDeviceGetComputeRunningProcesses_v3(handle, ctypes.byref(count), buffer) != 0:
            return None
        unknown = ctypes.c_ulonglong(-1).value              # NVML_VALUE_NOT_AVAILABLE
        return {buffer[i].pid: buffer[i].used for i in range(count.value) if buffer[i].used != unknown}
    except (AttributeError, OSError):
        return None
    finally:
        nvml.nvmlShutdown()


def stack_limit():
    """The stack size limit of each thread in the current CUDA context (cuCtxGetLimit), or None."""
    try:
        value = ctypes.c_size_t(0)
        if ctypes.CDLL("libcuda.so.1").cuCtxGetLimit(ctypes.byref(value), 0) != 0:     # CU_LIMIT_STACK_SIZE
            return None
        return value.value
    except (OSError, AttributeError):
        return None


class Watch:
    """The free memory of GPU ``device``, the NVML use of the child itself and the stack size limit of its context at
    a mark (made at construction). check(planned, stage) compares them after the planned allocations of the child
    since the mark (``planned`` bytes, a ballast): growth of the child itself reports a defect of the test, other
    movement of the free memory a shared GPU."""

    def __init__(self, device=0):
        self.device = device
        self.free, self.own, self.stack = self._state()

    def _state(self):
        import torch
        torch.cuda.synchronize()
        free = torch.cuda.mem_get_info(self.device)[0]
        used = _nvml_used(self.device)
        return free, None if used is None else used.get(os.getpid()), stack_limit()

    def check(self, planned, stage):
        free, own, stack = self._state()
        drift = (self.free - free) - planned        # free memory taken beyond the plan (negative: more is free)
        grown = None if own is None or self.own is None else (own - self.own) - planned
        if stack != self.stack:
            report({"self_growth": f"the stack size limit of the CUDA context of the child went from {self.stack} to "
                                   f"{stack} bytes {stage} (free memory moved by {-drift} bytes)"})
        if abs(drift) <= PAGE:
            return free
        if grown is not None and abs(grown) > PAGE and abs(drift - grown) <= PAGE:
            report({"self_growth": f"the use of GPU {self.device} by the child itself grew by {grown} bytes beyond "
                                   f"its plan {stage}"})
        own_text = "" if grown is None else f"; the child's own use changed by {grown} bytes beyond its plan"
        report({"shared": f"GPU {self.device} is shared (free memory moved by {-drift} bytes {stage}{own_text})"})


def capacity_pages(cuda=None):
    """The most whole pages of 2 MiB that one driver allocation takes on the current device now (trial allocations,
    freed again). Near a full device this is less than the free memory in whole pages: the driver never gives the
    part below a page, and beside another context it keeps more, how much depending on the state of that context
    (one page beside a fresh context on the RTX PRO 6000, two beside the pytest process after the native binning
    tests)."""
    import torch
    cuda = cuda or ctypes.CDLL("libcuda.so.1")
    torch.cuda.synchronize()
    low, high = 0, torch.cuda.mem_get_info()[0] // PAGE
    while low < high:
        middle = (low + high + 1) // 2
        pointer = ctypes.c_uint64(0)
        if cuda.cuMemAlloc_v2(ctypes.byref(pointer), ctypes.c_size_t(middle * PAGE)) == 0:
            cuda.cuMemFree_v2(pointer)
            low = middle
        else:
            high = middle - 1
    return low


class DriverBallast:
    """Device memory taken through the driver (not seen by PyTorch or the native plans) so that at least `leave` bytes
    and less than a page more stay free on the current device: whole pages of 2 MiB (an allocation that is not a whole
    number of pages takes the rest of its last page too, and left less than `leave` free). ``expected`` is the free
    memory that the ballast leaves. With ``capacity`` (pages) the ballast takes pages until one allocation of
    ``capacity`` pages, and not one more, fits (capacity_pages): the memory that a call can really take then, whatever
    the driver keeps beside other contexts (the free memory is then larger by that); ``reached`` says whether it got
    there."""

    def __init__(self, leave=0, capacity=None):
        self.leave = int(leave)
        self.capacity = None if capacity is None else int(capacity)
        self.pointers = []
        self.expected = None
        self.reached = None
        self.taken = 0                  # (the bytes that the ballast allocated: the plan of Watch.check)
        self.cuda = ctypes.CDLL("libcuda.so.1")

    def _take(self, size):
        pointer = ctypes.c_uint64(0)
        if self.cuda.cuMemAlloc_v2(ctypes.byref(pointer), ctypes.c_size_t(size)) != 0:
            return False
        self.pointers.append(pointer)
        self.taken += size
        return True

    def __enter__(self):
        import torch
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        free, _ = torch.cuda.mem_get_info()
        leave = self.leave if self.capacity is None else max(self.leave, (self.capacity + 8) * PAGE)
        left = max(0, free - leave) // PAGE * PAGE
        taken = 0
        piece = 1 << 28
        while left > 0:
            size = min(piece, left)
            if not self._take(size):
                if piece > (1 << 21):
                    piece //= 2
                    continue
                break
            left -= size
            taken += size
        if self.capacity is not None:
            # (one page at a time: the pages that the driver keeps do not follow the free memory)
            while True:
                pages = capacity_pages(self.cuda)
                if pages <= self.capacity or not self._take(PAGE):
                    break
            self.reached = capacity_pages(self.cuda) == self.capacity
        torch.cuda.synchronize()
        self.expected = torch.cuda.mem_get_info()[0]
        return self

    def __exit__(self, *exc):
        import torch
        torch.cuda.synchronize()
        for pointer in self.pointers:
            self.cuda.cuMemFree_v2(pointer)
        self.pointers = []
        self.taken = 0
        return False


# --- the test process ------------------------------------------------------------------------------------------------

# The developer and test switches of the test process (tenex._hooks, such as the check_frozen_blocks of conftest.py and
# the hooks a test set) for a child, as the child inherited the TENEX_* variables before: applied when the child first
# imports tenex._hooks, so that the child imports nothing before its own code does (some cases set the CUDA loading
# mode or count the images that a first import loads).
_HOOKS_PREAMBLE = r'''
import importlib.abc as _hooks_abc, importlib.machinery as _hooks_machinery, json as _hooks_json, sys as _hooks_sys
class _ApplyHooks(_hooks_abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name != "tenex._hooks":
            return None
        _hooks_sys.meta_path.remove(self)
        spec = _hooks_machinery.PathFinder.find_spec(name, path)
        run = spec.loader.exec_module
        def exec_module(module):
            run(module)
            module.apply(_hooks_json.loads(%r))
        spec.loader.exec_module = exec_module
        return spec
_hooks_sys.meta_path.insert(0, _ApplyHooks())
del _ApplyHooks
'''


def child_code(code, hooks=None):
    """``code`` preceded by the preamble that gives the child the hooks of this process (_HOOKS_PREAMBLE), with
    ``hooks`` (a mapping, None unsets one) on top."""
    from tenex import _hooks
    values = dict(_hooks.snapshot())
    values.update(hooks or {})
    return _HOOKS_PREAMBLE % json.dumps(values) + code


def run_child(code, *arguments, timeout=600):
    """Run ``code`` in a fresh Python process with these arguments (the helpers of this module importable) and return
    its result; a shared GPU skips the test, or fails it under --require-exclusive-gpu, and growth of the child
    itself fails it. The child gets the hooks of this process (child_code)."""
    path = os.pathsep.join(item for item in (TESTS, os.environ.get("PYTHONPATH")) if item)
    out = subprocess.run([sys.executable, "-c", child_code(code), *arguments], capture_output=True, text=True,
                         env={**os.environ, "PYTHONPATH": path}, timeout=timeout)
    assert out.returncode == 0, out.stderr[-3000:]
    result = json.loads(out.stdout.strip().splitlines()[-1])
    if "self_growth" in result:
        pytest.fail(f"{result['self_growth']}: the context of the child grew during the case, a defect of the test "
                    "(not a shared GPU)")
    if "shared" in result:
        message = f"{result['shared']}: this exact-boundary test needs the GPU alone (exclusive_gpu)"
        if REQUIRE_EXCLUSIVE_GPU:
            pytest.fail(message + "; --require-exclusive-gpu makes this a failure")
        pytest.skip(message)
    return result

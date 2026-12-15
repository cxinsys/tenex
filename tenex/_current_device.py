"""The current CUDA device of the calling thread across a call of TENEX.

A thread that has used CUDA has a current CUDA context (cuCtxGetCurrent of the driver, none in a thread that has not
used CUDA), and PyTorch records a current device for it (torch.cuda.current_device()). The record can name a device
without a context while the context of another device is current: torch.cuda.device on exit records the device it
returns to without making a context there. Work on another device changes both. An entry of TENEX that works on CUDA
devices saves both when it starts and gives them back when it ends, also after an error. First the record of PyTorch
is given back in the way of torch.cuda.device on exit (a device without a context is recorded and gets none), then the
saved context is made current again (none when none was current). The call therefore makes no context on a device
that it does not use, and later work of the caller through PyTorch, the CUDA runtime or the driver runs on the device
where it ran before. A thread without a context gets none back: cudaGetDevice of the CUDA runtime then still names the
last device of the call until the next work of the runtime, which runs on the device of a thread without a context
(device 0) as before.

One state cannot be given back. PyTorch records a device without a context while the context of another device is
current, and the call makes a context on the recorded device. PyTorch then names the recorded device and its context
is current, as after an operation of PyTorch on that device.

A restore that fails does not fail a call that succeeded (it issues a RuntimeWarning). Whether a call uses CUDA is
decided from its arguments, so a call on the CPU reads no CUDA state.
"""
import contextlib
import ctypes
import functools

import torch

from tenex._warnings import warn
from tenex._host_arithmetic import default_host_arithmetic


def runtime_device():
    """The current device of the CUDA runtime for the calling thread (cudaGetDevice), or None when the native
    extension that reads it cannot be loaded (PyTorch's record is then used). Its load takes the pending GPUs of the
    call (tenex._device_calls): a request that fails there raises its DeviceLeaseError."""
    from tenex._device_calls import DeviceLeaseError
    try:
        from tenex.kernels._loader import load_compiled
        return int(load_compiled("native_pipeline").runtime_device())
    except DeviceLeaseError:
        raise
    except Exception:
        return None


_DRIVER = []


def _driver():
    """The CUDA driver library (cuCtxGetCurrent, cuCtxSetCurrent, cuCtxGetDevice), or None when it cannot be loaded."""
    if not _DRIVER:
        library = None
        for name in ("libcuda.so.1", "libcuda.so", "nvcuda.dll"):
            try:
                library = ctypes.CDLL(name)
                break
            except OSError:
                continue
        if library is not None:
            library.cuCtxGetCurrent.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
            library.cuCtxSetCurrent.argtypes = [ctypes.c_void_p]
            library.cuCtxGetDevice.argtypes = [ctypes.POINTER(ctypes.c_int)]
        _DRIVER.append(library)
    return _DRIVER[0]


def _current_context(driver):
    """The current CUDA context of the calling thread (an address), or None when none is current (also before the
    driver is initialized). Another error of the driver raises RuntimeError."""
    context = ctypes.c_void_p()
    code = driver.cuCtxGetCurrent(ctypes.byref(context))
    if code == 3:                   # CUDA_ERROR_NOT_INITIALIZED: no context in a process without CUDA work
        return None
    if code != 0:
        raise RuntimeError(f"cuCtxGetCurrent returned CUDA error {code}")
    return context.value


def _context_device(driver):
    """The device of the current context of the calling thread, or None."""
    index = ctypes.c_int(-1)
    if driver.cuCtxGetDevice(ctypes.byref(index)) != 0:
        return None
    return index.value


def _has_context(index: int) -> bool:
    has_primary_context = getattr(torch._C, "_cuda_hasPrimaryContext", None)
    return bool(has_primary_context(index)) if has_primary_context is not None else False


def _restore(recorded: int, context, driver) -> None:
    """Give PyTorch its record ``recorded`` back and make ``context`` (None: no context) current again, without
    making a context on any device."""
    exchange = getattr(torch.cuda, "_maybe_exchange_device", None)
    if driver is not None:
        now = _current_context(driver)
        if now is not None:
            device = _context_device(driver)
            if device is not None and _has_context(device):
                # a record that the call left on a device without a context is dropped (the device of the current
                # context has one, so this makes none)
                torch.cuda.set_device(device)
    if exchange is not None:
        exchange(recorded)          # a device without a context is recorded and gets none, as torch.cuda.device does
    if driver is not None:
        code = driver.cuCtxSetCurrent(context)
        if code != 0 and not (code == 3 and context is None):     # 3: the driver was never initialized
            raise RuntimeError(f"cuCtxSetCurrent returned CUDA error {code}")
    if torch.cuda.current_device() != recorded and exchange is not None:
        # the call made a context on the recorded device while the context of another device was current: PyTorch
        # cannot record a device with a context and keep another one current, so its record is given back
        exchange(recorded)


@contextlib.contextmanager
def kept_current_device(active=None):
    """Give the calling thread its current CUDA context and the current device of PyTorch back when the block ends,
    also after an error. ``active``: whether the block uses CUDA (None: when PyTorch has initialized CUDA). An
    inactive block (a call on the CPU) reads no CUDA state."""
    if active is None:
        active = torch.cuda.is_initialized()
    saved = None
    if active and torch.cuda.is_available():
        with contextlib.suppress(Exception):               # no state to give back: the call raises its own error
            driver, context, unread = _driver(), None, None
            try:
                if driver is None:
                    raise RuntimeError("the CUDA driver library cannot be loaded")
                context = _current_context(driver)
            except Exception as error:                  # PyTorch's record alone is given back, with the warning
                # (its text, not the error: the traceback of the error holds this frame, and the error kept here
                # would make a cycle that outlives the call until the cyclic collector runs)
                driver, unread = None, f"{type(error).__name__}: {error}"
            saved = (torch.cuda.current_device(), context, driver, unread)
    if saved is None:
        yield
        return
    recorded, context, driver, unread = saved

    def restore():
        _restore(recorded, context, driver)
        if unread is not None:
            raise RuntimeError(f"its CUDA context was not read: {unread}")
    try:
        yield
    except BaseException:
        with contextlib.suppress(Exception):           # the error of the call is the one raised
            restore()
        raise
    try:
        restore()
    except Exception as error:                           # the call succeeded: its result is returned
        warn(f"the current CUDA device of the calling thread could not be given back: {error}", RuntimeWarning)


# Keyword arguments that name the device of a call.
_DEVICE_KEYWORDS = ("device", "devices", "device_ids", "device_id")


def _names_cuda(value) -> bool:
    """Whether an argument holds CUDA data or names a CUDA device (no CUDA state is read)."""
    if isinstance(value, torch.Tensor):
        return value.is_cuda
    if isinstance(value, torch.device):
        return value.type == "cuda"
    if isinstance(value, str):
        return value.strip().lower().startswith("cuda")
    if isinstance(value, (bool, int, float, complex, bytes, type(None))):
        return False
    return hasattr(value, "__cuda_array_interface__")


def _names_index(value) -> bool:
    """Whether the value of a device keyword is a GPU index or a sequence of them."""
    if isinstance(value, (list, tuple)):
        return any(_names_index(item) or _names_cuda(item) for item in value)
    return not isinstance(value, bool) and hasattr(value, "__index__") and getattr(value, "ndim", 0) == 0


def arguments_use_cuda(name, args, kwargs) -> bool:
    """Whether a call of the kernel method ``name`` uses CUDA, from its arguments: a method of several GPUs, an
    argument that holds CUDA data or names a CUDA device, a GPU index as the device, or ``on_cuda=True``."""
    if "multi_gpu" in name or kwargs.get("on_cuda") is True:
        return True
    if any(_names_cuda(value) for value in args) or any(_names_cuda(value) for value in kwargs.values()):
        return True
    return any(_names_index(kwargs[key]) for key in _DEVICE_KEYWORDS if key in kwargs)


def keeps_current_device(active=None, host_pool=True):
    """Decorator: run the function in :func:`kept_current_device`. ``active(*args, **kwargs)`` says whether the call
    uses CUDA (None: decided from the arguments with :func:`arguments_use_cuda`). A call that does not use CUDA works
    on the host and, with ``host_pool``, gets the default floating-point state on the threads of the intra-op pool of
    PyTorch too (tenex._host_arithmetic). A call on CUDA leaves that pool alone, so that it starts no thread pool of
    the host. host_pool=False: the entry runs nothing on that pool, or sets the state of the pool itself before its
    first parallel region (the pseudotime entries), so that a call on one thread starts no pool either; a callable
    ``host_pool(*args, **kwargs)`` decides for each call (binarize: the torch backend only)."""
    def decorate(function):
        name = getattr(function, "__name__", "")

        @functools.wraps(function)
        def call(*args, **kwargs):
            uses_cuda = arguments_use_cuda(name, args, kwargs) if active is None else active(*args, **kwargs)
            pool = False
            if not uses_cuda:
                try:
                    pool = bool(host_pool(*args, **kwargs)) if callable(host_pool) else bool(host_pool)
                except Exception:           # noqa: BLE001 (the call raises its own error for its arguments)
                    pool = False
            # (and the default floating-point state of the host for the checks and arithmetic of the call)
            with kept_current_device(bool(uses_cuda)), default_host_arithmetic(pool):
                return function(*args, **kwargs)
        return call
    return decorate


def _names_cpu(value, sequence=False) -> bool:
    if sequence and isinstance(value, (list, tuple)):
        return any(_names_cpu(item) for item in value)
    if isinstance(value, torch.device):
        return value.type == "cpu"
    return isinstance(value, str) and value.strip().lower().split(":")[0] == "cpu"


def cuda_available(*args, **kwargs) -> bool:
    """A predicate of :func:`keeps_current_device` for entries that run on CUDA devices only: True unless an argument
    names the CPU, also as an item of a list of devices (a call that the entry refuses). It reads no CUDA state."""
    return not (any(_names_cpu(value) for value in args)
                or any(_names_cpu(value, key in _DEVICE_KEYWORDS) for key, value in kwargs.items()))

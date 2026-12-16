"""The public functions of tenex.pseudotime and tenex.pseudotime.steps as the caller sees them: each keeps the current
CUDA device and context of the caller, holds its GPU for the whole call (one TENEX call at a time on each GPU) and runs
again with smaller plans when a device runs out of memory (keeping_the_current_device)."""

from __future__ import annotations

import functools
import inspect

import torch

from tenex._current_device import keeps_current_device
from tenex._device_calls import call_scope
from tenex.pseudotime._arguments import device as _device_argument
from tenex.pseudotime._arguments import is_auto as _is_auto
from tenex.pseudotime._arguments import require_strided as _require_strided


def wrap_module(namespace, names):
    """Replaces each function of ``names`` in the module dict ``namespace`` by keeping_the_current_device of it."""
    for name in names:
        function = namespace.get(name)
        if inspect.isfunction(function):
            namespace[name] = keeping_the_current_device(namespace["__name__"], name, function)


def _on_gpu(value) -> bool:
    """An argument that lies on a GPU: a CUDA tensor, or an array of another library that exposes
    CUDA memory (CuPy)."""
    if isinstance(value, torch.Tensor):
        return value.is_cuda
    return hasattr(value, "__cuda_array_interface__")


def _device_of_call(signature, args, kwargs):
    """The ``device`` argument of a call, the default of the function where it is not given (None for a function
    without one)."""
    try:
        bound = signature.bind(*args, **kwargs)
    except TypeError:
        return kwargs.get("device")                           # the function refuses the arguments itself
    bound.apply_defaults()
    return bound.arguments.get("device")


def _uses_cuda(signature, *args, **kwargs) -> bool:
    """Whether a call of a pseudotime function works on a CUDA device, by the device rule of every pseudotime function
    (tenex.pseudotime._arguments.input_device): a ``device`` that names one, an argument on a GPU (device=None or
    "auto" then selects that GPU), or device="auto" when CUDA is available. Reads no CUDA state for a call on the CPU,
    except torch.cuda.is_available() for device="auto" with inputs on the CPU (the function itself calls it); that
    query initializes the driver, after which a forked child cannot use CUDA."""
    device = _device_of_call(signature, args, kwargs)
    if device is not None and not _is_auto(device):
        try:
            on_cuda = _device_argument(device, available=False).type == "cuda"   # parses the value only
        except (TypeError, ValueError):
            return False                                      # the function refuses the value itself
        return on_cuda and torch.cuda.is_available()          # a CUDA request without CUDA: the function says so
    if any(_on_gpu(value) for value in (*args, *kwargs.values())):
        return True
    return device is not None and torch.cuda.is_available()   # "auto" with inputs on the CPU


# The arguments that take a sparse graph (read as a CSR matrix whatever its layout), and the sparse counts of the
# Monocle 3 pathway (cells x genes in any sparse layout).
_GRAPH_ARGUMENTS = {"transitions_sym": ("conn",), "diffusion_map": ("transitions",),
                    "connected_components": ("conn",), "dpt_from_diffmap": ("conn",),
                    "estimate_size_factors": ("counts",), "preprocess_cds": ("counts",), "monocle3": ("counts",)}


def _dense_arguments(name, signature, *args, **kwargs) -> bool:
    """Refuses (``ValueError``) a torch tensor of a sparse or another non-strided layout given as an
    argument of the pseudotime function ``name``, except its sparse graph, before any work. Then
    whether the call uses CUDA (:func:`_uses_cuda`)."""
    try:
        bound = signature.bind(*args, **kwargs)
    except TypeError:
        bound = None                                          # the function refuses the arguments itself
    if bound is not None:
        for parameter, value in bound.arguments.items():
            kind = signature.parameters[parameter].kind
            if kind == inspect.Parameter.VAR_KEYWORD:
                items = value.items()
            elif kind == inspect.Parameter.VAR_POSITIONAL:
                items = ((parameter, item) for item in value)
            else:
                items = ((parameter, value),)
            for argument, item in items:
                if argument not in _GRAPH_ARGUMENTS.get(name, ()):
                    _require_strided(item, argument)
    return _uses_cuda(signature, *args, **kwargs)


def _call_gpus(signature, *args, **kwargs) -> list:
    """Every GPU of a call that works on CUDA, taken in one request: the one that its ``device`` names and those of its
    arguments on a GPU, else the current device of PyTorch (device="auto" with inputs on the CPU)."""
    gpus = set()
    device = _device_of_call(signature, args, kwargs)
    if device is not None and not _is_auto(device):
        parsed = _device_argument(device, available=False)
        if parsed.type == "cuda":
            gpus.add(torch.cuda.current_device() if parsed.index is None else int(parsed.index))
    for value in (*args, *kwargs.values()):
        if isinstance(value, torch.Tensor):
            if value.is_cuda:               # (also a sparse tensor, whose __cuda_array_interface__ raises)
                gpus.add(int(value.device.index))
            continue
        gpu = getattr(getattr(value, "device", None), "id", None)       # CuPy
        if isinstance(gpu, int) and hasattr(value, "__cuda_array_interface__"):
            gpus.add(gpu)
    return sorted(gpus) if gpus else [torch.cuda.current_device()]


def _holding_the_gpu(function, active, signature):
    """``function`` run while the call holds its GPU (one TENEX call at a time on each GPU, tenex._device_calls) from
    its first native work on CUDA or memory plan to its end, after its argument checks, so a refused call does not
    wait. A call on the CPU holds nothing."""
    @functools.wraps(function)
    def call(*args, **kwargs):
        try:
            gpus = _call_gpus(signature, *args, **kwargs) if active(*args, **kwargs) else []
        except (TypeError, ValueError):
            gpus = []                                         # the function refuses the arguments itself
        with call_scope(pending=gpus):
            return function(*args, **kwargs)
    return call


def keeping_the_current_device(module, name, function):
    """``function`` run so that the caller gets its current CUDA context and the current device of PyTorch
    (torch.cuda.current_device()) back, and no CUDA context is made on a device that the call does not use. A call on
    CUDA holds its GPU for the whole call (_holding_the_gpu), and runs again with smaller plans within it when a device
    runs out of memory (tenex._memory_plan.retries_out_of_memory). The wrapper is the attribute ``name`` of the module
    ``module`` (tenex.pseudotime or tenex.pseudotime.steps) and carries that module and name, so it pickles."""
    from tenex._memory_plan import retries_out_of_memory
    signature = inspect.signature(function)
    active = functools.partial(_dense_arguments, name, signature)
    # (the compiled host paths set the state of the threads of the pool before their first parallel region:
    # WorkerArithmeticScope; a call on one thread starts no pool)
    wrapped = keeps_current_device(active, host_pool=False)(_holding_the_gpu(retries_out_of_memory(function), active,
                                                                             signature))
    wrapped.__module__ = module
    wrapped.__qualname__ = name
    return wrapped

"""Checks and conversions of the arguments of the pseudotime functions.

One rule for every function: an argument of a wrong type raises ``TypeError``, a value outside
the documented range raises ``ValueError``, and a failure of the computation raises
``RuntimeError``. The checks run before any computation. Array arguments are dense: a torch
tensor of a sparse or another non-strided layout raises ``ValueError`` (the sparse graphs of
transitions_sym, diffusion_map, connected_components and dpt_from_diffmap are the exception).
"""

from __future__ import annotations

import math
import operator

import numpy as np
import torch

# The integer settings of the native functions are signed 64-bit integers.
LARGEST_INTEGER = 2**63 - 1


class CellIndexError(ValueError, IndexError):
    """A cell index (``root``) outside the cells: a ``ValueError``, and an ``IndexError`` as the
    error of an index outside a sequence."""


def integer(value, name: str, minimum: int | None = None, maximum: int | None = None) -> int:
    """An integer argument (Python or NumPy integer, or a one-element integer tensor).

    Booleans, floating values and other types raise ``TypeError``. A value outside
    [minimum, maximum] raises ``ValueError``.
    """
    if isinstance(value, (bool, np.bool_)) or (
            isinstance(value, torch.Tensor) and value.dtype == torch.bool):
        raise TypeError(f"{name} must be an integer, got a boolean")
    try:
        result = int(operator.index(value))
    except TypeError as error:
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}") from error
    if minimum is not None and result < minimum:
        raise ValueError(f"{name} must be at least {minimum}, got {shown_integer(result)}")
    if maximum is not None and result > maximum:
        raise ValueError(f"{name} must be at most {maximum}, got {shown_integer(result)}")
    return result


def shown_integer(value: int) -> str:
    """An integer for a message: its digits, or "an integer of more than 30 digits" (or "a negative
    integer ...") beyond them (Python refuses to print more than 4300 digits)."""
    if -10 ** 30 < value < 10 ** 30:
        return str(value)
    return f"{'a negative' if value < 0 else 'an'} integer of more than 30 digits"


def real(value, name: str, minimum: float | None = None, maximum: float | None = None, *,
         exclusive_minimum: bool = False) -> float:
    """A finite real number (Python or NumPy integer or floating value) as a float.

    Booleans, strings, complex numbers, ``None``, sequences and other types raise
    ``TypeError``. NaN, an infinite value and a value outside [minimum, maximum] (above
    minimum with ``exclusive_minimum``) raise ``ValueError``.
    """
    if isinstance(value, (bool, np.bool_)) or not isinstance(
            value, (int, float, np.integer, np.floating)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    try:
        result = float(value)
    except OverflowError as error:
        raise ValueError(f"{name} must be finite, got an integer beyond the binary64 range") from error
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {result}")
    if minimum is not None and (result <= minimum if exclusive_minimum else result < minimum):
        relation = "above" if exclusive_minimum else "at least"
        raise ValueError(f"{name} must be {relation} {minimum}, got {result}")
    if maximum is not None and result > maximum:
        raise ValueError(f"{name} must be at most {maximum}, got {result}")
    return result


def flag(value, name: str) -> bool:
    """A boolean flag: ``bool`` or ``numpy.bool_``. Another type (1, 1.0, a string, None)
    raises ``TypeError``."""
    if not isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a boolean, got {type(value).__name__}")
    return bool(value)


def choice(value, name: str, options) -> str:
    """A string option among ``options``. Another type raises ``TypeError`` and another string
    ``ValueError``."""
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string, got {type(value).__name__}")
    if value in options:
        return value
    raise ValueError(f"{name} must be one of " + ", ".join(repr(option) for option in options)
                     + f", got {value!r}")


def device(value, name: str = "device", *, available: bool = True) -> torch.device:
    """A CPU or CUDA device from a string, a ``torch.device`` or an integer CUDA index.

    Another type (a boolean, a float, a sequence) raises ``TypeError``. A string that names no
    device and a device of another type raise ``ValueError``, and so do, with ``available``, a
    CUDA device when CUDA is not available and a CUDA index that is not below the number of
    visible GPUs. The device is checked before any computation. A CUDA device without an index
    stays without one.
    """
    from tenex.native import _given_cuda_index
    from tenex.native import _host_gpu_indices
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a string, a torch.device or a CUDA index, got a boolean")
    # the CUDA index as given: torch.device keeps it in 8 bits ('cuda:256' would read as cuda:0)
    given = int(value) if isinstance(value, (int, np.integer)) else _given_cuda_index(value)
    # (254 is the largest index it keeps: 255 reads as no index)
    if given is not None and not 0 <= given < 255:
        raise ValueError(f"{name}={value!r} names no GPU of this host ({_host_gpu_indices()})")
    if isinstance(value, (int, np.integer)):
        resolved = torch.device("cuda", given)
    elif isinstance(value, torch.device):
        resolved = value
        if resolved.type == "cuda" and resolved.index is not None and resolved.index < 0:
            raise ValueError(f"{name}={value!r} names no GPU of this host ({_host_gpu_indices()})")
    elif isinstance(value, str):
        try:
            resolved = torch.device(value)
        except (RuntimeError, ValueError) as error:
            raise ValueError(f"{name} {value!r} names no device") from error
    else:
        raise TypeError(f"{name} must be a string, a torch.device or a CUDA index, got "
                        f"{type(value).__name__}")
    if resolved.type not in ("cpu", "cuda"):
        raise ValueError(f"{name} must be a CPU or CUDA device, got {resolved}")
    if available and resolved.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError(f"{name} {resolved} was requested but CUDA is not available")
        count = torch.cuda.device_count()
        if resolved.index is not None and not resolved.index < count:
            raise ValueError(f"{name} {resolved} does not exist: {count} CUDA "
                             f"device{'s are' if count != 1 else ' is'} visible")
    return resolved


def is_auto(value) -> bool:
    """Whether a device argument is ``"auto"`` (any case, surrounding spaces ignored)."""
    return isinstance(value, str) and value.strip().lower() == "auto"


def default_device(value, name: str = "device") -> torch.device:
    """:func:`device`, with ``None`` or ``"auto"`` selecting CUDA when it is available and the CPU
    otherwise."""
    if value is None or is_auto(value):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return device(value, name)


def gpu_of(value) -> torch.device | None:
    """The GPU of an argument that lies on a GPU: a CUDA tensor, or an object that exposes
    ``__cuda_array_interface__`` (a CuPy array), whose GPU is read from its memory without a copy.
    ``None`` for every other argument (no CUDA state is read for those)."""
    if isinstance(value, torch.Tensor):
        return value.device if value.is_cuda else None
    if hasattr(value, "__cuda_array_interface__"):
        try:
            tensor = torch.as_tensor(value)
        except (TypeError, ValueError, RuntimeError):
            return None
        return tensor.device if tensor.is_cuda else None
    return None


def gpu_array(value, name: str):
    """An object that exposes ``__cuda_array_interface__`` (a CuPy array) and is not a tensor, as a
    torch tensor over its memory on its GPU (no copy). Every other value is returned as it is. An
    object whose interface the tensor library cannot read raises ``TypeError``."""
    if isinstance(value, (torch.Tensor, np.ndarray)) or not hasattr(value, "__cuda_array_interface__"):
        return value
    try:
        return torch.as_tensor(value)
    except (TypeError, ValueError, RuntimeError) as error:
        raise TypeError(f"{name} exposes __cuda_array_interface__, but its memory cannot be read "
                        f"as a tensor: {error}") from error


def input_device(value, requested, name: str = "data", others=()) -> torch.device:
    """The device of a call whose cell input is ``value`` and whose other array inputs (labels,
    a membership matrix) are the ``(input, name)`` pairs of ``others``: the one rule of every
    pseudotime function.

    Inputs on a GPU are torch tensors on a GPU and objects with ``__cuda_array_interface__``
    (CuPy arrays), and they must all lie on one GPU (``ValueError`` otherwise).
    ``requested=None`` selects the device of the inputs: that GPU (no copy, nothing on the
    current GPU), and the CPU when no input is on a GPU (NumPy arrays, CPU tensors, sequences).
    ``requested="auto"`` selects that GPU too, and when no input is on a GPU the current GPU when
    CUDA is available, else the CPU. Another requested device is checked by :func:`device`. A
    CUDA device without an index is the current GPU, and an input on another GPU than a
    requested CUDA device raises ``ValueError``: no input is copied from one GPU to another.
    Reads no CUDA state for inputs on the CPU with ``None`` or a CPU device.
    """
    located = []
    for item, label in ((value, name), *others):
        gpu = gpu_of(item)
        if gpu is not None:
            located.append((gpu, label))
    for gpu, label in located[1:]:
        if gpu != located[0][0]:
            raise ValueError(
                f"{located[0][1]} is on {located[0][0]} but {label} is on {gpu}. TENEX does not "
                "copy between GPUs. Move the inputs to one GPU first")
    if requested is None:
        return located[0][0] if located else torch.device("cpu")
    if is_auto(requested):
        return located[0][0] if located else default_device(None)
    resolved = device(requested)
    if located and resolved.type == "cuda":
        target = resolved if resolved.index is not None else torch.device(
            "cuda", torch.cuda.current_device())
        for gpu, label in located:
            if target != gpu:
                raise ValueError(
                    f"{label} is on {gpu} but device={target} was requested. TENEX does not copy "
                    "between GPUs. Move the input to the requested GPU first")
    return resolved


def require_cupy_device(output: str, device) -> None:
    """``output="cupy"`` with a call on the CPU raises ``ValueError`` before any computation: CuPy arrays hold GPU
    memory, and the results of a call on the CPU lie in host memory."""
    if output == "cupy" and torch.device(device).type != "cuda":
        raise ValueError(f"output='cupy' returns CuPy arrays, which lie in GPU memory, but the call runs on {device}. "
                         "Use output='torch', or a CUDA device (device='auto' or 'cuda')")


def require_strided(value, name: str) -> None:
    """A torch tensor of a sparse or another non-strided layout raises ``ValueError`` (on the CPU
    and on a GPU alike), before any work: the pseudotime functions take dense array arguments."""
    if isinstance(value, torch.Tensor) and value.layout != torch.strided:
        raise ValueError(f"{name} is a tensor of layout {value.layout}, but the pseudotime functions "
                         f"take dense (strided) tensors. Pass {name}.to_dense()")


def cell_index(value, n_cells: int, name: str = "root") -> int:
    """A cell index in [0, n_cells): ``TypeError`` for a non-integer, ``CellIndexError`` (a
    ``ValueError``) outside the cells."""
    index = integer(value, name)
    if not 0 <= index < n_cells:
        raise CellIndexError(f"{name} {index} is outside the {n_cells} cells")
    return index


def coordinates(data, device, name: str = "data") -> torch.Tensor:
    """Cell coordinates as a contiguous tensor on ``device`` (``None``: where they are, a NumPy
    array on the CPU, so that the other arguments can be checked before any device work).

    Tensors, NumPy arrays (any strides), nested sequences, objects with ``to_numpy`` (data
    frames) and objects with ``__cuda_array_interface__`` (CuPy arrays, read on their GPU) are
    accepted. float32 and float64 keep their dtype. Integer, boolean, float16, bfloat16 and
    eight-bit floating values become float64, the type that the reference (scikit-learn) computes
    them in, and an integer above 2^53 in magnitude that float64 does not hold exactly raises
    ``ValueError``. A tensor with the negative bit set gives the values it stands for. Complex
    values and values that are not numbers raise ``TypeError``. Values on the CPU are
    converted and made contiguous by NumPy on the calling thread, which starts no thread pool of
    the host.
    """
    data = gpu_array(data, name)
    if isinstance(data, torch.Tensor):
        x = data
    else:
        if not isinstance(data, np.ndarray):
            to_numpy = getattr(data, "to_numpy", None)
            data = to_numpy() if callable(to_numpy) else np.asarray(data)
        if data.dtype.kind not in "biufc":
            raise TypeError(f"{name} must hold real numbers, got an array of dtype {data.dtype}")
        x = torch.from_numpy(np.ascontiguousarray(data))
    if torch.is_complex(x):
        raise TypeError(f"{name} must hold real numbers, not complex values")
    require_real_dtype(x, name)
    if x.device.type == "cpu" and x.layout == torch.strided:
        x = host_coordinates(x, f"integer values of {name} above 2^53 in magnitude have no exact "
                                "float64 value. Pass float64 values")
    elif x.dtype not in (torch.float32, torch.float64):
        values = x.to(torch.float64)
        if not torch.is_floating_point(x) and x.dtype != torch.bool:
            large = values.abs() >= 2.0**53
            if bool(large.any()) and [int(v) for v in x[large].tolist()] != [
                    int(v) for v in values[large].tolist()]:
                raise ValueError(f"integer values of {name} above 2^53 in magnitude have no "
                                 "exact float64 value. Pass float64 values")
        x = values
    x = x.resolve_neg()  # a tensor on a GPU with the negative bit set (a lazy view): its values
    if x.ndim != 2:
        raise ValueError(f"{name} must be a two-dimensional array (cells x coordinates)")
    if x.shape[1] < 1:
        raise ValueError(f"{name} must hold at least one coordinate for each cell")
    if device is None:
        return x.contiguous()
    require_copy_room(f"the copy of {name} ({x.shape[0]} cells x {x.shape[1]} dimensions)",
                      [copy_bytes(x, device), 0 if x.is_contiguous() else int(x.numel()) * int(x.element_size())],
                      device)
    return x.to(device).contiguous()


# Floating types of eight bits, which NumPy has no type for. Their values are read through a
# table of the 256 values of the type (exact in float64).
EIGHT_BIT_FLOATS = frozenset(getattr(torch, name) for name in (
    "float8_e4m3fn", "float8_e5m2", "float8_e4m3fnuz", "float8_e5m2fnuz", "float8_e8m0fnu")
    if hasattr(torch, name))

# The real types whose values the functions convert (to float64 where they are not float32 or
# float64).
REAL_DTYPES = frozenset({
    torch.bool, torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64,
    torch.float16, torch.bfloat16, torch.float32, torch.float64}) | EIGHT_BIT_FLOATS | frozenset(
        getattr(torch, name) for name in ("uint16", "uint32", "uint64") if hasattr(torch, name))

# The types of numeric cluster labels.
LABEL_DTYPES = REAL_DTYPES - EIGHT_BIT_FLOATS


def require_real_dtype(x: torch.Tensor, name: str) -> None:
    """A tensor of a type that holds no real numbers that can be converted (a packed, a bit or a
    quantized type) raises ``TypeError``. Complex tensors are checked by the callers."""
    if not x.is_complex() and x.dtype not in REAL_DTYPES:
        raise TypeError(f"{name} has dtype {x.dtype}, which holds no real numbers that can be "
                        "converted. Pass float32 or float64 values")


def label_dtype_error(dtype) -> TypeError:
    """The error of numeric cluster labels of another type than bool, integer, float16, bfloat16,
    float32 and float64 (a complex, an eight-bit floating, a packed, a bit or a quantized type)."""
    return TypeError("numeric cluster labels must be bool, integer, float16, bfloat16, float32, "
                     f"or float64, got {dtype}")


def require_label_dtype(x: torch.Tensor) -> None:
    """Numeric cluster labels in a tensor of another type than bool, integer, float16, bfloat16,
    float32 and float64 (a complex, an eight-bit floating, a packed, a bit or a quantized type)
    raise ``TypeError`` on every device."""
    if x.dtype not in LABEL_DTYPES:
        raise label_dtype_error(x.dtype)


def host_array(x: torch.Tensor) -> np.ndarray:
    """The values of a CPU tensor as a NumPy array, read on the calling thread: a view of the
    tensor, for bfloat16 the exact float32 values and for an eight-bit floating type the exact
    float64 values. A tensor with the negative or conjugate bit set (a lazy view) is read from its
    memory and negated or conjugated by NumPy. A type without such a conversion raises
    ``TypeError``."""
    x = x.detach()
    negative, conjugate = bool(x.is_neg()), bool(x.is_conj())
    if negative or conjugate:
        x = torch.empty(0, dtype=x.dtype).set_(x.untyped_storage(), x.storage_offset(), x.size(),
                                               x.stride())
    if x.dtype == torch.bfloat16:
        bits = x.view(torch.int16).numpy().view(np.uint16)
        values = (bits.astype(np.uint32) << 16).view(np.float32)
    elif x.dtype in EIGHT_BIT_FLOATS:
        table = torch.arange(256, dtype=torch.uint8).view(x.dtype).to(torch.float64).numpy()
        values = table[x.view(torch.uint8).numpy()]
    else:
        try:
            values = x.numpy()
        except TypeError as error:
            raise TypeError(f"values of dtype {x.dtype} have no conversion to real numbers. Pass "
                            "float32 or float64 values") from error
    if conjugate:
        values = np.conjugate(values)
    if negative:
        values = np.negative(values)
    return values


def resolved(x: torch.Tensor) -> torch.Tensor:
    """A tensor with the negative or conjugate bit set (a lazy view) as a tensor of the values it
    stands for, made by NumPy on the calling thread on the CPU and on its device on a GPU. Every
    other tensor is returned as it is."""
    if not (x.is_neg() or x.is_conj()):
        return x
    if x.device.type == "cpu":
        return torch.from_numpy(np.ascontiguousarray(host_array(x)))
    return x.resolve_neg().resolve_conj()


def host_cast(x: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """A CPU tensor as a contiguous CPU tensor of ``dtype``, converted by NumPy on the calling
    thread (the values of ``x.to(dtype)``). The tensor library would split a conversion or copy of
    more than 32,768 values over the threads of its pool, which a call on CUDA must not start."""
    target = torch.empty(0, dtype=dtype).numpy().dtype
    return torch.from_numpy(np.ascontiguousarray(host_array(x), dtype=target))


def host_coordinates(x: torch.Tensor, message: str) -> torch.Tensor:
    """Coordinates on the CPU as a contiguous float32 or float64 tensor, converted by NumPy on the
    calling thread: float32 and float64 keep their dtype, integer, boolean, float16 and bfloat16
    values (and the eight-bit floating types) become float64, and an integer above 2^53 in
    magnitude that float64 does not hold exactly raises ``ValueError`` with ``message``."""
    values = host_array(x)
    if x.dtype not in (torch.float32, torch.float64):
        converted = values.astype(np.float64)
        if values.dtype.kind in "iu":
            large = np.abs(converted) >= 2.0**53
            if bool(large.any()) and [int(v) for v in values[large].tolist()] != [
                    int(v) for v in converted[large].tolist()]:
                raise ValueError(message)
        values = converted
    return torch.from_numpy(np.ascontiguousarray(values))


def all_finite(x: torch.Tensor) -> bool:
    """Whether every value of ``x`` is finite. A tensor on the CPU is read by NumPy on the calling
    thread, which starts no thread pool of the host (the tensor library splits an elementwise
    operation of more than 32,768 values over the threads of its pool)."""
    if x.device.type == "cpu":
        return bool(np.isfinite(x.detach().numpy()).all())
    return bool(torch.isfinite(x).all())


def copy_bytes(x: torch.Tensor, device) -> int:
    """The bytes of the copy of ``x`` that a move to ``device`` makes (0 when ``x`` is there already)."""
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    return 0 if x.device == device else int(x.numel()) * int(x.element_size())


def require_copy_room(what: str, sizes, device) -> None:
    """A refusal (tenex._memory_plan.refusal, MemoryRefusal) before any device work when the copies of ``sizes`` bytes
    that a call makes on the CUDA device ``device`` (in this order, all held at once) do not fit the memory that the
    process can take there (tenex._memory_plan.device_room) in the segments of the PyTorch allocator, as it places
    them in its cache (tenex._memory_plan.require_room: a block of 1 to 10 MiB takes a segment of 20 MiB or a free
    block of a held segment)."""
    device = torch.device(device)
    if device.type != "cuda":
        return
    from tenex._memory_plan import require_room
    index = device.index if device.index is not None else torch.cuda.current_device()
    sizes = tuple(int(size) for size in sizes if int(size) > 0)
    if not sizes:
        return
    # (as the allocator places the copies in its cache: the free blocks of the segments held already and the segments
    # that hold no tensor, which a copy splits)
    require_room(what, [sizes], index)


def require_finite_before_device(x: torch.Tensor, device, message: str) -> None:
    """Coordinates on the CPU that go to a CUDA device: the finiteness check of the native call,
    made on the host on the calling thread, so that a refused call does no device work and an
    accepted one starts no thread pool of the host. The native call makes the same check with
    the same message on every device."""
    if x.device.type == "cpu" and torch.device(device).type == "cuda" and not all_finite(x):
        raise ValueError(message)


def type_name(value) -> str:
    """The type of ``value`` for a message: "a zero-dimensional Tensor" (or ndarray) for a tensor or
    an array without dimensions, otherwise the name of the type."""
    if isinstance(value, (np.ndarray, torch.Tensor)) and value.ndim == 0:
        return f"a zero-dimensional {type(value).__name__}"
    return type(value).__name__


def array_argument(value, name: str) -> None:
    """An array argument (a tensor, an array or nested sequences): ``None``, a string, a
    mapping, a set and a scalar (also a tensor or an array without dimensions) raise
    ``TypeError``."""
    if value is None or isinstance(value, (str, bytes, dict, set, frozenset)) or np.ndim(value) == 0:
        raise TypeError(f"{name} must be a tensor or an array with at least one dimension, got "
                        f"{type_name(value)}")


def seed(random_state, maximum: int, name: str = "random_state") -> int:
    """A seed in [0, maximum]; ``None`` selects 0."""
    if random_state is None:
        return 0
    return integer(random_state, name, 0, maximum)

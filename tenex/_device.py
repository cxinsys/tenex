"""Unified device resolution and small-data CUDA advisory warnings.

All TENEX public entry points share a single ``device`` convention:

- ``None`` or ``"auto"``: stay on the input's CUDA device if the input is
  already on CUDA; otherwise select the current CUDA device if available
  (when CUDA is allowed), else CPU.
- ``"metal"``: opt-in staged execution on Apple Silicon for supported estimators and transforms.
- ``"cpu"`` / ``torch.device("cpu")``: force CPU execution.
- ``"mps"``: explicitly request Apple Metal for pairwise HistogramTE.
- ``"cuda"``: current default CUDA GPU (single GPU).
- ``"cuda:i"`` / ``i`` (int) / ``torch.device("cuda", i)``: specific single GPU.
- ``[0, 1]`` / ``["cuda:0", "cuda:1"]``: explicit multi-GPU list.
- ``"cuda:all"``: all available CUDA GPUs (explicit multi-GPU opt-in).

TENEX never silently falls back between devices or copies tensors across GPUs.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Integral
from typing import Literal, Union

import numpy as np
import torch

from tenex._log import warn_once
from tenex.utils import get_device_list

DeviceSpec = Union[
    str,
    int,
    torch.device,
    Sequence[Union[int, str, torch.device]],
    None,
]

# Below this approximate work volume (n_sources * (n_vars - 1) * n_samples),
# CUDA launch and host-device transfer overhead can outweigh GPU acceleration
# for single-pass TE workloads.
SMALL_DATA_CUDA_THRESHOLD: int = 5_000_000


def apple_silicon():
    import sys
    if sys.platform != "darwin":
        return False
    import platform
    return platform.machine() == "arm64"


def automatic_device(device):
    return device is None or (isinstance(device, str) and device.strip().lower() == "auto")


def apple_group(device):
    """Recognize explicit Apple groups without changing CUDA lists or scalar requests."""
    if not isinstance(device, (list, tuple)):
        return ()
    names = ("cpu", "metal", "coreml")
    items = [d.strip().lower() if isinstance(d, str) else None for d in device]
    if not any(d in names for d in items):
        return ()
    if len(items) < 2 or len(set(items)) != len(items) or not set(items).issubset(names):
        raise ValueError("Apple device groups require two or three distinct names from cpu, metal, coreml")
    if not apple_silicon():
        raise RuntimeError("Apple device groups require Apple Silicon")
    return tuple(name for name in names if name in items)


def metal_requested(device):
    return isinstance(device, str) and device.strip().lower() == "metal"


class SmallDataCUDAWarning(UserWarning):
    """Advisory warning when running CUDA on a small dataset where CPU may be faster."""


@dataclass(frozen=True)
class ResolvedDevice:
    """Validated target device(s) for a TENEX operation."""

    type: Literal["cpu", "cuda", "mps"]
    indices: tuple[int, ...] = ()

    @property
    def is_cuda(self) -> bool:
        return self.type == "cuda"

    @property
    def is_cpu(self) -> bool:
        return self.type == "cpu"

    @property
    def is_multi(self) -> bool:
        return len(self.indices) > 1

    @property
    def primary(self) -> torch.device:
        if not self.is_cuda:
            return torch.device(self.type)
        return torch.device("cuda", self.indices[0])

    @property
    def index(self) -> int | None:
        return self.indices[0] if self.is_cuda else None

    @property
    def device_ids(self) -> list[int]:
        return list(self.indices)

    def to_torch(self) -> torch.device:
        return self.primary

    def __str__(self) -> str:
        if not self.is_cuda:
            return self.type
        if len(self.indices) == 1:
            return f"cuda:{self.indices[0]}"
        return f"[{', '.join(f'cuda:{i}' for i in self.indices)}]"


def detect_input_device(value) -> torch.device | None:
    """Return the ``torch.device`` of an input container if it is device-backed."""
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        if value.is_cuda:
            return torch.device("cuda", value.device.index)
        return torch.device("cpu")
    if hasattr(value, "__dlpack_device__"):
        try:
            dev_type, dev_id = value.__dlpack_device__()
            # DLPack device type 2 = kDLCUDA, 1 = kDLCPU, 3 = kDLCUDAHost, 13 = kDLCUDAManaged
            if dev_type in (2, 13):
                return torch.device("cuda", int(dev_id))
            if dev_type in (1, 3):
                return torch.device("cpu")
        except Exception:
            pass
    if hasattr(value, "__cuda_array_interface__"):
        dev = getattr(value, "device", None)
        idx = getattr(dev, "id", None)
        if idx is None:
            idx = torch.cuda.current_device() if torch.cuda.is_available() else 0
        return torch.device("cuda", int(idx))
    dev = getattr(value, "device", None)
    if isinstance(dev, torch.device):
        if dev.type == "cuda":
            idx = torch.cuda.current_device() if dev.index is None else dev.index
            return torch.device("cuda", int(idx))
        return dev
    return None


def _require_cuda(context: str) -> list[int]:
    if not torch.cuda.is_available():
        raise RuntimeError(f"{context} requires CUDA, but no CUDA device is available")
    gpus = get_device_list()
    if not gpus:
        raise RuntimeError(f"{context} requires CUDA, but no CUDA device was detected")
    return gpus


def _parse_single_cuda_index(item, all_gpus: list[int], context: str) -> int:
    if isinstance(item, bool) or isinstance(item, np.bool_):
        raise TypeError(f"{context}: device index must be an int or device string, got {item!r}")
    if isinstance(item, Integral):
        idx = int(item)
    elif isinstance(item, torch.device):
        if item.type != "cuda":
            raise ValueError(f"{context}: multi-device list may contain CUDA devices only; got {item}")
        idx = torch.cuda.current_device() if item.index is None else int(item.index)
    elif isinstance(item, str):
        parsed = torch.device(item.strip().lower())
        if parsed.type != "cuda":
            raise ValueError(f"{context}: multi-device list may contain CUDA devices only; got {item!r}")
        idx = torch.cuda.current_device() if parsed.index is None else int(parsed.index)
    else:
        raise TypeError(f"{context}: unsupported device element {item!r}")
    if idx not in all_gpus:
        raise ValueError(f"{context}: CUDA device {idx} is not available (available: {all_gpus})")
    return idx


def resolve_device(
    device: DeviceSpec = "auto",
    *,
    input_device: torch.device | None = None,
    allow_multi: bool = True,
    allow_cpu: bool = True,
    allow_cuda: bool = True,
    allow_mps: bool = False,
    prefer_input_device: bool = False,
    context: str = "TENEX",
) -> ResolvedDevice:
    """Resolve a unified ``DeviceSpec`` to a :class:`ResolvedDevice`.

    Parameters
    ----------
    device : DeviceSpec
        Target device specification (``None``/``"auto"``, ``"cpu"``, ``"cuda"``,
        ``"cuda:i"``, ``i``, ``"cuda:all"``, ``[0, 1]``, or ``torch.device``).
    input_device : torch.device or None
        Device where the input tensor already resides, if any.
    allow_multi : bool
        Whether the operation supports multiple GPUs.
    allow_cpu : bool
        Whether the operation supports CPU execution.
    allow_cuda : bool
        Whether the operation supports CUDA execution.
    allow_mps : bool
        Whether the operation supports an explicit Apple Metal request.
    prefer_input_device : bool
        When ``True`` and ``device`` is ``None``/``"auto"``, a CPU input stays
        on CPU instead of moving to CUDA. CUDA inputs always stay on their
        own CUDA device under ``None``/``"auto"``.
    context : str
        Operation name used in error messages.
    """
    if input_device is not None and input_device.type == "mps" and not allow_mps:
        raise ValueError(f"{context} does not support MPS tensors. Move the input to the CPU with .cpu() first.")
    if isinstance(device, ResolvedDevice):
        res = device
    elif automatic_device(device):
        if input_device is not None and input_device.type == "cuda":
            if not allow_cuda:
                raise ValueError(f"{context} runs on CPU only, but the input is on {input_device}")
            all_gpus = _require_cuda(context)
            idx = torch.cuda.current_device() if input_device.index is None else int(input_device.index)
            if idx not in all_gpus:
                raise ValueError(f"{context}: CUDA device {idx} is not available (available: {all_gpus})")
            res = ResolvedDevice("cuda", (idx,))
        elif prefer_input_device and input_device is not None and input_device.type == "cpu":
            if not allow_cpu:
                raise ValueError(
                    f"{context} runs on CUDA only, but the input is on CPU; "
                    "pass device='cuda' or move the input to a GPU"
                )
            res = ResolvedDevice("cpu")
        elif allow_cuda and torch.cuda.is_available():
            all_gpus = get_device_list()
            idx = torch.cuda.current_device()
            if idx not in all_gpus and all_gpus:
                idx = all_gpus[0]
            res = ResolvedDevice("cuda", (int(idx),))
        elif allow_cpu:
            res = ResolvedDevice("cpu")
        else:
            raise RuntimeError(f"{context} requires CUDA, but no CUDA device is available")
    elif isinstance(device, (bool, np.bool_)):
        raise TypeError(f"{context}: device must not be a bool (got {device!r})")
    elif isinstance(device, Integral):
        all_gpus = _require_cuda(context)
        idx = int(device)
        if idx not in all_gpus:
            raise ValueError(f"{context}: CUDA device {idx} is not available (available: {all_gpus})")
        res = ResolvedDevice("cuda", (idx,))
    elif isinstance(device, torch.device):
        if device.type == "cpu":
            res = ResolvedDevice("cpu")
        elif device.type == "mps":
            if device.index not in (None, 0):
                raise ValueError(f"{context}: only device='mps' or 'mps:0' is supported")
            res = ResolvedDevice("mps")
        elif device.type == "cuda":
            all_gpus = _require_cuda(context)
            idx = torch.cuda.current_device() if device.index is None else int(device.index)
            if idx not in all_gpus:
                raise ValueError(f"{context}: CUDA device {idx} is not available (available: {all_gpus})")
            res = ResolvedDevice("cuda", (idx,))
        else:
            raise ValueError(f"{context}: device must be CPU or CUDA, got {device}")
    elif isinstance(device, str):
        key = device.strip().lower()
        if key == "cpu":
            res = ResolvedDevice("cpu")
        elif key == "cuda:all":
            all_gpus = _require_cuda(context)
            res = ResolvedDevice("cuda", tuple(int(i) for i in all_gpus))
        elif key == "cuda":
            all_gpus = _require_cuda(context)
            idx = torch.cuda.current_device()
            if idx not in all_gpus:
                idx = all_gpus[0]
            res = ResolvedDevice("cuda", (int(idx),))
        else:
            try:
                parsed = torch.device(key)
            except (RuntimeError, ValueError) as exc:
                raise ValueError(
                    f"{context}: invalid device {device!r}. Choose 'auto', 'cpu', 'cuda', "
                    "'cuda:<index>', 'cuda:all', an int index, or a list of GPU indices."
                ) from exc
            return resolve_device(
                parsed,
                input_device=input_device,
                allow_multi=allow_multi,
                allow_cpu=allow_cpu,
                allow_cuda=allow_cuda,
                allow_mps=allow_mps,
                prefer_input_device=prefer_input_device,
                context=context,
            )
    elif isinstance(device, Sequence):
        if len(device) == 0:
            raise ValueError(f"{context}: device list must not be empty")
        if apple_group(device):
            raise ValueError(f"{context} does not support Apple device groups")
        all_gpus = _require_cuda(context)
        indices = [_parse_single_cuda_index(item, all_gpus, context) for item in device]
        if len(set(indices)) != len(indices):
            raise ValueError(f"{context}: device list must not repeat a GPU (got {indices})")
        res = ResolvedDevice("cuda", tuple(indices))
    else:
        raise TypeError(
            f"{context}: device must be 'auto', 'cpu', 'cuda', 'cuda:all', int, "
            f"torch.device, or a sequence of GPU indices (got {type(device).__name__})"
        )

    if res.type == "mps" and not allow_mps:
        raise ValueError(f"{context} does not support device='mps'. Use HistogramTE directly for Metal scores.")
    if res.is_cpu and not allow_cpu:
        raise ValueError(f"{context} requires a CUDA device; CPU execution is not supported")
    if res.is_cuda and not allow_cuda:
        raise ValueError(f"{context} runs on CPU only; CUDA execution is not supported")
    if res.is_multi and not allow_multi:
        raise ValueError(
            f"{context} supports a single CUDA device, got {res}; pass one GPU such as device={res.indices[0]}"
        )
    if (
        input_device is not None
        and input_device.type == "cuda"
        and res.is_cuda
        and not res.is_multi
        and input_device.index is not None
        and input_device.index != res.indices[0]
    ):
        raise ValueError(
            f"{context}: input resides on {input_device} but device={res.primary} was requested. "
            "TENEX does not silently copy tensors between GPUs; move the input first."
        )
    return res


def maybe_warn_small_cuda(
    n_vars: int,
    n_samples: int,
    *,
    device: ResolvedDevice,
    n_sources: int | None = None,
    workload_factor: int = 1,
    input_on_cuda: bool = False,
    context: str = "CUDA execution",
) -> None:
    """Emit a one-time advisory warning if a CUDA workload is small enough that CPU may be faster.

    Never switches devices automatically.
    """
    if not device.is_cuda or input_on_cuda:
        return
    src = n_vars if n_sources is None else n_sources
    work = int(src) * max(1, int(n_vars) - 1) * int(n_samples) * max(1, int(workload_factor))
    if work < SMALL_DATA_CUDA_THRESHOLD:
        warn_once(
            "small_data_cuda",
            f"{context}: input size (n_vars={n_vars}, n_samples={n_samples}) is small for CUDA "
            f"execution; kernel launch and transfer overhead may outweigh GPU acceleration. "
            f"Consider passing device='cpu' for faster execution on small datasets.",
            stacklevel=4,
            category=SmallDataCUDAWarning,
        )

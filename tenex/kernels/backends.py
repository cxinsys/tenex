"""Histogram execution devices. Native fused CPU/CUDA pipelines keep their own planning."""
from abc import ABC, abstractmethod
from dataclasses import dataclass
import platform

import torch

from tenex.kernels import get_kernel, query_smem_optin, registered_kernels
from tenex.kernels.metal import MetalKernel


@dataclass(frozen=True)
class DeviceCapabilities:
    accelerator: str
    devices: tuple[int, ...] = ()
    shared_bytes: int = 0


@dataclass(frozen=True)
class HistogramProblem:
    bins: int
    components: int
    bin_counts: torch.Tensor
    source_filter: bool
    shared_required: int


class ComputeBackend(ABC):
    """Adapt the CPU/CUDA kernel contract without changing third-party subclasses."""

    @abstractmethod
    def is_available(self):
        """Whether this device can execute histogram TE."""

    @abstractmethod
    def capabilities(self, devices):
        """Planning inputs for an already resolved device selection."""

    def select(self, name, caps, problem, legacy_selector):
        return legacy_selector(name, problem.bins, caps.accelerator == 'cuda', caps.shared_bytes,
                               problem.shared_required, problem.bin_counts, problem.source_filter,
                               n_components=problem.components)


class CPUBackend(ComputeBackend):
    name = "cpu"

    def is_available(self):
        return True

    def capabilities(self, devices):
        return DeviceCapabilities(self.name)


class CUDABackend(ComputeBackend):
    name = "cuda"

    def is_available(self):
        return torch.cuda.is_available()

    def capabilities(self, devices):
        return DeviceCapabilities(self.name, tuple(devices), query_smem_optin(devices))


class MetalBackend(ComputeBackend):
    name = "metal"

    def is_available(self):
        return (platform.system() == 'Darwin' and platform.machine() == 'arm64'
                and torch.backends.mps.is_available()
                and callable(getattr(torch.mps, 'compile_shader', None)))

    def capabilities(self, devices):
        if not self.is_available():
            raise RuntimeError("Metal requires Apple Silicon and an MPS-enabled PyTorch with torch.mps.compile_shader")
        return DeviceCapabilities(self.name)

    def select(self, name, caps, problem, legacy_selector):
        candidates = [get_kernel(name)] if name is not None else registered_kernels()
        for kernel in candidates:
            if isinstance(kernel, MetalKernel) and kernel.accepts_bins(problem.bins):
                return kernel
        raise ValueError(f"Metal kernel {name!r} cannot compute bin_max={problem.bins}. "
                         "Metal-Binary requires two bins and Metal-Histogram supports 1–64, Metal-Exact 1–1024. "
                         "Choose bin_max_fix explicitly to limit the bins.")


class BackendRegistry:
    def __init__(self, *backends):
        self._backends = {backend.name: backend for backend in backends}

    def get(self, accelerator):
        return self._backends[accelerator]


backends = BackendRegistry(CPUBackend(), CUDABackend(), MetalBackend())

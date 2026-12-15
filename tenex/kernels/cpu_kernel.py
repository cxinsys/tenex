"""Portable C++ CPU TE backend. A missing AOT module never selects Python."""
from functools import lru_cache
from pathlib import Path

import torch

from tenex.kernels import TEKernel
from tenex.kernels._loader import selected_aot
from tenex._cpu_math import cpu_math


@lru_cache(maxsize=1)
def _load_module():
    module = selected_aot("te_cpu", ("compute", "compute_pairfree"))
    if module is None:
        from torch.utils.cpp_extension import load
        import platform
        import sys
        from tenex import _hooks
        flags = ["/O2", "/fp:strict"] if sys.platform == "win32" else ["-O3", "-ffp-contract=off"]
        # The scalar form only, as setup.py builds it: on other CPUs than x86 and, in a development build, with the
        # hook jit_cpu_portable "1" (the run-time twin of the build switch TENEX_CPU_PORTABLE=1 of setup.py).
        if platform.machine().lower() not in {"x86_64", "amd64"} or _hooks.get("jit_cpu_portable", "0") == "1":
            flags.append(("/D" if sys.platform == "win32" else "-D") + "TNX_DISABLE_X86_SIMD")
        module = load("tenex_te_cpu", [str(Path(__file__).resolve().parents[1] / "csrc/te_cpu.cpp")],
                      extra_cflags=flags, with_cuda=False, verbose=False)
    if (getattr(module, "_tenex_cpu_te_abi", None) != 1 or
            module._tenex_torch_version.split('.')[:2] != torch.__version__.split('.')[:2]):
        raise RuntimeError("Incompatible TENEX CPU TE AOT extension. Install a CPU wheel matching PyTorch.")
    return module


class CPUKernel(TEKernel):
    @property
    def name(self):
        return "CPU-Kernel"

    @property
    def supports_pairfree(self):
        return True

    def supports(self, b_max, on_cuda, smem_optin, smem_bytes, n_per_var, source_filter):
        return not on_cuda and 1 <= b_max <= 1024

    def compute_single_gpu(self, bin_arrs, pairs, b_max, n_per_var, tau, batch_size, device, **kwargs):
        if torch.device(device).type != 'cpu':
            raise ValueError("CPU-Kernel requires device='cpu'")
        return _load_module().compute(bin_arrs, pairs, n_per_var, tau,
                                      libm_log2=cpu_math() != 'fixed').numpy()

    def compute_pairfree(self, bin_arrs, n_vars, b_max, n_per_var, tau, device,
                         pair_offset=0, n_pairs_local=-1, **kwargs):
        if torch.device(device).type != 'cpu':
            raise ValueError("CPU-Kernel requires device='cpu'")
        return _load_module().compute_pairfree(bin_arrs, n_per_var, tau, pair_offset, n_pairs_local,
                                               libm_log2=cpu_math() != 'fixed').numpy()

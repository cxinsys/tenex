"""
TENEX kernel registry — Strategy Pattern for Transfer Entropy computation.

Each kernel implements the TEKernel interface. The registry orders kernels
by priority so select_kernel() returns the fastest feasible kernel for the
given data configuration.

Priority (highest first):
  1. GEMM-B2       — binary data (b_max=2), no TF filter, CUDA
  2. Full-SMEM     — cnt3 fits in device SMEM, CUDA
  3. Adaptive-SMEM — any b_max, CUDA (with optional bin coarsening)
  4. CPU-Kernel    - native C++ histogram counting on the CPU
  5. Scatter-Add   - retained PyTorch reference (CPU or GPU), explicit request only
  6. Metal         - Apple silicon, explicit MPS requests only
"""


from abc import ABC
from abc import abstractmethod
from typing import Optional

import numpy as np
import torch
from tenex._memory_plan import release_cache

from tenex._current_device import cuda_available
from tenex._current_device import keeps_current_device
from tenex._device_calls import DeviceLeaseError
from tenex._device_calls import carried

__all__ = [
    "TEKernel",
    "register",
    "registered_kernels",
    "get_kernel",
    "select_kernel",
    "component_exclusions",
]


# ── Utilities ────────────────────────────────────────────────────────────────

def _try_pin(t: torch.Tensor) -> torch.Tensor:
    """Pin a CPU tensor for async H2D transfer. Falls back to unpinned on failure."""
    if not t.is_cuda and not t.is_pinned():
        try:
            return t.contiguous().pin_memory()
        except RuntimeError:
            pass
    return t


def _next_pow2(x: int) -> int:
    """Round up to next power of 2 (x a Python or NumPy integer)."""
    return 1 << max(0, (int(x) - 1).bit_length())


# The segments of the PyTorch caching allocator: a block of at most 1 MiB is kept in a 2 MiB segment of its small
# pool, a block below 10 MiB in a 20 MiB segment, and a larger block in a segment of its size rounded up to 2 MiB
# (tenex._memory_plan.reserved_bytes counts them).
_SMALL_BLOCK = 1 << 20
_SMALL_SEGMENT = 2 << 20
_MIDDLE_BLOCK = 10 << 20
_MIDDLE_SEGMENT = 20 << 20


def reserved_bytes(*sizes, device=None) -> int:
    """Device bytes of the new segments that the PyTorch allocator reserves for blocks of the given sizes allocated in
    this order and held at one time (tenex._memory_plan.reserved_bytes, the rule of the allocator), beside the held
    free blocks of CUDA device ``device`` (tenex._memory_plan.device_reserved_bytes; None: from an empty cache)."""
    from tenex._memory_plan import device_reserved_bytes
    return device_reserved_bytes(device, *sizes)


def planned_items(total: int, sizes_of, room: int, held_of=None, device=None) -> int:
    """The most items of one chunk (at least one, at most ``total``) whose device blocks, ``sizes_of(items)`` (the
    sizes of the blocks the chunk holds at one time, growing with the items), fit ``room`` bytes with the segments
    of the PyTorch allocator (reserved_bytes), beside one segment of its small pool for the small tensors of the
    step (scalars, bin counts, thresholds) and, with ``held_of``, beside the ``held_of(items)`` bytes of segments
    that a chunk of that many items also holds (growing with the items), planned from the same room."""
    from tenex._memory_plan import fitting_items
    # (``device``: the CUDA device of the room, beside whose held free blocks the blocks also fit: fitting_items)
    return fitting_items(total, sizes_of, int(room) - _SMALL_SEGMENT, held_of=held_of, device=device)


def pair_chunk(total: int, room: int, with_list: bool = True, batch_bytes=None, device=None) -> int:
    """The most pairs of one launch with a pair list (at least one, at most ``total``) whose blocks fit ``room``
    bytes: the list (when it is made for the launch), the TE values, and the temporaries of the checks of the list
    in the class execution (the int64 keys, and the contiguous copy, the sorted copy, the sort buffer and the output
    of a unique of one column), each in the segments of the PyTorch allocator. With ``batch_bytes``, the chunk and
    the kernel batch are planned together from the one room: ``batch_bytes(pairs)`` is the peak of the kernel batch
    of a chunk of that many pairs (TEKernel.peak_batch_bytes of at most the pairs of the chunk), held beside its
    blocks."""
    def blocks(pairs):
        return ((PAIR_LIST_BYTES * pairs,) if with_list else ()) + (4 * pairs,) + (8 * pairs,) * 5
    return planned_items(total, blocks, room, held_of=batch_bytes, device=device)


def _batch_of(room: int, peak_pp: int, available: int, name: str, device=None) -> int:
    """Pairs of one batch whose peak memory (peak_pp bytes a pair) fits ``room``: a multiple of 64 from 64 on, else
    as many as fit, at least one. A pair whose peak exceeds the ``available`` device memory cannot run in any batch:
    ValueError before any work. The values of a pair do not depend on its batch."""
    peak_pp = max(int(peak_pp), 1)
    if peak_pp > available:
        from tenex._memory_plan import refusal
        raise refusal(f"one gene pair of the {name} kernel", peak_pp, available, device,
                      suffix="; coarsening=True (the default) or bin_max_fix bound the bins")
    bs = room // peak_pp
    if bs >= 64:
        return (bs // 64) * 64
    return max(1, bs)


def available_device_bytes(device) -> int:
    """Device bytes that a call can still allocate on CUDA device ``device``: the free memory of the device and the
    memory that the PyTorch caching allocator of this process holds without a tensor (it is released to an
    allocation that needs it), within the memory fraction of the process (tenex._memory_plan.device_room). A call
    plans its batches from this, less its own allocations still to come."""
    from tenex._memory_plan import device_room
    return device_room(device)


# Device bytes of one pair of a launch with a pair list: its row of the list (two int64), and while the launch runs
# its TE value (float32) and the temporaries of the checks of the list in the class execution (the int64 keys of the
# pairs, kept while a unique of one column runs with its contiguous copy, sorted copy, sort buffer and output: 40
# bytes).
PAIR_LIST_BYTES = 16
PAIR_LAUNCH_BYTES = 44
# Host bytes of one pair of the multi-GPU dispatch of a pair list: its row (16), its TE value gathered by GPU and in
# pair order (8), the arrays of the shared-memory partition of Adaptive-SMEM (the bins of both genes and the shared
# memory of the pair as int64, with the temporaries of that expression: 48; four masks and the index arrays of the
# groups: 36) and the int64 copy of the pairs of one launch (16).
MULTI_GPU_HOST_BYTES_PER_PAIR = 124


# The shared memory per block that sets the order of the TE sums of the histogram kernels: the opt-in limit of
# compute capability 8.6, 8.9 and 12.0 (99 KB), as kOrderSharedBytes of the native backend. Whether a plan takes the
# Full-SMEM layout and which pairs replay the Adaptive-SMEM block or the GMEM block follow from it on every GPU; the
# shared memory of the GPU only decides where the counts of a pair are kept (shared memory, or the GMEM kernel with
# the same block and layout).
ORDER_SHARED_BYTES = 101376


def _shared_memory_limit_request(value: str, device: int) -> int:
    """The bytes that the test hook shared_memory_limit (tenex._hooks) requests for CUDA device ``device`` (0: no
    request). The syntax and the error are those of the native backend (device_shared_limit in
    native_pipeline_cuda.cu): a size in bytes, or entries "<device>:<bytes>" for distinct devices separated by commas,
    in decimal digits of at most 2^64 - 1 (leading zeros of any length)."""
    error = ValueError(
        "the hook shared_memory_limit must be a size in bytes or entries \"<device>:<bytes>\" for distinct devices "
        "separated by commas, in decimal digits; got '" + value + "'")

    def number(text):
        if not text or not all('0' <= character <= '9' for character in text):
            raise error
        # without the leading zeros: 2^64 - 1 has 20 digits (and int() limits the length of a string it reads)
        digits = text.lstrip('0') or '0'
        if len(digits) > 20 or int(digits) >= 2 ** 64:
            raise error
        return int(digits)

    if ':' not in value:
        return number(value)
    requested, devices = 0, set()
    for entry in value.split(','):
        name, separator, size = entry.partition(':')
        index, size = number(name), number(size)
        if not separator or index in devices:
            raise error
        devices.add(index)
        if index == device:
            requested = size
    return requested


def _check_shared_memory_limit() -> None:
    """ValueError naming the hook shared_memory_limit when its value is outside the syntax of
    :func:`_shared_memory_limit_request`. The GPU routes of both backends call it before any binning and any device
    transfer."""
    from tenex import _hooks
    value = _hooks.get('shared_memory_limit')
    if value:
        _shared_memory_limit_request(value, -1)


def device_shared_limit(optin: int) -> int:
    """The opt-in shared memory per block of a GPU for the histogram plans. The test hook shared_memory_limit
    (tenex._hooks; bytes) lowers it, as a GPU with less shared memory would. The order of the TE sums does not follow
    it (ORDER_SHARED_BYTES sets the order), so the values of given bins do not change. bin_max_dev follows it, and
    with it the bins and the values after default coarsening. Entries "<device>:<bytes>" for distinct devices
    separated by commas lower it for single devices (the current CUDA device), as in the native backend. Sizes and
    devices are decimal digits, a size of 0 lowers nothing, and an empty value is no setting. Another value raises
    ValueError naming the hook, as the native backend does. (A user who needs the values of another GPU passes
    bin_max_fix, the bin_max_dev of that GPU.)"""
    from tenex import _hooks
    value = _hooks.get('shared_memory_limit')
    if value:
        requested = _shared_memory_limit_request(value, torch.cuda.current_device() if ':' in value else 0)
        if requested > 0:
            return min(int(optin), requested)
    return int(optin)


@keeps_current_device(cuda_available)
def query_smem_optin(device_ids=0) -> int:
    """Query device SMEM opt-in size (bytes).

    Accepts either an int device index or an iterable of indices.  When a
    list/tuple is given, returns the minimum opt-in across the listed
    devices so heterogeneous multi-GPU runs plan for the weakest GPU.
    A failed query raises an error; a guessed capacity is never substituted.
    """
    if isinstance(device_ids, (list, tuple)):
        ids = list(device_ids)
        if not ids:
            raise ValueError("query_smem_optin requires at least one CUDA device")
    else:
        ids = [int(device_ids)]

    # A missing te_smem module, an invalid hook kernel_jit or an invalid hook shared_memory_limit raises its own
    # error, not the query error below.
    from tenex.kernels.full_smem import _load_module
    _load_module()
    _check_shared_memory_limit()
    try:
        mins = []
        for d in ids:
            # The device of the query is the current device inside the block. The current device of the caller is
            # restored afterwards without a context on a device that had none (torch.cuda.set_device makes one).
            with torch.cuda.device(int(d)):
                mins.append(device_shared_limit(int(_load_module().get_smem_optin())))
        if any(value <= 0 for value in mins):
            raise RuntimeError("CUDA reported a nonpositive shared-memory capacity")
        return min(mins)
    except DeviceLeaseError:
        raise
    except Exception as error:
        raise RuntimeError("Cannot query CUDA shared-memory capacity; guessed capacities are disabled") from error


def compute_smem_bytes(b_max: int, n_time: int, n_kernels: int, tau: int) -> int:
    """Compute SMEM requirement for the Full-SMEM kernel layout (bytes). The arguments are Python or NumPy integers
    of any width (computed as Python integers)."""
    b_max, n_time, n_kernels, tau = int(b_max), int(n_time), int(n_kernels), int(tau)
    b2 = b_max * b_max
    b3 = b_max ** 3
    N = (n_time - tau) * n_kernels
    _bs = max(128, min(1024, _next_pow2(max(N, 2 * b2))))
    return b3 * 4 + b2 * 4 * 2 + b_max * 4 + (_bs // 32) * 4


# ── TEKernel ABC ─────────────────────────────────────────────────────────────

# The methods of a kernel that work on CUDA devices: each gives the calling thread its current CUDA context and the
# current device of PyTorch back (tenex._current_device), also when a subclass defines it.
_DEVICE_METHODS = ('compute_single_gpu', 'compute_multi_gpu', 'compute_pairfree', 'compute_pairfree_multi_gpu',
                   'compute_pairfree_cross', 'compute_matrix', 'compute_matrix_multi_gpu', 'prepare')


class TEKernel(ABC):
    """Abstract base class for all TE computation kernels."""

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        from tenex._current_device import keeps_current_device
        from tenex._device_calls import holding_gpus
        for name in _DEVICE_METHODS:
            method = cls.__dict__.get(name)
            if callable(method) and not getattr(method, '__isabstractmethod__', False):
                # the GPUs of the tensors of a call are held for the call (tenex._device_calls)
                setattr(cls, name, keeps_current_device()(holding_gpus(method)))

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable kernel name for logging (e.g. 'Full-SMEM')."""

    @property
    def is_matrix_kernel(self) -> bool:
        """True for kernels that compute the full (n,n) matrix directly."""
        return False

    def supports_components(self, n_components: int) -> bool:
        """True if the kernel computes bins with ``n_components`` components for each sample (the K of the bins
        (n_vars, T, K)). Every histogram kernel counts the K components of a sample; GEMM-B2 takes K = 1 only."""
        return True

    @property
    def supports_pairfree(self) -> bool:
        """True if kernel can compute TE from linear pair indices (no pairs tensor)."""
        return False

    @property
    def auto_selectable(self) -> bool:
        """False for kernels that run only when requested by name."""
        return True

    @abstractmethod
    def supports(
        self,
        b_max: int,
        on_cuda: bool,
        smem_optin: int,
        smem_bytes: int,
        n_per_var: Optional[torch.Tensor],
        source_filter: bool,
    ) -> bool:
        """Return True if this kernel can handle the given data configuration."""

    def peak_batch_bytes(
        self,
        b_max: int,
        n_time: int,
        n_components: int,
        batch_size: int,
        tau: int = 1,
        item_bytes: int = 4,
        held: tuple = (),
        device=None,
    ) -> int:
        """Estimate peak GPU memory (bytes) the kernel needs per batch.

        Used by the orchestrator to plan the pairs of a chunk together with
        the kernel batch (pair_chunk with batch_bytes).  Default
        implementation uses scatter_add's model of a batch in the segments
        of the PyTorch allocator (conservative upper bound for all kernels),
        for bins of ``item_bytes`` bytes, with the blocks ``held`` beside it
        (allocated before the batch, sharing its segments) counted with it,
        beside the held free blocks of CUDA device ``device`` (None: from an
        empty cache).
        CUDA kernels that use SMEM can override with a tighter estimate.
        """
        from tenex.kernels.scatter_add import _batch_reserved_bytes
        return _batch_reserved_bytes(b_max, n_time, n_components, tau, batch_size, item_bytes, held, device=device)

    @abstractmethod
    def compute_single_gpu(
        self,
        bin_arrs: torch.Tensor,
        pairs: torch.Tensor,
        b_max: int,
        n_per_var: torch.Tensor,
        tau: int,
        batch_size: Optional[int],
        device: torch.device,
        **kwargs,
    ) -> np.ndarray:
        """Compute TE for all pairs on a single device. Returns (n_pairs,) float32."""

    def compute_multi_gpu(
        self,
        bin_arrs_cpu: torch.Tensor,
        pairs_np: np.ndarray,
        b_max: int,
        n_per_var_cpu: torch.Tensor,
        tau: int,
        batch_size: Optional[int],
        device_ids: list[int],
        **kwargs,
    ) -> np.ndarray:
        """Multi-GPU dispatch with pinned memory + async transfer."""
        import math
        from concurrent.futures import as_completed
        from tenex._worker_pool import ThreadPoolExecutor

        n_gpus = len(device_ids)
        n_pairs = len(pairs_np)
        if n_pairs == 0:
            return np.empty(0, dtype=np.float32)
        chunk = math.ceil(n_pairs / n_gpus)
        results: list[Optional[np.ndarray]] = [None] * n_gpus

        # Pin CPU tensors for async H2D transfer
        bin_pinned = _try_pin(bin_arrs_cpu)
        npg_pinned = _try_pin(n_per_var_cpu)

        def _run(rank: int):
            dev_id = device_ids[rank]
            torch.cuda.set_device(dev_id)
            dev = torch.device(f'cuda:{dev_id}')
            beg = rank * chunk
            end = min(beg + chunk, n_pairs)
            if beg >= n_pairs:
                return rank, np.empty(0, dtype=np.float32)
            # Async transfer using non_blocking (effective with pinned memory)
            arr_d = bin_pinned.to(dev, non_blocking=True)
            npg_d = npg_pinned.to(dev, non_blocking=True)

            # Check if pairs chunk fits in GPU memory; if not, sub-chunk (each pair: its copy, its TE value and the
            # temporaries of the launch). The chunk and the kernel batch (at most the pairs of the chunk) are
            # planned together from one reading of the memory available.
            local_pairs = pairs_np[beg:end]
            free_mem = available_device_bytes(dev)
            T_dim, K_dim = arr_d.shape[1], arr_d.shape[2]
            batch = batch_size or 4096
            max_pairs = pair_chunk(
                len(local_pairs), free_mem,
                batch_bytes=lambda pairs: self.peak_batch_bytes(b_max, T_dim, K_dim, min(batch, pairs), tau,
                                                                item_bytes=arr_d.element_size(), device=dev), device=dev)

            if max_pairs >= len(local_pairs):
                p_d = torch.from_numpy(local_pairs).to(dev)
                ents = self.compute_single_gpu(
                    arr_d, p_d, b_max, npg_d, tau, batch_size, dev, **kwargs
                )
            else:
                # Sub-chunk to avoid OOM
                n_local = end - beg
                sub_chunks = []
                for si in range(0, n_local, max_pairs):
                    se = min(si + max_pairs, n_local)
                    p_sub = torch.from_numpy(local_pairs[si:se]).to(dev)
                    ent_sub = self.compute_single_gpu(
                        arr_d, p_sub, b_max, npg_d, tau, batch_size, dev,
                        **kwargs
                    )
                    sub_chunks.append(ent_sub)
                    del p_sub
                ents = np.concatenate(sub_chunks)
            return rank, ents

        with ThreadPoolExecutor(max_workers=n_gpus) as pool:
            futures = {pool.submit(carried(_run), i): i for i in range(n_gpus)}
            for fut in as_completed(futures):
                rank, ents = fut.result()
                results[rank] = ents

        return np.concatenate([r for r in results if r is not None and len(r) > 0])

    # ── Matrix kernel interface (override for GEMM-B2) ───────────

    def compute_matrix(
        self,
        data,
        n_vars: int,
        tau: int,
        device: torch.device,
        **kwargs,
    ) -> np.ndarray:
        """Compute full (n_vars, n_vars) TE matrix. Override for matrix kernels."""
        raise NotImplementedError(f"{self.name} is a pair-based kernel")

    def compute_matrix_multi_gpu(
        self,
        data,
        n_vars: int,
        tau: int,
        device_ids: list[int],
        **kwargs,
    ) -> np.ndarray:
        """Multi-GPU full matrix computation. Override for matrix kernels."""
        raise NotImplementedError(f"{self.name} is a pair-based kernel")

    # ── Batch-size selection ─────────────────────────────────────────────

    _L2_MULTIPLIER = 350  # optimal_working_set ~ 350 * L2_cache_size
    _FALLBACK_VRAM_FRAC = 0.17  # when L2 size unavailable

    def peak_bytes_per_pair(
        self, b_max: int, n_time: int, n_components: int, tau: int = 1,
    ) -> int:
        """
        Estimated peak GPU memory per variable pair for this kernel.

        Default uses scatter_add formula (conservative upper bound).
        CUDA kernels should override with their actual (much smaller) peak.
        """
        from tenex.kernels.scatter_add import _peak_bytes_per_pair
        return _peak_bytes_per_pair(b_max, n_time, n_components, tau)

    def heuristic_batch_size(
        self,
        bin_arrs: torch.Tensor,
        b_max: int,
        tau: int = 1,
    ) -> int:
        """
        VRAM-aware batch size heuristic (deterministic, zero cost).

        Two-stage budget calculation:

        1. **L2-based target** (throughput-optimal working set):
           Larger L2 allows larger batches before cache thrashing.
           Calibrated on RTX 3090 (6 MB L2) and PRO 6000 BW (128 MB L2).

        2. **Memory cap**: the device memory available now (free memory
           and the unused cache of the PyTorch allocator), which the peak
           memory of a batch must fit.

        The final budget is min(L2_target, VRAM_cap).
        Subclasses may override for kernel-specific heuristics.
        """
        device = bin_arrs.device
        if not device.type.startswith('cuda'):
            return 2048

        T, K = bin_arrs.shape[1], bin_arrs.shape[2]
        peak_pp = self.peak_bytes_per_pair(b_max, T, K, tau)

        from tenex._device_calls import hold_pending
        hold_pending()                  # a memory plan takes the pending GPUs of its call, before it frees the cache
        release_cache(device)
        free, total = torch.cuda.mem_get_info(device)

        # Stage 1: L2-based throughput target
        props = torch.cuda.get_device_properties(device)
        l2 = getattr(props, 'L2_cache_size', 0)
        if l2 > 0:
            target = self._L2_MULTIPLIER * l2
        else:
            target = int(total * self._FALLBACK_VRAM_FRAC)

        # Stage 2: the device memory available now (peak_pp holds every
        # buffer of a batch, so no further share is held back).
        cap = available_device_bytes(device)

        budget = min(target, cap)

        return _batch_of(budget, peak_pp, cap, self.name, device)

    def prepare(
        self,
        bin_arrs: torch.Tensor,
        n_per_var: torch.Tensor,
        b_max: int,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        """Optional preprocessing hook (e.g., bin coarsening). Default: no-op."""
        return bin_arrs, n_per_var, b_max

    def log_description(self, **kwargs) -> str:
        """Descriptive string for logging. Override for extra detail."""
        b_max = kwargs.get('b_max')
        if b_max is not None:
            return f"{self.name} (b_max={b_max})"
        return self.name


# the device methods that TEKernel itself defines (the abstract ones are wrapped in the subclasses)
for _name in _DEVICE_METHODS:
    _method = TEKernel.__dict__.get(_name)
    if callable(_method) and not getattr(_method, '__isabstractmethod__', False):
        from tenex._current_device import keeps_current_device as _keeps_current_device
        from tenex._device_calls import holding_gpus as _holding_gpus
        setattr(TEKernel, _name, _keeps_current_device()(_holding_gpus(_method)))
del _name, _method


# ── Kernel Registry ──────────────────────────────────────────────────────────

_REGISTRY: list[TEKernel] = []
_REGISTERED = False


def register(kernel: TEKernel) -> TEKernel:
    """Register a kernel instance. Returns the kernel for decorator-style use."""
    _REGISTRY.append(kernel)
    return kernel


def _kernel_key(name: str) -> str:
    """Case-insensitive key in which '_' and ' ' count as '-'."""
    return name.strip().lower().replace('_', '-').replace(' ', '-')


def get_kernel(name: str) -> TEKernel:
    """Look up a registered kernel by name.

    Case-insensitive; '_' and ' ' are read as '-', so "scatter_add" finds
    Scatter-Add. Raises KeyError if not found.
    """
    needle = _kernel_key(name)
    for k in _REGISTRY:
        if _kernel_key(k.name) == needle:
            return k
    raise KeyError(
        f"Kernel '{name}' not found. Available: "
        f"{[k.name for k in _REGISTRY]}"
    )


def select_kernel(
    bin_max_alg: int,
    on_cuda: bool,
    smem_optin: int,
    smem_bytes: int,
    n_bins: Optional[torch.Tensor],
    source_filter: bool,
    exclude: Optional[set[str]] = None,
) -> TEKernel:
    """Select the best kernel for the given configuration (priority-ordered).

    bin_max_alg is the largest number of bins of a gene from the binning
    algorithm, before any limit or coarsening; n_bins the number of bins of
    each gene (or None).
    """
    for kernel in _REGISTRY:
        if not kernel.auto_selectable:
            continue
        if exclude and kernel.name in exclude:
            continue
        if kernel.supports(bin_max_alg, on_cuda, smem_optin, smem_bytes,
                           n_bins, source_filter):
            return kernel
    if not on_cuda:
        # On the CPU the count is that of the bins the kernel computes (bin_max_alg without a bin limit).
        raise ValueError(
            f"No CPU TE kernel supports bin_max_alg={bin_max_alg}; CPU-Kernel "
            f"supports at most 1024 bins for each gene. Use a CUDA device, "
            f"set bin_max_fix, or request kernel='Scatter-Add' explicitly."
        )
    raise RuntimeError(
        f"No suitable TE kernel found for bin_max_alg={bin_max_alg}, "
        f"on_cuda={on_cuda}, smem_optin={smem_optin}"
    )


def component_exclusions(n_components: int, exclude: Optional[set[str]] = None) -> Optional[set[str]]:
    """The kernels that select_kernel skips for bins of ``n_components`` components for each sample (the K of the bins
    (n_vars, T, K)): ``exclude`` and every automatic candidate that cannot take K components. None when
    none is skipped."""
    names = set(exclude or ()) | {kernel.name for kernel in _REGISTRY
                                 if kernel.auto_selectable and not kernel.supports_components(n_components)}
    return names or None


def registered_kernels() -> list[TEKernel]:
    """Return the current priority-ordered list of registered kernels."""
    return list(_REGISTRY)


# ── Register all kernels (import triggers registration) ──────────────────────

def _register_all():
    """Import all kernel modules to trigger registration. Called once."""
    global _REGISTERED
    if _REGISTERED:
        return
    _REGISTERED = True

    from tenex.kernels.gemm_b2 import GEMMB2Kernel
    from tenex.kernels.full_smem import FullSMEMKernel
    from tenex.kernels.adaptive_smem import AdaptiveSMEMKernel
    from tenex.kernels.scatter_add import ScatterAddKernel
    from tenex.kernels.cpu_kernel import CPUKernel
    from tenex.kernels.coreml_binary import CoreMLBinaryKernel
    from tenex.kernels.metal import MetalBinaryKernel, MetalExactKernel, MetalHistogramKernel
    from tenex.kernels.mps import MPSKernel

    register(GEMMB2Kernel())
    register(FullSMEMKernel())
    register(AdaptiveSMEMKernel())
    register(CPUKernel())
    register(MetalBinaryKernel())
    register(MetalHistogramKernel())
    register(MetalExactKernel())
    register(CoreMLBinaryKernel())
    register(ScatterAddKernel())  # Selection only; never retries a failed AOT load.
    register(MPSKernel())


_register_all()

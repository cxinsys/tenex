"""
Network Deconvolution.

Reference: Feizi et al., Nature Biotechnology 31, 726-733, 2013.

The observed TE matrix contains both direct and indirect effects:
    G_obs ≈ G_dir + G_dir² + G_dir³ + ... = G_dir (I - G_dir)^{-1}

Inverting via eigendecomposition:
    G_dir = Q diag(λ / (1 + λ)) Q^T

The directed form used here keeps the asymmetric TE matrix and solves
G_dir = (I + G)^{-1} G, with G the TE matrix without its diagonal divided by
its spectral norm over ``scale`` (0.99 by default).

Spectral norm (``spectral_norm``):

- ``"lanczos"``: Golub-Kahan-Lanczos bidiagonalization of G with full
  reorthogonalization, float64 products in a fixed order, O(n^2) operations
  for each step, within about 4e-16 of a float64 decomposition. The CUDA
  module and the CPU module (tenex._ext.network_deconvolution_cpu) evaluate
  the same operations in the same order, so the scale is the same bits on
  every GPU model, every CPU and any number of threads.
- ``"svd"``: the largest singular value of a full singular value
  decomposition (cuSOLVER gesvdj in float32 on a CUDA device, LAPACK on the
  CPU: the values of ``torch.linalg.matrix_norm(G, ord=2)``), O(n^3)
  operations. The float32 value
  differs from the float64 norm by 2e-5 to 2e-4 relative and between GPU
  models.
- ``"auto"`` (default): ``"lanczos"`` for every number of genes, on every
  device (the choice does not depend on the device or its memory).

Linear solve (``solve``):

- ``"library"`` (default, ``"auto"``): ``torch.linalg.solve`` (cuSOLVER
  getrf and cuBLAS trsm on a CUDA device, LAPACK on the CPU). Their kernels
  and summation orders differ between GPU models (and on the CPU between
  instruction sets and thread counts), so G_dir and the edges can differ in
  their last bits between GPU models, like the device-dependent default of
  TNX-HTE-C; on one GPU model they do not depend on the load.
- ``"fixed"``: LU factorization with partial pivoting and the two triangular
  solves in CUDA kernels of this module, with a fixed order of operations for
  every element (solve_fixed_reference of the module gives it on the host), so
  G_dir is the same bits on every GPU model and number of multiprocessors for
  a given scale (CUDA only).

Pin ``spectral_norm="lanczos", solve="fixed"`` for identical bits on every
GPU. On the CPU the Lanczos scale is the same as on the GPU, and the solve
follows LAPACK.

On a CUDA device the method holds the TE matrix and two n x n float32
buffers: the input of the singular value decomposition, later the LU factors
of I + G, and the right-hand side G, later G_dir. With ``"svd"`` the
cuSOLVER workspace of the decomposition (2 n^2 floats) comes on top of the
first two. The results of ``spectral_norm="svd", solve="library"`` equal those
of the PyTorch sequence
G = M.clone(); G.fill_diagonal_(0); G / (matrix_norm(G, 2) / 0.99);
solve(eye + G, G); fill_diagonal_(0); clamp(min=0); G_dir[M <= 0] = 0
bit for bit (reference_deconvolution, which also runs on the CPU).

The TE values outside the diagonal must be finite. ``deconvolve`` and the
method raise a ``ValueError`` that gives the number of NaN or infinite
entries, on every device and with every setting, before any computation. The
diagonal is not read. A matrix whose largest magnitude exceeds 2^96 is first
multiplied by a power of two, which leaves G unchanged and keeps its spectral
norm within the float32 range.
"""

import math
from dataclasses import dataclass
from numbers import Real
import threading
from pathlib import Path

import numpy as np
import torch

from tenex.inference import InferenceMethod, make_grn
from tenex.inference import check_sources
from tenex.inference.clr import _require_score_room
from tenex.inference.clr import _score_input
from tenex.inference.clr import clr_scores
from tenex.inference.clr import copied_bytes
from tenex.inference.clr import score_phases
from tenex.inference.fdr import check_fdr_options
from tenex.inference.fdr import threshold_scores
from tenex.inference.grn import GRN
from tenex._log import vprint
from tenex._warnings import warn
from tenex._memory_plan import blas_workspace_bytes
from tenex._memory_plan import device_reserved_bytes
from tenex._memory_plan import retries_out_of_memory
from tenex._device_copy import to_device
from tenex._device_calls import hold_for_call
from tenex._device_calls import holding_gpus
from tenex._device_calls import scoped

DEFAULT_ND_SCALE = 0.99
SPECTRAL_NORMS = ('auto', 'svd', 'lanczos')
SOLVES = ('auto', 'fixed', 'library')

# The Lanczos process stops when the residual of the largest Ritz pair is at most LANCZOS_TOL times the Ritz
# value (which then bounds the relative error of the spectral norm), or after LANCZOS_MAX_STEPS steps. On the TE
# matrices of mESC, skin, zebrafish (25,258 genes) and CeNGEN (22,469) 1e-12 takes 6 to 7 steps; the float64
# residual stops near 1e-14 on Gaussian random matrices (n = 6,000: 9.5e-15 after 170 steps), so 1e-12 keeps a 100-fold
# margin above it. LANCZOS_MAX_STEPS is twice the 155 steps of that matrix at 1e-12. When the Krylov space becomes
# invariant before that (a matrix with a few nonzero rows), the process ends with the norm of G on that space and
# residual 0.
LANCZOS_TOL = 1e-12
LANCZOS_MAX_STEPS = 300

# The rows of the right-hand side are permuted through a temporary buffer of at most this many float32 values (at
# least one row): None takes as many as the memory that the process can take on the device holds (at most the n^2
# values), an integer sets the number (tests of the blocks). The solution does not depend on it.
PERMUTE_BLOCK_FLOATS = None


def _permute_block(n, device):
    """The float32 values of the buffer of the row permutation of an n x n right-hand side on ``device``."""
    floats = _permute_floats(n, device)
    from tenex._memory_plan import record_pieces
    record_pieces("nd.permute_blocks", n * n, floats)
    return floats


def _permute_floats(n, device):
    if PERMUTE_BLOCK_FLOATS is not None:
        return min(PERMUTE_BLOCK_FLOATS, max(n, n * n // 8))
    from tenex._memory_plan import fitting_items
    from tenex._memory_plan import items
    from tenex._memory_plan import room
    if torch.device(device).type == 'cuda':
        # the buffer in the segments of the PyTorch allocator
        # (beside the int64 permutation that permute_rows copies to the device first)
        return max(n, fitting_items(n * n, lambda floats: (4 * floats,), room(device), held=(8 * n,), device=device))
    return max(n, items(n * n, 4, room(device), unknown=min(1 << 24, max(n, n * n // 8))))

_CPU_REQUIRED = ('spectral_norm_lanczos',)
_cpu_module = None

_REQUIRED = ('transposed_without_diagonal', 'gesvdj_singular_values', 'gesvdj_workspace',
             'deconvolution_system', 'permute_rows', 'mask_deconvolved', 'spectral_norm_lanczos',
             'lu_factor_fixed', 'lu_solve_fixed')
_module = None
_module_lock = threading.Lock()
# Whether the device sequence of "svd" equals reference_deconvolution with this PyTorch, for each device.
_SEQUENCE_CHECKED = {}


def native_module():
    """The CUDA extension of the method (AOT; the hook kernel_jit="1" builds it from tenex/csrc/network_deconvolution.cu)."""
    from tenex._device_calls import hold_pending
    hold_pending()                  # the first native work of a call takes its pending GPUs
    global _module
    if _module is None:
        with _module_lock:
            if _module is None:
                from tenex.kernels._loader import selected_aot
                module = selected_aot('network_deconvolution', _REQUIRED)
                if module is None:
                    from torch.utils.cpp_extension import load
                    src = Path(__file__).resolve().parent.parent / 'csrc' / 'network_deconvolution.cu'
                    # the flags of the AOT build: no contraction in the device code and in the host code
                    module = load('tenex_network_deconvolution', sources=[str(src)],
                                  extra_cuda_cflags=['-O3', '--fmad=false', '-Xcompiler', '-ffp-contract=off'],
                                  extra_cflags=['-O3', '-ffp-contract=off'],
                                  extra_ldflags=['-lcusolver'], verbose=False)
                    from tenex.kernels._loader import prepare_code
                    module = prepare_code(module)
                _module = module
    return _module


def _column_major(n, device):
    """An n x n float32 buffer in column-major order (the transpose of a row-major tensor)."""
    return torch.empty((n, n), device=device, dtype=torch.float32).t()


# The rows of a chunk of the column products of the native Lanczos norm (kLanczosChunkRows of
# tenex/csrc/network_deconvolution_lanczos.h) and the threads of a block of the cooperative panel kernel of
# lu_factor_fixed (kCoopThreads of tenex/csrc/network_deconvolution.cu): the sizes of their device tensors.
_LANCZOS_CHUNK_ROWS = 256
_COOP_THREADS = 256
_PANEL = 32


def _lanczos_sizes(n):
    """The device tensors (bytes) of the native Lanczos norm of an n x n matrix: the float64 Krylov bases V and U,
    w, h, a scalar and the partial sums of the row chunks."""
    steps = max(1, min(LANCZOS_MAX_STEPS, n))
    chunks = -(-n // _LANCZOS_CHUNK_ROWS)
    return (8 * (steps + 1) * n, 8 * steps * n, 8 * n, 8 * (steps + 1), 8, 8 * chunks * n)


def _getrf_workspace_bytes(n, device) -> int:
    """The bytes of the workspace of the LU factorization of torch.linalg.lu_factor_ex for an n x n float32 matrix
    on ``device`` (cusolverDnSgetrf_bufferSize on the cuSOLVER handle of PyTorch, through the native extension), 0
    when the native extension does not give it."""
    try:
        from tenex.native import _native_extension
        module = _native_extension()
    except ImportError:
        return 0
    if not hasattr(module, 'getrf_workspace_bytes'):
        return 0
    device = torch.device(device)
    index = device.index if device.index is not None else torch.cuda.current_device()
    return int(module.getrf_workspace_bytes(int(n), torch.float32, int(index)))


# The free memory outside the allocator that the first launches of the library kernels of the solve (the LU
# factorization of PyTorch and its two triangular solves, float32) take on a device, beside the tensors of the solve:
# one page. In the edge gate, at the capacity where the plan of a first call counted the solve and nothing more, the
# first launches failed and broke every later one of the process (the triangular solve with
# CUBLAS_STATUS_EXECUTION_FAILED on the RTX 2080 Ti, the LU factorization with "out of memory" and then "unknown error"
# on the RTX A5000), and one page more ran (benchmarks/kernel_code/readings/nd_cold_rows_sm*.jsonl). The room check of
# the solve counts it outside the segments of the allocator, like a stack reserve (require_room code), until the solve
# has run once on the device in the process (_LIBRARY_RAN), whatever its size.
_LIBRARY_CODE_BYTES = 2 << 20
_LIBRARY_RAN = set()            # (device index, routine, dtype) whose library kernels have run in this process


def _library_key(device):
    device = torch.device(device)
    index = device.index if device.index is not None else torch.cuda.current_device()
    return int(index), 'lu_solve', 'float32'


def _library_code_bytes(device) -> int:
    """The free memory that the first library launches of the solve take on ``device`` (_LIBRARY_CODE_BYTES; 0 once the
    solve has run there in this process)."""
    return 0 if _library_key(device) in _LIBRARY_RAN else _LIBRARY_CODE_BYTES


def _solve_sizes(n, device, solve):
    """The device tensors (bytes) of the solve of an n x n system on ``device``, in the order of their allocation:
    the norm and the divisor, the LU buffer and the right-hand side (n x n float32 each), the pivots and the info,
    the workspace of the LU factorization of PyTorch (solve='library', _getrf_workspace_bytes; the room check counts
    beside them the free memory of the first launches of the library kernels of the solve, _library_code_bytes) or the
    arrays of the panels of lu_factor_fixed (solve='fixed'), then the int64 permutation and one column of the buffer of
    the row permutation (its least block)."""
    sizes = (4, 4, 4 * n * n, 4 * n * n, 4 * n, 4)
    if solve == 'library':
        sizes += (_getrf_workspace_bytes(n, device),)
    if solve == 'fixed':
        props = torch.cuda.get_device_properties(device)
        per_sm = max(1, getattr(props, 'max_threads_per_multi_processor', 2048) // _COOP_THREADS)
        blocks = max(1, props.multi_processor_count * per_sm)        # (at most the resident blocks of the grid)
        sizes += (8 * blocks * _PANEL, 8 * blocks, 16 * blocks, 8 * _PANEL)
    return sizes + (8 * n, 4 * n)


def deconvolution_phases(n, device, solver, solve) -> tuple:
    """The device tensors (bytes, in the order of their allocation) of _deconvolve_device on an n x n matrix on a
    CUDA device besides the matrix, in phases whose tensors are held at one time: the spectral norm (the Lanczos
    process, or the column-major copy, the singular values and the gesvdj workspace of "svd"), then the solve."""
    n = int(n)
    if solver == 'svd':
        device = torch.device(device)
        index = device.index if device.index is not None else torch.cuda.current_device()
        lwork = int(native_module().gesvdj_workspace(n, int(index)))
        norm = (4 * n * n, 4 * n, 4, 4, 4, 4 * max(lwork, 1))
    else:
        norm = _lanczos_sizes(n)
    return (norm, _solve_sizes(n, device, solve))


# (thread, device index, stream) of the cuBLAS calls of this module after which PyTorch held its cuBLAS workspace
# (PyTorch keeps one workspace for each handle and stream, and a thread keeps its handle)
_BLAS_READY = set()


def _blas_key(device):
    # (the thread, the device and the stream, read without making a cuBLAS handle: current_blas_handle would make
    # one, outside the plan, when the thread has none; a thread that comes after another with its id may hold another
    # handle, whose workspace the triangular solve of _prepare_blas, before every solve, takes)
    device = torch.device(device)
    index = device.index if device.index is not None else torch.cuda.current_device()
    return threading.get_ident(), int(index), torch.cuda.current_stream(index).cuda_stream


def _blas_held(device) -> tuple:
    """(the bytes of the cuBLAS workspace,) when PyTorch may not hold it yet for the cuBLAS handle of this thread and
    the current stream of ``device`` (no cuBLAS call of this module ran on them), else ()."""
    return () if _blas_key(device) in _BLAS_READY else (blas_workspace_bytes(device),)


def _prepare_blas(device):
    """The cuBLAS workspace of PyTorch for the current stream of ``device`` taken before the n x n buffers of the
    solve: a triangular solve of one value before every solve, which takes it when no earlier cuBLAS call did or when
    PyTorch released it since (the CUDA graph trees of PyTorch release the workspaces), so that the plans of the
    solve count it as held. MemoryRefusal when it may not be held yet and does not fit."""
    from tenex._memory_plan import require_room
    from tenex._memory_plan import require_torch_blas_image
    # (the handle of PyTorch first, with its workspace for this stream and, under eager loading, the image of cuBLAS:
    # refused typed when the device cannot hold them, tenex._memory_plan.require_torch_blas_image; it notes them for
    # the call)
    made = require_torch_blas_image(device, 'network deconvolution', ('float32',))   # (float32 LU and solves)
    if made:
        _BLAS_READY.add(_blas_key(device))
    held = _blas_held(device)
    if held:
        require_room("the cuBLAS workspace of PyTorch", [held + (512, 512)], device,
                     detail=" (taken at the first cuBLAS call on a stream, for the triangular solves)")
    one = torch.ones((1, 1), device=device)
    torch.linalg.solve_triangular(one, one.clone(), upper=True)
    _BLAS_READY.add(_blas_key(device))
    if held:
        # (the handle and its workspace that the call made, the workspace in the segment that the allocator gives it:
        # memory that the call holds in its refusals, tenex._kernel_code)
        from tenex._kernel_code import note_call_held
        from tenex._memory_plan import _BLAS_HANDLE_BYTES
        from tenex._memory_plan import reserved_bytes
        index = torch.device(device).index
        index = index if index is not None else torch.cuda.current_device()
        handle = _BLAS_HANDLE_BYTES.get(tuple(torch.cuda.get_device_capability(index)), max(_BLAS_HANDLE_BYTES.values()))
        # (empty cache: the segment of the one workspace block, a count of memory that the call holds, not a plan)
        note_call_held(index, handle + reserved_bytes(int(held[0])))


def deconvolution_device_bytes(n, device, solver, solve, held=()) -> int:
    """The least device memory (bytes in the segments of the PyTorch allocator) of _deconvolve_device on an n x n
    matrix after the tensors of ``held`` bytes (deconvolution_phases), with the cuBLAS workspace of solve='library'
    when PyTorch may not hold it yet."""
    if solve == 'library':
        held = tuple(held) + _blas_held(device)
    return max(device_reserved_bytes(device, *held, *phase) for phase in deconvolution_phases(n, device, solver, solve))


def _require_deconvolution_room(n, device, solver, solve, held=(), clr=False, copy=False, blas=True):
    """MemoryRefusal before the work when the least device memory of the deconvolution (and of the CLR scores of its
    output with clr=True) does not fit the memory that the process can take on ``device`` as the allocator places it
    in its cache (tenex._memory_plan.require_room). The CLR scores of the column-major solution R read a row-major copy
    of it (made once, beside R), then the scores beside that copy (score_phases). ``blas``: count the cuBLAS workspace
    of solve='library' when PyTorch may not hold it yet (the check before the copy of the matrix leaves it to the check
    after _prepare_blas, which takes it or refuses it)."""
    from tenex._memory_plan import require_room
    if solve == 'library' and blas:
        held = tuple(held) + _blas_held(device)
    phases = [tuple(held) + phase for phase in deconvolution_phases(n, device, solver, solve)]
    if clr:
        extra = _blas_held(device) if solve == 'library' and blas else ()
        square = 4 * n * n
        phases.append(extra + (square, square))
        phases += [extra + (square,) + phase for phase in score_phases(n, 'fixed')]
    parts = 'the LU buffer and the solution (n x n float32 each)'
    library = _library_code_bytes(device) if solve == 'library' else 0
    if library:
        parts = f'{library:,} of them for the code of the library kernels of the solve, ' + parts
    if copy:
        parts += ' beside the float32 copy of the matrix'
    if clr:
        parts += ', then the row-major copy of the solution and its CLR scores'
    require_room(f"the network deconvolution of {n:,} genes", phases, device,
                 detail=f" ({parts}, spectral_norm={solver!r}, solve={solve!r})", code=library)


def _validate_nd_scale(value, name='scale'):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    if not 0 < value < 1 or not 0 < np.float32(value) < 1:
        raise ValueError(f"{name} must be strictly between 0 and 1 at float32 precision")
    return float(value)


def reference_deconvolution(matrix, norm=None, *, scale=DEFAULT_ND_SCALE, metal=False):
    """G_dir of the float32 ``matrix`` with the PyTorch sequence of the method (any device); norm: the spectral
    norm as a float32 tensor (default: matrix_norm(G, ord=2)); scale: the spectral norm of the scaled matrix."""
    scale = _validate_nd_scale(scale)
    n = matrix.shape[0]
    G = matrix.clone()
    G.fill_diagonal_(0)
    if norm is None:
        norm = torch.linalg.matrix_norm(G, ord=2)
    if norm > 0:
        G = G / (norm / scale)
    if metal:
        G = G.to("mps")
    eye = torch.eye(n, device=G.device, dtype=G.dtype)
    G_dir = torch.linalg.solve(eye + G, G)
    if metal:
        G_dir = G_dir.cpu()
    G_dir.fill_diagonal_(0)
    G_dir = G_dir.clamp(min=0)
    G_dir[matrix <= 0] = 0
    return G_dir


def cpu_module():
    """The CPU extension of the method (AOT; the hook kernel_jit="1" builds it from
    tenex/csrc/network_deconvolution_cpu.cpp)."""
    global _cpu_module
    if _cpu_module is None:
        with _module_lock:
            if _cpu_module is None:
                from tenex.kernels._loader import selected_aot
                module = selected_aot('network_deconvolution_cpu', _CPU_REQUIRED)
                if module is None:
                    from torch.utils.cpp_extension import load
                    src = Path(__file__).resolve().parent.parent / 'csrc' / 'network_deconvolution_cpu.cpp'
                    module = load('tenex_network_deconvolution_cpu', sources=[str(src)],
                                  extra_cflags=['-O3', '-ffp-contract=off'], verbose=False)
                _cpu_module = module
    return _cpu_module


def lanczos_norm(matrix):
    """(sigma, steps, relative residual) of the Lanczos spectral norm of ``matrix`` without its diagonal (float32, row-major,
    CUDA or CPU): the same bits on both."""
    matrix = matrix.contiguous()
    if matrix.device.type == 'cuda':
        with torch.cuda.device(matrix.device):
            return native_module().spectral_norm_lanczos(matrix, LANCZOS_TOL, LANCZOS_MAX_STEPS)
    return cpu_module().spectral_norm_lanczos(matrix, LANCZOS_TOL, LANCZOS_MAX_STEPS)


def _check_lanczos(steps, residual):
    if not residual <= LANCZOS_TOL:
        warn(f"network deconvolution: the Lanczos spectral norm stopped after {steps} steps with "
             f"relative residual {residual:.2e} (tolerance {LANCZOS_TOL:g})", RuntimeWarning)


def _choose(spectral_norm, n, device):
    """The spectral norm of a request: 'auto' is 'lanczos' on every device and for every n."""
    if spectral_norm not in SPECTRAL_NORMS:
        raise ValueError(f"spectral_norm must be one of {SPECTRAL_NORMS}, got {spectral_norm!r}")
    return 'lanczos' if spectral_norm == 'auto' else spectral_norm


def _choose_solve(solve, device):
    if solve not in SOLVES:
        raise ValueError(f"solve must be one of {SOLVES}, got {solve!r}")
    if device.type != 'cuda':
        if solve == 'fixed':
            raise ValueError("solve='fixed' requires a CUDA device")
        return 'library'
    return 'fixed' if solve == 'fixed' else 'library'


def _sequence_applies(n):
    """Whether the device sequence of "svd" makes the library calls of reference_deconvolution: PyTorch takes
    other cuSOLVER and cuBLAS routines up to 32 genes and when cuSOLVER is the preferred library of lu_solve."""
    if n <= 32:
        return False
    if torch.backends.cuda.preferred_linalg_library() == torch._C._LinalgBackend.Cusolver:
        return False
    return True


_SEQUENCE_SEED = 0          # (the random matrix of the self-check of the device sequence)


def _sequence_checked(device):
    """Once for each device: the device sequence of "svd" equals reference_deconvolution on a 96 x 96 matrix."""
    key = (device.type, device.index)
    if key not in _SEQUENCE_CHECKED:
        g = torch.Generator(device='cpu').manual_seed(_SEQUENCE_SEED)
        M = torch.rand(96, 96, generator=g)
        M[torch.rand(96, 96, generator=g) < 0.25] = 0.0
        M = M.to(device)
        same = torch.equal(_deconvolve_device(M, 'svd'), reference_deconvolution(M))
        if not same:
            warn("network deconvolution: the device sequence differs from the PyTorch reference with this "
                 "PyTorch build; spectral_norm='svd' uses the reference sequence (more device memory)",
                 RuntimeWarning)
        _SEQUENCE_CHECKED[key] = same
    return _SEQUENCE_CHECKED[key]


def _svd_scale(module, M, buffer):
    """matrix_norm(G, ord=2) of G = M without its diagonal: gesvdj on the column-major copy in buffer (destroyed)."""
    n = M.shape[0]
    module.transposed_without_diagonal(M, buffer)
    S, info = module.gesvdj_singular_values(buffer, 1)
    info = int(info)
    if info == 0:
        return S.amax(-1)
    if info == n + 1:
        # gesvdj did not converge: PyTorch falls back to gesvd on a copy of G.
        del S
        G = M.clone()
        G.fill_diagonal_(0)
        return torch.linalg.matrix_norm(G, ord=2)
    raise RuntimeError(f"network deconvolution: gesvdj returned info {info}")


def _deconvolve_device(M, solver, solve='library', *, scale=DEFAULT_ND_SCALE):
    """G_dir of the row-major float32 CUDA matrix M (column-major), three n x n matrices of device memory."""
    n = M.shape[0]
    # (the LU buffer and the solution in one piece: the least unit of the stage, which does not split)
    from tenex._memory_plan import record_unit
    record_unit("nd.deconvolution")
    module = native_module()
    if solve == 'library':
        _prepare_blas(M.device)
    _require_deconvolution_room(n, M.device, solver, solve)
    if solver == 'svd':
        buffer = _column_major(n, M.device)
        norm = _svd_scale(module, M, buffer)
    else:
        sigma, steps, residual = module.spectral_norm_lanczos(M, LANCZOS_TOL, LANCZOS_MAX_STEPS)
        vprint(f"[TENEX] inference(nd): Lanczos spectral norm {sigma:.10g} after {steps} steps "
               f"(relative residual {residual:.2e})")
        _check_lanczos(steps, residual)
        norm = torch.tensor(sigma, dtype=torch.float32, device=M.device)
        buffer = _column_major(n, M.device)
    divisor = norm / scale if norm > 0 else None
    R = _column_major(n, M.device)
    module.deconvolution_system(M, divisor, buffer, R)
    if solve == 'fixed':
        # LU factors in place of I + G and X in place of G, in the fixed order of the module
        pivots, info = module.lu_factor_fixed(buffer)
        if int(info) != 0:
            raise RuntimeError("network deconvolution: I + G is singular (zero pivot in column "
                               f"{int(info)}); the solve failed")
        module.lu_solve_fixed(buffer, pivots, R, _permute_block(n, M.device))
        del buffer, pivots, info
        R.clamp_(min=0)
        module.mask_deconvolved(M, R)
        return R
    pivots = torch.empty(n, dtype=torch.int32, device=M.device)
    info = torch.empty((), dtype=torch.int32, device=M.device)
    # The calls of torch.linalg.solve(I + G, G) without its copies: the LU factors in place of I + G, the rows
    # of G permuted in place, and the two triangular solves in place.
    torch.linalg.lu_factor_ex(buffer, out=(buffer, pivots, info))
    torch._linalg_check_errors(info, 'torch.linalg.solve', is_matrix=True)
    module.permute_rows(R, pivots, _permute_block(n, M.device))
    torch.linalg.solve_triangular(buffer, R, upper=False, left=True, unitriangular=True, out=R)
    torch.linalg.solve_triangular(buffer, R, upper=True, out=R)
    _LIBRARY_RAN.add(_library_key(M.device))     # (the library kernels of the solve have run on the device)
    del buffer
    R.clamp_(min=0)
    module.mask_deconvolved(M, R)
    return R


def _require_finite(M):
    """ValueError when an entry of M outside the diagonal is NaN or infinite (the method does not read the diagonal).

    A sum with a NaN or infinite term is not finite, so one reduction passes a matrix of finite values. The entries
    are counted only when the sum is not finite, which a non-finite diagonal or an overflow of the float32 sum also
    causes; the matrix passes when the count is zero."""
    if bool(torch.isfinite(M.sum())):
        return
    not_finite = ~torch.isfinite(M)
    not_finite.fill_diagonal_(False)
    count = int(not_finite.sum())
    if count:
        n = M.shape[0]
        raise ValueError("network deconvolution needs finite TE values; entries outside the diagonal that are NaN "
                         f"or infinite: {count} of {n * (n - 1)}")


def _norm_in_float32_range(M):
    """M, or M times a power of two that brings its largest magnitude below 2^64 when it exceeds 2^96.
    G = M / (spectral norm / 0.99) is the same for both (the scaling is exact in floating point), and the spectral
    norm (at most n times the largest magnitude, n < 2^31) then stays below the float32 maximum, which the norm of
    M itself can exceed (G was zero)."""
    if M.numel() == 0:
        return M
    low, high = torch.aminmax(M)
    largest = max(abs(float(low)), abs(float(high)))
    if not largest > 2.0 ** 96:
        return M
    _, exponent = math.frexp(largest)
    return M * (2.0 ** (64 - exponent))


@holding_gpus
def deconvolve(matrix, spectral_norm='auto', solve='auto', *, scale=DEFAULT_ND_SCALE, metal=False):
    """G_dir of the float32 TE ``matrix`` (a tensor on its device); see the module docstring. scale: the spectral
    norm of the scaled matrix (0.99 by default).

    Raises ValueError when an entry of ``matrix`` outside the diagonal is NaN or infinite."""
    scale = _validate_nd_scale(scale)
    n = matrix.shape[0]
    solver = _choose(spectral_norm, n, matrix.device)
    solve = _choose_solve(solve, matrix.device)
    _require_finite(matrix)
    matrix = _norm_in_float32_range(matrix)
    vprint(f"[TENEX] inference(nd): spectral norm by {solver}, {solve} solve (n = {n})")
    if matrix.device.type != 'cuda':
        if solver == 'lanczos':
            sigma, steps, residual = lanczos_norm(matrix)
            vprint(f"[TENEX] inference(nd): Lanczos spectral norm {sigma:.10g} after {steps} steps "
                   f"(relative residual {residual:.2e})")
            _check_lanczos(steps, residual)
            return reference_deconvolution(matrix, torch.tensor(sigma, dtype=torch.float32), scale=scale, metal=metal)
        return reference_deconvolution(matrix, scale=scale, metal=metal)
    if solve == 'library' and solver == 'svd':
        # (the cuSOLVER handle of PyTorch that the reference sequence makes: refused before it is made when the device
        # cannot hold it, tenex/csrc/solver_handle_room.h)
        index = matrix.device.index if matrix.device.index is not None else torch.cuda.current_device()
        module = native_module()
        if hasattr(module, 'require_torch_solver_handle_room'):
            module.require_torch_solver_handle_room(int(index))
        if not (_sequence_applies(n) and _sequence_checked(matrix.device)):
            out = reference_deconvolution(matrix, scale=scale)
            if hasattr(module, 'note_torch_solver_handle'):
                module.note_torch_solver_handle(int(index))
            return out
    with torch.cuda.device(matrix.device):
        return _deconvolve_device(matrix.contiguous(), solver, solve, scale=scale)


@dataclass(frozen=True)
class NetworkDeconvolution:
    """Directed ND on a score matrix or on the weighted edges of a GRN.

    Both transforms reuse the native ND solver. ``scale`` sets the spectral
    norm of the scaled matrix. Smaller values weaken the indirect-path
    correction. Matrix input stays on its device by default. NumPy arrays
    and GRNs default to the CPU.
    """

    spectral_norm: str = 'auto'
    solve: str = 'auto'
    scale: float = DEFAULT_ND_SCALE

    def __post_init__(self):
        if self.spectral_norm not in SPECTRAL_NORMS:
            raise ValueError(f"spectral_norm must be one of {SPECTRAL_NORMS}; got {self.spectral_norm!r}")
        if self.solve not in SOLVES:
            raise ValueError(f"solve must be one of {SOLVES}; got {self.solve!r}")
        object.__setattr__(self, 'scale', _validate_nd_scale(self.scale))

    @scoped
    def transform_scores(self, scores, *, device=None):
        """Return a float32 tensor of directed ND scores for a square matrix."""
        shape = tuple(scores.shape) if hasattr(scores, "shape") else np.shape(scores)
        if len(shape) != 2 or shape[0] != shape[1]:
            raise ValueError("network deconvolution requires a square edge-score matrix")
        # the GPUs of the call (its device and the GPU of the scores) from here, after the checks, to its end
        hold_for_call([device] + ([scores.device] if isinstance(scores, torch.Tensor) and scores.is_cuda else []))
        # (scores of another GPU come through the host: tenex._device_copy)
        matrix = (to_device(scores, device, torch.float32) if device is not None
                  else torch.as_tensor(scores, dtype=torch.float32)).detach()
        if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
            raise ValueError("network deconvolution requires a square edge-score matrix")
        _choose_solve(self.solve, matrix.device)
        if not bool(torch.isfinite(matrix).all()):
            raise ValueError("network deconvolution requires finite edge scores")
        if matrix.numel() == 0:
            return matrix.clone()
        return deconvolve(matrix, self.spectral_norm, self.solve, scale=self.scale)

    @scoped
    def transform_grn(self, grn: GRN, *, device=None) -> GRN:
        """Return a new GRN with the original directed pairs and ND weights."""
        if not isinstance(grn, GRN):
            raise TypeError("transform_grn requires a GRN")
        pairs = grn.pairs.detach().cpu().numpy() if isinstance(grn.pairs, torch.Tensor) else np.asarray(grn.pairs)
        weights = (
            grn.edge_scores.detach().cpu().numpy().astype(np.float32, copy=False)
            if isinstance(grn.edge_scores, torch.Tensor)
            else np.asarray(grn.edge_scores, dtype=np.float32)
        )
        if (weights.ndim != 1 or pairs.shape != (weights.size, 2)
                or not np.issubdtype(pairs.dtype, np.integer) or np.any(pairs < 0)):
            raise ValueError("GRN must have two nonnegative indices and one score per edge")
        if not np.isfinite(weights).all():
            raise ValueError("network deconvolution requires finite edge scores")
        dev = torch.device('cpu' if device is None else device)
        _choose_solve(self.solve, dev)
        hold_for_call([dev])            # the GPU of the call from here, after the checks, to its end
        if not len(weights):
            return grn.with_scores(torch.empty((0,), dtype=torch.float32, device=grn.device))
        # Nodes incident to no selected edge add only zero rows and columns.
        # Compress their indices before creating the dense solver input.
        nodes, inverse = np.unique(pairs.reshape(-1), return_inverse=True)
        edge_indices = inverse.reshape(-1, 2)
        if np.unique(edge_indices[:, 0] * nodes.size + edge_indices[:, 1]).size != len(weights):
            raise ValueError("network deconvolution requires unique directed edges")
        src, dst = torch.as_tensor(edge_indices.T.copy(), device=dev)
        matrix = torch.zeros((nodes.size, nodes.size), dtype=torch.float32, device=dev)
        matrix[src, dst] = torch.as_tensor(weights, device=dev)
        scores = deconvolve(matrix, self.spectral_norm, self.solve, scale=self.scale)
        return grn.with_scores(scores[src, dst].to(device=grn.device, dtype=torch.float32))


def _resolve_deconvolution(value):
    if value is False:
        return None
    if value is True:
        return NetworkDeconvolution()
    if isinstance(value, NetworkDeconvolution):
        return value
    raise TypeError("deconvolve must be a bool or a NetworkDeconvolution instance")


# The options of NDMethod.infer (NetWeaver.infer('nd')): the thresholding options of the 'fdr' method, the fields of
# NetworkDeconvolution and clr (CLR scores of the deconvolved matrix).
_ND_OPTIONS = frozenset({'fdr', 'top_k', 'sources', 'spectral_norm', 'solve', 'scale', 'clr'})


class NDMethod(InferenceMethod):

    @property
    def name(self) -> str:
        return 'nd'

    @holding_gpus
    @retries_out_of_memory
    def infer(self, te_matrix, variable_names, device, **kwargs):
        from tenex._kernel_code import call_code_window
        return call_code_window(self._infer)(te_matrix, variable_names, device, **kwargs)

    def _infer(self, te_matrix, variable_names, device, **kwargs):
        unknown = set(kwargs) - _ND_OPTIONS
        if unknown:
            raise TypeError(f"unknown options of the 'nd' method: {sorted(unknown)} (options: {sorted(_ND_OPTIONS)})")
        # the thresholding options of the 'fdr' method, with its checks, before any score is computed
        fdr, top_k = check_fdr_options(kwargs.get('fdr', 0.01), kwargs.get('top_k', 0))
        sources = kwargs.get('sources', None)
        spectral_norm = kwargs.get('spectral_norm', 'auto')
        solve = kwargs.get('solve', 'auto')
        scale = _validate_nd_scale(kwargs.get('scale', DEFAULT_ND_SCALE))
        clr = kwargs.get('clr', False)
        if not isinstance(clr, bool):
            raise TypeError('clr must be a bool')
        check_sources(variable_names, sources)      # before any score is computed
        hold_for_call([device])                     # the call holds its GPUs before any device work
        if device.type == 'cuda':
            # (the first uses of the call, stated by every refusal until it reaches them: the code of its extensions,
            # the cuBLAS handle of PyTorch of the library solve and the cuSOLVER handle, with the images that eager
            # loading loads with them)
            from tenex._kernel_code import declare_first_use
            library = _choose_solve(solve, device) == 'library'
            svd = _choose(spectral_norm, int(np.shape(te_matrix)[0]), device) == 'svd'
            # (the native pipeline only for the workspace of the LU factorization of the library solve)
            declare_first_use([device], ('native_pipeline', 'network_deconvolution') if library else
                              ('network_deconvolution',),
                              blas='torch' if library else None, blas_products=('float32',),
                              solver='torch' if library else ('own' if svd else None))
            n = int(np.shape(te_matrix)[0])
            copied = copied_bytes(te_matrix, device)
            _require_deconvolution_room(n, device, _choose(spectral_norm, n, device), _choose_solve(solve, device),
                                        held=(copied,), clr=clr, copy=bool(copied), blas=False)

        M = _score_input(te_matrix, device)
        # Directed network deconvolution: keep the asymmetric TE matrix rather than
        # symmetrizing it, so opposite directions retain their distinct scores.
        # Model: G_obs = G_dir + G_dir^2 + ... = G_dir (I - G_dir)^{-1}, hence
        # G_dir = (I + G_obs)^{-1} G_obs, which stays valid for a nonsymmetric G_obs.
        # The spectral norm scale keeps the spectral radius below 1 (the largest
        # singular value bounds it for a nonsymmetric matrix), so the series converges.
        scores = deconvolve(M, spectral_norm, solve, scale=scale)
        del M
        if clr:
            if scores.is_cuda:
                # The solution is column-major: one row-major copy of it, which the CLR statistics and scores read in
                # place. The copy is checked beside the solution, then the solution is released, and the scores are
                # checked beside the copy in the cache as the release left it (the scores take the block of the
                # solution).
                if not scores.is_contiguous():
                    from tenex._memory_plan import require_room
                    n_scores = int(scores.shape[0])
                    require_room(f"the row-major copy of the network deconvolution of {n_scores:,} genes",
                                 [(4 * scores.numel(),)], scores.device, detail=" (for its CLR scores)")
                    scores = scores.contiguous()
                _require_score_room(scores, scores.device, 'fixed')
            scores = clr_scores(scores)

        # Threshold on the device (FDR) or on the host copy (top-k).
        te_cut, pairs_cut = threshold_scores(scores, variable_names, sources, fdr=fdr, top_k=top_k)
        del scores
        grn = make_grn(variable_names, pairs_cut, te_cut)
        vprint(f"[TENEX] inference(nd): {len(grn)} links")
        return grn

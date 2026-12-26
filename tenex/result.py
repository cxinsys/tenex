"""
TransferEntropyResult — rich result object from TransferEntropyEngine.compute().

Wraps the (n, n) TE matrix with metadata needed for downstream analysis
(NetWeaver, POINT, etc.). Behaves like a numpy array via __array__,
__getitem__, and attribute delegation.

The native backend leaves its outputs in device memory. The NumPy arrays
(``matrix``, ``bins``, ``partial_correlation``, ``p_values``) are then
copied from the device on first access, with the same values, type and
layout, and kept. The device copies are available without a transfer through
``matrix_device`` and ``bins_device`` (torch tensors), DLPack
(``torch.from_dlpack(result)``, ``cupy.from_dlpack(result)``) and the
inference methods that run on the device.
"""

import numpy as np

from tenex._dtype import host_array
from tenex._dtype import host_indices
from tenex._dtype import output_precision


def _is_device_array(value) -> bool:
    """True for a device-resident output."""
    if value is None or isinstance(value, np.ndarray):
        return False
    try:
        import torch
    except ImportError:  # pragma: no cover - torch is a dependency
        return False
    return isinstance(value, torch.Tensor) and value.device.type in ("cuda", "mps")


_HOST_COPY_PIECE = 32 << 20     # bytes of a page-locked piece of a large host copy
_HOST_COPY_THREADS = 8          # host threads that write the pieces of a large host copy
_HOST_COPY_MIN = 256 << 20      # outputs of at least these bytes are copied in pieces


def _to_host(value):
    """The NumPy copy of a device output (same values, dtype and layout). A large output goes to the host in
    page-locked pieces whose writes into the new array (page faults of its first touch included) run on several host
    threads while the device copies the next piece. A host array is returned as it is."""
    if isinstance(value, np.ndarray):
        return value
    import torch
    if value.dtype == getattr(torch, "uint16", None):
        # NumPy has uint16; the copy goes through the signed view of the same bits.
        return _to_host(value.view(torch.int16)).view(np.uint16)
    nbytes = value.numel() * value.element_size()
    if not value.is_cuda or nbytes < _HOST_COPY_MIN or value.dim() == 0 or not value.is_contiguous():
        return value.cpu().numpy()
    from tenex._worker_pool import ThreadPoolExecutor
    flat = value.reshape(-1)
    out = np.empty(value.numel(), dtype=torch.empty(0, dtype=value.dtype).numpy().dtype)
    per = max(1, _HOST_COPY_PIECE // value.element_size())
    n_pieces = 2 * _HOST_COPY_THREADS
    pieces = [torch.empty(per, dtype=value.dtype, pin_memory=True) for _ in range(min(n_pieces, -(-flat.numel() // per)))]
    free = list(range(len(pieces)))
    futures = {}

    def put(k, a, b):
        out[a:b] = pieces[k][:b - a].numpy()
        return k

    with ThreadPoolExecutor(max_workers=_HOST_COPY_THREADS) as pool:
        for a in range(0, flat.numel(), per):
            b = min(flat.numel(), a + per)
            if not free:                           # wait for the oldest piece in flight
                oldest = min(futures)
                free.append(futures.pop(oldest).result())
            k = free.pop()
            pieces[k][:b - a].copy_(flat[a:b])
            futures[a] = pool.submit(put, k, a, b)
        for f in futures.values():
            f.result()
    return out.reshape(tuple(value.shape))


class _Resident:
    """One output held in device memory, in host memory, or both.

    The host array is made from the device copy on first use and kept. Values
    assigned by the caller replace both copies.
    """

    __slots__ = ('host', 'device')

    def __init__(self, value=None):
        self.host = None
        self.device = None
        self.set(value)

    def set(self, value):
        if _is_device_array(value):
            self.host, self.device = None, value
        else:
            self.host, self.device = value, None

    def get(self):
        if self.host is None and self.device is not None:
            self.host = _to_host(self.device)
        return self.host

    def export(self, precision):
        if precision is None:
            return self.get()
        return host_array(self.host if self.host is not None else self.device, precision)

    def release_device(self):
        if self.device is not None:
            self.get()
            self.device = None

    def restore_bytes(self) -> int:
        """The bytes that restore_device puts on the device (0 when there is nothing to restore)."""
        return self.host.nbytes if self.device is None and self.host is not None else 0

    def restore_device(self, device):
        """Make the device copy again from the host copy (same values, dtype and layout)."""
        if self.device is not None or self.host is None:
            return
        import torch
        host = self.host
        if host.dtype == np.uint16:
            # torch.uint16 exists from PyTorch 2.3; older versions take the values as int32
            uint16 = getattr(torch, "uint16", None)
            self.device = (torch.from_numpy(host.view(np.int16)).to(device).view(uint16) if uint16 is not None
                           else torch.from_numpy(host.astype(np.int32)).to(device))
        else:
            self.device = torch.from_numpy(host).to(device)

    # A pickled (or deep-copied) output is its host copy.
    def __getstate__(self):
        return (self.get(), None)

    def __setstate__(self, state):
        self.host, self.device = state


class PairBlock:
    """The TE of the computed pairs of a run with sources, in device memory: ``values`` (float32, s (n - 1))
    in the pair order of build_pairs (the sources in ``src_idx`` order, the targets ascending without the
    source), ``src_idx`` (int64 NumPy array) and ``n``. The inference methods that read pair values (FDR)
    take them in place; the others read the (n, n) matrix."""

    __slots__ = ('values', 'src_idx', 'n')

    def __init__(self, values, src_idx, n):
        self.values = values
        self.src_idx = np.asarray(src_idx, dtype=np.int64)
        self.n = int(n)

    @property
    def device(self):
        return self.values.device

    @property
    def shape(self):
        return (self.n, self.n)

    def _row_mask(self, xp, device=None):
        s = len(self.src_idx)
        if xp is np:
            keep = np.ones((s, self.n), dtype=bool)
            keep[np.arange(s), self.src_idx] = False
            return keep
        import torch
        keep = torch.ones((s, self.n), dtype=torch.bool, device=device)
        keep[torch.arange(s, device=device), torch.as_tensor(self.src_idx, device=device)] = False
        return keep

    def to_host(self, precision=None):
        """Assemble the dense host output directly at its requested precision."""
        values = _to_host(self.values) if precision is None else host_array(self.values, precision)
        rows = np.zeros((len(self.src_idx), self.n), dtype=values.dtype)
        rows[self._row_mask(np)] = values
        matrix = np.zeros((self.n, self.n), dtype=values.dtype)
        matrix[self.src_idx] = rows
        return matrix

    def to_device(self):
        """The (n, n) float32 matrix on the device of the values."""
        import torch
        device = self.values.device
        rows = torch.zeros((len(self.src_idx), self.n), dtype=torch.float32, device=device)
        rows[self._row_mask(torch, device)] = self.values
        matrix = torch.zeros((self.n, self.n), dtype=torch.float32, device=device)
        matrix[torch.as_tensor(self.src_idx, device=device)] = rows
        return matrix


class _PairRows(_Resident):
    """The TE matrix of a run with sources (s < n) held as the values of its computed pairs (PairBlock) in
    device memory: 4 s (n - 1) bytes instead of 4 n^2. The (n, n) matrix is made on first use, on the host
    (``matrix``) or on the device (``matrix_device``), with the values of the assembled matrix."""

    __slots__ = ('pairs', 'layout')

    def __init__(self, pairs):
        super().__init__(None)
        self.pairs = pairs
        # the sources and the gene count of the pairs, kept after a release so that a restore makes the pair
        # values again, not the (n, n) matrix
        self.layout = (pairs.src_idx, pairs.n)

    def set(self, value):
        self.pairs = None
        self.layout = None
        super().set(value)

    def restore_bytes(self) -> int:
        if self.layout is None:
            return super().restore_bytes()
        if self.device is not None or self.pairs is not None or self.host is None:
            return 0
        return 4 * len(self.layout[0]) * (self.layout[1] - 1)

    def restore_device(self, device):
        """The pair values on the device again after release_device (a PairBlock of 4 s (n - 1) bytes, the values
        of the pairs in the host copy of the matrix), not the (n, n) matrix."""
        if self.layout is None:
            return super().restore_device(device)
        if self.device is not None or self.pairs is not None or self.host is None:
            return
        import torch
        block = PairBlock(None, *self.layout)
        values = np.ascontiguousarray(self.host[block.src_idx][block._row_mask(np)])
        block.values = torch.from_numpy(values).to(device)
        self.pairs = block

    def get(self):
        if self.host is None and self.pairs is not None:
            self.host = self.pairs.to_host()
        return super().get()

    def export(self, precision):
        if precision is not None and self.host is None and self.pairs is not None:
            return self.pairs.to_host(precision)
        return super().export(precision)

    def materialize_device(self):
        """The (n, n) device matrix, made from the pairs on first use."""
        if self.device is None and self.pairs is not None:
            self.device = self.pairs.to_device()
        return self.device

    def resident(self):
        """The device-resident TE without making the (n, n) matrix: the device matrix, else the pairs."""
        if self.device is not None:
            return self.device
        return self.pairs

    def release_device(self):
        self.get()
        self.pairs = None
        super().release_device()

    def __reduce__(self):
        return (_Resident, (self.get(),))


class TransferEntropyResult:
    """
    Result of TransferEntropyEngine.compute().

    Attributes
    ----------
    matrix         : (n, n) ndarray — pairwise TE values (float32 by default, copied from the
                     device on first access when the result is device-resident).
    matrix_device  : the TE matrix as a CUDA or MPS torch tensor, or None.
    bins_device    : the bins as a CUDA torch tensor, or None.
    variable_names : (n,) str ndarray — variable (e.g. gene) names.
    bins           : (n, T, K) ndarray — discretized bin arrays (uint8/int16/int32).
    n_bins         : (n,) int32 ndarray — number of distinct bins of each variable.
    bin_max        : int — largest number of bins of a variable in the TE
                     computation, after coarsening or a bin limit (a count;
                     the bins of a variable are 0 to bin_max - 1 at most).
    bin_max_alg    : int — largest number of bins of a variable set by the
                     binning algorithm, without a limit (b_max^alg).
    bin_max_dev    : int or None — the largest number of bins for which every
                     gene pair fits the shared memory of one block of the GPU
                     (b_max^dev), the limit of the coarsening of TNX-HTE-C;
                     None on the CPU and for density='gaussian'.
    bin_max_fix    : int or None — bin_max_fix of the call (b_max^fix), or None.
    coarsening     : bool or None — coarsening of the call (density='histogram'):
                     with bin_max_fix the four modes read back as TNX-HTE-C
                     (True, no bin_max_fix), TNX-HTE-CB<k> (True, k), TNX-HTE-NC
                     (False, no bin_max_fix) and TNX-HTE-NCB<k> (False, k);
                     None for density='gaussian'.
    tau             : int — time lag used for TE computation.
    segments       : (n_series,) int64 ndarray or None — the first sample of
                     each series of a histogram TE of several series (a
                     list of series or the 3-D layout), whose lag pairs lie
                     within one series, or None for one series. bins holds
                     the bins of all samples in the order of the series.
    kernel         : str — name of the kernel used, or for the native backend the
                     kernel that the 'torch' backend selects for the same data.
    timings        : dict | None — phase-level timing breakdown (if profile=True).
    backend        : str — 'native' or 'torch', the implementation that computed
                     the matrix.
    accelerator    : str or None — 'cpu', 'cuda', 'metal' or 'mps', where engine.compute() computed
                     the matrix (None for a result built by hand). NetWeaver
                     analyses a result computed on the CPU on the CPU unless a
                     device is requested.
    backend_reason : str or None — why backend='torch' computed the matrix: the
                     settings that need it (for example "kernel='Full-SMEM'" or
                     "binning_backend='numpy'"), or "backend='torch' was
                     requested"; None for the native backend.
    density        : str — how the probability distributions behind TE were
                     estimated: 'histogram' (histogram counts, FSBW-L) or
                     'gaussian' (a linear Gaussian model).
    history        : int — own lags of the target (density='gaussian').
    partial_correlation : (n, n) ndarray or None — signed partial
                     correlation of each pair (density='gaussian'); its sign
                     separates activation-like from repression-like links.
                     Float64 by default.
    p_values       : (n, n) float64 ndarray or None, the analytic p-value: the
                     two-sided t test of the partial correlation (the F test of
                     R for several source lags) at the effective number of
                     samples n_samples / f, with f the Bartlett factor of the
                     residual of the target and the source series given the
                     conditions and the Satterthwaite degrees of freedom of f
                     (docs/compute.md); at least 2^-149, the smallest positive
                     float32 (density='gaussian').
    n_samples      : int — samples pooled over the segments (density='gaussian',
                     and a histogram TE of several series, else 0).
    pairs_above_bound : int or None, the pairs whose p-value is 1 because their index tail_factor(source) x
                     tail_factor(target) / n_samples is above gaussian_te.heavy_tail_bound of the computed pairs
                     (density='gaussian' with p-values). With conditions the factors are those of the series
                     given the conditions, one factor for each role.
    condition_names: list[str] or None — names of the conditions given as a dict (density='gaussian').
    condition_sources: dict or None — for each condition that TENEX computed ('log_total_counts'), where its values
                     came from, for example "adata.obs['total_counts']" (density='gaussian').
    history_step   : int — steps between the own lags (density='gaussian').
    source_lags    : tuple[int] or None — lags of the source block (density='gaussian').
    """

    __slots__ = (
        '_matrix', 'variable_names', '_bins', 'n_bins',
        'bin_max', 'bin_max_alg', 'bin_max_dev', 'bin_max_fix', 'coarsening', 'tau', 'kernel', 'timings', 'sources',
        'backend', 'density', 'history', '_partial_correlation', '_p_values', 'n_samples', 'path_choice',
        'condition_names', 'history_step', 'source_lags', 'condition_sources', 'backend_reason',
        'accelerator',
        '_pairs_above_bound', 'segments',
    )

    def __init__(
        self,
        matrix: np.ndarray,
        variable_names: np.ndarray,
        bins: np.ndarray | None = None,
        n_bins: np.ndarray | None = None,
        bin_max: int = 0,
        tau: int = 1,
        kernel: str = '',
        timings: dict | None = None,
        sources: np.ndarray | None = None,
        backend: str = 'native',
        bin_max_alg: int | None = None,
        bin_max_dev: int | None = None,
        bin_max_fix: int | None = None,
        coarsening: bool | None = None,
        density: str = 'histogram',
        history: int = 1,
        partial_correlation: np.ndarray | None = None,
        p_values: np.ndarray | None = None,
        n_samples: int = 0,
        path_choice: dict | None = None,
        condition_names: list | None = None,
        history_step: int = 1,
        source_lags: tuple | None = None,
        condition_sources: dict | None = None,
        backend_reason: str | None = None,
        accelerator: str | None = None,
        pairs_above_bound: int | None = None,
        segments: np.ndarray | None = None,
    ):
        self._matrix = _Resident(matrix)
        self.variable_names = np.asarray(variable_names)
        self._bins = _Resident(bins)
        self.n_bins = n_bins
        self.bin_max = bin_max
        self.bin_max_alg = bin_max if bin_max_alg is None else bin_max_alg
        self.bin_max_dev = bin_max_dev
        self.bin_max_fix = bin_max_fix
        self.coarsening = coarsening
        self.tau = tau
        self.kernel = kernel
        self.timings = timings
        # density='gaussian' on a GPU: the GEMM path, GPU count and split taken, the table prior, the predicted
        # seconds of every candidate path and the reason for the choice
        self.path_choice = path_choice
        # Source (TF) filter used for this computation, if any. Only the
        # (source -> target) entries were computed; the rest of the matrix is
        # structurally zero. Downstream inference uses this to restrict its
        # null distribution and BH correction to the computed pairs.
        self.sources = sources
        self.backend = backend
        self.backend_reason = backend_reason
        self.accelerator = accelerator
        self.density = density
        self.history = history
        self._partial_correlation = _Resident(partial_correlation)
        self._p_values = _Resident(p_values)
        self.n_samples = n_samples
        self.condition_names = condition_names
        self.history_step = history_step
        self.source_lags = source_lags
        self.condition_sources = condition_sources
        self._pairs_above_bound = pairs_above_bound
        self.segments = segments

    @property
    def pairs_above_bound(self):
        """Pairs whose p-value is 1 by the rule of heavy tails (density='gaussian' with p-values), else None."""
        return getattr(self, '_pairs_above_bound', None)

    @property
    def gemm_precision(self):
        """The accuracy level that the source x target products of density='gaussian' took: 'float64', 'float32' or
        'float16' (path_choice['precision'] on a GPU, 'float64' on the CPU), None for density='histogram'. A level
        below float64 that the input cannot hold gives 'float64' (path_choice['requested_precision'] holds the
        requested level and path_choice['precision_note'] the reason)."""
        if self.density != 'gaussian':
            return None
        return 'float64' if self.path_choice is None else self.path_choice.get('precision', 'float64')

    # ── host and device copies ───────────────────────────────────────────

    @property
    def matrix(self):
        """(n, n) ndarray of the TE values, copied from the device on first access."""
        return self._matrix.get()

    @matrix.setter
    def matrix(self, value):
        self._matrix.set(value)

    @property
    def matrix_device(self):
        """The TE matrix as a CUDA or MPS tensor when it is device-resident, else None (no copy). A result of a
        run with sources holds the values of its computed pairs; the (n, n) device matrix is made on first
        access."""
        if isinstance(self._matrix, _PairRows):
            return self._matrix.materialize_device()
        return self._matrix.device

    def _resident_te(self):
        """Return the CUDA or MPS tensor, PairBlock or None without expanding a block to a square matrix."""
        if isinstance(self._matrix, _PairRows):
            return self._matrix.resident()
        return self._matrix.device

    @property
    def bins(self):
        """(n, T, K) ndarray of the bins, copied from the device on first access."""
        return self._bins.get()

    @bins.setter
    def bins(self, value):
        self._bins.set(value)

    @property
    def bins_device(self):
        """The bins as a CUDA torch tensor when they are device-resident, else None (no copy)."""
        return self._bins.device

    @property
    def partial_correlation(self):
        return self._partial_correlation.get()

    @partial_correlation.setter
    def partial_correlation(self, value):
        self._partial_correlation.set(value)

    @property
    def partial_correlation_device(self):
        """Partial correlations on CUDA when held on the device."""
        return self._partial_correlation.device

    @property
    def p_values(self):
        return self._p_values.get()

    @p_values.setter
    def p_values(self, value):
        self._p_values.set(value)

    @property
    def p_values_device(self):
        """P-values on CUDA when held on the device."""
        return self._p_values.device

    @property
    def device(self):
        """The device of the resident outputs (torch.device), or None."""
        tensor = self._resident_te()
        return None if tensor is None else tensor.device

    def to_numpy(self, *, output_dtype=None, index_dtype=None):
        """Export TE and diagnostics. Optional casts apply to scores and exact bin arrays."""
        precision = output_precision(output_dtype)
        return dict(matrix=self._matrix.export(precision),
                    partial_correlation=self._partial_correlation.export(precision),
                    p_values=self.p_values,
                    bins=host_indices(self.bins, index_dtype),
                    n_bins=host_indices(self.n_bins, index_dtype))

    def release_device(self):
        """Keep only host copies: copy what is still device-only, then free the device memory."""
        for output in (self._matrix, self._bins, self._partial_correlation, self._p_values):
            output.release_device()

    def _restore_device(self, device):
        """Device copies of the TE matrix and the bins again, from their host copies (after release_device).

        Used by the inference methods that read device-resident results, so that a result released for one
        method is read on the device by the next. The values are the host copies, so the results are those
        of the host path.
        """
        for output in (self._matrix, self._bins):
            output.restore_device(device)

    def __dlpack__(self, *args, **kwargs):
        """DLPack export of the TE matrix: the device copy when there is one, else the host array."""
        tensor = self.matrix_device
        if tensor is not None:
            return tensor.__dlpack__(*args, **kwargs)
        return self.matrix.__dlpack__(*args, **kwargs)

    def __dlpack_device__(self):
        tensor = self.matrix_device
        if tensor is not None:
            return tensor.__dlpack_device__()
        return self.matrix.__dlpack_device__()

    # ── numpy compatibility ──────────────────────────────────────────────

    def __array__(self, dtype=None, copy=None):
        """Allow np.array(result), np.save(result), etc."""
        arr = self.matrix if dtype is None else self.matrix.astype(dtype)
        if copy:
            arr = arr.copy()
        return arr

    def __getitem__(self, key):
        """Allow result[i, j] indexing."""
        return self.matrix[key]

    @property
    def shape(self):
        resident = self._resident_te()
        if self._matrix.host is None and resident is not None:
            return tuple(resident.shape)
        return self.matrix.shape

    @property
    def dtype(self):
        resident = self._resident_te()
        if self._matrix.host is None and resident is not None:
            values = resident.values if isinstance(resident, PairBlock) else resident
            return np.dtype(str(values.dtype).removeprefix('torch.'))
        return self.matrix.dtype

    @property
    def ndim(self):
        return len(self.shape)

    @property
    def size(self):
        shape = self.shape
        return int(np.prod(shape)) if shape else 1

    @property
    def T(self):
        return self.matrix.T

    def __len__(self):
        return self.shape[0]

    # ── Convenience ──────────────────────────────────────────────────────

    @property
    def n_vars(self) -> int:
        return self.shape[0]

    def __repr__(self):
        return (
            f"TransferEntropyResult(n_vars={self.n_vars}, "
            f"backend='{self.backend}', kernel='{self.kernel}', "
            f"tau={self.tau}, bin_max_alg={self.bin_max_alg}, bin_max={self.bin_max})"
        )

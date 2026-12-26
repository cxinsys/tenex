"""Device-native ScoreMatrix — unified result of TE estimators and score transforms."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from tenex._dtype import host_array, host_indices, output_precision
from tenex._result import ensure_tensor, tensor_to_cupy
from tenex.result import PairBlock


class _SourceRowsOutput:
    """An (n, n) output of a Gaussian run with sources, held as the (s, n) rows of its sources (``rows``, a CUDA
    or mapped host tensor in the order of ``src_idx``). Every other row of the (n, n) array holds ``fill`` (0 for the TE and the
    partial correlation, 1 for the p-value), as in the (n, n) output of the CPU run."""

    __slots__ = ("rows", "src_idx", "n", "fill", "workspace")

    def __init__(self, rows: torch.Tensor, src_idx, n: int, fill: float, workspace=None):
        self.workspace = workspace
        self.rows = rows
        self.src_idx = np.asarray(src_idx, dtype=np.int64)
        self.n = int(n)
        self.fill = fill

    @property
    def device(self) -> torch.device:
        return self.rows.device

    @property
    def dtype(self) -> torch.dtype:
        return self.rows.dtype

    @property
    def shape(self) -> tuple[int, int]:
        return (self.n, self.n)

    def host(self, precision=None) -> np.ndarray:
        """The (n, n) host array, made from a host copy of the rows (at ``precision`` when given)."""
        if self.workspace is not None:
            dtype = host_array(self.rows[:0], precision).dtype
            full = self.workspace.array((self.n, self.n), dtype)
            if self.fill:
                step = self.workspace.write_rows(self.n * full.itemsize, self.n)
                for start in range(0, self.n, step):
                    full[start:start + step] = self.fill
                    full.flush()
            self.workspace.copy(full, self.rows.numpy(), self.src_idx)
            return full
        rows = host_array(self.rows, precision)
        full = np.full((self.n, self.n), self.fill, dtype=rows.dtype)
        full[self.src_idx] = rows
        return full

    def expand(self) -> torch.Tensor:
        """The (n, n) tensor: on the device of the rows when it fits the memory that the process can take there
        beside the index of the rows (device_room), else in host memory."""
        from tenex._memory_plan import device_room
        from tenex._memory_plan import fits

        device = self.rows.device
        if device.type == "cpu":
            return torch.from_numpy(self.host())
        need = self.n * self.n * self.rows.element_size()
        if fits(device_room(device), need, 8 * len(self.src_idx), device=device):
            try:
                with torch.cuda.device(device):
                    full = torch.full((self.n, self.n), self.fill, dtype=self.rows.dtype, device=device)
                    full[torch.as_tensor(self.src_idx, device=device)] = self.rows
                return full
            except torch.cuda.OutOfMemoryError:
                pass
        return torch.from_numpy(self.host())


def _held_output(value):
    """An output as a ScoreMatrix holds it: the source rows of a Gaussian run with sources as they are, else a
    tensor (ensure_tensor)."""
    return value if isinstance(value, _SourceRowsOutput) else ensure_tensor(value)


def _host_output(value, precision=None):
    """The host array of an output that a ScoreMatrix holds (None stays None)."""
    if isinstance(value, _SourceRowsOutput):
        return value.host(precision)
    return host_array(value, precision)


def _cpu_output(value):
    """The CPU tensor of an output that a ScoreMatrix holds (None stays None)."""
    if value is None:
        return None
    if isinstance(value, _SourceRowsOutput):
        return torch.from_numpy(value.host())
    return value.detach().cpu()


class ScoreMatrix:
    """Device-native pairwise or source-by-target score matrix (TE, ND, CLR).

    All numerical arrays (``matrix``, ``bins``, ``n_per_var``,
    ``partial_correlation``, ``p_values``, ``deconvolved``) remain
    :class:`torch.Tensor` objects. Compact Gaussian outputs can expand in
    host memory as described below. Use :meth:`to_numpy` or
    :meth:`matrix_numpy` for explicit host transfer, and :meth:`to_torch`,
    :meth:`to_cupy`, or DLPack for zero-copy GPU interoperability.

    When a source filter is active on a single GPU, the underlying storage may
    hold a compact :class:`PairBlock` (``4 * s * (n - 1)`` bytes instead of
    ``4 * n^2``). Accessing :attr:`matrix` materializes the full ``(n, n)``
    tensor **on the same GPU**. The default FDR selector reads the compact
    block in place. Analytic p-value selection uses host copies of the
    scores and p-values.

    A Gaussian run with sources on a single GPU keeps the ``(s, n)`` rows of its
    sources for ``partial_correlation`` and ``p_values`` (and for a float64 TE).
    The first access makes the ``(n, n)`` tensor, with the values and the shape
    of the CPU run: on the same GPU when it fits the free device memory, else in
    host memory. :meth:`to_numpy` and :meth:`cpu` build the host arrays from the
    rows without the device ``(n, n)`` tensor.
    """

    __slots__ = (
        "_matrix",
        "_pair_block",
        "_te_rows",
        "variable_names",
        "sources",
        "source_indices",
        "estimator",
        "transforms",
        "tau",
        "backend",
        "backend_reason",
        "kernel",
        "timings",
        "bins",
        "n_per_var",
        "bin_max",
        "bin_max_alg",
        "_partial_correlation",
        "_p_values",
        "deconvolved",
        "clr",
        "n_samples",
        "history",
        "history_step",
        "source_lags",
        "condition_names",
        "condition_sources",
        "path_choice",
        "segments",
        "_workflow_buffer",
    )

    def __init__(
        self,
        matrix: torch.Tensor | np.ndarray | PairBlock | None,
        variable_names: np.ndarray,
        *,
        sources: np.ndarray | None = None,
        source_indices: tuple[int, ...] | None = None,
        estimator: str = "custom",
        transforms: tuple[str, ...] = (),
        tau: int = 1,
        backend: str = "native",
        backend_reason: str | None = None,
        kernel: str = "",
        timings: dict[str, Any] | None = None,
        bins: torch.Tensor | np.ndarray | None = None,
        n_per_var: torch.Tensor | np.ndarray | None = None,
        bin_max: int = 0,
        bin_max_alg: int | None = None,
        partial_correlation: torch.Tensor | np.ndarray | None = None,
        p_values: torch.Tensor | np.ndarray | None = None,
        deconvolved: torch.Tensor | np.ndarray | None = None,
        clr: torch.Tensor | np.ndarray | None = None,
        n_samples: int = 0,
        history: int = 1,
        history_step: int = 1,
        source_lags: tuple[int, ...] | None = None,
        condition_names: list[str] | None = None,
        condition_sources: dict[str, str] | None = None,
        path_choice: dict[str, Any] | None = None,
        segments: np.ndarray | None = None,
        _workflow_buffer: Any = None,
    ):
        self._te_rows = None
        if isinstance(matrix, PairBlock):
            self._pair_block = matrix
            self._matrix = None
        elif isinstance(matrix, _SourceRowsOutput):
            self._pair_block = None
            self._matrix = None
            self._te_rows = matrix
        else:
            self._pair_block = None
            self._matrix = ensure_tensor(matrix)
        self.variable_names = np.asarray(variable_names)
        self.sources = None if sources is None else np.asarray(sources)
        self.source_indices = None if source_indices is None else tuple(int(i) for i in source_indices)
        self.estimator = str(estimator)
        self.transforms = tuple(transforms)
        self.tau = int(tau)
        self.backend = str(backend)
        self.backend_reason = backend_reason
        self.kernel = str(kernel)
        self.timings = timings
        self.bins = ensure_tensor(bins)
        self.n_per_var = ensure_tensor(n_per_var)
        self.bin_max = int(bin_max)
        self.bin_max_alg = int(bin_max if bin_max_alg is None else bin_max_alg)
        self._partial_correlation = _held_output(partial_correlation)
        self._p_values = _held_output(p_values)
        self.deconvolved = ensure_tensor(deconvolved)
        self.clr = ensure_tensor(clr)
        self.n_samples = int(n_samples)
        self.history = int(history)
        self.history_step = int(history_step)
        self.source_lags = None if source_lags is None else tuple(int(x) for x in source_lags)
        self.condition_names = condition_names
        self.condition_sources = condition_sources
        self.path_choice = path_choice
        # the first sample of each series of a run on several series (None for one series); the surrogate test
        # shuffles every source within each series
        self.segments = None if segments is None else np.asarray(segments, dtype=np.int64)
        self._workflow_buffer = _workflow_buffer

    # ── Device & Core Tensor Access ──────────────────────────────────────

    @property
    def matrix(self) -> torch.Tensor:
        """Score matrix as a :class:`torch.Tensor` on :attr:`device` (no host copy)."""
        if self._matrix is None and self._pair_block is not None:
            self._matrix = self._pair_block.to_device()
        if self._matrix is None and self._te_rows is not None:
            self._matrix, self._te_rows = self._te_rows.expand(), None
        return self._matrix

    @property
    def partial_correlation(self) -> torch.Tensor | None:
        """The partial correlation of each pair (Gaussian TE), or None. For a Gaussian run with sources on a GPU
        the ``(n, n)`` tensor is made from the rows of the sources on first access (see the class notes)."""
        if isinstance(self._partial_correlation, _SourceRowsOutput):
            self._partial_correlation = self._partial_correlation.expand()
        return self._partial_correlation

    @partial_correlation.setter
    def partial_correlation(self, value) -> None:
        self._partial_correlation = _held_output(value)

    @property
    def p_values(self) -> torch.Tensor | None:
        """The analytic p-value of each pair (Gaussian TE), or None. For a Gaussian run with sources on a GPU the
        ``(n, n)`` tensor is made from the rows of the sources on first access (see the class notes)."""
        if isinstance(self._p_values, _SourceRowsOutput):
            self._p_values = self._p_values.expand()
        return self._p_values

    @p_values.setter
    def p_values(self, value) -> None:
        self._p_values = _held_output(value)

    @property
    def values(self) -> torch.Tensor:
        """Alias for :attr:`matrix`."""
        return self.matrix

    def _resident_te(self) -> torch.Tensor | PairBlock | None:
        """Return the compact ``PairBlock`` if available without materializing ``(n, n)``. The rows of a float64
        TE of a run with sources give their ``(n, n)`` tensor for this read only (ScoreMatrix keeps the rows)."""
        if self._matrix is not None:
            return self._matrix
        if self._te_rows is not None:
            return self._te_rows.expand()
        return self._pair_block

    @property
    def device(self) -> torch.device:
        if self._matrix is not None:
            return self._matrix.device
        if self._pair_block is not None:
            return self._pair_block.device
        if self._te_rows is not None:
            return self._te_rows.device
        if self.bins is not None:
            return self.bins.device
        return torch.device("cpu")

    @property
    def shape(self) -> tuple[int, ...]:
        if self._matrix is not None:
            return tuple(self._matrix.shape)
        if self._pair_block is not None:
            return tuple(self._pair_block.shape)
        if self._te_rows is not None:
            return self._te_rows.shape
        return (len(self.variable_names), len(self.variable_names))

    @property
    def dtype(self) -> torch.dtype:
        if self._matrix is not None:
            return self._matrix.dtype
        if self._pair_block is not None:
            return self._pair_block.values.dtype
        if self._te_rows is not None:
            return self._te_rows.dtype
        return torch.float32

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def n_vars(self) -> int:
        return len(self.variable_names)

    def __len__(self) -> int:
        return self.shape[0]

    def __getitem__(self, key):
        return self.matrix[key]

    # ── Interoperability & Explicit Transfers ────────────────────────────

    def to_torch(self) -> torch.Tensor:
        """Zero-copy :class:`torch.Tensor` view of the score matrix on :attr:`device`."""
        return self.matrix

    def to_cupy(self):
        """Zero-copy CuPy view of the score matrix via DLPack (CUDA only)."""
        return tensor_to_cupy(self.matrix)

    def __dlpack__(self, *args, **kwargs):
        return self.matrix.__dlpack__(*args, **kwargs)

    def __dlpack_device__(self):
        return self.matrix.__dlpack_device__()

    def matrix_numpy(self, *, dtype=None) -> np.ndarray:
        """Explicitly copy the score matrix to a host NumPy array."""
        precision = output_precision(dtype)
        if self._matrix is None and self._pair_block is not None:
            return self._pair_block.to_host(precision)
        if self._matrix is None and self._te_rows is not None:
            return self._te_rows.host(precision)
        return host_array(self._matrix, precision)

    def to_numpy(self, *, dtype=None, index_dtype=None) -> dict[str, Any]:
        """Explicitly export score arrays and diagnostics to host NumPy arrays."""
        precision = output_precision(dtype)
        out: dict[str, Any] = {
            "matrix": self.matrix_numpy(dtype=precision),
            "variable_names": self.variable_names,
        }
        if self._partial_correlation is not None:
            out["partial_correlation"] = _host_output(self._partial_correlation, precision)
        if self._p_values is not None:
            out["p_values"] = _host_output(self._p_values)
        if self.deconvolved is not None:
            out["deconvolved"] = host_array(self.deconvolved, precision)
        if self.clr is not None:
            out["clr"] = host_array(self.clr, precision)
        if self.bins is not None:
            out["bins"] = host_indices(self.bins, index_dtype)
        if self.n_per_var is not None:
            out["n_per_var"] = host_indices(self.n_per_var, index_dtype)
        if self.source_indices is not None:
            out["source_indices"] = self.source_indices
        return out

    def cpu(self) -> "ScoreMatrix":
        """Return a new :class:`ScoreMatrix` with all tensors moved to CPU."""
        if self._matrix is None and self._pair_block is not None:
            mat = torch.from_numpy(self._pair_block.to_host())
        elif self._matrix is None and self._te_rows is not None:
            mat = torch.from_numpy(self._te_rows.host())
        else:
            mat = None if self._matrix is None else self._matrix.detach().cpu()
        return ScoreMatrix(
            mat,
            self.variable_names,
            sources=self.sources,
            source_indices=self.source_indices,
            estimator=self.estimator,
            transforms=self.transforms,
            tau=self.tau,
            backend=self.backend,
            backend_reason=self.backend_reason,
            kernel=self.kernel,
            timings=self.timings,
            bins=None if self.bins is None else self.bins.detach().cpu(),
            n_per_var=None if self.n_per_var is None else self.n_per_var.detach().cpu(),
            bin_max=self.bin_max,
            bin_max_alg=self.bin_max_alg,
            partial_correlation=_cpu_output(self._partial_correlation),
            p_values=_cpu_output(self._p_values),
            deconvolved=None if self.deconvolved is None else self.deconvolved.detach().cpu(),
            clr=None if self.clr is None else self.clr.detach().cpu(),
            n_samples=self.n_samples,
            history=self.history,
            history_step=self.history_step,
            source_lags=self.source_lags,
            condition_names=self.condition_names,
            condition_sources=self.condition_sources,
            path_choice=self.path_choice,
            segments=self.segments,
        )

    def release_device(self) -> None:
        """Move GPU tensors to CPU in place and release GPU references."""
        if self._matrix is None and self._pair_block is not None:
            self._matrix = torch.from_numpy(self._pair_block.to_host())
            self._pair_block = None
        elif self._matrix is None and self._te_rows is not None:
            self._matrix = torch.from_numpy(self._te_rows.host())
            self._te_rows = None
        elif self._matrix is not None and self._matrix.device.type in ("cuda", "mps"):
            self._matrix = self._matrix.detach().cpu()
        self._workflow_buffer = None
        for attr in ("bins", "n_per_var", "_partial_correlation", "_p_values", "deconvolved", "clr"):
            val = getattr(self, attr)
            if isinstance(val, _SourceRowsOutput) or (
                    isinstance(val, torch.Tensor) and val.device.type in ("cuda", "mps")):
                setattr(self, attr, _cpu_output(val))

    def with_matrix(self, new_matrix: torch.Tensor, *, transform: str | None = None, _workflow_buffer=None) -> "ScoreMatrix":
        """Return a new :class:`ScoreMatrix` with transformed scores, preserving metadata."""
        transforms = (*self.transforms, transform) if transform else self.transforms
        return ScoreMatrix(
            new_matrix,
            self.variable_names,
            sources=self.sources,
            source_indices=self.source_indices,
            estimator=self.estimator,
            transforms=transforms,
            tau=self.tau,
            backend=self.backend,
            backend_reason=self.backend_reason,
            kernel=self.kernel,
            timings=self.timings,
            bins=self.bins,
            n_per_var=self.n_per_var,
            bin_max=self.bin_max,
            bin_max_alg=self.bin_max_alg,
            partial_correlation=self._partial_correlation,
            p_values=self._p_values,
            deconvolved=self.deconvolved,
            clr=self.clr,
            n_samples=self.n_samples,
            history=self.history,
            history_step=self.history_step,
            source_lags=self.source_lags,
            condition_names=self.condition_names,
            condition_sources=self.condition_sources,
            path_choice=self.path_choice,
            segments=self.segments,
            _workflow_buffer=_workflow_buffer,
        )

    def save_tsv(self, path: str | Path) -> None:
        """Save the score matrix as a tab-separated file with variable headers."""
        mat = self.matrix_numpy()
        names = self.variable_names
        row_names = (
            names[list(self.source_indices)]
            if self.source_indices is not None and mat.shape[0] == len(self.source_indices)
            else names
        )
        tmp = np.concatenate([row_names[:, None], mat.astype(str)], axis=1)
        header = np.concatenate((["TE"], names))
        tmp = np.concatenate([header[None, :], tmp])
        np.savetxt(str(path), tmp, delimiter="\t", fmt="%s")

    def __repr__(self) -> str:
        tr = f", transforms={self.transforms}" if self.transforms else ""
        return (
            f"ScoreMatrix(shape={self.shape}, dtype={str(self.dtype).removeprefix('torch.')}, "
            f"device='{self.device}', estimator='{self.estimator}'{tr}, tau={self.tau})"
        )

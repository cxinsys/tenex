"""GRN — Device-native Gene Regulatory Network directed graph container."""

from __future__ import annotations

import numpy as np
import torch

from tenex._dtype import host_array, host_indices, output_precision
from tenex._result import ensure_tensor, tensor_to_cupy


class GRN:
    """Device-native directed gene regulatory network.

    Stores directed edge index pairs ``pairs`` ``(n_edges, 2)`` (``int64``) and
    weights ``edge_scores`` ``(n_edges,)`` (``float32``) as :class:`torch.Tensor`
    objects on :attr:`device` (CUDA or CPU), with zero unrequested host copies.

    String gene-name arrays (:attr:`source`, :attr:`target`) are materialized
    lazily on host only when explicitly accessed.
    """

    def __init__(
        self,
        source=None,
        target=None,
        edge_scores=None,
        pairs=None,
        *,
        variable_names: np.ndarray | None = None,
        _workflow_buffer=None,
    ):
        self.pairs: torch.Tensor = ensure_tensor(pairs, dtype=torch.int64)
        if self.pairs is None:
            self.pairs = torch.empty((0, 2), dtype=torch.int64)
        self.edge_scores: torch.Tensor = ensure_tensor(edge_scores, dtype=torch.float32)
        if self.edge_scores is None:
            self.edge_scores = torch.empty((0,), dtype=torch.float32, device=self.pairs.device)
        if self.pairs.device != self.edge_scores.device:
            self.edge_scores = self.edge_scores.to(device=self.pairs.device)
        self._names: np.ndarray | None = None if variable_names is None else np.asarray(variable_names)
        self._workflow_buffer = _workflow_buffer
        if source is not None:
            self.__dict__["source"] = np.asarray(source)
        if target is not None:
            self.__dict__["target"] = np.asarray(target)

    @classmethod
    def _from_pairs(
        cls,
        variable_names: np.ndarray,
        pairs: torch.Tensor | np.ndarray,
        edge_scores: torch.Tensor | np.ndarray,
        *,
        _workflow_buffer=None,
    ) -> "GRN":
        return cls(
            edge_scores=edge_scores,
            pairs=pairs,
            variable_names=variable_names,
            _workflow_buffer=_workflow_buffer,
        )

    @property
    def device(self) -> torch.device:
        return self.pairs.device

    @property
    def variable_names(self) -> np.ndarray | None:
        return self._names

    def __getattr__(self, name: str):
        if name in ("source", "target"):
            names = self.__dict__.get("_names")
            if names is not None:
                col = 0 if name == "source" else 1
                idx = self.pairs[:, col].detach().cpu().numpy()
                value = names[idx]
                self.__dict__[name] = value
                return value
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    def __len__(self) -> int:
        return int(self.edge_scores.shape[0])

    # ── Device & Interoperability ────────────────────────────────────────

    def to_torch(self) -> dict[str, torch.Tensor]:
        """Zero-copy PyTorch tensor views on :attr:`device`."""
        return {"pairs": self.pairs, "edge_scores": self.edge_scores}

    def to_cupy(self) -> dict:
        """Zero-copy CuPy views via DLPack (CUDA only)."""
        return {
            "pairs": tensor_to_cupy(self.pairs),
            "edge_scores": tensor_to_cupy(self.edge_scores),
        }

    def to_numpy(self, *, dtype=None, output_dtype=None, index_dtype=None) -> dict[str, np.ndarray]:
        """Explicitly export edge scores and pairs to host NumPy arrays."""
        prec = output_precision(dtype if dtype is not None else output_dtype)
        return {
            "pairs": host_indices(self.pairs, index_dtype),
            "edge_scores": host_array(self.edge_scores, prec),
        }

    def cpu(self) -> "GRN":
        """Return a new :class:`GRN` with tensors on CPU."""
        if not self.pairs.is_cuda and not self.edge_scores.is_cuda:
            return self
        grn = GRN._from_pairs(
            self._names,
            self.pairs.detach().cpu(),
            self.edge_scores.detach().cpu(),
        )
        if "source" in self.__dict__:
            grn.__dict__["source"] = self.__dict__["source"]
        if "target" in self.__dict__:
            grn.__dict__["target"] = self.__dict__["target"]
        return grn

    def to(self, device) -> "GRN":
        """Return a new :class:`GRN` moved to ``device``."""
        target = torch.device(device)
        if self.device == target:
            return self
        return GRN._from_pairs(
            self._names,
            self.pairs.detach().to(device=target),
            self.edge_scores.detach().to(device=target),
        )

    def release_device(self) -> None:
        """Move CUDA tensors to CPU in place and free GPU references."""
        if self.pairs.is_cuda:
            self.pairs = self.pairs.detach().cpu()
        if self.edge_scores.is_cuda:
            self.edge_scores = self.edge_scores.detach().cpu()
        self._workflow_buffer = None

    def with_scores(self, new_scores: torch.Tensor | np.ndarray, *, _workflow_buffer=None) -> "GRN":
        """Return a new :class:`GRN` keeping the same pairs with updated ``edge_scores``."""
        grn = GRN._from_pairs(self._names, self.pairs, new_scores, _workflow_buffer=_workflow_buffer)
        if "source" in self.__dict__:
            grn.__dict__["source"] = self.__dict__["source"]
        if "target" in self.__dict__:
            grn.__dict__["target"] = self.__dict__["target"]
        return grn

    # ── Host Exports ─────────────────────────────────────────────────────

    def to_sif(self) -> np.ndarray:
        """Convert to SIF-format ``(n_edges, 3)`` string array ``[source, score, target]``."""
        scores_np = self.edge_scores.detach().cpu().numpy()
        return np.stack((self.source, scores_np.astype(str), self.target), axis=1)

    def to_edge_list(self) -> list[tuple[str, str, float]]:
        """Convert to a list of ``(source, target, score)`` tuples."""
        scores_np = self.edge_scores.detach().cpu().numpy()
        return [(str(s), str(t), float(v)) for s, t, v in zip(self.source, self.target, scores_np)]

    # ── Comparison & Representation ──────────────────────────────────────

    def __eq__(self, other) -> bool:
        if not isinstance(other, GRN):
            return NotImplemented
        p_a = self.pairs.detach().cpu().numpy()
        p_b = other.pairs.detach().cpu().numpy()
        s_a = self.edge_scores.detach().cpu().numpy()
        s_b = other.edge_scores.detach().cpu().numpy()
        if not (np.array_equal(p_a, p_b) and np.array_equal(s_a, s_b)):
            return False
        a, b = self.__dict__.get("_names"), other.__dict__.get("_names")
        if a is not None and b is not None and a.dtype == b.dtype and np.array_equal(a, b):
            return True
        return bool(np.array_equal(self.source, other.source) and np.array_equal(self.target, other.target))

    __hash__ = None

    def __repr__(self) -> str:
        return f"GRN(edges={len(self)}, device='{self.device}')"

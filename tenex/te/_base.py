"""Abstract base class for Transfer Entropy estimators."""

from __future__ import annotations

from abc import ABC, abstractmethod

from tenex._device import DeviceSpec
from tenex.te.result import ScoreMatrix


class TEEstimator(ABC):
    """Base class for composable Transfer Entropy estimators.

    Supports both eager invocation (``scores = estimator(data, device="cuda")``)
    and pipeline composition via ``Pipeline([estimator, ...])`` or the ``|``
    operator (``estimator | NetworkDeconvolution() | FDR()``).
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Short canonical estimator identifier."""

    @abstractmethod
    def __call__(
        self,
        data,
        *,
        variable_names=None,
        sources=None,
        device: DeviceSpec = "auto",
        profile: bool = False,
        verbose: bool | None = None,
    ) -> ScoreMatrix:
        """Estimate transfer entropy and return a device-native :class:`ScoreMatrix`."""

    def __or__(self, other):
        from tenex.pipeline import Pipeline

        return Pipeline((self,)).add(other)

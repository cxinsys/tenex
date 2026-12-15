"""
NetworkResult: the network of every network-producing call (NetWeaver.infer for every method,
TransferEntropyEngine.infer_network, trajectory_grn).

The statistics of the surrogate test (observed_te, mean_surrogate_te, std_surrogate_te, effective_te, p_values) may
be held in device memory. Their NumPy arrays are then copied from the device on first access, with the same values,
type and layout, and kept; the device copies are available without a transfer through the matching ``*_device``
attributes (torch tensors).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from tenex._dtype import output_precision
from tenex.result import _Resident

if TYPE_CHECKING:
    from tenex.inference.grn import GRN
    from tenex.inference.point import POINTDetails
    from tenex.inference.trace import TRACEDetails
    from tenex.result import TransferEntropyResult


class NetworkResult:
    """
    The inferred network and what the method reports with it.

    Attributes
    ----------
    method         : str. The inference method: 'fdr', 'surrogate_test', 'trace', 'point', 'clr' or 'nd'.
    density        : str or None. How the TE was estimated ('histogram' or 'gaussian'); None for a TE matrix given
                     as an array.
    variable_names : (n,) array. The names of the variables (the indices of grn.pairs refer to them).
    grn            : GRN. The selected edges. 'fdr': after DPI trimming when dpi_trim=True. 'surrogate_test': the
                     edges with Benjamini-Hochberg adjusted p < fdr and positive effective TE (after DPI trimming
                     when infer_network was asked for it), weighted by the effective TE. 'trace': the TE as the edge
                     score. 'point': the conditional mutual information (bits) of the source at its selection step.
                     'clr', 'nd': the CLR or the deconvolved scores.
    pre_trim_grn   : GRN or None. The edges before DPI trimming ('fdr', and 'surrogate_test' of infer_network, with
                     dpi_trim=True).
    deconvolved_grn : GRN or None. The same directed edges weighted by network deconvolution, when deconvolve is
                     enabled (infer_network).
    te_result      : TransferEntropyResult or None. The TE matrix (and the bins) of infer_network, when 'te' (and
                     'bins') are among the outputs.
    observed_te, mean_surrogate_te, std_surrogate_te, effective_te, p_values :
                     (n, n) float32 arrays or None. 'surrogate_test': the observed TE that the test compared with its
                     surrogates (NetWeaver), the mean and the sample standard deviation of the surrogate TE, the
                     effective TE (observed minus mean) and the p-values (untested pairs and the diagonal get 1).
                     infer_network keeps them with 'statistics' among the outputs (observed_te: te_result.matrix).
                     Copied from the device on first access; the CUDA tensors through the ``*_device``
                     attributes.
    n_surrogates   : int or None. The surrogates of the request (0 for 'fdr'; None: the default rule).
    n_surrogates_used : int or None. 'surrogate_test': the surrogates of the test, the number R of rotations of the
                     exact rotation test or the drawn surrogates.
    shuffle_method : str or None. 'surrogate_test': 'mirror', 'circular', 'block' or 'random'.
    p_method       : str or None. 'surrogate_test': 'pooled', 'scaled_chi2' or 'mc'.
    block_length   : int or None. 'surrogate_test' with shuffle_method='block': the block length.
    fdr            : float or None. The Benjamini-Hochberg level of the selection; None where the method has no
                     Benjamini-Hochberg step ('trace', a top_k selection, 'point' without fdr).
    plan           : dict. How the call ran: the device, the devices, and for 'surrogate_test' the path ('native':
                     one C++/CUDA call on the device-resident bins of a native result; 'established': the loop over
                     the surrogates) and path_reason (why the loop ran; None for the native path).
    timings        : dict. Seconds of the native stages.
    backend        : str. 'native'.
    trace          : TRACEDetails or None. 'trace': OutTE, InTE, the causal network and the cutoff.
    point          : POINTDetails or None. 'point': the selected sources of every target, the final joint-test
                     p-values and the selection steps.
    """

    __slots__ = (
        'method', 'density', 'variable_names', 'grn', 'pre_trim_grn', 'deconvolved_grn', 'te_result', '_observed_te',
        '_mean_surrogate_te', '_std_surrogate_te', '_effective_te', '_p_values', 'n_surrogates', 'n_surrogates_used',
        'shuffle_method', 'p_method', 'block_length', 'fdr', 'plan', 'timings', 'backend', 'trace', 'point',
    )

    def __init__(self, method: str, density: str | None, grn: GRN, *, variable_names=None,
                 pre_trim_grn: GRN | None = None, deconvolved_grn: GRN | None = None,
                 te_result: TransferEntropyResult | None = None, observed_te=None, mean_surrogate_te=None,
                 std_surrogate_te=None, effective_te=None, p_values=None, n_surrogates: int | None = 0,
                 n_surrogates_used: int | None = None, shuffle_method: str | None = None,
                 p_method: str | None = None, block_length: int | None = None, fdr: float | None = None,
                 plan: dict | None = None, timings: dict | None = None, backend: str = 'native',
                 trace: TRACEDetails | None = None, point: POINTDetails | None = None):
        self.method = method
        self.density = density
        if variable_names is None:
            # the names of the GRN made from pairs, else those of the TE result
            variable_names = grn.__dict__.get('_names') if grn is not None else None
            if variable_names is None and te_result is not None:
                variable_names = te_result.variable_names
        self.variable_names = variable_names
        self.grn = grn
        self.pre_trim_grn = pre_trim_grn
        self.deconvolved_grn = deconvolved_grn
        self.te_result = te_result
        self._observed_te = _Resident(observed_te)
        self._mean_surrogate_te = _Resident(mean_surrogate_te)
        self._std_surrogate_te = _Resident(std_surrogate_te)
        self._effective_te = _Resident(effective_te)
        self._p_values = _Resident(p_values)
        self.n_surrogates = n_surrogates
        self.n_surrogates_used = n_surrogates_used
        self.shuffle_method = shuffle_method
        self.p_method = p_method
        self.block_length = block_length
        self.fdr = fdr
        self.plan = plan if plan is not None else {}
        self.timings = timings if timings is not None else {}
        self.backend = backend
        self.trace = trace
        self.point = point

    @property
    def observed_te(self):
        return self._observed_te.get()

    @property
    def mean_surrogate_te(self):
        return self._mean_surrogate_te.get()

    @property
    def std_surrogate_te(self):
        return self._std_surrogate_te.get()

    @property
    def effective_te(self):
        return self._effective_te.get()

    @property
    def p_values(self):
        return self._p_values.get()

    @property
    def observed_te_device(self):
        return self._observed_te.device

    @property
    def mean_surrogate_te_device(self):
        return self._mean_surrogate_te.device

    @property
    def std_surrogate_te_device(self):
        return self._std_surrogate_te.device

    @property
    def effective_te_device(self):
        return self._effective_te.device

    @property
    def p_values_device(self):
        return self._p_values.device

    def to_numpy(self, *, output_dtype=None, index_dtype=None):
        """Host copies of the outputs: the GRNs (GRN.to_numpy), the TE result, the statistics in ``output_dtype``
        (None keeps their dtype; a string, NumPy, PyTorch or CuPy float dtype otherwise), the p-values in their own
        dtype and the details of 'trace' and 'point'."""
        precision = output_precision(output_dtype)
        options = dict(output_dtype=precision, index_dtype=index_dtype)
        out = dict(grn=self.grn.to_numpy(**options),
                   pre_trim_grn=self.pre_trim_grn.to_numpy(**options) if self.pre_trim_grn is not None else None,
                   te_result=self.te_result.to_numpy(**options) if self.te_result is not None else None,
                   observed_te=self._observed_te.export(precision),
                   mean_surrogate_te=self._mean_surrogate_te.export(precision),
                   std_surrogate_te=self._std_surrogate_te.export(precision),
                   effective_te=self._effective_te.export(precision),
                   p_values=self.p_values,
                   trace=self.trace.to_numpy(output_dtype=precision) if self.trace is not None else None,
                   point=self.point.to_numpy(**options) if self.point is not None else None)
        if self.deconvolved_grn is not None:
            out['deconvolved_grn'] = self.deconvolved_grn.to_numpy(**options)
        return out

    def release_device(self):
        """Keep only host copies of the outputs and free their device memory."""
        for output in (self._observed_te, self._mean_surrogate_te, self._std_surrogate_te, self._effective_te,
                       self._p_values):
            output.release_device()
        if self.te_result is not None:
            self.te_result.release_device()

    def __len__(self):
        return len(self.grn)

    def __repr__(self):
        density = 'None' if self.density is None else f"'{self.density}'"
        return (f"NetworkResult(method='{self.method}', density={density}, edges={len(self.grn)}, "
                f"backend='{self.backend}')")

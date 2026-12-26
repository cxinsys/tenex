"""
NetWeaver: edge selection on a TE matrix (the inference layer).

NetWeaver(result) holds one TE matrix with its variable names, sources, bins and the settings of the selection;
NetWeaver.infer(method) runs one method on it and returns a NetworkResult for every method:

  'fdr'             the FDR rule (z-scores, Benjamini-Hochberg at the level fdr) with optional DPI trimming;
  'surrogate_test'  the time-axis shuffle surrogate test on the bins of a histogram result (effective TE, p-values
                    and the edges selected by Benjamini-Hochberg);
  'trace'           TRACE (Julian Lee, 2025): the z cutoff of randomly drawn TE entries, OutTE and InTE;
  'point'           POINT (Julian Lee, 2025): conditional selection of the sources of every target on the bins of a
                    histogram result computed with coarsening=False;
  'clr', 'nd'       Context Likelihood of Relatedness and Network Deconvolution of the matrix.
"""

import contextlib
import weakref

import numpy as np
import torch

from tenex.inference import check_sources
from tenex.inference import get_method
from tenex.inference import _METHODS
from tenex.inference.result import NetworkResult
from tenex._current_device import keeps_current_device
from tenex._device_calls import defer_for_call
from tenex._device_calls import hold_pending
from tenex._device_calls import scoped
from tenex._log import is_verbose
from tenex._log import set_verbose
from tenex._log import vprint
from tenex._log import warn_once
from tenex.result import PairBlock
from tenex._memory_plan import release_cache
from tenex._memory_plan import retries_out_of_memory


def _kernel_name(name, strict=True):
    """The registered name of the TE kernel ``name`` (tenex.kernels.get_kernel: any case, '_' or ' ' for '-').
    A name that is not a string raises a TypeError, and an unknown name a ValueError (strict) or comes back as
    given (strict=False, for the kernel name that a result records)."""
    from tenex.kernels import get_kernel
    if not isinstance(name, str):
        raise TypeError(f"kernel must be the name of a TE kernel (a str); got {name!r}")
    try:
        return get_kernel(name).name
    except KeyError as error:
        if not strict:
            return name
        raise ValueError(f"kernel={name!r} is not a TE kernel of TENEX: {error.args[0]}") from None


# The device of a device-resident result whose device copies a method released, kept with the result: an entry for
# the result (by its id) holds a weak reference to the host copy of its TE matrix, which the result keeps after the
# release. Any NetWeaver on that result then restores the device copies; a copy or pickle of the result is a new,
# host-only result, and the entry ends with the host array.
_released_devices = {}


def _mark_released(result, device) -> None:
    """Record that the device copies of ``result`` on ``device`` were released (after release_device)."""
    host = result._matrix.host
    if host is None:
        return
    key = id(result)

    def forget(reference, key=key):
        if _released_devices.get(key, (None,))[0] is reference:
            del _released_devices[key]

    _released_devices[key] = (weakref.ref(host, forget), torch.device(device))


def _released_device(result):
    """The device whose copies of ``result`` were released and can be made again, or None."""
    entry = _released_devices.get(id(result)) if result is not None else None
    if entry is None or entry[0]() is None or entry[0]() is not result._matrix.host:
        return None
    return entry[1]


def _requested_device(device, name='device') -> torch.device:
    """``device`` as a torch.device: the CPU, or a CUDA device (an index, 'cuda', 'cuda:N' or a torch.device) that
    names a GPU of this host. Another device, a name that is not a device and an index that names no GPU raise a
    ValueError naming the argument ``name``, before any work."""
    from tenex.native import _device_index
    from tenex.native import _given_cuda_index
    if not (isinstance(device, (int, np.integer)) and not isinstance(device, (bool, np.bool_))) and \
            _given_cuda_index(device) is None:
        try:
            resolved = torch.device(device)
        except (TypeError, RuntimeError, ValueError):
            resolved = None
        if resolved is not None and resolved.type == 'cpu':
            return resolved
        if resolved is None or resolved.type != 'cuda':
            raise ValueError(f"{name} must be the CPU or a CUDA device (an index, 'cuda:N' or a torch.device); got "
                             f"{device!r}")
    try:
        return torch.device('cuda', _device_index(device))
    except ValueError as error:
        if name == 'device':
            raise
        raise ValueError(f"{name}={device!r}: {error}") from None


def _check_devices(devices):
    """A list of GPU indices as a list of Python integers, or None: None, a list, tuple or range of GPU indices (Python or NumPy integers), or a one-dimensional NumPy array of
    integers, which gives the same list. Another type (also a 0-d array or an array of another type) raises a
    TypeError naming ``devices``, and an index that names no GPU (negative, or not below
    torch.cuda.device_count()) a ValueError naming ``devices``, before any work."""
    if devices is None:
        return None
    if isinstance(devices, np.ndarray):
        if devices.ndim != 1 or devices.dtype.kind not in 'iu':
            raise TypeError(f"devices must be a list of GPU indices or None (got {devices!r})")
        devices = devices.tolist()
    if not isinstance(devices, (list, tuple, range)) or any(
            isinstance(index, (bool, np.bool_)) or not isinstance(index, (int, np.integer)) for index in devices):
        raise TypeError(f"devices must be a list of GPU indices or None (got {devices!r})")
    devices = [int(index) for index in devices]
    if len(devices) == 0:
        return devices
    count = torch.cuda.device_count()
    missing = [int(index) for index in devices if not 0 <= int(index) < count]
    if missing:
        from tenex.native import _host_gpu_indices
        raise ValueError(f"devices={[int(index) for index in devices]!r} holds {missing}, which names no GPU of this "
                         f"host ({_host_gpu_indices()})")
    return devices




def _resolve_devices(devices):
    """``devices`` of NetWeaver.infer as (device, gpus): None for the default (None, None); the CPU, an index,
    'cuda[:N]' or a torch.device for that one device (device, None); a list, tuple, range or 1-D integer NumPy array
    of GPU indices for its first GPU and the list (cuda:first, [indices]). The methods that run on one device run on
    the first of the list; the surrogate test and POINT take the list, and TRACE runs on the whole list when every GPU
    of it holds the bins, else on its first GPU. Every refusal (a type that is not a
    device, an index that names no GPU, an empty list) is a TypeError or ValueError naming devices, before any
    work."""
    if devices is None:
        return None, None
    if isinstance(devices, (list, tuple, range, np.ndarray)):
        gpus = _check_devices(devices)
        if not gpus:
            raise ValueError("devices must name at least one GPU (or be None, the CPU or one device)")
        return torch.device('cuda', gpus[0]), gpus
    return _requested_device(devices, 'devices'), None


@contextlib.contextmanager
def _verbosity(verbose):
    """The verbose setting of a call: None keeps the global setting (set_verbose); True or False sets it for the call
    and restores the previous setting at its end."""
    if verbose is None:
        yield
        return
    before = is_verbose()
    set_verbose(verbose)
    try:
        yield
    finally:
        set_verbose(before)


# The options of each method of NetWeaver.infer (keywords besides devices and verbose). The surrogate test reads its
# bins, bin counts, kernel, lag and series from the result; the thresholding options of 'fdr', 'clr' and 'nd' and the
# level of the surrogate test win over the values of the constructor.
_OPTIONS = {
    'fdr': frozenset({'fdr', 'top_k', 'sources', 'dpi_trim', 'dpi_trim_threshold'}),
    'surrogate_test': frozenset({'n_surrogates', 'shuffle_method', 'block_length', 'p_method', 'n_strata',
                                 'min_distinct', 'strata_key', 'fdr', 'seed', 'sources'}),
    'trace': frozenset({'n_cutoff_draws', 'z_threshold', 'sources'}),
    'clr': frozenset({'fdr', 'top_k', 'sources', 'statistics'}),
    'nd': frozenset({'fdr', 'top_k', 'sources', 'spectral_norm', 'solve', 'scale', 'clr'}),
}


def _infer_uses_cuda(weaver, method='fdr', devices=None, verbose=None, **kwargs) -> bool:
    """Whether NetWeaver.infer may touch CUDA (the predicate of keeps_current_device), from the request and the
    result alone, without touching CUDA state. True when the result holds device copies (every method reads,
    copies or releases them, also on the CPU), when released copies may be made again (a method that reads the
    device, without devices or on a CUDA device), when the method runs on a CUDA device (the devices given, else
    the one infer() takes). False only when nothing touches CUDA: a request on the CPU of a result without device
    copies, and malformed devices, which infer() refuses before any work."""
    if weaver._resident_matrix() is not None:
        return True
    kind = None
    if devices is not None:
        if isinstance(devices, np.ndarray) and (devices.ndim != 1 or devices.dtype.kind not in 'iu'):
            return False                    # a 0-d array or an array of another type: infer() refuses it typed
        if isinstance(devices, (list, tuple, range, np.ndarray)):
            return len(devices) > 0
        if isinstance(devices, (bool, np.bool_)):
            return False
        if isinstance(devices, (int, np.integer)):
            kind = 'cuda'
        else:
            try:
                kind = torch.device(devices).type
            except (TypeError, RuntimeError, ValueError):
                return False
    if weaver._released_from is not None and method in NetWeaver._DEVICE_METHODS and kind in (None, 'cuda'):
        return True
    if kind is None:
        on_cpu = weaver._host_default() or not torch.cuda.is_available()
        kind = 'cpu' if on_cpu else 'cuda'
    return kind == 'cuda'


class NetWeaver:
    """Edge selection on a TE matrix.

    NetWeaver(result) holds the TE matrix of a TransferEntropyResult (or an (n, n) array with its variable names),
    with its names, sources, bins and the settings of the selection. infer(method) runs one method on it and returns
    a NetworkResult; the matrix is read once and can be selected by several methods.
    """

    @staticmethod
    def available_methods() -> list[str]:
        """The methods of infer(): 'fdr', 'surrogate_test', 'trace', 'point', 'clr' and 'nd'."""
        return list(_METHODS)

    def __init__(self, result, *, variable_names=None, sources: np.ndarray | list | None = None, fdr: float = 0.01,
                 top_k: int = 0, dpi_trim: bool = True, dpi_trim_threshold: float = 0.0):
        """
        Parameters
        ----------
        result        : TransferEntropyResult of engine.compute(), or an (n, n) TE matrix (a NumPy array or a torch
                        tensor) with variable_names.
        variable_names: (n,) names of the variables of an array (with a TransferEntropyResult: taken from it, and
                        giving them raises TypeError).
        sources       : optional list of source variable names. None means the sources of the result (all variables
                        for an array). A name that is not in variable_names, a repeated name and an empty list
                        raise ValueError.
        fdr           : the Benjamini-Hochberg level of 'fdr', 'clr', 'nd' (when top_k=0) and of the surrogate test
                        (default 0.01).
        top_k         : number of top links to keep ('fdr', 'clr', 'nd'). 0 = the FDR rule.
        dpi_trim      : DPI trimming of the edges of 'fdr'.
        dpi_trim_threshold : additive threshold of the DPI criterion.
        """
        from tenex.result import TransferEntropyResult

        if isinstance(result, TransferEntropyResult):
            if variable_names is not None:
                raise TypeError("variable_names is taken from the TransferEntropyResult; give it only with an array")
            # The matrix and the bins are read from the result when a method needs them, so a device-resident
            # result is not copied to the host here.
            self._result = result
            self.variable_names = result.variable_names
            self.n_bins = result.n_bins
            self.bin_max = result.bin_max
            self.kernel = result.kernel
            self.tau = result.tau
        elif isinstance(result, tuple):
            raise TypeError("result must be a TransferEntropyResult or an (n, n) array; give the names of an array "
                            "with variable_names= (NetWeaver(matrix, variable_names=names))")
        else:
            if variable_names is None:
                raise TypeError("an (n, n) TE matrix needs variable_names= (the name of each row)")
            if isinstance(result, torch.Tensor) and result.device.type in ('cuda', 'mps'):
                matrix = result
            else:
                try:
                    matrix = np.asarray(result, dtype=np.float32)
                except (TypeError, ValueError):
                    raise TypeError(f"result must be a TransferEntropyResult or an (n, n) array of numbers; got "
                                    f"{type(result).__name__}") from None
            names = np.asarray(variable_names)
            if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
                raise ValueError(f"the TE matrix must be square (n, n); got shape {tuple(matrix.shape)}")
            if names.ndim != 1 or len(names) != matrix.shape[0]:
                raise ValueError(f"variable_names must hold one name for each of the {matrix.shape[0]} rows of the "
                                 f"matrix; got shape {names.shape}")
            self._result = None
            self._matrix = matrix
            self.variable_names = names
            self.n_bins = None
            self.bin_max = None
            self.kernel = None
            self.tau = 1

        # The source (TF) filter of the result when not given explicitly, so that the selection restricts itself
        # to the computed pairs.
        self.sources = sources if sources is not None else getattr(self._result, 'sources', None)
        check_sources(self.variable_names, self.sources)
        self.fdr = fdr
        self.top_k = top_k
        self.dpi_trim = dpi_trim
        self.dpi_trim_threshold = dpi_trim_threshold

    @property
    def matrix(self) -> np.ndarray:
        """The TE matrix as a NumPy array (copied from the device on first use)."""
        if self._result is not None:
            return self._result.matrix
        if isinstance(self._matrix, torch.Tensor):
            return self._matrix.detach().cpu().numpy()
        return self._matrix

    @property
    def bins(self):
        """The bins of the result as a NumPy array (copied from the device on first use), or None."""
        return None if self._result is None else self._result.bins

    @property
    def _density(self):
        """'histogram' or 'gaussian' for a TE result, None for an array."""
        if self._result is None:
            return None
        return getattr(self._result, 'density', 'histogram')

    def _resident_matrix(self):
        """Only CUDA inference can read the device matrix or PairBlock directly."""
        resident = None if self._result is None else self._result._resident_te()
        return resident if resident is not None and resident.device.type == 'cuda' else None

    def _host_default(self):
        """Metal computes scores only. Select the CPU before inference and copy on first use."""
        if self._result is not None:
            return (self._result.accelerator in ('cpu', 'metal', 'mps') or
                    getattr(self._result.device, 'type', None) == 'mps')
        return isinstance(self._matrix, torch.Tensor) and self._matrix.device.type == 'mps'

    # Methods that read a device-resident result on its device.
    _DEVICE_METHODS = frozenset({'fdr', 'clr', 'nd', 'trace', 'surrogate_test'})

    def _call_gpus(self, device, gpus) -> list:
        """Every GPU that a call of infer() may use, taken in one request (tenex._device_calls): the device and the
        GPUs of the request, the GPU of the device-resident result and of its released copies (also with another
        device: a method reads them there), and without devices and without such data GPU 0 for a result computed
        on CUDA."""
        found = list(gpus or ())
        resident = self._resident_matrix()
        if resident is not None:
            found.append(resident.device)
        if self._released_from is not None:
            found.append(self._released_from)
        if self._result is not None and getattr(self._result, 'bins_device', None) is not None:
            found.append(self._result.bins_device.device)
        if self._result is None and isinstance(self._matrix, torch.Tensor) and self._matrix.is_cuda:
            found.append(self._matrix.device)
        if device is not None:
            found.append(device)
        elif not found and not self._host_default() and torch.cuda.is_available():
            found.append(0)
        return found

    @property
    def _released_from(self):
        """The device whose copies of the result a method released (by this or another NetWeaver), or None."""
        return _released_device(self._result)

    @_released_from.setter
    def _released_from(self, device):
        if device is None:
            _released_devices.pop(id(self._result), None)
        else:
            _mark_released(self._result, device)

    def _restore(self, device) -> bool:
        """Device copies of the result on the device it was released from, when the request names that
        device (or none) and they fit the memory that the process can take there. Decided before any computation."""
        home = self._released_from
        if device is not None:
            requested = torch.device(device)
            if requested.type != 'cuda' or (requested.index is not None and requested != home):
                return False
        result = self._result
        # the bytes that the restore puts on the device (without making a host copy of the outputs): the host
        # copies of the outputs that are on the host only, for a result of a run with sources the values of its
        # computed pairs
        from tenex._memory_plan import device_room
        from tenex._memory_plan import fits
        if not fits(device_room(home), *(output.restore_bytes() for output in (result._matrix, result._bins)),
                    device=home):
            return False
        result._restore_device(home)
        self._released_from = None
        return True

    def _native_once_restored(self, device, request) -> bool:
        """Whether infer('surrogate_test') would run natively on the result once its released device copies are
        made again on their device: native_forward_reason of the restored result, decided from the host copies
        without a transfer."""
        from types import SimpleNamespace
        from tenex.inference.surrogate_testing import native_forward_reason
        result = self._result
        home = self._released_from
        held = result._bins
        restored = SimpleNamespace(
            bins_device=None if held.device is None and held.host is None else held,
            matrix_device=SimpleNamespace(device=home), n_bins=result.n_bins, bin_max=result.bin_max,
            sources=getattr(result, 'sources', None), kernel=result.kernel)
        return native_forward_reason(restored, home if device is None else device, request,
                                     request.get('sources', self.sources)) is None

    def _surrogate_series_length(self, request):
        """The series length of the bins of a surrogate test (of the request or of the result, without a host copy),
        or None when no bins are known."""
        if request.get('bin_data') is not None:
            shape = np.shape(request['bin_data'])
            return int(shape[1]) if len(shape) >= 2 else None
        if self._result is None:
            return None
        held = self._result._bins
        bins = held.device if held.device is not None else held.host
        return None if bins is None or bins.ndim < 2 else int(bins.shape[1])

    def _held_bins(self):
        """The bins of the result as they are held (the device copy, else the host copy), or None."""
        if self._result is None:
            return None
        held = self._result._bins
        return held.device if held.device is not None else held.host

    def _check_request(self, method, device, gpus, kwargs) -> None:
        """The checks of a request that need no TE result, made before the result is read, restored, released or
        moved: the method, its options, the source lists (of the constructor and of the keyword), fdr and top_k of
        the thresholding methods and the inputs of TRACE."""
        if method not in _METHODS:
            raise ValueError(f"Unknown inference method: {method!r}. Available: {', '.join(_METHODS)}")
        if method in _OPTIONS:
            unknown = sorted(set(kwargs) - _OPTIONS[method])
            if unknown:
                raise TypeError(f"unknown options of NetWeaver.infer({method!r}): {unknown} (options: "
                                f"{sorted(_OPTIONS[method])}, devices, verbose)")
        # The source list of the constructor and the one given here follow one set of rules for every method.
        check_sources(self.variable_names, self.sources)
        check_sources(self.variable_names, kwargs.get('sources'))
        if method in ('fdr', 'clr', 'nd'):
            # the level and top_k (of the keywords or of the constructor) of the methods that threshold with them
            from tenex.inference.fdr import check_fdr_options
            check_fdr_options(kwargs.get('fdr', self.fdr), kwargs.get('top_k', self.top_k))
        if method == 'trace':
            from tenex.inference.trace import check_trace_inputs
            from tenex.inference.trace import check_trace_sources
            check_trace_sources(self.variable_names, self.sources)
            check_trace_sources(self.variable_names, kwargs.get('sources'))
            bins = self._held_bins()
            if bins is None:
                raise ValueError("TRACE counts the OutTE and InTE of the bins of a histogram TE result; this "
                                 + ("TE matrix was given as an array" if self._result is None else
                                    "result holds no bins (keep them with compute() or infer_network(outputs=(..., "
                                    "'bins')), density='histogram')")
                                 + ". Run engine.infer_network('trace') or NetWeaver(engine.compute()).infer('trace')")
            if bins.ndim == 3 and bins.shape[2] != 1:
                raise ValueError(f"TRACE requires K=1 bin arrays; the result has shape {tuple(bins.shape)}. Re-run "
                                 f"engine.compute() with a K=1 binning method (e.g. FSBW-L) before passing to TRACE.")
            # tau and the shape of the bins, before the result is read, restored or moved to the host
            check_trace_inputs(self._result.shape, tuple(bins.shape)[:2], self.tau)

    def _surrogate_test_request(self, device, gpus, kwargs):
        """The keywords and the request of infer('surrogate_test'), checked before the result is read, restored or
        released: the options (one set of rules on every route), the kernel, the lag and the bins of the result, the
        rules that need the series length or the device, and the shared memory limit. A keyword of infer() wins over
        the value of the constructor (fdr, sources); sources=None means not given."""
        if self._density == 'gaussian':
            # The surrogates of the Gaussian TE replace the source series and recompute the TE, which needs the data;
            # a TE result holds only the matrix.
            raise ValueError(
                "NetWeaver.infer('surrogate_test') shifts the bins of a histogram TE result; a Gaussian TE result "
                "holds no data to shift. Run engine.infer_network('surrogate_test', density='gaussian', ...) on the "
                "engine, with the options of compute(density='gaussian').")
        if self._result is None:
            raise ValueError(
                "NetWeaver.infer('surrogate_test') shifts the bins of a histogram TE result; a TE matrix given as an "
                "array holds none. Run it on the result of engine.compute(), or engine.infer_network("
                "'surrogate_test').")
        from tenex.inference.surrogate_testing import check_surrogate_test_options
        from tenex.inference.surrogate_testing import check_surrogate_test_request
        kwargs = {key: value for key, value in kwargs.items() if not (key == 'sources' and value is None)}
        if gpus is not None:
            kwargs['devices'] = gpus
        request = {'fdr': self.fdr, **kwargs}
        check_surrogate_test_options(request, n_variables=len(self.variable_names))
        # the device type of the test, as infer() resolves it below
        if device is not None:
            on_cuda = device.type == 'cuda'
        elif self._resident_matrix() is not None or self._released_from is not None:
            on_cuda = True
        else:
            on_cuda = not self._host_default() and torch.cuda.is_available()
        if on_cuda:
            # a malformed shared memory limit is refused before anything is released, on both paths
            from tenex.kernels import _check_shared_memory_limit
            _check_shared_memory_limit()
        if self._held_bins() is None:
            raise ValueError(
                "the result holds no bins, and the surrogate test shifts the bins of the observed TE: keep them "
                "with infer_network(outputs=(..., 'bins')) or compute()")
        tested_sources = request.get('sources', self.sources)
        if tested_sources is not None and np.size(tested_sources) == 0:
            # An empty list leaves no pair to test.
            from tenex.native import EMPTY_SOURCES_MESSAGE
            raise ValueError(EMPTY_SOURCES_MESSAGE)
        n_time = self._surrogate_series_length(request)
        if n_time is not None:
            # the bin counts of the result and K of its bins: the kernel and path rules that need them are checked
            # here too, before anything is released
            counts = {key: value for key, value in (('b_max', self.bin_max),
                                                    ('bin_max_alg', getattr(self._result, 'bin_max_alg', None)),
                                                    ('n_per_var', self.n_bins))
                      if value is not None}
            shape = np.shape(self._held_bins())
            check_surrogate_test_request({'tau': self.tau, **counts, **request},
                                         _kernel_name(self.kernel, strict=False)
                                         if isinstance(self.kernel, str) else None, n_time,
                                         device, on_cuda or bool(gpus),
                                         n_kernels=int(shape[2]) if len(shape) == 3 else 1)
        return kwargs, request

    @keeps_current_device(_infer_uses_cuda)
    @scoped
    @retries_out_of_memory
    def infer(self, method: str = 'fdr', *, devices=None, verbose: bool | None = None, **options) -> NetworkResult:
        """
        Run one inference method on the TE matrix.

        Parameters
        ----------
        method  : 'fdr' (default), 'surrogate_test', 'trace', 'point', 'clr' or 'nd'.
        devices : where the method runs. None uses the device of a CUDA result, the CPU for CPU or Metal results,
                  otherwise 'cuda:0' (the CPU without CUDA). Metal scores are copied to the host on first use.
                  The CPU ('cpu'), one device (an
                  index, 'cuda:N' or a torch.device) or a list of GPU indices: the surrogate test and POINT take the
                  list; TRACE runs on the whole list when every GPU of it holds the bins of the result, else on its
                  first GPU; the other methods run on its first GPU. A type that is not a device and an index
                  that names no GPU raise TypeError or ValueError naming devices, before any work.
        verbose : print [TENEX] status messages during the call; None (default) keeps the global setting
                  (tenex.set_verbose), True or False sets it for the call only.
        **options : the options of the method; another keyword raises TypeError, before any work.
                  'fdr'            fdr, top_k, sources, dpi_trim, dpi_trim_threshold (the values of the constructor
                                   by default).
                  'surrogate_test' n_surrogates, shuffle_method, block_length, p_method ('pooled', 'scaled_chi2',
                                   'mc'), n_strata, min_distinct, strata_key, seed, fdr and sources (the values of
                                   the constructor by default). The bins, bin counts, kernel, lag and series are read
                                   from the result (a histogram TransferEntropyResult with its bins).
                  'trace'          n_cutoff_draws (100), z_threshold (2.0). TRACE takes the TE of every pair and the
                                   bins of a histogram result with K = 1 (a source list that does not name every
                                   variable raises ValueError).
                  'point'          the options of POINT (alpha, fdr, n_surrogates, seed, test, shuffle_method,
                                   random_stream, conditions, pruning, final_test, max_steps) on the bins of a
                                   histogram result computed with coarsening=False.
                  'clr'            fdr, top_k, sources, statistics.
                  'nd'             fdr, top_k, sources, spectral_norm, solve, scale, clr.

        Returns
        -------
        NetworkResult. 'fdr': grn after DPI trimming when dpi_trim=True (pre_trim_grn the edges before it);
        'surrogate_test': grn, observed_te, mean_surrogate_te, std_surrogate_te, effective_te, p_values and the
        settings of the test, plan['path'] and plan['path_reason']; 'trace': grn and trace (TRACEDetails), fdr None;
        'point': grn and point (POINTDetails); 'clr', 'nd': grn. fdr is None where no Benjamini-Hochberg step
        selects the edges (top_k > 0, 'trace').
        """
        with _verbosity(verbose):
            return self._infer(method, devices, options)

    def _infer(self, method, devices, kwargs) -> NetworkResult:
        # The method, its options, devices, the source lists (of the constructor and of the keyword), fdr and top_k
        # and the inputs of TRACE: one set of rules for every method, checked before the result is read, restored,
        # released or moved to the host.
        device, gpus = _resolve_devices(devices)
        self._check_request(method, device, gpus, kwargs)
        request = None
        if method == 'surrogate_test':
            # the request is checked before the result is read, restored or released; the room of the devices is
            # checked once the path is known (the established path below, which counts the copies it releases)
            from tenex.inference.surrogate_testing import _room_deferred
            with _room_deferred():
                kwargs, request = self._surrogate_test_request(device, gpus, kwargs)
        # the GPUs of the call are held from its first device work (the memory checks and plans of the methods
        # included), after the checks of the method and its options, to its end (tenex._device_calls)
        defer_for_call(self._call_gpus(device, gpus))
        resident = self._resident_matrix()
        if method == 'point':
            return self._point(device, gpus, resident, kwargs)
        if (method == 'surrogate_test' and resident is None and self._released_from is not None
                and not self._native_once_restored(device, request)):
            # the established path: the room of its host store is checked before the released copies are made
            # again, so that a refused request leaves them released
            from tenex.inference.surrogate_testing import check_surrogate_store
            from tenex.inference.surrogate_testing import check_surrogate_loop_memory
            store = {'sources': self.sources, **request}
            check_surrogate_store(store, self.kernel, self._surrogate_series_length(store),
                                  device if device is not None else self._released_from, len(self.variable_names))
            # and the device memory of its loop
            place = torch.device(device if device is not None else self._released_from)
            if place.type == 'cuda' or store.get('devices'):
                check_surrogate_loop_memory({'b_max': self.bin_max, 'n_per_var': self.n_bins, **store},
                                            _kernel_name(self.kernel, strict=False)
                                            if isinstance(self.kernel, str) else None, self._held_bins(), place)
        if resident is None and self._released_from is not None and method in self._DEVICE_METHODS:
            # The device copies released for an earlier method are made again (from the host copies, the
            # same values) when the device has room for them, so this method reads them on the device.
            if self._restore(device):
                resident = self._resident_matrix()
        if isinstance(resident, PairBlock) and method != 'fdr':
            # the methods other than fdr read the (n, n) matrix: made on the device from the pair values
            resident = self._result.matrix_device
        if self._result is None and isinstance(self._matrix, torch.Tensor) and self._matrix.is_cuda:
            # a CUDA tensor given as the matrix is read on its device as a device-resident result is
            resident = self._matrix
        if device is None:
            if resident is not None:
                # A device-resident result is analyzed on its device.
                device = resident.device
            elif self._host_default():
                device = torch.device('cpu')
            else:
                device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        elif device.type == 'cuda' and device.index is None:
            device = torch.device('cuda', torch.cuda.current_device())
        plan = {'device': str(device)}
        if gpus is not None:
            plan['devices'] = [f'cuda:{index}' for index in gpus]

        if method == 'surrogate_test':
            return self._surrogate_test(device, gpus, resident, kwargs, request, plan)
        if method == 'trace':
            return self._trace(device, gpus, resident, kwargs, plan)

        params = dict(fdr=self.fdr, top_k=self.top_k, sources=self.sources)
        if method == 'fdr':
            params.update(dpi_trim=self.dpi_trim, dpi_trim_threshold=self.dpi_trim_threshold)
        params.update(kwargs)
        # fdr runs on the device copy of a device-resident result, with the arithmetic and GRNs of the host path
        # (tenex.inference.fdr). clr and nd read the device copy when it is on the requested device; otherwise the
        # device copies of the result are moved to the host first, so that the method has the device memory they
        # held (the values are unchanged).
        if resident is not None and (method == 'fdr' or resident.device == device):
            matrix = resident
        else:
            if resident is not None and self._result is not None:
                self._result.release_device()
                self._released_from = resident.device
            matrix = self.matrix
        output = self._run(get_method(method), matrix, device, params)
        level = None if params['top_k'] else params['fdr']
        if method == 'fdr':
            if params['dpi_trim']:
                pre_trim_grn, grn = output
            else:
                pre_trim_grn, grn = None, output
            return NetworkResult('fdr', self._density, grn, variable_names=self.variable_names,
                                 pre_trim_grn=pre_trim_grn, fdr=level, plan=plan)
        return NetworkResult(method, self._density, output, variable_names=self.variable_names, fdr=level,
                             plan=plan)

    def _run(self, method_obj, matrix, device, params, release=True):
        """method_obj.infer(matrix, variable_names, device, **params), with the blocks cached by PyTorch for earlier
        work returned to a CUDA device before (the CUDA extensions of the method allocate there) and after it."""
        if device.type == 'cuda':
            hold_pending()
            release_cache(device, None)
        try:
            return method_obj.infer(matrix, self.variable_names, device, **params)
        finally:
            if device.type == 'cuda':
                # The blocks of the method's temporaries go back to the device for the next stage (a native call
                # allocates outside PyTorch).
                del matrix
                release_cache(device, None)

    def _surrogate_test(self, device, gpus, resident, kwargs, request, plan) -> NetworkResult:
        """infer('surrogate_test'): natively on the device-resident bins of a native result when the request is the
        pooled test with the shifts that the native backend reproduces (decided before any computation), else the
        established loop over the surrogates."""
        from tenex.inference.surrogate_testing import native_forward_reason
        if resident is None:
            established_reason = 'the result is not device-resident'
        else:
            established_reason = native_forward_reason(self._result, device, request,
                                                       request.get('sources', self.sources))
        if established_reason is None:
            from tenex.inference.surrogate_testing import native_surrogate_test
            # The native test reads the observed TE from the device copy of the TE matrix. When the test does not
            # fit the memory that the process can take on the device (_native_test_bytes against device_room, with
            # the copy there) but fits it without that copy (decided before the call), the copy is moved to the host
            # for the test, which then computes the observed TE from the bins, and the next method that reads the
            # device makes it again (see _restore). The room without the copy is read after its segments go back to
            # the device (the cache of PyTorch emptied): a copy that shares its segments with other tensors gives
            # none back. When the test fits with the copy, or does not fit without it either (the native test then
            # refuses), the copy stays.
            matrix = self._result._matrix.device
            if matrix is not None:
                from tenex._memory_plan import device_room
                from tenex.inference.surrogate_testing import _native_test_bytes
                need = _native_test_bytes(self._result, request)
                del matrix
                if need > device_room(device):
                    self._result._matrix.release_device()
                    release_cache(device, need)
                    if need <= device_room(device):
                        self._released_from = device
                    else:
                        self._result._matrix.restore_device(device)
            try:
                return native_surrogate_test(self._result, self.variable_names, device, request)
            finally:
                release_cache(device)
        vprint(f"[TENEX] surrogate_test: established path ({established_reason})")
        from tenex.inference.surrogate_testing import IMPLICIT_ESTABLISHED_REASONS
        if device.type == 'cuda' and established_reason in IMPLICIT_ESTABLISHED_REASONS:
            warn_once('surrogate_test_established',
                      f"surrogate_test on CUDA: {established_reason}, so the PyTorch-orchestrated loop over the "
                      "surrogates runs instead of the native test; result.plan['path_reason'] records this. A native "
                      "result of engine.compute() on one GPU, without sources and with at most 255 bins for each "
                      "gene, runs natively.")
        # the bins, bin counts, kernel and lag of the result; the fdr and sources of the constructor unless given
        params = dict(fdr=self.fdr, sources=self.sources, bin_data=self.bins, n_per_var=self.n_bins,
                      b_max=self.bin_max, kernel=self.kernel, tau=self.tau)
        if getattr(self._result, 'bin_max_alg', None) is not None:
            params['bin_max_alg'] = int(self._result.bin_max_alg)
        if getattr(self._result, 'segments', None) is not None:
            # a result of several series: the surrogates shuffle every source within each series
            params['segments'] = self._result.segments
            params['n_samples'] = self._result.n_samples
        params = {key: value for key, value in params.items() if value is not None or key == 'sources'}
        params.update(kwargs)
        # the host memory of the surrogate store of the established path, before anything is released
        from tenex.inference.surrogate_testing import check_surrogate_store
        from tenex.inference.surrogate_testing import check_surrogate_loop_memory
        check_surrogate_store(params, params.get('kernel'), self._surrogate_series_length(params), device,
                              len(self.variable_names))
        # and the device memory of its loop
        if device.type == 'cuda' or params.get('devices'):
            kernel = params.get('kernel')
            from tenex.inference.surrogate_testing import _releasing
            with _releasing(self._result if resident is not None else None):
                check_surrogate_loop_memory(params, _kernel_name(kernel, strict=False)
                                            if isinstance(kernel, str) else None, params.get('bin_data'), device)
        if resident is not None:
            self._result.release_device()
            self._released_from = resident.device
        output = self._run(get_method('surrogate_test'), self.matrix, device, params)
        output.plan['path_reason'] = established_reason
        return output

    def _trace(self, device, gpus, resident, kwargs, plan) -> NetworkResult:
        """infer('trace'): the matrix and the bins of a device-resident result on their device (one GPU), else their
        host copies, with the lag of the result (and for several series the bins of its lag pairs)."""
        trace_resident = (resident is not None and self._result.bins_device is not None
                          and device == resident.device and not (gpus and len(gpus) > 1))
        bins = self._result.bins_device if trace_resident else self.bins
        tau = self.tau
        segments = getattr(self._result, 'segments', None)
        if segments is not None:
            # a result of several series: the bins of its lag pairs within the series and their lag, so that
            # OutTE and InTE count the pairs of its TE
            from tenex.transferentropy import _trace_bins
            bins, tau = _trace_bins(bins, segments, tau, self._result.n_samples)
        if trace_resident:
            matrix = resident
        else:
            if resident is not None:
                self._result.release_device()
                self._released_from = resident.device
            matrix = self.matrix
        params = dict(bin_data=bins, tau=tau, devices=gpus, **kwargs)
        grn, details = self._run(get_method('trace'), matrix, device, params)
        return NetworkResult('trace', self._density, grn, variable_names=self.variable_names, n_surrogates=None,
                             fdr=None, trace=details, plan=plan)

    def _point(self, device, gpus, resident, kwargs) -> NetworkResult:
        """infer('point'): POINT on the bins of the result (tenex.inference.point.POINTMethod, which refuses a
        Gaussian result, an array and a result whose bins were merged)."""
        if device is None:
            if resident is not None:
                device = resident.device
            elif self._host_default():
                device = torch.device('cpu')
            else:
                device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        options = dict(kwargs)
        options.setdefault('sources', self.sources)
        grn, details = get_method('point').infer(None, self.variable_names, device, result=self._result,
                                                 devices=gpus, **options)
        plan = {'device': str(device)}
        if gpus is not None:
            plan['devices'] = [f'cuda:{index}' for index in gpus]
        return NetworkResult('point', self._density, grn, variable_names=self.variable_names,
                             n_surrogates=options.get('n_surrogates', 100), fdr=options.get('fdr'),
                             point=details, plan=plan)

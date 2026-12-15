"""Native device-resident TENEX pipeline (private).

The public entries are :meth:`TransferEntropyEngine.compute`,
:meth:`TransferEntropyEngine.infer_network` and :func:`tenex.trajectory_grn`,
which run this backend by default. The functions of this module are private:
:func:`_run_native_pipeline` (one GPU) and :func:`_run_native_te_multi`
(several GPUs) are the native stage of ``compute(backend="native")`` without
its result wrapping, and the paper timing harness (benchmarks/run_benchmark.py)
calls them by these names.

This module is the native backend. It accepts a NumPy expression matrix at the
Python boundary, transfers it directly to CUDA, and executes preprocessing, TE computation,
the pooled surrogate test with BH thresholding, and optional DPI trimming inside one C++/CUDA
extension. Without surrogates the edges come from the 'fdr' method of
``tenex.inference.fdr`` (the FDR rule) on the TE matrix of the run, read on its
device, which keeps its candidates and edges in PyTorch tensors.
A CUDA tensor (or another CUDA DLPack producer) is used where it is, without a
host transfer. The intermediate arrays of the native stages are owned by the native backend and
are never represented as PyTorch or CuPy objects. Inputs that cannot coexist with the required CUDA
workspaces are transferred in bounded row chunks by the C++ orchestrator.
"""

from __future__ import annotations

import atexit
from dataclasses import dataclass

import numpy as np
import torch

from tenex._current_device import cuda_available
from tenex._current_device import keeps_current_device
from tenex._device_calls import hold_for_call
from tenex._device_calls import scoped
from tenex._dtype import host_array, host_indices, output_precision
from tenex._memory_plan import retries_out_of_memory


@dataclass(frozen=True)
class _NativeResult:
    """Final outputs of the native pipeline (private: the public results are TransferEntropyResult and
    NetworkResult, built from it by the engine and by trajectory_grn)."""

    matrix: np.ndarray | None
    edge_sources: np.ndarray
    edge_targets: np.ndarray
    edge_scores: np.ndarray
    mean_surrogate_te: np.ndarray | None
    std_surrogate_te: np.ndarray | None
    effective_te: np.ndarray | None
    p_values: np.ndarray | None
    bin_arrs: np.ndarray | None
    # Largest number of bins of a gene set by the binning algorithm, without
    # a limit (bin_max_alg), and in the TE computation (bin_max). bin_max_dev is
    # the largest number for which every gene pair fits in the opt-in shared
    # memory of the device: the limit of the default coarsening (TNX-HTE-C),
    # which follows the GPU model (24 for 64 KB, 28 for 99 KB, 38 for 228 KB).
    bin_max_alg: int
    bin_max: int
    bin_max_dev: int
    shared_memory_pairs: int
    global_memory_pairs: int
    timings: dict[str, float]
    # Number of bins of every gene (int32), returned with device outputs.
    n_per_var: object = None
    # Values of the computed pairs (return_pair_te). Without sources target by target (targets ascending, and for
    # each target the sources ascending without the target), with sources source by source (sources in the given
    # order, and for each source the targets ascending without the source). A CUDA tensor with device outputs,
    # else a NumPy array.
    te_pairs: object = None

    def to_numpy(self, *, output_dtype=None, index_dtype=None):
        """Host copies of the outputs: the score arrays in ``output_dtype`` ('float16', 'float32' or 'float64'; None
        keeps their dtype), the p-values in their own dtype, the index arrays in ``index_dtype`` (None keeps their
        dtype, 'auto' takes the smallest integer type that holds them, a type that cannot hold them raises)."""
        precision = output_precision(output_dtype)
        return dict(matrix=host_array(self.matrix, precision),
                    edge_sources=host_indices(self.edge_sources, index_dtype),
                    edge_targets=host_indices(self.edge_targets, index_dtype),
                    edge_scores=host_array(self.edge_scores, precision),
                    mean_surrogate_te=host_array(self.mean_surrogate_te, precision),
                    std_surrogate_te=host_array(self.std_surrogate_te, precision),
                    effective_te=host_array(self.effective_te, precision),
                    p_values=host_array(self.p_values),
                    bin_arrs=host_indices(self.bin_arrs, index_dtype),
                    n_per_var=host_indices(self.n_per_var, index_dtype),
                    te_pairs=host_array(self.te_pairs, precision))


# An empty list of sources is an error on every route: None means every pair.
EMPTY_SOURCES_MESSAGE = "sources is empty; give at least one source, or sources=None for every pair"


def _series_argument(segments) -> dict:
    """The segments argument of the native entries: the series starts as an int64 array, or nothing for one
    series."""
    if segments is None:
        return {}
    return {'segments': np.ascontiguousarray(segments, dtype=np.int64)}


def _real_number(value, name: str) -> float:
    """``value`` as a float when it is a real number, the type rule of ``kp`` and of the quantile ``q``. A 0-d NumPy
    array or tensor of an integer or float type is a number. A bool, a complex number (also of a NumPy type, an array
    or a tensor), a string, bytes or another object with a buffer (bytearray, memoryview), an array or tensor of
    bools, of strings, of bytes or of Python objects, and an array or tensor with dimensions raise TypeError naming
    ``name``. An integer beyond the float range is an infinite value."""
    dtype = getattr(value, "dtype", None)
    if isinstance(dtype, torch.dtype):
        real = dtype != torch.bool and not dtype.is_complex
    elif dtype is not None:
        try:
            real = np.dtype(dtype).kind in "iuf"
        except TypeError:
            real = False
    else:
        real = not isinstance(value, (str, bytes, bytearray, memoryview, bool, complex))
        if real:
            try:
                memoryview(value)
                real = False                # float() reads the text of a buffer
            except TypeError:
                pass
    if not real or getattr(value, "ndim", 0) != 0:
        raise TypeError(f"{name} must be a number; got {value!r}")
    try:
        return float(value)
    except OverflowError:
        return float("inf") if value > 0 else float("-inf")
    except (TypeError, ValueError):
        raise TypeError(f"{name} must be a number; got {value!r}") from None


def check_kp(kp, binning_method=None) -> float:
    """The rule of ``kp`` on every route, applied before any kernel runs.

    ``kp`` is a finite real number that is not negative (a bool is not a number here, as for the other options). The
    kernels take it as a float32 value, so a value above the float32 range counts as not finite. ``binning_method='FSBW'`` sets the bin width to ``kp`` standard
    deviations and needs ``kp > 0`` as a float32 value. ``binning_method=None`` skips that part (binarization, or
    a caller that checks the method itself). Returns ``kp`` as a float. A 0-d NumPy array or tensor of an integer
    or float type is a number. A complex number (also of a NumPy type, an array or a tensor), a string, bytes, a
    bytearray or another object with a buffer, an array or tensor of bools, of strings, of bytes or of Python objects,
    and an array or tensor with dimensions raise TypeError (:func:`_real_number`).
    """
    value = _real_number(kp, "kp")
    if not np.isfinite(value) or value < 0.0 or value > float(np.finfo(np.float32).max):
        raise ValueError(f"kp must be finite and not negative; got {kp!r}")
    if (binning_method is not None and str(binning_method).strip().lower().replace("_", "-") == "fsbw"
            and float(np.float32(value)) <= 0.0):
        raise ValueError(f"binning_method='FSBW' takes kp standard deviations as the bin width and needs kp > 0; "
                         f"got {kp!r}")
    return value


def _check_bin_count_types(num_bins, bin_max_fix):
    """``num_bins`` and ``bin_max_fix`` are integers or None, as in ``compute()``: a bool, a float or a string
    raises a TypeError before the range checks."""
    for name, value in (("num_bins", num_bins), ("bin_max_fix", bin_max_fix)):
        if value is not None and (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer))):
            raise TypeError(f"{name} must be an integer or None")


def _source_indices(variable_names, sources, n_vars: int):
    if sources is None:
        return None
    if variable_names is None:
        # row indices: integers only (a bool, a float or a name raises a TypeError, names need variable_names)
        requested = np.asarray(sources)
        if requested.size == 0:
            raise ValueError(EMPTY_SOURCES_MESSAGE)
        items = requested.reshape(-1).tolist()
        if any(isinstance(item, (str, bytes)) for item in items):
            raise TypeError(f"sources holds names, which need variable_names; without variable_names sources are the "
                            f"row indices of the source genes (integers); got {sources!r}")
        if requested.dtype.kind not in "iu" and not (requested.dtype == object and all(
                isinstance(item, (int, np.integer)) and not isinstance(item, (bool, np.bool_)) for item in items)):
            raise TypeError(f"sources without variable_names are row indices (integers); got {sources!r}")
        if any(not -2 ** 63 <= int(item) < 2 ** 63 for item in items):
            raise ValueError("source index is out of range")
        indices = requested.astype(np.int64)
    else:
        names = np.asarray(variable_names)
        if names.shape != (n_vars,):
            raise ValueError(
                f"variable_names must have shape ({n_vars},), got {names.shape}"
            )
        # the one rule and the messages of the engine and NetWeaver, as a 1-D array in the order given
        from tenex.inference import source_names
        requested = source_names(sources, names)
        lookup = {name: index for index, name in enumerate(names.tolist())}
        indices = np.asarray([lookup[name] for name in requested.tolist()], dtype=np.int32)
    if indices.ndim != 1:
        raise ValueError("sources must be one-dimensional")
    if indices.size == 0:
        raise ValueError(EMPTY_SOURCES_MESSAGE)
    if len(np.unique(indices)) != len(indices):
        raise ValueError("sources must not contain duplicates")
    if ((indices < 0) | (indices >= n_vars)).any():
        raise ValueError("source index is out of range")
    return indices.tolist()


_BINNING_MODES = {
    "fsbw-l": 0,
    "default": 0,
    "fsbw": 1,
    "fsbw-r": 2,
    "fsbn": 3,
    "log": 4,
    "fsbq": 5,
    "k-means": 6,
    "fsbw-b": 9,
    "fsbw-i": 10,
    "fsbw-t": 11,
}

_BINARY_MODES = {
    "detection": 0,
    "mean": 1,
    "median": 2,
    "quantile": 3,
}


# FSBQ whose qcut probabilities reach np.percentile as percentages: the rule of pandas.qcut under pandas 2.x, the
# one FSBQ rule of TENEX whatever pandas is installed (tenex.fasttenet_discretizer._quantile_codes on the CPU).
_FSBQ_PERCENTAGES = 12


def _binning_code(binning_method: str) -> tuple[str, int]:
    if not isinstance(binning_method, str):
        raise TypeError(f"binning_method must be the name of a binning method (str); got {binning_method!r}")
    method_key = binning_method.lower().replace("_", "-")
    if method_key not in _BINNING_MODES:
        raise ValueError(
            f"native binning method {binning_method!r} is not available. "
            f"choose one of {sorted(_BINNING_MODES)}"
        )
    if method_key == "fsbq":
        return method_key, _FSBQ_PERCENTAGES
    return method_key, _BINNING_MODES[method_key]


def _bin_columns(n_samples: int, binning_mode, binarization_mode: int) -> int:
    """The time points of the bins that the native pipeline makes from ``n_samples`` samples (its work_time): 2 n - 1
    for FSBW-I without a binarization (it adds the midpoint between neighboring samples), else n. ``binning_mode`` is
    a binning method name or its code (_binning_code) and ``binarization_mode`` the code of _pipeline_options (-1
    without a binarization). The shifts of the surrogate test move the sources along these columns, so their offsets
    and the surrogate count of a request follow from them (as NetWeaver.infer('surrogate_test') reads them from the
    bins of a result)."""
    if isinstance(binning_mode, str):
        binning_mode = _BINNING_MODES.get(binning_mode.lower().replace("_", "-"))
    if int(binarization_mode) < 0 and binning_mode == _BINNING_MODES["fsbw-i"]:
        return 2 * int(n_samples) - 1
    return int(n_samples)


def _pipeline_options(
    *,
    n_vars: int,
    n_time: int | None,
    binarization,
    quantile,
    kp,
    tau,
    num_bins,
    bin_max_fix,
    coarsening,
    fdr,
    n_surrogates,
    infer_network,
    n_strata,
    min_distinct,
    dpi,
    binning_method=None,
    trim_threshold=0.0,
):
    """Check the scalar options; returns (binarization mode, coarsening, dpi).

    ``n_time=None`` skips the cell-count check, which the native code applies
    after it has selected the cells of a trajectory, and ``n_vars=None`` both
    checks of the shape (the checks of the options before the data are
    converted or transferred). ``fdr``, ``dpi`` and
    ``trim_threshold`` follow the rules of ``infer_network``: ``fdr`` a finite
    number in (0, 1], ``dpi`` None (the default of the route), True or False,
    ``trim_threshold`` a finite number (TypeError for another type,
    ValueError for a value outside the range, NaN or an infinite value).
    """
    if binarization is None:
        binarization_mode = -1
    else:
        if not isinstance(binarization, str):
            raise TypeError(f"binarization must be the name of a binarization method (str) or None; "
                            f"got {binarization!r}")
        binary_key = binarization.lower().replace("_", "-")
        if binary_key not in _BINARY_MODES:
            raise ValueError(
                f"native binarization {binarization!r} is not available. "
                f"choose one of {sorted(_BINARY_MODES)}"
            )
        binarization_mode = _BINARY_MODES[binary_key]
    if not 0.0 <= _real_number(quantile, "quantile") <= 1.0:
        raise ValueError("quantile must lie in [0, 1]")
    check_kp(kp, None if binarization is not None else binning_method)
    _check_bin_count_types(num_bins, bin_max_fix)
    if isinstance(tau, bool) or not isinstance(tau, (int, np.integer)):
        raise TypeError(f"tau must be an integer >= 1; got {tau!r}")
    for name, value in (("n_surrogates", n_surrogates), ("n_strata", n_strata), ("min_distinct", min_distinct)):
        # integers, as for infer_network and NetWeaver (a bool, a float or a string is not)
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
            raise TypeError(f"{name} must be an integer (got {type(value).__name__})")
    if tau < 1:
        raise ValueError(f"tau must be an integer >= 1; got {tau!r}")
    if n_vars is not None and (n_vars < 2 or (n_time is not None and n_time <= tau)):
        raise ValueError("data must contain at least two variables and more cells than tau")
    if num_bins is not None and num_bins < 2:
        raise ValueError("num_bins must be at least 2 when specified")
    if binarization is None:
        from tenex.fasttenet_discretizer import warn_ignored_num_bins
        warn_ignored_num_bins(binning_method, num_bins)
    if bin_max_fix is not None and not 2 <= bin_max_fix <= 255:
        raise ValueError("bin_max_fix must lie in [2, 255] when specified")
    from tenex.inference.fdr import check_fdr_options
    check_fdr_options(fdr, 0)
    _check_trimming(dpi, trim_threshold)
    if n_surrogates not in (0,) and not 3 <= n_surrogates <= 1024:
        raise ValueError("n_surrogates must be 0 or lie in [3, 1024]")
    if not infer_network and n_surrogates:
        raise ValueError("n_surrogates requires infer_network=True")
    if n_strata < 1:
        raise ValueError("n_strata must be positive")
    if n_strata > 1024:
        raise ValueError("n_strata must be at most 1024")
    if min_distinct < 1:
        raise ValueError("min_distinct must be positive")
    if dpi is None:
        dpi = n_surrogates == 0
    resolved_coarsening = True if coarsening is None else bool(coarsening)
    return binarization_mode, resolved_coarsening, bool(dpi)


def _check_trimming(dpi, trim_threshold) -> None:
    """The DPI options of the pipeline with the rules of infer_network: dpi None, True or False and trim_threshold
    a finite number (TypeError for another type, ValueError for NaN or an infinite value)."""
    if dpi is not None and not isinstance(dpi, (bool, np.bool_)):
        raise TypeError(f"dpi must be True, False or None; got {dpi!r}")
    if isinstance(trim_threshold, (bool, np.bool_)) or not isinstance(trim_threshold, (int, float, np.integer,
                                                                                        np.floating)):
        raise TypeError(f"trim_threshold must be a number; got {trim_threshold!r}")
    try:
        finite = bool(np.isfinite(float(trim_threshold)))
    except OverflowError:                       # an integer beyond the float range
        finite = False
    if not finite:
        raise ValueError(f"trim_threshold must be a finite number; got {trim_threshold!r}")


def _device_index(device):
    """The CUDA device index of the ``device`` option of the pipeline: None, an index (Python or NumPy integer),
    'cuda', 'cuda:N' or a torch.device of type cuda. Another device (for example 'cpu') or type, and an index that
    names no GPU of this host (negative, or not below torch.cuda.device_count()), raise ValueError naming the
    option, before any work: the native pipeline runs on CUDA devices."""
    if device is None:
        return None
    if isinstance(device, (int, np.integer)) and not isinstance(device, (bool, np.bool_)):
        return _existing_device(int(device), device)
    given = _given_cuda_index(device)
    if given is not None:
        return _existing_device(given, device)
    try:
        resolved = torch.device(device)
    except (TypeError, RuntimeError, ValueError):
        resolved = None
    if resolved is None or resolved.type != "cuda":
        raise ValueError(f"device must name a CUDA device (an index, 'cuda:N' or a torch.device of type cuda); got "
                         f"{device!r}. The native pipeline runs on CUDA devices")
    if resolved.index is None:
        if not torch.cuda.is_available():
            return _existing_device(0, device)
        return torch.cuda.current_device()
    return _existing_device(int(resolved.index), device)


def _given_cuda_index(device):
    """The index of a 'cuda:N' string as written (a Python integer of any size), else None. torch.device keeps the
    index in 8 bits ('cuda:255' reads as the current device, 'cuda:256' as cuda:0 and 'cuda:999' as cuda:-25), so the
    index is read from the string before torch.device sees it."""
    if isinstance(device, str):
        import re
        match = re.fullmatch(r"cuda:([0-9]+)", device)
        if match is not None:
            return int(match.group(1))
    return None


def _host_gpu_indices() -> str:
    """The text "GPU indices of this host: [...]" of the errors for an index that names no GPU."""
    return f"GPU indices of this host: {list(range(torch.cuda.device_count()))}"


def _existing_device(index: int, device) -> int:
    """``index`` when it names a GPU of this host (0 to torch.cuda.device_count() - 1), else ValueError naming the
    option ``device`` as given."""
    count = torch.cuda.device_count()
    if not 0 <= index < count:
        raise ValueError(f"device={device!r} names no GPU of this host ({_host_gpu_indices()})")
    return index


def _check_seed(seed) -> int:
    """The seed of the surrogate test: an integer in [0, 2**64 - 1] (TypeError for another type, ValueError out of
    range). Surrogate k is drawn from the key of surrogate k of the seed, a SplitMix64 output (see
    tenex.inference.surrogate_testing._surrogate_key)."""
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)):
        raise TypeError(f"seed must be an integer (got {type(seed).__name__})")
    if not 0 <= int(seed) <= 2 ** 64 - 1:
        raise ValueError(f"seed must be a non-negative integer at most 2**64 - 1 (got {seed})")
    return int(seed)


def _current_binarization(binarization, binarization_mode):
    """The binarization of checked options under its current name (a deprecated name warned once in the check),
    or None."""
    if binarization is None:
        return None
    return next(name for name, mode in _BINARY_MODES.items() if mode == binarization_mode)


def _check_device_options(options: dict, caller: str) -> dict:
    """The keyword options of :func:`_run_device` given to ``caller`` (trajectory_grn), checked before any
    transfer, conversion or pseudotime run: an unknown name raises TypeError, and the values take the checks of
    :func:`_pipeline_options` (without the shape of the data), of the binning method and of the seed. Returns the
    options with the binarization under its current name."""
    import inspect
    parameters = inspect.signature(_run_device).parameters
    names = [name for name, parameter in parameters.items()
             if parameter.kind is inspect.Parameter.KEYWORD_ONLY and name != "device"]
    unknown = sorted(set(options) - set(names))
    if unknown:
        raise TypeError(f"{caller}() got unexpected keyword arguments {unknown}")
    given = {name: options.get(name, parameters[name].default) for name in names}
    _binning_code(given["binning_method"])
    binarization_mode, _, _ = _pipeline_options(
        n_vars=None, n_time=None, binarization=given["binarization"], quantile=given["quantile"], kp=given["kp"],
        tau=given["tau"], num_bins=given["num_bins"], bin_max_fix=given["bin_max_fix"],
        coarsening=given["coarsening"], fdr=given["fdr"], n_surrogates=given["n_surrogates"],
        infer_network=given["infer_network"], n_strata=given["n_strata"], min_distinct=given["min_distinct"],
        dpi=given["dpi"], binning_method=given["binning_method"], trim_threshold=given["trim_threshold"])
    _check_seed(given["seed"])
    checked = dict(options)
    if "binarization" in checked:
        checked["binarization"] = _current_binarization(given["binarization"], binarization_mode)
    return checked


def _native_extension():
    # The native pipeline has no run-time build: its compiled module is loaded in every mode, after the check of
    # its build tag, once in a process (load_compiled).
    from tenex._device_calls import hold_pending
    hold_pending()                  # the first native work of a call takes its pending GPUs
    from tenex.kernels import _loader
    from tenex import _memory_plan
    module = _loader.load_compiled("native_pipeline")
    # The refusals of its plans. Its plans keep their own share of the room (the retry of the native pipeline), not the
    # share of a retry of a Python stage around a native call, so such a retry gives them to the caller at once, unless
    # the module takes the share of the Python retry (set_plan_share).
    follows = hasattr(module, "set_plan_share")
    if follows:
        _memory_plan.add_share_hook(module.set_plan_share)
    for name in ("BinsDoNotFitError", "PlanRefusalError", "PlanRefusalRuntimeError"):
        if hasattr(module, name):
            _memory_plan.register_refusal_type(getattr(module, name), follows_share=follows)
    return module


def release_upload_rings() -> int:
    """Free the page-locked host memory that the native backend keeps for uploads.

    A host-to-device copy of at least 1 GiB of the native backend goes through a page-locked ring of its GPU (256 MiB
    of host memory). These are the copies of the expression rows of a call: the whole matrix (on one GPU, and on
    each GPU of a call on several GPUs that bin all genes each), the block of genes of each GPU when the GPUs of a
    call share the binning, and the blocks of genes that a GPU bins one after the other when the binning of all genes
    does not fit it; each of them whole or in the chunks of genes that the call uploads, and for sparse rows their
    index and value arrays, each counted alone. The surrogate store of a streamed pooled surrogate test that is kept
    in host memory takes the ring when the store is at least 1 GiB (4 bytes for each surrogate value of each tested
    pair; its tiles then all go through the ring). Smaller copies, and rows of a selection or another order of the
    cells (gathered on the host), take pageable copies, and a call with no larger copy makes no ring. The ring of a
    GPU is made before the work of the first call whose plan foresees such a copy (or at such a copy that the plan
    did not foresee) and kept for the later calls of the process, so that a call does not allocate, fault in and
    register host memory again. This function frees the rings (a ring that a running call
    uses goes when that call ends) and returns how many it let go; the next such copy makes the ring of its GPU
    again. The rings are also freed at interpreter exit. A child process made by fork starts without rings (it leaves
    those of its parent alone and makes its own). Copies move the same bytes with a kept ring, with a new one and
    without one. Nothing is loaded when the native extension was not used.
    """
    from tenex.kernels import _loader
    module = _loader._loaded.get("native_pipeline")
    if module is None or not hasattr(module, "release_upload_rings"):
        return 0
    return int(module.release_upload_rings())


def _release_upload_rings_at_exit() -> None:
    """release_upload_rings at interpreter exit, while the CUDA runtime is still loaded (errors are not raised)."""
    try:
        release_upload_rings()
    except Exception:
        pass


atexit.register(_release_upload_rings_at_exit)


def _result(raw) -> _NativeResult:
    return _NativeResult(
        matrix=raw["te_matrix"],
        edge_sources=raw["edge_sources"],
        edge_targets=raw["edge_targets"],
        edge_scores=raw["edge_te"],
        mean_surrogate_te=raw["mean_surrogate_te"],
        std_surrogate_te=raw["std_surrogate_te"],
        effective_te=raw["effective_te"],
        p_values=raw["p_values"],
        bin_arrs=raw["bin_arrs"],
        bin_max_alg=int(raw["bin_max_alg"]),
        bin_max=int(raw["bin_max"]),
        bin_max_dev=int(raw["bin_max_dev"]),
        shared_memory_pairs=int(raw["shared_memory_pairs"]),
        global_memory_pairs=int(raw["global_memory_pairs"]),
        timings={key: float(value) for key, value in raw["timings"].items()},
        n_per_var=raw.get("n_per_var"),
        te_pairs=raw.get("te_pairs"),
    )


def _cuda_tensor(data) -> torch.Tensor | None:
    """``data`` as a CUDA tensor when it is CUDA memory (torch or DLPack), else None."""
    if isinstance(data, torch.Tensor):
        return data if data.is_cuda else None
    if isinstance(data, np.ndarray) or not hasattr(data, "__dlpack_device__"):
        return None
    try:
        device_type = int(data.__dlpack_device__()[0])
    except Exception:
        return None
    # DLPack device type 2 is CUDA device memory.
    return torch.from_dlpack(data) if device_type == 2 else None


class SparseRows:
    """A gene-by-cell matrix in compressed sparse rows for the native backend: ``indptr`` (int64, n_vars + 1),
    ``indices`` (int32, cells increasing within each row, no repeats) and ``values`` (float32); a cell without an
    entry holds 0. Only the entries are transferred to the GPU. ``toarray()`` gives the dense float32 matrix."""

    def __init__(self, indptr, indices, values, shape):
        self.indptr = np.ascontiguousarray(indptr, dtype=np.int64)
        self.indices = np.ascontiguousarray(indices, dtype=np.int32)
        from tenex.transferentropy import _float32_sparse_values
        self.values = _float32_sparse_values(self.indptr, values, int(shape[1]))
        self.shape = (int(shape[0]), int(shape[1]))
        self.ndim = 2
        self.dtype = np.dtype(np.float32)

    @classmethod
    def from_scipy(cls, matrix, variable_names=None):
        """The canonical compressed rows of a SciPy sparse matrix or array (CSR, CSC or another format). A refused
        conversion to float32 names the gene with ``variable_names`` (one name for each row)."""
        rows = matrix.tocsr()
        if rows.dtype != np.float32 and not rows.has_canonical_format:
            # Repeated entries of a cell are summed in the type of the data before the conversion.
            rows = rows.copy()
            rows.sum_duplicates()
        if rows.dtype != np.float32:
            from tenex.transferentropy import _float32_sparse_values
            rows = type(rows)((_float32_sparse_values(rows.indptr, rows.data, rows.shape[1], variable_names),
                               rows.indices, rows.indptr), shape=rows.shape)
        if not rows.has_canonical_format:
            rows = rows.copy()
            rows.sum_duplicates()               # sorts the indices of every row and merges repeated cells
        return cls(rows.indptr, rows.indices, rows.data, rows.shape)

    @property
    def nnz(self) -> int:
        return int(self.values.shape[0])

    def native(self):
        """The tuple the native extension takes for compressed sparse rows."""
        return (self.indptr, self.indices, self.values, self.shape[0], self.shape[1])

    def toarray(self) -> np.ndarray:
        dense = np.zeros(self.shape, dtype=np.float32)
        rows = np.repeat(np.arange(self.shape[0]), np.diff(self.indptr))
        dense[rows, self.indices] = self.values
        return dense


def _checked_float32(data, variable_names):
    """Dense data that are not a float32 NumPy array as C-contiguous float32 rows, converted with the checks of the
    engine (:func:`tenex.transferentropy._float32_values`): ValueError naming the gene for a finite value outside
    the float32 range or for two distinct values of a gene that the conversion makes one value."""
    from tenex.transferentropy import _float32_values
    return _float32_values(data, 0, variable_names)


def _checked_float32_tensor(tensor: torch.Tensor, variable_names) -> torch.Tensor:
    """A CUDA tensor of more than two bytes per value that is not float32, converted on the host with the checks of
    :func:`_checked_float32` and returned to its device. Other tensors are returned as they are (float32 holds every
    value of one or two bytes, and the native backend refuses complex values)."""
    if tensor.is_complex() or tensor.dtype == torch.bool or tensor.element_size() <= 2:
        return tensor
    values = _checked_float32(tensor.detach().cpu().numpy(), variable_names)
    return torch.from_numpy(values).to(tensor.device)


def _sparse_rows(data, variable_names=None):
    """SparseRows of a SciPy sparse matrix or array, or of a SparseRows; None for any other input."""
    if isinstance(data, SparseRows):
        return data
    if hasattr(data, 'tocsr') and hasattr(data, 'nnz') and hasattr(data, 'format'):
        if len(data.shape) != 2:
            raise ValueError("data must be a two-dimensional gene-by-cell matrix")
        return SparseRows.from_scipy(data, variable_names)
    return None


def _gene_count(data):
    """The number of rows (genes) of a two-dimensional gene-by-cell input, read from its shape without converting
    it, or None when it has none (the conversion checks such an input)."""
    shape = getattr(data, "shape", None)
    if shape is None:
        try:
            shape = np.shape(data)
        except (TypeError, ValueError):
            return None
    return int(shape[0]) if len(shape) == 2 else None


def _check_sources_early(variable_names, sources, data) -> None:
    """The sources (names against variable_names, indices against the genes) checked with the rules of
    _source_indices before the device, any conversion or transfer of the data."""
    rows = _gene_count(data)
    if sources is not None and rows is not None:
        _source_indices(variable_names, sources, rows)


def _mirror_of(mirror, segments):
    """The mirror switch of the native pooled test: None (the default) for one series, which the native pipeline
    resolves after binning by the default rule of the surrogate test (the mirrored window when the series is long for
    its bins, else the circular shift: tenex.inference.surrogate_testing.default_shuffle), False for several series
    (their sources are rotated), else the given bool (TypeError for another type, ValueError for mirror=True with
    several series)."""
    if mirror is None:
        return None if segments is None else False
    if not isinstance(mirror, (bool, np.bool_)):
        raise TypeError(f"mirror must be True, False or None (got {type(mirror).__name__})")
    if mirror and segments is not None:
        raise ValueError("mirror=True applies to one series; the surrogates of several series rotate their sources")
    return bool(mirror)


def _shift_arguments(mirror, segments) -> dict:
    """The keywords of the shift for the native entries: mirror, and mirror_auto for the default of one series."""
    value = _mirror_of(mirror, segments)
    return {'mirror': bool(value), 'mirror_auto': value is None}


@keeps_current_device(cuda_available)
@scoped
def _run_native_pipeline(
    data,
    variable_names=None,
    sources=None,
    *,
    binning_method: str = "FSBW-L",
    binarization: str | None = None,
    num_bins: int | None = None,
    quantile: float = 0.5,
    device: int | None = None,
    kp: float = 0.5,
    tau: int = 1,
    coarsening: bool | None = None,
    bin_max_fix: int | None = None,
    fdr: float = 0.01,
    dpi: bool | None = None,
    trim_threshold: float = 0.0,
    n_surrogates: int = 0,
    seed: int = 42,
    n_strata: int = 10,
    min_distinct: int = 10,
    return_te: bool = True,
    return_bins: bool = False,
    infer_network: bool = True,
    device_outputs: bool = False,
    return_pair_te: bool = False,
    cell_order=None,
    samples_first: bool = False,
    segments=None,
    mirror: bool | None = None,
) -> _NativeResult:
    """Run the native CUDA pipeline.

    ``mirror`` selects the shift of the sources of the pooled surrogate test: True the window of the mirrored series
    [x, reversed(x)] at an offset in [ceil(0.1 T), floor(1.9 T)], False the circular shift (rotations at the guard
    max(1, ceil(T / 10)) or more from the observed alignment), the same offsets and values as
    shuffle_method='mirror' and 'circular' of NetWeaver. The pooled null of one series takes the symmetric guard
    (tenex.inference.surrogate_testing._SymmetricGuard). None (the default) is the default rule of the test
    (tenex.inference.surrogate_testing.default_shuffle): for one series the pipeline takes the mirrored window when
    the series is long for its bins after binning, else the circular shift, and records its choice in
    timings['pooled_mirror'] (1 or 0); several series (``segments``) rotate their sources (mirror=True with segments
    is a ValueError).

    ``segments`` (the first cell of each series of data of several series, increasing from 0) takes the lag pairs
    within each series only: the bins of all cells, the TE of the lag pairs of the series.

    With ``device_outputs=True`` the TE matrix, the statistics matrices, the
    bins and the bin counts are CUDA tensors that stay on the device; the
    edges are NumPy arrays. A run whose binning or TE stage does not fit the
    device memory bins the genes in blocks and computes the TE in tiles of
    genes from the final bins in host memory (the same values); its TE
    matrix, pair values, bins and bin counts are then NumPy arrays also with
    ``device_outputs=True``.

    The input is a gene-by-cell matrix whose cells are already in pseudotime
    order: a NumPy array (transferred to CUDA device ``device``, default 0)
    or a CUDA tensor, CuPy array or other CUDA DLPack producer, which is read
    in place on its own device (``device``, when given, must name that
    device). Data that are not float32 are converted to float32 with the
    checks of ``TransferEntropyEngine`` (a ValueError naming the gene for a
    value outside the float32 range or for two distinct values of a gene that
    become one), a CUDA tensor through a copy on the host. The final outputs
    are NumPy arrays. The intermediate storage of the native stages is
    allocated and retained by the C++/CUDA backend. The native path implements
    every registered discretizer, dense remapping, automatic or fixed
    coarsening, exact global-memory fallback, TE computation, the pooled
    surrogate test, BH correction, DPI trimming, and edge extraction. The
    FDR rule (``n_surrogates=0``) takes the TE matrix of the run on its
    device and selects the edges with the 'fdr' method of
    ``tenex.inference.fdr`` (z-score, Benjamini-Hochberg, DPI with ``dpi``),
    whose candidates and edges are PyTorch tensors on that device. When the
    pair values and the TE matrix of the run do not fit the device together,
    it selects from the pair values in place (the same edges) and assembles
    the TE matrix after DPI, only with ``return_te``: on the device with
    ``device_outputs`` when it fits there, else as a NumPy array. ``fdr``,
    ``dpi`` and ``trim_threshold`` follow the rules of ``infer_network``:
    ``fdr`` a finite number in (0, 1], ``dpi`` None, True or False and
    ``trim_threshold`` a finite number (TypeError for another type,
    ValueError otherwise). These options, the other options, ``device``
    (ValueError for another device than a GPU of this host) and the shared
    memory limit of the device are checked before any work: before the
    data are converted to float32 or moved to the device.

    ``return_bins=True`` includes the final binned array in the result for
    reproducibility checks. It is disabled by default, so bin data remains on
    the device during normal end-to-end execution.

    The native ``k-means`` discretizer performs one-dimensional k-means++
    initialization and Lloyd updates in device-resident buffers, including the
    order-sensitive float32 accumulation and empty-cluster behavior required
    to preserve the established TENEX result.

    Every discretizer follows the FastTENET/MATE partition semantics. Supported
    native configurations are required to reproduce the reference path's final
    bins, TE matrix, statistical outputs, selected edge pairs, and selected-edge
    values bit for bit. A CUDA input gives the same results as the same values
    passed as a NumPy array.
    """
    from tenex.kernels import _check_shared_memory_limit
    _check_shared_memory_limit()            # before any conversion, binning or device transfer
    # every option, before any conversion or transfer of the data (the checks of the shape of the data follow it)
    _binning_code(binning_method)
    binarization_mode, _, _ = _pipeline_options(
        n_vars=None, n_time=None, binarization=binarization, quantile=quantile, kp=kp, tau=tau,
        num_bins=num_bins, bin_max_fix=bin_max_fix, coarsening=coarsening, fdr=fdr,
        n_surrogates=n_surrogates, infer_network=infer_network, n_strata=n_strata,
        min_distinct=min_distinct, dpi=dpi, binning_method=binning_method, trim_threshold=trim_threshold)
    _check_seed(seed)
    binarization = _current_binarization(binarization, binarization_mode)
    _check_sources_early(variable_names, sources, np.asarray(data).T if samples_first else data)
    device = _device_index(device)
    options = dict(
        binning_method=binning_method, binarization=binarization, num_bins=num_bins,
        quantile=quantile, kp=kp, tau=tau, coarsening=coarsening,
        bin_max_fix=bin_max_fix, fdr=fdr, dpi=dpi, trim_threshold=trim_threshold,
        n_surrogates=n_surrogates, seed=seed, n_strata=n_strata,
        min_distinct=min_distinct, return_te=return_te, return_bins=return_bins,
        infer_network=infer_network, device_outputs=device_outputs, mirror=_mirror_of(mirror, segments))
    tensor = _cuda_tensor(data)
    if tensor is None and device is None and torch.cuda.device_count() == 0:
        # a host input runs on CUDA device 0 by default
        raise ValueError("device=None selects CUDA device 0 for a host input, and this host has no GPU (CUDA "
                         "devices: 0); the native pipeline runs on CUDA devices")
    if tensor is not None:
        if return_pair_te:
            raise ValueError("return_pair_te applies to a NumPy input")
        if device is not None and device != tensor.device.index:
            raise ValueError(
                f"device={device} was requested but the CUDA input is on {tensor.device}; "
                "TENEX does not copy between GPUs")
        if tensor.dtype != torch.float32:
            tensor = _checked_float32_tensor(tensor, variable_names)
        result, _ = _run_device(tensor, None, None, variable_names, sources,
                                device=device, **options)
        return result
    if return_pair_te and infer_network:
        raise ValueError("return_pair_te requires infer_network=False")
    # A SciPy sparse matrix (or SparseRows) goes as compressed rows: only its entries are transferred.
    sparse = _sparse_rows(data, variable_names) if cell_order is None and not samples_first else None
    if samples_first and not (isinstance(data, np.ndarray) and data.dtype == np.float32):
        # (a cell-by-gene matrix of another type: its float32 gene-by-cell copy, with the checks of the genes)
        data, samples_first = _checked_float32(np.asarray(data).T, variable_names), False
    if sparse is None and not (isinstance(data, np.ndarray) and data.dtype == np.float32):
        data = _checked_float32(data, variable_names)
    matrix = sparse if sparse is not None else np.asarray(data, dtype=np.float32, order="C")
    if matrix.ndim != 2:
        raise ValueError("data must be a two-dimensional gene-by-cell matrix")
    # cell_order (the selected cells, in order) and samples_first (a cell-by-gene matrix, from trajectory_grn): the
    # rows of the selected cells are gathered on the host as the native stages read them
    n_genes = matrix.shape[1] if samples_first else matrix.shape[0]
    n_cells = len(cell_order) if cell_order is not None else (matrix.shape[0] if samples_first else matrix.shape[1])
    source_indices = _source_indices(variable_names, sources, n_genes)
    _, binning_code = _binning_code(binning_method)
    # The native backend checks the values on the device while it transfers them (ValueError for a NaN or
    # infinite value, and for a value <= 0 with the log method).
    binarization_mode, resolved_coarsening, dpi = _pipeline_options(
        n_vars=n_genes, n_time=n_cells, binarization=binarization,
        quantile=quantile, kp=kp, tau=tau, num_bins=num_bins,
        bin_max_fix=bin_max_fix, coarsening=coarsening, fdr=fdr,
        n_surrogates=n_surrogates, infer_network=infer_network, n_strata=n_strata,
        min_distinct=min_distinct, dpi=dpi, binning_method=binning_method, trim_threshold=trim_threshold)
    seed = _check_seed(seed)
    # the GPU of the call is held from here, after the checks, to its end (one TENEX call at a time on each GPU)
    hold_for_call([0 if device is None else device])
    native_pipeline = _native_extension()
    # the FDR rule (no surrogates) selects the edges with the 'fdr' method on the TE matrix of the run, or on its
    # pair values when the matrix and the pair values do not fit the device together
    zscore = bool(infer_network) and int(n_surrogates) == 0
    run_device = int(0 if device is None else device)
    zscore_pairs = zscore and _zscore_pair_values(
        n_genes, source_indices, run_device, n_cells, return_bins and device_outputs)

    raw = native_pipeline.run(
        matrix.native() if sparse is not None else matrix,
        binning_code,
        binarization_mode,
        int(num_bins or 0),
        float(quantile),
        int(0 if device is None else device),
        float(kp),
        int(tau),
        resolved_coarsening,
        int(bin_max_fix or 0),
        source_indices,
        float(fdr),
        bool(dpi),
        float(trim_threshold),
        int(n_surrogates),
        int(seed),
        int(n_strata),
        int(min_distinct),
        bool((return_te or zscore) and not zscore_pairs),
        bool(return_bins),
        bool(infer_network and not zscore),
        bool(device_outputs or zscore),
        bool(return_pair_te or zscore_pairs),
        **({} if cell_order is None and not samples_first else dict(
            cell_order=None if cell_order is None else np.asarray(cell_order, dtype=np.int64),
            samples_first=bool(samples_first))),
        **_series_argument(segments),
        # the shift of the pooled surrogate test (only read when it runs)
        **(_shift_arguments(mirror, segments) if infer_network and int(n_surrogates) > 0 else {}),
    )
    if zscore:
        _zscore_network(raw, variable_names, source_indices, run_device, fdr, dpi,
                        trim_threshold, return_te, device_outputs)
    return _result(raw)


# The route of the FDR rule takes the pair values of the run instead of its TE matrix (_zscore_pair_values): None
# decides from the memory that the process can take on the device before the run; True or False sets it (tests of the
# routes). The edges and the outputs do not depend on it.
_ZSCORE_PAIR_VALUES = None


def _zscore_pair_values(n_vars, source_indices, device, n_cells, device_bins) -> bool:
    """Whether the route of the FDR rule of a run asks for the pair values instead of the TE matrix: when the pair
    values (4 bytes for each pair), the n x n matrix that a run assembles beside them and the 32-bit bins that stay on
    the device (``device_bins``) do not fit the memory that the process can take on the device before the run. The
    selection then reads the pair values in place, and the matrix is assembled after the selection and DPI, only
    when it is returned."""
    if _ZSCORE_PAIR_VALUES is not None:
        return bool(_ZSCORE_PAIR_VALUES)
    from tenex._memory_plan import device_reserved_bytes
    from tenex._memory_plan import device_room
    n = int(n_vars)
    pairs = (n if source_indices is None else len(source_indices)) * (n - 1)
    # (each in its segments of the PyTorch allocator, which take at least the pages of cudaMalloc)
    target = torch.device("cuda", int(device))
    need = device_reserved_bytes(target, 4 * pairs, 4 * n * n, 4 * n * int(n_cells) if device_bins else 0)
    return need > device_room(target)


def _zscore_network(raw, variable_names, source_indices, device, fdr, dpi, trim_threshold, return_te,
                    device_outputs):
    """The edges of the FDR rule (n_surrogates=0) in ``raw``: the 'fdr' method of tenex.inference.fdr
    (z-score, Benjamini-Hochberg and, with dpi, DPI trimming) on the TE matrix of the run, on CUDA device
    ``device``, so that the edges are those of NetWeaver(result).infer('fdr') and infer_network(method='fdr') bit
    for bit. The edges keep the pair order of the native backend (without sources the targets ascending and the
    sources ascending for each target, with sources the sources in the given order and the targets ascending for
    each source). The timings 'fdr' and 'dpi' hold the seconds of the two steps. The run kept its outputs on the
    device: without return_te the TE matrix is dropped, and without device_outputs the TE matrix and the bins are
    copied to NumPy arrays of the types of a run with host outputs (and the bin counts are dropped).

    A run that returned its pair values instead of the matrix (raw['te_pairs'], see _zscore_pair_values) is
    selected from them in place (the same values in the same order, so the same edges), and the matrix is
    assembled from them after DPI, only with return_te: on the device with device_outputs when it fits there,
    else on the host. Outputs that a run returned on the host (NumPy) stay there: the selection then takes the
    host matrix (or the pair values on the device when they fit there)."""
    import time
    from tenex.inference.fdr import FDRMethod
    from tenex.inference.fdr import _trim
    pair_values = raw.get("te_pairs")
    raw["te_pairs"] = None
    n = int(raw["n_vars"])
    names = np.arange(n) if variable_names is None else np.asarray(variable_names)
    sources = None if source_indices is None else names[np.asarray(source_indices, dtype=np.int64)]
    where = torch.device("cuda", device)
    start = time.perf_counter()
    edges = None
    values = None
    if pair_values is not None:
        from tenex.inference.fdr import _require_finite_pairs
        from tenex.result import PairBlock
        values = _device_pair_values(pair_values, where)
        src_idx = None if source_indices is None else np.asarray(source_indices, dtype=np.int64)
        count = (n if src_idx is None else len(src_idx)) * (n - 1)
        held = values if values is not None else torch.from_numpy(np.ascontiguousarray(pair_values).reshape(-1))
        if values is None or _require_finite_pairs(PairBlock(held, np.arange(1), n), n, src_idx, count):
            # host pair values that do not fit the device, or +inf values (the FDR rule over the finite values of
            # the matrix route): the matrix, selected as the matrix of the run
            raw["te_matrix"] = _assemble_pairs([values if values is not None else pair_values], n, source_indices,
                                               where if values is not None else None)
            values = None
        del held
    pair_values = None
    if values is not None:
        from tenex.inference import make_grn
        from tenex.inference.fdr import _select_pair_values
        pairs, te, edges = _select_pair_values(values, n, src_idx, n if src_idx is None else 0, float(fdr),
                                               bool(dpi), where)
        grn = make_grn(names, pairs, te)
        del pairs, te
    else:
        matrix = raw["te_matrix"]
        grn = FDRMethod().infer(matrix, names, where, fdr=float(fdr), top_k=0, sources=sources, dpi_trim=False)
    selected = time.perf_counter()
    if dpi:
        # the rule and the evaluation of the 'fdr' method on the selected edges (only the number of rows of the
        # placeholder matrix is read)
        grn = _trim(np.empty((n, 0), dtype=np.float32), names, grn.pairs, np.asarray(grn.edge_scores), where, 512,
                    float(trim_threshold), edges=edges)
    edges = None
    done = time.perf_counter()
    pairs = np.asarray(grn.pairs, dtype=np.int64).reshape(-1, 2)
    values_out = np.asarray(grn.edge_scores, dtype=np.float32)
    if source_indices is None:
        order = np.lexsort((pairs[:, 0], pairs[:, 1]))          # the pair order of the native backend
    else:
        slot = np.zeros(n, dtype=np.int64)
        slot[np.asarray(source_indices, dtype=np.int64)] = np.arange(len(source_indices))
        order = np.lexsort((pairs[:, 1], slot[pairs[:, 0]]))
    pairs, values_out = pairs[order], values_out[order]
    raw["edge_sources"] = np.ascontiguousarray(pairs[:, 0], dtype=np.int32)
    raw["edge_targets"] = np.ascontiguousarray(pairs[:, 1], dtype=np.int32)
    raw["edge_te"] = np.ascontiguousarray(values_out)
    if values is not None:
        # the matrix of the pair values, only when it is returned (the pair values are handed over, so that they can
        # leave the device before the matrix is made)
        box = [values]
        del values
        raw["te_matrix"] = _assemble_pairs(box, n, source_indices, where if device_outputs else None) \
            if return_te else None
        del box
    timings = dict(raw["timings"])
    timings["fdr"] = selected - start
    timings["dpi"] = done - selected if dpi else 0.0
    timings["total"] = float(timings.get("total", 0.0)) + (time.perf_counter() - start)
    raw["timings"] = timings
    if not return_te:
        raw["te_matrix"] = None
    if not device_outputs:
        if isinstance(raw["te_matrix"], torch.Tensor):
            raw["te_matrix"] = raw["te_matrix"].cpu().numpy()
        if isinstance(raw["bin_arrs"], torch.Tensor):
            raw["bin_arrs"] = _host_bins(raw["bin_arrs"], int(raw["bin_max"]))
        raw["n_per_var"] = None


def _device_pair_values(values, device):
    """The pair values of a run as a contiguous float32 tensor on ``device``: a CUDA tensor as it is, host values
    copied there when they fit the memory that the process can take there (with the selection beside them), else
    None."""
    if isinstance(values, torch.Tensor) and values.is_cuda:
        return values.reshape(-1)
    host = np.ascontiguousarray(values, dtype=np.float32).reshape(-1)
    from tenex._memory_plan import device_reserved_bytes
    from tenex._memory_plan import device_room
    from tenex.inference.fdr import _selection_bytes
    if device_reserved_bytes(device, host.nbytes) + _selection_bytes(host.size) > device_room(device):
        return None
    return torch.from_numpy(host).to(device)


def _assemble_pairs(box, n, source_indices, device):
    """The n x n float32 TE matrix of the pair values of a run (``box``: a list that holds them, a CUDA tensor or a
    host array, emptied here; without sources target by target, with sources source by source in the order of
    ``source_indices``): the value of pair i -> j in entry (i, j), zero elsewhere (the matrix that the run
    assembles). On ``device`` when it is given and the matrix fits there (the pair values are moved to the host
    first when the two do not fit together), else a NumPy array. The entries are copied, in blocks of rows of what
    the memory holds."""
    from tenex._memory_plan import device_room
    from tenex._memory_plan import fits
    from tenex._memory_plan import fitting_items
    from tenex._memory_plan import host_room
    from tenex._memory_plan import items
    values = box.pop()
    n = int(n)
    matrix_bytes = 4 * n * n
    if isinstance(values, torch.Tensor) and values.is_cuda:
        values = values.reshape(-1)
        # (the matrix in the segments of the PyTorch allocator, beside the pair values that the device holds)
        if device is None or not fits(device_room(device), matrix_bytes, device=device):
            # a host matrix, or a device matrix that does not fit beside the pair values: the pair values go to the
            # host, in chunks of what the host holds beside the matrix
            host = np.empty(values.numel(), dtype=np.float32)
            step = items(values.numel(), 4, host_room(), matrix_bytes, unknown=1 << 24)
            for start in range(0, values.numel(), step):
                host[start:start + step] = values[start:start + step].cpu().numpy()
            values = host
    else:
        values = np.ascontiguousarray(values, dtype=np.float32).reshape(-1)
    if device is not None and not fits(device_room(device), matrix_bytes, device=device):
        device = None                       # the matrix does not fit the device: a host matrix
    matrix = np.zeros((n, n), dtype=np.float32) if device is None else torch.zeros(
        (n, n), dtype=torch.float32, device=device)

    def put(rows, block):
        if device is not None and isinstance(block, np.ndarray):
            block = torch.from_numpy(np.ascontiguousarray(block)).to(device)
        matrix[rows] = block
    width = n - 1
    if source_indices is not None:
        for slot, row in enumerate(np.asarray(source_indices, dtype=np.int64)):
            line = values[slot * width:(slot + 1) * width]
            put((row, slice(0, row)), line[:row])
            put((row, slice(row + 1, n)), line[row:])
        return matrix
    if n < 2:
        return matrix
    # without sources entry (i, j) holds value j (n - 1) + i - (i > j): over the (n - 1) x n view V[i, j] = value
    # i + j (n - 1), entry (i, j) is V[i, j] above the diagonal and V[i - 1, j] below it (row 0 has no entry below,
    # row n - 1 none above: a row of V stands in for them, and the diagonal is set to zero after)
    if isinstance(values, torch.Tensor):
        view = torch.as_strided(values, (width, n), (1, width))
        columns = torch.arange(n, device=values.device)
        # a block of rows: the mask (1 byte a value), the joined rows above and below (4 each) and the selected
        # values (4), in the segments of the PyTorch allocator
        step = fitting_items(n, lambda rows: (rows * n, 4 * rows * n, 4 * rows * n, 4 * rows * n),
                             device_room(values.device), device=device)

        def block_rows(first, last):
            return torch.arange(first, last, device=values.device)

        def join(parts):
            return torch.cat(parts)
        where = torch.where
    else:
        view = np.lib.stride_tricks.as_strided(values, shape=(width, n), strides=(4, 4 * width), writeable=False)
        columns = np.arange(n)
        step = items(n, 13 * n, host_room(), unknown=max(1, (1 << 26) // n))

        def block_rows(first, last):
            return np.arange(first, last)

        def join(parts):
            return np.concatenate(parts)
        where = np.where
    for first in range(0, n, step):
        last = min(n, first + step)
        upper = columns[None, :] > block_rows(first, last)[:, None]
        above = view[first:min(last, width)]
        below = view[max(first - 1, 0):last - 1]
        if first == 0:
            below = join((view[:1], below))
        if last == n:
            above = join((above, view[width - 1:width]))
        put(slice(first, last), where(upper, above, below))
        del upper, above, below
    if device is None:
        np.fill_diagonal(matrix, 0.0)
    else:
        matrix.fill_diagonal_(0.0)
    return matrix


# Values of a chunk of the copy of 32-bit device bins to 16-bit host bins (as the native backend narrows them): None
# takes as many as the available host memory holds for their int32 host copy (2^24 where it is unknown), an integer
# sets the number (tests of the chunks). The bins do not depend on it.
_NARROW_CHUNK = None


def _host_bins(bins: torch.Tensor, bin_max: int) -> np.ndarray:
    """The final bins of a run with device outputs as a run with host outputs returns them: uint8 and uint16 bins
    as they are, 32-bit bins as uint16 when ``bin_max`` is at most 65535 (copied in chunks of _NARROW_CHUNK values,
    no device copy) and as int32 otherwise."""
    if bins.dtype != torch.int32 or bin_max > 65535:
        return bins.cpu().numpy()
    host = np.empty(tuple(bins.shape), dtype=np.uint16)
    flat, out = bins.reshape(-1), host.reshape(-1)
    if _NARROW_CHUNK is not None:
        chunk = max(1, int(_NARROW_CHUNK))
    else:
        from tenex._memory_plan import host_room
        from tenex._memory_plan import items
        # the pages of the new uint16 array are taken as it is written: they count as held
        chunk = items(flat.numel(), 4, host_room(), host.nbytes, unknown=1 << 24)
    for start in range(0, flat.numel(), chunk):
        out[start:start + chunk] = flat[start:start + chunk].cpu().numpy()
    return host


@keeps_current_device(cuda_available)
@scoped
def _run_device(
    expression: torch.Tensor,
    pseudotime: torch.Tensor | None,
    selector: torch.Tensor | None,
    variable_names,
    sources,
    *,
    device: int | None = None,
    binning_method: str = "FSBW-L",
    binarization: str | None = None,
    num_bins: int | None = None,
    quantile: float = 0.5,
    kp: float = 0.5,
    tau: int = 1,
    coarsening: bool | None = None,
    bin_max_fix: int | None = None,
    fdr: float = 0.01,
    dpi: bool | None = None,
    trim_threshold: float = 0.0,
    n_surrogates: int = 0,
    seed: int = 42,
    n_strata: int = 10,
    min_distinct: int = 10,
    return_te: bool = True,
    return_bins: bool = False,
    infer_network: bool = True,
    device_outputs: bool = False,
    mirror: bool | None = None,
):
    """Native pipeline on a CUDA gene-by-cell tensor.

    With a ``pseudotime`` vector (and an optional ``selector``) the native
    code selects the cells, orders them by the float32 pseudotime with a
    stable sort and gathers their columns on the device. Returns the
    :class:`_NativeResult` and the cell order (int64 CUDA tensor, or
    None without a pseudotime and selector).
    """
    from tenex.kernels import _check_shared_memory_limit
    _check_shared_memory_limit()            # before any binning on the device
    if expression.ndim != 2:
        raise ValueError("data must be a two-dimensional gene-by-cell matrix")
    device = _device_index(device)
    if device is not None and device != expression.device.index:
        raise ValueError(
            f"device={device} was requested but the CUDA input is on {expression.device}; "
            "TENEX does not copy between GPUs")
    ordered = pseudotime is not None or selector is not None
    source_indices = _source_indices(variable_names, sources, int(expression.shape[0]))
    _, binning_code = _binning_code(binning_method)
    binarization_mode, resolved_coarsening, dpi = _pipeline_options(
        n_vars=int(expression.shape[0]),
        n_time=None if ordered else int(expression.shape[1]),
        binarization=binarization, quantile=quantile, kp=kp, tau=tau,
        num_bins=num_bins, bin_max_fix=bin_max_fix, coarsening=coarsening,
        fdr=fdr, n_surrogates=n_surrogates, infer_network=infer_network,
        n_strata=n_strata, min_distinct=min_distinct, dpi=dpi, binning_method=binning_method,
        trim_threshold=trim_threshold)
    seed = _check_seed(seed)
    # the GPU of the call is held from here, after the checks, to its end (one TENEX call at a time on each GPU)
    hold_for_call([expression.device] + ([] if device is None else [device]))
    native_pipeline = _native_extension()
    if not hasattr(native_pipeline, "run_device"):
        raise RuntimeError(
            "the installed native pipeline extension cannot read CUDA inputs. "
            "Rebuild the CUDA wheel from the current source tree")
    # the FDR rule (no surrogates) selects the edges with the 'fdr' method on the TE matrix of the run, or on its
    # pair values when the matrix and the pair values do not fit the device together
    zscore = bool(infer_network) and int(n_surrogates) == 0
    zscore_pairs = zscore and _zscore_pair_values(
        expression.shape[0], source_indices, int(expression.device.index), expression.shape[1],
        return_bins and device_outputs)
    raw = native_pipeline.run_device(
        expression,
        pseudotime,
        selector,
        binning_code,
        binarization_mode,
        int(num_bins or 0),
        float(quantile),
        float(kp),
        int(tau),
        resolved_coarsening,
        int(bin_max_fix or 0),
        source_indices,
        float(fdr),
        bool(dpi),
        float(trim_threshold),
        int(n_surrogates),
        int(seed),
        int(n_strata),
        int(min_distinct),
        bool((return_te or zscore) and not zscore_pairs),
        bool(return_bins),
        bool(infer_network and not zscore),
        bool(device_outputs or zscore),
        bool(zscore_pairs),
        # the shift of the pooled surrogate test (only read when it runs)
        **(_shift_arguments(mirror, None) if infer_network and int(n_surrogates) > 0 else {}),
    )
    if zscore:
        _zscore_network(raw, variable_names, source_indices, int(expression.device.index), fdr, dpi,
                        trim_threshold, return_te, device_outputs)
    return _result(raw), raw["cell_order"]


@keeps_current_device(cuda_available)
@scoped
@retries_out_of_memory
def _run_native_te_multi(
    data,
    variable_names=None,
    sources=None,
    *,
    devices=(0,),
    binning_method: str = "FSBW-L",
    binarization: str | None = None,
    num_bins: int | None = None,
    quantile: float = 0.5,
    kp: float = 0.5,
    tau: int = 1,
    coarsening: bool | None = None,
    bin_max_fix: int | None = None,
    return_bins: bool = False,
    device_outputs: bool = False,
    segments=None,
) -> _NativeResult:
    """Compute a TE matrix across CUDA devices in the native backend.

    ``segments`` (the first cell of each series of data of several series) takes the lag pairs within each series
    only, as in _run_native_pipeline.

    Data that are not float32 are converted to float32 with the checks of
    ``TransferEntropyEngine`` (a ValueError naming the gene for a value outside
    the float32 range or for two distinct values of a gene that become one).
    Every device bins a block of the genes, the final bins are exchanged
    through page-locked host memory, and every device computes the pairs of a
    block of the sources. The completed TE matrix is assembled in device memory
    of the first device, and with ``return_bins=True`` also the final bins and
    their counts are kept there. With ``device_outputs=True`` these outputs are
    returned as CUDA tensors on the first device; otherwise as NumPy arrays
    (same values, types and layout).

    A gene with more than 255 bins (possible with ``coarsening=False``) takes
    a host route instead. Every device then bins the complete matrix and
    computes the pairs of its block of the sources in one single-device run,
    and the pair values are gathered into a TE matrix on the host. The outputs
    are then NumPy arrays also with ``device_outputs=True``, and the bins are
    those of the first device. Every device computes the same bins, so the
    matrix has the bits of one device.

    When the binning of a block of genes does not fit the memory of its
    device, the genes are binned in smaller blocks; when the complete bins
    and the TE of a block of sources do not fit a device, every device
    computes its sources in tiles of genes from the final bins in host
    memory. The TE matrix, the bins and their counts are then NumPy arrays
    also with ``device_outputs=True`` (the same values).

    Automatic coarsening (``coarsening`` None or True without
    ``bin_max_fix``, TNX-HTE-C) merges the bins on every device to one limit,
    the smallest bin_max_dev of the devices: the limit follows the opt-in shared
    memory of the GPU models, never the load. A fixed ``bin_max_fix`` (or
    ``coarsening=False``) gives the same bits on every GPU model. On devices of different shared memory
    the call bins again with that limit on every device, so the matrix, the
    bins and ``bin_max_dev`` are those of one run on the device with the least
    shared memory, as ``backend="torch"`` plans.
    """
    from tenex.kernels import _check_shared_memory_limit
    _check_shared_memory_limit()            # before any conversion, binning or device transfer
    # every option before any conversion or transfer: the values first, then the GPUs of this host
    if isinstance(devices, (int, np.integer)) and not isinstance(devices, (bool, np.bool_)):
        devices = [devices]                     # one GPU index, as in compute()
    if isinstance(devices, (str, bytes)) or not hasattr(devices, "__iter__"):
        raise TypeError(f"devices must be a GPU index or a list of GPU indices (got {type(devices).__name__})")
    devices = list(devices)
    for index in devices:
        if isinstance(index, (bool, np.bool_)) or not isinstance(index, (int, np.integer)):
            raise TypeError(f"devices must hold GPU indices (integers); got {index!r}")
    device_ids = [int(device) for device in devices]
    if not device_ids:
        raise ValueError("devices must contain at least one CUDA device")
    if len(set(device_ids)) != len(device_ids):
        raise ValueError("devices must not contain duplicates")
    if isinstance(tau, bool) or not isinstance(tau, (int, np.integer)):
        raise TypeError(f"tau must be an integer >= 1; got {tau!r}")
    tau = int(tau)
    if tau < 1:
        raise ValueError(f"tau must be an integer >= 1; got {tau!r}")
    if not isinstance(binning_method, str):
        raise TypeError(f"binning_method must be the name of a binning method (str); got {binning_method!r}")
    method_key = binning_method.lower().replace("_", "-")
    modes = {
        "fsbw-l": 0,
        "default": 0,
        "fsbw": 1,
        "fsbw-r": 2,
        "fsbn": 3,
        "log": 4,
        "fsbq": 5,
        "k-means": 6,
        "fsbw-b": 9,
        "fsbw-i": 10,
        "fsbw-t": 11,
    }
    if method_key not in modes:
        raise ValueError(
            f"native binning method {binning_method!r} is not available. "
            f"choose one of {sorted(modes)}"
        )
    # The native backend checks the values on the device while it transfers them (ValueError for a NaN or
    # infinite value, and for a value <= 0 with the log method).
    binary_modes = {"detection": 0, "mean": 1, "median": 2, "quantile": 3}
    if binarization is None:
        binarization_mode = -1
    else:
        if not isinstance(binarization, str):
            raise TypeError(f"binarization must be the name of a binarization method (str) or None; "
                            f"got {binarization!r}")
        binary_key = binarization.lower().replace("_", "-")
        if binary_key not in binary_modes:
            raise ValueError(
                f"native binarization {binarization!r} is not available. "
                f"choose one of {sorted(binary_modes)}"
            )
        binarization_mode = binary_modes[binary_key]
    if not 0.0 <= _real_number(quantile, "quantile") <= 1.0:
        raise ValueError("quantile must lie in [0, 1]")
    check_kp(kp, None if binarization is not None else binning_method)
    _check_bin_count_types(num_bins, bin_max_fix)
    if num_bins is not None and num_bins < 2:
        raise ValueError("num_bins must be at least 2 when specified")
    if binarization is None:
        from tenex.fasttenet_discretizer import warn_ignored_num_bins
        warn_ignored_num_bins(binning_method, num_bins)
    if bin_max_fix is not None and not 2 <= bin_max_fix <= 255:
        raise ValueError("bin_max_fix must lie in [2, 255] when specified")
    _check_sources_early(variable_names, sources, data)
    for index in device_ids:
        if not 0 <= index < torch.cuda.device_count():
            raise ValueError(f"devices={list(device_ids)!r} holds {index!r}, which names no GPU of this host "
                             f"({_host_gpu_indices()})")
    sparse = _sparse_rows(data, variable_names)
    if sparse is None and not (isinstance(data, np.ndarray) and data.dtype == np.float32):
        data = _checked_float32(data, variable_names)
    matrix = sparse if sparse is not None else np.asarray(data, dtype=np.float32, order="C")
    if matrix.ndim != 2:
        raise ValueError("data must be a two-dimensional gene-by-cell matrix")
    if matrix.shape[0] < 2 or matrix.shape[1] <= tau:
        raise ValueError("data must contain at least two variables and more cells than tau")
    source_indices = _source_indices(variable_names, sources, matrix.shape[0])
    resolved_coarsening = True if coarsening is None else bool(coarsening)
    # every GPU of the call (its devices, and the GPU of a CUDA input) is held from here, after the checks, to its end
    # (one TENEX call at a time on each GPU)
    hold_for_call(list(device_ids) + ([data.device] if isinstance(data, torch.Tensor) and data.is_cuda else []))
    native_pipeline = _native_extension()

    raw = native_pipeline.run_multi_te(
        matrix.native() if sparse is not None else matrix,
        device_ids,
        _binning_code(binning_method)[1],
        binarization_mode,
        int(num_bins or 0),
        float(quantile),
        float(kp),
        int(tau),
        resolved_coarsening,
        int(bin_max_fix or 0),
        source_indices,
        bool(return_bins),
        **_series_argument(segments),
    )
    result = _result(raw)
    if not device_outputs and isinstance(result.matrix, torch.Tensor):
        from dataclasses import replace

        from tenex.result import _to_host
        bins = result.bin_arrs
        result = replace(
            result, matrix=_to_host(result.matrix),
            bin_arrs=_to_host(bins) if isinstance(bins, torch.Tensor) else bins,
            n_per_var=None)
    return result


def _te_result(native: _NativeResult, variable_names, source_indices, tau: int, device: int, keep_bins: bool, *,
               bin_max_fix: int | None, coarsening: bool):
    """The TransferEntropyResult of a native run with bins (return_bins): its TE matrix, the bins when ``keep_bins``
    (in the type of the 'torch' backend, as compute() keeps them), the bin limits and the coarsening of the call (the
    TNX-HTE mode read back) and the kernel that compute() records for the same run, so that NetWeaver on the result
    uses the kernel of its TE values. Device outputs stay on the device."""
    from tenex import _memory_plan
    from tenex.kernels import compute_smem_bytes
    from tenex.kernels import query_smem_optin
    from tenex.kernels import component_exclusions
    from tenex.kernels import select_kernel
    from tenex.result import TransferEntropyResult
    from tenex.transferentropy import _device_bins
    bin_max = int(native.bin_max)
    bins = native.bin_arrs
    if isinstance(bins, torch.Tensor):
        if bins.is_cuda and bins.element_size() == 1 and 127 < bin_max <= 32767 and not _memory_plan.fits(
                _memory_plan.device_room(bins.device), 2 * bins.numel(), device=bins.device):
            # uint8 bins of 128 to 255 values become int16: when the int16 copy does not fit beside them on the
            # device, they go to the host and come back as int16 in blocks of rows (the device then holds the int16
            # bins only; the same values)
            host = bins.cpu()
            place = bins.device
            object.__setattr__(native, "bin_arrs", None)            # (the result of the native call is frozen)
            del bins
            _memory_plan.release_cache(place)
            bins = torch.empty(tuple(host.shape), dtype=torch.int16, device=place)
            step = _memory_plan.items(host.shape[0], 2 * max(1, host[0].numel()), _memory_plan.host_room())
            for start in range(0, host.shape[0], step):
                bins[start:start + step].copy_(host[start:start + step].to(torch.int16))
            del host
        bins = _device_bins(bins, bin_max)
        n_per_var = np.asarray(host_array(native.n_per_var), dtype=np.int32)
    else:
        bins = np.asarray(bins)
        # the bin type of the 'torch' backend (values below 128 or 32768 have the same bits in the signed type)
        if bin_max <= 127:
            bins = bins.view(np.int8) if bins.dtype == np.uint8 else bins.astype(np.int8)
        elif bin_max <= 32767:
            bins = bins.view(np.int16) if bins.dtype == np.uint16 else bins.astype(np.int16)
        if native.n_per_var is not None:
            n_per_var = np.asarray(host_array(native.n_per_var), dtype=np.int32)
        else:
            # the bins of each gene are dense, 0 to n_per_var - 1
            n_per_var = (bins.max(axis=(1, 2)).astype(np.int32) + 1 if bins.size
                         else np.zeros(bins.shape[0], np.int32))
    # the kernel that compute() records for the same data: the selection of the 'torch' backend from bin_max_alg,
    # a histogram kernel in place of a matrix kernel (the native backend computes binary data with its histogram
    # kernels)
    bin_max_alg = int(native.bin_max_alg)
    smem_optin = query_smem_optin([device])
    smem_bytes = compute_smem_bytes(bin_max_alg, int(bins.shape[1]), int(bins.shape[2]), int(tau))
    sourced = source_indices is not None
    components = int(bins.shape[2])
    kernel = select_kernel(bin_max_alg, True, smem_optin, smem_bytes, n_per_var, sourced,
                           exclude=component_exclusions(components))
    if kernel.is_matrix_kernel:
        kernel = select_kernel(bin_max_alg, True, smem_optin, smem_bytes, n_per_var, sourced,
                               exclude=component_exclusions(components, {kernel.name}))
    names = np.asarray(variable_names)
    return TransferEntropyResult(
        matrix=native.matrix, variable_names=names, bins=bins if keep_bins else None, n_bins=n_per_var,
        bin_max=bin_max, bin_max_alg=bin_max_alg, bin_max_dev=int(native.bin_max_dev), bin_max_fix=bin_max_fix,
        coarsening=bool(coarsening), tau=int(tau), kernel=kernel.name,
        sources=None if source_indices is None else names[np.asarray(source_indices, dtype=np.int64)],
        backend="native", density="histogram", accelerator="cuda")

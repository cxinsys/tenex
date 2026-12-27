"""The dispatch of the Gaussian POINT backend: the rows on the host go to the engine (point_gaussian.cuh), which makes
its lagged rows on each device."""

from tenex._worker_pool import ThreadPoolExecutor
from numbers import Integral

import numpy as np
import torch

from tenex.gaussian_te import _conditions, segment_starts
from tenex.inference.point import RANDOM_STREAMS
from tenex.inference.point import SHUFFLE_METHODS
from tenex.inference.point import TESTS
from tenex.inference.point import POINTDetails
from tenex.inference.point import POINTStep
from tenex.inference.point import bh_filter
from tenex.inference.point import check_point_alpha
from tenex.inference.point import native_module
from tenex._device_calls import holding_gpus
from tenex._device_calls import carried


@holding_gpus
def run_gaussian_point(inputs, *, devices, tau=1, segment_standardize=True, alpha=0.05,
                       n_surrogates=100, seed=42, test="paper", shuffle_method="sample",
                       random_stream="bijection", fdr=None, pruning=True, final_test=True, max_steps=None):
    """The POINT selection and test stages on Gaussian conditional mutual information scores (the linear
    Gaussian estimate, in bits). Returns a POINTDetails. fdr is None (no Benjamini-Hochberg step) or a level in
    (0, 1]."""
    for name, value, choices in (("test", test, TESTS), ("shuffle_method", shuffle_method, SHUFFLE_METHODS),
                                 ("random_stream", random_stream, RANDOM_STREAMS)):
        if value not in choices:
            raise ValueError(f"{name} must be one of {choices}; got {value!r}")
    if test == "max_statistic" and random_stream == "shared":
        raise ValueError("test='max_statistic' runs on a device stream (random_stream='bijection' or 'device')")
    alpha = check_point_alpha(alpha)
    for name, value, lower, upper in (("tau", tau, 1, 2**31 - 1),
                                      ("n_surrogates", n_surrogates, 1, 2**31 - 1),
                                      ("seed", seed, 0, 2**64 - 1),
                                      ("max_steps", 0 if max_steps is None else max_steps, 0, 2**31 - 1)):
        if isinstance(value, bool) or not isinstance(value, Integral) or not lower <= value <= upper:
            raise ValueError(f"{name} must be an integer in [{lower}, {upper}]")
    if fdr is not None and not final_test:
        raise ValueError("fdr applies to the final joint test; give final_test=True or fdr=None")
    if not isinstance(segment_standardize, (bool, np.bool_)):
        raise TypeError("segment_standardize must be a bool")

    data = inputs["data"].T if inputs["sample_major"] else inputs["data"]
    n_time = inputs["n_time"]
    starts = segment_starts(inputs["segments"], n_time)
    ends = np.append(starts[1:], n_time)
    lengths = ends - starts
    lag_lengths = lengths[lengths > tau] - tau
    if lag_lengths.sum() < 2:
        raise ValueError("Gaussian POINT needs at least two valid lagged rows")
    if shuffle_method == "segment":
        if len(lag_lengths) < 2 or np.any(lag_lengths != lag_lengths[0]):
            raise ValueError("shuffle_method='segment' needs at least two segments of equal length")
    segment = int(lag_lengths[0]) if shuffle_method == "segment" else 1
    lag = np.concatenate([np.arange(start, end - tau) for start, end in zip(starts, ends) if end - start > tau])
    conditions = _conditions(inputs["conditions"], n_time)
    if not devices:
        from tenex._device import apple_silicon
        if not apple_silicon():
            raise ValueError("POINT needs a CUDA device or Apple Silicon")
        from tenex.inference.point import _host_point, check_point_options
        options = check_point_options(tau=tau, alpha=alpha, n_surrogates=n_surrogates, seed=seed, test=test,
                                      shuffle_method=shuffle_method, random_stream=random_stream, fdr=fdr,
                                      pruning=pruning, final_test=final_test, max_steps=max_steps)
        return _host_point(np.ascontiguousarray(data), conditions, starts, inputs["src_idx"], range(data.shape[0]),
                           options, test, shuffle_method, random_stream, gaussian=True,
                           standardize=bool(segment_standardize))
    # (the first uses of the call, stated by every refusal until it reaches them: the code of the extension, the cuBLAS
    # handle of PyTorch and its cuSOLVER handle with the images that eager loading loads with them)
    from tenex._kernel_code import declare_first_use
    declare_first_use(devices[:1 if random_stream == "shared" else data.shape[0]], ("point_cuda",), blas="torch",
                      solver="torch", blas_products=("float64",))     # (the rows of the engine are float64)
    module = native_module()
    if not hasattr(module, "run_gaussian"):
        raise RuntimeError("The POINT extension has no Gaussian backend. Rebuild the TENEX wheel.")

    # (the rows on the host, which each device makes into its lagged rows one block of rows at a time:
    # point_gaussian.cuh Engine::prepare)
    if data.dtype not in (np.float32, np.float64):
        data = data.astype(np.float64)
    host_data = torch.from_numpy(np.ascontiguousarray(data))
    host_conditions = torch.from_numpy(np.ascontiguousarray(conditions))
    host_lag = torch.from_numpy(np.ascontiguousarray(lag, dtype=np.int64))
    host_starts = torch.from_numpy(np.ascontiguousarray(starts, dtype=np.int64))

    def run_device(device, targets):
        return module.run_gaussian(
            host_data, host_conditions, host_lag, int(tau), host_starts, bool(segment_standardize), int(device),
            targets, inputs["src_idx"].tolist(), segment, float(alpha),
            int(n_surrogates), int(seed), {"device": 0, "shared": 1, "bijection": 2}[random_stream],
            int(test == "max_statistic"), bool(pruning), bool(final_test), -1 if max_steps is None else int(max_steps),
        )

    devices = devices[:1 if random_stream == "shared" else data.shape[0]]
    if len(devices) == 1:
        results = run_device(devices[0], list(range(data.shape[0])))
    else:
        with ThreadPoolExecutor(max_workers=len(devices)) as pool:
            jobs = [pool.submit(carried(run_device), d, list(range(i, data.shape[0], len(devices))))
                    for i, d in enumerate(devices)]
            results = [record for job in jobs for record in job.result()]

    network, p_values, steps = {}, {}, []
    for target, selected, p, history in sorted(results, key=lambda row: row[0]):
        network[target] = selected if fdr is not None or not final_test or p < alpha else []
        if final_test:
            p_values[target] = p
        for stage, sources, te, pv in history:
            steps.append(POINTStep(target, ("forward", "backward", "final")[stage - 1],
                                   sources if stage == 3 else sources[0], te, pv))
    if fdr is not None:
        network = bh_filter(network, p_values, float(fdr))
    return POINTDetails(network=network, p_values=p_values, steps=steps, alpha=float(alpha), test=test,
                        shuffle_method=shuffle_method, random_stream=random_stream)

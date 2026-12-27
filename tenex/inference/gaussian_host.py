"""Host orchestration for Gaussian surrogate tests on Apple Silicon."""
import time
import warnings

import numpy as np
import torch

from tenex import gaussian_te as gte
from tenex.inference.surrogate_testing import _bh_selected
from tenex.inference import gaussian_surrogate as gs
from tenex.inference.surrogate_testing import _pooled_p_values


def run(inputs, settings, observed, group=(), metal=False):
    begin = time.perf_counter()
    native = gte._module(False)
    data = inputs["data"]
    if gs._is_sparse_rows(data):
        data = gte.InputValues(data).rows(slice(None), np.float64)
    x = np.ascontiguousarray(data.T if inputs["sample_major"] else data, dtype=np.float64)
    n, width = x.shape
    src = inputs["src_idx"]
    conditions = inputs["conditions"]
    starts = gte.segment_starts(inputs["segments"], width)
    lags = gte.source_lag_tuple(inputs["source_lags"])
    geom = gs.Geometry(starts, width, inputs["tau"], inputs["history"], inputs["history_step"], lags)
    shift = settings["shift_targets"]
    if shift is None:
        shift = conditions is None
    count = settings["n_surrogates"]
    method = settings["p_method"]
    gs.check_host(len(src), n, method, extra=4 * observed.size * count + 32 * x.size)
    if method == "scaled_chi2":
        notice = gs.few_surrogates_notice(count, len(src)*(n-1), settings["fdr"])
        if notice:
            warnings.warn(notice, UserWarning, stacklevel=2)
    if method == "pooled" and count < settings["min_distinct"]:
        raise ValueError("n_surrogates must be at least min_distinct for pooled Gaussian tests")
    samples = np.empty((count, len(src), n), np.float32)
    opts = {k: inputs[k] for k in ("tau", "history", "history_step", "source_lags", "segment_standardize")}
    opts.update(segments=starts, outputs=("te",), te_dtype="float32", apple_group=group, metal=metal)
    values = torch.from_numpy(x)
    mirror = settings["shuffle_method"] == "mirror"

    def score(rows, sources, controls):
        return gte.compute(rows, sources, [], conditions=controls, **opts)["te_bits"]

    for s in range(count):
        index = native.gaussian_shift_indices(n, width, starts.tolist(), geom.lead + geom.tau + 1,
                                              gs.surrogate_key(settings["seed"], s), mirror)
        shuffled = values.gather(1, index).numpy()
        if not shift:
            # Separate source rows leave every target and its controls aligned.
            combined = np.concatenate((x, shuffled[src]))
            samples[s] = score(combined, n + np.arange(len(src)), conditions)[:, :n]
        elif conditions is None:
            samples[s] = score(shuffled, src, None)
        else:
            # Every target has a distinct shift of its entire conditioning block.
            for target in range(n):
                controls = conditions[:, index[target].numpy()]
                samples[s, :, target] = score(shuffled, src, controls)[:, target]
        samples[s, np.arange(len(src)), src] = 0
    dof = len(lags) if count >= gs.SATTERTHWAITE_MIN_SURROGATES else 1
    mean, std, effective, mc, scaled = native.gaussian_null_stats(
        torch.from_numpy(observed), torch.from_numpy(samples), dof).numpy()
    tested = src[:, None] != np.arange(n)
    plan = dict(devices=list(group) or ["metal" if metal else "cpu"], shift_targets=bool(shift),
                pairs_monte_carlo=0, mode="host_gaussian_surrogate")
    if method == "mc":
        p = mc
    elif method == "pooled":
        p = np.ones_like(observed)
        keys = gs.nonzero_fraction(x, False)
        strata = gs.pair_strata(keys[src], keys, tested, settings["n_strata"])
        p[tested] = _pooled_p_values(observed[tested], samples[:, tested], strata[tested],
                                     min_distinct=settings["min_distinct"], device=torch.device("cpu"))
    else:
        p = scaled
        _, _, info = gte.read_values(x, gte._conditions(conditions, width), starts,
                                     inputs["segment_standardize"], cpu=True)
        factor, target = gs._heavy_tail_factors(info["scaled_data"], info["scaled_condition_values"], geom,
                                               inputs["segment_standardize"], False, src)
        bound = gs.MONTE_CARLO_BOUND[method]
        if bound is None:
            bound = gte.heavy_tail_bound(factor, src, geom.n_samples, settings["fdr"], target)
        plan["heavy_tail_bound"] = float(bound)
        for a, b, above in gte.heavy_tail_blocks(factor, src, geom.n_samples, bound, target):
            above &= tested[a:b]
            p[a:b][above] = mc[a:b][above]
            plan["pairs_monte_carlo"] += int(above.sum())
    p[~tested] = 1
    significant = np.zeros_like(tested)
    significant[tested] = _bh_selected(p[tested], settings["fdr"], torch.device("cpu"))
    significant &= effective > 0
    return dict(mean=mean, std=std, effective=effective, p=p, significant=significant, plan=plan,
                timings={"total": time.perf_counter()-begin})

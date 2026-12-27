"""Run whole, verified datasets sequentially through each Apple TE and FDR route."""
import argparse
from contextlib import nullcontext
from dataclasses import dataclass
import json
from pathlib import Path
import platform
from statistics import median
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

import tenex as tx
from tenex.kernels import coreml_binary
from benchmark_metal import read_verified


@dataclass
class Route:
    name: str
    estimator: object
    device: str
    model: object = None
    preferred: str | None = None


def coreml_routes():
    """Vary only the Core ML placement policy, keeping the production kernel's tiles."""
    import coremltools as ct
    from coremltools.models.compute_plan import MLComputePlan

    original = coreml_binary._model()
    est = tx.HistogramTE(backend="torch", coarsening=False, binarization="detection", kernel="CoreML-Binary")
    devices = {
        ct.ComputeUnit.CPU_ONLY: "MLCPUComputeDevice",
        ct.ComputeUnit.CPU_AND_GPU: "MLGPUComputeDevice",
        ct.ComputeUnit.CPU_AND_NE: "MLNeuralEngineComputeDevice",
    }
    for policy, expected in devices.items():
        model = original if policy == ct.ComputeUnit.CPU_AND_NE else ct.models.MLModel(
            original.get_spec(), weights_dir=original.weights_dir, compute_units=policy)
        plan = MLComputePlan.load_from_path(model.get_compiled_model_path(), compute_units=policy)
        ops = plan.model_structure.program.functions["main"].block.operations
        op, = [op for op in ops if op.operator_name.split(".")[-1] == "matmul"]
        usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
        preferred = type(usage.preferred_compute_device).__name__ if usage else None
        if preferred != expected:
            raise RuntimeError(f"{policy.name} expected {expected}, got {preferred}")
        yield Route(policy.name, est, "cpu", model, preferred)


def routes(mode, coreml):
    if mode == "gaussian":
        return [Route("cpu", tx.GaussianTE(), "cpu"), Route("metal", tx.GaussianTE(), "metal")]
    options = dict(backend="torch", coarsening=False, binarization="detection" if mode == "binary" else None)
    choices = [Route("cpu", tx.HistogramTE(**options), "cpu"),
               Route("metal_fast", tx.HistogramTE(**options), "metal"),
               Route("metal_exact", tx.HistogramTE(kernel="MTL-HTE-EX", **options), "metal")]
    if mode == "histogram":
        choices.append(Route("cpu_native", tx.HistogramTE(backend="native", coarsening=False), "cpu"))
    if mode == "binary" and coreml:
        choices.extend(coreml_routes())
    return choices


def compare(left, right, fast):
    """Check all output entries outside the timer, including analytic Gaussian outputs."""
    a, b = left.scores, right.scores
    fields = ("matrix", "partial_correlation", "p_values") if a.bins is None else ("matrix", "bins")
    errors = {}
    for key in fields:
        x, y = getattr(a, key), getattr(b, key)
        if x is None or y is None or x.dtype != y.dtype or x.shape != y.shape:
            raise AssertionError(f"Incompatible {key}")
        max_abs = 0.0
        for u, v in zip(x.split(256), y.split(256)):
            if fast and key == "matrix":
                if not torch.allclose(v, u, rtol=1e-5, atol=8e-7):
                    raise AssertionError("Fast histogram tolerance exceeded")
                max_abs = max(max_abs, float((u - v).abs().max()))
            elif not torch.equal(u.contiguous().view(torch.uint8), v.contiguous().view(torch.uint8)):
                raise AssertionError(f"Different bits in {key}")
        errors[key] = max_abs

    def ordered(graph):
        ids = graph.pairs[:, 0].long() * a.n_vars + graph.pairs[:, 1]
        keys, order = torch.sort(ids)
        return keys, graph.edge_scores[order]

    checks = {}
    for name in ("pre_trim_grn", "grn"):
        baseline, actual = getattr(left, name), getattr(right, name)
        ids, weights = ordered(baseline)
        other, scores = ordered(actual)
        same = torch.equal(ids, other)
        same_scores = (same and weights.dtype == scores.dtype
                       and torch.equal(weights.view(torch.uint8), scores.view(torch.uint8)))
        shared = len(baseline) if same else len(np.intersect1d(ids.numpy(), other.numpy(), assume_unique=True))
        checks[name] = dict(edges=len(actual), shared=shared, same_edges=same,
                            same_order=torch.equal(baseline.pairs, actual.pairs), same_scores=same_scores)
        if not fast and not (same_scores and checks[name]["same_order"]):
            raise AssertionError(f"Different {name} edges, order or scores")
    return dict(max_abs=errors, **checks)


class Predictions:
    """Measure the blocking Core ML predict calls within the full estimator."""
    def __init__(self, model):
        self.model = model
        self.seconds = 0.0
        self.calls = 0

    def predict(self, inputs):
        start = perf_counter()
        output = self.model.predict(inputs)
        self.seconds += perf_counter() - start
        self.calls += 1
        return output


def run(data, route, selector):
    counter = Predictions(route.model)
    # This benchmark runs serially. Scope the control model to one call.
    control = patch.object(coreml_binary, "_model", lambda: counter) if route.model is not None else nullcontext()
    with control:
        start = perf_counter()
        scores = route.estimator(data, device=route.device)
        split = perf_counter()
        network = selector(scores, device="cpu", keep_scores=True)
        end = perf_counter()
    times = dict(te_s=split - start, fdr_dpi_s=end - split, total_s=end - start)
    if route.model is not None:
        if not counter.calls:
            raise AssertionError("Missing Core ML predictions")
        times.update(predict_s=counter.seconds, calls=counter.calls)
    return network, times


def benchmark(name, data, mode, choices, repeats):
    selector = tx.FDR(use_p_values=mode == "gaussian")
    rows = {r.name: [] for r in choices}
    reference = None
    for trial in range(repeats + 1):
        shift = max(0, trial - 1) % len(choices)
        for route in choices[shift:] + choices[:shift]:
            network, times = run(data, route, selector)
            if route.device == "metal" and not network.scores.kernel.startswith("MTL-"):
                raise AssertionError(f"Unexpected Metal kernel {network.scores.kernel}")
            if reference is None:
                reference = network
            verification = compare(reference, network, route.name == "metal_fast")
            print(json.dumps(dict(dataset=name, mode=mode, route=route.name, trial=trial,
                                  kernel=network.scores.kernel, preferred=route.preferred,
                                  **times, **verification)), flush=True)
            if trial:
                rows[route.name].append(times)
            del network
    medians = {k: {metric: median(row[metric] for row in measurements)
                   for metric in measurements[0]} for k, measurements in rows.items()}
    print(json.dumps(dict(dataset=name, mode=mode, variables=data.n_vars, samples=data.n_samples,
                          threads=torch.get_num_threads(), repeats=repeats, median=medians,
                          macos=platform.mac_ver()[0], torch=torch.__version__, numpy=np.__version__)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--dataset", choices=("mesc", "skin"), nargs="+", default=["mesc", "skin"])
    parser.add_argument("--mode", choices=("binary", "histogram", "gaussian"), required=True)
    parser.add_argument("--coreml", action="store_true", help="Include three Core ML policies for binary TE")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.coreml and args.mode != "binary":
        parser.error("Core ML supports binary TE only")
    if args.repeats < 1 or args.threads < 1:
        parser.error("Positive thread and repeat counts required")
    torch.set_num_threads(args.threads)
    choices = routes(args.mode, args.coreml)
    for name in args.dataset:
        benchmark(name, read_verified(name, args.data_root), args.mode, choices, args.repeats)


if __name__ == "__main__":
    main()

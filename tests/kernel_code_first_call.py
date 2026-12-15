"""The child of tests/test_kernel_code_preload.py: the first call of a family in a fresh process, at a capacity of PAGES
pages (a driver ballast; 0: none, the reference), then the same call with room: whether the first call returns, is
refused typed, or fails otherwise, and whether the call with room runs with the outputs of the reference, raises, or
finds the context dead. usage: python -c <this file> FAMILY PAGES (exclusive_gpu importable)"""
import hashlib
import sys
import traceback
import warnings

import numpy as np
import torch

family, pages = sys.argv[1], int(sys.argv[2])
torch.zeros(1, device="cuda:0")                         # (the context, before any module of the package loads)

import tenex as tnx                                     # noqa: E402
import tenex._memory_plan as memory_plan                # noqa: E402
import tenex.pseudotime as tp                           # noqa: E402
from exclusive_gpu import DriverBallast                 # noqa: E402
from exclusive_gpu import report                        # noqa: E402
from tenex.native import _native_extension# noqa: E402
from tenex.pseudotime._ext import ext                   # noqa: E402
from tenex.transferentropy import TransferEntropyEngine  # noqa: E402

warnings.simplefilter("ignore")
rng = np.random.default_rng(4)
t = np.sort(rng.uniform(0, 1, 1500))
x3 = np.ascontiguousarray(np.stack([np.cos(3 * t) * (1 + t), np.sin(3 * t) * (1 + t), 2 * t], 1)
                          + rng.normal(scale=0.05, size=(1500, 3)))
labels = np.minimum((t * 5).astype(np.int64), 4)
x20 = np.random.default_rng(5).normal(size=(3000, 20)).astype(np.float32)
expression = np.random.default_rng(2).gamma(0.7, 1.0, size=(100, 1000)).astype(np.float32)
names = np.array([f"g{i}" for i in range(100)])
small = np.random.default_rng(3).gamma(0.7, 1.0, size=(60, 800)).astype(np.float32)
small_names = np.array([f"g{i}" for i in range(60)])


def chain():
    r = np.random.default_rng(1)
    x = r.normal(size=(8, 600)).astype(np.float32)
    for s, d in ((1, 2), (2, 3), (0, 4)):
        x[d, 1:] = 0.9 * x[s, :-1] + 0.3 * r.normal(size=599)
    return x


def network_input():
    r = np.random.default_rng(7)
    values = np.abs(r.normal(size=(300, 300)))
    values[r.random((300, 300)) < 0.1] += 30.0
    return values.astype(np.float32)


NETWORK = network_input()


def network(kind, **extra):
    from tenex.inference.clr import CLRMethod
    from tenex.inference.fdr import FDRMethod
    from tenex.inference.nd import NDMethod
    method = {"fdr": FDRMethod(), "clr": CLRMethod(), "nd": NDMethod()}[kind]
    options = dict(fdr=0.05) if kind == "fdr" else dict(top_k=2000)
    options.update(extra)
    grn = method.infer(torch.from_numpy(NETWORK).to("cuda:0"), np.array([f"g{i}" for i in range(300)]),
                       torch.device("cuda:0"), **options)
    grn = grn[0] if isinstance(grn, tuple) else grn
    return [grn.pairs, grn.edge_scores]


def trace():
    from tenex.inference.trace import TRACEMethod
    r = np.random.default_rng(8)
    bins = r.integers(0, 4, size=(60, 2001)).astype(np.int32)
    te = r.random((60, 60)).astype(np.float32)
    _, result = TRACEMethod().infer(te, np.array([f"g{i}" for i in range(60)]), torch.device("cuda:0"),
                                    bin_data=bins, tau=1, n_cutoff_draws=10, z_threshold=0.0)
    return [result.out_te, result.in_te]


def point():
    net = TransferEntropyEngine(chain(), [f"g{i}" for i in range(8)], devices=[0]).infer_network(
        method="point", n_surrogates=20)
    return [repr((sorted(zip(net.grn.source.tolist(), net.grn.target.tolist())), net.point.steps)).encode()]


def point_gaussian():
    net = TransferEntropyEngine(chain(), [f"g{i}" for i in range(8)], devices=[0]).infer_network(
        method="point", density="gaussian", n_surrogates=20)
    return [repr((sorted(zip(net.grn.source.tolist(), net.grn.target.tolist())), net.point.steps)).encode()]


CALLS = {
    "none": lambda: [],
    "binning": lambda: [_native_extension().bin_only(expression, device=0)["bins"]],
    "te": lambda: [TransferEntropyEngine(expression, names, devices=[0]).compute(
        accelerator="cuda", devices=[0]).matrix],
    "te_kmeans": lambda: [TransferEntropyEngine(expression, names, devices=[0]).compute(
        accelerator="cuda", devices=[0], binning_method="k-means").matrix],
    "surrogate": lambda: (lambda out: [out.p_values, out.effective_te])(
        TransferEntropyEngine(small, small_names, devices=[0]).infer_network(
            "surrogate_test", outputs=("edges", "statistics"), n_surrogates=10)),
    "gaussian": lambda: [TransferEntropyEngine(expression, names, devices=[0]).compute(
        accelerator="cuda", devices=[0], density="gaussian").matrix],
    "gaussian_surrogate": lambda: (lambda out: [out.p_values, out.effective_te])(
        TransferEntropyEngine(small, small_names, devices=[0]).infer_network(
            "surrogate_test", density="gaussian", outputs=("edges", "statistics"), n_surrogates=10,
            p_method="pooled")),
    "hte_torch": lambda: [TransferEntropyEngine(expression, names).compute(
        accelerator="cuda", devices=[0], backend="torch").matrix],
    "binarize": lambda: [tnx.io.binarize(expression, method="quantile", device=torch.device("cuda:0"), backend="cuda")],
    "discretize": lambda: list(__import__("tenex.preprocess", fromlist=["discretize"]).discretize(
        expression, device=torch.device("cuda:0"))),
    "fdr": lambda: network("fdr"),
    "clr": lambda: network("clr"),
    "nd": lambda: network("nd"),
    "nd_fixed": lambda: network("nd", solve="fixed"),
    "nd_svd": lambda: network("nd", solve="fixed", spectral_norm="svd"),
    "slingshot_diagnostic": lambda: list(ext("cuda").slingshot_nvidia_linalg_diagnostic_native(
        torch.from_numpy(x3).to("cuda:0"), torch.from_numpy(labels).to("cuda:0"), 5, 0, 100, 10, 1e-3, 0)),
    "trace": trace,
    "point": point,
    "point_gaussian": point_gaussian,
    "knn": lambda: list(tp.steps.knn(x20, 15, device="cuda")),
    # (the input of the edge gate: kernels that the small input does not launch)
    "knn_edge": lambda: list(tp.steps.knn(np.random.default_rng(5).normal(size=(60000, 30)).astype(np.float32), 15,
                                    device="cuda")),
    "dpt": lambda: [tp.dpt(x20, 0, device="cuda")],
    "paga": lambda: [tp.paga(x20, (np.arange(3000) * 6 // 3000), 0, device="cuda")],
    "slingshot": lambda: [tp.slingshot(x3, labels, start_cluster=0, device="cuda")],
    "tiled_graph": lambda: [tp.monocle3_simpleppt_approximate(x3[:, :2], 0, n_nodes=30, device="cuda")],
    "dense_graph": lambda: [tp.monocle3_simpleppt_approximate(x3[:, :2], 0, n_nodes=30, device="cuda", path="dense",
                                                             sigma=0.5)],
    "numpy_sum": lambda: [ext("cuda").npy_sum(torch.arange(100000, dtype=torch.float64, device="cuda"))],
}


def digest(value):
    found = hashlib.sha256()

    def walk(part):
        if isinstance(part, dict):
            for key in sorted(part):
                walk(part[key])
        elif isinstance(part, (list, tuple)):
            for item in part:
                walk(item)
        elif isinstance(part, torch.Tensor):
            found.update(part.detach().cpu().numpy().tobytes())
        elif isinstance(part, np.ndarray):
            found.update(np.ascontiguousarray(part).tobytes())
        elif isinstance(part, bytes):
            found.update(part)
        elif isinstance(part, (int, float)):
            found.update(repr(part).encode())
        elif hasattr(part, "matrix"):
            walk(np.asarray(part.matrix))
    walk(value)
    return found.hexdigest()[:16]


def state():
    torch.cuda.synchronize()
    return torch.cuda.mem_get_info(0)[0], torch.cuda.memory_reserved(0)


def attempt():
    # (kept: what the call took of the free memory outside the segments of PyTorch)
    before = state()
    try:
        out = CALLS[family]()
        after = state()
        return dict(outcome="returned", digest=digest(out), kept=(before[0] - after[0]) - (after[1] - before[1]))
    except Exception as error:      # noqa: BLE001 (classified)
        kind = "refused" if memory_plan.is_memory_refusal(error) else "raised"
        return dict(outcome=kind, error=f"{type(error).__name__}: {str(error)[:1500]}",
                    where=traceback.format_exc().splitlines()[-3][:200])


def alive():
    try:
        torch.cuda.synchronize()
        torch.ones(4, device="cuda:0").sum().item()
        return True
    except Exception:               # noqa: BLE001
        return False


result = dict(family=family, pages=pages)
if pages:
    with DriverBallast(capacity=pages) as ballast:
        result["reached"] = bool(ballast.reached)
        result["first"] = attempt()
    result["alive_after_first"] = alive()
    result["second"] = attempt() if result["alive_after_first"] else dict(outcome="not run: dead context")
else:
    result["first"] = attempt()
result["alive"] = alive()
report(result)

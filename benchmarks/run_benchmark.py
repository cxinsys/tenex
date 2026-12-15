#!/usr/bin/env python
"""
TENEX end-to-end benchmark.

Measures the wall-clock time to compute the full pairwise transfer-entropy (TE)
matrix for a dataset, and optionally compares against FastTENET for speedup and
numerical agreement. This is the same measurement protocol used in the TENEX
paper: a few warm-up runs (to absorb JIT / cache warm-up) followed by several
benchmark repetitions, reported as the median.

Assumes TENEX is already installed:

    pip install torch --index-url https://download.pytorch.org/whl/cu132
    pip install tnx --extra-index-url https://cxinsys.github.io/tenex/whl/cu132/

Examples
--------
# Time TENEX on a registered dataset (edit the paths in datasets.py first)
python benchmarks/run_benchmark.py --dataset mesc

# Time TENEX on your own files, on 2 GPUs, with 3 timed repeats
python benchmarks/run_benchmark.py \
    --expression expr.csv --pseudotime ptime.txt --branch branch.txt \
    --n-gpus 2 --repeats 3

# Print the phase breakdown (discretization, compute, assemble)
python benchmarks/run_benchmark.py --dataset cengen --profile

# Also run FastTENET with the batch size used for the paper and report
# speedup + Pearson correlation (requires `pip install fasttenet`)
python benchmarks/run_benchmark.py --dataset skin --compare-fasttenet \
    --fasttenet-batch-size 2048

# Save every benchmark repetition with the software and hardware environment as JSON
python benchmarks/run_benchmark.py --dataset cengen --n-gpus 4 --json-out cengen_4gpu.json

Timing protocol
---------------
The timed interval covers ``HistogramTE`` execution on the
pseudotime-ordered matrix, from discretization to the final TE matrix on the
host. File loading and cell ordering (``tenex.io.load_scrna``) happen before
the timer starts, as in the paper.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import platform
import shlex
import socket
import statistics
import subprocess
import sys
import time

import numpy as np

import tenex as tnx

from datasets import DATASETS, resolve_dataset


# ─────────────────────────────────────────────────────────────────────────────
# Timing helpers
# ─────────────────────────────────────────────────────────────────────────────
def _torch():
    """Return the torch module if available, else None (CPU-only timing)."""
    try:
        import torch
        return torch
    except Exception:
        return None


def _sync(devices):
    """Block until all GPU work is finished. Required for accurate timing
    because CUDA kernels launch asynchronously."""
    torch = _torch()
    if torch is not None and torch.cuda.is_available():
        for d in devices or range(torch.cuda.device_count()):
            torch.cuda.synchronize(d)


def time_call(fn, devices, warmup=1, repeats=3, setup=None):
    """Run ``fn`` ``warmup + repeats`` times.

    Return ``(median, times, warmup_times)``.

    The GPU is synchronized before and after each call so the measured duration
    covers the full asynchronous workload, not just the kernel launch. The first
    ``warmup`` runs are excluded from the median and returned separately. When
    ``setup`` is given, it is called before each run outside the timed interval
    and its return value is passed to ``fn``.
    """
    times, warm = [], []
    for i in range(warmup + repeats):
        arg = setup() if setup is not None else None
        _sync(devices)
        t0 = time.perf_counter()
        fn(arg) if setup is not None else fn()
        _sync(devices)
        dt = time.perf_counter() - t0
        (times if i >= warmup else warm).append(dt)
    return statistics.median(times), times, warm


def peak_memory_gb():
    """Peak GPU memory (GB) allocated since the last reset, summed over GPUs."""
    torch = _torch()
    if torch is None or not torch.cuda.is_available():
        return None
    return sum(
        torch.cuda.max_memory_allocated(d) for d in range(torch.cuda.device_count())
    ) / 1024**3


def reset_peak_memory():
    torch = _torch()
    if torch is not None and torch.cuda.is_available():
        for d in range(torch.cuda.device_count()):
            try:
                torch.cuda.reset_peak_memory_stats(d)
            except RuntimeError:  # allocator not yet initialized on this device
                pass


def environment(devices=None):
    """Software and hardware environment of this run, recorded with the times."""
    def _cmd(args):
        try:
            return subprocess.run(args, capture_output=True, text=True,
                                  timeout=30).stdout.strip()
        except Exception:
            return None

    cpu = None
    try:
        with open("/proc/cpuinfo") as f:
            cpu = next((line.split(":", 1)[1].strip() for line in f
                        if line.startswith("model name")), None)
    except OSError:
        pass

    os_name = None
    try:
        with open("/etc/os-release") as f:
            for line in f:
                if line.startswith("PRETTY_NAME="):
                    os_name = line.split("=", 1)[1].strip().strip('"')
    except OSError:
        os_name = platform.platform()

    env = {
        "host": socket.gethostname(),
        "os": os_name,
        "kernel": platform.release(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "tenex": getattr(tnx, "__version__", None),
        "tenex_path": os.path.dirname(tnx.__file__),
        "cpu": cpu or platform.processor() or platform.machine(),
    }
    torch = _torch()
    if torch is not None:
        env.update(torch=torch.__version__, cuda=torch.version.cuda)
        if torch.cuda.is_available():
            selected = (
                list(devices)
                if devices is not None
                else list(range(torch.cuda.device_count()))
            )
            gpu_records = []
            for device in selected:
                props = torch.cuda.get_device_properties(device)
                gpu_records.append({
                    "visible_index": device,
                    "name": torch.cuda.get_device_name(device),
                    "capability": list(torch.cuda.get_device_capability(device)),
                    "memory_gib": round(props.total_memory / 2**30, 1),
                    "smem_optin_bytes": getattr(
                        props, "shared_memory_per_block_optin", None
                    ),
                })
            env.update(gpu_count_visible=torch.cuda.device_count(), gpus=gpu_records)
    driver = _cmd(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"])
    env["driver"] = driver.splitlines()[0] if driver else None
    return env


def fmt_time(sec):
    """Human-readable duration."""
    if sec < 1e-3:
        return f"{sec * 1e6:.0f} us"
    if sec < 1:
        return f"{sec * 1e3:.1f} ms"
    if sec < 60:
        return f"{sec:.2f} s"
    if sec < 3600:
        return f"{sec / 60:.1f} min"
    return f"{sec / 3600:.2f} h"


def parse_coarsening(value):
    """Parse ``auto``, ``on``, or ``off``."""
    text = value.lower()
    if text == "auto":
        return None
    if text == "on":
        return True
    if text == "off":
        return False
    raise argparse.ArgumentTypeError("coarsening must be auto, on, or off")


def parse_bin_max_fix(value):
    """Parse an explicit maximum number of bins per variable."""
    try:
        count = int(value)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError(
            "maximum bin count must be an integer"
        ) from exc
    if not 2 <= count < 256:
        raise argparse.ArgumentTypeError(
            "maximum bin count must satisfy 2 <= N < 256"
        )
    return count


def input_record(path, hash_contents=False):
    """Describe one resolved input, optionally including its SHA-256 digest."""
    resolved = os.path.realpath(os.path.expanduser(path))
    record = {"path": resolved, "size_bytes": os.path.getsize(resolved)}
    if hash_contents:
        digest = hashlib.sha256()
        with open(resolved, "rb") as handle:
            for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                digest.update(block)
        record["sha256"] = digest.hexdigest()
    return record


def validate_inputs(expression, pseudotime, branch, gene_names=None):
    """Fail early when a resolved benchmark input is absent or incomplete."""
    paths = {
        "expression": expression,
        "pseudotime": pseudotime,
        "branch": branch,
    }
    if gene_names:
        paths["gene_names"] = gene_names
    elif str(expression).endswith(".npy"):
        raise SystemExit("--gene-names is required when --expression is a .npy file")
    missing = [
        f"{name}: {path}"
        for name, path in paths.items()
        if not os.path.isfile(path)
    ]
    if missing:
        raise SystemExit("missing benchmark input(s):\n  " + "\n  ".join(missing))
    return paths


# ─────────────────────────────────────────────────────────────────────────────
# Data loading
# ─────────────────────────────────────────────────────────────────────────────
def load_dataset(expression, pseudotime, branch, gene_names=None):
    """Load a dataset into an ``ScRnaData`` via ``tenex.load_scrna``.

    ``expression`` may be a CSV path (read directly by ``load_scrna``) or a
    ``.npy`` path holding an ``(n_genes, n_cells)`` array. For the ``.npy`` case
    a ``gene_names`` file (``.npy`` or ``.txt``) is also loaded, since names are
    required when the expression is passed as an array.
    """
    if isinstance(expression, str) and expression.endswith(".npy"):
        arr = np.load(expression, allow_pickle=True)
        names = None
        if gene_names:
            names = (np.load(gene_names, allow_pickle=True)
                     if gene_names.endswith(".npy")
                     else np.loadtxt(gene_names, dtype=str))
        return tnx.load_scrna(expression=arr, pseudotime=pseudotime,
                             branch=branch, gene_names=names)
    return tnx.load_scrna(expression=expression, pseudotime=pseudotime, branch=branch)


# ─────────────────────────────────────────────────────────────────────────────
# TENEX benchmark
# ─────────────────────────────────────────────────────────────────────────────
def benchmark_tenex(
    scrna,
    accelerator,
    devices,
    tau,
    warmup,
    repeats,
    profile,
    coarsening=None,
    bin_max_fix=None,
    binning_backend="auto",
    native=False,
):
    """Time the end-to-end TE computation via ``tenex.HistogramTE`` and return a result dict."""
    n_genes = scrna.data.shape[0]
    n_pairs = n_genes * (n_genes - 1)
    coarsening_bool = True if coarsening is None else bool(coarsening)

    if accelerator == "cpu":
        device_spec = "cpu"
        sync_devices = []
        n_gpus_used = 0
    else:
        gpu_ids = list(devices) if devices else [0]
        device_spec = gpu_ids[0] if len(gpu_ids) == 1 else gpu_ids
        sync_devices = gpu_ids
        n_gpus_used = len(gpu_ids)

    data_obj = tnx.ExpressionData(
        values=np.ascontiguousarray(scrna.data, dtype=np.float32),
        variable_names=scrna.gene_names,
        layout="variables_first",
    )
    estimator = tnx.HistogramTE(
        tau=tau,
        binning="FSBW-L",
        kp=0.5,
        coarsening=coarsening_bool,
        bin_max_fix=bin_max_fix,
        binning_backend="auto" if native else binning_backend,
        backend="native" if native else "auto",
    )

    def one_run():
        return estimator(data_obj, device=device_spec, profile=profile)

    if not native and sync_devices:
        reset_peak_memory()

    all_times, warm_times = [], []
    result = None
    for run_index in range(warmup + repeats):
        _sync(sync_devices)
        start = time.perf_counter()
        result = one_run()
        _sync(sync_devices)
        elapsed = time.perf_counter() - start
        (warm_times if run_index < warmup else all_times).append(elapsed)
    median = statistics.median(all_times)
    assert result is not None

    return {
        "median_s": median,
        "all_times_s": all_times,
        "warmup_times_s": warm_times,
        "n_genes": n_genes,
        "n_pairs": n_pairs,
        "throughput_pairs_s": n_pairs / median if median else float("nan"),
        "kernel": result.kernel or ("TENEX native C++/CUDA" if native else "HistogramTE"),
        "bin_max_alg": result.bin_max_alg,
        "bin_max": result.bin_max,
        "n_gpus_used": n_gpus_used,
        "peak_memory_gb": None if native or not sync_devices else peak_memory_gb(),
        "matrix": result.matrix_numpy(),
        "phase_timings": dict(result.timings) if (profile and result.timings) else None,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Optional FastTENET comparison
# ─────────────────────────────────────────────────────────────────────────────
def benchmark_fasttenet(
    expression,
    pseudotime,
    branch,
    gene_names,
    n_gpus,
    warmup,
    repeats,
    batch_size,
):
    """Time FastTENET end-to-end. Requires the ``fasttenet`` package.

    Return the median, individual times, warm-up times, and TE matrix. The
    installed FastTENET package must expose the public API used below.
    """
    import fasttenet as fte  # optional dependency

    # Load the expression + names the same way as the TENEX side: FastTENET's
    # load_exp_data parses a CSV, while a .npy is loaded directly (with names).
    if isinstance(expression, str) and expression.endswith(".npy"):
        exp_data = np.load(expression, allow_pickle=True)
        node_name = None
        if gene_names:
            node_name = (np.load(gene_names, allow_pickle=True)
                         if gene_names.endswith(".npy")
                         else np.loadtxt(gene_names, dtype=str))
    else:
        node_name, exp_data = fte.load_exp_data(expression)

    trj = np.loadtxt(pseudotime)
    branch_arr = np.loadtxt(branch, dtype=int)
    aligned = fte.align_data(data=exp_data, trj=trj, branch=branch_arr)

    def one_run():
        worker = fte.FastTENET(aligned_data=aligned, node_name=node_name)
        return worker.run(
            backend="gpu",
            device_ids=n_gpus,
            procs_per_device=1,
            batch_size=batch_size,
            num_kernels=1,
            kp=0.5,
            binning_method="FSBW-L",
            dt=1,
        )

    median, times, warmup_times = time_call(
        one_run,
        devices=list(range(n_gpus)),
        warmup=warmup,
        repeats=repeats,
    )
    te = one_run()
    return median, times, warmup_times, np.asarray(te)


def pearson(a, b):
    """Pearson correlation between all entries of two TE matrices.

    The diagonal is zero in both matrices, so it does not affect the result.
    """
    a, b = np.asarray(a).ravel(), np.asarray(b).ravel()
    return float(np.corrcoef(a, b)[0, 1])


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────
def main():
    p = argparse.ArgumentParser(
        description="Benchmark TENEX (and optionally FastTENET) on an scRNA-seq dataset.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    src = p.add_argument_group("dataset (use --dataset OR the three path flags)")
    src.add_argument("--dataset", choices=sorted(DATASETS), help="a dataset registered in datasets.py")
    src.add_argument(
        "--data-root",
        help="root containing mesc/, skin/, zebrafish/, and cengen/ directories",
    )
    src.add_argument("--expression", help="expression matrix (.csv or .npy)")
    src.add_argument("--pseudotime", help="pseudotime vector file")
    src.add_argument("--branch", help="branch / cell-selection file")
    src.add_argument("--gene-names", help="gene-name file (needed when expression is .npy)")
    src.add_argument("--label", help="dataset name recorded in --json-out (default: --dataset "
                                     "or the expression path)")

    run = p.add_argument_group("run configuration")
    run.add_argument("--accelerator", default="auto", choices=["auto", "cuda", "cpu"])
    run.add_argument("--n-gpus", type=int, default=None,
                     help="number of GPUs (default: all available)")
    run.add_argument("--tau", type=int, default=1, help="time lag")
    run.add_argument("--warmup", type=int, default=1, help="warm-up runs (discarded)")
    run.add_argument("--repeats", type=int, default=3, help="timed runs (median reported)")
    run.add_argument(
        "--coarsening",
        type=parse_coarsening,
        default=None,
        metavar="{auto,on,off}",
        help="automatic, enabled, or disabled bin coarsening",
    )
    run.add_argument(
        "--bin-max-fix",
        type=parse_bin_max_fix,
        default=None,
        metavar="N",
        help="limit each variable to at most N bins on every device; with "
        "--coarsening off the limit applies during FSBW-L binning",
    )
    run.add_argument(
        "--binning-backend",
        choices=["auto", "numpy", "cuda"],
        default="auto",
        help="backend used for discretization",
    )
    run.add_argument("--profile", action="store_true", help="print the phase breakdown")
    run.add_argument(
        "--native",
        action="store_true",
        help=(
            "use the device-resident TENEX C++/CUDA path measured in the paper; "
            "no PyTorch, CuPy, or scikit-learn computation runs in the interval"
        ),
    )
    run.add_argument("--compare-fasttenet", action="store_true",
                     help="also run FastTENET and report speedup + correlation")
    run.add_argument(
        "--fasttenet-warmup",
        type=int,
        default=0,
        help="FastTENET warm-up runs when --compare-fasttenet is used",
    )
    run.add_argument(
        "--fasttenet-repeats",
        type=int,
        default=3,
        help="FastTENET timed runs when --compare-fasttenet is used",
    )
    run.add_argument(
        "--fasttenet-batch-size",
        type=int,
        default=None,
        help=(
            "FastTENET batch size; required with --compare-fasttenet so the "
            "exact memory/performance setting is explicit"
        ),
    )
    run.add_argument(
        "--hash-inputs",
        action="store_true",
        help="include SHA-256 hashes of all input files in --json-out",
    )
    run.add_argument(
        "--validate-only",
        action="store_true",
        help="resolve and validate input paths, then exit without computing TE",
    )
    run.add_argument("--json-out", default=None,
                     help="write all timed runs and the environment to this JSON file")
    args = p.parse_args()

    if args.n_gpus is not None and args.n_gpus < 1:
        p.error("--n-gpus must be at least 1")
    if args.tau < 1:
        p.error("--tau must be at least 1")
    if args.warmup < 0 or args.repeats < 1:
        p.error("--warmup must be nonnegative and --repeats must be at least 1")
    if args.fasttenet_warmup < 0 or args.fasttenet_repeats < 1:
        p.error("FastTENET warm-up must be nonnegative and repeats must be at least 1")
    if args.compare_fasttenet and (
        args.fasttenet_batch_size is None or args.fasttenet_batch_size < 1
    ):
        p.error("--compare-fasttenet requires a positive --fasttenet-batch-size")
    if args.data_root and not args.dataset:
        p.error("--data-root requires --dataset")
    if args.native and args.accelerator == "cpu":
        p.error("--native requires a CUDA accelerator")
    if args.native and args.binning_backend not in ("auto", "cuda"):
        p.error("--native does not use the NumPy or PyTorch binning backend")

    # Resolve the dataset paths.
    if args.dataset:
        if args.expression or args.pseudotime or args.branch or args.gene_names:
            p.error("do not combine --dataset with explicit input-path flags")
        d = resolve_dataset(args.dataset, args.data_root)
        expression = d["expression"]
        pseudotime = d["pseudotime"]
        branch = d["branch"]
        gene_names = d.get("gene_names")
        desc = d.get("description", args.dataset)
    elif args.expression and args.pseudotime and args.branch:
        expression, pseudotime, branch = args.expression, args.pseudotime, args.branch
        gene_names = args.gene_names
        desc = expression
    else:
        p.error("provide --dataset, or all of --expression/--pseudotime/--branch")

    devices = list(range(args.n_gpus)) if args.n_gpus else None
    resolved_inputs = validate_inputs(expression, pseudotime, branch, gene_names)

    if args.validate_only:
        print(f"Dataset: {args.label or args.dataset or desc}")
        for name, path in resolved_inputs.items():
            print(f"  {name:10s} {os.path.realpath(path)}")
        return

    print(f"Dataset:     {desc}")
    print("Loading ...", flush=True)
    scrna = load_dataset(expression, pseudotime, branch, gene_names)
    n_genes, n_cells = scrna.data.shape
    print(f"  genes={n_genes:,}  cells={n_cells:,}  pairs={n_genes * (n_genes - 1):,}")

    # ── TENEX ────────────────────────────────────────────────────────────────
    print(f"\nBenchmarking TENEX ({args.warmup} warm-up + {args.repeats} benchmark repetitions) ...",
          flush=True)
    res = benchmark_tenex(
        scrna,
        args.accelerator,
        devices,
        args.tau,
        args.warmup,
        args.repeats,
        args.profile,
        coarsening=args.coarsening,
        bin_max_fix=args.bin_max_fix,
        binning_backend=args.binning_backend,
        native=args.native,
    )

    print(f"\n── TENEX ──")
    print(f"  kernel:       {res['kernel']}  (bin_max_alg={res['bin_max_alg']}, bin_max={res['bin_max']})")
    print(f"  median time:  {fmt_time(res['median_s'])}")
    print(f"  throughput:   {res['throughput_pairs_s']:,.0f} pairs/s")
    if res["peak_memory_gb"] is not None:
        print(f"  peak GPU mem: {res['peak_memory_gb']:.2f} GB")
    if args.profile and res["phase_timings"]:
        print("  phases (s):")
        for name, sec in res["phase_timings"].items():
            if isinstance(sec, (int, float)):
                print(f"    {name:18s} {sec:10.4f}")

    record = {
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "command": shlex.join([sys.executable, *sys.argv]),
        "argv": [sys.executable, *sys.argv],
        "dataset": args.label or args.dataset or desc,
        "inputs": {
            name: input_record(path, hash_contents=args.hash_inputs)
            for name, path in resolved_inputs.items()
        },
        "n_genes": n_genes,
        "n_cells": n_cells,
        "n_gpus_requested": args.n_gpus,
        "tau": args.tau,
        "coarsening": args.coarsening,
        "bin_max_fix": args.bin_max_fix,
        "binning_backend": args.binning_backend,
        "warmup": args.warmup,
        "repeats": args.repeats,
        "execution_backend": (
            "TENEX native C++/CUDA" if args.native else "HistogramTE"
        ),
        "timed_interval": (
            "native C++/CUDA call on the ordered matrix through the assembled TE matrix"
            if args.native
            else "HistogramTE() on the ordered matrix"
        ),
        **{k: v for k, v in res.items() if k != "matrix"},
        "peak_memory_note": (
            "not measured by this timing command; use the native resource monitor"
            if args.native
            else "PyTorch allocator peak summed over GPUs, not total device memory"
        ),
        "environment": environment(devices),
    }

    # ── FastTENET comparison (optional) ──────────────────────────────────────
    if args.compare_fasttenet:
        n_gpus = args.n_gpus or 1
        print(f"\nBenchmarking FastTENET ({n_gpus} GPU(s)) ...", flush=True)
        print(f"  batch size: {args.fasttenet_batch_size}", flush=True)
        try:
            ft_median, ft_times, ft_warmup_times, ft_matrix = benchmark_fasttenet(
                expression,
                pseudotime,
                branch,
                gene_names,
                n_gpus,
                args.fasttenet_warmup,
                args.fasttenet_repeats,
                args.fasttenet_batch_size,
            )
        except ImportError as exc:
            raise SystemExit(
                "FastTENET is not installed. Install it before using "
                "--compare-fasttenet."
            ) from exc
        except Exception as exc:  # version / API differences
            raise SystemExit(f"FastTENET benchmark failed: {exc}") from exc
        else:
            r = pearson(res["matrix"], ft_matrix)
            speedup = ft_median / res["median_s"] if res["median_s"] else float("nan")
            print(f"\n── FastTENET ──")
            print(f"  median time:  {fmt_time(ft_median)}")
            print(f"\n── Comparison ──")
            print(f"  speedup (FastTENET / TENEX): {speedup:.1f}x")
            print(f"  Pearson correlation:         {r:.6f}")
            record["fasttenet"] = {
                "median_s": ft_median,
                "all_times_s": ft_times,
                "warmup_times_s": ft_warmup_times,
                "warmup": args.fasttenet_warmup,
                "repeats": args.fasttenet_repeats,
                "batch_size": args.fasttenet_batch_size,
                "run_kwargs": {
                    "backend": "gpu",
                    "device_ids": n_gpus,
                    "procs_per_device": 1,
                    "num_kernels": 1,
                    "binning_method": "FSBW-L",
                    "kp": 0.5,
                    "dt": 1,
                },
                "speedup": speedup,
                "pearson": r,
            }

    if args.json_out:
        parent = os.path.dirname(os.path.abspath(args.json_out))
        os.makedirs(parent, exist_ok=True)
        with open(args.json_out, "w") as f:
            json.dump(record, f, indent=2, default=str)
        print(f"\nSaved {args.json_out}")


if __name__ == "__main__":
    main()

"""Compare CPU and Apple Metal TE on verified TENEX benchmark inputs."""
import argparse
import json
from pathlib import Path
import statistics
import tarfile
import tempfile
from time import perf_counter

import numpy as np
import torch

import tenex as tx
from datasets import DATASET_FILES, FILE_FIELDS, resolve_dataset
from prepare_inputs import expected_digest, expected_digests, sha256


def read_verified(name, root):
    files = resolve_dataset(name, root)
    digests = expected_digests()
    paths = {}
    for key in FILE_FIELDS:
        if key in files:
            path = files[key]
            if sha256(path) != expected_digest(digests, name, DATASET_FILES[name][key]):
                raise ValueError(f"Checksum mismatch for {path}")
            paths[key] = path
    if "gene_names" in paths:
        for key in ("expression", "gene_names"):
            paths[key] = np.load(paths[key], allow_pickle=False, mmap_mode="r")
    return tx.load_scrna(**paths)


def extract_inputs(archive, root, name):
    # Never load archive-provided Python objects, symlinks, or prebuilt caches.
    wanted = {f"real/{name}/{filename}" for key in ("expression", "pseudotime", "branch")
              for filename in DATASET_FILES[name][key]}
    directory = Path(root) / name
    directory.mkdir()
    with tarfile.open(archive, "r|gz") as stream:
        for item in stream:
            if item.isfile() and Path(item.name).as_posix() in wanted:
                with stream.extractfile(item) as src, (directory / Path(item.name).name).open("xb") as dst:
                    while block := src.read(1 << 20):
                        dst.write(block)


def compare(data, args):
    torch.set_num_threads(args.threads)
    gaussian = args.mode == "gaussian"
    if gaussian:
        estimators = dict.fromkeys(("cpu", "metal"), tx.GaussianTE())
    else:
        options = dict(bin_max_fix=args.bin_max_fix, coarsening=False)
        estimators = {"cpu": tx.HistogramTE(**options),
                      "metal": tx.HistogramTE(kernel="Metal-Exact" if args.mode == "exact" else None, **options)}
    durations = {"cpu": [], "metal": []}
    for trial in range(args.repeats + 1):
        scores = {}
        for device in (("cpu", "metal") if trial % 2 == 0 else ("metal", "cpu")):
            start = perf_counter()
            scores[device] = estimators[device](data, device=device)
            durations[device].append(perf_counter() - start)
        cpu, gpu = scores["cpu"], scores["metal"]
        if not gaussian and not torch.equal(cpu.bins, gpu.bins):
            raise AssertionError("CPU and Metal discretizations differ")
        report = {}
        fields = ("matrix", "partial_correlation", "p_values") if gaussian else ("matrix",)
        for field in fields:
            a, b = getattr(cpu, field), getattr(gpu, field)
            error, differing = 0., 0
            if a.dtype != b.dtype or a.shape != b.shape:
                raise AssertionError(f"{field} type or shape mismatch")
            for i in range(0, len(a), 256):
                x, y = a[i:i+256].numpy(), b[i:i+256].numpy()
                bits = "uint32" if x.itemsize == 4 else "uint64"
                differing += int(np.count_nonzero(x.view(bits) != y.view(bits)))
                np.testing.assert_allclose(x, y, rtol=1e-5, atol=8e-7, equal_nan=False)
                # Gaussian perfect predictions can share a positive infinity.
                error = max(error, float(np.max(np.abs(np.subtract(x, y, where=x != y, out=np.zeros_like(x))))))
            if args.mode != "fast" and differing:
                raise AssertionError(f"{field} differs in {differing} entries")
            report[field] = dict(max_abs=error, differing_entries=differing)
        if args.check_network and trial == args.repeats:
            selector = tx.FDR(use_p_values=gaussian)
            left, right = [selector(scores[d], device="cpu").grn for d in ("cpu", "metal")]
            def ordered(graph):
                keys = graph.pairs[:, 0] * data.n_vars + graph.pairs[:, 1]
                keys, order = torch.sort(keys)
                return keys, graph.edge_scores[order]

            edges, weights = ordered(left)
            other_edges, other_weights = ordered(right)
            shared = np.intersect1d(edges.numpy(), other_edges.numpy(), assume_unique=True).size
            same_edges = torch.equal(edges, other_edges)
            same_scores = same_edges and torch.equal(weights.view(torch.int32), other_weights.view(torch.int32))
            report["network"] = dict(cpu_edges=len(left), metal_edges=len(right), shared_edges=shared,
                                     identical_edges=same_edges, identical_scores=same_scores,
                                     identical_order=torch.equal(left.pairs, right.pairs))
            if args.mode != "fast" and not (same_edges and same_scores and report["network"]["identical_order"]):
                raise AssertionError("FDR network mismatch")
        print(json.dumps(dict(trial=trial, dataset=args.dataset, variables=data.n_vars,
                              samples=data.n_samples, threads=args.threads, bins=gpu.bin_max,
                              bin_max_fix=args.bin_max_fix, kernel=gpu.kernel, max_abs=report["matrix"]["max_abs"],
                              comparison=report,
                              cpu_s=durations["cpu"][-1], metal_s=durations["metal"][-1])), flush=True)
        del scores, cpu, gpu, a, b, x, y
    medians = {k: statistics.median(v[1:]) for k, v in durations.items()}
    print(json.dumps(dict(median_seconds=medians, speedup=medians["cpu"]/medians["metal"])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASET_FILES, default="mesc")
    files = parser.add_mutually_exclusive_group()
    files.add_argument("--data-root", type=Path)
    files.add_argument("--archive", type=Path, help="Local TENEX Zenodo real.tar.gz (mESC or skin)")
    parser.add_argument("--threads", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--bin-max-fix", type=int)
    parser.add_argument("--mode", choices=("fast", "exact", "gaussian"), default="fast")
    parser.add_argument("--check-network", action="store_true", help="Also compare FDR edges outside the timer")
    args = parser.parse_args()
    if args.mode == "gaussian" and args.bin_max_fix is not None:
        parser.error("--bin-max-fix applies only to histogram TE")
    if args.threads < 1 or args.repeats < 1:
        parser.error("threads and repeats must be positive")
    if args.archive:
        if args.dataset not in ("skin", "mesc"):
            parser.error("Use --data-root with the expression matrices from prepare_inputs.py")
        with tempfile.TemporaryDirectory() as root:
            extract_inputs(args.archive, root, args.dataset)
            data = read_verified(args.dataset, root)
    else:
        data = read_verified(args.dataset, args.data_root)
    compare(data, args)


if __name__ == "__main__":
    main()

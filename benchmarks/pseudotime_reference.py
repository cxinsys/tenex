#!/usr/bin/env python
"""Compare TENEX pseudotime implementations with their Python references.

The default ``all`` mode creates one branching trajectory, executes TENEX on
the CPU and GPU (DPT, PAGA-DPT, Slingshot and the approximate Monocle 3 core),
launches the Python references (Scanpy DPT and PAGA) in the dedicated
environment, and writes direct accuracy comparisons with them and the timings.
Preparation time is included consistently in each end-to-end method, while
process startup is excluded.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np

# Interpreter of the reference environment: the command-line option, else this
# environment variable, else python3 on the PATH.
PY_REFERENCE = "python3"


def make_input(path: Path, n: int, seed: int, n_nodes: int):
    path.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    latent = np.linspace(0, 1, n)
    branch = np.where(np.arange(n) % 2, 1.0, -1.0)
    trajectory = np.c_[
        3 * latent,
        branch * np.maximum(latent - 0.45, 0) * 2,
        np.sin(3 * latent),
    ]
    trajectory += rng.normal(scale=0.03, size=trajectory.shape)
    clusters = np.minimum((latent * 6).astype(np.int64), 5)
    clusters[(latent > 0.65) & (branch < 0)] = 6
    basis = rng.normal(size=(3, 20))
    pca = trajectory @ basis + rng.normal(scale=0.02, size=(n, 20))
    umap = trajectory[:, :2]
    np.savez(path / "input.npz", pca=pca.astype(np.float32),
             trajectory=trajectory.astype(np.float32), umap=umap.astype(np.float32),
             clusters=clusters)
    (path / "n_nodes.txt").write_text(f"{n_nodes}\n")


def median_time(function, repeats: int, synchronize=None):
    function()
    if synchronize:
        synchronize()
    values = []
    result = None
    for _ in range(repeats):
        start = time.perf_counter()
        result = function()
        if synchronize:
            synchronize()
        values.append(time.perf_counter() - start)
    return float(np.median(values)), result


def run_tenex(input_dir: Path, output_dir: Path, repeats: int):
    import torch
    import tenex as tnx

    output_dir.mkdir(parents=True, exist_ok=True)
    data = np.load(input_dir / "input.npz")
    pca, trajectory, umap, clusters = (
        data["pca"], data["trajectory"], data["umap"], data["clusters"])
    n_nodes = int((input_dir / "n_nodes.txt").read_text())
    timing = {}
    arrays = {}
    for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
        synchronize = torch.cuda.synchronize if device == "cuda" else None
        seconds, result = median_time(
            lambda: tnx.pseudotime.dpt(pca, 0, device=device), repeats, synchronize)
        timing[f"TENEX DPT ({device.upper()})"] = seconds
        arrays[f"dpt_{device}"] = result.cpu().numpy()

        seconds, result = median_time(
            lambda: tnx.pseudotime.paga(pca, clusters, 0, device=device),
            repeats, synchronize)
        timing[f"TENEX PAGA-DPT ({device.upper()})"] = seconds
        arrays[f"paga_{device}"] = result.cpu().numpy()
        _, detail = tnx.pseudotime.paga(
            pca, clusters, 0, device=device, return_details=True)
        if synchronize:
            synchronize()
        arrays[f"paga_connectivities_{device}"] = detail["cluster_connectivities"].cpu().numpy()

        seconds, result = median_time(
            lambda: tnx.pseudotime.slingshot(
                trajectory, clusters, start_cluster=0, device=device,
                return_details=True),
            repeats, synchronize)
        timing[f"TENEX Slingshot ({device.upper()})"] = seconds
        pt, detail = result
        arrays[f"slingshot_{device}"] = pt.cpu().numpy()
        arrays[f"slingshot_weights_{device}"] = detail["weights"].cpu().numpy()
        arrays[f"slingshot_lineages_{device}"] = detail["lineage_cluster_codes"].cpu().numpy()
        arrays[f"slingshot_cluster_labels_{device}"] = np.asarray(detail["cluster_labels"])

        seconds, result = median_time(
            lambda: tnx.pseudotime.monocle3_simpleppt_approximate(
                umap, 0, clusters=clusters, n_nodes=n_nodes, device=device,
                return_details=True),
            repeats, synchronize)
        timing[f"TENEX Monocle 3 core ({device.upper()})"] = seconds
        pt, detail = result
        arrays[f"monocle3_{device}"] = pt.cpu().numpy()
        arrays[f"monocle3_points_{device}"] = detail["principal_points"].cpu().numpy()
        arrays[f"monocle3_edges_{device}"] = detail["principal_graph_edges"].cpu().numpy()
    np.savez(output_dir / "tenex_results.npz", **arrays)
    (output_dir / "tenex_timing.json").write_text(json.dumps(timing, indent=2) + "\n")


def run_python_reference(input_dir: Path, output_dir: Path, repeats: int):
    import anndata as ad
    import pandas as pd
    import scanpy as sc

    output_dir.mkdir(parents=True, exist_ok=True)
    data = np.load(input_dir / "input.npz")
    pca, clusters = data["pca"], data["clusters"]
    names = [f"c{i}" for i in range(len(pca))]

    def scanpy_dpt_run():
        a = ad.AnnData(np.zeros((len(pca), 1), np.float32),
                       obs=pd.DataFrame({"cluster": pd.Categorical(clusters.astype(str))}, index=names))
        a.obsm["X_pca"] = pca
        sc.pp.neighbors(a, n_neighbors=15, use_rep="X_pca", transformer="sklearn")
        sc.tl.diffmap(a, n_comps=15)
        a.uns["iroot"] = 0
        sc.tl.dpt(a, n_dcs=10)
        return a

    seconds, result = median_time(scanpy_dpt_run, repeats)
    arrays = {"dpt": result.obs["dpt_pseudotime"].to_numpy()}
    timing = {"Scanpy DPT": seconds}

    def scanpy_paga_run():
        a = scanpy_dpt_run()
        sc.tl.paga(a, groups="cluster")
        return a

    seconds, result = median_time(scanpy_paga_run, repeats)
    arrays["paga_connectivities"] = result.uns["paga"]["connectivities"].toarray()
    timing["Scanpy PAGA-DPT"] = seconds
    np.savez(output_dir / "python_reference_results.npz", **arrays)
    (output_dir / "python_reference_timing.json").write_text(json.dumps(timing, indent=2) + "\n")


def spearman(a, b):
    from scipy.stats import rankdata

    a, b = np.asarray(a), np.asarray(b)
    mask = np.isfinite(a) & np.isfinite(b)
    if mask.sum() < 3:
        return float("nan")
    return float(np.corrcoef(rankdata(a[mask]), rankdata(b[mask]))[0, 1])


def vector_metrics(reference, candidate):
    reference, candidate = np.asarray(reference), np.asarray(candidate)
    mask = np.isfinite(reference) & np.isfinite(candidate)
    if not np.any(mask):
        return {
            "spearman": float("nan"),
            "scaled_mae": float("nan"),
            "scaled_max_abs": float("nan"),
            "finite_status_agreement": float(
                np.mean(np.isfinite(reference) == np.isfinite(candidate))
            ),
            "n_finite_reference": int(np.isfinite(reference).sum()),
            "n_finite_candidate": int(np.isfinite(candidate).sum()),
            "raw_max_abs": float("nan"),
        }
    rs = reference[mask] / max(float(np.max(reference[mask])), np.finfo(float).eps)
    cs = candidate[mask] / max(float(np.max(candidate[mask])), np.finfo(float).eps)
    return {
        "spearman": spearman(reference, candidate),
        "scaled_mae": float(np.mean(np.abs(rs - cs))),
        "scaled_max_abs": float(np.max(np.abs(rs - cs))),
        "finite_status_agreement": float(np.mean(np.isfinite(reference) == np.isfinite(candidate))),
        "n_finite_reference": int(np.isfinite(reference).sum()),
        "n_finite_candidate": int(np.isfinite(candidate).sum()),
        "raw_max_abs": float(np.max(np.abs(reference[mask] - candidate[mask]))),
    }


def matrix_metrics(reference, candidate):
    reference = np.asarray(reference, dtype=float)
    candidate = np.asarray(candidate, dtype=float)
    return {
        "max_abs": float(np.max(np.abs(reference - candidate))),
        "mae": float(np.mean(np.abs(reference - candidate))),
        "pearson": float(np.corrcoef(reference.ravel(), candidate.ravel())[0, 1]),
    }


def analyze(output_dir: Path):
    tenex = np.load(output_dir / "tenex_results.npz")
    pyref = np.load(output_dir / "python_reference_results.npz")
    timing = json.loads((output_dir / "tenex_timing.json").read_text())
    timing.update(json.loads((output_dir / "python_reference_timing.json").read_text()))
    comparisons = {}
    for device in ("cpu", "cuda"):
        if f"dpt_{device}" not in tenex:
            continue
        comparisons[f"DPT ({device.upper()})"] = vector_metrics(pyref["dpt"], tenex[f"dpt_{device}"])
        comparisons[f"PAGA-DPT ({device.upper()})"] = vector_metrics(pyref["dpt"], tenex[f"paga_{device}"])
        comparisons[f"PAGA connectivities ({device.upper()})"] = matrix_metrics(
            pyref["paga_connectivities"], tenex[f"paga_connectivities_{device}"])
    report = {"timing_seconds": timing, "comparisons": comparisons}
    (output_dir / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["all", "generate", "tenex", "python-reference", "analyze"], default="all")
    parser.add_argument("--work", type=Path, default=Path("pseudotime_benchmark"))
    parser.add_argument("--cells", type=int, default=2000)
    parser.add_argument("--nodes", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--reference-python", default=PY_REFERENCE,
                        help="Python of the Scanpy environment")
    args = parser.parse_args()
    inputs, outputs = args.work / "input", args.work / "results"
    if args.mode in {"all", "generate"}:
        make_input(inputs, args.cells, args.seed, args.nodes)
    if args.mode == "python-reference":
        run_python_reference(inputs, outputs, args.repeats)
        return
    if args.mode in {"all", "tenex"}:
        run_tenex(inputs, outputs, args.repeats)
    if args.mode == "all":
        subprocess.run([
            str(args.reference_python), str(Path(__file__).resolve()), "--mode", "python-reference",
            "--work", str(args.work), "--repeats", str(args.repeats)], check=True)
    if args.mode in {"all", "analyze"}:
        analyze(outputs)


if __name__ == "__main__":
    main()

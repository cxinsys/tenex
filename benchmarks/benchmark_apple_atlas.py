"""Binary TE on the original Open Problems v1 count matrices in TENEX cell order.

This benchmark checks the raw files, gene IDs and trajectory metadata. It
never treats reconstructed log-normalized floats as the reference artifact.
Use the full default run for memory testing, or --genes 384 for quick checks.
"""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import h5py
import numpy as np
from scipy import sparse
import torch

import tenex as tx
from tenex.kernels import get_kernel
from datasets import DATASET_FILES, find_file
from prepare_inputs import expected_digest, expected_digests, sha256

RAW = {
    "zebrafish": ("2fbaae13bce2b607852da587162fed2aaa5270d52c2a851710d1729c1d524dc9", "<U37"),
    "cengen": ("53b379d2bcf5f8475c6bbf15a6cbdf9ebc707a37ec44b98001b5fa79a9bf9ba6", "<U26"),
}


def load_detection(name, raw, root, genes=None):
    expected, width = RAW[name]
    if sha256(raw) != expected:
        raise ValueError(f"Unexpected raw H5AD for {name}")
    digests = expected_digests()
    files = DATASET_FILES[name]
    metadata = {}
    for field in ("pseudotime", "branch"):
        file = find_file(str(root / name), files[field])
        if sha256(file) != expected_digest(digests, name, files[field]):
            raise ValueError(f"Checksum mismatch for {file}")
        metadata[field] = np.loadtxt(file, dtype=np.float32 if field == "pseudotime" else np.int32)

    with h5py.File(raw) as f:
        x = f["X"]
        constructor = {"csr_matrix": sparse.csr_matrix, "csc_matrix": sparse.csc_matrix}[x.attrs["encoding-type"]]
        counts = constructor((x["data"][:], x["indices"][:], x["indptr"][:]), shape=x.attrs["shape"]).tocsr()
        ids = f["var"][f["var"].attrs["_index"]].asstr()[:]
    # Open Problems v1 removes empty genes and cells with fewer than two counts.
    for _ in range(2):
        keep = np.asarray((counts > 0).sum(axis=0)).ravel() > 0
        ids, counts = ids[keep], counts[:, keep]
        counts = counts[np.asarray(counts.sum(axis=1)).ravel() >= 2]
    from io import BytesIO

    buffer = BytesIO()
    np.save(buffer, np.asarray(ids, dtype=width), allow_pickle=False)
    if hashlib.sha256(buffer.getvalue()).hexdigest() != expected_digest(digests, name, files["gene_names"]):
        raise ValueError("Gene order or identifiers differ from the TENEX reference")
    if counts.shape[0] != len(metadata["pseudotime"]) or not np.all(metadata["branch"] == 1):
        raise ValueError("Expected one trajectory containing all cells")
    if genes is not None:
        if not 2 <= genes <= counts.shape[1]:
            raise ValueError("Expected between two and all genes")
        counts = counts[:, np.random.default_rng(49).choice(counts.shape[1], genes, replace=False)]
    order = np.argsort(metadata["pseudotime"], kind="stable")
    # Detection is invariant under positive library-size scaling and log1p.
    result = np.empty(counts.shape[::-1], dtype=np.int8)
    for j in range(0, len(order), 256):
        result[:, j:j+256] = (counts[order[j:j+256]].toarray() > 0).T
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=RAW)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--data-root", type=Path, default=Path(__file__).resolve().parents[1] / "data")
    parser.add_argument("--genes", type=int)
    args = parser.parse_args()
    data = load_detection(args.dataset, args.raw, args.data_root, args.genes)
    n, cells = data.shape
    pairs = torch.from_numpy(np.random.default_rng(302).integers(n, size=(1024, 2), dtype=np.int64))
    pairs = pairs[pairs[:, 0] != pairs[:, 1]]
    reference = get_kernel("CPU-Kernel").compute_single_gpu(
        torch.from_numpy(data)[:, :, None], pairs, 2, torch.full((n,), 2), 1, None, "cpu")
    estimator = tx.HistogramTE(binarization="detection")
    estimator(data[:128, :2048], device="metal")
    start = perf_counter()
    result = estimator(data, device="metal")
    seconds = perf_counter() - start
    matrix = result.matrix
    actual = matrix[pairs[:, 1], pairs[:, 0]].numpy()
    np.testing.assert_allclose(actual, reference, atol=1e-6, rtol=1e-5)
    if matrix.diagonal().count_nonzero() or any(not a.isfinite().all() or a.min() < 0 for a in matrix.split(256)):
        raise ValueError("Invalid binary TE score matrix")
    print(json.dumps(dict(dataset=args.dataset, genes=n, cells=cells, pairs=n*(n-1),
                          seconds=seconds, kernel=result.kernel, cpu_checks=len(pairs),
                          max_error=float(np.max(np.abs(actual-reference))))))


if __name__ == "__main__":
    main()

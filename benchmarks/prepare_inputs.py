#!/usr/bin/env python
"""Prepare the zebrafish and CeNGEN benchmark inputs from public sources.

The expression matrices of these two datasets are the log-normalized layer of
the processed Open Problems datasets ``openproblems_v1/zebrafish`` and
``openproblems_v1/cengen`` (normalization ``log_cp10k``).  This script downloads
those files, writes each expression matrix in the layout read by the benchmarks,
copies the pseudotime and cell selection that TENEX distributes in ``data/``,
and checks every output against the recorded digests: ``data/SHA256SUMS``
lists the files distributed in ``data/`` and ``data/SHA256SUMS.external`` the
benchmark inputs that are not distributed (the expression matrices).

The outputs use the current file names of ``datasets.py`` (for example
``zebrafish_expression.npy`` and ``zebrafish_gene_ids.npy``).  The files in
``data/`` and the entries of the digest files are looked up under the current
name first and under the earlier name after it.  Both names hold the same bytes.

The processed mESC and skin inputs are archived separately (see
``data/README.md``).

Example
-------
python benchmarks/prepare_inputs.py --data-root /path/to/data
python benchmarks/run_benchmark.py --dataset zebrafish --data-root /path/to/data --validate-only

Requires ``anndata`` and about 10 GB of free memory for CeNGEN.
"""

import argparse
import hashlib
import os
import os.path as osp
import shutil
import sys
import urllib.request

import numpy as np

from datasets import DATASET_FILES
from datasets import find_file

REPO = osp.dirname(osp.dirname(osp.abspath(__file__)))
DATA = osp.join(REPO, "data")

OPEN_PROBLEMS = "https://openproblems-data.s3.amazonaws.com/resources/datasets/openproblems_v1"

SOURCES = {
    "zebrafish": {
        "url": f"{OPEN_PROBLEMS}/zebrafish/log_cp10k/dataset.h5ad",
        "name_dtype": "<U37",
    },
    "cengen": {
        "url": f"{OPEN_PROBLEMS}/cengen/log_cp10k/dataset.h5ad",
        "name_dtype": "<U26",
    },
}

# Files written from the downloaded h5ad file.
WRITTEN = ("expression", "gene_names")

# Files that TENEX distributes for these datasets: the Monocle 3 pseudotime of
# every cell and the cell selection (all cells).
DISTRIBUTED = ("pseudotime", "branch")

CHUNK_CELLS = 4096


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


# Digests of the files distributed in data/ and of the benchmark inputs that are not.
DIGEST_FILES = ("SHA256SUMS", "SHA256SUMS.external")


def expected_digests():
    digests = {}
    for digest_file in DIGEST_FILES:
        with open(osp.join(DATA, digest_file)) as handle:
            for line in handle:
                if line.strip() and not line.startswith("#"):
                    digest, name = line.split()
                    digests[name] = digest
    return digests


def expected_digest(digests, name, filenames):
    """Return the recorded digest of a file under its current or earlier name."""
    for filename in filenames:
        key = f"{name}/{filename}"
        if key in digests:
            return digests[key]
    raise SystemExit(f"no digest for {name}/{filenames[0]} in data/" + " or data/".join(DIGEST_FILES))


def download(url, path):
    if osp.exists(path):
        print(f"  using {path}")
        return
    print(f"  downloading {url}")
    partial = path + ".part"
    with urllib.request.urlopen(url) as response, open(partial, "wb") as out:
        shutil.copyfileobj(response, out, length=1 << 24)
    os.replace(partial, path)


def write_expression(h5ad, expression_path, gene_names_path, name_dtype):
    """Write the genes-by-cells float32 matrix and the gene identifiers."""
    import anndata

    adata = anndata.read_h5ad(h5ad, backed="r")
    layer = adata.layers["normalized"]
    n_cells, n_genes = adata.shape
    # A Fortran-ordered genes-by-cells array stores the cells-by-genes matrix
    # row by row, so each block of cells is written contiguously.
    out = np.lib.format.open_memmap(
        expression_path, mode="w+", dtype=np.float32,
        shape=(n_genes, n_cells), fortran_order=True,
    )
    for start in range(0, n_cells, CHUNK_CELLS):
        stop = min(n_cells, start + CHUNK_CELLS)
        block = layer[start:stop]
        block = block.toarray() if hasattr(block, "toarray") else np.asarray(block)
        out[:, start:stop] = block.astype(np.float32, copy=False).T
    out.flush()
    del out
    # The benchmark files store the identifiers with a fixed string width.
    np.save(gene_names_path, np.asarray(adata.var_names, dtype=name_dtype))
    adata.file.close()


def prepare(name, data_root, cache, digests):
    source = SOURCES[name]
    files = DATASET_FILES[name]
    target = osp.join(data_root, name)
    os.makedirs(target, exist_ok=True)
    h5ad = osp.join(cache, f"openproblems_v1_{name}_log_cp10k.h5ad")
    download(source["url"], h5ad)

    print(f"  writing {name} expression matrix")
    write_expression(
        h5ad,
        osp.join(target, files["expression"][0]),
        osp.join(target, files["gene_names"][0]),
        source["name_dtype"],
    )
    for field in DISTRIBUTED:
        shutil.copyfile(
            find_file(osp.join(DATA, name), files[field]),
            osp.join(target, files[field][0]),
        )

    failed = []
    for field in WRITTEN + DISTRIBUTED:
        key = f"{name}/{files[field][0]}"
        expected = expected_digest(digests, name, files[field])
        ok = sha256(osp.join(target, files[field][0])) == expected
        print(f"  {'OK ' if ok else 'BAD'} {key}")
        if not ok:
            failed.append(key)
    return failed


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data-root", required=True,
                        help="directory that receives <dataset>/ subdirectories")
    parser.add_argument("--cache", default=None,
                        help="directory for the downloaded h5ad files (default: DATA_ROOT/downloads)")
    parser.add_argument("--datasets", nargs="+", choices=sorted(SOURCES),
                        default=sorted(SOURCES))
    args = parser.parse_args()

    data_root = osp.abspath(osp.expanduser(args.data_root))
    cache = osp.abspath(osp.expanduser(args.cache or osp.join(data_root, "downloads")))
    os.makedirs(cache, exist_ok=True)
    digests = expected_digests()

    failed = []
    for name in args.datasets:
        print(name)
        failed += prepare(name, data_root, cache, digests)
    if failed:
        print("SHA-256 mismatch: " + ", ".join(failed), file=sys.stderr)
        sys.exit(1)
    print("All outputs match the recorded SHA-256 digests.")


if __name__ == "__main__":
    main()

"""Dataset registry for the four benchmarks reported in the TENEX paper.

The files are the exact processed inputs used for the measurements.  Each
dataset directory ``<dataset>/`` names its files after the dataset, for example
``mesc_expression.csv``, ``mesc_pseudotime.txt``, ``mesc_cell_selection.txt``,
and ``mesc_tfs.txt``.  The zebrafish and CeNGEN matrices are ``.npy`` files
with their gene identifiers in ``<dataset>_gene_ids.npy``.  These are the names
of the archived benchmark inputs.

Directories written with the earlier file names or with the generic names of
the TENEX benchmark data record on Zenodo (``expression.csv``,
``expression.npy``, ``gene_ids.npy``, ``pseudotime.txt`` and
``cell_selection.txt`` in each dataset directory) are read as well.  Each field
below lists the current name first and the other names after it, and the first
file present in the directory is used.  All names of a field hold the same
bytes.  TENEX
ships the small mESC tutorial input in ``data/mesc/`` under the earlier names.
The other processed datasets are not redistributed by TENEX.  See
``data/README.md`` for their provenance and preparation.
"""

import os.path as osp

# The default is ``<repository>/data``.  ``run_benchmark.py --data-root``
# overrides it without requiring a source-code edit.
DATA_ROOT = osp.join(osp.dirname(osp.dirname(osp.abspath(__file__))), "data")

# The input files of each dataset.  Every file field holds the current name
# first and then the earlier and generic names of the same file.
DATASET_FILES = {
    "mesc": {
        "expression": ("mesc_expression.csv", "expression.csv"),
        "pseudotime": ("mesc_pseudotime.txt", "pseudotime.txt"),
        "branch": ("mesc_cell_selection.txt", "branch.txt", "cell_selection.txt"),
        "description": "mESC, mouse embryonic stem cells (~3,281 genes x 459 cells)",
    },
    "skin": {
        "expression": ("skin_expression.csv", "skin_exp_data.csv", "expression.csv"),
        "pseudotime": ("skin_pseudotime.txt", "pseudotime.txt"),
        "branch": ("skin_cell_selection.txt", "skin_cellselect.txt", "cell_selection.txt"),
        "description": "skin squamous cell carcinoma (~1,960 genes x 7,490 cells)",
    },
    "zebrafish": {
        "expression": ("zebrafish_expression.npy", "zebrafish_exp_data.npy", "expression.npy"),
        "gene_names": ("zebrafish_gene_ids.npy", "zebrafish_exp_data_node_name.npy", "gene_ids.npy"),
        "pseudotime": ("zebrafish_pseudotime.txt", "pseudotime.txt"),
        "branch": ("zebrafish_cell_selection.txt", "branch.txt", "cell_selection.txt"),
        "description": "zebrafish embryogenesis (~25,258 genes x 26,022 cells)",
    },
    "cengen": {
        "expression": ("cengen_expression.npy", "norm_exp_data.npy", "expression.npy"),
        "gene_names": ("cengen_gene_ids.npy", "norm_exp_data_node_name.npy", "gene_ids.npy"),
        "pseudotime": ("cengen_pseudotime.txt", "pseudotime.txt"),
        "branch": ("cengen_cell_selection.txt", "branch.txt", "cell_selection.txt"),
        "description": "CeNGEN, C. elegans neuronal atlas (~22,469 genes x 100,955 cells)",
    },
}

FILE_FIELDS = ("expression", "gene_names", "pseudotime", "branch")


def find_file(directory, filenames):
    """Return the path of the first file of ``filenames`` found in ``directory``.

    The path of the current name (the first one) is returned when no file is
    present, so that an error message names the expected file.
    """
    for filename in filenames:
        path = osp.join(directory, filename)
        if osp.isfile(path):
            return path
    return osp.join(directory, filenames[0])


def resolve_dataset(name, data_root=None):
    """Return one dataset entry with absolute paths below ``data_root``."""
    root = osp.abspath(osp.expanduser(data_root or DATA_ROOT))
    directory = osp.join(root, name)
    entry = dict(DATASET_FILES[name])
    for field in FILE_FIELDS:
        if field in entry:
            entry[field] = find_file(directory, entry[field])
    return entry


DATASETS = {name: resolve_dataset(name) for name in DATASET_FILES}

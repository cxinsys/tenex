# Datasets

This directory holds the scRNA-seq data distributed with TENEX and defines the
layout expected by the benchmark harness. Pass another location with
`benchmarks/run_benchmark.py --data-root /path/to/data`. No source-code edit is
required.

## Data reuse

The Apache-2.0 license for TENEX covers the software and its original
documentation. Check the terms of each data source before using or
redistributing the data, including in commercial products. The TENEX
wheel and Python source distribution omit the benchmark data.

For mESC, the original TENET repository cited below gives no explicit
license for the files copied through FastTENET. Confirm permission for
your intended use or supply your own data. The Gene Ontology annotations
have separate [attribution requirements](https://geneontology.org/docs/go-citation-policy/).

## Datasets included in this repository

The mESC dataset (`data/mesc/`) contains expression profiles of mouse embryonic
stem cells, 3,281 genes by 459 cells (Tuck et al.). It is small enough to
distribute with the repository, so the mESC benchmark runs out of the box. The
directory contains these files.

- `expression.csv` holds the expression matrix (cells by genes). It is
  `tutorials/expression_dataTuck_sub.csv` of FastTENET
  (https://github.com/cxinsys/fasttenet, BSD-3-Clause), a gene subset of the
  processed matrix of TENET.
- `pseudotime.txt` holds the pseudotime ordering of the cells. It is
  identical to `pseudotimeTuck.txt` of TENET.
- `branch.txt` holds the branch and cell selection labels. It is identical to
  `cell_selectTuck.txt` of TENET.
- `tfs.txt` holds the transcription factor list, which is optional and used when
  inference is restricted to transcription factors. It is identical to
  `GO_symbol_mouse_regulation_of_transcription+sequence-specific_DNA_binding_list.txt`
  of TENET: the mouse gene symbols annotated in the Gene Ontology with
  regulation of transcription and sequence-specific DNA binding. The
  annotations come from the Gene Ontology (Gene Ontology Consortium,
  http://geneontology.org), which distributes them under the Creative Commons
  Attribution 4.0 International License (CC BY 4.0). Most of its names are not
  among the genes of `expression.csv`: `tnx.io.load_scrna(...,
  sources="data/mesc/tfs.txt")` keeps the names that are genes and drops the
  others with a warning that gives their count.
- `expression_raw.npy` (with the gene names in `expression_raw_node_name.npy`),
  `pseudotime_f4.npy` and `branch_i4.npy` hold the same values as
  `expression.csv` (transposed to genes by cells, float32), `pseudotime.txt`
  (float32) and `branch.txt` (int32), for loading as arrays.

The TENET files are those of the TENET repository
(https://github.com/neocaleb/TENET, commit
`91e7f630dff3c9b96092fd91221ae4013612ee23`; Kim et al., *Nucleic Acids
Research*, 2021, doi:10.1093/nar/gkaa1014), which states no license. They
reached TENEX through the tutorial data of FastTENET, which distributes the
same three files under the same names (`pseudotimeTuck.txt`,
`cell_selectTuck.txt` and `mouse_tfs.txt`).

The basic tutorial (`tutorials/tutorial_basic.py`) builds a small synthetic
expression matrix and reads no file of this directory. Load the mESC files for
TENEX with `tnx.io.load_scrna`, which keeps the cells of branch 1 and sorts them
by pseudotime.

```python
import tenex as tnx

data = tnx.io.load_scrna("data/mesc/expression.csv", "data/mesc/pseudotime.txt",
                         "data/mesc/branch.txt")
scores = tnx.HistogramTE()(data, device="auto")
```

## Exact benchmark layout

The expression matrices of skin, zebrafish and CeNGEN are not redistributed
here. The processed mESC and skin inputs came from the FastTENET benchmark. The
expression matrices of zebrafish and CeNGEN came from
[Open Problems in Single-Cell Analysis](https://openproblems.bio/datasets)
(`openproblems_v1/zebrafish/log_cp10k/dataset.h5ad` and
`openproblems_v1/cengen/log_cp10k/dataset.h5ad`, the `normalized` layer). The
pseudotime and branch files of zebrafish and CeNGEN are included in
`data/zebrafish/` and `data/cengen/`. Open Problems does not provide them: the
TENEX authors' group computed them with Monocle 3 from those expression
matrices (see Data sources). The original biological studies remain the
authoritative sources of the observations.

Place copies of the processed inputs under one root exactly as follows. The
mESC files shown here are the public TENEX aliases of the corresponding
FastTENET tutorial files.

```text
DATA_ROOT/
├── mesc/
│   ├── expression.csv
│   ├── pseudotime.txt
│   └── branch.txt
├── skin/
│   ├── skin_exp_data.csv
│   ├── skin_pseudotime.txt
│   └── skin_cellselect.txt
├── zebrafish/
│   ├── zebrafish_exp_data.npy
│   ├── zebrafish_exp_data_node_name.npy
│   ├── pseudotime.txt
│   └── branch.txt
└── cengen/
    ├── norm_exp_data.npy
    ├── norm_exp_data_node_name.npy
    ├── pseudotime.txt
    └── branch.txt
```

The SHA-256 digests of the exact benchmark inputs are recorded in two files.
Paths in both are relative to the directory that holds the dataset directories.

- `data/SHA256SUMS` lists every file distributed in this directory. Check it
  in a checkout with `cd data && sha256sum -c SHA256SUMS`.
- `data/SHA256SUMS.external` lists the inputs that are not distributed here
  (the skin files and the zebrafish and CeNGEN expression matrices). Check a
  prepared data root with
  `cd /path/to/data && sha256sum -c /path/to/tenex/data/SHA256SUMS.external`.

`benchmarks/prepare_inputs.py` writes the zebrafish and CeNGEN inputs from the
Open Problems files and checks them against both lists.

The exact source-name mapping for mESC is:

| FastTENET filename | TENEX public filename |
|---|---|
| `expression_dataTuck_sub.csv` | `expression.csv` |
| `pseudotimeTuck.txt` | `pseudotime.txt` |
| `cell_selectTuck.txt` | `branch.txt` |

For a NumPy expression matrix, the matching gene-name array is required
because names cannot be recovered from a bare array. Validate a prepared data
root without starting a benchmark:

```bash
for dataset in mesc skin zebrafish cengen; do
    python benchmarks/run_benchmark.py \
        --dataset "$dataset" --data-root /path/to/data --validate-only
done
```

## Data sources

The benchmark inputs and their underlying studies must be distinguished. mESC
and skin use processed FastTENET inputs (Sung et al., *Bioinformatics*, 2024,
doi:10.1093/bioinformatics/btae699). Zebrafish and CeNGEN use processed Open
Problems expression matrices with pseudotimes computed by the TENEX authors'
group. TENEX applies no additional normalization, gene filtering, cell
subsampling, or pseudotime inference to these files.

- **mESC**: Tuck et al., *Life Science Alliance*, 2018
  (doi:10.26508/lsa.201800124). This dataset was first used for transfer entropy
  analysis in TENET (Kim et al., *Nucleic Acids Research*, 2021,
  doi:10.1093/nar/gkaa1014). The processed matrix is the copy distributed under
  `data/mesc/`.
- **skin**: integrated from four Gene Expression Omnibus studies. Squamous cell
  carcinoma GSE144236 (Ji et al., *Cell*, 2020, doi:10.1016/j.cell.2020.05.039),
  cutaneous T cell lymphoma GSE147944 (Gaydosik et al., *Blood*, 2020,
  doi:10.1182/blood.2019004725), Th17 inflammatory skin GSE179162 (Godsel et al.,
  *J. Clin. Invest.*, 2022, doi:10.1172/JCI144363), and the melanoma sample
  GSM5551114 of GSE143791 (Kfoury et al., *Cancer Cell*, 2021,
  doi:10.1016/j.ccell.2021.09.005). Only the melanoma sample was taken from
  GSE143791, which is otherwise a prostate cancer bone metastasis series.
  FastTENET reports Scanpy preprocessing, removal of non-skin organs, BBKNN
  integration, highly variable gene selection, a PAGA trajectory, and random
  retention of 20% of cells. The supplied matrix has 1,960 genes and 37,449
  cells, and the selection vector retains 7,490 cells. Its signed scaled values
  range from -2.6245 to 10 and are capped at 10.
- **zebrafish**: GSE112294 (Wagner et al., *Science*, 2018,
  doi:10.1126/science.aar4362). The Open Problems input contains 25,258 genes
  and 26,022 cells. Its values are `log(1 + x)` after normalization to 10,000
  counts in each cell. `data/zebrafish/pseudotime.txt` and `branch.txt` were
  computed by the TENEX authors' group with Monocle 3 from this matrix, rooted
  at an enveloping layer (EVL) cell at 4.7 hours post fertilization;
  `branch.txt` selects every cell.
- **cengen**: GSE136049 (Taylor et al., *Cell*, 2021,
  doi:10.1016/j.cell.2021.06.023), also available from the project portal at
  https://www.cengen.org/. The Open Problems input contains 22,469 genes and
  100,955 cells and uses the same expression transformation as the zebrafish
  input. `data/cengen/pseudotime.txt` and `branch.txt` were computed by the
  TENEX authors' group with Monocle 3 in the same way, rooted at a PLN neuron;
  `branch.txt` selects every cell.

Each GEO accession resolves at
`https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=<ID>`.

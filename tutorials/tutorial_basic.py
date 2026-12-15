"""Basic TENEX tutorial: scRNA-seq loading, composable pipelines, and GRN inference."""

import numpy as np
import tenex as tnx


def main():
    # 1. Create synthetic aligned scRNA-seq data (or load via `tnx.io.load_scrna`)
    rng = np.random.default_rng(42)
    n_genes, n_cells = 32, 400
    expression = rng.lognormal(mean=0.0, sigma=0.5, size=(n_genes, n_cells)).astype(np.float32)
    expression[1, 1:] += 3.5 * expression[0, :-1]  # g0 -> g1
    expression[2, 1:] += 3.5 * expression[1, :-1]  # g1 -> g2
    gene_names = np.array([f"G{i}" for i in range(n_genes)])
    tfs = gene_names[:8]

    data = tnx.ExpressionData(values=expression, variable_names=gene_names, sources=tfs)

    # 2. Eager mode: compute TE once (stays device-native on GPU when available)
    te = tnx.HistogramTE(tau=1, binning="FSBW-L")
    scores = te(data, device="auto")
    print("ScoreMatrix:", scores)

    # Reuse the same device-resident ScoreMatrix across multiple selectors & transforms
    fdr_res = tnx.FDR(alpha=0.05, dpi_trim=True)(scores)
    clr_res = tnx.FDR(alpha=0.05, dpi_trim=False)(tnx.CLR()(scores))
    print(f"FDR edges: {len(fdr_res.grn)} (pre-trim: {len(fdr_res.pre_trim_grn)})")
    print(f"CLR edges: {len(clr_res.grn)}")

    # 3. Composable Pipeline (pipe-operator syntax)
    pipe = (
        tnx.HistogramTE(tau=1)
        | tnx.NetworkDeconvolution(scale=0.99)
        | tnx.CLR()
        | tnx.FDR(alpha=0.05, dpi_trim=False)
    )
    print("Execution plan:", pipe.explain(device="auto"))
    pipe_res = pipe(data, device="auto")
    print("Top 5 edges:", pipe_res.grn.to_edge_list()[:5])

    # 4. Surrogate statistical test + post-selection edge deconvolution
    surr_pipe = (
        tnx.HistogramTE(tau=1)
        | tnx.SurrogateTest(n_surrogates=50, alpha=0.05)
        | tnx.NetworkDeconvolution(scale=0.99)
    )
    surr_res = surr_pipe(data, device="auto")
    print(f"Surrogate significant edges: {len(surr_res.grn)}")

    # 5. Functional one-liner
    quick = tnx.infer_network(data, estimator="gaussian", selector="fdr", device="auto")
    print(f"Gaussian TE edges: {len(quick.grn)}")


if __name__ == "__main__":
    main()

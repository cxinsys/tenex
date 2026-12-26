---
hide:
  - navigation
  - toc
---

# TENEX

TENEX computes **transfer entropy** on CPUs, NVIDIA GPUs and Apple Silicon to infer gene regulatory
networks from single-cell RNA-seq data. Order cells along a trajectory,
score candidate regulators, and export a directed network. You can also
analyze ordered time series or run the examples on a CPU.

[Install TENEX](installation.md){ .md-button .md-button--primary }
[Run the first example](quickstart.md){ .md-button }

[Run on Apple Silicon](apple-silicon.md){ .md-button }

<a id="features"></a><a id="where-to-next"></a>

## Choose a starting point

<div class="grid cards" markdown>

-   **I have a gene expression matrix**

    ---

    Check which axis holds cells, align branch labels and pseudotime,
    and restrict sources to transcription factors.

    [Prepare your data](inputs.md) · [Run the mESC example](mesc.md)

-   **I need a cell order**

    ---

    Choose a method, specify a root, and check the order before using
    it to score gene pairs.

    [Estimate pseudotime](pseudotime.md)

-   **I have time series data**

    ---

    Compare histogram and Gaussian estimators. Keep independent
    trajectories separate so lagged pairs stay within each series.

    [Choose an estimator](compute.md) · [Use multiple series](gaussian.md)

-   **I have scores**

    ---

    Inspect the strongest pairs, choose a selection rule, and save
    named edges for downstream analysis.

    [Select edges](inference.md) · [Save results](results.md)

</div>

<a id="why-tenex"></a>

## Read a score

A score from A to B measures how much the present of A helps predict
the future of B given the history of B. In a pseudotime analysis, nearby
cells can be different individuals. A directed edge is a candidate
association that needs independent biological validation.

On a GPU the default histogram estimator can merge bins to fit available
shared memory. This can change scores and selected edges. To keep the
original bins, use `HistogramTE(coarsening=False)` without a fixed cap.

<a id="performance"></a>

[Interpret transfer entropy](concepts.md) · [Look up a Python call](api.md) ·
[Review the benchmarks](benchmarks.md)

<a id="license"></a>

!!! note "License"
    This source tree permits commercial use under Apache-2.0. Earlier
    releases retain their original terms. See [Licensing](licensing.md)
    for redistribution, third-party code and example data.

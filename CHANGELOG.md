# Changelog

## 0.2.1rc3

- Apple Silicon shares packed binary windows between NEON and Metal for
  histogram TE and POINT. Gaussian TE distributes work across source
  panels and device groups.
- Update explicit histogram kernel names and result filters. The names
  `Metal-Histogram`, `Metal-Binary`, `Metal-Exact` and `Metal` are now
  `MTL-HTE`, `MTL-HTE-B2`, `MTL-HTE-EX` and `MTL-HTE-MPS`, respectively.
  Gaussian and multivariate kernel names follow the [Metal naming guide](docs/kernels.md#apple-metal).
  Device arguments are unchanged.
- The Apple wheel builders compile and link all Metal shader sources by
  default. The native HTE library is embedded. Other shaders retain runtime
  specialization. Set `TENEX_METAL=0` to skip offline compilation.
- The [Apple benchmark guide](docs/apple-benchmarks.md) includes input
  hashes, individual timings and a script for comparing device groups.

## 0.2.1rc2

- Apple Silicon can distribute binary histogram counts and Gaussian
  products across CPU, Metal and Core ML. Explicit device groups also
  support conditional Gaussian TE with float64 products.
- Apple Silicon supports native POINT, Gaussian surrogate tests and
  staged histogram pipelines from pseudotime. Use `set_cpu_threads`
  to choose the CPU thread budget.
- The Apple Silicon installation, device and CPU thread guides now
  include examples for selecting and comparing execution options.

## 0.2.1rc1

The original TENEX code and documentation now use Apache-2.0. Commercial
use is permitted without a separate agreement. Third-party components
retain their own licenses. Earlier releases retain the terms distributed
with them.

This candidate is for testing on TestPyPI. The existing GitHub release
and its wheels are unchanged.

- `MultivariateGaussianTE` now runs on the CPU, including partial
  correlations, analytic p-values and network deconvolution.
- `MultivariateHistogramTE` and `MultivariateGaussianTE` accept GPU lists
  and `device="cuda:all"`. Each GPU scores a subset of targets against the
  full set of sources. The first GPU gathers the results before CLR,
  deconvolution, analytic tests and network selection.
- Apple Silicon now supports explicit `HistogramTE(...)(data, device="metal")`
  with binary, tiled and sparse histogram shaders, host binning and host scores.
  Automatic CPU/CUDA selection is unchanged. The arm64 macOS CPU kernel
  also uses NEON for dense joint counts.
  Use `device="mps"` to keep pairwise histogram scores on the Apple GPU.
  Build with `TENEX_METAL=1` to embed the native Metal library.
- The `pseudotime-reference` extra now installs only `threadpoolctl`.
  The source and wheel distributions omit unused Eigen and Spectra headers.
- CPU and Metal builds no longer offer a CUDA-only CuPy dependency.
  Source builds use the wheel builder included with setuptools.
- `monocle3(..., device="cuda", reference=True)` keeps GPU neighbor searches
  and uses the CPU reference arithmetic for SimplePPT. This preserves cell
  order when small rounding differences would change the principal graph.
  The default CUDA computation is unchanged.
- The default `storage="inmem"` keeps scores and sorting buffers in memory.
  `storage="mmap"` (with `storage_dir` and `max_host_memory`) on
  `GaussianTE`, `FDR(use_p_values=True)` and their pipeline keeps the score
  arrays in private files and selects edges with an external sort in native
  CPU code, for scores larger than the host memory. The edges and scores have
  the bits of the in-memory route. The working blocks take the available host
  memory (at most `max_host_memory` when it is given), and the free disk space
  of the worst case is checked before the scores. The sorts form runs in
  memory and merge them through buffers of a planned size, and every pass
  reads and writes the files in order, so that a selection runs at its least
  host memory without refusing after the scores. A `storage_dir` on a file
  system held in memory (`tmpfs`, `ramfs`) is refused, and the default
  folder is the system temporary folder or, when that is held in memory,
  the TENEX cache folder.
- A Gaussian TE call runs its route once on a small input of its own before
  its first memory check in a process (values centered within each segment,
  so that every GEMM path resolves them, and a degenerate pair for the exact
  test of pairs with `|r| = 1`). The runtime that a first call keeps is then in
  place when the checks read the available memory, and no note of the small
  inputs reaches the caller. Before that runtime is loaded, on a GPU or on the
  CPU, the call checks the host memory against a measured upper bound and
  raises `ValueError` when the host cannot hold it. The bounds are readings
  for the builds pt215cu132, pt212cu132 and pt211cu128 on an RTX PRO 6000
  Blackwell Max-Q (12.0), a GeForce RTX 4090 (8.9) and a GeForce RTX 2080 Ti
  (7.5) with an empty kernel cache of the CUDA driver, plus the largest range
  of the readings of one option set between processes. The probes of the GEMM
  paths count when no fresh probe file of the device exists, and the samples
  of the small inputs take larger terms when their exact filter adds the
  group of the pooled samples of short segments. The small inputs of a route
  check no plan of their own. Other builds and GPU architectures
  take the largest reading of each part.
- Gaussian TE plans its host memory before any work, on the CPU (smaller
  target blocks when the host is short) and on a GPU (the copies, the host
  outputs, the staging and result pieces, the exact test, the analytic
  p-values, the heavy-tail rule and the cuBLAS kernels of the shapes of its
  products, measured for each GEMM path and level). It raises `ValueError`
  before any work when the least plan does not fit.
- On a GPU the exact test of pairs with `|r| = 1` runs in kernels of the TENEX
  extension with exact integer arithmetic, also the projections of its input
  in sparse form and the products of the filter of the Gaussian surrogate
  test. The memory plan of the exact test counts the target side of each row
  of a block. The results do not change.
- With several standardized segments that are shorter than the columns of
  the model, the exact filter adds a group of the pooled samples, so that the
  exact test no longer runs for every pair. A pair whose segments have
  irrational scale ratios is decided segment by segment when one segment pins
  the coefficients of its columns, by the segments together when one free
  coefficient remains, on a support of a few columns, or by the signs of two
  determinants when the pooled samples are as many as the columns, without
  the minors of every set of its columns. The decisions do not change. The
  bordering of minors that a pair may still need is planned from a bound of
  its host memory before the scores.
- The Gaussian surrogate test runs the exact test of its surrogate pairs
  before its scores and checks the host memory of that test beside the host
  arrays of its passes, so that it refuses before any score.
- A pipeline with `FDR(use_p_values=True)` checks the host memory of the
  selection before its estimator works (the selected edges at their largest
  number with their DPI trim, the host outputs that the estimator keeps and
  the kernels that it may still load). The check after the scores plans for
  the pairs whose p-value is at most `alpha`. The DPI trim takes edges whose
  TE is 0, negative or NaN without an n x n matrix. `dpi_trim_threshold`
  must be finite.
- Under a cgroup memory limit the room of a check leaves one charge batch of
  64 pages for each CPU on which the process can run.
- The half-life decay of the multivariate scores and p-values uses a fixed
  exponential function instead of the C math library, so the p-values have the
  same bits for every memory plan, batch size and GPU model.

## 0.2.1 (2026-12-16)

- Start Monocle 3 from a cells-by-genes count matrix with
  `tenex.pseudotime.monocle3(counts=..., root_cells=...)`. The new
  `estimate_size_factors` and `preprocess_cds` operations support PCA and
  LSI on the CPU and CUDA. Duplicate COO entries are summed in float64.
- Compute analytic p-values for multivariate Gaussian TE in native code.
  The order of summation stays fixed across memory plans and batch sizes.
- Copy only the requested source rows for `FDR(use_p_values=True)` and
  check available host memory before allocating the row buffers.
- Support PyTorch versions without wide unsigned label types in the
  pseudotime and result APIs.

## 0.2.0 (2026-12-15)

This version introduces the modular 0.2.0
public API, native single-call C++/CUDA execution, Gaussian and multivariate TE
estimators, and GPU-accelerated pseudotime inference.

- CPU-only wheels support stable pseudotime ordering through the native CPU module.
- Wheel builds check release versions and publish separate indexes per version
  and accelerator. Manual builds produce artifacts for testing.

### Public API

TENEX 0.2.0 organizes the package into six focused submodules (`tenex.io`,
`tenex.te`, `tenex.transforms`, `tenex.inference`, `tenex.pseudotime`,
`tenex.kernels`) with curated top-level exports and device-native
`torch.Tensor` containers:

- **Data & I/O (`tenex.io`)**: `ExpressionData`, `load_scrna`,
  `log_total_counts`, `binarize`, `available_binarizers`. Accepts NumPy arrays,
  SciPy sparse matrices, PyTorch tensors, CuPy arrays, and `AnnData` objects.
- **Estimators (`tenex.te`)**: `HistogramTE` (`TNX-HTE`), `GaussianTE`
  (`TNX-GTE`), `MultivariateGaussianTE` (`TNX-mGTE`), and
  `MultivariateHistogramTE` (`TNX-mHTE`), all returning device-native
  `ScoreMatrix`.
- **Score & Edge Transforms (`tenex.transforms`)**: `NetworkDeconvolution` and
  `CLR`, composable before or after link selection.
- **Selectors & Results (`tenex.inference`)**: `FDR`, `SurrogateTest`, `TRACE`,
  and `POINT`, returning `NetworkResult` (`SurrogateResult`, `TRACEResult`,
  `POINTResult`, `TrajectoryResult`) and device-native `GRN`.
- **Composition & Shortcuts**: `Pipeline` (with `|` pipe syntax and `.explain()`),
  functional shortcuts `transfer_entropy` and `infer_network`, and single-GPU
  end-to-end `trajectory_grn`.
- **Pseudotime (`tenex.pseudotime`)**: `run`, `dpt`, `paga`, `slingshot`,
  `monocle3` (C++ and CUDA), `PseudotimeResult`, and low-level building blocks
  in `tenex.pseudotime.steps` / `tenex.pseudotime.ops`.
- **Runtime & Extensibility**: unified `device` parameter (`"auto"`, `"cpu"`,
  `"cuda"`, `"cuda:i"`, `i`, `[0, 1]`, `"cuda:all"`), thread-safe
  `set_verbose` / `is_verbose` / `verbose_mode`, `SmallDataCUDAWarning`,
  `__version__`, and the kernel registry in `tenex.kernels`.
- **Naming**: acronym classes are written in capitals (`TRACEResult`,
  `TRACEDetails`, `POINTResult`, `POINTDetails`, `POINTStep`,
  `UMAPEmbedding`). Arguments and attributes use snake_case:
  - the pseudotime functions (`dpt`, `paga`, `slingshot`, `ops.knn`,
    `ops.scanpy_neighbors`) take their coordinates as `data`
  - `ops.diffusion_map` takes its transition matrix as `transitions`
  - `TEKernel.peak_bytes_per_pair` and `TEKernel.peak_batch_bytes` take
    `n_time` and `n_components`
  - matrix functions of `tenex.inference.clr` and `tenex.inference.nd` take
    `matrix`
  - size arguments of the kernel and planning helpers are `n_surrogates`,
    `n_time`, `n_components`, `n_bins`, `target_nulls`, `n_groups`,
    `n_samples` and `n_values`
  - the native spline operations are named `slingshot_smoothing_spline_*`
- **Dtype names**: dtype arguments (`dtype`, `output_dtype`, `input_dtype`,
  `gemm_precision`) take the NumPy names (`"float16"`, `"float32"`,
  `"float64"`, also `"half"`, `"single"`, `"double"`) and NumPy, PyTorch or
  Python float types. Short names such as `"fp32"` or `"f32"` raise
  `ValueError`.
- `tenex.kernels.__all__` lists only the kernel API (`TEKernel`, `register`,
  `registered_kernels`, `get_kernel`, `select_kernel`,
  `component_exclusions`).

### Added

- **Native C++/CUDA backend (`backend="auto"` / `"native"`)**: runs
  discretization, dense remapping, optional coarsening, pairwise TE, and matrix
  assembly inside one C++/CUDA call on one or more GPUs (or one C++ call on
  CPU) with zero intermediate host-device copies. `backend="auto"` (the
  default) always selects `"native"`. A setting that only `backend="torch"`
  supports raises `ValueError` under `"auto"` or `"native"`, naming the
  setting and asking for `backend="torch"`. These settings are:
  - an explicit `kernel=`
  - `binning_backend` other than `"auto"` or `"cuda"`
  - `binarization_backend=`
  - a binning or binarization without a native implementation
  - on the CPU, any binarization or a binning other than `FSBW-L`
- **All ten FastTENET discretization methods** in C++/CUDA (`FSBW`, `FSBW-L`,
  `FSBW-R`, `FSBW-B`, `FSBW-I`, `FSBW-T`, `FSBN`, `FSBQ`, `kmeans`, `log`)
  with matching boundary and tie rules.
- **Histogram binning modes**: `coarsening` (`True` default
  `TNX-HTE-C`, `False` uncoarsened `TNX-HTE-NC`) and `bin_max_fix`
  (`TNX-HTE-CBk`, `TNX-HTE-NCBk`). Automatic coarsening can depend on GPU
  shared memory. Disable it to preserve the original bin partition.
- **Multi-series histogram TE**: accepts a list of series or 3-D array,
  binning across all samples while keeping lag pairs within each series.
- **Pairwise Gaussian TE (`GaussianTE`, `TNX-GTE`)**: supports target history
  (`history`, `history_step`), multi-lag sources (`source_lags`), conditioning
  variables (`conditions="log_total_counts"` or arrays), multiple segments
  (`segments`, `segment_ids`), deterministic int8/FP64 GEMM paths
  (`gemm_path`, `gemm_precision`), sparse-source routing (`sparse`), and
  analytic p-values.
- **Multivariate TE (`MultivariateGaussianTE` and `MultivariateHistogramTE`)**:
  native conditional TE on 3-D `(cells, time, genes)` time-series counts with
  TF-activity half-life smoothing, PCA conditioning, optional Network
  Deconvolution (`TNX-mGTE`), and optional CLR (`TNX-mHTE`).
  `MultivariateGaussianTE(p_values=True)` adds two-sided analytic p-values
  with a cell-cluster or Bartlett adjustment. The default score calculation
  uses fixed blocks. For reproducible scores across GPU models, use
  `exact_form=True` with `gemm_precision="float64"`.
- **Link inference & transforms**:
  - `FDR`: standardized one-sided Gaussian tail Benjamini–Hochberg threshold
    with optional DPI trimming (`.grn` and `.pre_trim_grn`). Set
    `use_p_values=True` to select from analytic p-values before score
    transforms. With this option, `top_k` ranks by increasing p-value.
    FDR, CLR and network deconvolution respect the source order recorded
    in `ScoreMatrix.source_indices`.
  - `SurrogateTest`: time-shift surrogate testing (`"mirror"`, `"circular"`,
    `"block"`, `"random"`) with pooled sparsity-stratified empirical p-values
    (`"pooled"`), `"scaled_chi2"`, or `"mc"` for both `HistogramTE` and
    `GaussianTE`, running natively on GPU in `Pipeline`.
  - `TRACE` for histogram TE and `POINT` for histogram or Gaussian density.
  - `CLR` and `NetworkDeconvolution` transform square score matrices.
    `NetworkDeconvolution` also reweights selected edges and preserves
    the original graph in `.raw_grn`.
- **Native GPU/CPU pseudotime (`tenex.pseudotime`)**: C++ and CUDA
  implementations of DPT, PAGA cluster-graph construction + DPT, Slingshot,
  and Monocle 3 graph learning and cell ordering, plus an approximate SimplePPT
  core, with zero-copy GPU handoff to `trajectory_grn` and `Pipeline`.
- **Monocle 3 from principal components**: `tenex.pseudotime.ops.umap_embedding`
  (Monocle 3 `reduce_dimension` UMAP step with its defaults) and
  `tenex.pseudotime.ops.cluster_cells` (Leiden clusters and partitions), exact
  on the CPU and with a CUDA path (`neighbor_search`, `layout`).
  `tenex.pseudotime.monocle3` and `run("monocle3", ...)` run them first when
  given principal components or no clusters (`reduce_dimension`,
  `umap_options`, `cluster_options`).
- **Self-contained CPU linear algebra & cross-platform wheels**: CPU wheels for
  Linux x86_64, Windows x86_64, macOS arm64, and macOS x86_64 using TENEX's own
  CPU kernels (no bundled or system BLAS/LAPACK required), plus CUDA AOT wheels
  for Linux x86_64 and Windows x86_64 (`cu132`, `cu128`).
- **Device memory planning**: every stage plans memory against device capacity
  and tiles work automatically instead of running out of memory.
- **Reproducible benchmark harness (`benchmarks/`)**: records warm-up and timed
  runs, native phase timings, input SHA-256 digests, and hardware metadata, and
  supports Zenodo benchmark archive layouts.

### Changed from 0.1.0

- Replaced the monolithic 0.1.0 `TransferEntropyEngine` / `NetWeaver` entry
  points with composable, immutable estimators (`HistogramTE`, `GaussianTE`,
  `MultivariateGaussianTE`, `MultivariateHistogramTE`), transforms
  (`NetworkDeconvolution`, `CLR`), selectors (`FDR`, `SurrogateTest`, `TRACE`,
  `POINT`), and `Pipeline` (`|`).
- Replaced `ScRnaData` with `ExpressionData`; `tenex.io.load_scrna` records
  `sources` and `total_counts` automatically for downstream stages.
- Unified device selection across every module under `device=` (`"auto"`,
  `"cpu"`, `"cuda"`, `"cuda:i"`, `i`, `[0, 1]`, `"cuda:all"`), keeping all
  results device-native with explicit `.to_numpy()` / `.matrix_numpy()` export.
- Renamed binarization method `"nonzero"` to `"detection"` (`1[x > 0]`).
- Moved the kernel registry to `tenex.kernels` (`select_kernel`,
  `registered_kernels`, `get_kernel`, `TEKernel`).
- GEMM-B2 is selected only for bins of one component per sample (`K = 1`).
  Binary `FSBW-B` and `FSBW-T` bins take a histogram kernel, and requesting
  `kernel="GEMM-B2"` for them raises `ValueError` (`TEKernel.supports_components`,
  `tenex.kernels.component_exclusions`). GEMM-B2 runs only with
  `backend="torch"`. The native default uses Full-SMEM on GPUs and CPU-Kernel
  on the CPU, also for binary data.
- TRACE results expose `out_te` and `in_te` (attributes and `to_numpy` keys)
  in place of the 0.1.0 `outte` and `inte`, matching `TRACEDetails`.
- FSBW binning raises `ValueError` on every route (NumPy, C++, CUDA) for a gene
  whose float32 raw bins are not representable (overflowing shifted boundary or
  a floored quotient beyond `2^24`) instead of merging distinct values into one
  bin. Under a bin limit, every quotient above the largest raw bin takes that
  bin on every route.

### Input rules and results

Transfer entropy estimators:

- `HistogramTE` honors `segments` and `segment_ids` of `ExpressionData` and of
  a 2-D host matrix. The input is split into series, so no lag pair crosses a
  series boundary. Segments with a CUDA tensor, a sparse matrix, a list of
  series or a 3-D array raise `ValueError`. `ScoreMatrix` carries the series starts
  (`segments`) for the selectors that follow.
- `HistogramTE` accepts a NumPy matrix in `samples_first` layout, as it
  accepts a CUDA tensor.
- `binarization_kwargs` accepts only the key `"q"`. Any other key raises
  `ValueError`.
- An explicit `kernel=` with `backend="torch"` is checked against the bins
  after coarsening to `bin_max_dev`.
- Estimators run with `sources` return on a GPU the same
  `(n_genes, n_genes)` matrix, `partial_correlation` and `p_values` as on the
  CPU, with the CPU fill value in the rows of the other genes. `GaussianTE`
  keeps only the `(n_sources, n_genes)` rows on the device and builds the
  `(n_genes, n_genes)` array at its first access (on the device when it fits,
  else on the host).
- `GaussianTE(segment_standardize=False)` on the CPU centers the rows in two
  passes and orthogonalizes the conditioning rows, so segments with large
  offsets keep their accuracy.
- `GaussianTE(source_lags=...)` raises `TypeError` for a value that is not a
  sequence of integers.
- `MultivariateHistogramTE` errors name `MultivariateHistogramTE`. A gene
  index outside `[0, n_genes)` raises `ValueError`.

Selectors and pipelines:

- `FDR` and `SurrogateTest` accept `sources` only among the sources of the
  scores. Other names raise `ValueError` instead of reading untested rows.
- `FDR` accepts the source-row `ScoreMatrix` of a multivariate estimator. A
  score matrix that is neither square nor source rows raises `ValueError`
  before any device work. `CLR` and `NetworkDeconvolution` on source rows
  raise `ValueError` that points to `FDR`.
- `SurrogateTest` rules:
  - `n_surrogates` must be an integer of at least 3 (`TypeError` or
    `ValueError` at construction)
  - under the pooled null, `n_surrogates` must also reach `min_distinct`
    (`ValueError` at construction for `p_method="pooled"` and at run time
    for `"auto"`)
  - the number of surrogates actually used (`n_surrogates`, capped by the
    shifts that the series allow) must reach the same minimum under the
    pooled null. Each route raises `ValueError` before the test and the
    native routes check the shift taken again after the run
  - `taus`, `block_length`, `n_strata`, `min_distinct` and `seed` must be
    integers (`TypeError`), and repeated `taus` raise `ValueError`
  - shifts stay within each series for segment input
- Multi-lag `SurrogateTest(taus=[...])` in `Pipeline`:
  - Benjamini–Hochberg runs over the tested pairs (the source rows)
  - `dpi_trim` runs once on the combined edges
  - `keep_scores` and `return_intermediates` keep `te_tau{t}`, `te` and
    `surrogate_test`
  - `weighted_sum` uses the `alpha` of the selector
  - `GaussianTE` with several `taus` raises `ValueError` when the
    `Pipeline` is built
- `.pre_trim_grn` is set whenever `dpi_trim=True`, also for a network
  without edges, on every route.
- `TRACE` raises `ValueError` for scores computed with a subset of sources.
  `TRACE` computes OutTE and InTE within each series of segment input.
- `POINT` rules:
  - `tau=None` (the default) takes the `tau` of the estimator, else 1
  - `alpha` must lie in `(0, 1)` for both densities
  - options are checked at construction as given, without coercion
  - histogram `POINT` splits segment input into series
  - Gaussian `POINT` takes the input segments when its estimator has none
- `Pipeline([estimator, POINT])` forwards `tau`, the discretization,
  `segments` and `conditions` of the estimator to `POINT`. It raises
  `ValueError` for estimator options that `POINT` does not use, for a
  conflicting `tau` or density, and for `POINT` options set next to an
  estimator. Settings are compared by meaning, so dtype spellings such as
  `np.float64` and `"float64"` are equal. `HistogramTE` with the default
  `coarsening` or `coarsening=False` is accepted, and `coarsening=True` raises
  `ValueError`. Segments for `POINT` after `HistogramTE` are given through
  `ExpressionData(values, segments=...)`.
- `infer_network(selector="point")` with an estimator name and no
  `estimator_kwargs` runs `POINT` alone with its own `tau` and
  discretization. `estimator="gaussian"` or `POINT(density="gaussian")`
  selects the Gaussian density. An estimator instance or `estimator_kwargs`
  keep the `Pipeline` route.

Data loading and trajectories:

- `load_scrna` keeps the transcription factors of `sources` that are genes of
  the data and warns about the others. `ValueError` if none remains.
- `load_scrna` branch labels must be integers. Fractions and NaN raise
  `ValueError`.
- One pseudotime order rule holds in `load_scrna`, `PseudotimeResult.order`
  and `trajectory_grn`. A NaN pseudotime of a selected cell raises
  `ValueError` with the count. Infinite pseudotime sorts last with a
  `UserWarning`.
- `trajectory_grn(sources=...)` takes names from `variable_names`.

Pseudotime:

- `device=None` runs on the device of the inputs. A NumPy input runs on the
  CPU and a CUDA input on its GPU without a copy. `device="auto"` keeps a
  CUDA input on its GPU and runs a host input on the current GPU when CUDA is
  available, else on the CPU. The rule holds for `dpt`, `paga`, `slingshot`,
  `monocle3` (default `"cpu"`), `ops.knn`, `ops.scanpy_neighbors`,
  `ops.umap_embedding`, `ops.cluster_cells` and SimplePPT.
- `output="cupy"` with a CPU device raises `ValueError` before any
  computation (`dpt`, `paga`, `slingshot`, SimplePPT).
- `dpt` and `paga` need at least three cells. With `eigensolver="native"` or
  `"arpack"` they need four, and three cells raise `ValueError`.
  `eigensolver="lanczos"` accepts three cells.
- `ops.diffusion_map` accepts a CSR transition matrix and raises
  `ValueError` for one that is not square.
- `slingshot` input rules:
  - a membership column whose values are all zero, or that is named `"-1"`,
    holds no cluster: `end_cluster` naming it raises `ValueError`, and
    `start_cluster` naming it warns (`UserWarning`) and is not used
  - `cluster_names` must be distinct (`ValueError`)
  - the label `-1` of a signed integer or floating type (and the string
    `"-1"`) leaves a cell unclustered, while every value of an unsigned type,
    its largest one too, is a cluster label
  - `smoother` accepts `"smoothing_spline"`. `"smooth.spline"` and `"loess"`
    raise `NotImplementedError`, and other strings raise `ValueError`
- `monocle3` and `run("monocle3", ...)` check root cells, cluster and
  partition codes, `use_partition`, `rng_state`, `random_seed`,
  `cell_names`, `ncenter` and `maxiter` before the UMAP step runs. Clusters
  without partitions under `use_partition=True` raise `ValueError` that
  names the `partitions=` option.
- `run("monocle3", ...)` accepts float32 principal components when its UMAP
  step runs.
- SimplePPT raises `ValueError` on the tiled path, as on the dense path, when
  `sigma` is so large that every soft weight rounds to 1.
- The Monocle 3 normal tail returns the NaN bits of R for NaN input on every
  platform. An input that is R's `NA` gives `NA`, and any other NaN (also
  `s < 0`) gives the canonical NaN.

Error messages:

- Messages name the argument `data` of the pseudotime functions and use
  American spelling (`neighbor`, `center`, `generalized`).
- `slingshot` names `data` in its finite-coordinate message. A non-finite
  cluster covariance names both causes (fewer than two cells, or coordinate
  overflow).
- `CLR` and `NetworkDeconvolution` on source rows and the `Pipeline` check
  after a multivariate estimator recommend `FDR`.

### Performance and scale

- `MultivariateHistogramTE(clr=True)` computes CLR from the source rows in
  blocks without a genes × genes matrix. On a GPU without room for these
  blocks it computes CLR on the host.
- PAGA cluster connectivities on the CPU take `O(n_clusters^2)` work instead
  of `O(n_clusters^3)` (3,000 clusters: 0.13 s instead of 5.4 s) with
  identical results.
- The GPU histogram TE kernels split launches over more than `2^31 - 1` gene
  pairs.
- `MultivariateGaussianTE` Network Deconvolution indexes its system with
  64-bit integers.

### Random number generation

- TENEX includes its own Philox4x32-10 generator for host and device. Its
  streams equal those of cuRAND `Philox4_32_10` for POINT, the surrogate
  shifts and the native pipeline. No cuRAND header or library is needed.
- TENEX includes its own MT19937 for host and device, equal to
  `std::mt19937` and NumPy `RandomState`. The k-means discretizer, the DPT
  eigensolver start and the Monocle 3 random streams use it.

### Packaging and installation

- Package metadata follows PEP 639: License-Expression
  `LicenseRef-TENEX-NonCommercial` with two License-File entries (`LICENSE`,
  `THIRD_PARTY_NOTICES`). The License classifier is removed.
  `CITATION.cff` gives the license through `license-url`.
- Source builds need `setuptools>=77` and `pip install . --no-build-isolation`
  with PyTorch installed first.
- Linux wheels do not bundle the OpenMP runtime. They link the system
  `libgomp.so.1` of the GCC runtime, which must be installed.
- CPU installs pin PyTorch before `pip install tnx`:
  - `torch==2.12.1` from the PyTorch CPU index on Linux x86_64 and Windows
    x86_64
  - `torch==2.12.1` from PyPI on macOS arm64
  - `torch==2.2.2` with `numpy<2` on macOS x86_64
  - CPU wheels require that PyTorch line (`torch>=2.12,<2.13`, or
    `torch>=2.2,<2.3` on macOS x86_64)
- CUDA wheels are built for two CUDA lines on Linux x86_64 and Windows x86_64,
  each for Python 3.10-3.13:
  - `cu132`: PyTorch 2.15.0 (Python 3.11-3.13) and PyTorch 2.12.1 (Python 3.10)
  - `cu128`: PyTorch 2.11.0
  - TENEX needs PyTorch 2.11 or later. The Windows CUDA wheels move from
    PyTorch 2.8.0 (0.1.0) to these lines.
- The universal `py3-none-any` wheel of 0.1.0 is discontinued. Its role, an
  install without a GPU, is taken by the native CPU wheels on PyPI. A platform
  without a CPU wheel builds the source distribution.
- The native sources build with MSVC on Windows:
  - a portable 128-bit integer type replaces `__int128` under MSVC
    (`cl` and `clang-cl`)
  - the CUDA extensions are compiled with `USE_CUDA` (the macro of the CUDA
    build of PyTorch), `NOMINMAX` and `WIN32_LEAN_AND_MEAN`, and the GCC
    options of the extensions are given to `cl` as their MSVC equivalents
  - MSVC intrinsics replace GCC built-ins
  - POSIX-only includes and calls are guarded or replaced on Windows
  - the Annoy on-disk index is not supported on Windows (TENEX builds its
    Annoy indexes in memory)
- CUDA wheels carry the version label `+pt<PyTorch line><CUDA line>` (for
  example `0.2.0+pt212cu132`). `TENEX_VERSION` sets it for a local build.
- CUDA wheels include compute capabilities 7.5, 8.0, 8.6, 8.9, 9.0, 10.0 and
  12.0 (`cu128` also 7.0). They contain cubins only, without PTX.
- The installed package reads no `TENEX_*` environment variable. At run time
  it reads only `PYTORCH_CUDA_ALLOC_CONF`, `CUBLAS_WORKSPACE_CONFIG`,
  `CUDA_MODULE_LOADING` and `XDG_CACHE_HOME`.
- The source distribution includes every file under
  `tenex/csrc/third_party/`, `INSTALL.md`, `CITATION.cff`, `CHANGELOG.md`,
  `mkdocs.yml` and `docs/`.
- `data/SHA256SUMS` lists the distributed data files and
  `data/SHA256SUMS.external` the benchmark inputs that are not distributed.
  `benchmarks/prepare_inputs.py` checks both.

### Licensing

- `LICENSE` section 4 excludes third-party components. The TENEX license does
  not apply to the code listed in `THIRD_PARTY_NOTICES` (the files under
  `tenex/csrc/third_party/` and the identified ported or derived portions),
  which keeps its own license.
- `CONTRIBUTING.md` sets the license of contributions. Contributors grant
  the copyright holder named in `LICENSE` (Daewon Lee) a perpetual,
  non-exclusive, royalty-free license to use and relicense the contribution,
  including under commercial licenses, and keep its copyright.
- `THIRD_PARTY_NOTICES` lists Eigen 3.4.0 and Spectra 0.9.0 (headers used by
  the spectral start of the Monocle 3 UMAP step, MPL-2.0 with some permissive
  notices) and the PCG random number generator.
- `THIRD_PARTY_NOTICES` lists the BSD-3-Clause notices of MATE (the
  discretizers) and FastTENET (the data loading, the cell alignment and the
  source indices), whose code TENEX follows.
- Methods whose behavior TENEX reproduces without including their code
  (Slingshot, statsmodels) are cited in `docs/references.md`.

## 0.1.0 (2026-07-13)

First public release.

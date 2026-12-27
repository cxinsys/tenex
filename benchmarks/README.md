# TENEX benchmarks

Measure TE computation on aligned input with the scripts and datasets below.
The estimator timings exclude cell ordering and network selection.
The Apple pipeline and route benchmarks include network selection.

## Install

Use the [installation instructions](../INSTALL.md) for the chosen
PyTorch and CUDA versions. Build from this checkout if a matching wheel is
unavailable. Verify the version before benchmarking.

```bash
python -c "import tenex as tnx; print(tnx.__version__)"
```

## CPU and Apple Metal

For public estimator calls on a Mac with Metal and Core ML, see the
[device comparisons and recommendations](../docs/apple-benchmarks.md).
Run the synthetic suite with the full Apple wheel from outside the checkout.

```bash
python /path/to/tenex/benchmarks/benchmark_apple_devices.py --output synthetic.csv
```

To compare locally prepared panels, add `--prepared /path/to/prepared` and choose
a separate output file. Each of the `zebrafish` and `cengen` subdirectories
must contain `<name>_expression.npy` (variables by observations) and
`pseudotime.txt` (one value per observation). This option sorts observations
by pseudotime and samples variables without replacement. It records each
panel's SHA-256 digest for comparison across runs. Use the verified-input
benchmarks below for comparisons with the published atlas results.

### Verified input benchmarks

Install the local Apple Silicon wheel as described in [INSTALL.md](../INSTALL.md).
Run the following from the repository root with the installed wheel.

```bash
python benchmarks/benchmark_metal.py --dataset mesc --archive /path/to/real.tar.gz --repeats 5
python benchmarks/benchmark_metal.py --dataset skin --archive /path/to/real.tar.gz --repeats 5
python benchmarks/benchmark_metal.py --dataset zebrafish --data-root /path/to/real
```

The archive option reads the mESC or Skin inputs from the TENEX Zenodo
layout. The other datasets require the separately prepared matrices.
Input digests must match the repository manifests. Loading and ordering
are outside the timer. Each trial uses the selected public estimator
on both devices, alternating order. Trial zero warms up both paths. The
median covers estimation through return of the host score matrix. Each histogram run
compares all bins exactly and scores at rtol 1e-5 and atol 8e-7. No bins
are coarsened automatically. Use `--threads` to vary CPU parallelism.
An optional `--bin-max-fix` applies the same explicit FSBW-L limit to both
devices and is recorded in the JSON lines.

The default `--mode fast` uses float32 Metal reductions. With `--mode exact`
or `--mode gaussian` the harness requires bitwise equality for all output
matrices. Add `--check-network` to compare the last trial's FDR networks
outside the timer. Gaussian runs here use analytic p-values with all genes
as sources.

To time a complete workflow including network selection, use the same
[verified inputs](../data/README.md) with one of these scripts.

```bash
python benchmarks/benchmark_apple_pipeline.py --data-root /path/to/real --mode exact
python benchmarks/benchmark_apple_routes.py --data-root /path/to/real --mode histogram
python benchmarks/benchmark_apple_routes.py --data-root /path/to/real --mode gaussian
```

The pipeline benchmark selects and validates an execution plan for repeated
runs. The route benchmark measures each implementation separately, rotates
the order between trials and excludes the warm-up. Use `--mode binary --coreml`
with either script for the optional Core ML comparison. Binary detection
changes the input states, so compare times only within the same mode.

For the native and PyTorch implementations of `device="mps"`, run
`python benchmarks/metal_hte.py` with the [native Metal build](../docs/installation.md#apple-silicon-from-source).
This test uses synthetic data and checks bins and scores before timing.

## What is measured

The paper measurements use the native C++/CUDA path. The timed interval begins
with the transfer of the aligned, pseudotime-ordered matrix to the native
backend and ends when the completed `n x n` transfer-entropy matrix is returned.
Binning, dense remapping, optional coarsening, pair planning, TE computation,
and result assembly use TENEX CUDA kernels and native buffers. No scikit-learn,
PyTorch tensor, or CuPy array is used inside the measured computation. Loading
the files and ordering the cells happen before the timer starts.

- One or more **warm-up** runs come first. Their times are recorded but not used
  for the median. The CUDA kernels are compiled ahead of time, so the warm-up
  run absorbs only the creation of the CUDA context and the first allocations.
- Several **benchmark repetitions** follow, and the **median** is reported.
- The GPUs are synchronized before and after each run, so the time covers all
  asynchronous kernel work.

The native JSON record saves every benchmark repetition and warm-up execution,
native phase times, the shared-memory and global-memory pair counts, selected
GPU devices, input-file SHA-256 hashes, and the software and hardware
environment.

## Reproduce the paper timing grid

Arrange the processed inputs under one data root using the exact layout in
[`data/README.md`](../data/README.md). Then run the native CUDA wrapper from the
repository root:

```bash
RUN_FASTTENET=1 bash benchmarks/run_paper_benchmarks.sh \
    /path/to/data benchmark-results 4 5
```

The third argument is the largest GPU count and the final argument is the
number of TENEX benchmark repetitions. The paper used one warm-up followed by
five benchmark repetitions. `RUN_FASTTENET=1` also runs the one-GPU FastTENET
baseline with three repetitions and no warm-up for every dataset. Omit it
to run only the TENEX grid. To reproduce the paper's FastTENET settings
for mESC and skin, use the [per-dataset command](#compare-against-fasttenet)
below. The largest GPU count was eight on Systems 1 and 2 and four on
Systems 3 to 5.

Every cell in the grid is an independent invocation of this form:

```bash
python benchmarks/run_benchmark.py \
    --dataset cengen \
    --data-root /path/to/data \
    --accelerator cuda \
    --n-gpus 4 \
    --native \
    --tau 1 \
    --coarsening auto \
    --warmup 1 \
    --repeats 5 \
    --hash-inputs \
    --json-out benchmark-results/cengen_4gpu.json
```

Replace `cengen` with `mesc`, `skin`, or `zebrafish`, and replace `4` with the
GPU count being measured. A physical GPU must belong to only one benchmark at
a time. Independent configurations can run concurrently on disjoint GPU sets.
The repetitions of one configuration remain sequential on a fixed device set.
For example, two 2-GPU configurations can be launched concurrently as follows
on a four-GPU host.

```bash
CUDA_VISIBLE_DEVICES=0,1 python benchmarks/run_benchmark.py \
    --dataset zebrafish --data-root /path/to/data --n-gpus 2 --native \
    --warmup 1 --repeats 5 --json-out benchmark-results/zebrafish_2gpu.json &
CUDA_VISIBLE_DEVICES=2,3 python benchmarks/run_benchmark.py \
    --dataset cengen --data-root /path/to/data --n-gpus 2 --native \
    --warmup 1 --repeats 5 --json-out benchmark-results/cengen_2gpu.json &
wait
```

Concurrent runs share the host and its I/O paths, so a sequential run remains
preferable when host bandwidth or memory capacity may be limiting. The
`run_paper_benchmarks.sh` wrapper uses the conservative sequential schedule.

The JSON output contains every warm-up execution and benchmark repetition, the number and identity
of the GPUs, the native phase timings, bin limits, and pair routing. The wrapper
itself records the exact commands and input-path mapping used for all four
datasets.

## Established orchestration and FastTENET validation

```bash
# A registered dataset
python benchmarks/run_benchmark.py --dataset mesc

# A registered dataset stored outside the repository
python benchmarks/run_benchmark.py --dataset cengen --data-root /path/to/data

# Your own files
python benchmarks/run_benchmark.py \
    --expression expr.csv --pseudotime pseudotime.txt --branch branch.txt

# Multi-GPU, more repeats, with the phase breakdown
python benchmarks/run_benchmark.py --dataset cengen --n-gpus 2 --repeats 3 --profile

# Save all runs and the environment as JSON
python benchmarks/run_benchmark.py --dataset cengen --n-gpus 4 --warmup 1 --repeats 5 \
    --label cengen --json-out cengen_4gpu.json
```

### Compare against FastTENET

To reproduce the speedup and the numerical-agreement (Pearson correlation)
numbers, install [FastTENET](https://github.com/cxinsys/fasttenet) and add
`--compare-fasttenet`:

```bash
pip install fasttenet
python benchmarks/run_benchmark.py \
    --dataset skin \
    --data-root /path/to/data \
    --n-gpus 1 \
    --warmup 1 \
    --repeats 5 \
    --compare-fasttenet \
    --fasttenet-batch-size 2048 \
    --fasttenet-warmup 1 \
    --fasttenet-repeats 5 \
    --json-out benchmark-results/skin_fasttenet.json
```

The comparison runs both engines on the same aligned data and prints the speedup
and the Pearson correlation between the two TE matrices. For mESC and skin, the
paper used one warm-up and five timed runs for each engine. For zebrafish
and CeNGEN, keep the TENEX settings and use `--fasttenet-warmup 0` and
`--fasttenet-repeats 3`. The exact FastTENET batch sizes are 2,048 for mESC
and skin, 32,768 for zebrafish, and 4,096 for CeNGEN. They were selected per
dataset for the paper and are never changed silently. A failed FastTENET
invocation returns a nonzero status instead of silently omitting the comparison.

### Device-independent settings

The paper also tests two ways to remove device-dependent automatic coarsening.

```bash
# Exact FSBW-L bins with the native CUDA discretizer and global-memory fallback
python benchmarks/run_benchmark.py --dataset cengen --data-root /path/to/data \
    --native --coarsening off --json-out cengen_exact.json

# A maximum of 24 bins on every GPU, also in the native CUDA backend
python benchmarks/run_benchmark.py --dataset cengen --data-root /path/to/data \
    --native --bin-max-fix 24 --json-out cengen_24bins.json
```

## Files

| File | Purpose |
|------|---------|
| `run_benchmark.py` | native CUDA paper timing and established-path validation harness |
| `datasets.py` | exact filename registry resolved by `--data-root` |
| `run_paper_benchmarks.sh` | native CUDA timing grid with an optional three-run FastTENET comparison |
| `monitor_native_resources.py` | sampled GPU utilization, GPU memory, and process RSS for the native path |

## Notes

- The biological observations are public, but TENEX did not create the
  processed skin, zebrafish, or CeNGEN benchmark inputs and does not
  redistribute them. [`data/README.md`](../data/README.md) distinguishes the
  direct processed-input source from the underlying GEO study and lists the
  exact filenames and verified preparation of every dataset.
- TENEX selects the native kernel automatically from the observed bin counts
  and the device.
- For datasets whose `b_max` exceeds the shared-memory capacity of the device,
  TENEX coarsens bins, so the bins can differ between GPU models. Pass
  `bin_max_fix=24` (or another maximum) to the native call to apply an
  identical bin-count limit on every device, or use `coarsening=False` to keep
  all bins and route histograms that exceed shared memory through the native
  global-memory fallback. These configurations do not invoke a NumPy,
  scikit-learn, PyTorch, or CuPy computational backend.
- Timings are sensitive to other work on the machine. Check that no unrelated
  process uses the assigned GPUs. If independent benchmarks run concurrently,
  give each one a disjoint physical GPU set and retain that set for all of its
  repetitions.

### Large Apple Silicon detection benchmarks

The [TENEX Zenodo archive](https://doi.org/10.5281/zenodo.24998842)
contains the trajectory metadata. The expression matrices are distributed
separately. For a detection-only run, obtain the original H5AD files linked
by the Open Problems v1 loaders for
[zebrafish](https://github.com/openproblems-bio/openproblems/blob/v0.8.0/openproblems/data/zebrafish.py)
and [CeNGEN](https://github.com/openproblems-bio/openproblems/blob/v0.8.0/openproblems/data/cengen.py).
Install h5py and SciPy in the environment containing the Apple wheel.

```bash
python benchmarks/benchmark_apple_atlas.py zebrafish /path/to/zebrafish.h5ad --genes 384
python benchmarks/benchmark_apple_atlas.py cengen /path/to/cengen.h5ad --genes 384
```

Omit `--genes` to score all directed non-self pairs. Pass `--data-root`
pointing to the extracted `real/` directory to use the Zenodo cell metadata.
The script validates the raw file digest, gene IDs, cell selection and
pseudotime. It follows the Open Problems count filters and sorts the
float32 pseudotimes stably. A positive count stays positive under library
size normalization and log1p, so detection needs only the count support.
This check does not establish equality of the normalized floating-point
values used for other estimators.

Timing starts after alignment, CPU sampling and a small warm-up. The
reported time covers a public HistogramTE call with binary detection and
lag one. The script checks 1,024 random draws excluding self pairs against
the CPU kernel, and checks the diagonal, signs and finiteness of all scores.
The full CeNGEN score matrix alone requires about 1.88 GiB. Input buffers,
host conversion and working storage require additional unified memory.

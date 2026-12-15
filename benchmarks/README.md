# TENEX benchmarks

Measure TE computation on aligned input with the scripts and datasets below.
The timing excludes cell ordering and network selection.

## Install

Use the [0.2.0 installation instructions](../INSTALL.md) for the chosen
PyTorch and CUDA versions. Build from this checkout if a matching wheel is
unavailable. Verify the version before benchmarking.

```bash
python -c "import tenex as tnx; print(tnx.__version__)"
```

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
baseline without a warm-up and with three repetitions; omit it to run only the
TENEX grid. The largest GPU count was eight on Systems 1 and 2 and four on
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
    --fasttenet-warmup 0 \
    --fasttenet-repeats 3 \
    --json-out benchmark-results/skin_fasttenet.json
```

The comparison runs both engines on the same aligned data and prints the speedup
and the Pearson correlation between the two TE matrices. The settings above
match the paper: five timed TENEX runs after one warm-up and three FastTENET
runs without a warm-up. The exact FastTENET batch sizes are 2,048 for mESC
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
| `run_paper_benchmarks.sh` | exact native CUDA timing-grid wrapper used by the paper |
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

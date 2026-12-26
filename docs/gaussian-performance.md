# Gaussian computation and memory

Start with [Gaussian TE](gaussian.md) using the default precision.
If a run approaches available host RAM or GPU memory, check the input,
requested outputs, and number of candidate sources before changing
numerical precision. For platform-specific memory limits see
[troubleshooting](troubleshooting.md#cuda-and-memory).

For the code examples, import `tenex as tnx` and use an ordered expression
matrix `data` with variables in rows. CUDA calls require the matching
[GPU wheel](installation.md#pre-built-wheels).

## Host memory planning

On the CPU the TE, partial correlation and p-value of each pair use their own
logarithm, exponential and complementary error function, built from float64
additions, multiplications and divisions in a fixed order (within one unit in
the last place of the exact values). The CPU results are therefore the same
bits on every host, whatever its C library or instruction set (see
[Reproducibility across devices](compute.md#reproducibility-across-devices)).

On the CPU a call plans its host memory before any work. The plan counts the
float64 copies of the input, the native work space of a block of targets, the
float64 outputs, the requested outputs, and the least blocks of the later steps.
The later steps are the exact test of pairs with `|r| = 1`, the analytic
p-values and the heavy-tail rule. Each of them sizes its blocks to the memory
available when it runs, so on a host with more room its blocks, and the peak of
the call, grow beyond the plan while they stay within the memory that was
available. The plan is the least requirement of the call. When the host cannot
hold a block of 256 targets, the call takes the largest block that it holds.
When it cannot hold a block of one target, the call raises `ValueError` before
any work. The block changes no value.

On a GPU a call plans its host memory before any work as well. The plan counts
the copy of an input that is not float32 or float64 in C order, the copies of
the conditions, the host outputs (when they do not stay on the device) and the
least parts of the steps. These are two page-locked staging pieces of one row
on each GPU and one page-locked result piece for the writes to host outputs,
the host copy of one row of the exact test of pairs with `|r| = 1`, the
smallest blocks of the analytic p-values, and the heavy-tail rule with its bound
over 1024 x 1024 cells of factors (up to 160 MB). The plan also counts the
kernels that cuBLAS may load after the checks for the shapes of the products of
the call, from the measured bounds of each GEMM path and level (see below).
When the host cannot hold the plan, the call raises `ValueError` before any
work. While the call runs, those kernels and the outputs that the writes have
not reached yet count as taken when the staging and result pieces are sized
(each piece a power of two bytes, the size that the page-locked allocator of
PyTorch takes). The pieces that a call keeps for the next calls go back to the
system before the later steps when those steps need the memory.

### Initialization costs

The first call of a route in a process keeps host memory for the rest of the
process. On the CPU these are the modules it imports and the extensions it
loads. On a GPU they are mostly the kernels of PyTorch, cuBLAS and the TENEX
extensions, which the CUDA driver loads at their first launch. So before its
first memory check, a call runs its route once on a small input of its own: 8
variables of independent values at the sample count and segment starts of the
call, centered within each segment, with the device, the input type, the
outputs and the options that choose the kernels. Every GEMM path resolves this
input at its level, whatever the segments and their standardization. The exact
test of pairs with `|r| = 1` then runs on a second small input with a constant
variable and a copy of another variable at the lag of the call, so that the
filter finds a degenerate pair and decides it. On a GPU the steps of that
filter are kernels of the TENEX extension with exact integer arithmetic (the
residues, the projections, the null spaces and the determinants of the pairs),
so cuBLAS picks no kernel for them. Every check reads the available memory
with that runtime already in place. Nothing of the small inputs reaches the
caller: their notes are not issued. A small input that fails leaves its route
uninitialized (a later call runs it again), and the plans of the call then
count the bound of that runtime as taken.

Before the runtime of a route is loaded, on a GPU or on the CPU, a call checks
the available host memory against an upper bound of that runtime and raises
`ValueError` when the host cannot hold it. The bounds are measured readings
in the state of a first call: an empty kernel cache of the CUDA driver (the
kernels that the libraries hold as PTX are compiled at their first launch)
and, for the probes of the GEMM paths, no probe file in the cache folder of
TENEX. Each part is the largest reading over many option sets (outputs,
conditions, lags, segments, input layouts and types, every GEMM path at every
level, three processes or more each) plus the largest range of the readings
of one set between processes on that build and GPU. The parts are the first
route of a process, the probes of the GEMM paths (counted when the process
holds no probes of the device and no fresh probe file of it exists, as after
an installation or an upgrade, on a new GPU model or driver, or with a cache
folder that cannot be written), a route on a further GPU and a later route,
with terms for the samples and conditions of the small inputs (larger ones
when the exact filter of the small inputs adds the group of the pooled
samples of short segments), and the kernels of the shapes of each GEMM path
family. The small inputs of a route
check no plan of their own, since its bound counts them. They were measured
for the builds pt215cu132, pt212cu132 and pt211cu128 (the wheels of the
release workflow) on an RTX PRO 6000 Blackwell Max-Q (compute capability
12.0), a GeForce RTX 4090 (8.9) and a GeForce RTX 2080 Ti (7.5). There the
first GPU route of a process read 0.52 to 1.68 GB of host memory with the
probe file present and up to 2.01 GB without it (the most on the RTX PRO
6000, whose kernel cache varies by up to about 140 MB between processes of
the same options), a later route up to 0.45 GB, the kernels of the shapes of
a call up to 80 MB, and the first CPU route up to 63 MB. A build
or a GPU architecture without a reading takes the largest value of each part
over these readings. The exact test of a call copies the rows of its blocks
into memory of their own, which goes back to the system after each block.

With several standardized segments the exact test runs before the scores. A
pair that its certificates do not decide waits for the bordering of minors,
whose host memory the call checks from a bound of its size beside what the
call holds after its scores, before any work. The Gaussian surrogate test
runs the exact test of its surrogate pairs before its scores as well. It
checks the host memory of that test (the host series of the targets of one
surrogate, the test of one pair and, with the pooled group, the scales of the
series of a unit) beside the host arrays of its passes, and then the bound of
the minors of the pairs that need them, so that it refuses before any score.

## GEMM path and precision

On a GPU the products of the sources and the targets dominate the time of
all-pairs problems. They run on int8 tensor cores by default (`gemm_path="int8"`,
on every GPU of the Turing generation or newer after a short accuracy probe on
first use): the values are rounded to integers, the products are computed modulo
small primes with exact integer sums, and the exact integer result is rebuilt by
the Chinese remainder theorem. The sums are exact, so the int8 path gives the
same bits on every GPU model, GPU count and memory bound.

`gemm_path="auto"` (the default) takes this path at every precision level wherever
int8 tensor cores pass the probe. Without them, as on Volta, it takes `"fp64"`,
and `"fp32"` or `"fp16"` below the float64 level. The rule reads only the
precision level and the GPU model (its architecture and the accuracy probe). It
never reads a measured rate or the load, so the same input takes the same path
and gives the same bits in every process and under any load. cuBLAS float64
(`"fp64"`), the FP64 emulation of cuBLAS 13 (`"fp64_emulated"`), the int8 slices
(`"int8_slices"`), `"fp32"` and `"fp16"` run only on request. Their last bits can
differ between GPU models. Measured rates (cached under `$XDG_CACHE_HOME/tenex`, by default `~/.cache/tenex`) choose only the GPU count and the split of a call, which change
no bit. `result.path_choice` shows the path, the reason and the arguments that
give the same bits again (`"pinned"`).

The rule follows the GEMM rates measured on an RTX 2080 Ti, an RTX 4090 and an
RTX PRO 6000 without other processes. The int8 path of each level was the
fastest path of the level, or within 10% of it, for blocks of 512 sources on
all three GPUs. Its rates were 1.2 to 4.7 times those of the int8 slices and of
cuBLAS at float64 and float32. FP16 was within 10% at float16. Only blocks of 32
sources on the RTX PRO 6000 ran faster on the slices (1.2 times at float64 and
1.7 times at float32), where the products take a small share of a call.

`gemm_precision` sets the accuracy of these products; every other moment stays
in float64, and `"auto"` never lowers the level. Maximum difference of the
partial correlation from a float64 GEMM on the CeNGEN matrix (300 sources, all
targets) and time of all pairs (22,469 genes, 100,955 cells) on RTX PRO 6000
GPUs with the default `gemm_path="auto"`:

| `gemm_precision` | Dense path | Max difference | All pairs, 1 GPU | All pairs, 3 GPUs |
|---|---|---|---|---|
| `"float64"` | int8, 16 moduli | 1.8e-13 (the rounding of the float64 GEMM itself) | 4.7 s | 2.8 s |
| `"float32"` | int8, 8 moduli | 2.7e-6 | 3.8 s | 2.5 s |
| `"float16"` | int8, 7 moduli | 4.4e-5 | not measured | not measured |

At `"float16"` the int8 path takes 7 moduli, the fewest that meet the limit of the
level (1e-4) on CeNGEN. 6 moduli reach 7.0e-4 there, and FP16 tensor cores
(`gemm_path="fp16"`, on request) 1.6e-4.

At `"float64"` and `"float32"`, 18,386 of the 22,469 sources of CeNGEN take the
sparse path (see [Sparse data](#sparse-data)); without it the same calls take
9.6 s and 5.5 s on one GPU.

```python
scores = tnx.GaussianTE()(data, device="cuda")                               # float64, int8
scores = tnx.GaussianTE(gemm_precision="float32")(data, device="cuda")       # faster products
scores = tnx.GaussianTE(gemm_path="fp64")(data, device="cuda")               # cuBLAS float64
```

Below `"float64"`, a call of at least 1e13 source rows x variables x samples
first checks its path on a fixed sample of its own data against the float64 int8
path and raises an error when the partial correlation differs by more than the
limit of the level. Whether the check runs, and its result, depend only on the
data and the arguments.

`gemm_precision` also takes the NumPy names `"half"`, `"single"` and `"double"`
and the float types of NumPy and PyTorch, which are resolved once at the call to
the level name:

| Level | Accepted values |
|---|---|
| `"float64"` | `"double"`, `np.float64`, `np.dtype("float64")`, `torch.float64`, `torch.double`, `float` |
| `"float32"` | `"single"`, `np.float32`, `np.dtype("float32")`, `torch.float32`, `torch.float` |
| `"float16"` | `"half"`, `np.float16`, `np.dtype("float16")`, `torch.float16`, `torch.half` |

Strings are case-insensitive and stripped of surrounding spaces. The string
`"float"` raises a `ValueError` because it is ambiguous (`torch.float` is
float32 and the NumPy `float` is float64). bfloat16 and other types raise one
too. `result.kernel` and `result.path_choice["precision"]` hold the level name.
The two arguments are different. `gemm_precision="float64"` sets the accuracy
level, whereas `gemm_path="fp64"` selects the cuBLAS float64 path.

`gemm_path="int8_slices"` keeps the 7-bit slices of earlier builds for
reproducing their results.

## Sparse data

Snapshot single-cell data are mostly zeros. With `gemm_path="auto"`, a source
whose products touch few nonzero entries is summed over its nonzero samples
only, from compressed (CSR) copies of the data on the GPU. The compressed copy
is built once on the host by several threads and copied to every GPU, which
makes its second copy itself. Zeros still count as
samples, so the estimator is the same as on the dense path; the two differ only
in float64 rounding (at most 5.5e-15 in partial correlation with one segment and
5e-14 with several standardized segments in our tests). Each
output value is one chain of fused multiply-adds over the samples in a fixed
order, so the sparse path gives the same bits on every GPU model and GPU count.

A source takes the sparse path when the entries its products touch are at most
0.001 of the dense work at `"float64"` and `"float32"` and 0.0005 at
`"float16"`, whose dense products are faster. The rule reads only the data and `gemm_precision`, never the GPU
count or memory, so every machine takes the same paths. The rows that stay
dense get their own GPU count and split. The sparse path covers own lags
(`history`, `history_step`), source lags, conditions and segments, every shape
of the dense path. With several standardized segments, each value is divided by the
standard deviation of its segment (zeros stay zeros), and the segment means
enter through sums over the segments where a variable has nonzero values. Their
cost counts in the rule, so data with many short segments stay dense. Data
whose CSR copies would exceed 4 GiB stay dense. CSR copies above half of the
memory bound of the GPU go to the GPU piece by piece (blocks of targets and
groups of sources), which takes more time and gives the same bits. The sources that took the
sparse path appear in `result.kernel` (for example `/sparse-18386of22469`) and
in `result.path_choice["sparse"]`, whose `"mask"` marks them among the sources. The rows of the other sources and of the
targets are then made on the GPU from the compressed copy that the sparse path
keeps there, instead of being copied from the host input once for each block.
They have the same values. Data with NaN, infinite or -0.0 values and several
standardized segments copy them from the host. The rule applies with any
`gemm_path`. `sparse=False` turns the sparse path off, and the dense results
then differ in their last bits. `sparse=True` sums every source over its
nonzero samples.

## Approximations and pinned settings

Every element of a Gaussian call that rounds values or that changes the last bits
by an automatic choice is controlled by a parameter of `GaussianTE`. The automatic choices
follow fixed rules of the data, the arguments and the GPU model, never of the
load or of a measured time.

| Element | Argument | Default (`"auto"` rule) | Same bits on every GPU |
|---|---|---|---|
| Accuracy level of the products | `gemm_precision` | `"float64"` | yes |
| GEMM path | `gemm_path` | `"int8"` where int8 tensor cores exist | `"int8"`, `"int8_slices"` |
| Integer rounding and moduli of the int8 path | `gemm_precision` | 16, 8 and 7 moduli at float64, float32 and float16 | yes |
| Sparse route (sums over nonzero samples) | `sparse` | `"auto"`, a rule of the data sparsity and the level | yes |
| Target tile | `target_tile` | from the number of variables | changes bits on the float paths only |
| Standardization within segments | `segment_standardize` | `True` | yes |

GPU count, split, memory bound, blocks, steps and the tiles of the integer
products change no bit. `result.path_choice["pinned"]` holds the arguments that
reproduce the bits of a call on the same input. The pinned exact configuration
gives the same bits on every GPU model, GPU count and host:

```python
# the default: the rules above (the int8 path, the sparse route by the data)
scores = tnx.GaussianTE()(data, device="cuda")
# the same configuration, pinned (as scores.path_choice["pinned"] shows it)
scores = tnx.GaussianTE(gemm_precision="float64", gemm_path="int8", sparse="auto")(data, device="cuda")
# exact without the sparse route: every source on the int8 path
scores = tnx.GaussianTE(gemm_precision="float64", gemm_path="int8", sparse=False)(data, device="cuda")
# GPU-model-dependent last bits, on request only
scores = tnx.GaussianTE(gemm_path="fp64", target_tile=256)(data, device="cuda")
```

## Memory and GPUs

The work is split automatically into sample chunks and target and source tiles
based on available device memory, so memory usage on each GPU stays bounded and
the result does not depend on GPU memory or GPU count:

```python
scores = tnx.GaussianTE()(data, device=[0, 1, 2])
```

A call takes a block of sources and, as a rule, every target. Within each chunk the
targets go to the GPU in steps of at most 2,048 targets (whole target tiles). The
sources of the chunk are copied and converted once, and the targets step by step.
So the chunk buffers grow with a step and not with all targets. A smaller bound
splits the sources into more blocks of equal size, each of which passes over
every target once per chunk, or takes smaller steps. The step changes no value.
For CeNGEN (22,469 genes, 100,955 cells, 4,083 sources on the dense path) an
RTX 2080 Ti runs 2 calls instead of 30, an RTX 4090 1 call instead of 8, and an
RTX PRO 6000 uses 13 GB instead of 66 GB for its call.

The int8 GEMM paths (`"crt"` and `"ozaki"`) make their exact integer products
for every source of a block at once when they fit the memory bound, and for
1,024 sources at a time when the bound requires it. The tiled workspace grows
with the targets of a block and not with its pairs: with history 1 and 4,096
genes, a block needs 40 bytes per pair on the CRT path instead of 114, and 54 on
the Ozaki path instead of 79 (RTX 2080 Ti). The memory model of the blocks
counts these tiles and the outputs that a call builds, so a memory bound fits
larger blocks with the same values.

On a GPU `GaussianTE` keeps the TE (float32), the partial correlation and the
p-value (float64) on the first GPU of the call when they take at most a quarter
of its memory bound. `scores.matrix`, `scores.partial_correlation` and
`scores.p_values` are then CUDA `torch.Tensor`s (use `.to_numpy()` or
`.matrix_numpy()` to copy them to the host). The blocks of
the other GPUs reach it through page-locked host memory.

On the host, the result arrays dominate the memory of all-pairs problems.
Each GPU copies a large result block to page-locked pieces and goes on, while
eight host threads of the process write the pieces into the result arrays
(writing new arrays costs page faults, which several threads share); a block of
at most 4 MB is written directly. `outputs=("te",)` returns the TE matrix only and skips the partial correlation
and the p-value (for CeNGEN, 22,469 genes, the peak drops from about 22 GB to
about 14 GB). The GPUs then compute and keep only the TE, in float32 (4 bytes
per pair instead of 24 for three float64 outputs), with the same values:

```python
scores = tnx.GaussianTE(outputs=("te",))(data, device="cuda")
```

With `gemm_path="auto"`, the GEMM path is chosen from the rates measured on one
GPU, so the same call takes the same path and gives the same bits on one or
several GPUs. The calibration then chooses only the GPU count and the split:
target and source blocks for many sources, sample chunks for few sources and
many samples. Samples-first input prefers the sample split, since a block
split copies the whole input to each GPU. A call predicted to take less than
10 ms stays on one GPU. `target_tile` sets the targets of a target tile (a multiple of 64); a
non-default tile can change the last bits on the `"fp64"` and
`"fp64_emulated"` paths only.

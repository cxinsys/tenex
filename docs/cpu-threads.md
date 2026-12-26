# Control CPU threads

On Apple Silicon the default budget includes performance and efficiency
cores. If you want to keep working on the Mac during a long run, choose a
smaller count before starting the computation.

## Choose a budget

```python
import tenex as tx

tx.set_cpu_threads(4)
```

The call returns the configured thread count.

| Setting | How TENEX chooses the budget | Example on an 8 performance + 2 efficiency core Mac |
| --- | --- | --- |
| `tx.set_cpu_threads(4)` | Request four compute threads | 4 |
| `tx.set_cpu_threads("all")` or `tx.set_cpu_threads()` | Use all available logical CPUs | 10 |
| `tx.set_cpu_threads("auto")` | Read the performance-core count when called | 8 |

`"auto"` sizes the pool once. macOS decides which cores execute the threads.
The setting neither pins workers to performance cores nor tracks changing
system load. If the performance-core count is unavailable, automatic sizing
reserves one logical CPU, with a minimum of one worker.

## Startup and scope

1. Set `OMP_NUM_THREADS` before Python starts to request a specific count,
   for example `OMP_NUM_THREADS=4 python analysis.py`.
2. At import, TENEX leaves the PyTorch setting alone if `OMP_NUM_THREADS`
   or `MKL_NUM_THREADS` is present. Otherwise, on Apple Silicon it expands
   a count equal to the performance-core count to all available CPUs.
   An earlier explicit setting equal to that default is indistinguishable
   from the default. Other existing counts are preserved.
3. After import, call `tx.set_cpu_threads(...)` or `torch.set_num_threads(...)`
   before running work. The last call sets the process-wide PyTorch intra-op
   count and affects other PyTorch code in that process.

The numeric argument must be a Python integer from 1 through the available
CPU count. On systems with CPU affinity support, TENEX uses the affinity
mask to count available CPUs. Invalid values raise `ValueError`.
On other platforms importing TENEX preserves the PyTorch default.

## Interpret CPU usage

The setting controls parallel computation. CPU usage can stay below 100%
when there are few targets, memory bandwidth is saturated or the CPU is
waiting for an accelerator. Helper threads can increase the total thread count.

If you run several Python processes, budget threads for each one. For
example, two independent jobs can each request four threads on a ten-core
Mac. Compare elapsed time for both jobs together.

`device="auto"` chooses an execution path for the estimator.
`tx.set_cpu_threads("auto")` chooses the host thread count.
Both settings can be used together.

"""The runtime of a route is initialized before its memory checks: the host memory that the first call of a process
keeps (imports, extensions, the kernels that the CUDA driver loads at their first launch) is taken before the checks
read the available memory, never after them, and the host plans of a call count what the call takes after them."""
import json
import sys
import warnings

import numpy as np
import pytest
import torch

import tenex as tnx
from tenex import gaussian_te

_KEPT_SCRIPT = r"""
import gc, json, sys
import numpy as np, torch, warnings
import tenex as tnx
from tenex import gaussian_te
from tenex.inference.surrogate_testing import _release_free_heap
warnings.simplefilter("ignore")

def anon():
    gc.collect()
    _release_free_heap()
    for line in open(_cg_path + "/memory.stat"):
        if line.startswith("anon "):
            return int(line.split()[1])

device, n, cells = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
at_check = []
# the last host check of the call before its work: the plan of the CPU route, or the placement of the outputs of a GPU
# call (both after the runtime of the route is initialized)
name = "cpu_host_plan" if device == "cpu" else "results_on_device"
real = getattr(gaussian_te, name)
def spy(*args, **kwargs):
    at_check.append(anon())
    return real(*args, **kwargs)
setattr(gaussian_te, name, spy)
rng = np.random.default_rng(0)
x = rng.normal(size=(n, cells)).astype(np.float32)
x[1] = 0.0                                          # a constant variable, two equal ones and an exact lagged
x[3] = x[2]                                         # copy (variable 4 one step after variable 2): degenerate pairs
x[4, 1:] = x[2, :-1]
names = np.array([f"g{i}" for i in range(n)])
kept = []
for call in range(2):
    at_check.clear()
    scores = tnx.GaussianTE(outputs=("te", "p_values"))(tnx.ExpressionData(x, variable_names=names), device=device)
    if device != "cpu":
        torch.cuda.synchronize()
    del scores
    kept.append(anon() - at_check[-1])
print(json.dumps({"kept": kept}))
"""


def _kept(device, n, cells):
    import child_hooks
    reason = child_hooks.cgroup_scope_reason()
    if reason:
        pytest.skip(reason)
    done = child_hooks.run_in_scope(_KEPT_SCRIPT, device, n, cells, timeout=900)
    assert done.returncode == 0, done.stderr[-3000:]
    return json.loads(done.stdout.strip().splitlines()[-1])["kept"]


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads the cgroup of a systemd scope")
def test_the_first_cpu_call_keeps_no_host_memory_after_its_plan():
    """The first GaussianTE call of a process on the CPU (data with degenerate pairs) keeps, after its outputs are gone,
    no more than 2 MiB of the anonymous memory of its cgroup beyond what it held at its host plan, as a second call
    does: its imports, the first use of its extensions and the exact test of the degenerate pairs come before the
    plan."""
    first, second = _kept("cpu", 1000, 100)
    assert first <= 2 << 20, (first, second)
    assert second <= 2 << 20, (first, second)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads the cgroup of a systemd scope")
def test_the_first_gpu_call_takes_its_runtime_before_its_host_checks():
    """The first GaussianTE call of a process on a GPU (data with degenerate pairs, so that the exact test and its
    writes run) takes the host memory of its runtime before its host checks: after them it keeps no more than the
    kernels that the libraries may pick for the shapes of its products (shape_kernel_bytes), as a second call does."""
    first, second = _kept("cuda", 1000, 200)
    bound = gaussian_te.shape_kernel_bytes([0])
    assert first <= bound, (first, second, bound)
    assert second <= bound, (first, second, bound)


_EXACT_FIRST_SCRIPT = r"""
import json, sys
import numpy as np
import tenex as tnx
from tenex import gaussian_te, gaussian_te_degenerate
device, n = sys.argv[1], int(sys.argv[2])
events = []
real_check = gaussian_te_degenerate.Checker.check
def check(self, source, target):
    rows = self.data.shape[1 if self.sample_major else 0]
    events.append("exact" if rows == 4 else "exact of the call")   # (4 variables: the small input of the filter)
    return real_check(self, source, target)
gaussian_te_degenerate.Checker.check = check
if device == "cpu":
    real_plan = gaussian_te.cpu_host_plan
    def plan(shape, *args, **kwargs):
        if n in tuple(shape):
            events.append("host check")
        return real_plan(shape, *args, **kwargs)
    gaussian_te.cpu_host_plan = plan
else:
    real_host = gaussian_te.check_gpu_host
    def host(plan, what):
        if f"({n:,} variables" in what:
            events.append("host check")
        return real_host(plan, what)
    gaussian_te.check_gpu_host = host
x = np.random.default_rng(8).normal(size=(n, 300)).astype(np.float32)
x[5, 1:] = x[2, :-1]                                # (an exact lagged copy: a pair that the exact test decides)
result = tnx.GaussianTE(outputs=("te",))(tnx.ExpressionData(x, variable_names=np.array([f"g{i}" for i in range(n)])),
                                         device=device)
print(json.dumps({"events": events, "te": float(np.asarray(result.matrix.cpu() if hasattr(result.matrix, "cpu")
                                                                     else result.matrix)[2, 5])}))
"""


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=[pytest.mark.cuda])])
def test_the_first_call_runs_the_exact_test_before_its_host_checks(device):
    """The first GaussianTE call of a process runs the exact test of the degenerate pairs (Checker.check) on the small
    input of the exact filter before its own host checks, so that what the exact test and its writes keep is taken
    before the checks read the available memory; the call then decides its own lagged copy (TE +inf)."""
    import child_hooks
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    done = child_hooks.run(_EXACT_FIRST_SCRIPT, device, 64, timeout=900)
    assert done.returncode == 0, done.stderr[-3000:]
    out = json.loads(done.stdout.strip().splitlines()[-1])
    assert "host check" in out["events"] and "exact of the call" in out["events"], out
    assert "exact" in out["events"][:out["events"].index("host check")], out
    assert out["te"] == float("inf"), out


# The documented pairs of gemm_path and gemm_precision (docs/api.md, docs/compute.md): every path at the levels that
# it meets (gaussian_te_paths.LEVEL_PATHS).
_GEMM_PAIRS = [("auto", "float64"), ("auto", "float32"), ("auto", "float16"),
               ("int8", "float64"), ("int8", "float32"), ("int8", "float16"),
               ("int8_slices", "float64"), ("int8_slices", "float32"), ("int8_slices", "float16"),
               ("fp64", "float64"), ("fp64", "float32"), ("fp64", "float16"),
               ("fp64_emulated", "float64"), ("fp64_emulated", "float32"), ("fp64_emulated", "float16"),
               ("fp32", "float32"), ("fp32", "float16"), ("fp16", "float16")]


def _bits(result):
    return tuple(None if v is None else np.ascontiguousarray(v.detach().cpu().numpy() if torch.is_tensor(v) else v)
                 .tobytes() for v in (result.matrix, result.p_values))


def _segment_centered(x, step):
    """x with the mean of every segment of ``step`` samples of every row subtracted (data without levels between
    segments, which every path holds with segment_standardize=False)."""
    x = x.copy()
    for a in range(0, x.shape[1], step):
        x[:, a:a + step] -= x[:, a:a + step].mean(axis=1, keepdims=True)
    return x


def _small_input_errors(monkeypatch):
    """The errors of the small inputs of the initialization (8 variables) during the block: a list."""
    errors = []
    real_compute = gaussian_te.compute

    def compute(data, *args, **kwargs):
        try:
            return real_compute(data, *args, **kwargs)
        except Exception as error:
            if np.shape(data)[0] == gaussian_te.INITIALIZATION_VARIABLES:
                errors.append(repr(error)[:300])
            raise
    monkeypatch.setattr(gaussian_te, "compute", compute)
    return errors


@pytest.mark.parametrize("segments", ["one", "short"])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=[pytest.mark.cuda])])
@pytest.mark.parametrize("path,level", _GEMM_PAIRS)
def test_every_gemm_path_runs_through_the_estimator_from_its_first_call(device, path, level, segments, monkeypatch):
    """GaussianTE with every documented gemm_path and gemm_precision runs from the first call of its route in the
    process, on one series and on segments of 6 samples without their standardization: the small inputs of the
    initialization run to their end on every path (no error), and the call has the bits and the warnings of the same
    call without the initialization."""
    if device == "cuda" and path == "fp64_emulated":
        from tenex import gaussian_te_paths
        if not gaussian_te_paths.ARCH_TABLE.get(tuple(torch.cuda.get_device_capability(0)), {}).get("emulation"):
            pytest.skip("no FP64 emulation of cuBLAS on this GPU")
    errors = _small_input_errors(monkeypatch)
    rng = np.random.default_rng(31)
    T = 397 if segments == "one" else 396            # (sample counts of no other test: new routes)
    x = rng.normal(size=(60, T)).astype(np.float32)
    options = dict(gemm_path=path, gemm_precision=level, outputs=("te", "p_values"))
    if segments == "short":
        x = _segment_centered(x, 6)
        options.update(segments=list(range(0, T, 6)), segment_standardize=False)
    names = np.array([f"g{i}" for i in range(60)])
    estimator = tnx.GaussianTE(**options)
    with warnings.catch_warnings(record=True) as first_notes:
        warnings.simplefilter("always")
        first = estimator(tnx.ExpressionData(x, variable_names=names), device=device)
    assert not errors, errors
    monkeypatch.setattr(gaussian_te, "initialize_route", lambda *args, **kwargs: 0)
    with warnings.catch_warnings(record=True) as plain_notes:
        warnings.simplefilter("always")
        plain = estimator(tnx.ExpressionData(x, variable_names=names), device=device)
    assert _bits(first) == _bits(plain)
    # (the advice for small inputs on a GPU comes once a process)
    from tenex._device import SmallDataCUDAWarning
    notes = [sorted(str(w.message) for w in notes if not issubclass(w.category, SmallDataCUDAWarning))
             for notes in (first_notes, plain_notes)]
    assert notes[0] == notes[1]


def test_the_small_input_has_no_level_between_segments():
    """The small input of the initialization holds no row whose mean within a segment lies off its mean over the series
    (segment_level_shifts finds none, which every path below the float64 level would refuse), for segments of 4 to 9
    samples and of uneven lengths, with conditions, in float32 and float64, by variable and by sample."""
    for starts in (np.arange(0, 400, 4), np.arange(0, 400, 9), np.array([0, 5, 12, 20, 100, 103, 300])):
        for dtype in ("float32", "float64"):
            for sample_major in (False, True):
                x, conditions, _, small = gaussian_te._initialization_input(400, starts, 2, dtype, sample_major,
                                                                            False, False)
                assert gaussian_te.segment_level_shifts(x, conditions, starts, sample_major) == 0
                assert np.array_equal(small, starts)


_WARN_THREAD_SCRIPT = r"""
import json, sys, threading, time, warnings
import numpy as np
import tenex as tnx
from tenex import gaussian_te
device = sys.argv[1]
real = gaussian_te.compute
def slow(data, *args, **kwargs):
    if np.shape(data)[0] == 8:                      # (the small input of the initialization of the route)
        time.sleep(0.5)
    return real(data, *args, **kwargs)
gaussian_te.compute = slow
shown = []
warnings.simplefilter("always")
warnings.showwarning = lambda message, category, *a, **k: shown.append(str(message))
x = np.random.default_rng(0).normal(size=(40, 300)).astype(np.float32)
done = threading.Event()
def call():
    try:
        tnx.GaussianTE(outputs=("te", "p_values"))(x, device=device)
    finally:
        done.set()
worker = threading.Thread(target=call)
worker.start()
sent = 0
while not done.is_set():
    warnings.warn(f"user warning {sent}", UserWarning)
    sent += 1
    time.sleep(0.001)
worker.join()
print(json.dumps({"sent": sent, "shown": len([s for s in shown if s.startswith("user warning")])}))
"""


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=[pytest.mark.cuda])])
def test_the_initialization_of_a_route_loses_no_warning_of_another_thread(device):
    """While a thread initializes the route of its first GaussianTE call (its small input made slower here), every
    warning that another thread issues reaches the warning handlers: the initialization changes no warning filter of
    the process."""
    import child_hooks
    done = child_hooks.run(_WARN_THREAD_SCRIPT, device, timeout=900)
    assert done.returncode == 0, done.stderr[-3000:]
    out = json.loads(done.stdout.strip().splitlines()[-1])
    assert out["sent"] > 100 and out["shown"] == out["sent"], out


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_no_note_of_a_small_input_reaches_the_caller(monkeypatch):
    """A note that a small input of the initialization makes (the float64 level taken for levels between segments,
    made to occur here for the small input only) does not reach the caller, while the same note of the call itself
    does."""
    real = gaussian_te.segment_level_shifts
    small = {"on": True}

    def shifts(data, *args, **kwargs):
        rows = np.shape(data)[0]
        if rows == gaussian_te.INITIALIZATION_VARIABLES or (not small["on"] and rows == 50):
            return 3
        return real(data, *args, **kwargs)
    monkeypatch.setattr(gaussian_te, "segment_level_shifts", shifts)
    x = _segment_centered(np.random.default_rng(5).normal(size=(50, 395)).astype(np.float32), 5)
    estimator = tnx.GaussianTE(gemm_precision="float16", segments=list(range(0, 395, 5)), segment_standardize=False,
                               outputs=("te",))
    names = np.array([f"g{i}" for i in range(50)])
    with warnings.catch_warnings(record=True) as notes:
        warnings.simplefilter("always")
        estimator(tnx.ExpressionData(x, variable_names=names), device="cuda")
    assert not [w for w in notes if "the float64 level is taken" in str(w.message)], [str(w.message) for w in notes]
    small["on"] = False
    with warnings.catch_warnings(record=True) as notes:
        warnings.simplefilter("always")
        estimator(tnx.ExpressionData(x, variable_names=names), device="cuda")
    assert [w for w in notes if "the float64 level is taken" in str(w.message)]


def test_a_failed_small_input_leaves_its_route_uninitialized(monkeypatch):
    """A small input that fails (a MemoryRefusal or another error) leaves its route uninitialized: the next call runs
    its small inputs again, and the call that met the failure passes the bound of the runtime of its route to compute
    (its argument runtime), whose host plan counts it."""
    from tenex._memory_plan import MemoryRefusal
    real_compute = gaussian_te.compute
    small, runtime, fail, plans = [], [], {"with": MemoryRefusal}, []
    real_plan = gaussian_te.cpu_host_plan
    monkeypatch.setattr(gaussian_te, "cpu_host_plan", lambda *args, **kwargs: plans.append(real_plan(*args, **kwargs))
                        or plans[-1])

    def compute(data, *args, **kwargs):
        if np.shape(data)[0] == gaussian_te.INITIALIZATION_VARIABLES:
            small.append(1)
            if fail["with"] is not None:
                raise fail["with"]("the small input does not fit")
        else:
            runtime.append(kwargs.get("runtime", 0))
        return real_compute(data, *args, **kwargs)
    monkeypatch.setattr(gaussian_te, "compute", compute)
    x = np.random.default_rng(6).normal(size=(20, 393)).astype(np.float32)
    for error in (MemoryRefusal, RuntimeError):
        fail["with"] = error
        small.clear()
        runtime.clear()
        plans.clear()
        tnx.GaussianTE(outputs=("te",))(x, device="cpu")
        bound = gaussian_te.runtime_host_bound(None, 393, 0)
        assert small and runtime == [bound], (error, small, runtime)
        assert plans[-1]["runtime"] == bound and plans[-1]["least"] >= bound + plans[-1]["copies"], plans[-1]
        small.clear()
        fail["with"] = None
        tnx.GaussianTE(outputs=("te",))(x, device="cpu")
        assert small, error                          # (the route was not marked: its small inputs ran again)
        monkeypatch.setattr(gaussian_te, "_INITIALIZED_ROUTES", set())


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("error", ["MemoryRefusal", "RuntimeError"])
@pytest.mark.parametrize("step", ["route", "filter"])
def test_a_failed_gpu_small_input_counts_the_bound_of_its_runtime(monkeypatch, step, error):
    """On a GPU, a small input that fails (the route or the exact filter; a MemoryRefusal or another error) leaves its
    route uninitialized, and the call counts the bound of the runtime of its route (runtime_host_bound) among the
    kernels that it may still load: in the check of a pipeline before the work (run_before_work) and in the host plan
    of the GPU route (gpu_host_plan), beside the shape kernels of its path."""
    from tenex._memory_plan import MemoryRefusal
    failure = MemoryRefusal if error == "MemoryRefusal" else RuntimeError
    monkeypatch.setattr(gaussian_te, "_INITIALIZED_ROUTES", set())
    bounds, returned, before, plans = [], [], [], []
    real_bound, real_init = gaussian_te.runtime_host_bound, gaussian_te.initialize_route
    real_before, real_plan = gaussian_te.run_before_work, gaussian_te.gpu_host_plan
    monkeypatch.setattr(gaussian_te, "runtime_host_bound",
                        lambda *args, **kwargs: bounds.append(real_bound(*args, **kwargs)) or bounds[-1])
    monkeypatch.setattr(gaussian_te, "initialize_route",
                        lambda *args, **kwargs: returned.append(real_init(*args, **kwargs)) or returned[-1])
    monkeypatch.setattr(gaussian_te, "run_before_work",
                        lambda resident, kernels: before.append(int(kernels)) or real_before(resident, kernels))
    monkeypatch.setattr(gaussian_te, "gpu_host_plan",
                        lambda *args, **kwargs: plans.append(int(kwargs["kernels"])) or real_plan(*args, **kwargs))
    if step == "route":
        real_compute = gaussian_te.compute

        def compute(data, *args, **kwargs):
            if np.shape(data)[0] == gaussian_te.INITIALIZATION_VARIABLES:
                raise failure("the small input does not fit")
            return real_compute(data, *args, **kwargs)
        monkeypatch.setattr(gaussian_te, "compute", compute)
    else:
        def fail(*args, **kwargs):
            raise failure("the small input of the exact filter does not fit")
        monkeypatch.setattr(gaussian_te, "_initialize_filter", fail)
    x = np.random.default_rng(6).normal(size=(20, 393)).astype(np.float32)
    tnx.GaussianTE(outputs=("te",), gemm_precision="float32")(x, device="cuda:0")
    shapes = gaussian_te.shape_kernel_bytes([0], "auto", "float32")
    assert bounds and returned[0] == bounds[0] > 0, (bounds, returned)
    assert before == [bounds[0] + shapes], (before, bounds, shapes)
    # (the host plans of the call: in the engine and in compute; a small input that ran made plans of its own before)
    assert plans[-2:] == [bounds[0] + shapes] * 2, (plans, bounds, shapes)
    # (the route of the dense sums, whose step failed, stays uninitialized; the exact filter runs with the dense sums
    # only, so after its failure the route of the sparse sums is the one initialized)
    assert len(gaussian_te._INITIALIZED_ROUTES) == (0 if step == "route" else 1), gaussian_te._INITIALIZED_ROUTES


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=[pytest.mark.cuda])])
def test_the_small_input_of_the_exact_filter_writes_a_degenerate_pair(device, monkeypatch):
    """The small input of the exact filter (_initialize_filter) holds a lagged copy (variable 3 at t + tau is variable
    0 at t - lag), so that the filter finds it, its exact test decides it and its writes run: TE +inf, p-value 0 for the
    pair 0 -> 3 in the host arrays (and, on a GPU, in the device tensors)."""
    from tenex import gaussian_te_degenerate
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    written = []
    real = gaussian_te_degenerate.write

    def write(out, out_rows, found, *args, **kwargs):
        real(out, out_rows, found, *args, **kwargs)
        written.append([np.asarray(o.detach().cpu() if torch.is_tensor(o) else o).copy() for o in out])
    monkeypatch.setattr(gaussian_te_degenerate, "write", write)
    for tau, lags in ((1, (1,)), (2, (1, 3))):
        written.clear()
        gaussian_te._initialize_filter([] if device == "cpu" else [0], n_time=211, starts=np.array([0, 97]),
                                       conditions=None, dtype=np.float64, sample_major=False, tau=tau, history=1,
                                       history_step=1, lags=lags, segment_standardize=False)
        assert len(written) == (1 if device == "cpu" else 2), len(written)
        for te, _, p in written:
            assert te[0, 3] == np.inf and p[0, 3] == 0, (tau, lags, te, p)


def test_the_small_inputs_take_no_host_check_of_their_own(monkeypatch):
    """The small inputs of the initialization of a route do not check their own host plans (the bound of the runtime
    of the route counts them, and its check ran before them): a plan above the room refuses a call, not a small
    input, so that a room that holds the bound never leaves the route uninitialized for the plan of its small
    input."""
    from tenex._memory_plan import MemoryRefusal
    from tenex.inference import surrogate_testing
    monkeypatch.setattr(surrogate_testing, "_available_host_bytes", lambda: 1 << 20)
    plan = {"need": 2 << 20, "least": 2 << 20}
    cpu_plan = {"need": lambda block: 2 << 20, "least": 2 << 20}
    with pytest.raises(MemoryRefusal):
        gaussian_te.check_gpu_host(plan, "a call")
    with pytest.raises(MemoryRefusal):
        gaussian_te.cpu_target_block(cpu_plan, 8, "a call")
    token = gaussian_te._SMALL_INPUT.set(True)
    try:
        gaussian_te.check_gpu_host(plan, "a small input")
        assert gaussian_te.cpu_target_block(cpu_plan, 8, "a small input") == min(gaussian_te.CPU_TARGET_BLOCK, 8)
    finally:
        gaussian_te._SMALL_INPUT.reset(token)


def test_the_fallback_of_the_exact_test_is_checked_beside_what_the_call_holds_after_its_scores(monkeypatch):
    """With several standardized segments the exact test runs before the scores and checks the host bytes of the pairs
    left to the bordering of minors beside what the CPU route holds when it decides them after its scores: the
    copies of the input, the outputs, the float32 copy of the TE and a runtime left uninitialized (the parts of
    cpu_host_plan), not the native work space of the scores, which is gone by then."""
    from tenex import gaussian_te_degenerate
    plans, held = [], []
    real_plan, real_check = gaussian_te.cpu_host_plan, gaussian_te_degenerate.check_fallback
    monkeypatch.setattr(gaussian_te, "cpu_host_plan", lambda *a, **k: plans.append(real_plan(*a, **k)) or plans[-1])
    monkeypatch.setattr(gaussian_te_degenerate, "check_fallback",
                        lambda prepared, h=0: held.append(int(h)) or real_check(prepared, h))
    x = np.random.default_rng(9).normal(size=(12, 300)).astype(np.float32)
    tnx.GaussianTE(outputs=("te", "p_values"), segments=[0, 100, 200], output_dtype="float32")(x, device="cpu")
    plan = plans[-1]
    assert held and held[-1] == plan["copies"] + plan["outputs"] + plan["given"] + plan["te32"] + plan["runtime"], \
        (held, {key: plan[key] for key in ("copies", "outputs", "given", "te32", "runtime", "fixed")})


def test_the_initialization_runs_at_the_samples_and_segments_of_the_call(monkeypatch):
    """The small input of the initialization of a route has the sample count and the segment starts of the call (so
    that the libraries pick the kernels of the samples of the call before its checks), and its conditions keep the
    class of the pair kernels of the call."""
    seen = []
    real = gaussian_te._initialization_input

    def spy(n_time, starts, n_conditions, *args, **kwargs):
        seen.append((n_time, np.asarray(starts).tolist(), n_conditions))
        return real(n_time, starts, n_conditions, *args, **kwargs)
    monkeypatch.setattr(gaussian_te, "_initialization_input", spy)
    rng = np.random.default_rng(3)
    x = rng.normal(size=(30, 341)).astype(np.float32)
    cond = rng.normal(size=341)
    tnx.GaussianTE(outputs=("te", "p_values"), segments=[0, 100, 250], conditions=cond)(x, device="cpu")
    assert seen and all(entry == (341, [0, 100, 250], 1) for entry in seen), seen
    assert gaussian_te._initialization_conditions(1, 13) == 12          # (1 + 2 x 13 > 24: the wide pair kernels)
    assert gaussian_te._initialization_conditions(1, 3) == 2
    assert gaussian_te._initialization_conditions(30, 2) == 1


_ROWS_SCRIPT = r"""
import gc, json
import numpy as np, torch
import tenex as tnx
from tenex import gaussian_te as G
from tenex.inference.surrogate_testing import _release_free_heap, _resident_bytes
def settle():
    torch.cuda.synchronize()
    gc.collect()
    _release_free_heap()
    G.release_host_pieces()
    return _resident_bytes()
kept = []
real = G._find_degenerate
def find(src, *args, **kwargs):                         # (in the thread of the filter of the call)
    if len(src) < 3000:
        return real(src, *args, **kwargs)
    before = settle()
    out = real(src, *args, **kwargs)
    kept.append(settle() - before)
    return out
G._find_degenerate = find
x = np.random.default_rng(0).normal(size=(3000, 400)).astype(np.float32)
names = np.array([f"g{i}" for i in range(3000)])
tnx.GaussianTE(outputs=("te", "p_values"))(tnx.ExpressionData(x, variable_names=names), device="cuda")
print(json.dumps({"kept": kept, "rows": x.nbytes}))
"""


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads the resident memory of the process")
def test_the_exact_filter_in_a_thread_keeps_no_copy_of_its_rows():
    """The exact filter of the degenerate pairs on a GPU, run in a thread of its own as compute runs it, copies the
    rows of its blocks into pages of their own, which go back to the system when they are freed: the process keeps
    less than 2 MiB after the filter of a GaussianTE call of 3,000 variables and 400 samples (rows of 4.8 MB), whatever
    the heap of the thread keeps."""
    import child_hooks
    done = child_hooks.run(_ROWS_SCRIPT, timeout=900)
    assert done.returncode == 0, done.stderr[-3000:]
    out = json.loads(done.stdout.strip().splitlines()[-1])
    assert len(out["kept"]) == 1 and out["kept"][0] < 2 << 20, out


def test_the_exact_filter_reads_its_rows_in_their_order():
    """The rows that the exact filter copies for a block are those of the requested variables in their order, by
    variable and by sample (_rows_copy), and the filter finds the exact lagged copy (variable 7 = variable 2 one step
    later) among sources given in another order."""
    from tenex import gaussian_te_degenerate as D
    rng = np.random.default_rng(12)
    x = rng.normal(size=(9, 300)).astype(np.float32)
    x[7, 1:] = x[2, :-1]
    index = np.array([5, 2, 7, 0])
    assert np.array_equal(D._rows_copy(x, index, False), x[index])
    assert np.array_equal(D._rows_copy(np.ascontiguousarray(x.T), index, True), x[index])
    args = dict(data=x, conditions=None, starts=np.array([0]), n_time=300, tau=1, history=1, history_step=1,
                lags=(0,), segment_standardize=True, sample_major=False)
    src = np.array([8, 2, 4, 6])
    i, j, sign = D.find(src, args)
    assert [(int(src[a]), int(b)) for a, b in zip(i, j)] == [(2, 7)], (i, j, sign)


_CPU_PROJECTION_SCRIPT = r"""
import gc, json
import numpy as np, torch
from tenex import gaussian_te_degenerate as D
from tenex.inference.surrogate_testing import _release_free_heap
proj = D.Projector(np.array([0]), 400, 1, 37, 102, False, torch.device("cpu"))
deltas = [1] + [-j for j in range(36)]
res = D.residue_rows(torch.from_numpy(np.random.default_rng(0).normal(size=(1, 400)).astype(np.float32)))
proj.project_many(res, deltas)                      # (the rows of R placed at the deltas: made once for the call)
gc.collect()
_release_free_heap()                                # (no freed heap pages of the first call to take again)
with CgroupPeak() as peak:
    out = proj.project_many(res, deltas)
print(json.dumps({"peak": peak.value}))
"""


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads the cgroup of a systemd scope")
def test_the_projections_of_one_row_on_the_cpu_take_little_host_memory():
    """The projections of the exact filter of one row on the CPU (102 projection rows, 37 deltas, 400 samples) take
    less than 1 MiB of host memory beyond the rows of R placed at the deltas, which the call keeps: the products are a
    native kernel that adds into its output, with no block of a fixed size."""
    import child_hooks
    reason = child_hooks.cgroup_scope_reason()
    if reason:
        pytest.skip(reason)
    done = child_hooks.run_in_scope(_CPU_PROJECTION_SCRIPT, timeout=900)
    assert done.returncode == 0, done.stderr[-3000:]
    assert json.loads(done.stdout.strip().splitlines()[-1])["peak"] < 1 << 20


# The exact filter of a CPU call with 13 conditions and standardized segments (200 variables, 2,000 samples; a
# constant row, two equal rows and a lagged copy): the peak of candidates (new charges of the cgroup) with the room of
# the filter forced, and the call in a cgroup whose limit lies 2 to 64 MiB above the memory at the check of its
# runtime in a run without a limit (the runtime edge).
_FILTER_ROOM_SCRIPT = r"""
import hashlib, json, os, sys
os.sched_setaffinity(0, set(sorted(os.sched_getaffinity(0))[:2]))
import numpy as np
import tenex as tnx
from tenex import gaussian_te as G, gaussian_te_degenerate as D
segment, available = int(sys.argv[1]), int(sys.argv[2])
out = {"peaks": []}
if available:
    real_available = D.memory_available
    D.memory_available = lambda device: available if device is None or str(device) == "cpu" else real_available(device)
    real_candidates = D.candidates
    def candidates(*args, **kwargs):
        with CgroupPeak() as peak:
            found = real_candidates(*args, **kwargs)
        out["peaks"].append(peak.value)
        return found
    D.candidates = candidates
real_room = G.check_runtime_room
def room(device, *args, **kwargs):
    if "edge" not in out:
        out["edge"] = cgroup_current() + G.runtime_host_bound(device, *args, **kwargs)
    return real_room(device, *args, **kwargs)
G.check_runtime_room = room
rng = np.random.default_rng(0)
x = rng.normal(size=(200, 2000)).astype(np.float32)
x[5] = 1.0
x[7] = x[3]
x[9, 1:] = x[2, :-1]
scores = tnx.GaussianTE(outputs=("te", "p_values"), conditions=rng.normal(size=(13, 2000)),
                        segments=list(range(0, 2000, segment)))(x, device="cpu")
out["digest"] = hashlib.sha256(np.ascontiguousarray(scores.matrix).tobytes() +
                               np.ascontiguousarray(scores.p_values).tobytes()).hexdigest()
print(json.dumps(out))
"""


@pytest.mark.slow
@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads the cgroup of a systemd scope")
@pytest.mark.parametrize("segment", [200, 50])
def test_the_exact_filter_of_conditions_and_segments_stays_within_its_room(segment):
    """The row blocks of the exact filter count the tensors of their target side (the stacked target part of each
    row, its projections and the work of its null spaces): with 13 conditions and 10 or 40 standardized segments the
    peak of candidates on the CPU stays within the room it is given (38 and 20 MB), and the call runs in cgroups whose
    limit lies 2 to 64 MiB above its runtime edge, never ended by the out-of-memory killer, with the scores of a run
    without a limit."""
    import child_hooks
    reason = child_hooks.cgroup_scope_reason()
    if reason:
        pytest.skip(reason)
    free = child_hooks.run_in_scope(_FILTER_ROOM_SCRIPT, segment, 0)
    assert free.returncode == 0, free.stderr[-3000:]
    first = json.loads(free.stdout.strip().splitlines()[-1])
    for available in (38_000_000, 20_000_000):
        done = child_hooks.run_in_scope(_FILTER_ROOM_SCRIPT, segment, available)
        assert done.returncode == 0, done.stderr[-3000:]
        out = json.loads(done.stdout.strip().splitlines()[-1])
        assert out["peaks"] and max(out["peaks"]) <= available, (available, out)
        assert out["digest"] == first["digest"], available
    for extra in (2, 16, 64):
        done = child_hooks.run_in_scope(_FILTER_ROOM_SCRIPT, segment, 0, memory_max=first["edge"] + (extra << 20))
        assert not child_hooks.killed(done.returncode), (extra, done.stderr[-600:])
        assert done.returncode == 0, (extra, done.stderr[-3000:])
        assert json.loads(done.stdout.strip().splitlines()[-1])["digest"] == first["digest"], extra


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_the_device_projections_take_no_buffer_and_are_exact():
    """The projections of the exact filter on a GPU (Projector.project by segment and project_many) give the residues
    of the products of the CPU, and a projection of one row takes no device memory beyond its result (the products are
    a kernel of the module with integer sums)."""
    from tenex import gaussian_te_degenerate as D
    rng = np.random.default_rng(14)
    dev = torch.device("cuda", 0)
    for rows, by_segment, starts in ((1, True, np.arange(0, 400, 20)), (64, True, np.arange(0, 400, 10)),
                                     (300, False, np.array([0])), (37, False, np.array([0, 150, 260]))):
        values = torch.from_numpy(rng.normal(size=(rows, 400)).astype(np.float32))
        cpu = D.Projector(starts, 400, 1, 3, 30, by_segment, torch.device("cpu"))
        gpu = D.Projector(starts, 400, 1, 3, 30, by_segment, dev)
        res_cpu, res_gpu = D.residue_rows(values), D.residue_rows(values.to(dev))
        for delta in (1, 0, -2):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(dev)
            base = torch.cuda.memory_allocated(dev)
            on_gpu = gpu.project(res_gpu, delta)
            torch.cuda.synchronize()
            extra = torch.cuda.max_memory_allocated(dev) - base - sum(t.numel() * 8 for t in on_gpu)
            assert extra <= 4096, (rows, by_segment, delta, extra)
            for a, b in zip(cpu.project(res_cpu, delta), on_gpu):
                assert torch.equal(a, b.cpu()), (rows, by_segment, delta)
        if not by_segment:
            many_cpu, many_gpu = cpu.project_many(res_cpu, [1, 0, -1]), gpu.project_many(res_gpu, [1, 0, -1])
            for d in (1, 0, -1):
                for a, b in zip(many_cpu[d], many_gpu[d]):
                    assert torch.equal(a, b.cpu()), (rows, d)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("l", [1, 2, 3, 4])
def test_the_device_pair_flags_are_those_of_the_products(l):
    """The determinant step of the exact filter on a GPU (a kernel of the module) gives the flags of the products of
    PyTorch (_pair_flags_products) and of the native step of the CPU, for targets with groups of kind 0, 1 and 2,
    residues with determinants 0 modulo the primes, groups where a column of the source is constant (not read, as on
    the CPU) and groups where every column is (no pair with such a group of kind 1, the condition of pair_mask)."""
    from tenex import gaussian_te_degenerate as D
    rng = np.random.default_rng(20 + l)
    dev = torch.device("cuda", 0)
    nt, ns, G, m = 23, 17, 3, l + 4
    for trial in range(4):
        low, high = (0, 2) if trial in (0, 2) else (0, 3) if trial == 1 else (1, 3)
        kind = torch.from_numpy(rng.integers(low, high, size=(nt, G)).astype(np.int8))
        U = [torch.from_numpy(rng.integers(0, p, size=(nt, G, l, m))) * (kind != 0)[:, :, None, None]
             for p in D.PRIMES]
        Y = [torch.from_numpy(rng.integers(0, p, size=(1, ns, G, l, m))) for p in D.PRIMES]
        if trial >= 2:                              # determinants 0: zero rows of the sources
            for y in Y:
                y[:, ::3, :, 0] = 0
        reference = D._pair_flags_products(U, Y, kind)
        on_gpu = ([u.to(dev) for u in U], [y.to(dev) for y in Y], kind.to(dev))
        for got in (D._pair_flags(U, Y, kind), D._pair_flags(*on_gpu)):
            assert (got[1] is None) == (reference[1] is None), (l, trial)
            free = reference[1] if reference[1] is not None else torch.ones_like(reference[0])
            if got[1] is not None:
                assert torch.equal(got[1].cpu(), free), (l, trial)
            assert torch.equal(got[0].cpu() & free, reference[0] & free), (l, trial)
        groups = torch.from_numpy(rng.random((1, ns, G, l)) < 0.3)
        some, every = groups.any(dim=3), groups.all(dim=3)
        cpu = D._pair_flags(U, Y, kind, some)
        gpu = D._pair_flags(*on_gpu, some.to(dev), every.to(dev))
        free = cpu[1] if cpu[1] is not None else torch.ones_like(cpu[0])
        flat = (every.to(torch.float32) @ (kind == 1).to(torch.float32).t()) == 0
        if gpu[1] is not None:
            assert torch.equal(gpu[1].cpu(), free), (l, trial)
        assert torch.equal(gpu[0].cpu() & free, cpu[0] & flat & free), (l, trial)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_the_device_residues_are_those_of_the_cpu(dtype):
    """The residues of the exact filter on a GPU (a kernel of the module) are those of the CPU for normal, subnormal,
    negative and zero values of float32 and float64 rows, read in place from a strided view."""
    from tenex import gaussian_te_degenerate as D
    rng = np.random.default_rng(30)
    values = rng.normal(size=(37, 260)) * np.exp(rng.normal(scale=20, size=(37, 260)))
    values[:, ::7] = 0.0
    values[3] = -values[3]
    tiny = np.finfo(np.float32 if dtype == torch.float32 else np.float64).tiny
    values[5, :40] = tiny * rng.random(40)                  # (subnormal values)
    rows = torch.from_numpy(values).to(dtype)
    on_gpu = rows.cuda().t().contiguous().t()[:, 3:250]      # (a view with strides of its own)
    for a, b in zip(D.residue_rows(rows[:, 3:250].contiguous()), D.residue_rows(on_gpu)):
        assert torch.equal(a, b.cpu())


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("m,q", [(4, 3), (12, 11), (14, 10), (40, 37)])
def test_the_device_left_null_spaces_are_those_of_the_cpu(m, q):
    """The left null spaces of the exact filter on a GPU (a kernel of the module, a thread for each batch) are those of
    the elimination of PyTorch on the CPU (the same pivots, so the same vectors), for batches of full rank and of lower
    rank (zero, equal and dependent columns), read from a strided view."""
    from tenex import gaussian_te_degenerate as D
    rng = np.random.default_rng(31 + m)
    for p in D.PRIMES:
        W = torch.from_numpy(rng.integers(0, p, size=(300, m, q)))
        W[::5, :, 0] = 0
        W[1::5, :, 1] = W[1::5, :, 0]
        W[2::5, :, q - 1] = (W[2::5, :, 0] * 3 + W[2::5, :, 1]) % p
        W[3::5, :2] = 0
        cpu = D._left_null(W, m - q, p)
        gpu = D._left_null(W.cuda().transpose(1, 2).contiguous().transpose(1, 2), m - q, p)
        assert torch.equal(cpu[1], gpu[1].cpu()) and torch.equal(cpu[0], gpu[0].cpu()), (m, q, p)
        assert 0 < int(cpu[1].sum()) < 300


def test_the_runtime_bound_takes_the_largest_reading_for_an_unknown_build(monkeypatch):
    """runtime_host_bound reads RUNTIME_HOST_BYTES (CPU_RUNTIME_HOST_BYTES on the CPU) for the versions and the GPU of
    the process, and the largest value of each part for a build or a GPU without a reading: the first route of a
    process, a further GPU, a later route, the fp16 path, the samples of the small inputs and the shape kernels of each
    path family."""
    shapes = dict(crt=1, ozaki=1, dgemm=1, emulated=1, sgemm=9, fp16=5)
    monkeypatch.setattr(gaussian_te, "RUNTIME_HOST_BYTES", {
        ("9.9", "1.0", (1, 0)): dict(first=10, first_fp16=20, probes=100, device=3, later=4, later_fp16=5,
                                    per_sample=1, per_condition=2, per_sample_pooled=40, per_condition_pooled=50,
                                    shapes=dict(shapes, crt=7)),
        ("9.8", "1.0", (2, 0)): dict(first=11, first_fp16=19, probes=90, device=2, later=6, later_fp16=4,
                                    per_sample=3, per_condition=1, per_sample_pooled=30, per_condition_pooled=60,
                                    shapes=dict(shapes, crt=8))})
    from tenex import gaussian_te_paths
    cached = {0: True, 1: True}
    monkeypatch.setattr(gaussian_te_paths, "probes_cached", lambda index: cached[index])
    monkeypatch.setattr(gaussian_te, "CPU_RUNTIME_HOST_BYTES", {
        "9.9": dict(first=30, later=2, per_sample=1, per_condition=1, per_sample_pooled=7, per_condition_pooled=9),
        "9.8": dict(first=31, later=1, per_sample=2, per_condition=3, per_sample_pooled=8, per_condition_pooled=5)})
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index=None: (5, 5))
    monkeypatch.setattr(gaussian_te, "_RUNTIME_DEVICES", set())
    monkeypatch.setattr(gaussian_te, "_RUNTIME_CPU", [])
    samples = gaussian_te.RUNTIME_SAMPLES
    assert gaussian_te.runtime_host_bound(0, samples, 0, fp16=False) == 11
    assert gaussian_te.runtime_host_bound(0, samples + 10, 2, fp16=True) == 20 + 10 * (3 + 2 * 2)
    assert gaussian_te.runtime_host_bound(0, samples + 10, 2, fp16=True, pooled=True) == 20 + 10 * (40 + 2 * 60)
    cached[0] = False                                   # (no fresh probe file: the probes run in the route)
    assert gaussian_te.runtime_host_bound(0, samples, 0, fp16=False) == 11 + 100
    cached[0] = True
    gaussian_te._RUNTIME_DEVICES.add(0)
    assert gaussian_te.runtime_host_bound(0, samples, 0, fp16=False) == 6
    assert gaussian_te.runtime_host_bound(1, samples, 0, fp16=True) == 3 + 5
    cached[1] = False
    assert gaussian_te.runtime_host_bound(1, samples, 0, fp16=True) == 3 + 5 + 100
    cached[1] = True
    assert gaussian_te.shape_kernel_bytes([0, 1]) == 2 * 8                     # crt and dgemm at float64
    assert gaussian_te.shape_kernel_bytes([0], "auto", "float16") == 9          # and sgemm, fp16 below it
    assert gaussian_te.shape_kernel_bytes([0], "fp16", "float16") == 5
    assert gaussian_te.runtime_host_bound(None, samples + 1, 1) == 31 + 1 * (2 + 3)
    assert gaussian_te.runtime_host_bound(None, samples + 1, 1, pooled=True) == 31 + 1 * (8 + 9)
    gaussian_te._RUNTIME_CPU.append(True)
    assert gaussian_te.runtime_host_bound(None, samples, 0) == 2


@pytest.mark.parametrize("segment", [3, 5, 6, 7, 8, 9, 12, 40])
@pytest.mark.parametrize("conditions", [0, 1, 3])
def test_the_initialization_takes_the_pooled_slopes_when_its_filter_adds_the_pooled_group(monkeypatch, segment,
                                                                                         conditions):
    """The initialization of a route bounds its runtime with the pooled slopes (runtime_host_bound and
    check_runtime_room with pooled) exactly when the exact filter of its small input adds the pooled group: the
    filter (gaussian_te_degenerate.find on the input of _initialize_filter) adds it when _initialization_pooled holds
    (several standardized segments of the call, none with the m samples of the columns of the small input)."""
    from tenex import gaussian_te_degenerate
    n_time, tau, history, step, lags = 120, 1, 2, 1, (1,)
    starts = np.arange(0, n_time, segment, dtype=np.int64)
    small = gaussian_te._initialization_conditions(history, conditions)
    for standardize in (True, False):
        expected = gaussian_te._initialization_pooled(n_time, starts, small, tau, history, step, lags, standardize)
        seen = []
        real = gaussian_te_degenerate.pooled_needed

        def spy(counts, m):
            seen.append(real(counts, m))
            return seen[-1]
        monkeypatch.setattr(gaussian_te_degenerate, "pooled_needed", spy)
        rng = np.random.default_rng(0)
        cond = rng.standard_normal((small, n_time)) if small else None
        gaussian_te._initialize_filter([], n_time=n_time, starts=starts, conditions=cond, dtype=np.float64,
                                       sample_major=False, tau=tau, history=history, history_step=step, lags=lags,
                                       segment_standardize=standardize)
        monkeypatch.setattr(gaussian_te_degenerate, "pooled_needed", real)
        assert any(seen) == expected, (segment, conditions, standardize, seen)
    bounds = []
    monkeypatch.setattr(gaussian_te, "runtime_host_bound",
                        lambda device, n, c, fp16=True, pooled=False: bounds.append(("bound", c, pooled)) or 0)
    monkeypatch.setattr(gaussian_te, "check_runtime_room",
                        lambda device, n, c, fp16=True, pooled=False: bounds.append(("check", c, pooled)))
    monkeypatch.setattr(gaussian_te, "_INITIALIZED_ROUTES", set())
    monkeypatch.setattr(gaussian_te, "_RUNTIME_CPU", [])
    data = np.zeros((6, n_time))
    gaussian_te.initialize_route([], data=data, src=np.arange(6), tau=tau, history=history, history_step=step,
                                 lags=lags, n_conditions=conditions, starts=starts, segment_standardize=True,
                                 gemm_path="auto", gemm_precision="float64", outputs=("te",), te_dtype="float32",
                                 sparse="auto", sample_major=False)
    pooled = gaussian_te._initialization_pooled(n_time, starts, small, tau, history, step, lags, True)
    assert bounds[:2] == [("bound", small, pooled), ("check", small, pooled)]


def test_the_probes_are_cached_as_the_device_profile_finds_them(monkeypatch, tmp_path):
    """probes_cached tests the probes of a device as device_profile does: a profile of the process with no probe
    left to run, or a probe file of the device with its format, the same facts of device_info (a file of another GPU
    of the same model whose total memory differs is stale) and a result for every path; no facts, no cache."""
    from tenex import _hooks, gaussian_te_paths
    info = dict(name="GPU", major=12, minor=0, sm_count=1, smem_optin=1, total_memory=1 << 30, driver_version=1,
                runtime_version=1, cublas_version=1, cublas_header_version=1)
    facts = {"info": dict(info)}

    class Module:
        def device_info(self, index):
            if facts["info"] is None:
                raise RuntimeError("no device")
            return dict(facts["info"])
    monkeypatch.setattr(gaussian_te, "_module", lambda cuda: Module())
    monkeypatch.setattr(gaussian_te_paths, "_profiles", {})
    result = {"ok": True, "max_error": 0.0, "limit": 1.0}
    with _hooks.override(cache_dir=str(tmp_path)):
        assert not gaussian_te_paths.probes_cached(0)                              # (no file)
        monkeypatch.setattr(gaussian_te_paths, "_probe_results",
                            lambda probes: dict(probes) if isinstance(probes, dict) else {})
        probes = {p: result for p in gaussian_te_paths.PATH_LIMIT}
        gaussian_te_paths._cache_write(gaussian_te_paths._cache_key(info, "probes"),
                                       dict(format=gaussian_te_paths.PROBE_CACHE_FORMAT, info=info, probes=probes))
        assert gaussian_te_paths.probes_cached(0)
        facts["info"] = dict(info, total_memory=(1 << 30) - (3 << 20))      # (another GPU of the model)
        assert not gaussian_te_paths.probes_cached(0)
        facts["info"] = dict(info)
        partial = dict(list(probes.items())[1:])
        gaussian_te_paths._cache_write(gaussian_te_paths._cache_key(info, "probes"),
                                       dict(format=gaussian_te_paths.PROBE_CACHE_FORMAT, info=info, probes=partial))
        assert not gaussian_te_paths.probes_cached(0)                              # (a path to probe again)
        facts["info"] = None
        assert not gaussian_te_paths.probes_cached(0)
        monkeypatch.setattr(gaussian_te_paths, "_profiles", {0: {"not_run": {}}, 1: {"not_run": {"fp16": "busy"}}})
        assert gaussian_te_paths.probes_cached(0) and not gaussian_te_paths.probes_cached(1)


def test_the_host_plan_of_a_gpu_route_counts_the_least_parts_of_its_steps():
    """gpu_host_plan counts, beside the outputs that a call makes and the kernels that it may still load, the copy of
    an input that is not float32 or float64 in C order, the copies of the conditions, and the largest of the least
    parts of the steps: the staging and result pieces, the exact filter (the largest part with long series and many
    conditions), the analytic p-values and the heavy-tail rule (its bound over HEAVY_TAIL_BINS^2 cells)."""
    starts = np.array([0])
    plain = gaussian_te.gpu_host_plan((3000, 400), np.float32, sample_major=False, sparse_rows=False, contiguous=True,
                                      n_sources=3000, n_conditions=0, starts=starts, tau=1, lead=0, lags=(0,),
                                      want=(True, False, True))
    assert plain["heavy"] == gaussian_te.heavy_tail_least(3000, 3000) and plain["need"] >= plain["heavy"]
    assert plain["copies"] == 0
    other = gaussian_te.gpu_host_plan((3000, 400), np.int32, sample_major=False, sparse_rows=False, contiguous=True,
                                      n_sources=3000, n_conditions=2, starts=starts, tau=1, lead=0, lags=(0,),
                                      want=(True, False, False), outputs=12345, kernels=678)
    assert other["copies"] == 8 * 3000 * 400 + 3 * 8 * 2 * 400
    assert other["heavy"] == 0 and other["analytic"] == 0
    assert other["need"] == other["copies"] + 12345 + 678 + max(other["dense"], other["exact_filter"])
    long = gaussian_te.gpu_host_plan((50, 200000), np.float32, sample_major=False, sparse_rows=False, contiguous=True,
                                     n_sources=50, n_conditions=10, starts=starts, tau=1, lead=0, lags=(0,),
                                     want=(True, False, False), host_writes=False)
    assert long["exact_filter"] == 8 * (2 + 10) * 200000 > long["dense"]
    assert long["need"] == long["copies"] + long["exact_filter"]


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_a_gpu_call_refuses_before_its_work_below_its_host_plan(monkeypatch):
    """GaussianTE on a GPU (TE and p-values, outputs on the host) whose available host memory is one byte below the host
    plan of its route (gpu_host_plan) raises a ValueError before any work on the data, and runs with the bits of a call
    without a bound at the plan."""
    from tenex import _hooks
    from tenex._memory_plan import MemoryRefusal
    from tenex.inference import surrogate_testing
    rng = np.random.default_rng(17)
    x = rng.normal(size=(900, 351)).astype(np.float32)
    names = np.array([f"g{i}" for i in range(900)])
    estimator = tnx.GaussianTE(outputs=("te", "p_values"))
    with _hooks.override(gaussian_results="host"):
        reference = estimator(tnx.ExpressionData(x, variable_names=names), device="cuda")
    plans, work = [], []
    real_check = gaussian_te.check_gpu_host
    monkeypatch.setattr(gaussian_te, "check_gpu_host", lambda plan, what: plans.append(plan) or real_check(plan, what))
    real_run = gaussian_te.run_devices
    monkeypatch.setattr(gaussian_te, "run_devices", lambda *args, **kwargs: work.append(1) or real_run(*args, **kwargs))
    with _hooks.override(gaussian_results="host"):
        estimator(tnx.ExpressionData(x, variable_names=names), device="cuda")
    need = plans[0]["need"]
    assert plans[0]["heavy"] == gaussian_te.heavy_tail_least(900, 900) and plans[0]["outputs"] > 0
    work.clear()
    for room, refused in ((need - 1, True), (need, False)):
        monkeypatch.setattr(surrogate_testing, "_available_host_bytes", lambda room=room: room)
        with _hooks.override(gaussian_results="host"):
            if refused:
                with pytest.raises(MemoryRefusal, match="the least blocks of the steps"):
                    estimator(tnx.ExpressionData(x, variable_names=names), device="cuda")
                assert not work
            else:
                assert _bits(estimator(tnx.ExpressionData(x, variable_names=names), device="cuda")) == _bits(reference)
                assert work


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_a_direct_gpu_compute_plans_the_outputs_it_makes_and_its_kernels(monkeypatch):
    """gaussian_te.compute on a GPU without given outputs counts in its host plan the outputs that it makes (the TE, the
    p-values and the buffer of the partial correlation) and the kernels that it may still load (shape_kernel_bytes of
    its path, with its argument runtime): one byte below the plan it raises a ValueError before any work, at the plan
    it runs."""
    from tenex._memory_plan import MemoryRefusal
    from tenex.inference import surrogate_testing
    rng = np.random.default_rng(18)
    x = rng.normal(size=(700, 353))
    src = np.arange(700)
    plans, work = [], []
    real_check = gaussian_te.check_gpu_host
    monkeypatch.setattr(gaussian_te, "check_gpu_host", lambda plan, what: plans.append(plan) or real_check(plan, what))
    gaussian_te.compute(x, src, [0], outputs=("te", "p_values"), gemm_precision="float32", runtime=12345)
    plan = plans[-1]
    assert plan["outputs"] == 700 * 700 * (8 + 8 + 8)
    assert plan["kernels"] == gaussian_te.shape_kernel_bytes([0], "auto", "float32") + 12345
    real_run = gaussian_te.run_devices
    monkeypatch.setattr(gaussian_te, "run_devices", lambda *args, **kwargs: work.append(1) or real_run(*args, **kwargs))
    for room, refused in ((plan["need"] - 1, True), (plan["need"], False)):
        monkeypatch.setattr(surrogate_testing, "_available_host_bytes", lambda room=room: room)
        if refused:
            with pytest.raises(MemoryRefusal, match="the least blocks of the steps"):
                gaussian_te.compute(x, src, [0], outputs=("te", "p_values"), gemm_precision="float32", runtime=12345)
            assert not work
        else:
            gaussian_te.compute(x, src, [0], outputs=("te", "p_values"), gemm_precision="float32", runtime=12345)
            assert work


def test_the_staging_pieces_are_powers_of_two_within_the_room(monkeypatch):
    """The page-locked staging pieces of a GPU call (staging_piece_bytes) are a power of two bytes (the size that the
    page-locked allocator of PyTorch takes for a block), two of them for each call within the room of the call less
    the reserve, and STAGING_PIECE_BYTES when the room holds two such pieces for every call."""
    for room in (3 << 20, 5_000_001, 37_000_000, 100_000_000, 1 << 30, 10 << 30):
        for n_calls, reserve in ((1, 0), (2, 1 << 20), (3, 7_000_000)):
            monkeypatch.setattr(gaussian_te, "call_host_room", lambda room=room: room)
            piece = gaussian_te.staging_piece_bytes(n_calls, reserve)
            left = max(0, room - reserve)
            if left >= 2 * n_calls * gaussian_te.STAGING_PIECE_BYTES:
                assert piece == gaussian_te.STAGING_PIECE_BYTES
            else:
                assert piece & (piece - 1) == 0 and 2 * n_calls * piece <= max(left, 2 * n_calls), (room, n_calls)
                assert 4 * n_calls * piece > left, (room, n_calls, piece)      # (the largest such power of two)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_a_gpu_compute_counts_its_kernels_as_taken_while_it_runs(monkeypatch):
    """While gaussian_te.compute runs on a GPU, the kernels that cuBLAS may load for the shapes of its products and a
    runtime that it may still load (its argument runtime) count as pending host memory (pending_host), so that the
    pieces that it sizes against the available memory leave them their room, as its host plan counts them."""
    sizes = []
    real = gaussian_te.pending_host

    def pending(size):
        sizes.append(int(size))
        return real(size)
    monkeypatch.setattr(gaussian_te, "pending_host", pending)
    x = np.random.default_rng(21).normal(size=(200, 357))
    gaussian_te.compute(x, np.arange(200), [0], outputs=("te",), gemm_precision="float32", runtime=4321)
    size = gaussian_te.shape_kernel_bytes([0], "auto", "float32") + 4321
    assert size in sizes, sizes
    # (the room that the pieces of the running call read leaves the reservation free)
    from tenex.inference import surrogate_testing
    rooms = []
    real_check = gaussian_te.check_gpu_host
    monkeypatch.setattr(surrogate_testing, "_available_host_bytes", lambda: 64 << 30)
    monkeypatch.setattr(gaussian_te, "check_gpu_host",
                        lambda plan, what: rooms.append(gaussian_te.call_host_room()) or real_check(plan, what))
    gaussian_te.compute(x, np.arange(200), [0], outputs=("te",), gemm_precision="float32", runtime=4321)
    assert rooms and rooms[-1] == (64 << 30) - size, (rooms, size)


def test_the_cpu_route_checks_the_room_for_its_runtime(monkeypatch):
    """Before the first small input of a route on the CPU, a host that does not hold the bound of its runtime
    (runtime_host_bound on the CPU) gets a ValueError, before any work; at the bound the call runs."""
    from tenex._memory_plan import MemoryRefusal
    from tenex.inference import surrogate_testing
    monkeypatch.setattr(gaussian_te, "_INITIALIZED_ROUTES", set())
    monkeypatch.setattr(gaussian_te, "_RUNTIME_CPU", [])
    x = np.random.default_rng(19).normal(size=(20, 391)).astype(np.float32)
    need = gaussian_te.runtime_host_bound(None, 391, 0)
    monkeypatch.setattr(surrogate_testing, "_available_host_bytes", lambda: need - 1)
    with pytest.raises(MemoryRefusal, match="the runtime of the Gaussian TE on the CPU"):
        tnx.GaussianTE(outputs=("te",))(x, device="cpu")
    assert not gaussian_te._INITIALIZED_ROUTES
    monkeypatch.setattr(surrogate_testing, "_available_host_bytes", lambda: need)
    tnx.GaussianTE(outputs=("te",))(x, device="cpu")
    assert gaussian_te._INITIALIZED_ROUTES


_GPU_SWEEP_SCRIPT = r"""
import json, sys
import numpy as np, torch
import tenex as tnx
from tenex import gaussian_te
from tenex.inference import selectors
from tenex._memory_plan import MemoryRefusal
case, warm, n, T, path, level, step = (sys.argv[1], sys.argv[2] == "warm", int(sys.argv[3]), int(sys.argv[4]),
                                       sys.argv[5], sys.argv[6], int(sys.argv[7]))
room = int(sys.argv[8]) if len(sys.argv) > 8 else 0
offset = int(sys.argv[9]) if len(sys.argv) > 9 else None
out = {"case": case}
kept = []
state = {"work": False, "scores": False}
real_runtime = gaussian_te.check_runtime_room
def runtime(device, n_time, *args, **kwargs):
    if n_time == T and "runtime" not in out:
        out["bound"] = gaussian_te.runtime_host_bound(device, n_time, *args, **kwargs)
        out["runtime"] = cgroup_current() + out["bound"]
    return real_runtime(device, n_time, *args, **kwargs)
gaussian_te.check_runtime_room = runtime
real_host = gaussian_te.check_gpu_host
def host(plan, what):
    if f"({n:,} variables" in what and "plan" not in out:
        out["need"] = plan["need"]
        out["plan"] = cgroup_current() + plan["need"]
    return real_host(plan, what)
gaussian_te.check_gpu_host = host
real_run = gaussian_te.run_devices
def run_devices(module, data, source_index, *args, **kwargs):
    if len(source_index) == n:                      # (not the small input of the runtime)
        state["work"] = True
    return real_run(module, data, source_index, *args, **kwargs)
gaussian_te.run_devices = run_devices
real_rows = selectors._fdr_block_rows
def rows(n_, s_, top_k, *args, **kwargs):
    if n_ == n and "selection" not in out:          # (the check of the pipeline, before the estimator works)
        least = kwargs.get("held", 0) + selectors._fdr_p_value_plan(n_, s_, top_k, 1, kwargs.get("dpi_trim", False))
        if offset is not None:                      # ballast that leaves the check its least room + offset
            import gc
            from tenex._memory_plan import host_room
            from tenex.inference.surrogate_testing import _release_free_heap
            gc.collect(); gaussian_te.release_host_pieces(); _release_free_heap()
            kept.append(np.ones(max(0, int(host_room() - least - offset - (32 << 20))) // 8))
            kept.append(np.ones(max(0, int(host_room() - least - offset)) // 8))
            out["room"] = host_room() - least
        out["selection"] = (cgroup_current(), kwargs.get("held", 0), selectors._fdr_p_value_plan(
            n_, s_, top_k, 1, kwargs.get("dpi_trim", False)))
    return real_rows(n_, s_, top_k, *args, **kwargs)
selectors._fdr_block_rows = rows
rng = np.random.default_rng(4)
names = np.array([f"g{i}" for i in range(n)])
x = rng.normal(size=(n, T)).astype(np.float32)
options = dict(outputs=("te", "p_values"), gemm_path=path, gemm_precision=level)
if step:                                            # segments of `step` samples without their standardization
    for a in range(0, T, step):
        x[:, a:a + step] -= x[:, a:a + step].mean(axis=1, keepdims=True)
    options.update(segments=list(range(0, T, step)), segment_standardize=False)
estimator = tnx.GaussianTE(**options)
real_call = type(estimator).__call__
def call(self, *args, **kwargs):
    result = real_call(self, *args, **kwargs)
    state["scores"] = state["scores"] or state["work"]
    return result
type(estimator).__call__ = call
try:
    if warm:                                        # a small pipeline of the GPU route first
        small = tnx.ExpressionData(x[:30, :100].copy(), variable_names=names[:30])
        (tnx.GaussianTE(outputs=("te", "p_values")) | tnx.FDR(alpha=0.05, use_p_values=True))(small, device="cuda")
        if room:                                    # then ballast that leaves the call `room` bytes
            import gc
            from tenex._memory_plan import host_room
            from tenex.inference.surrogate_testing import _release_free_heap
            gc.collect(); gaussian_te.release_host_pieces(); _release_free_heap()
            ballast = [np.ones(max(0, int(host_room() - room - (32 << 20))) // 8)]
            ballast.append(np.ones(max(0, int(host_room() - room)) // 8))
            out["room"] = host_room()
    if case == "estimator":
        estimator(tnx.ExpressionData(x, variable_names=names), device="cuda")
    else:
        alpha = float(case.split("_")[1])
        result = (estimator | tnx.FDR(alpha=alpha, use_p_values=True, dpi_trim=False))(
            tnx.ExpressionData(x, variable_names=names), device="cuda")
        out["edges"] = int(result.grn.pairs.shape[0])
    out["outcome"] = "ran"
except MemoryRefusal as error:
    out["outcome"] = ("refused after the scores" if state["scores"] else "refused after the work" if state["work"]
                      else "refused before the work")
    out["text"] = str(error)[-200:]
print(json.dumps(out), flush=True)
"""


def _gpu_sweep(case, warm, n, T, limits, path="auto", level="float64", step=0, rooms=False):
    """{limit: (return code, the result of the child, its output)} of _GPU_SWEEP_SCRIPT in cgroups of these limits
    (rooms: the limits are the rooms that ballast leaves a warm process after its small pipeline, in a cgroup of
    6 GiB)."""
    import child_hooks
    results = {}
    for limit in limits:
        if rooms:
            done = child_hooks.run_in_scope(_GPU_SWEEP_SCRIPT, case, "warm", n, T, path, level, step, int(limit),
                                            memory_max=6 << 30, timeout=900)
        else:
            done = child_hooks.run_in_scope(_GPU_SWEEP_SCRIPT, case, "warm" if warm else "cold", n, T, path, level,
                                            step, memory_max=int(limit), timeout=900)
        last = done.stdout.strip().splitlines()[-1] if done.stdout.strip() else ""
        results[int(limit)] = (done.returncode, json.loads(last) if last.startswith("{") else {},
                               done.stdout[-600:] + done.stderr[-600:])
    return results


def _free_gpu_run(case, warm, n, T, path="auto", level="float64", step=0):
    import child_hooks
    free = child_hooks.run_in_scope(_GPU_SWEEP_SCRIPT, case, "warm" if warm else "cold", n, T, path, level, step,
                                    timeout=900)
    assert free.returncode == 0, free.stderr[-3000:]
    first = json.loads(free.stdout.strip().splitlines()[-1])
    assert first["outcome"] == "ran", first
    return first


@pytest.mark.slow
@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="runs children in cgroups of systemd scopes")
def test_the_first_gpu_route_with_empty_caches_runs_or_refuses_before_its_runtime(tmp_path):
    """GaussianTE alone on a GPU (50 variables, 400 samples, TE and p-values) in the first call of a process, each
    process with an empty cache folder of TENEX (no probe file of the GEMM paths, so the probes run in the first
    route) and an empty kernel cache of the CUDA driver (CUDA_CACHE_PATH, a variable of CUDA: the kernels that the
    libraries hold as PTX are compiled at their first launch and written to it): in cgroups whose limit lies 1 to
    64 MiB above the memory at the check of the runtime plus its bound (runtime_host_bound) and the host plan of the
    call (the runtime of a process may take up to its bound before the plan is checked: the readings of one set vary
    between processes), and above the memory at the host check of the call plus its plan in a run without a limit,
    the call runs; 2 MiB below that it refuses before the runtime or before the work, or runs; none is ended by the
    out-of-memory killer."""
    import child_hooks
    from tenex.inference.surrogate_testing import _charge_batches
    reason = child_hooks.cgroup_scope_reason()
    if reason:
        pytest.skip(reason)
    runs = iter(range(100))

    def caches():
        k = next(runs)
        (tmp_path / f"tenex{k}").mkdir()
        (tmp_path / f"jit{k}").mkdir()
        return dict(hooks={"cache_dir": str(tmp_path / f"tenex{k}")}, env={"CUDA_CACHE_PATH": str(tmp_path / f"jit{k}")})
    free = child_hooks.run_in_scope(_GPU_SWEEP_SCRIPT, "estimator", "cold", 50, 400, "auto", "float64", 0, **caches())
    assert free.returncode == 0, free.stderr[-3000:]
    first = json.loads(free.stdout.strip().splitlines()[-1])
    assert first["outcome"] == "ran", first
    # (the limit holds the bound of the runtime at its check with the host plan of the call beside it, and the host
    # plan of the call at its check in the run without a limit)
    edge = max(first["runtime"] + first["need"], first["plan"]) + _charge_batches()
    for extra in (-2, 1, 16, 64):
        done = child_hooks.run_in_scope(_GPU_SWEEP_SCRIPT, "estimator", "cold", 50, 400, "auto", "float64", 0,
                                        memory_max=edge + (extra << 20), **caches())
        assert not child_hooks.killed(done.returncode), (extra, first, done.stderr[-600:])
        assert done.returncode == 0, (extra, done.stderr[-3000:])
        out = json.loads(done.stdout.strip().splitlines()[-1])
        # (below the edge the clean file cache of the process may still hold the runtime: either outcome, unkilled)
        assert out["outcome"] in (("refused before the work", "ran") if extra < 0 else ("ran",)), (extra, first, out)


@pytest.mark.slow
@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="runs children in cgroups of systemd scopes")
@pytest.mark.parametrize("warm", [False, True], ids=["cold", "warm"])
def test_a_gpu_estimator_refuses_before_its_work_or_runs_in_a_cgroup(warm):
    """GaussianTE alone on a GPU (3,000 variables, 400 samples, TE and p-values) with less host memory than it needs, in
    steps of 5 MiB from 120 MiB below the room that the bound of the runtime of its route asks (runtime_host_bound) to
    20 MiB above the room that the host plan of the call asks (gpu_host_plan), and at least to 220 MiB above the
    first: every child refuses with a ValueError before the runtime or before the work, or runs; none is ended by the
    out-of-memory killer and none refuses after its work started. A fresh process in cgroups of these limits (cold),
    and a process that ran a small GPU pipeline first, with ballast that leaves the call these rooms (warm: the
    small pipeline holds the first runtime of the process, so the call takes a later route)."""
    import child_hooks
    from tenex.inference.surrogate_testing import _charge_batches
    reason = child_hooks.cgroup_scope_reason()
    if reason:
        pytest.skip(reason)
    first = _free_gpu_run("estimator", warm, 3000, 400)
    if warm:
        low, high = first["bound"] - (120 << 20), max(first["need"], first["bound"] + (200 << 20)) + (20 << 20)
        results = _gpu_sweep("estimator", True, 3000, 400, range(max(1 << 20, low), high + 1, 5 << 20), rooms=True)
    else:
        batches = _charge_batches()
        low = first["runtime"] + batches - (120 << 20)
        high = max(first["plan"] + batches, first["runtime"] + batches + (200 << 20)) + (20 << 20)
        results = _gpu_sweep("estimator", False, 3000, 400, range(low, high + 1, 5 << 20))
    outcomes = []
    for limit, (code, out, text) in results.items():
        assert not child_hooks.killed(code), (limit, first, text)
        assert code == 0, (limit, text)
        assert out.get("outcome") in ("ran", "refused before the work"), (limit, out, text)
        outcomes.append(out["outcome"])
    assert "ran" in outcomes and "refused before the work" in outcomes, results


@pytest.mark.slow
@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="runs children in cgroups of systemd scopes")
@pytest.mark.parametrize("alpha,path,level,step", [("0.05", "auto", "float64", 0), ("1.0", "auto", "float64", 0),
                                                   ("1.0", "auto", "float32", 0), ("1.0", "auto", "float16", 0),
                                                   ("1.0", "int8_slices", "float64", 0), ("1.0", "fp64", "float64", 0),
                                                   ("1.0", "fp64_emulated", "float64", 0),
                                                   ("1.0", "fp32", "float32", 0), ("1.0", "fp32", "float16", 0),
                                                   ("1.0", "fp16", "float16", 0), ("1.0", "fp16", "float16", 8)])
def test_a_gpu_pipeline_never_refuses_after_its_scores_in_a_cgroup(alpha, path, level, step):
    """GaussianTE on a GPU with FDR(use_p_values=True) (3,000 variables, 400 samples) in the first call of a process,
    with ballast at the check of the pipeline (after the runtime of the route, before cuBLAS loads the kernels for the
    shapes of the products of the call) that leaves that check its least room plus -8 to 16 MiB: below it the call
    refuses before the work of the estimator, above it the call runs with the edges of a run without ballast;
    none refuses after the scores and none is ended by the out-of-memory killer. alpha = 1 selects every tested pair,
    so that the check of the selection after the scores plans for as many edges as the check of the pipeline. Every
    documented GEMM path and level (the fp32 and fp16 paths load more cuBLAS kernels for the shapes of their
    products), and segments of 8 samples without their standardization, which take a small input of the same
    segments."""
    import child_hooks
    reason = child_hooks.cgroup_scope_reason()
    if reason:
        pytest.skip(reason)
    if path == "fp64_emulated":
        from tenex import gaussian_te_paths
        if not gaussian_te_paths.ARCH_TABLE.get(tuple(torch.cuda.get_device_capability(0)), {}).get("emulation"):
            pytest.skip("no FP64 emulation of cuBLAS on this GPU")
    case = f"pipeline_{alpha}"
    first = _free_gpu_run(case, False, 3000, 400, path, level, step)
    for offset in (-8 << 20, -2 << 20, 1 << 20, 2 << 20, 4 << 20, 8 << 20, 16 << 20):
        done = child_hooks.run_in_scope(_GPU_SWEEP_SCRIPT, case, "cold", 3000, 400, path, level, step, 0, offset,
                                        memory_max=6 << 30, timeout=900)
        last = done.stdout.strip().splitlines()[-1] if done.stdout.strip() else ""
        out = json.loads(last) if last.startswith("{") else {}
        assert not child_hooks.killed(done.returncode), (offset, done.stdout[-600:], done.stderr[-600:])
        assert done.returncode == 0, (offset, done.stderr[-3000:])
        assert abs(out["room"] - offset) < 1 << 19, (offset, out)
        if offset < 0:
            assert out["outcome"] == "refused before the work", (offset, out)
        else:
            assert out["outcome"] == "ran" and out["edges"] == first["edges"], (offset, out)


_EDGE_SCRIPT = r"""
import gc, json, os, sys
import numpy as np, torch
import tenex as tnx
from tenex import gaussian_te as G, _hooks
from tenex._memory_plan import MemoryRefusal, host_room
from tenex.inference.surrogate_testing import _release_free_heap
os.sched_setaffinity(0, set(sorted(os.sched_getaffinity(0))[:2]))
mode, where, path, level, k = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5])
if where == "host":
    _hooks.apply({"gaussian_results": "host"})
x = np.random.default_rng(0).normal(size=(3000, 400)).astype(np.float32)
names = np.array([f"g{i}" for i in range(3000)])
est = tnx.GaussianTE(outputs=("te",), gemm_path=path, gemm_precision=level)
out = {"k": k}
kept = []
real = G.check_gpu_host


def ballast(need):
    # the room of the call need + k MiB: ballast in two parts (the page tables of the first one take memory of the
    # cgroup as well)
    gc.collect(); G.release_host_pieces(); _release_free_heap()
    target = need + (k << 20)
    kept.append(np.ones(max(0, int(host_room() - target - (32 << 20))) // 8))
    kept.append(np.ones(max(0, int(host_room() - target)) // 8))
    out.update(need=need, room=host_room())


if mode == "warm":                                  # a process that ran the route on a small call before
    small = est(tnx.ExpressionData(x[:30].copy(), variable_names=names[:30]), device="cuda")
    torch.cuda.synchronize()
    del small

    def probe(plan, what):
        if "(3,000 variables" in what:
            out["need"] = plan["need"]
            raise RuntimeError("probe")
        return real(plan, what)
    G.check_gpu_host = probe
    try:
        est(tnx.ExpressionData(x, variable_names=names), device="cuda")
    except RuntimeError:
        pass
    G.check_gpu_host = real
    ballast(out["need"])
else:                                               # the first call of a process: the ballast at its host check

    def at_check(plan, what):
        if "(3,000 variables" in what and "need" not in out:
            ballast(plan["need"])
        return real(plan, what)
    G.check_gpu_host = at_check
try:
    est(tnx.ExpressionData(x, variable_names=names), device="cuda")
    torch.cuda.synchronize()
    out["outcome"] = "ran"
except MemoryRefusal as error:
    out["outcome"] = "refused"
print(json.dumps(out), flush=True)
"""


@pytest.mark.slow
@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="runs children in cgroups of systemd scopes")
@pytest.mark.parametrize("mode", ["warm", "cold"])
@pytest.mark.parametrize("where,path,level", [("auto", "auto", "float64"), ("host", "auto", "float64"),
                                              ("auto", "fp32", "float32"), ("auto", "fp16", "float16")])
def test_a_gpu_call_runs_when_the_room_lies_just_above_its_plan(mode, where, path, level):
    """A GPU call (3,000 variables, 400 samples, TE alone, outputs on the device or on the host) whose room lies 1, 2,
    4 or 8 MiB above its host plan (gpu_host_plan; ballast takes the rest of a cgroup of 4.5 GiB) runs and is never
    ended by the out-of-memory killer: the staging and result pieces that it sizes against the available memory leave
    the kernels of its plan, its outputs and a runtime left uninitialized their memory (call_host_room), and a piece
    takes no more than its size in the page-locked allocator. In a process that ran the route on a small call before
    (warm), and in the first call of a process, whose ballast comes at its host check, after its runtime and before
    cuBLAS loads the kernels for the shapes of its products (cold)."""
    import child_hooks
    reason = child_hooks.cgroup_scope_reason()
    if reason:
        pytest.skip(reason)
    for k in (1, 2, 4, 8):
        done = child_hooks.run_in_scope(_EDGE_SCRIPT, mode, where, path, level, k, memory_max=4500 << 20,
                                        timeout=900)
        assert not child_hooks.killed(done.returncode), (k, done.stdout[-600:], done.stderr[-600:])
        assert done.returncode == 0, (k, done.stderr[-3000:])
        out = json.loads(done.stdout.strip().splitlines()[-1])
        assert abs(out["room"] - out["need"] - (k << 20)) < 1 << 19, out     # (the room of the case)
        assert out["outcome"] == "ran", out


_CPU_SWEEP_SCRIPT = r"""
import json, os, sys
os.sched_setaffinity(0, set(sorted(os.sched_getaffinity(0))[:2]))
import numpy as np
import tenex as tnx
from tenex import gaussian_te
from tenex._memory_plan import MemoryRefusal
out = {}
real_runtime = gaussian_te.check_runtime_room
def runtime(device, *args, **kwargs):
    if "runtime" not in out:
        out["runtime"] = cgroup_current() + gaussian_te.runtime_host_bound(device, *args, **kwargs)
    return real_runtime(device, *args, **kwargs)
gaussian_te.check_runtime_room = runtime
x = np.random.default_rng(0).normal(size=(60, 400)).astype(np.float32)
try:
    tnx.GaussianTE(outputs=("te",))(x, device="cpu")
    out["outcome"] = "ran"
except MemoryRefusal as error:
    out["outcome"] = "refused"
print(json.dumps(out), flush=True)
"""


@pytest.mark.slow
@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="runs children in cgroups of systemd scopes")
def test_a_cpu_call_refuses_or_runs_in_a_cgroup():
    """GaussianTE alone on the CPU (60 variables, 400 samples, TE alone, a process bound to 2 CPUs) in cgroups whose
    limits run, in steps of 1 MiB, from 10 MiB below the limit at which the room holds the bound of the runtime of the
    CPU route (runtime_host_bound) to 20 MiB above it: every child refuses with a ValueError or runs, and none is ended
    by the out-of-memory killer, neither in the initialization of the route nor in the exact filter."""
    import child_hooks
    reason = child_hooks.cgroup_scope_reason()
    if reason:
        pytest.skip(reason)
    free = child_hooks.run_in_scope(_CPU_SWEEP_SCRIPT, timeout=900)
    assert free.returncode == 0, free.stderr[-3000:]
    edge = json.loads(free.stdout.strip().splitlines()[-1])["runtime"]
    outcomes = []
    for limit in range(edge - (10 << 20), edge + (21 << 20), 1 << 20):
        done = child_hooks.run_in_scope(_CPU_SWEEP_SCRIPT, memory_max=limit, timeout=900)
        assert not child_hooks.killed(done.returncode), (limit, edge, done.stdout[-600:], done.stderr[-600:])
        assert done.returncode == 0, (limit, done.stderr[-3000:])
        outcomes.append(json.loads(done.stdout.strip().splitlines()[-1])["outcome"])
    assert "ran" in outcomes and "refused" in outcomes, outcomes

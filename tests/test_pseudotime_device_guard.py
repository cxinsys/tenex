"""The device of a pseudotime call is the device of its data, whatever the current CUDA device of the caller: DPT
(with the default automatic subspace of eigensolver="lanczos", whose retries test their convergence after each run),
PAGA with its DPT, Slingshot (its plans query the workspaces of their device kernels before the steps set their own
guards) and the diagnostic entries of the Slingshot projection and smoothing spline, and the test helpers of the native
pipeline that take a device. In a fresh process whose current device is 0, every call on cuda:1 gives the bits of the
same call on cuda:0, leaves the current device at 0 and creates no context on GPU 0."""
import json

import pytest
import torch

import child_hooks

pytestmark = [pytest.mark.cuda, pytest.mark.two_gpu,
              pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < 2,
                                 reason="needs two GPUs")]

_SCRIPT = r"""
import ctypes, hashlib, json
import numpy as np, torch
import tenex as tnx
from tenex.kernels import _loader
from tenex.pseudotime._ext import ext

libcuda = ctypes.CDLL("libcuda.so.1")
libcuda.cuInit(0)
def context_on(ordinal):
    handle, flags, active = ctypes.c_int(), ctypes.c_uint(), ctypes.c_int()
    libcuda.cuDeviceGet(ctypes.byref(handle), ordinal)
    libcuda.cuDevicePrimaryCtxGetState(handle, ctypes.byref(flags), ctypes.byref(active))
    return int(active.value)

def digest(value):
    if isinstance(value, (tuple, list)):
        return [digest(v) for v in value]
    if isinstance(value, dict):
        return {k: digest(v) for k, v in sorted(value.items()) if isinstance(v, torch.Tensor)}
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu()
        if value.layout != torch.strided:
            value = value.to_dense()
        return hashlib.sha256(np.ascontiguousarray(value.numpy()).tobytes()).hexdigest()[:16]
    return None

rng = np.random.default_rng(1)
n, dims = 600, 10
t = rng.uniform(0, 1, n)
branch = rng.integers(0, 3, n)
directions = rng.normal(size=(3, dims))
directions /= np.linalg.norm(directions, axis=1, keepdims=True)
x = (10 * t)[:, None] * directions[branch] + rng.normal(scale=0.3, size=(n, dims))
clusters = 1 + 3 * branch + np.minimum((3 * t).astype(np.int64), 2)
root = int(np.argmin(t))
curve = np.cumsum(rng.normal(size=(30, 2)), axis=0)
lam = np.sort(rng.uniform(0, 10, 200))
y = np.column_stack([np.sin(lam), np.cos(lam)]) + rng.normal(scale=0.1, size=(200, 2))
weights = rng.uniform(0.5, 1.0, 200)

def calls(device):
    out = {}
    data = torch.as_tensor(x, device=device)
    out["dpt_lanczos"] = tnx.pseudotime.dpt(data, root, device=device, eigensolver="lanczos")
    out["dpt_native"] = tnx.pseudotime.dpt(data, root, device=device)
    out["paga_lanczos"] = tnx.pseudotime.paga(data, clusters, root, device=device, eigensolver="lanczos",
                                              return_details=True)
    out["slingshot"] = tnx.pseudotime.slingshot(data[:, :5], clusters, start_cluster=1, device=device)
    native = ext("cuda")
    out["project"] = native.slingshot_project_native(torch.as_tensor(x[:, :2], device=device),
                                                     torch.as_tensor(curve, device=device), 2.0)
    out["spline"] = native.slingshot_smoothing_spline_native(torch.as_tensor(lam, device=device),
                                                             torch.as_tensor(y, device=device),
                                                             torch.as_tensor(weights, device=device))
    return out

# (the current device stays the default 0; torch.cuda.set_device would create its context)
result = {"current_before": torch.cuda.current_device(), "context_0_before": context_on(0)}
first = calls(torch.device("cuda:1"))
pipeline = _loader.load_compiled("native_pipeline")
result["binning_bytes"] = int(pipeline.binning_bytes(200, 500, 200, device=1))
result["plannable_bytes"] = int(pipeline.plannable_bytes(device=1)) > 0
pipeline._call_held_probe_begin(1 << 20, device=1)
result["held"] = int(pipeline._call_held_probe_read(device=1))
result["retry"] = pipeline.retry_harness([(1, 512, 0)])[1]
result["current_after"] = torch.cuda.current_device()
result["context_0_after"] = context_on(0)
result["context_1_after"] = context_on(1)
second = calls(torch.device("cuda:0"))
result["same"] = {name: digest(first[name]) == digest(second[name]) for name in first}
cpu = calls(torch.device("cpu"))
result["same_cpu"] = {name: digest(first[name]) == digest(cpu[name]) for name in ("dpt_native", "project", "spline")}
print(json.dumps(result))
"""


def test_calls_on_the_second_gpu_keep_to_its_device():
    result = child_hooks.run(_SCRIPT, timeout=1800)
    assert result.returncode == 0, result.stderr[-4000:]
    out = json.loads(result.stdout.strip().splitlines()[-1])
    assert out["current_before"] == 0 and out["context_0_before"] == 0, out
    assert out["current_after"] == 0, out
    assert out["context_0_after"] == 0 and out["context_1_after"] == 1, out
    assert all(out["same"].values()), out
    assert all(out["same_cpu"].values()), out
    assert out["binning_bytes"] > 0 and out["plannable_bytes"] and out["held"] >= 1 << 20, out
    assert out["retry"] == "returned", out


_DEFAULT_DEVICE_SCRIPT = r"""
import json
import torch
from tenex.kernels import _loader

pipeline = _loader.load_compiled("native_pipeline")
# calls on cuda:1 whose guards restore device 0 of PyTorch without a context there (the CUDA runtime stays on GPU 1);
# GPU 1 keeps 2 GiB free, so that its plans differ from those of GPU 0 by most of the device
free = torch.cuda.mem_get_info(1)[0]
held = torch.empty(max(0, free - (2 << 30)), dtype=torch.uint8, device="cuda:1")
result = {"current": torch.cuda.current_device()}
result["default"] = int(pipeline.plannable_bytes())
result["zero"] = int(pipeline.plannable_bytes(device=0))
result["one"] = int(pipeline.plannable_bytes(device=1))
result["binning_default"] = int(pipeline.binning_bytes(200, 500, 200))
result["binning_zero"] = int(pipeline.binning_bytes(200, 500, 200, device=0))
result["current_after"] = torch.cuda.current_device()
print(json.dumps(result))
"""


def test_helpers_without_a_device_take_the_current_device_of_pytorch():
    """A helper binding of the native pipeline called without a device (-1) plans on the current device of PyTorch,
    also after a call on cuda:1 left the CUDA runtime on GPU 1 (its guard restored device 0, which had no context, so
    PyTorch skipped cudaSetDevice): GPU 1 keeps 2 GiB free, and the default plan is that of GPU 0."""
    result = child_hooks.run(_DEFAULT_DEVICE_SCRIPT, timeout=600)
    assert result.returncode == 0, result.stderr[-4000:]
    out = json.loads(result.stdout.strip().splitlines()[-1])
    assert out["current"] == 0 and out["current_after"] == 0, out
    assert out["one"] < out["zero"] // 2, out
    assert abs(out["default"] - out["zero"]) < abs(out["default"] - out["one"]), out
    assert out["binning_default"] == out["binning_zero"], out

"""The DPT normalization on CUDA must not copy cell-scale data to the host."""
import numpy as np
import pytest
import torch

from tenex.pseudotime._ext import ext

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _trace_copies(call, tmp_path):
    import json
    from torch.profiler import ProfilerActivity, profile
    call()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        call()
        torch.cuda.synchronize()
    trace = tmp_path / "trace.json"
    prof.export_chrome_trace(str(trace))
    events = json.loads(trace.read_text())["traceEvents"]
    if not any(e.get("cat") == "kernel" for e in events):
        pytest.skip("the profiler records no CUDA activity here")
    return [(e["name"], int(e.get("args", {}).get("bytes", 0)))
            for e in events if e.get("cat") == "gpu_memcpy"]


@pytest.mark.filterwarnings("ignore:.*Profiler clears events:UserWarning")
def test_dpt_cuda_normalization_stays_on_device(tmp_path):
    rng = np.random.default_rng(4)
    evals = torch.tensor(np.r_[1.0, np.linspace(0.99, 0.5, 9)], dtype=torch.float32, device="cuda")
    evecs = torch.as_tensor(rng.normal(size=(3000, 10)).astype(np.float32), device="cuda")
    labels = torch.empty(0, dtype=torch.int64, device="cuda")
    cpu = ext().dpt(evals.cpu(), evecs.cpu(), 5, labels.cpu())
    cuda = ext().dpt(evals, evecs, 5, labels)
    assert torch.equal(cpu.view(torch.int32), cuda.cpu().view(torch.int32))
    copies = _trace_copies(lambda: ext().dpt(evals, evecs, 5, labels), tmp_path)
    assert not [size for name, size in copies if "DtoH" in name]

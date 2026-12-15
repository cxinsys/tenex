"""Exact scikit-learn neighbors at the OpenBLAS SkylakeX chunk tails.

scikit-learn ArgKmin forms -2 X_c Y_c^T with OpenBLAS dgemm. On the SkylakeX
kernels the last rows of a large last chunk and the small-matrix kernel
accumulate the dot products in other orders than the sequential FMA chain;
TENEX models them from the chunk position of each pair. Float64 inputs show
the raw distance bits, and duplicated cells show the tie order.

TENEX computes with its fixed profile (the SkylakeX order) on every CPU. The
reference runs in a child process whose SciPy OpenBLAS is pinned to the
SkylakeX kernels (OPENBLAS_CORETYPE=SkylakeX; OpenBLAS otherwise picks the
kernels of the CPU, so that the claim would be checked only where it picks
SkylakeX), on any CPU with AVX-512. The tied distances are ordered by the final
sort of the installed scikit-learn: the introsort of scikit-learn >= 1.9
(sort_variant 1, the default of TENEX) or the quicksort of earlier versions (0).
"""
import json
import os
import re
import subprocess
import sys

import numpy as np
import pytest
import torch

tp = pytest.importorskip("tenex.pseudotime")

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])

# The instructions of the SkylakeX kernels of OpenBLAS (AVX-512 F, CD, BW, DQ and VL).
_AVX512 = ("avx512f", "avx512cd", "avx512bw", "avx512dq", "avx512vl")

_REFERENCE = r"""
import json
import sys

import numpy as np
from sklearn.metrics._pairwise_distances_reduction import ArgKmin
from threadpoolctl import threadpool_info
from threadpoolctl import threadpool_limits
X = np.load(sys.argv[1])
k = int(sys.argv[2])
cores = sorted({(info.get("architecture") or "").lower() for info in threadpool_info()
                if info.get("internal_api") == "openblas" and "scipy" in info.get("filepath", "")})
with threadpool_limits(limits=1):
    ref_d, ref_i = ArgKmin.compute(X, X, k=k, metric="euclidean", strategy="parallel_on_X",
                                   return_distance=True, chunk_size=256)
np.savez(sys.argv[3], d=ref_d, i=ref_i)
print(json.dumps(cores))
"""


def _cpu_has_avx512():
    try:
        with open("/proc/cpuinfo") as cpuinfo:
            flags = next((line.split(":", 1)[1].split() for line in cpuinfo if line.startswith("flags")), [])
    except OSError:
        return False
    return all(flag in flags for flag in _AVX512)


def _sort_variant():
    """The final sort of the installed scikit-learn (see the module docstring)."""
    import sklearn
    major, minor = (int(part) for part in re.match(r"(\d+)\.(\d+)", sklearn.__version__).groups())
    return 1 if (major, minor) >= (1, 9) else 0


def _reference(X, k, tmp_path):
    """ArgKmin of X against itself with one thread, chunks of 256 rows and the SciPy OpenBLAS pinned to the
    SkylakeX kernels, in a child process (OpenBLAS reads its core type when it loads)."""
    np.save(tmp_path / "x.npy", X)
    env = dict(os.environ, OPENBLAS_CORETYPE="SkylakeX", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    out = subprocess.run([sys.executable, "-c", _REFERENCE, str(tmp_path / "x.npy"), str(k),
                          str(tmp_path / "ref.npz")], capture_output=True, text=True, timeout=600, env=env)
    assert out.returncode == 0, out.stderr[-3000:]
    cores = json.loads(out.stdout.strip().splitlines()[-1])
    assert cores == ["skylakex"], cores                 # the pin took effect
    ref = np.load(tmp_path / "ref.npz")
    return ref["d"], ref["i"]


def _data(n, d, dtype, seed):
    rng = np.random.default_rng(seed)
    n_base = n - n // 10
    s = np.sort(rng.uniform(0, 1, n_base))
    base = np.stack([s, np.sin(6 * s), s ** 2, np.cos(3 * s)], 1) @ rng.normal(size=(4, d))
    base = base + rng.normal(scale=0.05, size=(n_base, d))
    x = np.concatenate([base, base[rng.choice(n_base, n - n_base)]])
    return x[rng.permutation(n)].astype(dtype)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("n,d,dtype", [(30, 50, np.float64), (455, 50, np.float64), (455, 50, np.float32),
                                       (515, 50, np.float64), (771, 33, np.float64)])
def test_neighbors_match_argkmin_at_chunk_tails(device, n, d, dtype, tmp_path):
    if not _cpu_has_avx512():
        pytest.skip("the SkylakeX kernels of OpenBLAS need AVX-512 (F, CD, BW, DQ, VL)")
    pytest.importorskip("sklearn.metrics._pairwise_distances_reduction")
    pytest.importorskip("threadpoolctl")
    pytest.importorskip("scipy.linalg")

    X = _data(n, d, dtype, seed=n + d)
    k = min(16, n)
    ref_d, ref_i = _reference(X, k, tmp_path)
    idx, _, dist64 = tp._knn.scanpy_neighbors64(X, k - 1 if k < n else n - 1, device=device,
                                                n_threads=1, chunk_size=256, strategy="parallel_on_X",
                                                sort_variant=_sort_variant())
    idx = idx.cpu().numpy()
    dist64 = dist64.cpu().numpy()
    kk = idx.shape[1]
    assert np.array_equal(idx, ref_i[:, :kk])
    # Scanpy sets the distance of each cell to itself to zero
    ref = ref_d[:, :kk].copy()
    ref[idx == np.arange(n)[:, None]] = 0.0
    assert np.array_equal(dist64.view(np.uint64), ref.view(np.uint64))

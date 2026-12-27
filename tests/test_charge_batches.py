"""The charge batches that a check of the host memory leaves for the CPUs (surrogate_testing._charge_batches and its two
native copies, native_pipeline_cuda.cu and trajectory/common/host_memory.h): one batch of 64 pages for each CPU on
which the process can run, the smallest of the configured CPUs, the online CPUs, the CPUs of its affinity mask and
those of the cpuset of its cgroup. A container or a process bound to a few CPUs runs on fewer CPUs than the host
configures, and each batch that a check leaves takes memory (16 MiB a check for 64 CPUs, 512 MiB for 128 CPUs with
64 KiB pages)."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tenex.inference import surrogate_testing

ROOT = Path(__file__).resolve().parents[1]
CSRC = ROOT / "tenex" / "csrc"
AFFINITY = hasattr(os, "sched_setaffinity") and hasattr(os, "sched_getaffinity")


def _two_cpus():
    allowed = sorted(os.sched_getaffinity(0))
    if len(allowed) < 3:
        pytest.skip("needs three CPUs in the affinity mask of the test")
    return set(allowed[:2])


def test_cpu_lists_and_the_cpuset_of_the_cgroup(tmp_path):
    """The CPU lists of the kernel ("0-3,8,10-11") and the cpuset of the cgroup of a process, from the files of
    cgroup v2 (cpuset.cpus.effective) and of the cpuset controller of cgroup v1 (cpuset.effective_cpus)."""
    count = surrogate_testing._cpu_list_count
    assert count("0-3,8,10-11\n") == 7 and count("5") == 1 and count("") is None and count("3-1") is None
    assert count("x") is None and count("1,,2") == 2
    root = tmp_path / "root"
    (root / "a" / "b").mkdir(parents=True)
    (root / "a" / "b" / "cpuset.cpus.effective").write_text("0-2,5\n")
    proc = tmp_path / "cgroup"
    proc.write_text("0::/a/b\n")
    assert surrogate_testing._cgroup_cpus(str(proc), str(root)) == 4
    (root / "cpuset" / "c").mkdir(parents=True)
    (root / "cpuset" / "c" / "cpuset.effective_cpus").write_text("6-7\n")
    proc.write_text("4:memory:/x\n3:cpuset,cpu:/c\n")
    assert surrogate_testing._cgroup_cpus(str(proc), str(root)) == 2
    proc.write_text("4:memory:/x\n")
    assert surrogate_testing._cgroup_cpus(str(proc), str(root)) is None


@pytest.mark.skipif(not AFFINITY, reason="needs the affinity mask of the process")
def test_a_cpuset_narrower_than_the_affinity_mask_bounds_the_batches(monkeypatch):
    """A cpuset of the cgroup that allows fewer CPUs than the affinity mask of the process (a container whose cpuset is
    narrower than the mask that its processes inherit) bounds the usable CPUs, and the charge batches with them."""
    if len(os.sched_getaffinity(0)) < 2:
        pytest.skip("needs two CPUs in the affinity mask of the test")
    monkeypatch.setattr(surrogate_testing, "_cgroup_cpus", lambda *args, **kwargs: 1)
    assert surrogate_testing._usable_cpus() == 1
    page = os.sysconf("SC_PAGE_SIZE")
    assert surrogate_testing._charge_batches() == surrogate_testing._MEMCG_CHARGE_BATCH * page


_CHILD = r"""
import json, os, sys
from tenex.inference import surrogate_testing as S
os.sched_setaffinity(0, {int(c) for c in sys.argv[1].split(",")})
root, proc = sys.argv[2], sys.argv[3]
out = {"cpus": S._usable_cpus(), "batches": S._charge_batches(), "room": S._cgroup_room_bytes(proc, root),
       "page": os.sysconf("SC_PAGE_SIZE")}
try:
    from tenex.kernels._loader import load_compiled
    out["native_room"] = load_compiled("native_pipeline").cgroup_room(proc, root)
except Exception as error:                      # (a build without the native pipeline)
    out["native_error"] = str(error)[:200]
print(json.dumps(out))
"""


@pytest.mark.skipif(not AFFINITY, reason="needs the affinity mask of the process")
def test_the_batches_count_the_cpus_of_the_affinity_of_the_process(tmp_path):
    """A process bound to two CPUs leaves one batch for each of the two in the room of its cgroup limit, in Python and
    in the native copy of the native pipeline (the same room for the same files), not one for each CPU that the host
    configures."""
    import child_hooks
    cpus = _two_cpus()
    root = tmp_path / "root"
    (root / "job").mkdir(parents=True)
    (root / "job" / "memory.max").write_text(str(4 << 30) + "\n")
    (root / "job" / "memory.current").write_text(str(1 << 30) + "\n")
    (root / "job" / "memory.stat").write_text("active_file 1000\ninactive_file 2000\nfile_dirty 0\nfile_writeback 0\n")
    proc = tmp_path / "cgroup"
    proc.write_text("0::/job\n")
    done = child_hooks.run(_CHILD, ",".join(str(c) for c in sorted(cpus)), str(root), str(proc), timeout=300)
    assert done.returncode == 0, done.stderr[-3000:]
    out = json.loads(done.stdout.strip().splitlines()[-1])
    batch = 64 * out["page"]
    assert out["cpus"] == 2 and out["batches"] == 2 * batch, out
    assert out["room"] == (4 << 30) - ((1 << 30) - 3000) - 2 * batch, out
    if "native_room" in out:
        assert out["native_room"] == out["room"], out


_HOST_MEMORY_CHECK = r"""
#include "trajectory/common/host_memory.h"
#include <cstdio>
int main() {
    namespace d = tnx_traj::host_memory::detail;
    std::printf("%lld %lld %lld\n", (long long)d::usable_cpus(), (long long)d::charge_batches(),
                (long long)d::cpu_list_count("0-3,8,10-11"));
    return 0;
}
"""


@pytest.mark.source_tree
@pytest.mark.skipif(not AFFINITY or not sys.platform.startswith("linux"), reason="needs the affinity mask of Linux")
def test_the_trajectory_copy_counts_the_cpus_of_the_affinity_of_the_process(tmp_path):
    """The header-only copy of the trajectory stages (host_memory.h) counts the CPUs of the affinity mask of a process
    bound to two CPUs: two batches."""
    compiler = os.environ.get("CXX") or shutil.which("c++") or shutil.which("g++")
    if compiler is None or not (CSRC / "trajectory" / "common" / "host_memory.h").is_file():
        pytest.skip("no C++ compiler or no source tree")
    cpus = _two_cpus()
    source = tmp_path / "check.cpp"
    source.write_text(_HOST_MEMORY_CHECK)
    target = tmp_path / "check"
    # (the system linker first, as the other compiled checks)
    environment = dict(os.environ, PATH=os.defpath + os.pathsep + os.environ.get("PATH", ""))
    build = subprocess.run([compiler, "-std=c++17", "-O1", "-I", str(CSRC), str(source), "-o", str(target)],
                           env=environment, capture_output=True, text=True, timeout=600)
    assert build.returncode == 0, build.stderr[-4000:]
    run = subprocess.run([str(target)], capture_output=True, text=True, timeout=60,
                         preexec_fn=lambda: os.sched_setaffinity(0, cpus))
    assert run.returncode == 0, run.stderr
    usable, batches, listed = (int(v) for v in run.stdout.split())
    assert usable == 2 and batches == 2 * 64 * os.sysconf("SC_PAGE_SIZE") and listed == 7, run.stdout

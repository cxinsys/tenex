"""The rare paths of the host pool of the package (tenex/csrc/host_pool.h), each in a process of its own of
tests/native/host_pool_paths_test.cpp:

- the CPU quota of the cgroup of the process and of its ancestors bounds the workers (cgroup v2 and v1), so that a
  process under systemd-run --scope -p CPUQuota=300% starts no more workers than its quota allows;
- a std::bad_alloc in a loop after the pool took ended workers out of its list leaves no joinable thread to destroy
  (the process does not end in std::terminate);
- drain_host_pool() from a body on a worker of the pool returns -1 at once instead of waiting for itself;
- a fork while another thread is inside a counted start of a worker: the child counts as joined exactly the workers
  that its hooks counted as started, including a start that was counted but not yet listed;
- HostPool::fail_start_at(k) on a pool without module hooks makes its k-th start of a worker fail: the loop runs on
  the workers that did start, no start is tried for 10 s, and the starts go on after that;
- two threads that fork at once each give back the lock that their own fork took, so that the later forks and the
  drain do not hang."""
import os
import shutil
import subprocess
from pathlib import Path

import pytest

import tenex

ROOT = Path(__file__).resolve().parents[1]
CSRC = Path(tenex.__file__).resolve().parent / "csrc"


@pytest.fixture(scope="module")
def program(tmp_path_factory):
    compiler = os.environ.get("CXX") or shutil.which("c++") or shutil.which("g++")
    if compiler is None:
        pytest.skip("no C++ compiler available")
    target = tmp_path_factory.mktemp("host_pool") / "host_pool_paths_test"
    # System tools first, as for the other native tests: some environments put a
    # linker first in PATH that does not match the system C library.
    build = subprocess.run([compiler, "-std=c++17", "-O1", "-pthread", "-I", str(CSRC),
                            str(ROOT / "tests" / "native" / "host_pool_paths_test.cpp"), "-o", str(target)],
                           capture_output=True, text=True, timeout=600,
                           env=dict(os.environ, PATH=os.defpath + os.pathsep + os.environ.get("PATH", "")))
    assert build.returncode == 0, build.stderr
    return target


def _run(program, *arguments, timeout=120):
    return subprocess.run([str(program), *arguments], capture_output=True, text=True, timeout=timeout)


def _files(root, files):
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)


def _limit(program, root, self_text, files):
    _files(root / "mount", files)
    (root / "self").write_text(self_text)
    out = _run(program, "cgroup", str(root / "self"), str(root / "mount"))
    assert out.returncode == 0, out.stdout + out.stderr
    return int(out.stdout.split()[1])


def test_the_cpu_quota_of_the_cgroup_of_the_process_and_its_ancestors_bounds_the_workers(program, tmp_path):
    # cgroup v2: the quota of the process's own cgroup, of an ancestor (a slice that holds the limit of its scopes),
    # the fewest of both, and none (the root has no cpu.max)
    v2 = {"cgroup.controllers": "cpu io memory\n"}
    assert _limit(program, tmp_path / "own", "0::/a/b\n", {**v2, "a/cpu.max": "max 100000\n",
                                                            "a/b/cpu.max": "300000 100000\n"}) == 3
    assert _limit(program, tmp_path / "ancestor", "0::/a/b\n", {**v2, "a/cpu.max": "200000 100000\n",
                                                                 "a/b/cpu.max": "max 100000\n"}) == 2
    assert _limit(program, tmp_path / "both", "0::/a/b\n", {**v2, "a/cpu.max": "250000 100000\n",
                                                             "a/b/cpu.max": "400000 100000\n"}) == 3
    assert _limit(program, tmp_path / "none", "0::/\n", v2) == -1
    # cgroup v1: the hierarchy of the cpu controller (a comma list of controllers), its quota and period
    v1 = {"cpu/cpu.cfs_period_us": "100000\n", "cpu/cpu.cfs_quota_us": "-1\n",
          "cpu/job/cpu.cfs_quota_us": "150000\n", "cpu/job/cpu.cfs_period_us": "100000\n"}
    assert _limit(program, tmp_path / "v1", "5:memory:/other\n4:cpu,cpuacct:/job\n", v1) == 2
    assert _limit(program, tmp_path / "v1_none", "4:cpu,cpuacct:/\n", v1) == -1
    # the process itself, in a scope of three CPUs where systemd runs scopes of the user
    runner = shutil.which("systemd-run")
    if runner is not None:
        scoped = subprocess.run([runner, "--user", "--scope", "--quiet", "-p", "CPUQuota=300%", str(program),
                                 "cgroup", "/proc/self/cgroup", "/sys/fs/cgroup"],
                                capture_output=True, text=True, timeout=120)
        if scoped.returncode == 0:
            limit, usable = int(scoped.stdout.split()[1]), int(scoped.stdout.split()[3])
            assert limit == 3 and usable <= 3, scoped.stdout


def test_a_bad_alloc_after_ended_workers_were_taken_out_leaves_the_process_running(program):
    out = _run(program, "bad_alloc")
    assert out.returncode == 0, (out.returncode, out.stdout, out.stderr)
    outcome = out.stdout.split()
    assert outcome[0] == "outcome" and outcome[1] in ("ran", "bad_alloc"), out.stdout


def test_drain_from_a_body_on_a_worker_returns_at_once(program):
    out = _run(program, "drain", timeout=60)
    assert out.returncode == 0, (out.returncode, out.stdout, out.stderr)
    calls, on_worker = int(out.stdout.split()[1]), int(out.stdout.split()[3])
    assert calls >= 2 and on_worker == calls - 1, out.stdout     # (the calling thread drains, each worker returns -1)


def test_a_child_of_a_fork_inside_a_counted_start_counts_every_started_worker_as_joined(program):
    out = _run(program, "fork")
    assert out.returncode == 0, (out.returncode, out.stdout, out.stderr)


def test_a_failed_start_of_a_pool_without_hooks_leaves_the_loop_on_the_workers_that_started(program):
    out = _run(program, "fail_start", "3")
    assert out.returncode == 0, (out.returncode, out.stdout, out.stderr)
    first, later, usable, starts = (int(out.stdout.split()[k]) for k in (1, 3, 5, 7))
    assert starts == 3 and first == 3, out.stdout               # (two workers and the caller)
    assert later == min(6, max(usable, 2)), out.stdout          # (the starts go on after 10 s)


def test_two_threads_that_fork_at_once_each_give_back_the_lock_of_their_fork(program):
    # (3 threads x 2,000 forks under alarm(60) in the program: a fork that keeps the lock hangs a later fork or the
    # drain, and SIGALRM then ends the program)
    out = _run(program, "forkrace", "2000", "3", timeout=120)
    assert out.returncode == 0, (out.returncode, out.stdout, out.stderr)

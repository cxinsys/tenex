"""Developer and test switches (tenex._hooks) for a child Python process of a test.

run(script, *args, hooks=None, ...) runs ``python -c script *args`` with the hooks of the test process and ``hooks`` on
top, through the one mechanism of the tests (exclusive_gpu.child_code: the preamble applies the values when the child
imports tenex._hooks). The key ``fail_thread_start`` (n) makes the n-th thread start of each pseudotime extension fail
(its setter fail_thread_start_at). The folder that holds the
tenex of the test session (the installed package, or a source tree with built extensions) and the folder of the tests
go first on PYTHONPATH, and the child does not put its working folder on the import path (PYTHONSAFEPATH; on Python
3.10, which does not read it, the child starts in the folder of the tests unless the caller gives a working folder),
so that the child imports the same tenex as the test session also when the tests run from a source checkout.
"""
import os
import subprocess
import sys
from pathlib import Path

from exclusive_gpu import TESTS
from exclusive_gpu import child_code


def _session_root() -> str:
    """The folder that holds the tenex package imported by the test session."""
    import tenex
    return str(Path(tenex.__file__).resolve().parents[1])

_FAIL_THREAD_START = '''
from tenex.pseudotime._ext import ext as _child_ext
_child_ext("cpu").fail_thread_start_at(%d)
import torch as _child_torch
if _child_torch.cuda.is_available():
    _child_ext("cuda").fail_thread_start_at(%d)
'''


def arguments(script, *args, hooks=None):
    """The command line of the child: the interpreter, -c, the preamble of the hooks with ``script``, the arguments."""
    values = dict(hooks or {})
    fail = values.pop("fail_thread_start", None)
    prologue = _FAIL_THREAD_START % (int(fail), int(fail)) if fail else ""
    return [sys.executable, "-c", child_code(prologue + script, values), *[str(arg) for arg in args]]


def environment(env=None):
    """The environment of the child: that of the test with ``env``, the folder of the tenex of the test session and the
    tests first on its PYTHONPATH, and no working folder on its import path."""
    merged = dict(os.environ, **(env or {}))
    merged["PYTHONPATH"] = os.pathsep.join(item for item in (_session_root(), TESTS, merged.get("PYTHONPATH")) if item)
    merged["PYTHONSAFEPATH"] = "1"
    return merged


def _working_folder(kwargs):
    """Python 3.10 puts the working folder of a ``python -c`` child first on its import path (it does not read
    PYTHONSAFEPATH): the child starts in the folder of the tests, which holds no tenex, unless a folder is given."""
    if sys.version_info < (3, 11) and kwargs.get("cwd") is None:
        kwargs["cwd"] = TESTS
    return kwargs


def run(script, *args, hooks=None, env=None, **kwargs):
    """subprocess.run of the child (capture_output and text unless given)."""
    kwargs.setdefault("capture_output", True)
    kwargs.setdefault("text", True)
    return subprocess.run(arguments(script, *args, hooks=hooks), env=environment(env), **_working_folder(kwargs))


def popen(script, *args, hooks=None, env=None, **kwargs):
    """subprocess.Popen of the child."""
    return subprocess.Popen(arguments(script, *args, hooks=hooks), env=environment(env), **_working_folder(kwargs))


# The peak of a child in a cgroup of its own. VmHWM and statm of /proc are per-CPU counters that the kernel reports
# approximately (on a host of many CPUs a peak reads several MB low), so the tests of memory plans run the child in a
# transient systemd scope and read the counters of its cgroup v2 (memory.current, and memory.peak with a reset of each
# open file, Linux 6.12 and later), which are exact. CGROUP_PEAK is the code that the child imports for that.
CGROUP_PEAK = r'''
import os as _cg_os
_cg_path = "/sys/fs/cgroup" + open("/proc/self/cgroup").read().strip().split("::")[-1]

def cgroup_current():
    """The memory of the cgroup of this process (bytes, exact)."""
    return int(open(_cg_path + "/memory.current").read())

class CgroupPeak:
    """The peak of the cgroup above its memory at the start of the block (bytes, exact): memory.peak reset for this
    open file (Linux 6.12 and later)."""
    def __enter__(self):
        self._file = open(_cg_path + "/memory.peak", "r+")
        self.base = cgroup_current()
        self._file.write("reset\n")
        self._file.flush()
        return self
    def reset(self):
        """Starts the peak again from the memory now."""
        self.base = cgroup_current()
        self._file.write("reset\n")
        self._file.flush()
    def read(self):
        self._file.seek(0)
        return int(self._file.read().split()[0]) - self.base
    def __exit__(self, *args):
        self.value = self.read()
        self._file.close()
'''

_SCOPE_CHECKED = None


def cgroup_scope_reason():
    """None when a child can run in a transient systemd scope of the user with a memory limit and a resettable
    memory.peak (cgroup v2, Linux 6.12 and later), else the reason why not (the tests skip)."""
    global _SCOPE_CHECKED
    if _SCOPE_CHECKED is None:
        check = ("import sys\np = '/sys/fs/cgroup' + open('/proc/self/cgroup').read().strip().split('::')[-1]\n"
                 "f = open(p + '/memory.peak', 'r+'); f.write('reset\\n'); f.flush(); print('ok')\n")
        try:
            done = subprocess.run(["systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=1G", "-p",
                                   "MemorySwapMax=0", sys.executable, "-c", check], capture_output=True, text=True,
                                  timeout=60)
            _SCOPE_CHECKED = "" if done.returncode == 0 and done.stdout.strip() == "ok" else (
                "no transient systemd scope with a resettable memory.peak: " + (done.stderr or done.stdout)[-300:])
        except (OSError, subprocess.SubprocessError) as error:
            _SCOPE_CHECKED = f"no transient systemd scope: {error}"
    return _SCOPE_CHECKED or None


def run_in_scope(script, *args, memory_max=None, hooks=None, env=None, **kwargs):
    """run() of the child in a transient systemd scope of the user (its own cgroup v2), with the memory limit
    ``memory_max`` bytes (no swap) when given; the script can use CGROUP_PEAK. The return code of a child that the
    out-of-memory killer ended is 137 or -9."""
    command = ["systemd-run", "--user", "--scope", "-q"]
    if memory_max is not None:
        command += ["-p", f"MemoryMax={int(memory_max)}", "-p", "MemorySwapMax=0"]
    kwargs.setdefault("capture_output", True)
    kwargs.setdefault("text", True)
    return subprocess.run(command + arguments(CGROUP_PEAK + script, *args, hooks=hooks), env=environment(env),
                          **_working_folder(kwargs))


def killed(code) -> bool:
    """Whether the out-of-memory killer (SIGKILL) ended the child of run_in_scope (its return code)."""
    return code in (137, -9)

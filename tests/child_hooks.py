"""Developer and test switches (tenex._hooks) for a child Python process of a test, in place of the TENEX_* and TNX_*
variables that the children read before.

run(script, *args, hooks=None, ...) runs ``python -c script *args`` with the hooks of the test process and ``hooks`` on
top, through the one mechanism of the tests (exclusive_gpu.child_code: the preamble applies the values when the child
imports tenex._hooks). The key ``fail_thread_start`` (n) makes the n-th thread start of each pseudotime extension fail
(its setter fail_thread_start_at), as the former variable of the thread-start failure did. The repository root and
the folder of the tests go first on PYTHONPATH, so that the child imports the tenex of the test session.
"""
import os
import subprocess
import sys
from pathlib import Path

from exclusive_gpu import TESTS
from exclusive_gpu import child_code

ROOT = str(Path(__file__).resolve().parents[1])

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
    """The environment of the child: that of the test with ``env``, the repository root and the tests first on its
    PYTHONPATH."""
    merged = dict(os.environ, **(env or {}))
    merged["PYTHONPATH"] = os.pathsep.join(item for item in (ROOT, TESTS, merged.get("PYTHONPATH")) if item)
    return merged


def run(script, *args, hooks=None, env=None, **kwargs):
    """subprocess.run of the child (capture_output and text unless given)."""
    kwargs.setdefault("capture_output", True)
    kwargs.setdefault("text", True)
    return subprocess.run(arguments(script, *args, hooks=hooks), env=environment(env), **kwargs)


def popen(script, *args, hooks=None, env=None, **kwargs):
    """subprocess.Popen of the child."""
    return subprocess.Popen(arguments(script, *args, hooks=hooks), env=environment(env), **kwargs)

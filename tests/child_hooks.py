"""Developer and test switches (tenex._hooks) for a child Python process of a test, in place of the TENEX_* and TNX_*
variables that the children read before.

run(script, *args, hooks=None, ...) runs ``python -c script *args`` with the hooks of the test process and ``hooks`` on
top, through the one mechanism of the tests (exclusive_gpu.child_code: the preamble applies the values when the child
imports tenex._hooks). The key ``fail_thread_start`` (n) makes the n-th thread start of each pseudotime extension fail
(its setter fail_thread_start_at), as the former variable of the thread-start failure did. The folder that holds the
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

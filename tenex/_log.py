"""Lightweight, thread-safe verbosity and warning control for TENEX.

TENEX is silent by default. Status messages are emitted only when verbose
mode is enabled globally via :func:`set_verbose`, scoped via
:func:`verbose_mode`, or per call through ``verbose=True`` (which never
clobbers the global setting).
"""

from __future__ import annotations

from contextlib import contextmanager
import contextvars
import warnings

_global_verbose: bool = False
_scoped_verbose: contextvars.ContextVar[bool | None] = contextvars.ContextVar(
    "tenex_verbose", default=None
)

# Keys of warnings already issued in this process (warn_once).
_warned: set[str] = set()


def warn_once(
    key: str,
    message: str,
    stacklevel: int = 3,
    category: type[Warning] = RuntimeWarning,
) -> None:
    """Emit a warning at most once per process for each ``key``."""
    if key in _warned:
        return
    _warned.add(key)
    from tenex._warnings import warn
    warn(message, category)


def set_verbose(value: bool = True) -> None:
    """Enable or disable TENEX status messages globally (off by default)."""
    global _global_verbose
    _global_verbose = bool(value)


def is_verbose() -> bool:
    """Return whether TENEX verbose mode is currently active in this scope."""
    scoped = _scoped_verbose.get()
    if scoped is not None:
        return scoped
    return _global_verbose


@contextmanager
def verbose_mode(value: bool | None = True):
    """Temporarily override verbosity within a ``with`` block.

    Passing ``None`` leaves the current verbosity unchanged.
    """
    if value is None:
        yield
        return
    token = _scoped_verbose.set(bool(value))
    try:
        yield
    finally:
        _scoped_verbose.reset(token)


def vprint(*args, **kwargs) -> None:
    """``print()`` that emits only when TENEX verbose mode is active."""
    if is_verbose():
        print(*args, **kwargs)

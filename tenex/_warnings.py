"""Warnings of TENEX at the line of the caller.

Every warning of TENEX names the line that called into the package: the first frame outside the package beyond the
outermost frame of the package on the stack of the calling thread. A DeprecationWarning of a call from ``__main__``
is then shown under the default filters of Python, and a UserWarning or RuntimeWarning names the line of the caller.
The frames of the package are skipped whatever their number (public entries pass through decorators and helpers),
and so are the frames of other modules that the package runs between two of its own frames (contextlib for a with
statement of the package). The frames of the standard library that run between the caller and the package without
being the caller are passed over as well: the import machinery of an import by name (importlib, also
importlib.import_module, pkgutil.resolve_name and the target lookup of unittest.mock.patch) and contextlib (a with
statement or a decorator), so that a warning of an import names the line of the caller. A thread whose stack holds no
frame outside the package names its outermost frame.
"""
import os
import sys
import warnings

_PACKAGE = os.path.dirname(os.path.abspath(__file__)) + os.sep
# The files of the standard library passed over (see the module docstring): the package importlib, pkgutil,
# unittest.mock (whose patch targets are imported by name) and contextlib.
_LIBRARY = os.path.dirname(os.path.abspath(os.__file__))
_IMPORT_MACHINERY_FOLDER = os.path.join(_LIBRARY, "importlib") + os.sep
_IMPORT_MACHINERY_FILES = (os.path.join(_LIBRARY, "pkgutil.py"), os.path.join(_LIBRARY, "unittest", "mock.py"),
                           os.path.join(_LIBRARY, "contextlib.py"))


def _in_package(frame) -> bool:
    """Whether the code of ``frame`` is a file of the package (code without a file, such as ``<string>``, is not)."""
    filename = frame.f_code.co_filename
    return not filename.startswith("<") and os.path.abspath(filename).startswith(_PACKAGE)


def _import_machinery(frame) -> bool:
    """Whether the code of ``frame`` is a file of the standard library that is passed over (see _LIBRARY)."""
    filename = frame.f_code.co_filename
    if filename.startswith("<"):
        return False
    filename = os.path.abspath(filename)
    return filename.startswith(_IMPORT_MACHINERY_FOLDER) or filename in _IMPORT_MACHINERY_FILES


def _next_frame(frame):
    """The frame that warnings.warn counts as the next stack level: the caller of ``frame``, passing over the frames
    of the import machinery as warnings.warn does."""
    frame = frame.f_back
    while frame is not None and "importlib" in frame.f_code.co_filename and "_bootstrap" in frame.f_code.co_filename:
        frame = frame.f_back
    return frame


def warn(message, category=UserWarning) -> None:
    """warnings.warn(message, category) at the line that called into the package (see the module docstring)."""
    # stack level 1 names this function, which is in the package
    frame, level, outside = sys._getframe(0), 1, None
    while True:
        if _in_package(frame):
            outside = None
        elif outside is None and not _import_machinery(frame):
            outside = level
        following = _next_frame(frame)
        if following is None:
            break
        frame, level = following, level + 1
    warnings.warn(message, category, stacklevel=level if outside is None else outside)

"""
One remembered folder for every file dialog of a session (2026-10-26).

Each dialog used to open where its call site said, which was mostly "" (the
process's working folder) or a bare suggested file name, so every open and
save started from the same place however far the user had navigated. The four
static QFileDialog functions are wrapped once: a call that names no folder
starts in the last one used, a bare file name is put in it, and a call that
gives a full path keeps it. Wrapped here rather than at the 30-odd call sites so
a dialog added later is covered without anyone remembering to.
"""
import os

from PySide6.QtWidgets import QFileDialog

_last_dir = ""
_installed = False


def last_dir() -> str:
    return _last_dir


def remember(path) -> None:
    """Make the folder of `path` (or `path` itself, if a folder) the next start."""
    global _last_dir
    if not path:
        return
    p = os.path.abspath(str(path))
    _last_dir = p if os.path.isdir(p) else os.path.dirname(p)


def start_dir(requested) -> str:
    """Where a dialog asked to open at `requested` actually opens."""
    requested = str(requested or "")
    if not _last_dir:
        return requested
    if not requested:
        return _last_dir
    if not os.path.dirname(requested):          # a suggested file name only
        return os.path.join(_last_dir, requested)
    return requested


def _wrap(original, many=False, folder=False):
    def call(*args, **kwargs):
        args = list(args)
        if len(args) > 2:
            args[2] = start_dir(args[2])
        else:
            kwargs["dir"] = start_dir(kwargs.get("dir", ""))
        result = original(*args, **kwargs)
        if folder:
            remember(result)
        else:
            chosen = result[0]
            remember(chosen[0] if many and chosen else (None if many else chosen))
        return result
    return call


def install() -> None:
    """Wrap the static dialogs once per process."""
    global _installed
    if _installed:
        return
    _installed = True
    QFileDialog.getOpenFileName = staticmethod(_wrap(QFileDialog.getOpenFileName))
    QFileDialog.getSaveFileName = staticmethod(_wrap(QFileDialog.getSaveFileName))
    QFileDialog.getOpenFileNames = staticmethod(_wrap(QFileDialog.getOpenFileNames, many=True))
    QFileDialog.getExistingDirectory = staticmethod(_wrap(QFileDialog.getExistingDirectory, folder=True))

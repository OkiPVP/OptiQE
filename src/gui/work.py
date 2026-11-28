"""
Run a long calculation without freezing the window, and say when it is done.

Two things live here, both asked for after a fit with a thickness spread locked
the interface for half a minute and had to be killed from the task bar:

    run_job     runs a function on a worker thread behind a progress dialog
                with a Cancel button, and returns its result
    announce    a beep and a taskbar flash when something that took longer than
                half a second finishes

The calculation must not touch Qt widgets. Everything here passes plain values
across the thread boundary, and the dialog is driven from the main thread by
signals, which is the only arrangement Qt supports.
"""

from __future__ import annotations

import functools
import time

from PySide6.QtCore import QEventLoop, Qt, QThread, Signal
from PySide6.QtWidgets import QApplication, QProgressDialog

#: Below this a fit is over before anyone looks up, and a beep would be noise.
ANNOUNCE_AFTER_S = 0.5

#: A job that finishes faster than this never gets a dialog: the flash of one
#: appearing and vanishing is worse than the wait.
DIALOG_AFTER_MS = 350


class Cancelled(Exception):
    """Raised inside the worker when the user presses Cancel."""


class _Worker(QThread):
    progressed = Signal(str)
    finished_ok = Signal(object)
    failed = Signal(str)

    def __init__(self, fn, parent=None):
        super().__init__(parent)
        self._fn = fn
        self._cancel = False

    def cancel(self) -> None:
        self._cancel = True

    def report(self, message) -> None:
        """Passed to the job as its progress callback; also its cancel check."""
        if self._cancel:
            raise Cancelled()
        self.progressed.emit(str(message))

    def run(self) -> None:                                    # pragma: no cover
        try:
            self.finished_ok.emit(self._fn(self.report))
        except Cancelled:
            self.failed.emit("")
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")


def run_job(parent, title: str, fn, label: str = "Working..."):
    """
    Run `fn(report)` on a worker thread and wait for it, window responsive.

    `report(message)` updates the dialog and raises Canceled if the user has
    pressed Cancel, so a job that calls it regularly can be stopped. One that
    never calls it simply cannot, which is honest: the dialog's Cancel then does
    nothing until the current step ends.

    Returns (result, error, seconds). error is "" on success and on cancel, and
    result is None on both cancel and failure.
    """
    started = time.perf_counter()
    worker = _Worker(fn, parent)
    box = QProgressDialog(label, "Cancel", 0, 0, parent)
    box.setWindowTitle(title)
    box.setWindowModality(Qt.WindowModality.WindowModal)
    box.setMinimumDuration(DIALOG_AFTER_MS)
    box.setAutoClose(False)
    box.setAutoReset(False)

    state = {"result": None, "error": "", "cancelled": False}
    loop = QEventLoop()

    def done(value):
        state["result"] = value
        loop.quit()

    def failed(message):
        state["error"] = message
        state["cancelled"] = not message
        loop.quit()

    worker.progressed.connect(box.setLabelText)
    worker.finished_ok.connect(done)
    worker.failed.connect(failed)
    box.canceled.connect(worker.cancel)

    worker.start()
    loop.exec()
    worker.wait()
    box.close()

    seconds = time.perf_counter() - started
    if state["cancelled"]:
        return None, "", seconds
    return state["result"], state["error"], seconds


def announce(widget, seconds: float) -> None:
    """
    Beep and flash the window, if the work took long enough to look away from.

    The flash is `QApplication.alert`, which is the taskbar button flashing on
    Windows and the dock bouncing on macOS, and does nothing if the window is
    already the active one on some platforms. The beep is the system sound, so
    it follows whatever the user has silenced.
    """
    if seconds < ANNOUNCE_AFTER_S:
        return
    try:
        QApplication.beep()
    except Exception:
        pass
    window = widget.window() if widget is not None else None
    if window is not None:
        try:
            QApplication.alert(window, 0)
        except Exception:
            pass


def announced(method):
    """
    Decorator: beep and flash when a handler takes longer than half a second.

    For the fits that run on the interface thread and are quick enough not to
    need a worker. Nothing is announced when the handler raises, because the
    caller is about to put a message box on the screen, which is its own signal.
    """
    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        started = time.perf_counter()
        out = method(self, *args, **kwargs)
        announce(self, time.perf_counter() - started)
        return out

    return wrapper


def timed(widget, fn, *args, **kwargs):
    """
    Call `fn` on this thread, then announce it if it was slow.

    For the fits that are quick enough not to need a worker thread but slow
    enough to be worth a sound. Exceptions propagate; nothing is announced then,
    because the caller is about to put a message box on the screen.
    """
    started = time.perf_counter()
    out = fn(*args, **kwargs)
    announce(widget, time.perf_counter() - started)
    return out

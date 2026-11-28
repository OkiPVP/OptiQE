"""
Undo and redo for the simple edits of the main window: a typed or stepped
number, a choice from a list, a box ticked or a radio button picked. Five steps
each way.

What counts as an edit is decided where it happens: a field changes while it
has the keyboard focus (or its list is open), which is what a person changing
it looks like. Values set by the program, by loading a project, a measurement or
the example or by a computation writing a result back, move the remembered
value along without becoming a step, so an undo never restores a value the user
did not set. Loading files and saving are not steps, and they clear the
history, because an undo across a load would put one field of the old session
into the new one.

Fields are picked up the first time they take the focus, which covers rows the
stack table adds later as well as the ones built at start. Each undo or redo
brings the field into view first: the tab, any nested tab, the scroll area,
then the focus, so the change it reverses is the thing on screen.
"""

from __future__ import annotations

from collections import deque

from PySide6.QtCore import QObject, QTimer, Signal
from PySide6.QtWidgets import (
    QAbstractButton, QAbstractSpinBox, QApplication, QCheckBox, QComboBox,
    QDoubleSpinBox, QLineEdit, QRadioButton, QScrollArea, QSpinBox, QStackedWidget,
    QTabWidget, QWidget,
)

STEPS = 5


def _value(w):
    if isinstance(w, (QSpinBox, QDoubleSpinBox)):
        return w.value()
    if isinstance(w, QComboBox):
        return w.currentIndex()
    if isinstance(w, QAbstractButton):
        return w.isChecked()
    if isinstance(w, QLineEdit):
        return w.text()
    return None


def _set(w, v):
    if isinstance(w, (QSpinBox, QDoubleSpinBox)):
        w.setValue(v)
    elif isinstance(w, QComboBox):
        w.setCurrentIndex(v)
    elif isinstance(w, QAbstractButton):
        w.setChecked(v)
    elif isinstance(w, QLineEdit):
        w.setText(v)
        w.editingFinished.emit()


class FieldHistory(QObject):
    """The undo and redo stacks of one main window."""

    changed = Signal()

    def __init__(self, window: QWidget, steps: int = STEPS):
        super().__init__(window)
        self.window = window
        self.undo_steps: deque = deque(maxlen=steps)
        self.redo_steps: deque = deque(maxlen=steps)
        self._last: dict = {}            # id(widget) -> value last seen
        self._tracked: set = set()
        self._busy = False
        self._seq = 0                    # bumped whenever the focus moves
        self._radio_prev: dict = {}      # parent id -> the radio that just lost its check
        app = QApplication.instance()
        app.focusChanged.connect(self._on_focus)
        # what already holds the focus when the window opens
        QTimer.singleShot(0, lambda: self._on_focus(None, app.focusWidget()))

    # -- picking fields up --------------------------------------------------

    def _field(self, w):
        """The editable field a focused widget belongs to, if any."""
        for _ in range(3):
            if w is None:
                return None
            if isinstance(w, (QAbstractSpinBox, QComboBox, QCheckBox, QRadioButton)):
                return w
            if isinstance(w, QLineEdit) and not isinstance(
                    w.parentWidget(), (QAbstractSpinBox, QComboBox)):
                return w
            w = w.parentWidget()
        return None

    def _on_focus(self, _old, new):
        if not self._busy:
            self._seq += 1
        w = self._field(new)
        if w is None or w.window() is not self.window or id(w) in self._tracked:
            return
        self._track(w)
        if isinstance(w, QRadioButton):
            # its siblings too, so the one it replaces is known
            for b in w.parentWidget().findChildren(QRadioButton):
                if b.parentWidget() is w.parentWidget() and id(b) not in self._tracked:
                    self._track(b)

    def _track(self, w):
        self._tracked.add(id(w))
        self._last[id(w)] = _value(w)
        if isinstance(w, (QSpinBox, QDoubleSpinBox)):
            w.valueChanged.connect(lambda *_: self._changed(w))
        elif isinstance(w, QComboBox):
            w.currentIndexChanged.connect(lambda *_: self._changed(w))
        elif isinstance(w, QAbstractButton):
            w.toggled.connect(lambda *_: self._changed(w))
        elif isinstance(w, QLineEdit):
            w.editingFinished.connect(lambda: self._changed(w))
        w.destroyed.connect(lambda *_: self._forget(id(w)))

    def _forget(self, key):
        self._tracked.discard(key)
        self._last.pop(key, None)

    # -- recording ------------------------------------------------------------

    def _by_user(self, w) -> bool:
        if w.hasFocus():
            return True
        if isinstance(w, QComboBox):
            return w.view().isVisible()
        return False

    def _changed(self, w):
        key = id(w)
        old = self._last.get(key)
        new = _value(w)
        self._last[key] = new
        if isinstance(w, QRadioButton):
            parent = id(w.parentWidget())
            if not new:
                # the radio that lost its check; the one that gained it is the step
                self._radio_prev[parent] = w
                return
            prev = self._radio_prev.pop(parent, None)
            if self._busy or not self._by_user(w):
                return
            if prev is None:
                prev = next((b for b in w.parentWidget().findChildren(QRadioButton)
                             if b is not w and b.parentWidget() is w.parentWidget()
                             and self._last.get(id(b))), None)
            step = (w, prev, w, self._seq)    # undo checks prev, redo checks w
        else:
            if self._busy or old == new or not self._by_user(w):
                return
            step = (w, old, new, self._seq)
            # changes to one field while it keeps the focus are one step
            if (self.undo_steps and self.undo_steps[-1][0] is w
                    and self.undo_steps[-1][3] == self._seq
                    and not isinstance(w, QAbstractButton)):
                step = (w, self.undo_steps.pop()[1], new, self._seq)
        self.undo_steps.append(step)
        self.redo_steps.clear()
        self.changed.emit()

    # -- replaying -----------------------------------------------------------

    def can_undo(self) -> bool:
        return bool(self.undo_steps)

    def can_redo(self) -> bool:
        return bool(self.redo_steps)

    def undo(self):
        if self.undo_steps:
            step = self.undo_steps.pop()
            self.redo_steps.append(step)
            self._apply(step, back=True)

    def redo(self):
        if self.redo_steps:
            step = self.redo_steps.pop()
            self.undo_steps.append(step)
            self._apply(step, back=False)

    def clear(self):
        self.undo_steps.clear()
        self.redo_steps.clear()
        self.changed.emit()

    def _apply(self, step, back: bool):
        w, old, new = step[:3]
        try:
            w.objectName()
        except RuntimeError:              # the field was deleted since
            self.changed.emit()
            return
        self.show(w)
        self._busy = True
        try:
            if isinstance(w, QRadioButton):
                target = old if back else new
                if target is not None:
                    target.setChecked(True)
            else:
                _set(w, old if back else new)
            self._last[id(w)] = _value(w)
        finally:
            self._busy = False
        self.changed.emit()

    def show(self, w):
        """Bring a field into view: its tabs, its scroll area, then the focus."""
        child = w
        parent = w.parentWidget()
        while parent is not None:
            if isinstance(parent, QStackedWidget) and isinstance(parent.parentWidget(), QTabWidget):
                parent.parentWidget().setCurrentWidget(child)
            child, parent = parent, parent.parentWidget()
        parent = w.parentWidget()
        while parent is not None:
            if isinstance(parent, QScrollArea):
                parent.ensureWidgetVisible(w)
            parent = parent.parentWidget()
        self._busy = True
        try:
            w.setFocus()
        finally:
            self._busy = False
        if isinstance(w, QAbstractSpinBox):
            w.selectAll()

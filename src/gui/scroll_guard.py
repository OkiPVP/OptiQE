"""
Make the mouse wheel scroll the page instead of editing whatever it passes over.

By default Qt delivers a wheel event to the widget under the cursor, and
QComboBox and QAbstractSpinBox both consume it to change their value. On a tall
form that means scrolling stops dead at the first dropdown or spin box and
silently edits it, which is how a stack thickness or a fit bound gets changed by
accident while just moving down the page.

Two parts:

  install_scroll_guard(app)   an application-wide event filter that redirects a
                              wheel event away from an unfocused combo or spin
                              box and into the scroll area containing it. Being
                              application-wide, it also covers widgets created
                              later (stack rows, fit rows) and every dialog.

  harden_focus(widget)        sets StrongFocus on those widgets in a subtree, so
                              they cannot take focus from the wheel alone.

Scrolling always wins. An earlier version made an exception for a widget that
already had focus, on the reasoning that clicking it showed intent to edit. In
practice that meant the page stopped dead over a spin box the user had touched
earlier and started changing its value instead, which is the one outcome this
module exists to prevent. A value can still be typed, dragged on the arrows, or
stepped with the arrow keys; there is no other way to scroll past it.

Plot canvases are covered too. A matplotlib canvas accepts wheel events and
returns nothing for them, so a figure at the bottom of a tall page was a dead
end: the wheel did nothing and the page would not move. Zooming a plot is done
with the magnifier in its toolbar, not with the wheel.

Tables are the third case, and the one that took longest to find. A QTableWidget
is itself a scroll area: it accepts a wheel event whether or not it has anywhere
to scroll, and it does not pass an unused one to its parent. Every tall page in
this application has a table across the middle of it, so scrolling down the IQE
tab stopped dead the moment the cursor crossed the measurements list or the
results table, and the plots below stayed unreachable. The fix is not to swallow
these as well: a table with more rows than it can show should still scroll. It
scrolls while it has somewhere to go in the direction asked for, and the page
takes the wheel once it does not, which is what every other application does and
what makes the boundary invisible.
"""

from __future__ import annotations

from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtWidgets import (
    QAbstractScrollArea, QAbstractSpinBox, QApplication, QComboBox, QWidget,
)

try:
    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
    _CANVASES = (FigureCanvasQTAgg,)
except Exception:      # matplotlib is always present, but never fail the guard
    _CANVASES = ()

# Widgets that consume a wheel event and give nothing back to the page, whatever
# their state. A combo or a spin box would edit itself; a canvas would do
# nothing at all.
WHEEL_STEALERS = (QComboBox, QAbstractSpinBox) + _CANVASES

# Of those, the ones whose focus policy is worth changing. A canvas is not a
# value editor, so its focus behavior is left alone.
VALUE_EDITORS = (QComboBox, QAbstractSpinBox)


def _owning_input(obj):
    """The combo or spin box an event landed on, directly or via an internal
    child such as a spin box's line edit. None if this is not such a widget."""
    widget = obj if isinstance(obj, QWidget) else None
    for _ in range(3):          # a spin box nests its line edit only one deep
        if widget is None:
            return None
        if isinstance(widget, WHEEL_STEALERS):
            return widget
        widget = widget.parentWidget()
    return None


def _enclosing_scroll_area(widget: QWidget):
    parent = widget.parentWidget()
    while parent is not None:
        if isinstance(parent, QAbstractScrollArea):
            return parent
        parent = parent.parentWidget()
    return None


def _inner_view(obj):
    """
    The table, list or text view a wheel event landed on, if any.

    Same three-level walk as `_owning_input`, because the event usually arrives
    on a viewport rather than on the view itself. A combo box's popup is one of
    these too, but a popup is its own top-level window with no enclosing scroll
    area, so the caller's `page is None` test leaves it alone.
    """
    widget = obj if isinstance(obj, QWidget) else None
    for _ in range(3):
        if widget is None:
            return None
        if isinstance(widget, QAbstractScrollArea):
            return widget
        widget = widget.parentWidget()
    return None


def _has_room(view: QAbstractScrollArea, event) -> bool:
    """Whether `view` can still scroll vertically the way this wheel asks."""
    bar = view.verticalScrollBar()
    if bar is None or bar.minimum() == bar.maximum():
        return False
    delta = event.angleDelta().y()
    if delta < 0:
        return bar.value() < bar.maximum()
    if delta > 0:
        return bar.value() > bar.minimum()
    return False


class ScrollGuard(QObject):
    """Redirects wheel events from unfocused value editors to the page."""

    def eventFilter(self, obj, event):
        if event.type() != QEvent.Type.Wheel:
            return False

        target = _owning_input(obj)
        if target is not None:
            # No exemption for a focused widget. See the module docstring: the
            # exemption is what let a spin box the user had clicked earlier
            # swallow the page scroll and edit itself instead.
            area = _enclosing_scroll_area(target)
            if area is not None:
                QApplication.sendEvent(area.viewport(), event)
            # Consumed either way: the point is that the value must not change.
            # Without an enclosing scroll area there is nothing to scroll, so
            # swallowing it is still the correct outcome.
            return True

        # A table, list or text view embedded in a page. Unlike the widgets
        # above it is allowed to keep the wheel, but only while it can act on
        # it: at its own end it hands the event to the page rather than
        # absorbing it, which is what stopped every tall tab halfway down.
        view = _inner_view(obj)
        if view is None:
            return False
        page = _enclosing_scroll_area(view)
        if page is None:
            # This IS the page, or a combo popup. Either way, not ours.
            return False
        if event.angleDelta().y() == 0 or _has_room(view, event):
            return False
        QApplication.sendEvent(page.viewport(), event)
        return True


_guard: ScrollGuard | None = None


def install_scroll_guard(app: QApplication) -> ScrollGuard:
    """Install the filter once per application."""
    global _guard
    if _guard is None:
        _guard = ScrollGuard(app)
        app.installEventFilter(_guard)
    return _guard


def harden_focus(root: QWidget) -> int:
    """
    Set StrongFocus on every combo and spin box under `root`, so they take focus
    from a click or Tab but never from the wheel. Returns how many were changed.

    Qt's default for these is WheelFocus on some platforms, which is what lets a
    scroll both focus and edit a widget in one gesture.
    """
    count = 0
    for widget in root.findChildren(QWidget):
        if isinstance(widget, VALUE_EDITORS) and widget.focusPolicy() != Qt.FocusPolicy.StrongFocus:
            widget.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
            count += 1
    return count


# ---------------------------------------------------------------------------
# spin box symbols
# ---------------------------------------------------------------------------


class _SpinSymbols(QObject):
    """
    Puts every spin box into PlusMinus mode, whenever it is created.

    QAbstractSpinBox defaults to a pair of arrows, which the theme used to draw
    as CSS triangles: a zero-sized box with borders on three sides. Several
    styles render that as a filled square, which is what shipped. Qt already
    knows how to draw a + and a -, through PE_IndicatorSpinPlus and
    PE_IndicatorSpinMinus, and asking for them is one property.

    Done with an application-wide filter, like the scroll guard above and for the
    same reason: spin boxes are created all over, including one per stack row and
    per fit row, long after any theme has been applied.
    """

    def eventFilter(self, obj, event):
        if (event.type() == QEvent.Type.Polish
                and isinstance(obj, QAbstractSpinBox)
                and obj.buttonSymbols() != QAbstractSpinBox.ButtonSymbols.PlusMinus):
            obj.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.PlusMinus)
        return False


def install_spin_symbols(app: QApplication) -> _SpinSymbols:
    """Install the filter and return it, so the caller can keep it alive."""
    guard = _SpinSymbols(app)
    app.installEventFilter(guard)
    return guard

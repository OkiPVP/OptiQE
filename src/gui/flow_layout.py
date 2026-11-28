"""
A layout that wraps its widgets onto as many rows as it needs.

Why this exists
---------------
The control strips under the figures, the curve visibility ticks and the
wavelength picker, were laid out in a QHBoxLayout. A horizontal box layout's
minimum width is the sum of its children's minimum widths, and it has no way to
give that up: it is a floor, not a preference.

Six checkbox and spin box pairs, a caption and a button came to 973 px. That
floor became the minimum width of the right half of the Stack definition splitter,
which became the minimum width of the whole window, 1402 px. On a 1366 px screen
the window could not fit, the splitter was left 6 px of travel so its handle
appeared frozen, and the left panel opened at 386 px against the 1235 it wanted,
so two thirds of the stack table was unreachable with no way to widen it.

Shrinking the widgets only moves that number. A row that cannot wrap will always
impose the sum of its parts. This wraps instead, so the minimum width is the
widest single item and the strip grows a second row when the pane is narrow.

Adapted from the flow layout pattern in the Qt documentation.
"""

from __future__ import annotations

from PySide6.QtCore import QPoint, QRect, QSize, Qt
from PySide6.QtWidgets import QLayout, QSizePolicy


class FlowLayout(QLayout):
    """Left to right, wrapping onto a new row when the width runs out."""

    def __init__(self, parent=None, margin: int = 0, hspace: int = 6,
                 vspace: int = 4):
        super().__init__(parent)
        self._items: list = []
        self._hspace = hspace
        self._vspace = vspace
        self.setContentsMargins(margin, margin, margin, margin)

    # -- the QLayout interface -------------------------------------------
    def addItem(self, item):
        self._items.append(item)

    # Accepted so a QHBoxLayout row can become a FlowLayout without its code
    # changing (2026-10-26): a stretch or a spacing has no meaning in a row
    # that wraps, and a stretch factor or an alignment is ignored.
    def addWidget(self, widget, stretch=0, alignment=None):
        super().addWidget(widget)

    def addStretch(self, stretch=0):
        pass

    def addSpacing(self, size):
        pass

    def count(self) -> int:
        return len(self._items)

    def itemAt(self, index: int):
        if 0 <= index < len(self._items):
            return self._items[index]
        return None

    def takeAt(self, index: int):
        if 0 <= index < len(self._items):
            return self._items.pop(index)
        return None

    def expandingDirections(self):
        return Qt.Orientation(0)

    def hasHeightForWidth(self) -> bool:
        return True

    def heightForWidth(self, width: int) -> int:
        return self._do_layout(QRect(0, 0, width, 0), test_only=True)

    def setGeometry(self, rect: QRect):
        super().setGeometry(rect)
        self._do_layout(rect, test_only=False)

    def sizeHint(self) -> QSize:
        return self.minimumSize()

    def minimumSize(self) -> QSize:
        # The widest single item, not the sum. This is the whole point: the
        # strip can always be made narrower, at the cost of more rows.
        size = QSize(0, 0)
        for item in self._items:
            size = size.expandedTo(item.minimumSize())
        left, top, right, bottom = self.getContentsMargins()
        return size + QSize(left + right, top + bottom)

    # -- placement --------------------------------------------------------
    def _do_layout(self, rect: QRect, test_only: bool) -> int:
        left, top, right, bottom = self.getContentsMargins()
        area = rect.adjusted(left, top, -right, -bottom)
        x, y = area.x(), area.y()
        row_height = 0
        # Items are placed a row at a time so each can be centered on its row.
        # Placed at the row's top, a label 18 px tall sat 4 px above the middle
        # of the 26 px field beside it, and the captions of the IQE tab
        # ("Measurement error:", "R measured as") read as misaligned with their
        # boxes (Herman, 2026-11-25).
        row: list = []

        def place(items, top, height):
            if test_only:
                return
            for item, at_x, hint in items:
                offset = max(0, (height - hint.height()) // 2)
                item.setGeometry(QRect(QPoint(at_x, top + offset), hint))

        for item in self._items:
            # A hidden widget takes no slot and no spacing (Basic mode hides
            # buttons inside these rows, 2026-11-25).
            if item.isEmpty():
                continue
            hint = item.sizeHint()
            next_x = x + hint.width() + self._hspace
            if next_x - self._hspace > area.right() and row_height > 0:
                place(row, y, row_height)
                row = []
                x = area.x()
                y = y + row_height + self._vspace
                next_x = x + hint.width() + self._hspace
                row_height = 0
            row.append((item, x, hint))
            x = next_x
            row_height = max(row_height, hint.height())
        place(row, y, row_height)

        return y + row_height - rect.y() + bottom


def wrapping_row(parent_layout, hspace: int = 6, vspace: int = 4) -> FlowLayout:
    """A row of controls that wraps onto a second line when the window is too
    narrow for it, added to `parent_layout`. Used where a QHBoxLayout made a
    tab wider than a 1280 px screen (2026-10-26)."""
    from PySide6.QtWidgets import QWidget
    holder = QWidget()
    row = flow_strip(holder, hspace=hspace, vspace=vspace)
    parent_layout.addWidget(holder)
    return row


def stacking_columns(parent_layout, spacing: int = 10):
    """A QBoxLayout on its own widget, added to `parent_layout`: left to right
    when the widget is at least as wide as the columns need side by side, top to
    bottom otherwise. Its minimum width is the widest column, not their sum, so it
    never makes the page scroll sideways."""
    from PySide6.QtWidgets import QBoxLayout, QWidget

    class _Columns(QWidget):
        def __init__(self):
            super().__init__()
            self.box = QBoxLayout(QBoxLayout.Direction.LeftToRight, self)
            self.box.setContentsMargins(0, 0, 0, 0)
            self.box.setSpacing(spacing)
            self.box.setSizeConstraint(QBoxLayout.SizeConstraint.SetNoConstraint)

        def _widths(self):
            return [self.box.itemAt(i).minimumSize().width() for i in range(self.box.count())]

        def side_by_side_width(self) -> int:
            ws = self._widths()
            return sum(ws) + spacing * max(len(ws) - 1, 0)

        def minimumSizeHint(self):
            ws = self._widths()
            hint = super().minimumSizeHint()
            return QSize(max(ws) if ws else 0, hint.height())

        def _choose(self, width):
            want = (QBoxLayout.Direction.LeftToRight if width >= self.side_by_side_width()
                    else QBoxLayout.Direction.TopToBottom)
            if self.box.direction() != want:
                self.box.setDirection(want)
                self.updateGeometry()

        def resizeEvent(self, event):
            self._choose(event.size().width())
            super().resizeEvent(event)

    columns = _Columns()
    parent_layout.addWidget(columns)
    return columns.box


def flow_strip(widget, margin: int = 0, hspace: int = 6, vspace: int = 4) -> FlowLayout:
    """A FlowLayout on `widget`, sized so it reports the height it needs."""
    layout = FlowLayout(widget, margin=margin, hspace=hspace, vspace=vspace)
    widget.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)
    return layout

"""
A window for the paragraph a fit writes about itself.

Every fit in this tool reports in prose: which window it used, which parameter
stopped on a bracket, why it declined, what the uncertainty covers. That text is
worth reading and it is long, and it had been living in a label wedged under the
button that produces it, where it pushed the controls down the panel, wrapped to
whatever width was left, and was the first thing to be scrolled out of sight.

So it moves into a window of its own: raised when a fit finishes, closable, and
non-modal so the numbers can be read beside the plots rather than instead of
them. One window per owner, reused rather than stacked, because a user who fits
six times should not end up with six windows to close.

The text is also copyable, which the label version was, and the window remembers
where it was dragged to for as long as the session lasts.
"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QDialog, QDialogButtonBox, QLabel, QScrollArea,
                               QVBoxLayout, QWidget)

from .clipboard import copy_button


class ResultPopup(QDialog):
    """A non-modal, reusable window holding one fit's report."""

    def __init__(self, title: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setModal(False)
        # Qt.Tool keeps it above its parent without taking a taskbar entry of
        # its own, which is what a result panel should be: attached to the
        # window that made it, not a second application.
        self.setWindowFlag(Qt.WindowType.Tool, True)
        self.resize(560, 320)

        self._body = QLabel("")
        self._body.setWordWrap(True)
        self._body.setTextFormat(Qt.TextFormat.RichText)
        self._body.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self._body.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse)
        self._body.setMinimumWidth(0)

        holder = QWidget()
        inner = QVBoxLayout(holder)
        inner.setContentsMargins(0, 0, 0, 0)
        inner.addWidget(self._body)
        inner.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(holder)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.close)
        buttons.accepted.connect(self.close)
        self._copy = copy_button(lambda: self.plain_text())
        buttons.addButton(self._copy, QDialogButtonBox.ButtonRole.ActionRole)

        layout = QVBoxLayout(self)
        layout.addWidget(scroll)
        layout.addWidget(buttons)

    # -- content -------------------------------------------------------------

    def set_report(self, html: str) -> None:
        self._body.setText(html)

    def plain_text(self) -> str:
        """What the window says, without its markup, for the clipboard."""
        from PySide6.QtGui import QTextDocument
        doc = QTextDocument()
        doc.setHtml(self._body.text())
        return doc.toPlainText()

    def show_report(self, html: str) -> None:
        """Fill it and bring it forward, without stealing focus from a plot."""
        self.set_report(html)
        self.show()
        self.raise_()


def report_window(owner, attribute: str, title: str, html: str) -> ResultPopup:
    """
    Show `html` in `owner`'s result window, making it on first use.

    The window is cached on the owner under `attribute` so a second fit reuses
    it: a new window per run would leave one open for every press of the button.
    """
    popup = getattr(owner, attribute, None)
    if popup is None:
        popup = ResultPopup(title, owner)
        setattr(owner, attribute, popup)
    popup.show_report(html)
    return popup

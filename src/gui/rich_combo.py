"""
A combo box whose entries carry true subscripts.

QComboBox paints its closed text through the style as plain text, and its list
through a plain delegate, so an entry written "fC(0) and fC'(0)" or "EQE / Tf"
showed a capital C and a lowercase f on the line instead of f with a subscript
C and T with a subscript f. Herman asked, 2026-11-25, for every C of the
collection-model choices, the f of Tf in "Fit against" and the IQE method to be
set as subscripts, and for one name for the front-stack transmittance across the
program (Tf). This is the widget that makes the symbol usable in a combo.

The entries stay plain strings, spelled as everywhere else in the source (fC,
Tf, A_par); `currentText()` returns them unchanged, so a saved session, the
publication report and the tests read the same text they always did. Only the
painting goes through notation.richify.
"""

from __future__ import annotations

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QFontMetrics, QPalette, QTextDocument
from PySide6.QtWidgets import (QApplication, QComboBox, QStyle, QStyledItemDelegate,
                               QStyleOptionComboBox, QStyleOptionViewItem, QStylePainter)

from .notation import esc, richify


def needs_rich(text: str) -> bool:
    """True when richify would change the text, so plain painting is wrong."""
    return bool(text) and richify(text) != esc(text)


def _document(text: str, font, color) -> QTextDocument:
    doc = QTextDocument()
    doc.setDocumentMargin(0)
    doc.setDefaultFont(font)
    doc.setHtml(f'<span style="color:{color.name()};white-space:pre">{richify(text)}</span>')
    doc.setTextWidth(-1)
    return doc


class _RichItemDelegate(QStyledItemDelegate):
    """The open list, one rich-text line per entry."""

    def paint(self, painter, option, index):
        opt = QStyleOptionViewItem(option)
        self.initStyleOption(opt, index)
        if not needs_rich(opt.text):
            super().paint(painter, option, index)
            return
        text, opt.text = opt.text, ""
        style = opt.widget.style() if opt.widget else QApplication.style()
        style.drawControl(QStyle.ControlElement.CE_ItemViewItem, opt, painter, opt.widget)
        role = (QPalette.ColorRole.HighlightedText
                if opt.state & QStyle.StateFlag.State_Selected
                else QPalette.ColorRole.Text)
        rect = style.subElementRect(QStyle.SubElement.SE_ItemViewItemText, opt, opt.widget)
        doc = _document(text, opt.font, opt.palette.color(role))
        painter.save()
        painter.translate(rect.left(), rect.top() + (rect.height() - doc.size().height()) / 2)
        doc.drawContents(painter)
        painter.restore()

    def sizeHint(self, option, index):
        hint = super().sizeHint(option, index)
        text = str(index.data(Qt.ItemDataRole.DisplayRole) or "")
        if needs_rich(text):
            doc = _document(text, option.font, option.palette.color(QPalette.ColorRole.Text))
            hint = QSize(int(doc.idealWidth()) + 12, max(hint.height(),
                                                         int(doc.size().height()) + 4))
        return hint


class RichComboBox(QComboBox):
    """A QComboBox that draws its current entry and its list as rich text."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._delegate = _RichItemDelegate(self)
        self.setItemDelegate(self._delegate)

    def paintEvent(self, event):
        text = self.currentText()
        if not needs_rich(text):
            super().paintEvent(event)
            return
        painter = QStylePainter(self)
        opt = QStyleOptionComboBox()
        self.initStyleOption(opt)
        opt.currentText = ""
        painter.drawComplexControl(QStyle.ComplexControl.CC_ComboBox, opt)
        rect = self.style().subControlRect(
            QStyle.ComplexControl.CC_ComboBox, opt,
            QStyle.SubControl.SC_ComboBoxEditField, self)
        group = (QPalette.ColorGroup.Normal if self.isEnabled()
                 else QPalette.ColorGroup.Disabled)
        color = self.palette().color(group, QPalette.ColorRole.Text)
        doc = _document(text, self.font(), color)
        if doc.idealWidth() > rect.width():
            # elide on plain metrics, scaled for the smaller subscripts
            fm = QFontMetrics(self.font())
            plain = max(fm.horizontalAdvance(text), 1.0)
            budget = rect.width() * plain / max(doc.idealWidth(), 1.0)
            doc = _document(fm.elidedText(text, Qt.TextElideMode.ElideRight, int(budget)),
                            self.font(), color)
        painter.save()
        painter.setClipRect(rect)
        painter.translate(rect.left() + 2,
                          rect.top() + (rect.height() - doc.size().height()) / 2)
        doc.drawContents(painter)
        painter.restore()

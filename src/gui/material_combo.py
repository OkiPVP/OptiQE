"""
One way to fill a material dropdown, shared by every tab that has one.

The workbook passed sixty materials and a flat alphabetical list stopped being
readable: ITO sits between IOHAdd and IZOHan, and the six Pb-Sn perovskites are
nowhere near the five bromide ones they are meant to be compared against. The
list is now grouped under shelves, the way refractiveindex.info does it.

The headers are real rows in the model with no flags set, which makes them
neither selectable nor enabled, so the mouse and the arrow keys skip them. Qt
still accepts one from setCurrentIndex, and a freshly filled combo starts on row
0 which is a header, so a guard bounces the selection off any header to the next
real row. Between the two, currentText can never return a category name.

Everything that already worked on these combos still works: findText and
setCurrentText search the whole model and only ever match a material, since no
header shares a name with one.
"""

from __future__ import annotations

import html
import re

from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import (QFontMetrics, QPalette, QStandardItem, QTextDocument)
from PySide6.QtWidgets import (QApplication, QComboBox, QStyle, QStyleOptionComboBox,
                             QStyleOptionViewItem, QStylePainter, QStyledItemDelegate, QToolTip)

from tmm.sources import base_name, category_legend, group_by_category

# The shelf heading's explanation of the tags below it, kept out of the item's
# text so that findText and the header guard keep seeing a plain category name.
LEGEND_ROLE = Qt.ItemDataRole.UserRole + 101


def fill_material_combo(combo: QComboBox, names, sources: dict,
                        current: str | None = None,
                        prefer: str | None = None,
                        quality=None, session=None) -> None:
    """
    Repopulate `combo` with `names`, grouped under their shelves.

    current   keep this selection if it is still in the list
    prefer    otherwise select the first material starting with this
    quality   name -> verdict, normally MaterialDatabase.data_quality, which
              puts the best dataset first among several of one material
    session   names added during this session, shelved first under their own
              heading. Without it they fall to "Other" at the end of the list,
              where a user who has just extracted a pair will not find it.
    """
    # Every entry here is a database key that the code reads back with
    # currentText(), so the language walk must not touch this combo. The shelf
    # headings inside it are English words, and leaving them in English is the
    # price of the material under them still being findable.
    from .i18n import skip

    skip(combo)
    names = list(names)
    combo.clear()
    model = combo.model()

    first_real = -1
    headings = []
    for category, members in group_by_category(names, sources, quality, session):
        head = QStandardItem(category)
        head.setFlags(Qt.ItemFlag.NoItemFlags)            # inert: a label, not a choice
        font = head.font()
        font.setBold(True)
        head.setFont(font)
        legend = category_legend(members)
        if legend:
            head.setData(legend, LEGEND_ROLE)
            headings.append((category, legend))
        model.appendRow(head)
        for name in members:
            model.appendRow(QStandardItem(name))
            if first_real < 0:
                first_real = model.rowCount() - 1

    _install_guard(combo)
    _install_tooltip(combo)
    _widen_popup(combo, names, headings)
    if not isinstance(combo.itemDelegate(), _SubscriptDelegate):
        combo.setItemDelegate(_SubscriptDelegate(combo))
    if first_real < 0:
        return
    # A freshly filled combo sits on row 0, which is a header. Land it on a real
    # material before anyone reads currentText.
    combo.setCurrentIndex(first_real)
    if current and combo.findText(current) >= 0:
        combo.setCurrentText(current)
    elif prefer:
        match = next((n for n in names if n.lower().startswith(prefer.lower())), None)
        if match and combo.findText(match) >= 0:
            combo.setCurrentText(match)


def _install_guard(combo: QComboBox) -> None:
    """
    Stop a header from ever becoming the current item.

    Qt refuses a disabled row to the mouse and to the arrow keys but accepts it
    from setCurrentIndex, and a combo that opens on row 0 opens on a header. If
    that stuck, currentText would hand back "Perovskite absorbers" where a
    material name was expected, and every caller here reads the material by its
    text. So the selection bounces off a header to the next real row.

    Connected once per combo, since fill_material_combo runs again whenever the
    workbook is reloaded.
    """
    if getattr(combo, "_shelf_guard_installed", False):
        return
    combo._shelf_guard_installed = True

    def enabled(model, i):
        item = model.item(i)
        return item is not None and bool(item.flags() & Qt.ItemFlag.ItemIsEnabled)

    def bounce(index: int) -> None:
        model = combo.model()
        if index < 0 or index >= model.rowCount() or enabled(model, index):
            return
        after = range(index + 1, model.rowCount())
        before = range(index - 1, -1, -1)
        for j in list(after) + list(before):
            if enabled(model, j):
                combo.setCurrentIndex(j)
                return

    combo.currentIndexChanged.connect(bounce)


def _install_tooltip(combo: QComboBox) -> None:
    """
    Keep the full material name on the combo as a tooltip.

    The column is narrower than the longest name and elides it, which is the
    right trade: sizing every row for the worst case cost 140 px of a panel that
    has to share the window with the plots. Nothing is lost as long as the whole
    name stays reachable, so it is on the tooltip and, as always, in the list when
    it drops down.
    """
    if getattr(combo, "_shelf_tooltip_installed", False):
        combo.setToolTip(combo.currentText())
        return
    combo._shelf_tooltip_installed = True
    combo.currentTextChanged.connect(combo.setToolTip)
    combo.setToolTip(combo.currentText())


def _widen_popup(combo: QComboBox, names, headings=()) -> None:
    """
    Let the drop-down be wider than the box it drops out of.

    The closed combo is capped by its column, 300 px, and elides the long names.
    The list it opens has no such constraint, and Qt only ties the two together
    by default rather than by necessity. Widening the view means the compact
    column costs nothing at the moment it matters, which is when you are reading
    the names to choose between them.

    Measured from the names actually present, so a workbook of short names does
    not get a needlessly wide popup. A heading and its legend can be wider than
    any name, so they are measured too, with the legend taken at the 80% it is
    actually drawn at rather than at full size, which would have added about
    forty pixels of nothing.
    """
    if not names:
        return
    fm = QFontMetrics(combo.font())
    widest = max(fm.horizontalAdvance(str(n)) for n in names)
    for category, legend in headings:
        widest = max(widest, fm.horizontalAdvance(category)
                     + int(0.80 * fm.horizontalAdvance(f"   {legend}")))
    scrollbar = combo.view().style().pixelMetric(
        combo.view().style().PixelMetric.PM_ScrollBarExtent)
    combo.view().setMinimumWidth(int(widest) + scrollbar + 24)


# ---------------------------------------------------------------------------
# true subscripts
# ---------------------------------------------------------------------------
#
# The names carry Unicode subscripts, U+2080 and friends, which every text field
# and spreadsheet renders. What Unicode cannot do is a subscript full stop: the
# block holds the ten digits, plus, minus, equals, both parentheses and a dozen
# letters, and no period exists anywhere in Unicode. So "MA₀.₁₆" has to keep a
# full-size dot in the stored name.
#
# Rich text can set the dot properly, and it also draws subscripts at about 65%
# size rather than on the same advance as a lining digit, which is where the
# width saving comes from that the Unicode form never delivered.
#
# The stored name is what says which characters are subscript. That is the useful
# property here: the delegate does not have to guess whether the 6 in PM6 is
# stoichiometry, because whoever named the material already decided and encoded
# it. A run of subscript characters, with any full stop between two of them
# swallowed into the run, becomes one <sub>.

_FROM_SUB = {ord(a): b for a, b in zip("₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎ₐₑₒₓₕₖₗₘₙₚₛₜ",
                                       "0123456789+-=()aeoxhklmnpst")}


def _is_sub(ch: str) -> bool:
    return ord(ch) in _FROM_SUB


# The gap and the author are metadata hanging off the end of a name, and they
# were measured to be 63% of its drawn width, more than the chemistry itself.
# Drawing them smaller and quieter costs no information at all: the stored name
# does not change, so keys, exports and the workbook are untouched, and what
# shrinks is only the space the label takes on screen.
_TAGS = re.compile(r"(\s\[[\d.]+\]|\s\([^)]*\)\s*$)")


def to_html(name: str, small_pt: float | None = None, muted: str | None = None) -> str:
    """
    The name with its subscript runs marked up, everything else escaped.

    With `small_pt` given, the trailing [gap] and (author year) are additionally
    wrapped so they draw at that size and in `muted`.
    """
    if small_pt is None:
        return _subscript_html(name)
    out, pos = [], 0
    for m in _TAGS.finditer(name):
        out.append(_subscript_html(name[pos:m.start()]))
        out.append(f'<span style="font-size:{small_pt:.1f}pt;color:{muted}">'
                   + _subscript_html(m.group(0)) + "</span>")
        pos = m.end()
    out.append(_subscript_html(name[pos:]))
    return "".join(out)


def _subscript_html(name: str) -> str:
    """The subscript runs alone, with everything else escaped."""
    out, i, n = [], 0, len(name)
    while i < n:
        ch = name[i]
        if not _is_sub(ch):
            out.append(html.escape(ch))
            i += 1
            continue
        run = []
        while i < n and (_is_sub(name[i])
                         or (name[i] == "." and i + 1 < n and _is_sub(name[i + 1]))):
            run.append(name[i])
            i += 1
        out.append("<sub>" + html.escape("".join(run).translate(_FROM_SUB)) + "</sub>")
    return "".join(out)


def _needs_richtext(text: str) -> bool:
    """
    Whether this name is drawn differently from plain text.

    Subscripts were the original reason, and for a while the only test, which
    quietly meant that a name without any, "CsFA CsI15%-1:2 [1.68] (Werner 2018)"
    for one, fell through to the plain painter and lost the smaller gap and
    author tags it should have had. Most names in this workbook carry no
    subscript at all, so that was most of them.
    """
    return any(_is_sub(c) for c in text) or bool(_TAGS.search(text))


def _small(font) -> tuple[float, str]:
    """The size and color the quiet part of a label is drawn in."""
    from .theme import CURRENT, LIGHT

    base = font.pointSizeF() if font.pointSizeF() > 0 else 10.0
    return max(base * 0.80, 7.0), CURRENT.get("muted", LIGHT["muted"])


def _document(text: str, font, colour) -> QTextDocument:
    doc = QTextDocument()
    doc.setDefaultFont(font)
    doc.setDocumentMargin(0)
    small, muted = _small(font)
    body = to_html(text, small_pt=small, muted=muted)
    doc.setHtml(f'<span style="color:{colour.name()};white-space:pre">{body}</span>')
    return doc


def _header_document(text: str, legend: str, font) -> QTextDocument:
    """
    A shelf heading followed by what the tags under it mean.

    The heading item already carries a bold font so that the plain painter still
    draws it as a heading if this path is never reached, which means the legend
    has to turn the weight back off explicitly.

    Three weights of the same gray rather than the palette's text color. A
    heading is not a choice, so it should not look like one; the legend is a
    caption on the heading, so it should not compete with it; and both sit above
    a list of names that are the thing being read.
    """
    from .theme import CURRENT, LIGHT

    doc = QTextDocument()
    doc.setDefaultFont(font)
    doc.setDocumentMargin(0)
    small, _ = _small(font)
    head = CURRENT.get("muted", LIGHT["muted"])
    quiet = CURRENT.get("disabled", LIGHT["disabled"])
    doc.setHtml(
        f'<span style="color:{head};white-space:pre">{html.escape(text)}'
        f'<span style="font-size:{small:.1f}pt;color:{quiet};font-weight:400">'
        f'   {html.escape(legend)}</span></span>')
    return doc


class _SubscriptDelegate(QStyledItemDelegate):
    """Draws the list rows, and the shelf headings, as rich text."""

    def paint(self, painter, option, index):
        opt = QStyleOptionViewItem(option)
        self.initStyleOption(opt, index)
        heading = not (index.flags() & Qt.ItemFlag.ItemIsEnabled)
        legend = index.data(LEGEND_ROLE) if heading else None
        if (heading and not legend) or (not heading and not _needs_richtext(opt.text)):
            super().paint(painter, option, index)
            return
        text, opt.text = opt.text, ""
        style = opt.widget.style() if opt.widget else QApplication.style()
        style.drawControl(QStyle.ControlElement.CE_ItemViewItem, opt, painter, opt.widget)
        role = (QPalette.ColorRole.HighlightedText
                if opt.state & QStyle.StateFlag.State_Selected
                else QPalette.ColorRole.Text)
        rect = style.subElementRect(QStyle.SubElement.SE_ItemViewItemText, opt, opt.widget)
        doc = (_header_document(text, legend, opt.font) if heading
               else _document(text, opt.font, opt.palette.color(role)))
        painter.save()
        painter.translate(rect.left(), rect.top() + (rect.height() - doc.size().height()) / 2)
        doc.drawContents(painter)
        painter.restore()


class MaterialComboBox(QComboBox):
    """
    A combo that draws its current material with real subscripts, and that can
    be searched by typing any part of a name.

    The delegate handles the drop-down, but not the closed box: a non-editable
    QComboBox paints its current text through the style rather than through the
    view, so the closed box would have shown the Unicode form while the open
    list showed the typeset one. The text is blanked out of the style option and
    drawn here instead, elided first so a long name still ends in an ellipsis
    rather than running under the arrow.

    Searching is why this stays non-editable. The obvious way to filter a long
    list is to make the combo editable and hang a completer off its line edit,
    but an editable combo draws through that line edit and the typeset
    subscripts above would be lost. Instead the open popup takes the keystrokes:
    Qt's own type-ahead matches a prefix only, which is useless when what
    distinguishes two entries is in the middle of the name, so this matches a
    substring. Typing "4AMP" reaches the Dion-Jacobson perovskites and "Song"
    reaches all nine, neither of which a prefix search can do. At 119 materials
    in seven shelves that is the difference between finding one and scrolling
    for it.

    Typing filters the list rather than jumping in it (5.4.1). The jump moved
    the highlight to the first match and left every other match where it was,
    which with shelves means in another part of the list: an FAPbI3 just aligned
    to a gap sits alone on the session shelf at the top, so typing "FA" landed
    on it and the dozen FAPbI3 datasets under Perovskite absorbers were out of
    sight, and "IT" did the same between the literature ITO and the commercial
    shelf below it. Now every row that does not match is hidden, whatever shelf
    it is on, a heading stays only while it has a match under it, and the arrow
    keys move between the matches. The query lasts as long as the list is open:
    Backspace edits it, Esc clears it, and a second Esc closes the list.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._search = ""
        self._search_filtered = False
        self._popup_geometry = None
        self._popup_chrome = 0

    # -- substring search over the open popup -----------------------------
    def showPopup(self):
        self._popup_geometry = None
        self._clear_search()
        super().showPopup()
        view = self.view()
        if view is not None and not self._search_filtered:
            view.installEventFilter(self)
            self._search_filtered = True

    def hidePopup(self):
        self._clear_search()
        super().hidePopup()
        self._popup_geometry = None

    def _fit_popup(self, filtered: bool) -> None:
        """
        Shrink the open list to its matches, or give it back its full height.

        Qt sizes the popup once, when it opens, for ten rows; filtered down to
        three it would show the three and seven empty rows under them. The edge
        nearest the combo stays where it is, so the list does not jump away
        from the box it belongs to.
        """
        view = self.view()
        container = view.parentWidget() if view is not None else None
        if container is None or not container.isVisible():
            return
        if self._popup_geometry is None:
            # Taken at the first filtering rather than in showPopup: on Windows
            # the popup is not visible yet when showPopup returns, and until
            # this first call nothing has resized it, so this is its full size.
            self._popup_geometry = container.geometry()
            self._popup_chrome = container.height() - view.viewport().height()
        full = self._popup_geometry
        if not filtered:
            container.setGeometry(full)
            return
        rows = [r for r in range(self.model().rowCount()) if not view.isRowHidden(r)]
        content = sum(max(view.sizeHintForRow(r), 1) for r in rows)
        chrome = self._popup_chrome
        height = min(full.height(), content + chrome)
        top = self.mapToGlobal(self.rect().topLeft()).y()
        if full.top() >= top:            # dropped down: keep the top edge
            container.setGeometry(full.left(), full.top(), full.width(), height)
        else:                            # opened upwards: keep the bottom edge
            container.setGeometry(full.left(), full.bottom() - height + 1,
                                  full.width(), height)

    def _clear_search(self):
        self._search = ""
        self._show_rows(None)
        QToolTip.hideText()

    def _show_rows(self, rows) -> None:
        """
        Show only `rows` and the headings that have one of them under them, or
        every row when `rows` is None.

        A heading with nothing left under it is hidden too: a bold "Metals"
        over an empty space reads as a result.
        """
        view = self.view()
        if not hasattr(view, "setRowHidden"):
            return
        model = self.model()
        if rows is None:
            for r in range(model.rowCount()):
                if view.isRowHidden(r):
                    view.setRowHidden(r, False)
            self._fit_popup(False)
            return
        rows = set(rows)
        heading, has = None, {}
        for r in range(model.rowCount()):
            if not self._selectable(r):
                heading = r
                has[r] = False
                continue
            view.setRowHidden(r, r not in rows)
            if r in rows and heading is not None:
                has[heading] = True
        for r, keep in has.items():
            view.setRowHidden(r, not keep)
        self._fit_popup(True)

    def _update_search(self) -> list:
        """
        Filter the list to the typed fragment and highlight the best match.
        Returns the matching rows, best first. A fragment that matches nothing
        leaves the list as it was, so a typo does not empty it under the
        cursor and Enter never lands on a hidden row.
        """
        if not self._search:
            self._show_rows(None)
            return []
        rows, _ = self._hits()
        if rows:
            self._show_rows(rows)
            view = self.view()
            best = self.model().index(rows[0], 0)
            view.setCurrentIndex(best)
            view.scrollToTop()
            view.scrollTo(best)
        return rows

    def _selectable(self, row: int) -> bool:
        """A shelf heading is inert and must never be landed on."""
        model = self.model()
        item = model.item(row) if hasattr(model, "item") else None
        if item is None:
            return False
        return bool(item.flags() & Qt.ItemFlag.ItemIsEnabled)

    def _hits(self) -> tuple[list, bool]:
        """
        Selectable rows matching the typed fragment, and where they matched.

        The material first, and only the material: every name here ends in its
        author and year, and searching that too meant typing Ag to find silver
        landed on ZnO (Aguilar 2019), which comes first because its shelf does.
        The source is searched only when the material gives nothing, which is
        what keeps "Song" reaching the nine Song 2021 perovskites: no material
        is called Song, so nothing is taken away by looking there second.

        Matching is on the flattened name, so "MAPbI3" finds "MAPbI₃" without
        anyone having to type a subscript. Returns (rows, searched_the_source).
        """
        needle = base_name(self._search)
        if not needle:
            return [], False
        names = [(r, base_name(self.itemText(r))) for r in range(self.count())
                 if self._selectable(r)]
        # In tiers, because the list is filtered to whatever is returned here.
        # A material whose name begins with what was typed is what was meant:
        # "FA" is FAPbI3 before it is Cs0.1FA0.9PbI3, "IT" is ITO before it is
        # FAPbI3 on ITO, and "Ag" is silver before it is Cs2AgBiBr6. Only when
        # no name begins with it is the fragment looked for inside the names,
        # which is what keeps "4AMP" and "AgBi" reaching the middle of a name.
        rows = [r for r, bn in names if bn.startswith(needle)]
        # Within that tier, the material itself before longer names that merely
        # begin with it: "Ag" is silver before it is Ag nanowires, which sits on
        # an earlier shelf and so came first until 5.4.6.
        exact = [r for r, bn in names if bn == needle]
        if exact:
            rows = exact + [r for r in rows if r not in exact]
        if not rows:
            rows = [r for r, bn in names if needle in bn]
        if rows:
            return rows, False
        loose = self._search.lower()
        return [r for r in range(self.count())
                if self._selectable(r) and loose in self.itemText(r).lower()], True

    def _jump(self) -> int:
        """First selectable row matching the typed fragment, or -1."""
        rows, _ = self._hits()
        return rows[0] if rows else -1

    def _matches(self) -> int:
        return len(self._hits()[0])

    def eventFilter(self, obj, event):
        if obj is not self.view() or event.type() != QEvent.Type.KeyPress:
            return super().eventFilter(obj, event)

        key, text = event.key(), event.text()
        if key == Qt.Key.Key_Escape and self._search:
            # the first Esc clears the query and brings the whole list back;
            # the next one closes the list, as it always did
            self._clear_search()
            return True
        if key in (Qt.Key.Key_Escape, Qt.Key.Key_Return, Qt.Key.Key_Enter):
            return super().eventFilter(obj, event)
        if key == Qt.Key.Key_Backspace:
            self._search = self._search[:-1]
        elif text and text.isprintable() and (text != " " or self._search):
            # a space only inside a query, so "on ITO" can be typed
            self._search += text
        else:
            # arrows, page keys and the rest keep working as they always did,
            # and inside a filtered list they step from one match to the next
            return super().eventFilter(obj, event)

        self._update_search()
        if self._search:
            rows, by_source = self._hits()
            found = len(rows)
            where = " in the source" if by_source and found else ""
            QToolTip.showText(
                self.view().mapToGlobal(self.view().rect().topLeft()),
                f"{self._search}   {found} match"
                + ("" if found == 1 else "es") + where
                + ("" if found else "   (list unchanged)"),
                self.view(), self.view().rect(), 60000)
        else:
            QToolTip.hideText()
        return True

    def setCurrentText(self, text: str) -> None:
        """
        Select a material by any name it has ever had.

        A non-editable QComboBox silently ignores setCurrentText for a string it
        does not hold, so asking for a material by a name that has since been
        changed leaves the previous selection standing and the caller none the
        wiser. That is how a test came to extract a thickness against the wrong
        glass and report 128.92 nm instead of 127.00, which is the failure the
        aliases exist to prevent and which they did not cover: they resolve
        MaterialDatabase.nk, not a widget.

        Resolved in both directions, as MaterialDatabase.resolve does, so an old
        name finds a renamed material and a new name finds an old workbook.
        """
        from tmm.materials import MaterialDatabase, resolve_name

        text = resolve_name(text, lambda n: self.findText(n) >= 0,
                            MaterialDatabase.LEGACY_NAMES)
        super().setCurrentText(text)

    def paintEvent(self, event):
        painter = QStylePainter(self)
        opt = QStyleOptionComboBox()
        self.initStyleOption(opt)
        text, opt.currentText = self.currentText(), ""
        painter.drawComplexControl(QStyle.ComplexControl.CC_ComboBox, opt)
        if not text:
            return
        rect = self.style().subControlRect(
            QStyle.ComplexControl.CC_ComboBox, opt,
            QStyle.SubControl.SC_ComboBoxEditField, self)
        if not _needs_richtext(text):
            painter.drawItemText(rect, int(Qt.AlignmentFlag.AlignLeft
                                           | Qt.AlignmentFlag.AlignVCenter),
                                 self.palette(), self.isEnabled(), text,
                                 QPalette.ColorRole.Text)
            return
        doc = _document(text, self.font(),
                        self.palette().color(QPalette.ColorRole.Text))
        if doc.idealWidth() > rect.width():
            # Elide on plain-text metrics, but against a budget corrected for the
            # tags being drawn smaller: measuring the full string at full size
            # would clip a name that in fact fits.
            fm = QFontMetrics(self.font())
            plain = max(fm.horizontalAdvance(text), 1.0)
            budget = rect.width() * plain / max(doc.idealWidth(), 1.0)
            text = fm.elidedText(text, Qt.TextElideMode.ElideRight, int(budget))
            doc = _document(text, self.font(),
                            self.palette().color(QPalette.ColorRole.Text))
        painter.save()
        painter.translate(rect.left(),
                          rect.top() + (rect.height() - doc.size().height()) / 2)
        doc.drawContents(painter)
        painter.restore()

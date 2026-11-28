"""
Documentation tab: renders DOCUMENTATION.md inside the application.

The file is the single source of truth and lives at the project root, so it stays
readable on disk and in version control. It is bundled into the frozen executable
as data, and resolved the same way the materials database is: an external copy
next to the executable wins over the bundled one, so the docs can be corrected
without a rebuild.
"""

from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QFont, QFontMetricsF, QTextBlockFormat, QTextCursor
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QLineEdit, QPushButton,
    QTextBrowser, QMessageBox, QFileDialog, QSplitter, QTreeWidget, QTreeWidgetItem,
)

from .i18n import tr

DOC_FILENAME = "DOCUMENTATION.md"
QUICKSTART_FILENAME = "QUICKSTART.md"
CHANGELOG_FILENAME = "CHANGELOG.md"


def _translated_name(filename: str, code: str) -> str:
    """`DOCUMENTATION.md` in Spanish is `DOCUMENTATION.es.md`."""
    stem, _, suffix = filename.rpartition(".")
    return f"{stem}.{code}.{suffix}"


def _language_names(filename: str) -> list[str]:
    """The file to look for, translation first and English as the fallback.

    A language with no translated manual still gets the English one rather than
    an empty tab, and the tab says which it is showing."""
    try:
        from . import i18n
        code = i18n.current()
    except Exception:
        code = "en"
    if code and code != "en":
        return [_translated_name(filename, code), filename]
    return [filename]


def _find_markdown(filename: str) -> Path | None:
    """External copy first, then the bundled one, then the source tree.

    The external copy winning means a correction can be shipped without a
    rebuild: drop the file next to the executable."""
    candidates = []
    if getattr(sys, "frozen", False):
        candidates.append(Path(sys.executable).resolve().parent / filename)
        candidates.append(Path(sys._MEIPASS) / filename)
    root = Path(__file__).resolve().parent.parent.parent
    candidates.append(root / filename)
    return next((p for p in candidates if p.exists()), None)


#: How wide the text column is allowed to get, in alphabets. The typographic
#: rule of thumb is two to three lowercase alphabets to a line, about 50 to 75
#: characters; 3.4 is the loose end of that, chosen because it is also about
#: the width the manual's figures are drawn at, so the prose and the pictures
#: share one edge instead of the figures hanging out of the column.
MEASURE_ALPHABETS = 3.4

#: Never narrower than this, whatever the font metrics say, because a figure is
#: 666 px wide and a column the text looks good in has to hold one.
MIN_MEASURE_PX = 700


class ReadingView(QTextBrowser):
    """
    A QTextBrowser that keeps its text to a readable column width.

    A maximized window is about 1700 px wide and the manual was being set
    across all of it, roughly 180 characters to the line. The eye loses its
    place returning from the end of a line that long, which is why books are
    not printed on the short edge of the paper. The document is left at its
    natural width and the viewport is padded on both sides instead, so the
    column is centered and the scrollbar stays where it belongs.
    """

    def measure(self) -> int:
        """The intended width of the text column, from the current font."""
        metrics = QFontMetricsF(self.font())
        alphabet = metrics.horizontalAdvance("abcdefghijklmnopqrstuvwxyz")
        return int(max(MEASURE_ALPHABETS * alphabet, MIN_MEASURE_PX))

    def _apply_measure(self):
        """Wrap at the measure, then center what that produced.

        The wrap width is set on the view rather than left to the viewport.
        Padding the viewport alone moves where the text starts without telling
        the document it has less room, so the lines kept their old length and
        ran off the right edge.
        """
        width = self.measure()
        self.setLineWrapMode(QTextBrowser.LineWrapMode.FixedPixelWidth)
        self.setLineWrapColumnOrWidth(width)
        margin = int(self.document().documentMargin())
        room = self.width() - self.verticalScrollBar().sizeHint().width()
        pad = max(0, (room - width - 2 * margin) // 2)
        self.setViewportMargins(pad, 0, pad, 0)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._apply_measure()


def justify(doc) -> int:
    """
    Justify the body paragraphs of a rendered document, in place.

    Qt's rich text understands a useful subset of CSS, and `text-align` is not
    in it: a stylesheet rule is parsed and then ignored, which was measured
    rather than assumed. The alignment has to be set on the blocks themselves.

    Headings stay ranged left, because a justified heading is a heading with
    holes in it. So does anything preformatted, where the spacing is the
    content, and anything inside a table, where the columns are too narrow for
    justification to do anything but open rivers. Returns how many blocks were
    changed, which is what the tests count.
    """
    cursor = QTextCursor(doc)
    block, changed = doc.begin(), 0
    while block.isValid():
        fmt = block.blockFormat()
        cursor.setPosition(block.position())
        if (fmt.headingLevel() == 0 and not fmt.nonBreakableLines()
                and cursor.currentTable() is None and block.text().strip()):
            new = QTextBlockFormat(fmt)
            new.setAlignment(Qt.AlignmentFlag.AlignJustify)
            cursor.setBlockFormat(new)
            changed += 1
        block = block.next()
    return changed


def split_sections(text: str) -> list:
    """
    The manual cut at its level-two headings, for the contents list.

    Returns [(title, body, [subheading, ...]), ...]. What comes before the first
    "## " is the overview, titled by the document's own "# " heading. Headings
    inside fenced code blocks are not headings. The bodies joined in order are
    the whole text, so nothing is lost by showing one at a time.
    """
    sections, title, body, subs = [], None, [], []
    fenced = False
    for line in text.splitlines(keepends=True):
        stripped = line.strip()
        if stripped.startswith("```"):
            fenced = not fenced
        if not fenced and line.startswith("## "):
            sections.append((title, "".join(body), subs))
            title, body, subs = line[3:].strip(), [line], []
            continue
        if not fenced and line.startswith("### "):
            subs.append(line[4:].strip())
        if not fenced and title is None and line.startswith("# "):
            title = line[2:].strip()
        body.append(line)
    sections.append((title, "".join(body), subs))
    # the overview keeps a title even when the document starts without one
    return [(t or "Overview", b, s) for t, b, s in sections if b.strip()]


def _plain_heading(text: str) -> str:
    """A Markdown heading as it reads once rendered: no emphasis or code marks."""
    for mark in ("**", "*", "`"):
        text = text.replace(mark, "")
    return text.strip()


def _heading_key(text: str) -> str:
    """A heading reduced to lowercase letters and digits, so the Markdown source
    ("fc(0)") matches the rendered block ("fC(0)", the C a subscript)."""
    return "".join(ch for ch in text.casefold() if ch.isalnum())


class MarkdownTab(QWidget):
    """A searchable rendered-Markdown view of one bundled document.

    With `sections=True` (the manual, since 2026-11-25) the document is shown a
    section at a time, picked from a contents list on the left as on a
    Wikipedia page, instead of as one 3000-line page.
    """

    sections_enabled = False

    def __init__(self, filename: str = DOC_FILENAME, parent=None, db=None):
        super().__init__(parent)
        self.filename = filename
        # The figures are computed from the same workbook the analysis uses, so
        # the tab borrows the open database rather than opening a second copy of
        # a file that is now several megabytes.
        self._db = db
        layout = QVBoxLayout(self)

        top = QHBoxLayout()
        self.path_label = QLabel("")
        self.path_label.setWordWrap(True)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Find, then Enter for the next match")
        self.search.returnPressed.connect(self._find_next)
        self.reload_btn = QPushButton("Reload")
        self.reload_btn.setToolTip("Read this document again from its file.")
        self.reload_btn.clicked.connect(self.reload)
        self.export_btn = QPushButton("Save a copy...")
        self.export_btn.setToolTip("Save this document as a file of your own.")
        self.export_btn.clicked.connect(self._save_copy)
        top.addWidget(self.search, stretch=1)
        top.addWidget(self.reload_btn)
        top.addWidget(self.export_btn)
        layout.addLayout(top)
        layout.addWidget(self.path_label)

        self.view = ReadingView()
        self.view.setOpenExternalLinks(True)
        # Generous margins. A manual read edge to edge across a maximized window
        # is a wall of text; the document reads as a page with room around it.
        self.view.document().setDocumentMargin(22)

        #: (title, body, subheadings) per section; empty when not sectioned
        self._sections: list = []
        self._current = 0
        self.contents = None
        if self.sections_enabled:
            # Herman, 2026-11-25: divide the documentation into sections and
            # let the reader pick one, "like Wikipedia". The contents list is
            # the section titles with their subsections under them; a click on
            # either shows that section and scrolls to the heading.
            self.contents = QTreeWidget()
            self.contents.setHeaderLabel(tr("Contents"))
            self.contents.setMinimumWidth(220)
            from .rich_combo import _RichItemDelegate
            self._contents_delegate = _RichItemDelegate(self.contents)
            self.contents.setItemDelegate(self._contents_delegate)
            self.contents.itemClicked.connect(self._on_contents_clicked)
            self.contents.currentItemChanged.connect(
                lambda item, _old: self._on_contents_clicked(item) if item else None)
            right = QWidget()
            right_layout = QVBoxLayout(right)
            right_layout.setContentsMargins(0, 0, 0, 0)
            right_layout.addWidget(self.view, stretch=1)
            nav = QHBoxLayout()
            self.prev_btn = QPushButton("Previous section")
            self.prev_btn.clicked.connect(lambda: self.show_section(self._current - 1))
            self.next_btn = QPushButton("Next section")
            self.next_btn.clicked.connect(lambda: self.show_section(self._current + 1))
            nav.addWidget(self.prev_btn)
            nav.addStretch(1)
            nav.addWidget(self.next_btn)
            right_layout.addLayout(nav)
            split = QSplitter()
            split.addWidget(self.contents)
            split.addWidget(right)
            split.setStretchFactor(0, 0)
            split.setStretchFactor(1, 1)
            split.setSizes([280, 1000])
            split.setChildrenCollapsible(False)
            layout.addWidget(split, stretch=1)
        else:
            layout.addWidget(self.view, stretch=1)

        self._text = ""
        self._path = None
        self._untranslated = False
        # Rendered on first show rather than here. Three of these tabs, one of
        # them building five figures, took 2.2 s of every launch for pages a
        # session may never open. showEvent below does it, and anything that
        # asks for the text before then gets it, because ensure_rendered is
        # called by every reader.
        self._rendered = False

    def showEvent(self, event):
        super().showEvent(event)
        self.ensure_rendered()

    def ensure_rendered(self) -> None:
        """Render once, on the first show or the first read of the text."""
        if not self._rendered:
            self._rendered = True
            self.reload()

    def reload(self):
        self._rendered = True
        names = _language_names(self.filename)
        path = next((p for p in (_find_markdown(n) for n in names) if p is not None), None)
        self._untranslated = path is not None and path.name == self.filename and len(names) > 1
        if path is None:
            self.view.setPlainText(
                f"{DOC_FILENAME} was not found.\n\n"
                f"Place a copy next to the executable, or run from the source tree "
                f"where it sits at the project root.")
            self.path_label.setText("")
            return
        try:
            self._text = path.read_text(encoding="utf-8")
        except Exception as e:
            self.view.setPlainText(f"Could not read {path}:\n{e}")
            return
        self._path = path
        if self.sections_enabled:
            self._sections = split_sections(self._text)
            self._current = min(self._current, max(len(self._sections) - 1, 0))
            self._fill_contents()
        self._render()
        note = ""
        if self._untranslated:
            note = "  " + tr("This document has not been translated yet, "
                             "so the English text is shown.")
        # The file name, with the whole path on the tooltip. In a frozen build
        # the path is a numbered temporary folder that PyInstaller unpacks into,
        # which tells a reader nothing and changes on every launch.
        self.path_label.setText(f"{path.name}{note}")
        self.path_label.setToolTip(str(path))

    def _render(self):
        """Convert to HTML here rather than using QTextDocument.setMarkdown.

        setMarkdown parses correctly but writes the appearance into the document
        as inline styles, starting with `font-family:'Sans Serif'; font-size:9pt`
        on the body. Inline styles beat a default stylesheet, so the look could
        not be changed at all, and 'Sans Serif' resolves to a plain bitmap face
        on Windows. Converting here keeps the HTML free of inline styles so one
        stylesheet controls the whole document.
        """
        from . import markdown_render as md
        from . import theme

        doc = self.view.document()
        point = max(QFont().pointSize(), 10)
        doc.setDefaultStyleSheet(md.stylesheet(theme.CURRENT, md.DOC_FONTS, point))
        shown = self.shown_text()
        self._attach_figures(doc, md.figure_names(shown))
        self.view.setHtml(md.to_html(shown))
        # After setHtml, which replaces every block and with it every block
        # format the last pass set.
        justify(doc)
        self.view._apply_measure()

    def _attach_figures(self, doc, names):
        """Render the plots the document asks for and register them by name.

        They are document resources rather than files, so nothing is written to
        disk and the document stays plain Markdown. They are drawn in the current
        palette, which is why a theme switch re-renders rather than restyles.
        """
        if not names:
            return
        try:
            from PySide6.QtCore import QUrl
            from PySide6.QtGui import QImage, QTextDocument
            from . import doc_figures, theme
            db = self._database()
            if db is None:
                return
            # Drawn larger than it is shown, and Qt told by how much. A figure
            # drawn one pixel per document pixel is soft on any screen with
            # display scaling: at 150% the window is painted into half again as
            # many device pixels and the image is stretched to fill them. Two
            # is the floor because text at this size benefits from it even at
            # 100%; three is the ceiling, where a figure is already 9 MB.
            scale = min(max(2.0, float(self.devicePixelRatioF())), 3.0)
            for name, data in doc_figures.build(names, db, theme.CURRENT,
                                                scale=scale).items():
                image = QImage()
                if image.loadFromData(data, "PNG"):
                    image.setDevicePixelRatio(scale)
                    doc.addResource(QTextDocument.ImageResource,
                                    QUrl(f"figure:{name}"), image)
        except Exception:
            # A missing figure leaves its caption and an empty box; a broken one
            # must not take the documentation down with it.
            pass

    def set_database(self, db):
        """Point the figures at a different workbook and redraw them."""
        self._db = db
        if self._text:
            self.apply_theme()

    def _database(self):
        """The materials database the figures are computed from, if there is one.

        Normally handed in by the main window. The fallback only matters when the
        tab is built on its own, as the dialog tests do.
        """
        if self._db is not None:
            return self._db
        try:
            from tmm.materials import MaterialDatabase
            root = Path(__file__).resolve().parent.parent.parent
            for candidate in (Path(sys.executable).resolve().parent / "nk_data.xlsx",
                              root / "data" / "nk_optical_constants.xlsx"):
                if candidate.exists():
                    self._db = MaterialDatabase(str(candidate))
                    break
        except Exception:
            self._db = None
        return self._db

    def apply_theme(self):
        """Re-render after a light or dark switch, keeping the scroll position."""
        if not self._text:
            return
        bar = self.view.verticalScrollBar()
        pos = bar.value()
        self._render()
        bar.setValue(min(pos, bar.maximum()))

    # -- sections ------------------------------------------------------------

    def shown_text(self) -> str:
        """The Markdown on screen: the current section, or the whole document."""
        if self._sections:
            return self._sections[self._current][1]
        return self._text

    def _fill_contents(self):
        """The contents list, one item per section with its subsections under it."""
        if self.contents is None:
            return
        self.contents.blockSignals(True)
        self.contents.clear()
        for i, (title, body, subs) in enumerate(self._sections):
            # the part before the first numbered section is the overview
            if i == 0 and not body.startswith("## "):
                title = tr("Overview")
            item = QTreeWidgetItem([_plain_heading(title)])
            item.setData(0, Qt.ItemDataRole.UserRole, (i, None))
            for sub in subs:
                child = QTreeWidgetItem([_plain_heading(sub)])
                child.setData(0, Qt.ItemDataRole.UserRole, (i, sub))
                item.addChild(child)
            self.contents.addTopLevelItem(item)
        self._sync_contents()
        self.contents.blockSignals(False)

    def _sync_contents(self):
        """Select the current section in the list and open only its branch."""
        if self.contents is None:
            return
        self.contents.blockSignals(True)
        for i in range(self.contents.topLevelItemCount()):
            item = self.contents.topLevelItem(i)
            item.setExpanded(i == self._current)
            if i == self._current:
                self.contents.setCurrentItem(item)
        self.contents.blockSignals(False)
        if hasattr(self, "prev_btn"):
            self.prev_btn.setEnabled(self._current > 0)
            self.next_btn.setEnabled(self._current < len(self._sections) - 1)

    def _on_contents_clicked(self, item, _column=0):
        data = item.data(0, Qt.ItemDataRole.UserRole)
        if not data:
            return
        index, heading = data
        self.show_section(index, heading)

    def show_section(self, index: int, heading: str | None = None) -> bool:
        """Show section `index`, scrolled to `heading` if one is given."""
        self.ensure_rendered()
        if not self._sections or not 0 <= index < len(self._sections):
            return False
        if index != self._current or not self.view.toPlainText():
            self._current = index
            self._render()
        self._sync_contents()
        bar = self.view.verticalScrollBar()
        if heading:
            self._scroll_to_heading(_plain_heading(heading))
        else:
            bar.setValue(0)
        return True

    def _scroll_to_heading(self, heading: str) -> None:
        doc = self.view.document()
        block = doc.begin()
        want = _heading_key(heading)
        while block.isValid():
            if block.blockFormat().headingLevel() and _heading_key(block.text()) == want:
                top = doc.documentLayout().blockBoundingRect(block).top()
                self.view.verticalScrollBar().setValue(int(top))
                return
            block = block.next()

    def show_section_containing(self, text: str) -> bool:
        """Show the first section whose Markdown contains `text`."""
        self.ensure_rendered()
        for i, (_title, body, _subs) in enumerate(self._sections):
            if text in body:
                return self.show_section(i)
        return text in self._text

    def _find_next(self):
        term = self.search.text().strip()
        if not term:
            return
        if self.view.find(term):
            return
        # Not further down this section: the next section that has it, in
        # order and wrapping round, then this one again from its top.
        if self._sections:
            n = len(self._sections)
            for step in range(1, n + 1):
                i = (self._current + step) % n
                if term.lower() in self._sections[i][1].lower():
                    self.show_section(i)
                    break
        cursor = self.view.textCursor()
        cursor.setPosition(0)
        self.view.setTextCursor(cursor)
        if not self.view.find(term):
            QMessageBox.information(self, "Not found", f"{term!r} is not in the documentation.")

    def _save_copy(self):
        if not self._text:
            return
        suggested = self._path.name if self._path is not None else self.filename
        path, _ = QFileDialog.getSaveFileName(self, "Save a copy", suggested,
                                              "Markdown (*.md);;All files (*)")
        if not path:
            return
        try:
            Path(path).write_text(self._text, encoding="utf-8")
        except Exception as e:
            QMessageBox.critical(self, "Save failed", str(e))


class QuickStartTab(MarkdownTab):
    """The one-page path through the application, ahead of the manual.

    A separate document rather than a first section of the manual: it is the
    page a new user should be able to read to the end, and a 22,000 word
    document with it at the top is not that page. It carries its own
    translations and is resolved exactly as the manual is.
    """

    def __init__(self, parent=None, db=None):
        super().__init__(QUICKSTART_FILENAME, parent, db=db)


class HelpTab(MarkdownTab):
    """The documentation tab, a section at a time (2026-11-25)."""

    sections_enabled = True

    def __init__(self, parent=None, db=None):
        super().__init__(DOC_FILENAME, parent, db=db)


class ChangelogTab(MarkdownTab):
    """The changelog tab."""

    def __init__(self, parent=None, db=None):
        super().__init__(CHANGELOG_FILENAME, parent, db=db)

"""
Where the optical constants came from, and how to cite them.

A stack is built from other people's measurements, and a result computed with
them owes those measurements a citation. This dialog is where to get one.

Two views of the same table. "This stack" lists only the materials the current
layer stack uses, which is what belongs in a paper's reference list. "All
materials" is the full inventory of the workbook, including the ones whose
source could not be established, because knowing that a dataset is unattributed
is itself worth knowing before building a result on it.

Nothing here is inferred from a material's name. The attributions were made by
comparing numbers against the refractiveindex.info catalog, and a row that
says unverified means exactly that: the name may hint at an author, the hint is
shown in the note, and it must not be cited on that basis. See tmm.sources.
"""

from __future__ import annotations

from PySide6.QtCore import QEvent, Qt
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QDialog, QFrame, QHBoxLayout, QLabel, QLineEdit,
    QMessageBox, QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout,
)

from tmm.sources import (MaterialSource, citations_for, lookup,
                         match_author, match_material)

from .theme import muted, style_result_table

# "KK" and "Sub-gap" are the two data-quality verdicts. They sit beside the
# provenance because the two answer different questions and a row can pass
# one and fail the other: a column can be exactly some paper's published
# numbers and still have an n that does not follow from its own k. The two
# are kept apart from each other as well: Kramers-Kronig is close to blind
# to a baseline added to k, so a column can pass it and still claim
# absorption below its own edge, which is what the second one catches.
# The leading blank column holds a tick box per row. It is first because that
# is where a reader looks to select something, and unlabelled because a header
# over it would have to be either a verb or a noun and both read as a column of
# data rather than as a control.
COLUMNS = ["", "Material", "Status", "KK", "Sub-gap", "Reference", "DOI", "Note"]

#: How many lines of a note a row shows. The full text is on the cell's tooltip,
#: so this is a ceiling on the row rather than a limit on what is recorded. Four
#: keeps a screenful of materials visible; the notes themselves run to 1800
#: characters and no column this dialog can offer would hold one in four lines.
NOTE_LINES = 4
COL_PICK = 0


#: The key carries the version that changed the default. Before 4.75 the default
#: was to refuse a crossover a grade, and anyone who touched the box, including
#: anyone who ran the dialog tests, has a stored False under the old key. Reading
#: that key would hold those machines on the old behavior for ever while a fresh
#: install got the new one, which is the worst of both. A new key retires the old
#: answer without pretending the person never gave one.
CROSSOVER_KEY = "crossover_grading_4_75"


def _crossover_setting() -> bool:
    """What the user last chose since 4.75, or the default, which is on."""
    from PySide6.QtCore import QSettings

    from tmm.version import SETTINGS_APP, SETTINGS_ORG

    return QSettings(SETTINGS_ORG, SETTINGS_APP).value(
        CROSSOVER_KEY, True, type=bool)


class SourcesDialog(QDialog):
    def __init__(self, sources: dict, stack_materials=None, parent=None, db=None,
                 workbook: str = ""):
        super().__init__(parent)
        #: The file's name, for the banner. A window that says "this workbook"
        #: without saying which one is what turned a missing sheet into a bug
        #: report about the window.
        self.workbook = workbook
        # Held to draw the curves behind the verdicts. Without it the dialog
        # still works and the plot button is simply disabled, which is what
        # happens when it is opened from a context that has no workbook.
        self.db = db
        self.setWindowTitle("Optical constant sources")
        self.sources = sources or {}
        self.stack_materials = [m for m in (stack_materials or [])]
        #: Materials ticked for plotting, by name rather than by row, so a tick
        #: survives filtering and re-sorting.
        self._ticked: set[str] = set()
        self.resize(1180, 640)

        layout = QVBoxLayout(self)

        self.intro = QLabel()
        self.intro.setWordWrap(True)
        layout.addWidget(self.intro)

        find = QHBoxLayout()
        find_label = QLabel("Find material")
        find.addWidget(find_label)
        self.search = QLineEdit()
        self.search.setClearButtonEnabled(True)
        self.search.setPlaceholderText("Ag, ITO, MAPbI3")
        self.search.setToolTip(
            "Filters on the material name and on nothing else. Typing Ag finds "
            "the two silvers and not the papers by an author whose name starts "
            "the same way, which is what a table sorted by reference does when "
            "it is typed into. Subscripts need not be typed: MAPbI3 finds "
            "MAPbI₃.")
        self.search.textChanged.connect(self._fill)
        find.addWidget(self.search, 1)
        # (2026-11-26) The author has its own box beside the material one, so
        # "ITO" + "Palm" lists the Palm 2022 ITO glasses and nothing else. It
        # reads only the "(Author year)" tag of the name, not the reference, so
        # a journal or title word never matches.
        find.addSpacing(12)
        find.addWidget(QLabel("Find author"))
        self.author_search = QLineEdit()
        self.author_search.setClearButtonEnabled(True)
        self.author_search.setPlaceholderText("Palm, Fujiwara, 2015")
        self.author_search.setToolTip(
            "Filters on the author and year in the material's name, for example "
            "Palm or Holman 2013. A word of the author tag must begin with what "
            "is typed, so Li finds Li, Liu and Lin. Accents need not be typed. "
            "Both boxes apply together.")
        self.author_search.textChanged.connect(self._fill)
        find.addWidget(self.author_search, 1)
        self.count_label = QLabel()
        muted(self.count_label)
        find.addWidget(self.count_label)
        layout.addLayout(find)

        row = QHBoxLayout()
        self.stack_only = QCheckBox("Materials in stack")
        # unticked by default (2026-10-26): the dialog opens on the whole library
        self.stack_only.setChecked(False)
        self.stack_only.setEnabled(bool(self.stack_materials))
        self.stack_only.toggled.connect(self._fill)
        row.addWidget(self.stack_only)

        # (2026-11-26, Herman) "Only rows with a verified source" is gone, with
        # the footer on unverified rows and the gray status text: every source
        # has been checked.

        # A column whose free-carrier crossover sits inside its own window is
        # graded over the part below the crossover, and the verdict says where
        # it stopped. Unticking refuses those four a grade instead, which is the
        # rule the companion paper's earlier drafts state.
        #
        # It is separated from the two filters beside it and named for the
        # column it governs. As "Grade free-carrier crossovers", third in a row
        # of checkboxes that both hide rows, it read as a third filter and was
        # not found by the person who asked for the feature.
        row.addSpacing(18)
        separator = QFrame()
        separator.setFrameShape(QFrame.Shape.VLine)
        separator.setProperty("role", "separator")
        row.addWidget(separator)
        row.addSpacing(18)
        self.crossover_grading = QCheckBox(
            "KK column: truncate at a free-carrier crossover")
        self.crossover_grading.setToolTip(
            "A transparent conductor is a dielectric in the visible and a metal "
            "in the infrared. Four columns in this library cross from one to the "
            "other inside their own measured window, and past that crossover the "
            "transform is asked to produce n from absorption that lies decades "
            "further into the infrared, outside any window the data covers. "
            "Grading through it measures the window rather than the data: one "
            "indium tin oxide scores 0.3% over 325 to 1000 nm and 12.2% over its "
            "full range, on identical numbers.\n\n"
            "On, which is the default, each is graded over the part below its "
            "crossover and the verdict says where it stopped, as "
            "\"Inconsistent (1.66%, graded to 1260 nm)\". Read its number as an upper "
            "bound rather than a best estimate: the transform is already being "
            "stretched as the window approaches the crossover, so the material "
            "is at least that self-consistent.\n\n"
            "Off, those four are refused a grade and say why. That is the rule "
            "the companion paper's earlier drafts state, and it is here for "
            "anyone reproducing them.")
        self.crossover_grading.setChecked(_crossover_setting())
        self.crossover_grading.toggled.connect(self._on_crossover_toggled)
        row.addWidget(self.crossover_grading)
        row.addStretch(1)


        self.plot_btn = QPushButton("Plot selected")
        self.plot_btn.setToolTip(
            "Draw n and k of the ticked materials on one shared wavelength "
            "axis, with k logarithmic. A verdict in this table is a summary; "
            "the plot is where two datasets that grade the same are seen to "
            "differ.")
        self.plot_btn.clicked.connect(self.plot_selected)
        self.plot_btn.setEnabled(self.db is not None)
        row.addWidget(self.plot_btn)

        self.clear_btn = QPushButton("Clear ticks")
        self.clear_btn.clicked.connect(self._clear_ticks)
        row.addWidget(self.clear_btn)

        self.copy_btn = QPushButton("Copy references")
        self.copy_btn.clicked.connect(self.copy_refs)
        self.copy_btn.setToolTip(
            "Copy the distinct references of the ticked materials, one per "
            "line, deduplicated by DOI. Paste straight into a reference list.")
        row.addWidget(self.copy_btn)

        self.copy_bib_btn = QPushButton("Copy as BibTeX")
        self.copy_bib_btn.clicked.connect(self.copy_bibtex)
        row.addWidget(self.copy_bib_btn)
        # (2026-11-26) The theme pads buttons 14 px a side; in this crowded row the
        # layout gave them less than text plus padding and the first letter of
        # "Plot selected" and "Copy references" was clipped. Each keeps at least
        # its own text width plus the padding, in the font and scaling in use.
        for btn in (self.plot_btn, self.clear_btn, self.copy_btn, self.copy_bib_btn):
            btn.setMinimumWidth(btn.fontMetrics().horizontalAdvance(btn.text()) + 2 * 14 + 12)
        layout.addLayout(row)

        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.setWordWrap(True)
        style_result_table(self.table)
        # Fixed columns, not content-sized. This list runs to a couple of
        # hundred rows and ResizeToContents asks the delegate for a size hint
        # for every cell of every column on any geometry change, which built a
        # QTextDocument per cell and made dragging the mouse across the table
        # crawl. The explicit widths set after the fill are the intended ones
        # anyway, and under ResizeToContents they were being discarded.
        from PySide6.QtWidgets import QAbstractItemView, QHeaderView

        self.table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Interactive)
        # Rows are picked with the tick box in the first column, so dragging
        # across the table should scroll it rather than sweep a selection out
        # behind the cursor and repaint every row it touches.
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        layout.addWidget(self.table, 1)

        # Empty until a copy reports what it put on the clipboard.
        self.foot = QLabel()
        self.foot.setWordWrap(True)
        muted(self.foot)
        layout.addWidget(self.foot)

        close = QPushButton("Close")
        close.clicked.connect(self.accept)
        bottom = QHBoxLayout()
        bottom.addStretch(1)
        bottom.addWidget(close)
        layout.addLayout(bottom)

        self.table.itemChanged.connect(self._on_item_changed)
        # Typing into a Qt table searches the column the cursor happens to be
        # in, so a click on a reference cell turned every later keystroke into a
        # search for an author. Printable keys go to the search box instead,
        # which searches one thing and says which.
        self.table.installEventFilter(self)
        self._fill()

    def eventFilter(self, obj, event):
        if obj is self.table and event.type() == QEvent.Type.KeyPress:
            text = event.text()
            if text and text.isprintable() and not event.modifiers() & (
                    Qt.KeyboardModifier.ControlModifier
                    | Qt.KeyboardModifier.AltModifier):
                self.search.setFocus()
                self.search.setText(self.search.text() + text)
                return True
        return super().eventFilter(obj, event)

    # -- selection ----------------------------------------------------------

    def _on_item_changed(self, item):
        if item.column() != COL_PICK:
            return
        name_item = self.table.item(item.row(), COL_PICK + 1)
        if name_item is None:
            return
        if item.checkState() == Qt.CheckState.Checked:
            self._ticked.add(name_item.text())
        else:
            self._ticked.discard(name_item.text())

    def selected_materials(self) -> list[str]:
        """Every ticked material: those the table lists now, in its order, then
        those ticked under an earlier search. Until 2026-10-26 only the rows of
        the current search counted, so ticking PCBM, searching for MAPbI3 and
        ticking it plotted MAPbI3 alone."""
        listed = [s.material for s in self._listed()]
        shown = [m for m in listed if m in self._ticked]
        rest = [m for m in self._all_names() if m in self._ticked and m not in shown]
        return shown + rest + sorted(self._ticked - set(shown) - set(rest))

    def _cap_note_rows(self) -> None:
        """Let the note column take the spare width, and stop rows growing.

        `resizeRowsToContents` sizes a row to the tallest cell in it, which for
        this table is always the note, and a 1800 character note then makes a
        row twenty lines deep and pushes every other material off the screen.
        The row is capped at NOTE_LINES instead. Qt clips the rest of the cell,
        which is why the whole note is on the tooltip.
        """
        from PySide6.QtGui import QFontMetrics
        from PySide6.QtWidgets import QHeaderView

        header = self.table.horizontalHeader()
        note = self.table.columnCount() - 1
        header.setSectionResizeMode(note, QHeaderView.ResizeMode.Stretch)
        line = QFontMetrics(self.table.font()).lineSpacing()
        ceiling = NOTE_LINES * line + 8
        for row in range(self.table.rowCount()):
            if self.table.rowHeight(row) > ceiling:
                self.table.setRowHeight(row, ceiling)

    def _clear_ticks(self):
        self._ticked.clear()
        self._fill()

    def plot_selected(self):
        names = self.selected_materials()
        if not names:
            QMessageBox.information(
                self, "Nothing selected",
                "Tick one or more materials in the first column, then press "
                "Plot selected.")
            return
        if self.db is None:
            QMessageBox.information(
                self, "No workbook",
                "This dialog was opened without a materials workbook, so the "
                "curves behind these rows cannot be read.")
            return
        from .nk_plot_dialog import NkPlotDialog
        NkPlotDialog(self.db, names, parent=self).exec()

    # -- data ---------------------------------------------------------------

    def _on_crossover_toggled(self, on: bool):
        """Change the rule, drop the cached verdicts, and redraw."""
        from PySide6.QtCore import QSettings

        from tmm.nk_quality import set_crossover_grading

        set_crossover_grading(on)
        from tmm.version import SETTINGS_APP, SETTINGS_ORG

        QSettings(SETTINGS_ORG, SETTINGS_APP).setValue(
            CROSSOVER_KEY, bool(on))
        if self.db is not None:
            self.db.clear_quality_cache()
        self._fill()
        # The stack table behind this window shows the same verdicts.
        parent = self.parent()
        if parent is not None and hasattr(parent, "editor"):
            parent.editor.refresh_kk_column()

    def _grades_for(self, record):
        """
        The two verdicts to show for one row, as (kk, sub-gap) strings.

        The workbook stores both, precomputed, which is what lets this window
        open without running a hundred transforms. Those stored strings were
        written under the default rule, which since 4.75 is crossover grading
        on, so they are exactly right while it is ticked and stale the moment it
        is not. Under the other rule, and for a column with nothing stored, the
        verdicts are recomputed from the numbers. Until 5.4.15 this test was
        the wrong way round, a leftover from when the default was off: with
        the box ticked every row was recomputed to the answer already stored,
        about 14 s for the 490 columns, and toggling "Materials in stack" off
        froze the window for that long.
        """
        stored = bool(record.kk) and bool(record.sub_gap)
        if self.db is None or (self.crossover_grading.isChecked() and stored):
            return record.kk, record.sub_gap
        try:
            return (self.db.kk_quality(record.material).label(),
                    self.db.sub_gap_quality(record.material).label())
        except Exception:
            return record.kk, record.sub_gap

    def _holes_for(self, record):
        """Where this row's k is zero with absorption on both sides of it."""
        from tmm.nk_quality import UnresolvedK

        if self.db is None:
            return UnresolvedK()
        try:
            return self.db.unresolved_k(record.material)
        except Exception:
            return UnresolvedK()

    def _all_names(self):
        """
        Every material this window can list.

        The Sources sheet when there is one, and the database's own names when
        there is not, so a workbook assembled by hand still shows its materials
        with nothing claimed about where they came from.
        """
        names = set(self.sources)
        if self.db is not None:
            names.update(getattr(self.db, "names", ()))
        return sorted(names, key=str.lower)

    def _listed(self):
        names = (self.stack_materials if self.stack_only.isChecked()
                 else self._all_names())
        # Matched against the material name with its tags stripped and its
        # subscripts flattened, so "MAPbI3" finds "MAPbI₃ [1.61] (Haddad
        # 2020)". The reference, the DOI and the note are deliberately not
        # searched: a material is what this table is a list of, and a query
        # that also matched authors would answer "Ag" with Aguilar.
        # Since 2026-11-26 by the dropdowns' rule (match_material): the material
        # itself, then names that begin with the query, and a substring only
        # when nothing begins with it, so "ITO" no longer lists MAPbI3 on ITO.
        keep = set(match_material(self.search.text(), names))
        keep &= set(match_author(self.author_search.text(), names))
        seen, out = set(), []
        for n in names:
            if n not in keep:
                continue
            if n in seen:
                continue
            seen.add(n)
            s = lookup(self.sources, n)
            if s is None:
                # In the workbook, with no row in the Sources sheet. That is a
                # material whose origin is not recorded, which is what the table
                # exists to make visible: dropping it said instead that the
                # material was not there at all.
                s = MaterialSource(material=n)
            out.append(s)
        return out

    def _fill(self):
        rows = self._listed()
        # Blocked while filling: setItem fires itemChanged, and the handler
        # would read a half-built row and drop every tick it was meant to keep.
        self.table.blockSignals(True)
        self.table.setRowCount(len(rows))
        for i, s in enumerate(rows):
            pick = QTableWidgetItem()
            pick.setFlags(Qt.ItemFlag.ItemIsUserCheckable
                          | Qt.ItemFlag.ItemIsEnabled)
            # Ticks survive a refilter. Re-reading them from the widgets would
            # lose every tick the moment the "only this stack" box is toggled,
            # which is exactly when a comparison is being set up.
            pick.setCheckState(Qt.CheckState.Checked
                               if s.material in self._ticked
                               else Qt.CheckState.Unchecked)
            self.table.setItem(i, COL_PICK, pick)
            kk_text, gap_text = self._grades_for(s)
            # A column can pass both grades and still have a band in the middle
            # where k is zero because nothing could resolve it. Neither grade
            # sees that, so the sub-gap cell carries it: the verdict is marked
            # with an asterisk and the tooltip says which band and what it means.
            holes = self._holes_for(s)
            gap_short = gap_text.split(" (")[0] or "-"
            if not holes.clean:
                gap_short = f"{gap_short}*"
                gap_text = f"{gap_text}\n\n{holes.detail()}"
            cells = [s.material, s.status, kk_text.split(" (")[0] or "-",
                     gap_short,
                     s.display_source(), s.doi, s.note]
            for j, v in enumerate(cells, start=1):
                item = QTableWidgetItem(v)
                # the KK cell shows the verdict and carries the number behind it
                item.setToolTip({3: kk_text, 4: gap_text}.get(j) or v)
                self.table.setItem(i, j, item)
        self.table.blockSignals(False)
        self.table.resizeRowsToContents()
        for column, width in enumerate((28, 150, 80, 80, 80, 330, 190)):
            self.table.setColumnWidth(column, width)
        self._cap_note_rows()
        total = len(self.stack_materials) if self.stack_only.isChecked() else len(self.sources)
        self.count_label.setText(f"{len(rows)} of {total}"
                                 if len(rows) != total else f"{total} materials")

        scope = (self.stack_materials if self.stack_only.isChecked()
                 else self._all_names())
        if not self.sources:
            from tmm.sources import LAST_LOAD_NOTE

            where = f" ({self.workbook})" if self.workbook else ""
            why = f" Reason: {LAST_LOAD_NOTE}." if LAST_LOAD_NOTE else ""
            self.intro.setText(
                f"<b>This workbook{where} carries no Sources sheet, so nothing "
                f"is recorded about where any of its {len(scope)} materials came "
                f"from.</b> They are listed below and are perfectly usable; they "
                f"simply cannot be attributed, and a published result that "
                f"depends on one has no citation to give.{why} The workbook "
                f"shipped with this application has the sheet: load it from the "
                f"toolbar, or put its nk_data.xlsx beside the executable.")
        else:
            # (2026-11-26, Herman) The bold count ("260 of 683 materials verified
            # against published data, 146 attributed by the author") and the
            # sentence on unverified materials are gone: every source has been
            # checked, and the count only separated exact from traced matches.
            self.intro.setText(
                "Cite the sources of every material a published result depends on.")

    # -- clipboard ----------------------------------------------------------

    def _refs(self):
        """The references of the ticked materials only (Kurt, 2026-11-01: it
        copied every listed row, ticked or not)."""
        return citations_for(self.sources, self.selected_materials())

    def _nothing_ticked(self) -> bool:
        if self.selected_materials():
            return False
        QMessageBox.information(self, "Nothing ticked",
                                "Tick the materials whose references you want, "
                                "in the first column.")
        return True

    def copy_refs(self):
        if self._nothing_ticked():
            return
        refs = self._refs()
        if not refs:
            QMessageBox.information(
                self, "Nothing to copy",
                "None of the ticked materials has a verified source.")
            return
        # (2026-11-26) 312 references already end with their DOI link; adding it
        # again wrote it twice ("... 3416-3419. https://doi.org/X https://doi.org/X")
        text = "\n".join(f"[{i}] {s.plain_reference()}"
                         + (f" https://doi.org/{s.doi}"
                            if s.doi and s.doi.lower() not in s.plain_reference().lower() else "")
                         for i, s in enumerate(refs, start=1))
        QApplication.clipboard().setText(text)
        self.foot.setText(f"Copied {len(refs)} reference(s) to the clipboard.")

    def copy_bibtex(self):
        """
        A BibTeX skeleton, deliberately minimal.

        Only the DOI is filled in from data. Author and title are left as the
        catalog's free-text reference in a comment rather than parsed into
        fields, because splitting a citation string into BibTeX fields by
        pattern is exactly the kind of guess that produces a wrong reference
        list. Let the reference manager resolve the DOI.
        """
        if self._nothing_ticked():
            return
        refs = [s for s in self._refs() if s.doi]
        if not refs:
            QMessageBox.information(
                self, "Nothing to copy",
                "None of the ticked materials has a DOI recorded.")
            return
        out = []
        for s in refs:
            key = s.material.replace(" ", "").replace(".", "")
            out.append(f"% {s.plain_reference()}\n"
                       f"@misc{{{key},\n  note = {{Optical constants for "
                       f"{s.material}}},\n  doi = {{{s.doi}}}\n}}")
        QApplication.clipboard().setText("\n\n".join(out))
        self.foot.setText(
            f"Copied {len(refs)} DOI-only BibTeX entries. Resolve them in your "
            f"reference manager to fill in author and title.")

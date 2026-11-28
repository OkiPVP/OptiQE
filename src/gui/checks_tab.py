"""
Consistency tab: one place that runs every self-check the tool can perform and
says, in order of severity, what is wrong.

The panel computes no physics of its own. It reads the results the other tabs
already produced and grades them, which is deliberate: a check that re-derived a
number could disagree with the tab that reported it and there would be no way to
tell which was right. Everything here is a verdict on an existing number.

Reading it: work top to bottom. Failures come first because they are violations
of conservation laws or definitions, so they are true regardless of what the rest
of the analysis says, and because most of them invalidate the numbers below them.
Select any row to see what it means and what to change.
"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QBrush, QColor, QFont
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QLabel, QPushButton, QTableWidget,
    QTableWidgetItem, QTextBrowser, QFileDialog, QMessageBox, QCheckBox,
)

from tmm import checks as chk

from .flow_layout import flow_strip
from .scroll_guard import harden_focus
from .clipboard import copy_button
from .theme import (empty_message, muted, run_action, status_color,
                    style_result_table)

COLUMNS = ["Status", "Group", "Device", "Check", "Detail"]

_SYMBOL = {chk.OK: "PASS", chk.WARN: "WARN", chk.FAIL: "FAIL", chk.SKIP: "n/a"}


class ChecksTab(QWidget):
    """
    gather_fn is supplied by the main window and returns the keyword arguments for
    tmm.checks.run_checks, collected from whatever the session currently holds. It
    returns None when nothing has been computed yet.
    """

    def __init__(self, gather_fn, parent=None):
        super().__init__(parent)
        self.gather_fn = gather_fn
        self.report: chk.CheckReport | None = None

        layout = QVBoxLayout(self)

        # A wrapping strip rather than a QHBoxLayout. A horizontal box reports
        # the sum of its children as its minimum width and refuses to go
        # narrower, and this row's two buttons and checkbox sum to 1349 px once
        # the text is rendered at 150% Windows scaling. That figure became the
        # minimum width of the whole window, because a stacked widget takes the
        # widest of its pages, and 1349 does not fit the 1280 logical pixels a
        # 1920x1080 screen has at 150%. A window that cannot be made as narrow
        # as the screen cannot be placed on it. Flowing the row lets it take two
        # lines instead and drops the floor to the widest single control.
        top_holder = QWidget()
        top = flow_strip(top_holder, margin=0, hspace=6, vspace=4)
        self.run_btn = QPushButton("Run all checks")
        # The one action this view exists to perform. Filled rather than outlined,
        # and sized from its own text: as a bold default-styled button it was
        # wider than the padding allowed and lost its first character.
        self.run_btn.clicked.connect(self.run_checks)
        self.run_btn.setToolTip("Grade the stack, the loaded measurements and the last IQE analysis against every consistency test. Failures are listed first.")
        run_action(self.run_btn)
        self.export_btn = QPushButton("Export report...")
        self.export_btn.setToolTip("Save the result of every check, with its threshold and detail, to a file.")
        self.export_btn.clicked.connect(self.export_report)
        self.export_btn.setEnabled(False)
        # The report is already prose, so the clipboard gets exactly the file's
        # text rather than a table: there is nothing to re-separate.
        self.copy_btn = copy_button(
            lambda: self.report.as_text() if self.report else "",
            "Copy the consistency report to the clipboard.")
        self.copy_btn.setEnabled(False)
        self.problems_only = QCheckBox("Show failures and warnings only")
        self.problems_only.setToolTip("Hide the checks that passed and those that do not apply.")
        self.problems_only.toggled.connect(self._fill_table)
        top.addWidget(self.run_btn)
        top.addWidget(self.export_btn)
        top.addWidget(self.copy_btn)
        top.addWidget(self.problems_only)
        layout.addWidget(top_holder)

        # Blank until there is a verdict to state. The invitation to press the
        # button is on the empty table, where the results will appear, and
        # printing it twice made the tab look like it was insisting.
        self.headline = QLabel("")
        self.headline.setWordWrap(True)
        font = QFont()
        font.setPointSize(max(font.pointSize() + 2, 12))
        font.setBold(True)
        self.headline.setFont(font)
        layout.addWidget(self.headline)

        self.context_label = QLabel("")
        self.context_label.setWordWrap(True)
        layout.addWidget(self.context_label)

        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setObjectName("checksTable")   # gray selection, see theme.py
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.setMinimumHeight(240)
        # Sized before there is anything to size to. ResizeToContents on an
        # empty table gives every narrow column the width of its own heading
        # and hands the rest to Detail, so the four that matter were crushed
        # into the first two hundred pixels above six hundred pixels of white.
        for column, width in enumerate((70, 120, 150, 320)):
            self.table.setColumnWidth(column, width)
        self.table.itemSelectionChanged.connect(self._show_meaning)
        layout.addWidget(self.table, stretch=2)

        self.detail = QTextBrowser()
        self.detail.setMinimumHeight(130)
        self.detail.setPlainText(
            "Select a row to see what the check means and what to change.")
        layout.addWidget(self.detail, stretch=1)

        style_result_table(self.table)
        empty_message(self.table,
                      "Click Run all checks to grade this stack and its "
                      "measurements against twenty-seven tests.")
        muted(self.context_label)
        harden_focus(self)

    # -- running -------------------------------------------------------------

    def run_checks(self):
        try:
            kwargs = self.gather_fn()
        except Exception as e:
            QMessageBox.critical(self, "Could not collect the results", str(e))
            return
        if kwargs is None:
            kwargs = {}
        self.report = chk.run_checks(**kwargs)
        self.export_btn.setEnabled(True)
        self.copy_btn.setEnabled(True)

        self.headline.setText(self.report.headline())
        self.headline.setStyleSheet(f"color: {status_color(self.report.worst())};")
        n = self.report.counts()
        context = "  ".join(self.report.context)
        self.context_label.setText(
            f"{n[chk.OK]} passed, {n[chk.WARN]} warning(s), {n[chk.FAIL]} failed, "
            f"{n[chk.SKIP]} not applicable."
            + (f"   {context}" if context else ""))
        self._fill_table()

    def _ordered(self) -> list:
        """Failures first, then warnings, then the passes grouped as defined."""
        if self.report is None:
            return []
        if self.problems_only.isChecked():
            return self.report.problems()
        rest = [c for c in self.report.checks if not c.is_problem]
        order = {g: i for i, g in enumerate(chk.GROUPS)}
        rest.sort(key=lambda c: (order.get(c.group, 99), c.subject, c.name))
        return self.report.problems() + rest

    def _fill_table(self):
        rows = self._ordered()
        self.table.setRowCount(len(rows))
        self._rows = rows
        for r, c in enumerate(rows):
            colour = QBrush(QColor(status_color(c.status)))
            cells = [_SYMBOL.get(c.status, c.status), c.group, c.subject, c.name, c.detail]
            for col, text in enumerate(cells):
                item = QTableWidgetItem(text)
                if col == 0:
                    item.setForeground(colour)
                    bold = QFont()
                    bold.setBold(True)
                    item.setFont(bold)
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                elif c.status == chk.FAIL:
                    item.setForeground(colour)
                self.table.setItem(r, col, item)
        self.table.resizeColumnsToContents()
        if rows:
            self.table.selectRow(0)
        else:
            self.detail.setPlainText(
                "Nothing to show. Untick the filter to see the checks that passed.")

    def _show_meaning(self):
        row = self.table.currentRow()
        rows = getattr(self, "_rows", [])
        if row < 0 or row >= len(rows):
            return
        c = rows[row]
        who = f" [{c.subject}]" if c.subject else ""
        lines = [f"{_SYMBOL.get(c.status, c.status)}  {c.name}{who}",
                 f"Group: {c.group}", ""]
        if c.detail:
            lines += [c.detail, ""]
        # `meaning` says what a failure means and what to change, so it is shown
        # only when there is a failure to explain. Printing it under a PASS said
        # "light is being created or destroyed somewhere in the solve" beneath a
        # check that had just passed at 0.004%, which reads as a contradiction
        # and cost a reader real time. The text report has always suppressed it
        # this way; only this panel did not.
        if c.status == chk.SKIP:
            lines.append("This check did not run because the result it needs is "
                         "not available yet.")
        elif c.is_problem and c.meaning:
            lines.append(c.meaning)
        elif c.meaning:
            lines.append("This check passed, so none of the following applies "
                         "here. It is what the check is looking for, and what "
                         "the message would say if it failed:")
            lines.append("")
            lines.append(c.meaning)
        else:
            lines.append("No further action needed.")
        self.detail.setPlainText("\n".join(lines))

    # -- export ---------------------------------------------------------------

    def export_report(self):
        if self.report is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export consistency report",
                                              "consistency_report.txt",
                                              "Text files (*.txt);;All files (*)")
        if not path:
            return
        try:
            with open(path, "w", encoding="utf-8") as f:
                f.write(self.report.as_text())
        except Exception as e:
            QMessageBox.critical(self, "Export failed", str(e))
            return
        QMessageBox.information(self, "Exported", f"Wrote the report to:\n{path}")

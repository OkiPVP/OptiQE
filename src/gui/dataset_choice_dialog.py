"""
What the choice of optical constant dataset costs, for one layer, in mA/cm².

The library holds several determinations of most common materials: five
methylammonium lead iodides, six indium tin oxides, four PCBMs. Choosing between
them has been a matter of picking a citation, because the only way to find out
what the choice was worth was to swap the layer by hand and recompute, once per
candidate.

This dialog does that sweep and reports it. One layer is varied, everything else
is held exactly as the user has it, and the absorber photocurrent is given for
each candidate against the one currently selected.

Read the two quality columns next to the numbers rather than the numbers alone.
The usual pattern, and the reason the companion paper exists, is that a dataset
carrying an absorption floor collects photocurrent the real film does not: on
the five perovskite datasets the two graded Clean agree to 0.05 mA/cm², while
the one graded Severe comes out 3.8 mA/cm² higher on the same 600 nm film. That
is not a disagreement about the material. It is one dataset absorbing below its
own band gap.
"""

from __future__ import annotations

import csv

from PySide6.QtCore import Qt
from PySide6.QtGui import QBrush, QColor, QFont
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QTableWidget,
    QTableWidgetItem, QFileDialog, QMessageBox,
)

from tmm.dataset_choice import compare_datasets, spread_of

from .notation import CSV_ENCODING
from .scroll_guard import harden_focus
from .clipboard import copy_button, rows_text
from .theme import muted, status_color, style_result_table

COLUMNS = ["Dataset", "J_sc absorber", "Δ", "Δ %",
           "Kramers-Kronig", "Sub-gap", "Covers range"]

#: Grades that mean the dataset reports absorption where the real film has none.
_FLOORING = {"Floor", "Severe"}


class DatasetChoiceDialog(QDialog):
    """
    `applied` is called with the chosen material name when the user presses
    Apply, so the stack can adopt it without retyping.
    """

    def __init__(self, db, layers, thicknesses, lam, flux, active_index,
                 layer_index, solve_kwargs=None, sources=None,
                 on_apply=None, parent=None):
        super().__init__(parent)
        self.on_apply = on_apply
        self.layer_name = layers[layer_index]
        self.setWindowTitle(f"Impact of dataset choice for {self.layer_name}")
        self.resize(860, 460)

        layout = QVBoxLayout(self)

        self.results = compare_datasets(
            db, layers, thicknesses, lam, flux, active_index, layer_index,
            solve_kwargs=solve_kwargs, sources=sources)
        self.results.sort(key=lambda r: -r.jsc_absorber)

        is_absorber = layer_index == active_index
        head = QLabel()
        head.setWordWrap(True)
        font = QFont()
        font.setBold(True)
        head.setFont(font)
        spread = spread_of(self.results)
        if spread:
            head.setText(
                f"{spread['n']} datasets for this layer span "
                f"{spread['range']:.3f} mA/cm² of absorber photocurrent, "
                f"{spread['range_pct']:.1f}% of the current result.")
            head.setStyleSheet(
                f"color: {status_color('fail' if spread['range_pct'] >= 5 else ('warn' if spread['range_pct'] >= 1 else 'ok'))};")
        else:
            head.setText("Only one dataset in the library for this material, "
                         "so there is nothing to compare it against.")
        layout.addWidget(head)

        sub = QLabel(
            f"Varying <b>{self.layer_name}</b>"
            + (" , which is the absorber" if is_absorber else
               " , a parasitic layer; the photocurrent shown is the absorber's")
            + f". Every other layer, thickness and setting is exactly as in the "
              f"stack. Computed over {lam.min():.0f} to {lam.max():.0f} nm.")
        sub.setWordWrap(True)
        muted(sub)
        layout.addWidget(sub)

        self.table = QTableWidget(len(self.results), len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        for row, r in enumerate(self.results):
            name = r.material + ("   (current)" if r.is_current else "")
            cells = [
                name,
                f"{r.jsc_absorber:.3f}",
                "-" if r.is_current else f"{r.delta:+.3f}",
                "-" if r.is_current else f"{r.delta_pct:+.2f}",
                r.kk or "n/a",
                r.sub_gap or "n/a",
                "yes" if r.covers_range else
                f"held outside {r.coverage[0]:.0f}-{r.coverage[1]:.0f} nm",
            ]
            for col, text in enumerate(cells):
                item = QTableWidgetItem(text)
                if col in (1, 2, 3):
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight
                                          | Qt.AlignmentFlag.AlignVCenter)
                if r.is_current:
                    bold = QFont()
                    bold.setBold(True)
                    item.setFont(bold)
                # A flooring dataset and a held one are the two ways a number in
                # this table can be larger than the film really is, so both are
                # colored rather than left to the reader to notice.
                if col == 5 and r.sub_gap in _FLOORING:
                    item.setForeground(QBrush(QColor(status_color("warn"))))
                if col == 6 and not r.covers_range:
                    item.setForeground(QBrush(QColor(status_color("warn"))))
                self.table.setItem(row, col, item)
        self.table.resizeColumnsToContents()
        style_result_table(self.table)
        layout.addWidget(self.table, stretch=1)

        note = QLabel(
            "A dataset whose sub-gap grade is Floor or Severe reports absorption "
            "below the material's own band gap, so it collects photocurrent the "
            "real film does not, and it will usually sit near the top of this "
            "table for that reason rather than because the film is better. A row "
            "marked held was not measured over the whole range and its edge value "
            "is being carried across the rest.")
        note.setWordWrap(True)
        muted(note)
        layout.addWidget(note)

        buttons = QHBoxLayout()
        self.apply_btn = QPushButton("Use the selected dataset")
        self.apply_btn.setToolTip(
            "Set this layer to the highlighted dataset and close. The stack is "
            "not recomputed until you press Compute.")
        self.apply_btn.clicked.connect(self._apply)
        self.apply_btn.setEnabled(on_apply is not None and bool(self.results))
        export = QPushButton("Export table...")
        export.clicked.connect(self._export)
        copy = copy_button(
            self._table_text,
            "Copy the comparison to the clipboard, tab separated.")
        close = QPushButton("Close")
        close.clicked.connect(self.accept)
        buttons.addWidget(self.apply_btn)
        buttons.addWidget(export)
        buttons.addWidget(copy)
        buttons.addStretch(1)
        buttons.addWidget(close)
        layout.addLayout(buttons)

        for row, r in enumerate(self.results):
            if r.is_current:
                self.table.selectRow(row)
                break
        harden_focus(self)

    def _selected(self):
        row = self.table.currentRow()
        if 0 <= row < len(self.results):
            return self.results[row]
        return None

    def _apply(self):
        chosen = self._selected()
        if chosen is None or self.on_apply is None:
            return
        self.on_apply(chosen.material)
        self.accept()

    def _table_text(self) -> str:
        """The comparison table, same rows and same order as the file."""
        return rows_text(COLUMNS, [
            [r.material, f"{r.jsc_absorber:.6f}", f"{r.delta:.6f}",
             f"{r.delta_pct:.4f}", r.kk, r.sub_gap,
             "yes" if r.covers_range else
             f"held outside {r.coverage[0]:.0f}-{r.coverage[1]:.0f} nm"]
            for r in self.results],
            notes=[f"dataset choice for layer: {self.layer_name}"])

    def _export(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Export dataset comparison", "dataset_choice.csv",
            "CSV (*.csv)")
        if not path:
            return
        try:
            with open(path, "w", newline="", encoding=CSV_ENCODING) as fh:
                w = csv.writer(fh)
                w.writerow([f"# dataset choice for layer: {self.layer_name}"])
                w.writerow(COLUMNS)
                for r in self.results:
                    w.writerow([r.material, f"{r.jsc_absorber:.6f}",
                                f"{r.delta:.6f}", f"{r.delta_pct:.4f}",
                                r.kk, r.sub_gap,
                                "yes" if r.covers_range else
                                f"held outside {r.coverage[0]:.0f}-{r.coverage[1]:.0f} nm"])
        except Exception as e:
            QMessageBox.critical(self, "Export failed", str(e))

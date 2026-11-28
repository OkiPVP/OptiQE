"""
Optical loss budget dialog: the photocurrent waterfall plus its table.

Every row is a current in mA/cm^2, so the terms add up to the current the incident
spectrum carries over the modeled range. The parasitic rows are itemized per
layer rather than lumped together, because a single "parasitic losses" number
tells you there is a problem and an itemized one tells you which layer to change.

The residual row is worth reading. The budget is exact arithmetic on the TMM
output, so anything left over is the model's own energy leak weighted by the
photon flux, not a bookkeeping error here.
"""

from __future__ import annotations

import csv
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QTableWidget,
    QTableWidgetItem, QFileDialog, QMessageBox, QScrollArea, QWidget,
)

from tmm.loss_budget import loss_budget

from .plot_canvas import LossBudgetPlot
from .scroll_guard import harden_focus
from .clipboard import copy_button, rows_text
from .theme import style_result_table
from .notation import CSV_ENCODING

COLUMNS = ["Term", "mA/cm²", "% of incident", "Detail"]


class LossBudgetDialog(QDialog):
    def __init__(self, result, layer_names, active_layer, flux, lam_nm, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Optical loss budget")
        self.setWindowFlags(self.windowFlags() | Qt.WindowType.WindowMaximizeButtonHint)
        screen_w = getattr(parent, "screen_w", 1280)
        screen_h = getattr(parent, "screen_h", 900)
        self.resize(max(int(screen_w * 0.8), 900), max(int(screen_h * 0.8), 680))

        self.budget = loss_budget(result, layer_names, active_layer, flux, lam_nm)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea(); scroll.setWidgetResizable(True)
        outer.addWidget(scroll)
        content = QWidget(); scroll.setWidget(content)
        layout = QVBoxLayout(content)

        b = self.budget
        head = QLabel(
            f"Over {lam_nm.min():.0f} to {lam_nm.max():.0f} nm the incident spectrum carries "
            f"{b.incident:.3f} mA/cm². Of that, {b.absorber:.3f} mA/cm² "
            f"({100*b.absorber/max(b.incident,1e-9):.1f}%) is absorbed in the active layer. "
            f"This is an optical ceiling: it assumes every absorbed photon is collected.")
        head.setWordWrap(True)
        layout.addWidget(head)

        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        rows = b.as_rows()
        self.table.setRowCount(len(rows) + 1)
        for r, (name, current, pct, detail) in enumerate(rows):
            self.table.setItem(r, 0, QTableWidgetItem(name))
            self.table.setItem(r, 1, QTableWidgetItem(f"{current:.4f}"))
            self.table.setItem(r, 2, QTableWidgetItem(f"{pct:.2f}"))
            self.table.setItem(r, 3, QTableWidgetItem(detail))
        last = len(rows)
        self.table.setItem(last, 0, QTableWidgetItem("Unaccounted (model energy leak)"))
        self.table.setItem(last, 1, QTableWidgetItem(f"{b.residual:.5f}"))
        self.table.setItem(last, 2, QTableWidgetItem(
            f"{100*b.residual/max(b.incident,1e-9):.3f}"))
        self.table.setItem(last, 3, QTableWidgetItem(
            "should be ~0; a front glass slab currently leaves about 0.1% here"))
        self.table.resizeColumnsToContents()
        self.table.setMinimumHeight(240)
        layout.addWidget(self.table)

        btns = QHBoxLayout()
        self.export_btn = QPushButton("Export table...")
        self.export_btn.clicked.connect(self.export)
        self.copy_btn = copy_button(
            lambda: rows_text(COLUMNS,
                              [(name, f"{current:.6g}", f"{pct:.4g}", detail)
                               for name, current, pct, detail in self.budget.as_rows()]),
            "Copy the loss budget to the clipboard, tab separated.")
        close = QPushButton("Close")
        close.clicked.connect(self.accept)
        btns.addWidget(self.export_btn)
        btns.addWidget(self.copy_btn)
        btns.addWidget(close)
        btns.addStretch(1)
        layout.addLayout(btns)

        self.plot = LossBudgetPlot()
        self.plot.setMinimumHeight(330)
        self.plot.plot(self.budget)
        layout.addWidget(self.plot, stretch=1)

        style_result_table(self.table)
        harden_focus(self)

    def export(self):
        path, _ = QFileDialog.getSaveFileName(self, "Export loss budget", "loss_budget.csv",
                                              "CSV files (*.csv);;All files (*)")
        if not path:
            return
        try:
            # csv.writer rather than hand-rolled quoting: the "other layers" row
            # lists its members comma separated, so the detail field regularly
            # contains the delimiter and a quote inside a layer name would have
            # broken the file outright.
            with open(path, "w", newline="", encoding=CSV_ENCODING) as f:
                writer = csv.writer(f)
                writer.writerow(COLUMNS)
                for name, current, pct, detail in self.budget.as_rows():
                    writer.writerow([name, f"{current:.6g}", f"{pct:.4g}", detail])
                leak = 100 * self.budget.residual / max(self.budget.incident, 1e-9)
                writer.writerow(["Unaccounted (model energy leak)",
                                 f"{self.budget.residual:.6g}", f"{leak:.4g}", ""])
        except Exception as e:
            QMessageBox.critical(self, "Export failed", str(e))
            return
        QMessageBox.information(self, "Exported", f"Wrote the loss budget to:\n{path}")

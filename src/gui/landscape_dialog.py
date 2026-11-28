"""
Generic cost-landscape dialog.

Any fit in the program can hand this a callable and a list of parameters it is
willing to walk, and get back a picture of the surface being minimized rather than
a single optimum. That distinction has mattered repeatedly here: roughness trades
against layer thickness, and the ambipolar model's two dimensionless groups trade
against each other, and in both cases the optimizer returns a confident-looking
number from a valley floor that is flat for a decade.

The dialog reports three things the optimizer does not: where the minimum is, how
wide the indistinguishable region around it is, and how far the quantity you
actually care about moves across that region. The third is the systematic
uncertainty to quote.
"""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QFormLayout, QGroupBox, QLabel,
    QPushButton, QComboBox, QDoubleSpinBox, QSpinBox, QCheckBox, QApplication,
    QMessageBox, QProgressBar, QScrollArea, QWidget, QFileDialog,
)

from tmm.landscape import Axis, scan_landscape, summarize

from .work import announced
from .plot_canvas import LandscapePlot
from .scroll_guard import harden_focus
from .clipboard import copy_button, rows_text
from .i18n import skip
from .notation import CSV_ENCODING, ScientificSpinBox


class ScanParam:
    """One parameter the caller is willing to scan."""

    def __init__(self, key: str, label: str, value: float, lo: float, hi: float,
                 log: bool = False, unit: str = ""):
        self.key = key
        self.label = label
        self.value = value
        self.lo = lo
        self.hi = hi
        self.log = log
        self.unit = unit

    @property
    def display(self) -> str:
        return f"{self.label} ({self.unit})" if self.unit else self.label


class AxisBox(QGroupBox):
    def __init__(self, title: str, params: list, optional: bool, parent=None):
        super().__init__(title, parent)
        self.params = params
        form = QFormLayout(self)

        self.enabled = QCheckBox("Scan this axis")
        self.enabled.setChecked(not optional)
        if not optional:
            self.enabled.setEnabled(False)
        form.addRow(self.enabled)

        self.combo = QComboBox()
        for p in params:
            self.combo.addItem(p.display, p.key)
        self.combo.currentIndexChanged.connect(self._sync_range)
        form.addRow("Parameter:", self.combo)

        # significant figures and "1.3e-1" accepted, as in the parameter table of
        # the fC tab: four decimals print 1e-7 as zero
        self.lo = ScientificSpinBox(decimals=4); self.lo.setRange(-1e12, 1e12)
        self.hi = ScientificSpinBox(decimals=4); self.hi.setRange(-1e12, 1e12)
        self.points = QSpinBox(); self.points.setRange(3, 201); self.points.setValue(25)
        self.log = QCheckBox("Logarithmic spacing")
        form.addRow("From:", self.lo)
        form.addRow("To:", self.hi)
        form.addRow("Points:", self.points)
        form.addRow(self.log)

        self._sync_range()

    def _sync_range(self):
        p = self._param()
        if p is None:
            return
        # a sensible default window around the current value, clipped to bounds
        if p.log and p.value > 0:
            lo, hi = p.value / 10.0, p.value * 10.0
        else:
            span = abs(p.value) if p.value else 1.0
            lo, hi = p.value - span, p.value + span
        self.lo.setValue(max(lo, p.lo))
        self.hi.setValue(min(hi, p.hi))
        self.log.setChecked(p.log)

    def _param(self):
        key = self.combo.currentData()
        return next((p for p in self.params if p.key == key), None)

    def axis(self):
        if not self.enabled.isChecked():
            return None
        p = self._param()
        lo, hi = self.lo.value(), self.hi.value()
        if hi <= lo:
            return None
        n = self.points.value()
        if self.log.isChecked() and lo > 0:
            return Axis.logarithmic(p.key, lo, hi, n, p.display)
        return Axis.linear(p.key, lo, hi, n, p.display)


class LandscapeDialog(QDialog):
    def __init__(self, title: str, params: list, objective, base_params: dict,
                 extras_fn=None, parent=None):
        """
        params      ScanParam list, the parameters the caller allows scanning
        objective   objective(params: dict) -> cost
        base_params every parameter the objective needs, with its current value
        extras_fn   optional, params -> {name: value}, evaluated on the grid
        """
        super().__init__(parent)
        self.setWindowTitle(f"Cost landscape: {title}")
        self.setWindowFlags(self.windowFlags() | Qt.WindowType.WindowMaximizeButtonHint
                            | Qt.WindowType.WindowMinimizeButtonHint)
        screen_w = getattr(parent, "screen_w", 1280)
        screen_h = getattr(parent, "screen_h", 900)
        self.resize(max(int(screen_w * 0.85), 940), max(int(screen_h * 0.85), 700))

        self.objective = objective
        self.base_params = dict(base_params)
        self.extras_fn = extras_fn
        self.result = None

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea(); scroll.setWidgetResizable(True)
        outer.addWidget(scroll)
        content = QWidget(); scroll.setWidget(content)
        layout = QVBoxLayout(content)

        header = QLabel(
            "Walk one parameter to ask whether the data determines it, or two to ask "
            "whether they trade against each other. Read the width of the region "
            "that fits equally well, and how far the reported quantity moves "
            "across it.")
        header.setWordWrap(True)
        layout.addWidget(header)

        boxes = QHBoxLayout()
        self.axis_a = AxisBox("Axis 1", params, optional=False)
        self.axis_b = AxisBox("Axis 2 (optional)", params, optional=True)
        if len(params) > 1:
            self.axis_b.combo.setCurrentIndex(1)
        boxes.addWidget(self.axis_a)
        boxes.addWidget(self.axis_b)
        layout.addLayout(boxes)

        opts = QHBoxLayout()
        opts.addWidget(QLabel("Indistinguishable within:"))
        self.tolerance = QDoubleSpinBox()
        self.tolerance.setRange(0.1, 100.0)
        self.tolerance.setValue(5.0)
        self.tolerance.setSuffix(" %")
        opts.addWidget(self.tolerance)
        opts.addWidget(QLabel("Show:"))
        self.extra_combo = skip(QComboBox())
        opts.addWidget(self.extra_combo, stretch=1)
        layout.addLayout(opts)

        btns = QHBoxLayout()
        self.run_btn = QPushButton("Run scan")
        self.run_btn.clicked.connect(self.run)
        self.export_btn = QPushButton("Export grid...")
        self.export_btn.clicked.connect(self.export)
        self.export_btn.setEnabled(False)
        self.copy_btn = copy_button(
            self._grid_text,
            "Copy the cost grid to the clipboard, tab separated, one row per "
            "point.")
        self.copy_btn.setEnabled(False)
        btns.addWidget(self.run_btn)
        btns.addWidget(self.export_btn)
        btns.addWidget(self.copy_btn)
        btns.addStretch(1)
        layout.addLayout(btns)

        self.progress = QProgressBar()
        layout.addWidget(self.progress)

        self.summary = QLabel("Pick the axes and click Run scan.")
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)

        self.plot = LandscapePlot()
        self.plot.setMinimumHeight(380)
        layout.addWidget(self.plot, stretch=1)

        self.extra_combo.currentIndexChanged.connect(self._redraw)
        harden_focus(self)

    @announced
    def run(self):
        axes = [a for a in (self.axis_a.axis(), self.axis_b.axis()) if a is not None]
        if not axes:
            QMessageBox.warning(self, "Nothing to scan",
                                "Enable at least one axis with a valid range.")
            return
        if len(axes) == 2 and axes[0].key == axes[1].key:
            QMessageBox.warning(self, "Same parameter twice",
                                "The two axes must use different parameters.")
            return

        total = int(np.prod([len(a.values) for a in axes]))
        if total > 4000:
            reply = QMessageBox.question(
                self, "Large scan",
                f"This evaluates the model {total} times, which may take a while. Continue?")
            if reply != QMessageBox.StandardButton.Yes:
                return

        self.progress.setMaximum(total)
        self.progress.setValue(0)
        self.run_btn.setEnabled(False)

        def on_progress(done, _total):
            self.progress.setValue(done)
            if done % 5 == 0 or done == _total:
                QApplication.processEvents()

        try:
            self.result = scan_landscape(self.objective, axes, self.base_params,
                                         extras_fn=self.extras_fn,
                                         progress_callback=on_progress)
        except Exception as e:
            QMessageBox.critical(self, "Scan failed", str(e))
            return
        finally:
            self.run_btn.setEnabled(True)

        current = self.extra_combo.currentText()
        self.extra_combo.blockSignals(True)
        self.extra_combo.clear()
        self.extra_combo.addItem("(none)")
        for name in self.result.extras:
            self.extra_combo.addItem(name)
        pos = self.extra_combo.findText(current)
        self.extra_combo.setCurrentIndex(pos if pos >= 0 else (1 if self.result.extras else 0))
        self.extra_combo.blockSignals(False)

        self.export_btn.setEnabled(True)
        self.copy_btn.setEnabled(True)
        self._redraw()

    def _redraw(self):
        if self.result is None:
            return
        tol = self.tolerance.value() / 100.0
        region = self.result.degenerate_region(tol)
        key = self.extra_combo.currentText()
        self.plot.plot(self.result, region, None if key == "(none)" else key)

        lines = summarize(self.result, tol)
        if self.result.failures:
            lines.append(f"{self.result.failures} grid point(s) failed to evaluate.")
        self.summary.setText("\n".join(lines))

    def _grid_text(self) -> str:
        """The cost grid flattened to one row per point, as the file writes it."""
        r = self.result
        if r is None:
            return ""
        names = [a.key for a in r.axes]
        extras = list(r.extras)
        rows = []
        for idx in np.ndindex(*r.cost.shape):
            vals = [f"{a.values[i]:.8g}" for a, i in zip(r.axes, idx)]
            vals.append(f"{r.cost[idx]:.8g}")
            vals += [f"{r.extras[e][idx]:.8g}" for e in extras]
            rows.append(vals)
        return rows_text(names + ["cost"] + extras, rows)

    def export(self):
        if self.result is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export landscape", "landscape.csv",
                                              "CSV files (*.csv);;All files (*)")
        if not path:
            return
        r = self.result
        try:
            with open(path, "w", newline="", encoding=CSV_ENCODING) as f:
                names = [a.key for a in r.axes]
                extras = list(r.extras)
                f.write(",".join(names + ["cost"] + extras) + "\n")
                for idx in np.ndindex(*r.cost.shape):
                    vals = [f"{a.values[i]:.8g}" for a, i in zip(r.axes, idx)]
                    vals.append(f"{r.cost[idx]:.8g}")
                    vals += [f"{r.extras[e][idx]:.8g}" for e in extras]
                    f.write(",".join(vals) + "\n")
        except Exception as e:
            QMessageBox.critical(self, "Export failed", str(e))
            return
        QMessageBox.information(self, "Exported", f"Wrote {r.cost.size} grid points to:\n{path}")

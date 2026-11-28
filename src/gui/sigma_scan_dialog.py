"""
Roughness scan dialog.

Sigma stays a manual parameter rather than a fitted one, because it is
degenerate with layer thickness against specular reflectance alone and because
inaccurate n,k produces the same signature. This dialog makes that degeneracy
visible instead of hiding it inside an optimizer: it sweeps sigma, and for each
value reports how well the model matches the measured reflectance and what the
choice does to the fitted thickness, to Tf, and to fc(0).

The band highlighted in the plot is the set of sigma values whose reflectance
RMSE is within 5% of the best one. Everything inside that band is equally
supported by the measurement.
"""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QFormLayout, QGroupBox, QDoubleSpinBox, QPushButton, QComboBox, QTableWidget, QTableWidgetItem,
    QProgressBar, QMessageBox, QApplication, QFileDialog, QScrollArea, QWidget,
)

from tmm.roughness import best_sigma, degeneracy_span, scan_sigma

from .plot_canvas import SigmaScanPlot
from .scroll_guard import harden_focus
from .clipboard import copy_button, rows_text
from .theme import style_result_table
from .notation import CSV_ENCODING, SymbolLabel

SCAN_COLUMNS = [
    "σ (nm)", "R RMSE", "absorber d (nm)", "mean Tf", "fC(0)",
    "fC'(0) (nm⁻¹)", "R² strong", "Urbach (meV)",
]


class SigmaScanDialog(QDialog):
    def _errors(self) -> dict:
        """The IQE tab's R and T errors, so the scan weights as its fit does."""
        getter = getattr(self.parent(), "measurement_errors", None)
        if not callable(getter):
            return {}
        errors = getter()
        return {"r_error": errors.get("r"), "t_error": errors.get("t")}

    def __init__(self, devices, model, parent=None):
        """
        devices: list of dicts with keys label, wl, eqe, r_meas, t_meas.
        model:   dict with keys n, lam, base_thicknesses, active_layer, layers,
                 k_absorber_fn, n0, is_front_glass, d_front_nm, k_interface,
                 Lc, fit_layer_indices, fit_bounds.
        """
        super().__init__(parent)
        self.setWindowTitle("Roughness scan")
        self.setWindowFlags(self.windowFlags() | Qt.WindowType.WindowMaximizeButtonHint
                            | Qt.WindowType.WindowMinimizeButtonHint)
        screen_w = getattr(parent, "screen_w", 1280)
        screen_h = getattr(parent, "screen_h", 900)
        self.resize(max(int(screen_w * 0.85), 900), max(int(screen_h * 0.85), 700))

        self.devices = devices
        self.model = model
        self.points = []

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        outer.addWidget(scroll)
        content = QWidget()
        scroll.setWidget(content)
        layout = QVBoxLayout(content)

        k = model["k_interface"]
        layers = model["layers"]
        active = model["active_layer"]
        interface_name = f"{layers[k]} - {layers[k+1]}" if k is not None and k + 1 < len(layers) else "(none)"
        reaches_tf = k is not None and k < active
        header = SymbolLabel(
            f"Interface: {interface_name}. "
            + ("In front of the absorber, so σ changes both the reflectance match and Tf."
               if reaches_tf else
               "At or behind the absorber, so σ changes the reflectance match but not Tf; "
               "any movement in fC(0) below comes from the refitted thickness alone.")
        )
        header.setWordWrap(True)
        layout.addWidget(header)

        controls = QGroupBox("Scan range")
        form = QFormLayout(controls)
        self.device_combo = QComboBox()
        for d in devices:
            self.device_combo.addItem(d["label"])
        form.addRow("Device:", self.device_combo)
        self.min_spin = QDoubleSpinBox()
        self.min_spin.setDecimals(0)
        self.min_spin.setRange(0.0, 1000.0)
        self.min_spin.setValue(0.0)
        self.max_spin = QDoubleSpinBox()
        self.max_spin.setDecimals(0)
        self.max_spin.setRange(0.0, 1000.0)
        self.max_spin.setValue(60.0)
        self.step_spin = QDoubleSpinBox()
        self.step_spin.setDecimals(0)
        self.step_spin.setRange(1.0, 1000.0)
        self.step_spin.setValue(5.0)
        form.addRow("Sigma min (nm):", self.min_spin)
        form.addRow("Sigma max (nm):", self.max_spin)
        form.addRow("Step (nm):", self.step_spin)
        layout.addWidget(controls)

        fit_note = SymbolLabel(
            "Thicknesses are refitted at every σ."
            if model.get("fit_layer_indices") else
            "Thicknesses are held fixed, so this isolates the effect of σ alone."
        )
        fit_note.setWordWrap(True)
        layout.addWidget(fit_note)

        btn_row = QHBoxLayout()
        self.run_btn = QPushButton("Run scan")
        self.run_btn.clicked.connect(self.run_scan)
        self.export_btn = QPushButton("Export scan...")
        self.export_btn.clicked.connect(self.export_scan)
        self.export_btn.setEnabled(False)
        self.copy_btn = copy_button(
            self._scan_text,
            "Copy the scan to the clipboard, tab separated, one row per sigma.")
        self.copy_btn.setEnabled(False)
        btn_row.addWidget(self.run_btn)
        btn_row.addWidget(self.export_btn)
        btn_row.addWidget(self.copy_btn)
        btn_row.addStretch(1)
        layout.addLayout(btn_row)

        self.progress = QProgressBar()
        layout.addWidget(self.progress)

        self.summary_label = SymbolLabel("Pick a range and click Run scan.")
        self.summary_label.setWordWrap(True)
        layout.addWidget(self.summary_label)

        self.table = QTableWidget(0, len(SCAN_COLUMNS))
        self.table.setHorizontalHeaderLabels(SCAN_COLUMNS)
        self.table.setMinimumHeight(200)
        layout.addWidget(self.table)

        self.plot = SigmaScanPlot()
        self.plot.setMinimumHeight(340)
        layout.addWidget(self.plot, stretch=1)

        style_result_table(self.table)
        harden_focus(self)

    def _sigma_values(self) -> np.ndarray:
        lo, hi, step = self.min_spin.value(), self.max_spin.value(), self.step_spin.value()
        if hi < lo or step <= 0:
            return np.array([lo])
        return np.linspace(lo, hi, int(round((hi - lo) / step)) + 1)

    def run_scan(self):
        device = self.devices[self.device_combo.currentIndex()]
        sigmas = self._sigma_values()
        if len(sigmas) < 2:
            QMessageBox.warning(self, "Range too narrow", "The step must be smaller than max minus min.")
            return

        m = self.model
        self.progress.setMaximum(len(sigmas))
        self.progress.setValue(0)
        self.run_btn.setEnabled(False)

        def on_progress(done, total):
            self.progress.setValue(done)
            QApplication.processEvents()

        try:
            self.points = scan_sigma(
                label=device["label"],
                wavelength_nm=device["wl"],
                eqe=device["eqe"],
                R_meas=device["r_meas"],
                sigma_values=sigmas,
                n=m["n"],
                lam=m["lam"],
                base_thicknesses=m["base_thicknesses"],
                active_layer=m["active_layer"],
                k_absorber=m["k_absorber_fn"](device["wl"]),
                k_interface=m["k_interface"],
                Lc=m["Lc"],
                n0=m["n0"],
                is_front_glass=m["is_front_glass"],
                d_front_nm=m["d_front_nm"],
                fit_layer_indices=m.get("fit_layer_indices"),
                fit_bounds=m.get("fit_bounds"),
                T_meas=device.get("t_meas"),
                progress_callback=on_progress,
                incoherent=m.get("incoherent"),
                **self._errors(),
            )
        except Exception as e:
            QMessageBox.critical(self, "Scan failed", str(e))
            return
        finally:
            self.run_btn.setEnabled(True)

        self._fill_table()
        span = degeneracy_span(self.points)
        self.plot.plot(self.points, span=span, fit_ran=bool(m.get("fit_layer_indices")))
        self.export_btn.setEnabled(True)
        self.copy_btn.setEnabled(True)

        best = best_sigma(self.points)
        lines = []
        if best is not None:
            lines.append(f"Lowest reflectance RMSE {best.rmse:.4f} at σ = {best.sigma:g} nm, "
                         f"absorber d = {best.absorber_thickness_nm:.1f} nm, fC(0) = {best.fc0:.4f}.")
        if span is not None:
            lo, hi, d_lo, d_hi = span
            fc_within = [p.fc0 for p in self.points
                         if lo <= p.sigma <= hi and np.isfinite(p.fc0)]
            lines.append(
                f"Within 5% of that RMSE: σ from {lo:g} to {hi:g} nm, absorber d from "
                f"{d_lo:.1f} to {d_hi:.1f} nm"
                + (f", fC(0) from {min(fc_within):.4f} to {max(fc_within):.4f}." if fc_within else ".")
            )
            if hi > lo:
                lines.append("The reflectance measurement does not distinguish those values. "
                             "Pick σ from independent evidence (AFM, SEM cross-section) "
                             "and report the fC(0) range as the systematic uncertainty.")
        self.summary_label.setText("\n".join(lines))

    def _fill_table(self):
        self.table.setRowCount(len(self.points))
        for r, p in enumerate(self.points):
            values = [p.sigma, p.rmse, p.absorber_thickness_nm, p.Tf_mean,
                      p.fc0, p.fc_prime, p.r2_strong, p.EU_meV]
            for c, v in enumerate(values):
                text = "-" if not np.isfinite(v) else (f"{v:.4g}" if c != 1 else f"{v:.5f}")
                self.table.setItem(r, c, QTableWidgetItem(text))
        self.table.resizeColumnsToContents()

    def _scan_text(self) -> str:
        """The scan as one tab-separated block, the same rows the file gets."""
        return rows_text(SCAN_COLUMNS, [
            ["" if not np.isfinite(v) else f"{v:.6g}" for v in
             (p.sigma, p.rmse, p.absorber_thickness_nm, p.Tf_mean,
              p.fc0, p.fc_prime, p.r2_strong, p.EU_meV)]
            for p in self.points])

    def export_scan(self):
        if not self.points:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export roughness scan", "sigma_scan.csv",
                                              "CSV files (*.csv);;All files (*)")
        if not path:
            return
        try:
            with open(path, "w", newline="", encoding=CSV_ENCODING) as f:
                f.write(",".join(SCAN_COLUMNS) + "\n")
                for p in self.points:
                    values = [p.sigma, p.rmse, p.absorber_thickness_nm, p.Tf_mean,
                              p.fc0, p.fc_prime, p.r2_strong, p.EU_meV]
                    f.write(",".join("" if not np.isfinite(v) else f"{v:.6g}" for v in values) + "\n")
        except Exception as e:
            QMessageBox.critical(self, "Export failed", str(e))
            return
        QMessageBox.information(self, "Exported", f"Wrote {len(self.points)} scan point(s) to:\n{path}")

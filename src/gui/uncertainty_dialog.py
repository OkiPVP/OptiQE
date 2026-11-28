"""
Optical-constant uncertainty dialog.

The strong-absorption fit reads fC(0) and fC'(0) off a line drawn through IQE
against alpha^-1. Alpha comes from a tabulated extinction coefficient, so the x
axis of that line is only as good as the nk table, and until this dialog existed
the tool reported the two numbers as though it were exact.

What the dialog does is re-run the entire analysis, thickness fit included, over
perturbed optical constants, and show the resulting distribution. Two design
points are worth stating because they are easy to get wrong:

  The window search runs inside every realization, so the interval reported here
  already contains the window-choice systematic that the IQE tab reports on its
  own. The two must not be added.

  The intercept and the slope do not inherit the same error. Scaling k rescales
  the alpha^-1 axis, which leaves the value at alpha^-1 = 0 alone and multiplies
  the slope by the same factor. So the calibration of the nk table is close to
  harmless for fC(0) and is the leading term for fC'(0). The dialog reports both
  and says so, rather than quoting one interval and letting the reader assume it
  applies to both numbers.
"""

from __future__ import annotations

import csv

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDialog, QDoubleSpinBox, QFileDialog,
    QFormLayout, QGroupBox, QHBoxLayout, QMessageBox, QProgressBar,
    QPushButton, QScrollArea, QSpinBox, QTableWidget, QTableWidgetItem,
    QVBoxLayout, QWidget,
)

from tmm import provenance
from tmm.uncertainty import OpticalUncertainty, decompose, propagate

from .notation import CSV_ENCODING, SymbolLabel, set_tip
from .plot_canvas import UncertaintyPlot
from .scroll_guard import harden_focus
from .clipboard import copy_button, rows_text
from .work import announced
from .theme import muted, run_action, style_result_table

RESULT_COLUMNS = ["Quantity", "Unit", "Unperturbed", "Median", "2.5%", "97.5%",
                  "σ", "σ relative (%)"]
TERM_COLUMNS = ["Perturbation", "Assumed", "σ of fC(0)", "σ of fC'(0) (nm⁻¹)",
                "σ of fC'(0), relative (%)"]

# One width for every entry field, so the column of controls lines up instead of
# each one sizing itself to its own contents.
FIELD_WIDTH = 130


class UncertaintyDialog(QDialog):
    def __init__(self, devices, model, parent=None):
        """
        devices: list of dicts with keys label, wl, eqe, r_meas, t_meas.
        model:   dict with the same keys the roughness scan uses, plus
                 `analyze_fn(device, stack_n, k_meas, d_offset) -> DeviceResult`,
                 which the collection tab supplies so the propagation runs
                 exactly the analysis the tab itself would run.
        """
        super().__init__(parent)
        self.setWindowTitle("Optical-constant uncertainty")
        self.setWindowFlags(self.windowFlags() | Qt.WindowType.WindowMaximizeButtonHint
                            | Qt.WindowType.WindowMinimizeButtonHint)
        screen_w = getattr(parent, "screen_w", 1280)
        screen_h = getattr(parent, "screen_h", 900)
        self.resize(max(int(screen_w * 0.85), 940), max(int(screen_h * 0.85), 720))

        self.devices = devices
        self.model = model
        self.result = None
        self.terms: list[dict] = []
        self._cancel = False

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        outer.addWidget(scroll)
        content = QWidget()
        scroll.setWidget(content)
        layout = QVBoxLayout(content)

        header = SymbolLabel(
            f"α is taken from the tabulated k of "
            f"{model['layers'][model['active_layer']]}, so the x axis of the "
            f"strong-absorption fit is only as good as that table. Each realization "
            f"below perturbs the optical constants, refits the thickness against "
            f"this device's measured reflectance, recomputes Tf and the absorbed "
            f"fraction, and searches for the fit window again. Nothing is held at "
            f"its unperturbed value."
        )
        header.setWordWrap(True)
        layout.addWidget(header)

        # --- what is assumed ------------------------------------------------
        assume = QGroupBox("Assumed uncertainty of the optical constants")
        form = QFormLayout(assume)
        # Otherwise every field stretches to the full width of a maximized dialog,
        # which turns a 5.0 into a control the width of the screen and makes the
        # form look like a mistake.
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.FieldsStayAtSizeHint)

        self.device_combo = QComboBox()
        for d in devices:
            self.device_combo.addItem(d["label"])
        self.device_combo.setMinimumWidth(FIELD_WIDTH)
        form.addRow("Device:", self.device_combo)

        self.k_scale_spin = QDoubleSpinBox()
        self.k_scale_spin.setRange(0.0, 50.0)
        self.k_scale_spin.setDecimals(1)
        self.k_scale_spin.setSuffix(" %")
        self.k_scale_spin.setValue(5.0)
        set_tip(self.k_scale_spin,
                "One multiplicative factor on k per realization: the calibration error "
                "of the measurement that produced the table. Correlated across "
                "wavelength, which is why it is drawn once and not per point. This is "
                "the term that moves fC'(0) and barely touches fC(0).")
        form.addRow("Scale error on k:", self.k_scale_spin)

        self.shift_spin = QDoubleSpinBox()
        self.shift_spin.setRange(0.0, 50.0)
        self.shift_spin.setDecimals(0)
        self.shift_spin.setSuffix(" nm")
        self.shift_spin.setValue(3.0)
        set_tip(self.shift_spin,
                "Rigid shift of the wavelength axis: how a tabulated material differs "
                "from the actual film when their band gaps do not agree. The IQE tab "
                "measures that mismatch; use it to set this number. This changes the "
                "shape of α(λ) rather than its scale, so it does reach fC(0).")
        form.addRow("Band-edge mismatch:", self.shift_spin)

        self.jitter_spin = QDoubleSpinBox()
        self.jitter_spin.setRange(0.0, 50.0)
        self.jitter_spin.setDecimals(1)
        self.jitter_spin.setSuffix(" %")
        self.jitter_spin.setValue(0.0)
        set_tip(self.jitter_spin,
                "Independent noise on every tabulated point. Partly averages out along "
                "a fit window, so it is usually the smallest of the three.")
        form.addRow("Point-to-point noise on k:", self.jitter_spin)

        self.n_scale_spin = QDoubleSpinBox()
        self.n_scale_spin.setRange(0.0, 50.0)
        self.n_scale_spin.setDecimals(1)
        self.n_scale_spin.setSuffix(" %")
        self.n_scale_spin.setValue(0.0)
        set_tip(self.n_scale_spin,
                "Scale error on the refractive index. Off by default: n and k are "
                "linked by Kramers-Kronig, so perturbing them independently is not "
                "physically consistent. Leaving it at zero understates the total, "
                "which is why the result is described as a lower bound.")
        form.addRow("Scale error on n:", self.n_scale_spin)

        self.draws_spin = QSpinBox()
        self.draws_spin.setRange(20, 2000)
        self.draws_spin.setValue(200)
        set_tip(self.draws_spin,
                "Each realization is a full analysis including the reflectance fit, so "
                "the run takes roughly this many tenths of a second.")
        form.addRow("Realisations:", self.draws_spin)

        self.seed_spin = QSpinBox()
        self.seed_spin.setRange(0, 99999)
        self.seed_spin.setValue(0)
        set_tip(self.seed_spin, "Fixed, so a reported interval can be reproduced exactly.")
        form.addRow("Random seed:", self.seed_spin)

        for spin in (self.k_scale_spin, self.shift_spin, self.jitter_spin,
                     self.n_scale_spin, self.draws_spin, self.seed_spin):
            spin.setFixedWidth(FIELD_WIDTH)

        self.decompose_check = QCheckBox(
            "Also run each perturbation on its own, to rank them")
        set_tip(self.decompose_check,
                "Repeats the propagation with one term switched on at a time, to show "
                "which measurement would have to improve for the interval to shrink. "
                "Costs one full extra run per active term, so it multiplies the time by "
                "the number of terms you have set above zero.")
        form.addRow("", self.decompose_check)
        layout.addWidget(assume)

        self.defaults_note = SymbolLabel(
            "These defaults are placeholders, not measurements. Replace them with what "
            "your own ellipsometry or the source publication of the nk table supports, "
            "and state in the paper which values you used."
        )
        self.defaults_note.setWordWrap(True)
        layout.addWidget(self.defaults_note)

        # --- run ------------------------------------------------------------
        btn_row = QHBoxLayout()
        self.run_btn = QPushButton("Run propagation")
        self.run_btn.clicked.connect(self.run)
        run_action(self.run_btn)
        self.stop_btn = QPushButton("Stop")
        self.stop_btn.clicked.connect(self._request_stop)
        self.stop_btn.setEnabled(False)
        self.export_btn = QPushButton("Export realizations...")
        self.export_btn.clicked.connect(self.export)
        self.export_btn.setEnabled(False)
        self.copy_btn = copy_button(
            self._realisations_text,
            "Copy every realization to the clipboard, tab separated, one row "
            "each.")
        self.copy_btn.setEnabled(False)
        btn_row.addWidget(self.run_btn)
        btn_row.addWidget(self.stop_btn)
        btn_row.addWidget(self.export_btn)
        btn_row.addWidget(self.copy_btn)
        btn_row.addStretch(1)
        layout.addLayout(btn_row)

        self.progress = QProgressBar()
        layout.addWidget(self.progress)

        self.summary_label = SymbolLabel(
            "Set the assumed uncertainty and click Run propagation.")
        self.summary_label.setWordWrap(True)
        self.summary_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.summary_label)

        self.table = QTableWidget(0, len(RESULT_COLUMNS))
        self.table.setHorizontalHeaderLabels(RESULT_COLUMNS)
        self.table.setMinimumHeight(140)
        layout.addWidget(self.table)

        self.terms_box = QGroupBox("Contribution of each perturbation")
        terms_layout = QVBoxLayout(self.terms_box)
        self.terms_note = SymbolLabel(
            "Run independently. They do not add up to the total and must not be added "
            "in quadrature: every one of them acts through the same refitted thickness "
            "and the same re-run window search, so they are not independent. The order "
            "below the leading term is also within the Monte Carlo noise at low "
            "realization counts, so treat a close ranking as a tie and raise the "
            "realizations before concluding that one term beats another."
        )
        self.terms_note.setWordWrap(True)
        terms_layout.addWidget(self.terms_note)
        self.terms_table = QTableWidget(0, len(TERM_COLUMNS))
        self.terms_table.setHorizontalHeaderLabels(TERM_COLUMNS)
        self.terms_table.setMinimumHeight(120)
        terms_layout.addWidget(self.terms_table)
        self.terms_box.setVisible(False)
        layout.addWidget(self.terms_box)

        self.plot = UncertaintyPlot()
        self.plot.setMinimumHeight(320)
        layout.addWidget(self.plot, stretch=1)

        # not stretch_last: both tables are narrower than the dialog, and
        # stretching the final column pushes its header out to the right edge,
        # far from the numbers underneath it
        style_result_table(self.table, stretch_last=False)
        style_result_table(self.terms_table, stretch_last=False)
        for label in (self.defaults_note, self.terms_note):
            muted(label)
        harden_focus(self)

    # -- run ----------------------------------------------------------------

    def _uncertainty(self) -> OpticalUncertainty:
        return OpticalUncertainty(
            k_scale_sigma=self.k_scale_spin.value() / 100.0,
            shift_sigma_nm=self.shift_spin.value(),
            k_jitter_sigma=self.jitter_spin.value() / 100.0,
            n_scale_sigma=self.n_scale_spin.value() / 100.0,
            thickness_sigma_nm=0.0,
        )

    def _request_stop(self):
        self._cancel = True
        self.stop_btn.setEnabled(False)

    def _progress(self, done, total):
        self.progress.setMaximum(total)
        self.progress.setValue(done)
        QApplication.processEvents()
        return not self._cancel

    @announced
    def run(self):
        unc = self._uncertainty()
        if unc.is_trivial():
            QMessageBox.warning(
                self, "Nothing to propagate",
                "Every assumed uncertainty is zero, so every realization would be "
                "identical. Set at least one of them above zero.")
            return

        device = self.devices[self.device_combo.currentIndex()]
        m = self.model
        analyze = lambda stack_n, k_meas, d_off: m["analyze_fn"](
            device, stack_n, k_meas, d_off)
        k_meas0 = m["k_absorber_fn"](device["wl"])

        self._cancel = False
        self.run_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.terms = []
        try:
            self.result = propagate(
                analyze, m["lam"], (device["wl"], k_meas0), m["n"],
                m["active_layer"], unc,
                n_draws=self.draws_spin.value(), seed=self.seed_spin.value(),
                progress=self._progress)
            if self.decompose_check.isChecked() and not self._cancel:
                # the same draw count as the main run, not a reduced one: the
                # ranking is already noisy and cutting the draws to save time
                # would produce an order that means nothing
                self.terms = decompose(
                    analyze, m["lam"], (device["wl"], k_meas0), m["n"],
                    m["active_layer"], unc, n_draws=self.draws_spin.value(),
                    seed=self.seed_spin.value() + 1, progress=self._progress)
        except Exception as e:
            QMessageBox.critical(self, "Propagation failed", str(e))
            return
        finally:
            self.run_btn.setEnabled(True)
            self.stop_btn.setEnabled(False)

        self._fill_results()
        self._fill_terms()
        self.plot.plot(self.result)
        self.export_btn.setEnabled(self.result.n_usable > 1)
        self.copy_btn.setEnabled(self.result.n_usable > 1)

        lines = [self.result.summary()]
        if not self.result.fc_prime_resolved and self.result.n_usable > 1:
            # checks.py grades a positive fC'(0) as a failure, which is only
            # meaningful if the sign is established. Here it is not.
            lines.append("Because fC'(0) is not resolved, the consistency check on its "
                         "sign is not informative for this device either way.")
        if self.result.stopped:
            lines.append("Stopped before the requested number of realizations. The "
                         "interval is from what was collected, so it is noisier than "
                         "the settings asked for.")
        if self.n_scale_spin.value() == 0:
            lines.append("n was held fixed, so this is a lower bound: a k that is wrong "
                         "implies an n that is wrong too, through Kramers-Kronig.")
        self.summary_label.setText("\n".join(lines))

    # -- output --------------------------------------------------------------

    def _fill_results(self):
        rows = self.result.rows()
        self.table.setRowCount(len(rows))
        for r, row in enumerate(rows):
            fmt = row["format"]
            values = [
                row["quantity"], row["unit"],
                self._fmt(row["baseline"], fmt), self._fmt(row["median"], fmt),
                self._fmt(row["lo"], fmt), self._fmt(row["hi"], fmt),
                self._fmt(row["sigma"], fmt),
                self._fmt(row["rel_sigma"] * 100 if np.isfinite(row["rel_sigma"])
                          else np.nan, "{:.1f}"),
            ]
            for c, text in enumerate(values):
                self.table.setItem(r, c, QTableWidgetItem(text))
        self.table.resizeColumnsToContents()

    def _fill_terms(self):
        self.terms_box.setVisible(bool(self.terms))
        self.terms_table.setRowCount(len(self.terms))
        for r, t in enumerate(self.terms):
            assumed = (f"{t['value'] * 100:g} %" if t["unit"] == "relative"
                       else f"{t['value']:g} {t['unit']}")
            values = [
                t["term"], assumed,
                self._fmt(t["fc0_sigma"], "{:.4f}"),
                self._fmt(t["fc_prime_sigma"], "{:.2e}"),
                self._fmt(t["fc_prime_rel_sigma"] * 100
                          if np.isfinite(t["fc_prime_rel_sigma"]) else np.nan, "{:.1f}"),
            ]
            for c, text in enumerate(values):
                self.terms_table.setItem(r, c, QTableWidgetItem(text))
        self.terms_table.resizeColumnsToContents()

    @staticmethod
    def _fmt(value, fmt) -> str:
        if isinstance(value, str):
            return value
        return "-" if not np.isfinite(value) else fmt.format(value)

    def _realisations_text(self) -> str:
        """One row per realization, the same columns the file gets."""
        if self.result is None:
            return ""
        arrays = (self.result.fc0, self.result.fc_prime,
                  self.result.thickness_nm, self.result.eu_meV)
        rows = [[str(i + 1)] + ["" if i >= a.size or not np.isfinite(a[i])
                                else f"{a[i]:.6g}" for a in arrays]
                for i in range(self.result.fc0.size)]
        return rows_text(["Realisation", "fC(0)", "fC'(0) (nm⁻¹)", "Absorber thickness (nm)", "Urbach energy (meV)"], rows)

    def export(self):
        """
        Every realization, not just the summary.

        A reader who wants a different interval, a different quantile or a
        correlation between fC(0) and the refitted thickness can get it from this
        file without re-running anything.
        """
        if self.result is None or self.result.n_usable < 2:
            return
        device = self.devices[self.device_combo.currentIndex()]
        path, _ = QFileDialog.getSaveFileName(
            self, "Export realizations", f"{device['label']}_uncertainty.csv",
            "CSV files (*.csv);;All files (*)")
        if not path:
            return

        unc = self.result.uncertainty
        header = [
            f"# Optical-constant uncertainty propagation, device {device['label']}",
            f"# assumed: k scale {unc.k_scale_sigma * 100:g}%, "
            f"band-edge mismatch {unc.shift_sigma_nm:g} nm, "
            f"k jitter {unc.k_jitter_sigma * 100:g}%, n scale {unc.n_scale_sigma * 100:g}%",
            f"# {self.result.n_usable} usable of {self.result.n_attempted} realizations, "
            f"seed {self.seed_spin.value()}",
            "# the window search runs inside every realization, so the spread of the",
            "# fC(0) column already contains the window-choice systematic reported on",
            "# the IQE tab. Do not add the two.",
            "# fC(0) is invariant under a multiplicative error in k and fC'(0) inherits",
            "# it one for one: the two columns do not carry the same relative error.",
            f"# {provenance.build_line()}",
        ]
        try:
            with open(path, "w", newline="", encoding=CSV_ENCODING) as f:
                for line in header:
                    f.write(line + "\n")
                writer = csv.writer(f)
                writer.writerow(["Realisation", "fC(0)", "fC'(0) (nm⁻¹)",
                                 "Absorber thickness (nm)", "Urbach energy (meV)"])
                arrays = (self.result.fc0, self.result.fc_prime,
                          self.result.thickness_nm, self.result.eu_meV)
                for i in range(self.result.fc0.size):
                    writer.writerow([i + 1] + [
                        "" if i >= a.size or not np.isfinite(a[i]) else f"{a[i]:.6g}"
                        for a in arrays])
        except Exception as e:
            QMessageBox.critical(self, "Export failed", str(e))
            return
        QMessageBox.information(
            self, "Exported",
            f"Wrote {self.result.fc0.size} realization(s) to:\n{path}")

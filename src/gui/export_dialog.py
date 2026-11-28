"""
Dialog for exporting computed spectra: pick the columns, the independent variable,
and the step it is written on.

**The independent variable is named in every column.** A column called "Total
reflectance" does not say what it varies with, and the same table can be written
against wavelength or against photon energy, so each data column carries the
variable in parentheses: "Total reflectance (λ)" or "Total reflectance (E)". Units
of the quantity itself go in square brackets, "Absorption coefficient (λ) [cm⁻¹]",
so the two never collide in one pair of parentheses and the rule stays mechanical:
round brackets say what it depends on, square brackets say what it is measured in.

**Wavelength or photon energy.** E = hc/λ with hc = 1239.841984 eV·nm. Switching
to energy reverses the row order, since energy rises as wavelength falls, so the
rows are re-sorted ascending in whichever variable was chosen. Nothing else about
the data changes: the same values are simply indexed differently.

**The step is selectable.** By default the file is written on the grid the data
was computed on. Ticking the resample option writes it on a uniform step instead,
by linear interpolation, which is what a plotting program or a colleague's script
usually wants and what lets two measurements taken on different grids be compared
row by row. Resampling is recorded in the file header, and a step finer than the
source grid is refused, since interpolating there invents structure rather than
reporting it.

Three file-format details, each of which was a bug at some point:

The file must be UTF-8. `np.savetxt` encodes as latin-1, which can manage ² but
not ⁻¹, so an "Absorption coefficient [cm⁻¹]" column raised UnicodeEncodeError at
save time. The file is opened explicitly now, with a BOM for the .csv form so
Excel reads the superscripts rather than showing mojibake.

The .csv header must be quoted, since a readable name can contain a comma.

And the notes must actually be written. The dialog said "Recorded in the file
header" and then dropped them, so a fit export carried none of the settings that
produced it.
"""

from __future__ import annotations

import csv
import io

import numpy as np
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QCheckBox, QPushButton, QComboBox,
    QDoubleSpinBox, QFileDialog, QMessageBox, QScrollArea, QWidget, QLabel,
)

from tmm.bandgap import HC_EV_NM

from .clipboard import copy_button, table_text
from .notation import CSV_ENCODING
from .scroll_guard import harden_focus
from .theme import muted

# key -> (axis label, unit, symbol used in every column name, default step)
AXES = {
    "wavelength": ("Wavelength", "nm", "λ", 1.0),
    "energy": ("Photon energy", "eV", "E", 0.005),
}


class ExportDataDialog(QDialog):
    """
    x_label / x_unit / x_symbol describe the independent variable the caller is
    passing. They default to wavelength in nm, which is what every spectral export
    uses; the fC(x) export passes a position instead, and sets allow_energy=False
    because a position has no photon energy to convert to.
    """

    def __init__(self, x: np.ndarray, columns: dict[str, np.ndarray], parent=None,
                 title="Export data", notes: list | None = None,
                 x_label: str = "Wavelength", x_unit: str = "nm",
                 x_symbol: str = "λ", allow_energy: bool = True,
                 default_step: float | None = None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(520, 640)
        self.x = np.asarray(x, dtype=float)
        self.columns = columns
        self.x_label, self.x_unit, self.x_symbol = x_label, x_unit, x_symbol
        self.allow_energy = allow_energy and x_unit == "nm"
        # settings that produced these columns, written as comment lines so the
        # exported file records what model it came from
        self.notes = list(notes or [])

        layout = QVBoxLayout(self)

        # --- independent variable -------------------------------------------
        axis_row = QHBoxLayout()
        axis_row.addWidget(QLabel("Export against:"))
        self.axis_combo = QComboBox()
        self.axis_combo.addItem(f"{x_label} [{x_unit}]", "native")
        if self.allow_energy:
            self.axis_combo.addItem("Photon energy [eV]", "energy")
        self.axis_combo.currentIndexChanged.connect(self._on_axis_changed)
        axis_row.addWidget(self.axis_combo, stretch=1)
        layout.addLayout(axis_row)

        # --- step ------------------------------------------------------------
        step_row = QHBoxLayout()
        self.resample_check = QCheckBox("Resample to a uniform step of")
        self.resample_check.toggled.connect(self._on_axis_changed)
        self.step_spin = QDoubleSpinBox()
        self.step_spin.setDecimals(4)
        self.step_spin.setRange(0.0001, 1000.0)
        self.step_spin.setEnabled(False)
        self.step_unit = QLabel(x_unit)
        step_row.addWidget(self.resample_check)
        step_row.addWidget(self.step_spin)
        step_row.addWidget(self.step_unit)
        step_row.addStretch(1)
        layout.addLayout(step_row)

        self.grid_label = QLabel("")
        self.grid_label.setWordWrap(True)
        layout.addWidget(self.grid_label)

        self._native_step = self._median_step(self.x)
        if default_step is not None:
            self.step_spin.setValue(default_step)
        self._on_axis_changed()

        # --- columns ----------------------------------------------------------
        btn_row = QHBoxLayout()
        select_all_btn = QPushButton("Select all")
        select_none_btn = QPushButton("Select none")
        select_all_btn.clicked.connect(lambda: self._set_all(True))
        select_none_btn.clicked.connect(lambda: self._set_all(False))
        btn_row.addWidget(select_all_btn)
        btn_row.addWidget(select_none_btn)
        layout.addLayout(btn_row)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        inner = QWidget()
        inner_layout = QVBoxLayout(inner)
        self.checks: dict[str, QCheckBox] = {}
        for name in columns:
            cb = QCheckBox(name)
            cb.setChecked(True)
            inner_layout.addWidget(cb)
            self.checks[name] = cb
        inner_layout.addStretch(1)
        scroll.setWidget(inner)
        layout.addWidget(scroll, stretch=1)

        if self.notes:
            note_label = QLabel("Recorded in the file header:\n  " + "\n  ".join(self.notes))
            note_label.setWordWrap(True)
            muted(note_label)
            layout.addWidget(note_label)

        # Both routes out of this dialog, side by side. Every tab that exports
        # spectra comes through here, so one copy button covers all of them and
        # the column selection above applies to it unchanged.
        button_row = QHBoxLayout()
        export_btn = QPushButton("Export to file...")
        export_btn.clicked.connect(self._do_export)
        button_row.addWidget(export_btn, stretch=1)
        button_row.addWidget(copy_button(
            self._clipboard_text,
            "Copy the selected columns to the clipboard, tab separated, on the "
            "axis and step chosen above. Notes go below the table rather than "
            "above it, so the header stays on the first row."))
        layout.addLayout(button_row)

        muted(self.grid_label)
        harden_focus(self)

    # -- axis and step ------------------------------------------------------

    @staticmethod
    def _median_step(values: np.ndarray) -> float:
        v = np.sort(np.asarray(values, dtype=float))
        return float(np.median(np.diff(v))) if v.size > 1 else 1.0

    def _axis(self):
        """(values, label, unit, symbol) for the currently selected variable."""
        if self.axis_combo.currentData() == "energy":
            with np.errstate(divide="ignore"):
                values = np.where(self.x > 0, HC_EV_NM / np.where(self.x > 0, self.x, 1.0), np.nan)
            label, unit, symbol, _ = AXES["energy"]
            return values, label, unit, symbol
        return self.x, self.x_label, self.x_unit, self.x_symbol

    def _on_axis_changed(self):
        values, label, unit, _ = self._axis()
        native = self._median_step(values)
        self.step_unit.setText(unit)
        self.step_spin.setEnabled(self.resample_check.isChecked())
        # a sensible starting step, and never finer than the source grid
        # a step in nm is a whole number; never below 1, so a 0.5 nm grid
        # cannot round the step down to zero
        if unit == "nm":
            native = max(float(np.ceil(native)), 1.0)
        self.step_spin.setDecimals(4 if unit == "eV" else 0 if unit == "nm" else 2)
        self.step_spin.setRange(native, max(float(np.ptp(values)), native))
        if not self.resample_check.isChecked() or self.step_spin.value() < native:
            self.step_spin.setValue(native if unit == "eV" else max(native, 1.0))

        good = np.isfinite(values)
        self.grid_label.setText(
            f"Computed grid: {int(good.sum())} points from {np.nanmin(values):.4g} to "
            f"{np.nanmax(values):.4g} {unit}, median step {native:.4g} {unit}. "
            + ("Rows are written in ascending order of the chosen variable, so switching "
               "to energy reverses them." if self.axis_combo.currentData() == "energy"
               else "The step cannot be set finer than this, since interpolating below "
                    "the computed grid invents structure.")
        )

    # -- columns ------------------------------------------------------------

    def _set_all(self, checked: bool):
        for cb in self.checks.values():
            cb.setChecked(checked)

    def _column_name(self, name: str, symbol: str) -> str:
        """
        Add the independent variable to a column name.

        It goes immediately after the quantity and before any unit, so a column
        reads "Absorption coefficient (λ) [cm⁻¹]" rather than putting the unit
        between the quantity and what it varies with. A name that already states
        its variable is left alone.
        """
        if f"({symbol})" in name:
            return name
        stripped = name.rstrip()
        if stripped.endswith("]") and "[" in stripped:
            head, _, unit = stripped.rpartition("[")
            return f"{head.rstrip()} ({symbol}) [{unit}"
        return f"{stripped} ({symbol})"

    def _build_table(self, selected: list):
        """(x, columns, header notes) on the chosen variable and step, sorted ascending."""
        values, label, unit, symbol = self._axis()
        arrays = [np.asarray(self.columns[name], dtype=float) for name in selected]

        good = np.isfinite(values)
        values = values[good]
        arrays = [a[good] for a in arrays]
        order = np.argsort(values)
        values = values[order]
        arrays = [a[order] for a in arrays]

        extra = []
        if self.resample_check.isChecked():
            step = float(self.step_spin.value())
            # trimmed to the last computed point: a grid running past it would be
            # filled by np.interp with a repeat of the edge value, which looks like
            # data and is not
            grid = np.arange(values[0], values[-1] + 0.5 * step, step)
            grid = grid[grid <= values[-1] + 1e-9]
            arrays = [np.interp(grid, values, a) for a in arrays]
            extra.append(
                f"Resampled to a uniform {step:g} {unit} step by linear interpolation "
                f"from the computed grid ({self._median_step(values):.4g} {unit} median step, "
                f"{values.size} points -> {grid.size} points)")
            values = grid

        header = [f"{label} [{unit}]"] + [self._column_name(n, symbol) for n in selected]
        return values, arrays, header, extra

    # -- writing ------------------------------------------------------------

    def _clipboard_text(self) -> str:
        """The same table _do_export writes, as one tab-separated block.

        Shares _build_table with the file route, so the two cannot disagree
        about which columns, which axis or which step: the only difference is
        where the notes go and what separates the fields.
        """
        selected = [name for name, cb in self.checks.items() if cb.isChecked()]
        if not selected:
            raise ValueError("no columns selected")
        values, arrays, names, extra_notes = self._build_table(selected)
        return table_text(names, [values] + arrays, self.notes + extra_notes)

    def _do_export(self):
        selected = [name for name, cb in self.checks.items() if cb.isChecked()]
        if not selected:
            QMessageBox.warning(self, "Nothing selected", "Select at least one column to export.")
            return

        path, _ = QFileDialog.getSaveFileName(
            self, "Export data", "", "Text files (*.txt);;CSV files (*.csv);;All files (*)"
        )
        if not path:
            return

        try:
            values, arrays, names, extra_notes = self._build_table(selected)
        except Exception as e:
            QMessageBox.critical(self, "Export failed", str(e))
            return

        is_csv = path.lower().endswith(".csv")
        delimiter = "," if is_csv else "\t"
        if is_csv:
            buf = io.StringIO()
            csv.writer(buf, lineterminator="").writerow(names)
            header = buf.getvalue()
        else:
            header = delimiter.join(names)

        data = np.column_stack([values] + arrays)
        try:
            # explicit handle rather than a path: np.savetxt encodes as latin-1,
            # which cannot represent the superscripts in the column names
            with open(path, "w", newline="",
                      encoding=CSV_ENCODING if is_csv else "utf-8") as f:
                for note in self.notes + extra_notes:
                    f.write(f"# {note}\n")
                f.write(header + "\n")
                np.savetxt(f, data, delimiter=delimiter, fmt="%.6g")
        except Exception as e:
            QMessageBox.critical(self, "Export failed", str(e))
            return

        QMessageBox.information(
            self, "Exported",
            f"Wrote {len(selected)} column(s) over {data.shape[0]} rows to:\n{path}")
        self.accept()

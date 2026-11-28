"""
Column picker for a measured spectrum.

The .log format the tool started with names its columns, so a reader can find
EQE and RS without asking. Nothing else does. A .dat exported from a different
instrument may have no header at all, may put photon energy in the first column,
may give EQE as a percentage, and may carry four columns of which two are of no
interest. Guessing all of that silently is how a plot ends up wrong in a way
nobody notices, because an EQE of 0.62 and an EQE of 62 both look plausible on
an axis that autoscales.

So the file is read, the guess is made, and the guess is shown with the numbers
it produces next to it. The user confirms or corrects. The preview is the point:
it displays the converted values, not the raw ones, so a wrong percentage or a
wavelength axis that is really electron volts is visible before anything is
computed from it.
"""

from __future__ import annotations

import numpy as np
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFormLayout, QGroupBox,
    QMessageBox, QTableWidget, QTableWidgetItem,
    QVBoxLayout,
)

from tmm.io_utils import Spectrum, extract_spectrum, read_spectrum_file

from .notation import SymbolLabel, set_tip
from .theme import muted, style_result_table

# What the dialog can be asked to pick out, and which guess seeds it.
ROLE_LABELS = {
    "eqe": "External quantum efficiency",
    "reflectance": "Reflectance",
    "transmittance": "Transmittance",
    "absorbance": "Absorbance",
    "alpha": "Absorption coefficient",
    "n": "Refractive index n",
    "k": "Extinction coefficient k",
}

#: roles read as plain numbers with an abscissa unit, as n,k files are written
RAW_ROLES = ("n", "k")

#: Length units an absorption coefficient is published in, as the factor that
#: turns the file's value into cm^-1. Tabulated alpha is nearly always cm^-1,
#: but a paper working in SI writes m^-1 and a thin-film paper sometimes writes
#: nm^-1, and the three differ by seven decades, which is the difference
#: between an absorber and a window.
ALPHA_UNITS = {
    "cm⁻¹": 1.0,
    "m⁻¹": 1e-2,
    "mm⁻¹": 1e1,
    "µm⁻¹": 1e4,
    "nm⁻¹": 1e7,
}

#: What the abscissa may be, and how to turn it into nanometers.
X_UNITS = {
    "nm": ("scale", 1.0),
    "µm": ("scale", 1e3),
    "Å": ("scale", 0.1),
    "eV": ("energy", 1239.841984),
    "cm⁻¹ (wavenumber)": ("wavenumber", 1e7),
}


class SpectrumImportDialog(QDialog):
    """
    Pick the abscissa and one ordinate out of a data file.

    `role` selects the wording and which column the guess prefers. On accept,
    `spectrum` holds an io_utils.Spectrum with wavelength in nm and the value as
    a fraction, whatever the file used.
    """

    def __init__(self, path: str, role: str = "eqe", parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"Import {ROLE_LABELS.get(role, 'spectrum').lower()}")
        self.role = role
        self.spectrum = None
        self.resize(720, 620)

        try:
            self.file = read_spectrum_file(path)
        except Exception as e:
            QMessageBox.critical(self, "Could not read the file", str(e))
            self.file = None
            return

        layout = QVBoxLayout(self)

        header = SymbolLabel(
            f"{path}\n{self.file.data.shape[0]} rows, {self.file.data.shape[1]} column(s), "
            + ("named in the file" if self.file.had_header
               else "no header found, so the columns are numbered")
        )
        header.setWordWrap(True)
        layout.addWidget(header)

        picker = QGroupBox("Columns")
        form = QFormLayout(picker)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.FieldsStayAtSizeHint)

        self.x_combo = QComboBox()
        self.y_combo = QComboBox()
        for i in range(self.file.data.shape[1]):
            label = f"{i + 1}: {self.file.name(i)}"
            self.x_combo.addItem(label, i)
            self.y_combo.addItem(label, i)
        for combo in (self.x_combo, self.y_combo):
            combo.setMinimumWidth(260)
        form.addRow("Wavelength or energy:", self.x_combo)
        form.addRow(f"{ROLE_LABELS.get(role, 'Value')}:", self.y_combo)

        self.energy_check = QCheckBox("The first column is photon energy in eV, not nm")
        set_tip(self.energy_check,
                "Guessed from the values: an axis lying entirely between 0.3 and 10 is "
                "read as eV. A measurement confined beyond 1240 nm would break that "
                "rule, so check the preview.")
        form.addRow("", self.energy_check)

        self.percent_check = QCheckBox("Values are percentages, divide by 100")
        set_tip(self.percent_check,
                "Guessed from the values: anything exceeding 1 is read as a percentage. "
                "A spectrum that never rises above 1% would be read as a fraction "
                "instead, which the preview will show.")
        form.addRow("", self.percent_check)

        # --- absorption coefficient ---------------------------------------
        #
        # An alpha file is not a fraction and cannot be guessed into one, so it
        # gets its own two questions: what the abscissa is in, and what the
        # coefficient is in. k = alpha * lambda / (4 pi) follows from those two
        # and nothing else, which is why they are asked rather than assumed.
        self.x_unit_combo = QComboBox()
        for name in X_UNITS:
            self.x_unit_combo.addItem(name, name)
        self.x_unit_combo.currentIndexChanged.connect(self._refresh)
        self.alpha_unit_combo = QComboBox()
        for name in ALPHA_UNITS:
            self.alpha_unit_combo.addItem(name, name)
        self.alpha_unit_combo.currentIndexChanged.connect(self._refresh)
        set_tip(self.alpha_unit_combo,
                "The unit the file writes the absorption coefficient in. "
                "k is computed from it as k = α λ / 4π, so this and the "
                "abscissa unit are the whole conversion.")
        self.alpha_row_labels = []
        for caption, widget in (("Abscissa unit:", self.x_unit_combo),
                                ("α unit:", self.alpha_unit_combo)):
            form.addRow(caption, widget)
            self.alpha_row_labels.append((form.labelForField(widget), widget))
        self.is_alpha = (role == "alpha")
        # n and k (2026-11-01): unitless, so only the abscissa unit is asked
        self.is_raw = role in RAW_ROLES
        for i, (label, widget) in enumerate(self.alpha_row_labels):
            show = self.is_alpha or (self.is_raw and i == 0)
            for w in (label, widget):
                if w is not None:
                    w.setVisible(show)
        if self.is_alpha or self.is_raw:
            # An alpha is never a percentage and its abscissa unit is asked
            # for outright, so the two guess boxes would only be contradictions
            # waiting to happen.
            self.energy_check.setVisible(False)
            self.percent_check.setVisible(False)
        layout.addWidget(picker)

        guesses = self.file.guesses
        x_guess = guesses.get("wavelength", guesses.get("energy", 0))
        y_guess = guesses.get(role, guesses.get("value", min(1, self.file.data.shape[1] - 1)))
        self.x_combo.setCurrentIndex(self.x_combo.findData(x_guess))
        self.y_combo.setCurrentIndex(self.y_combo.findData(y_guess))
        self.energy_check.setChecked("energy" in guesses and guesses.get("energy") == x_guess)
        if self.is_raw and self.file.data.shape[1] >= 3:
            # a three-column n,k file: wavelength, n, k
            self.y_combo.setCurrentIndex(1 if role == "n" else 2)

        self.summary = SymbolLabel("")
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)

        self.preview = QTableWidget(0, 2)
        self.preview.setHorizontalHeaderLabels(["Wavelength (nm)", "Value (fraction)"])
        self.preview.setMinimumHeight(240)
        layout.addWidget(self.preview, stretch=1)

        note = SymbolLabel(
            "The preview shows the converted numbers, which is the only way to see a "
            "wrong unit before it reaches a fit."
        )
        note.setWordWrap(True)
        muted(note)
        layout.addWidget(note)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok
                                   | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.ok_button = buttons.button(QDialogButtonBox.StandardButton.Ok)

        style_result_table(self.preview, stretch_last=True)
        for widget in (self.x_combo, self.y_combo):
            widget.currentIndexChanged.connect(self._refresh)
        for widget in (self.energy_check, self.percent_check):
            widget.toggled.connect(self._refresh)

        # seed the percentage box from the guess the extractor would make, then
        # refresh so the preview matches what the boxes say
        first = self._extract(auto_percent=True)
        if first is not None:
            self.percent_check.setChecked(first.y_was_percent)
        self._refresh()

    # -- preview -------------------------------------------------------------

    def _extract(self, auto_percent: bool = False):
        if self.file is None:
            return None
        if getattr(self, "is_alpha", False) or getattr(self, "is_raw", False):
            return self._extract_alpha()
        try:
            return extract_spectrum(
                self.file, self.x_combo.currentData(), self.y_combo.currentData(),
                x_is_energy=self.energy_check.isChecked(),
                y_is_percent=None if auto_percent else self.percent_check.isChecked(),
            )
        except Exception:
            return None

    def _extract_alpha(self):
        """The chosen columns as k, from an absorption coefficient.

        k = α λ / 4π with both in the same length unit. Everything is brought
        to nanometers and cm^-1 first, so the factor is α[cm^-1] λ[nm] 1e-7/4π
        and there is one place where a unit can be wrong.
        """
        try:
            xi = self.x_combo.currentData()
            yi = self.y_combo.currentData()
            x = np.asarray(self.file.column(xi), dtype=float)
            y = np.asarray(self.file.column(yi), dtype=float)
        except Exception:
            return None

        kind, factor = X_UNITS[self.x_unit_combo.currentData()]
        was_energy = kind == "energy"
        with np.errstate(divide="ignore", invalid="ignore"):
            if kind == "scale":
                lam_nm = x * factor
            else:
                # eV and wavenumber are both inverse in x; the constant differs
                lam_nm = np.where(x != 0, factor / x, np.nan)
        if self.is_raw:
            k = y          # n or k itself, no unit to convert
        else:
            alpha_cm1 = y * ALPHA_UNITS[self.alpha_unit_combo.currentData()]
            k = alpha_cm1 * lam_nm * 1e-7 / (4.0 * np.pi)

        good = np.isfinite(lam_nm) & np.isfinite(k) & (lam_nm > 0)
        lam_nm, k = lam_nm[good], k[good]
        order = np.argsort(lam_nm)
        lam_nm, k = lam_nm[order], k[order]
        if lam_nm.size == 0:
            return None
        return Spectrum(
            x=lam_nm, y=k, x_was_energy=was_energy, y_was_percent=False,
            column_name=self.file.name(yi),
            source=f"{self.file.path}" + ("" if self.is_raw else " (k from α)"),
        )

    def spectrum_from(self, path: str):
        """
        Another file read with the choices made for this one.

        Repeat measurements of one spectrum come off the same instrument with
        the same columns, so the person answers the column, abscissa and
        percentage questions once and the rest of the files follow. A file
        without those columns returns None rather than a guess: the caller
        names it and leaves it out.
        """
        other = read_spectrum_file(path)
        if other is None:
            return None
        wanted = (self.x_combo.currentData(), self.y_combo.currentData())
        if any(i is None or i >= len(other.columns) for i in wanted):
            return None
        # by name where the file has names, since a repeat may order them
        # differently; by position only when it has none
        if self.file is not None and self.file.columns and other.columns:
            names = [self.file.columns[i] for i in wanted]
            if all(n in other.columns for n in names):
                wanted = tuple(other.columns.index(n) for n in names)
        try:
            return extract_spectrum(
                other, wanted[0], wanted[1],
                x_is_energy=self.energy_check.isChecked(),
                y_is_percent=self.percent_check.isChecked(),
            )
        except Exception:
            return None

    def _refresh(self):
        spec = self._extract()
        self.preview.setRowCount(0)
        if spec is None or spec.x.size == 0:
            self.summary.setText("This pair of columns yields no usable rows.")
            if hasattr(self, "ok_button"):
                self.ok_button.setEnabled(False)
            return
        if hasattr(self, "ok_button"):
            self.ok_button.setEnabled(True)

        pieces = [
            f"{spec.x.size} points, {spec.x.min():.1f} to {spec.x.max():.1f} nm",
            f"values {np.nanmin(spec.y):.4f} to {np.nanmax(spec.y):.4f}",
        ]
        if spec.x_was_energy:
            pieces.append("converted from eV")
        if spec.y_was_percent:
            pieces.append("divided by 100")
        warning = ""
        if getattr(self, "is_alpha", False):
            pieces = [
                f"{spec.x.size} points, {spec.x.min():.1f} to {spec.x.max():.1f} nm",
                f"k from {np.nanmin(spec.y):.4g} to {np.nanmax(spec.y):.4g}",
            ]
            if np.nanmax(spec.y) > 10:
                warning = ("  k above 10 is higher than any solid in the "
                           "visible. Check the α unit.")
            elif np.nanmax(spec.y) < 1e-6:
                warning = ("  k never reaches 1e-6, which is a window rather "
                           "than an absorber. Check the α unit.")
            self.summary.setText(", ".join(pieces) + "." + warning)
            self._fill_preview(spec)
            return
        if np.nanmax(spec.y) > 1.05:
            warning = ("  The values exceed 1 after conversion, which no quantum "
                       "efficiency or reflectance can do. Check the percentage box.")
        elif np.nanmax(spec.y) < 0.02:
            warning = ("  Nothing rises above 2%. If the file was already a fraction, "
                       "clear the percentage box.")
        self.summary.setText(", ".join(pieces) + "." + warning)

        self._fill_preview(spec)

    def _fill_preview(self, spec):
        # ends rather than the head: a unit mistake at the red end is what the
        # head of the table would hide
        show = min(spec.x.size, 12)
        half = show // 2
        rows = list(range(half)) + list(range(spec.x.size - (show - half), spec.x.size))
        rows = sorted(set(r for r in rows if 0 <= r < spec.x.size))
        self.preview.setRowCount(len(rows))
        for r, index in enumerate(rows):
            self.preview.setItem(r, 0, QTableWidgetItem(f"{spec.x[index]:.2f}"))
            self.preview.setItem(r, 1, QTableWidgetItem(f"{spec.y[index]:.5f}"))
        self.preview.resizeColumnsToContents()

    def accept(self):
        self.spectrum = self._extract()
        if self.spectrum is None or self.spectrum.x.size == 0:
            QMessageBox.warning(self, "Nothing to import",
                                "This pair of columns yields no usable rows.")
            return
        super().accept()

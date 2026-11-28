"""
Optical constants from a measured R and T: the "n, k from R and T" tab.

What it is for
--------------
Every layer in the stack needs an n and a k, and those normally come from a
published table measured on somebody else's film. When the film in front of you
is not that film, the mismatch is invisible until something downstream becomes
impossible. This tab closes that loop: measure the bare layer on its substrate,
fit its own optical constants, and put them straight into the materials database
so the stack uses them.

Reading the interface
---------------------
The three "how it was measured" settings on the right are the ones that cannot
be guessed and that change the answer. Two of them can be checked against the
data rather than trusted:

  Reflectance geometry. A film whose index is above the substrate cannot make
  the total reflectance fall below the bare substrate's own value, roughly 8%
  for glass. A measured curve that sits below that is a front-surface
  reflectance whatever the instrument called it.

  Transmittance reference. At a half-wave point the film is an absentee layer
  and can only cost its own absorption, a few percent. If reading the curve as
  substrate-referenced implies a much larger cost there, it is absolute.

Getting either backwards produces a fit that converges cleanly to the wrong
constants, which is why the band residuals are shown next to the result and not
buried behind a button.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtGui import QFontMetrics
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog,
    QFormLayout, QGroupBox, QHBoxLayout, QInputDialog, QLabel, QMessageBox,
    QPushButton, QScrollArea, QSpinBox, QTableWidget, QTableWidgetItem,
    QVBoxLayout, QWidget,
)

from tmm.nk_extract import ExtractionConfig, extract_nk
from tmm.oscillator import DrudeTerm, OscillatorModel, TaucLorentzTerm

from . import i18n
from .import_dialog import SpectrumImportDialog
from .notation import InfoDot, fmt_value
from .plot_canvas import ExtractPlot, PlotPanel
from .scroll_guard import harden_focus
from .clipboard import copy_button, table_text
from .material_combo import MaterialComboBox, fill_material_combo
from .work import announce, run_job
from .theme import (compact_combo, empty_message, fit_columns, muted, narrow,
                    run_action, style_result_table)

MEASUREMENT_FILTER = (
    "Data files (*.txt *.dat *.csv *.log *.tsv *.asc *.spc);;All files (*)"
)


def _info(text: str) -> QLabel:
    lab = QLabel(text)
    lab.setWordWrap(True)
    muted(lab)
    return lab


class NKExtractTab(QWidget):
    def __init__(self, db, on_materials_changed=None, sources: dict | None = None,
                 parent=None):
        super().__init__(parent)
        self.db = db
        # Shelves for the grouped material dropdown, from the workbook's
        # Sources sheet. Absent is fine: everything then lists under "Other".
        self.sources = sources or {}
        self.on_materials_changed = on_materials_changed
        self.r_spectrum = None
        self.t_spectrum = None
        self.result = None

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        outer.addWidget(scroll)
        content = QWidget()
        scroll.setWidget(content)
        layout = QVBoxLayout(content)

        columns = QHBoxLayout()
        columns.addWidget(self._build_left(), 1)
        columns.addWidget(self._build_right(), 1)
        layout.addLayout(columns)

        run_row = QHBoxLayout()
        self.run_btn = QPushButton("Extract n and k")
        run_action(self.run_btn)
        self.run_btn.clicked.connect(self.run)
        run_row.addWidget(self.run_btn)

        self.add_btn = QPushButton("Add to stack materials...")
        self.add_btn.setEnabled(False)
        self.add_btn.clicked.connect(self.add_to_materials)
        self.add_btn.setToolTip(
            "Put the extracted constants into the in-memory materials database "
            "so any layer can use them. They are not saved to disk until the "
            "database is exported from the Kramers-Kronig tab.")
        run_row.addWidget(self.add_btn)

        self.export_btn = QPushButton("Export n, k...")
        self.export_btn.setEnabled(False)
        self.export_btn.clicked.connect(self.export)
        self.copy_btn = copy_button(
            self._nk_text,
            "Copy the extracted n and k to the clipboard, tab separated.")
        self.copy_btn.setEnabled(False)
        run_row.addWidget(self.export_btn)
        run_row.addWidget(self.copy_btn)
        run_row.addStretch(1)
        layout.addLayout(run_row)

        self.status_label = QLabel("Load a reflectance and a transmittance file.")
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)

        self.plot_panel = PlotPanel(ExtractPlot)
        self.plot = self.plot_panel.canvas
        layout.addWidget(self.plot_panel, 1)

        # The per-band table is a check on a fit rather than its result, and it
        # was taking 190 px above the plots on every launch to say "appears here
        # after Extract n and k". It lives behind this button now, below the
        # figures, which is where a reader reaches for it.
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(
            ["Band (nm)", "R RMSE (pp)", "R bias (pp)", "T RMSE (pp)", "T bias (pp)"])
        style_result_table(self.table)
        empty_message(self.table,
                      "Per-band agreement between the fit and the measurement "
                      "appears here after Extract n and k.")
        self.table.setMaximumHeight(190)
        self.table.setVisible(False)
        self.details_btn = QPushButton("Fit details")
        self.details_btn.setCheckable(True)
        self.details_btn.setToolTip(
            "Show how far the fit sits from the measurement, band by band: the "
            "root mean square difference and the average signed difference, in "
            "percentage points, for reflectance and transmittance. A bias much "
            "larger than the scatter in one band means the model is missing "
            "something there rather than merely noisy.")
        self.details_btn.toggled.connect(self.table.setVisible)
        narrow(self.details_btn)
        details_row = QHBoxLayout()
        details_row.addWidget(self.details_btn)
        details_row.addStretch(1)
        layout.addLayout(details_row)
        layout.addWidget(self.table)

        harden_focus(self)

    # -- construction ------------------------------------------------------

    def _build_left(self) -> QWidget:
        box = QGroupBox("Measurement and sample")
        form = QFormLayout(box)

        self.r_btn = QPushButton("Load reflectance file...")
        self.r_btn.clicked.connect(lambda: self._load("reflectance"))
        self.r_label = _info("no reflectance loaded")
        form.addRow(self.r_btn, self.r_label)

        self.t_btn = QPushButton("Load transmittance file...")
        self.t_btn.clicked.connect(lambda: self._load("transmittance"))
        self.t_label = _info("no transmittance loaded")
        form.addRow(self.t_btn, self.t_label)

        # One width for both. A QPushButton sizes itself to its own text, so
        # "reflectance" and "transmittance" gave two buttons that differ by a
        # few pixels and read as misaligned rather than as a pair. They do the
        # same thing to two halves of one measurement, so they look alike.
        both = max(self.r_btn.sizeHint().width(), self.t_btn.sizeHint().width())
        for button in (self.r_btn, self.t_btn):
            button.setMinimumWidth(both)

        self.substrate_combo = MaterialComboBox()
        compact_combo(self.substrate_combo)
        self.substrate_combo.setToolTip(
            "The substrate changes the result. Substituting one glass for another "
            "shifts the fitted thickness by around 2 nm and leaves about 0.7 pp "
            "of residual, which is the same size as the gap between competing "
            "published datasets for the film itself. Pick the slide you actually "
            "used, and if you do not know it, measure a bare piece and check the "
            "residual across the choices.")
        self.update_materials(self.db)
        form.addRow("Substrate", self.substrate_combo)

        self.substrate_mm = QDoubleSpinBox()
        self.substrate_mm.setRange(0.01, 20.0)
        self.substrate_mm.setDecimals(2)
        self.substrate_mm.setValue(1.10)
        self.substrate_mm.setSuffix(" mm")
        self.substrate_mm.setToolTip(
            "Only matters where the substrate absorbs, which for glass is the "
            "near ultraviolet. It is treated incoherently, so its exact value "
            "never produces fringes.")
        form.addRow("Substrate thickness", self.substrate_mm)

        self.d_spin = QDoubleSpinBox()
        self.d_spin.setRange(1.0, 5000.0)
        self.d_spin.setDecimals(0)
        self.d_spin.setValue(130.0)
        self.d_spin.setSuffix(" nm")
        form.addRow("Film thickness", self.d_spin)

        self.d_free = QCheckBox("fit the thickness")
        self.d_free.setChecked(True)
        self.d_free.setToolTip(
            "With the thickness free the fit determines n*d well and splits it "
            "into n and d using the reflectance amplitude. If you have measured "
            "the thickness independently, fix it here: fitting a quantity you "
            "already measured is the first thing a referee will ask about.")
        form.addRow("", self.d_free)

        # A thickness distribution across the spot, set rather than fitted.
        spread_row = QHBoxLayout()
        self.d_spread_check = QCheckBox("Gaussian thickness spread")
        self.d_spread_check.toggled.connect(self._on_spread_toggled)
        spread_row.addWidget(self.d_spread_check)
        self.d_spread = QDoubleSpinBox()
        self.d_spread.setRange(0.0, 1000.0)
        self.d_spread.setDecimals(0)
        self.d_spread.setSuffix(" nm")
        self.d_spread.setEnabled(False)
        self.d_spread.setMaximumWidth(96)
        spread_row.addWidget(self.d_spread)
        spread_row.addWidget(InfoDot(
            "The thickness of a real film varies under the beam. Where it varies, "
            "the interference fringes in the measurement are shallower than any "
            "single-thickness model can make them, and a fit without a spread "
            "has to flatten its own fringes some other way: by lowering n, or "
            "by landing on the wrong thickness.<br><br>"
            "<b>Set by hand.</b> The spread and the oscillator widths "
            "broaden the same features, so letting the fit choose both invites "
            "it to report a film non-uniformity as an electronic linewidth. "
            "Put in what you know about the sample.<br><br>"
            "<b>The thickness above becomes the mean</b> of the distribution "
            "rather than the thickness itself. Capped at 20% of it, because "
            "beyond that a Gaussian starts reaching negative thickness and "
            "stops describing a film."))
        # The coherence length of the measuring light, beside the spread because
        # it washes out the same fringes for a different reason: the spread is
        # the sample's, this is the instrument's.
        spread_row.addSpacing(12)
        self.coherence_check = QCheckBox("Coherence length")
        self.coherence_check.toggled.connect(self._on_coherence_toggled)
        spread_row.addWidget(self.coherence_check)
        self.coherence_um = QDoubleSpinBox()
        self.coherence_um.setRange(1.0, 100000.0)
        self.coherence_um.setDecimals(0)
        self.coherence_um.setValue(150.0)
        self.coherence_um.setSuffix(" µm")
        self.coherence_um.setEnabled(False)
        self.coherence_um.setMaximumWidth(
            QFontMetrics(self.coherence_um.font()).horizontalAdvance("100000 µm") + 30)
        spread_row.addWidget(self.coherence_um)
        spread_row.addWidget(InfoDot(
            "The coherence length of the light the spectrophotometer measures "
            "with. Each wavelength it reports is really a band, set by its slit, "
            "and a band of width &Delta;&lambda; has a coherence length "
            "L<sub>c</sub> = &lambda;&sup2; / &Delta;&lambda;: a 2 nm band at "
            "550 nm is about 150 &micro;m.<br><br>"
            "Set, R and T are averaged over that band at every wavelength, which "
            "is what partially coherent light does to the film's fringes. They "
            "fade once the film's round trip 2nd is a fair fraction of "
            "L<sub>c</sub>, so for a film under a micrometer it changes nothing, "
            "and for one of tens of micrometers it decides whether the model has "
            "fringes at all. Where the band holds about ten fringes the film is "
            "solved as fully incoherent, which is that limit exactly.<br><br>"
            "<b>Set, not fitted.</b> It is a property of the instrument; read "
            "the bandwidth off its settings."))
        spread_row.addStretch(1)
        form.addRow("", spread_row)
        self.d_spin.valueChanged.connect(self._sync_spread_cap)
        self._sync_spread_cap()

        self.d_lo = QDoubleSpinBox(); self.d_lo.setDecimals(0)
        self.d_lo.setRange(1.0, 5000.0); self.d_lo.setValue(90.0); self.d_lo.setSuffix(" nm")
        self.d_hi = QDoubleSpinBox(); self.d_hi.setDecimals(0)
        self.d_hi.setRange(1.0, 5000.0); self.d_hi.setValue(180.0); self.d_hi.setSuffix(" nm")
        row = QHBoxLayout()
        row.addWidget(self.d_lo); row.addWidget(QLabel("to")); row.addWidget(self.d_hi)
        holder = QWidget(); holder.setLayout(row)
        form.addRow("Thickness range", holder)

        self.lam_lo = QDoubleSpinBox(); self.lam_lo.setDecimals(0)
        self.lam_lo.setRange(100.0, 5000.0); self.lam_lo.setValue(340.0); self.lam_lo.setSuffix(" nm")
        self.lam_hi = QDoubleSpinBox(); self.lam_hi.setDecimals(0)
        self.lam_hi.setRange(100.0, 5000.0); self.lam_hi.setValue(1000.0); self.lam_hi.setSuffix(" nm")
        # 15% wider than their text since 5.4.7: the ends were clipped against
        # the spin arrows at the larger text sizes.
        for spin in (self.lam_lo, self.lam_hi):
            spin.setMaximumWidth(round(1.15 * (
                QFontMetrics(spin.font()).horizontalAdvance("5000.0 nm") + 30)))
        # Ticked, the fit uses whatever the two files have in common and the
        # fields follow it rather than being edited. Both files are on the
        # instrument's own grid, so the common range is a fact about the
        # measurement and typing it in by hand is transcription.
        self.full_range = QCheckBox("full range")
        self.full_range.setToolTip(
            "Fit over every wavelength the two files share. Untick to set the "
            "ends by hand, which is what to do when the blue or the red end of "
            "the measurement is noisy or the film is opaque there.")
        self.full_range.toggled.connect(self._on_full_range)
        row2 = QHBoxLayout()
        row2.addWidget(self.full_range)
        row2.addWidget(self.lam_lo); row2.addWidget(QLabel("to")); row2.addWidget(self.lam_hi)
        holder2 = QWidget(); holder2.setLayout(row2)
        # "Fit range" is ambiguous in a panel that also carries a thickness
        # range: both are ranges and both are fitted within.
        form.addRow("Wavelength range to fit", holder2)
        return box

    #: What every control in the model box means, in one place. Long, because
    #: it is the one thing a first-time user of this tab has to read, and it is
    #: behind a dot so it costs nothing until it is wanted.
    MODEL_HELP = (
        "<b>Interband terms</b> &ndash; Tauc-Lorentz oscillators, one per "
        "absorption feature. Absorption is exactly zero below each term's own "
        "gap energy. Start with one; add a second only if the residuals show "
        "structure the first cannot follow.<br><br>"

        "<b>Free-carrier (Drude) term</b> &ndash; absorption by electrons "
        "already in the conduction band. Makes k rise and n fall toward the "
        "infrared. Tick it for a transparent conductor; leave it off for a "
        "dielectric or an organic layer.<br><br>"

        "<b>Film thickness</b> &ndash; fit it if you have not measured it. If "
        "you have, fix it: fitting a quantity you already know is the first "
        "thing a referee asks about.<br><br>"

        "<b>Gaussian thickness spread</b> &ndash; set, never fitted. The "
        "thickness above then means the average across the spot. Capped at 20% "
        "of it.<br><br>"

        "<b>Reflectance calibration factor</b> &ndash; a diagnostic. Near 1.00 "
        "means your reflectance scale is sound; far from it means re-measure, "
        "not keep the number.<br><br>"

        "<b>Uncertainty draws</b> &ndash; the error band on n and k, from the "
        "fit's own covariance. It is the fit's uncertainty, not the "
        "measurement's, so read it beside the residual plot.<br><br>"

        "<b>The result is Kramers-Kronig consistent by construction</b>, which "
        "is the reason for fitting a model rather than inverting R and T at "
        "each wavelength. Every term here is causal, so n and k come from a "
        "dielectric function that satisfies the relation in closed form. The "
        "one part a fit cannot pin down is &epsilon;<sub>&infin;</sub>, the "
        "constant standing in for absorption above the measured window &ndash; "
        "and that is the same term a Kramers-Kronig test over a finite window "
        "cannot determine either."
    )

    def _sync_spread_cap(self, *_):
        """Hold the spread at or under a fifth of the thickness it describes."""
        cap = max(float(np.floor(self.d_spin.value() * 0.2)), 1.0)
        self.d_spread.setMaximum(cap)
        self.d_spread.setToolTip(
            i18n.tr("At most 20% of the film thickness, so {cap} nm here.")
            .format(cap=f"{cap:.0f}"))

    def _on_spread_toggled(self, checked: bool):
        self.d_spread.setEnabled(checked)
        if checked and self.d_spread.value() == 0:
            self.d_spread.setValue(round(self.d_spin.value() * 0.05, 1))

    def _on_coherence_toggled(self, checked: bool):
        self.coherence_um.setEnabled(checked)

    def _build_right(self) -> QWidget:
        box = QGroupBox("How it was measured, and the model")
        outer = QVBoxLayout(box)

        # The dot sits at the top of the box rather than beside one field,
        # because what it explains is how the fields work together.
        head = QHBoxLayout()
        head.addWidget(_info("What these mean"))
        head.addWidget(InfoDot(self.MODEL_HELP))
        head.addStretch(1)
        outer.addLayout(head)

        form = QFormLayout()
        outer.addLayout(form)

        self.r_geometry = QComboBox()
        self.r_geometry.addItems(["front surface only", "total (rear surface included)"])
        compact_combo(self.r_geometry)
        self.r_geometry.setToolTip(
            "<b>front surface only</b>: the model counts the light reflected by "
            "the film and by the film/substrate interface, and not the light "
            "that crosses the substrate and comes back off its rear face. The "
            "substrate is treated as if it went on forever.<br><br>"
            "<b>total</b>: the rear face is included, which adds roughly 4% of "
            "the light that reached it, incoherently.<br><br>"
            "An integrating sphere collects everything that leaves the front of "
            "the sample, so total is the physically complete description and is "
            "what most instruments measure. Front surface only is nonetheless "
            "the better fit on many real samples, and when it is, that is "
            "information about the measurement rather than about the film: the "
            "rear reflection was lost. It is lost when the back face is frosted, "
            "taped, index-matched or resting on a dark mount, when the sample is "
            "tilted enough for the rear beam to miss the port, and when the "
            "instrument's own baseline already removed it.<br><br>"
            "Checkable against the data: a total reflectance cannot fall below "
            "the bare substrate's own reflectance, about 8% for glass, so a "
            "curve that dips under that came from a front-surface measurement "
            "whatever the instrument called it.")
        form.addRow("Reflectance geometry", self.r_geometry)

        self.t_reference = QComboBox()
        self.t_reference.addItems(["absolute", "referenced to bare substrate"])
        compact_combo(self.t_reference)
        form.addRow("Transmittance reference", self.t_reference)

        self.illumination = QComboBox()
        self.illumination.addItems(["film side", "substrate side"])
        compact_combo(self.illumination)
        self.illumination.setToolTip(
            "Transmittance is the same from either side. Reflectance is not, "
            "once the film absorbs.")
        form.addRow("Illuminated face", self.illumination)

        self.n_terms = QSpinBox()
        self.n_terms.setRange(1, 3)
        self.n_terms.setValue(1)
        self.n_terms.setToolTip(
            "Tauc-Lorentz terms for the interband absorption. Start at one. Add "
            "a second only if the residuals show structure the first cannot "
            "follow: extra terms always lower the residual and can trade "
            "against the thickness.")
        form.addRow("Interband terms", self.n_terms)

        self.use_drude = QCheckBox("free-carrier (Drude) term")
        self.use_drude.setChecked(True)
        self.use_drude.setToolTip(
            "Needed for a conducting oxide, where it is what makes k rise and n "
            "fall toward the infrared. Turn it off for a dielectric.")
        form.addRow("", self.use_drude)

        self.fit_r_scale = QCheckBox("allow a reflectance calibration factor")
        self.fit_r_scale.setToolTip(
            "Lets the fit multiply your measured reflectance by one constant, "
            "and reports the number it chose in the results table.<br><br>"
            "Why: a reflectance that reads uniformly low, from a sample not "
            "seated flush or a mis-set reference standard, looks exactly like a "
            "film with a low refractive index, and the fit will lower n and "
            "raise the thickness to match it.<br><br>"
            "How to read the number the fit reports: close to 1.00 means your "
            "reflectance scale is sound and nothing was needed. Far from 1.00, "
            "say below 0.9 or above 1.1, means the instrument and the model "
            "disagree about the overall level, and the film is unlikely to be "
            "the reason. Re-measure. Do not keep the number as a correction: a "
            "free multiplier on one of the two measurements can also swallow "
            "real signal.")
        form.addRow("", self.fit_r_scale)

        self.n_draws = QSpinBox()
        self.n_draws.setRange(0, 2000)
        self.n_draws.setValue(200)
        self.n_draws.setToolTip(
            "How many times to resample the fitted parameters in order to draw "
            "an error band around n and k. Zero draws no band.<br><br>"
            "Each draw takes one set of parameters from the fit's covariance, "
            "runs it through the same model, and keeps the resulting n and k "
            "curves. The band is the spread of those curves, so it shows how "
            "much the fit's own uncertainty moves the answer. 200 is enough for "
            "a smooth band; more is slower and adds little.<br><br>"
            "It is not the full uncertainty. The calculation assumes the "
            "residuals are independent from point to point, which noise on a "
            "measured spectrum usually is not. A narrow band under a residual "
            "plot that still shows structure is describing the fit, not the "
            "film, so read the two together.")
        form.addRow("Uncertainty draws", self.n_draws)

        self.show_refs = QCheckBox("overlay the substrate-tab material")
        self.show_refs.setChecked(True)
        self.show_refs.setToolTip(
            "Draw the material chosen below on the n and k plots, as a dashed "
            "line beside the fitted pair. It is a reference to compare against "
            "and takes no part in the fit. Use it to see whether the film you "
            "measured agrees with a published determination of the same "
            "material.")
        form.addRow("", self.show_refs)

        self.compare_combo = MaterialComboBox()
        compact_combo(self.compare_combo)
        # Both of these redraw the last fit rather than asking for a new one.
        # Choosing a different material to compare against does not change the
        # fit, so making the user run it again to see the comparison was asking
        # for a minute of arithmetic to answer a question about a dashed line.
        self.compare_combo.currentTextChanged.connect(self._redraw)
        self.show_refs.toggled.connect(self._redraw)
        form.addRow("Compare against", self.compare_combo)
        outer.addStretch(1)
        return box

    # -- data --------------------------------------------------------------

    def update_materials(self, db):
        """Called by the main window when the database gains a material."""
        self.db = db
        for combo, prefer in ((self.substrate_combo, "Glass"),
                              (getattr(self, "compare_combo", None), "ITO")):
            if combo is None:
                continue
            current = combo.currentText()
            combo.blockSignals(True)
            fill_material_combo(combo, db.names, self.sources,
                                session=getattr(db, "session_added", None),
                                current=current if current in db.names else None,
                                prefer=prefer, quality=db.data_quality)
            combo.blockSignals(False)

    def _load(self, role: str):
        path, _ = QFileDialog.getOpenFileName(
            self, f"Select the {role} file", "", MEASUREMENT_FILTER)
        if not path:
            return
        dlg = SpectrumImportDialog(path, role=role, parent=self.window())
        if dlg.file is None or not dlg.exec():
            return
        spec = dlg.spectrum
        name = Path(path).name
        note = " (percent, divided by 100)" if spec.y_was_percent else ""
        text = (f"{name}: {spec.x.size} points, "
                f"{spec.x.min():.0f} to {spec.x.max():.0f} nm{note}")
        if role == "reflectance":
            self.r_spectrum, _ = spec, self.r_label.setText(text)
        else:
            self.t_spectrum, _ = spec, self.t_label.setText(text)
        self._sync_full_range()
        self._maybe_warn_geometry()

    def _on_full_range(self, on: bool):
        """Gray the two ends out and take them from the files instead."""
        self.lam_lo.setEnabled(not on)
        self.lam_hi.setEnabled(not on)
        if on:
            self._sync_full_range()

    def _sync_full_range(self):
        """Show the range the two loaded files actually share."""
        if not self.full_range.isChecked():
            return
        band = self._common_range()
        if band is None:
            return
        lo, hi = band
        for spin, value in ((self.lam_lo, lo), (self.lam_hi, hi)):
            spin.blockSignals(True)
            spin.setValue(value)
            spin.blockSignals(False)

    def _common_range(self):
        """(lo, hi) covered by both measurements, or None."""
        if self.r_spectrum is None or self.t_spectrum is None:
            return None
        lo = max(float(self.r_spectrum.x.min()), float(self.t_spectrum.x.min()))
        hi = min(float(self.r_spectrum.x.max()), float(self.t_spectrum.x.max()))
        return (lo, hi) if hi > lo else None

    def _maybe_warn_geometry(self):
        """
        The one check that can be made before any fitting.

        A total reflectance of a film on glass cannot sit below the bare
        substrate value. If it does, the setting is wrong, and the fit will
        otherwise return a confidently wrong index.
        """
        if self.r_spectrum is None:
            return
        band = (self.r_spectrum.x >= 450) & (self.r_spectrum.x <= 800)
        if not np.any(band):
            return
        lowest = float(np.min(self.r_spectrum.y[band]))
        is_total = self.r_geometry.currentIndex() == 1
        if lowest < 0.07 and is_total:
            self.status_label.setText(
                f"The reflectance dips to {100*lowest:.2f}% between 450 and 800 nm. "
                f"A total reflectance of a film on glass cannot fall below the bare "
                f"substrate's own value, about 8%. This looks like a front-surface "
                f"measurement: consider changing the reflectance geometry setting.")
        elif lowest > 0.07 and not is_total:
            self.status_label.setText(
                f"The reflectance stays above {100*lowest:.2f}% between 450 and 800 nm, "
                f"which is consistent with the substrate's rear surface being included. "
                f"Check the reflectance geometry setting.")

    # -- running -----------------------------------------------------------

    def _starts(self):
        n_terms = self.n_terms.value()
        centres = [4.8, 6.5, 3.2][:n_terms]
        gaps = [3.6, 3.9, 2.6][:n_terms]
        out = []
        for eps_inf in (2.5, 3.4):
            for Ep, gam in ((1.4, 0.12), (1.9, 0.20)):
                terms = [TaucLorentzTerm(90.0 / n_terms, c, 1.1, g)
                         for c, g in zip(centres, gaps)]
                out.append(OscillatorModel(
                    eps_inf=eps_inf, tauc_lorentz=terms,
                    drude=DrudeTerm(Ep, gam) if self.use_drude.isChecked() else None))
        return out

    def run(self):
        if self.r_spectrum is None or self.t_spectrum is None:
            QMessageBox.information(
                self, "Two files needed",
                "This needs both a reflectance and a transmittance of the same "
                "sample. One of the two on its own leaves n and k undetermined "
                "at every wavelength.")
            return

        lam = self.t_spectrum.x
        T = self.t_spectrum.y
        R = np.interp(lam, self.r_spectrum.x, self.r_spectrum.y,
                      left=np.nan, right=np.nan)

        cfg = ExtractionConfig(
            substrate=self.substrate_combo.currentText(),
            substrate_thickness_nm=self.substrate_mm.value() * 1e6,
            thickness_nm=self.d_spin.value(),
            thickness_bounds=((self.d_lo.value(), self.d_hi.value())
                              if self.d_free.isChecked() else None),
            r_geometry="front" if self.r_geometry.currentIndex() == 0 else "total",
            t_reference="absolute" if self.t_reference.currentIndex() == 0 else "substrate",
            illumination="film" if self.illumination.currentIndex() == 0 else "substrate",
            fit_range_nm=(self._common_range() or (self.lam_lo.value(),
                                                   self.lam_hi.value())
                          if self.full_range.isChecked()
                          else (self.lam_lo.value(), self.lam_hi.value())),
            fit_r_scale=self.fit_r_scale.isChecked(),
            thickness_spread_nm=(self.d_spread.value()
                                 if self.d_spread_check.isChecked() else 0.0),
            coherence_length_nm=(self.coherence_um.value() * 1000.0
                                 if self.coherence_check.isChecked() else 0.0),
            n_draws=self.n_draws.value())

        # On a worker thread since 4.83. A fit with a thickness spread evaluates
        # the stack once per quadrature point per iteration and takes half a
        # minute; run on the interface thread that is a frozen window with no
        # progress and no way out, and the first report of it was someone
        # closing the application from the task bar.
        self.run_btn.setEnabled(False)
        self.status_label.setText("Fitting...")
        starts = self._starts()
        res, error, seconds = run_job(
            self, "Extracting n and k",
            lambda report: extract_nk(lam, R, T, self.db, cfg, starts=starts,
                                      progress=report),
            label="Fitting the oscillator model to R and T...")
        self.run_btn.setEnabled(True)
        if error:
            QMessageBox.critical(self, "Extraction failed", error)
            self.status_label.setText(f"Failed: {error}")
            return
        if res is None:
            self.status_label.setText("Fit canceled.")
            return

        self.result = res
        self._show(res, cfg)
        announce(self, seconds)

    def _redraw(self, *_):
        """Redraw the plots for the fit already in hand, with the new overlay."""
        if self.result is None:
            return
        self.plot.plot(self.result, references=self._references(self.result))

    def _references(self, res) -> dict:
        """The comparison material sampled on the fit's own grid, or nothing."""
        name = self.compare_combo.currentText()
        if not self.show_refs.isChecked() or not name or self.db is None:
            return {}
        try:
            nk = self.db.nk(name, res.lam_nm)
        except Exception:
            return {}
        return {name: (nk.real, nk.imag)}

    def _show(self, res, cfg):
        self.table.setRowCount(len(res.bands))
        for i, (lo, hi, rr, rb, tr, tb) in enumerate(res.bands):
            for j, v in enumerate((f"{lo:.0f} to {hi:.0f}", fmt_value(100 * rr),
                                   fmt_value(100 * rb), fmt_value(100 * tr),
                                   fmt_value(100 * tb))):
                self.table.setItem(i, j, QTableWidgetItem(v))
        fit_columns(self.table)

        self.plot.plot(res, references=self._references(res))

        bits = [f"d = {fmt_value(res.thickness_nm)} nm"]
        if np.isfinite(res.thickness_sigma) and res.thickness_sigma > 0:
            bits[-1] += f" +/- {fmt_value(res.thickness_sigma)}"
        bits.append(f"R RMSE {fmt_value(100*res.r_rmse)} pp")
        bits.append(f"T RMSE {fmt_value(100*res.t_rmse)} pp")
        if cfg.fit_r_scale:
            bits.append(f"reflectance calibration factor {fmt_value(res.r_scale)}")
        note = ""
        if cfg.fit_r_scale and abs(res.r_scale - 1.0) > 0.05:
            note = (" The calibration factor is far from 1.0, which points at the "
                    "instrument rather than the film. Re-measure the reflectance "
                    "before using these constants.")
        if not res.success:
            note += f" The fit did not converge cleanly: {res.message}"
        self.status_label.setText(", ".join(bits) + "." + note)
        self.add_btn.setEnabled(True)
        self.export_btn.setEnabled(True)
        self.copy_btn.setEnabled(True)

    # -- output ------------------------------------------------------------

    def add_to_materials(self):
        if self.result is None:
            return
        r = self.result
        name, ok = QInputDialog.getText(self, "Name the material",
                                        "Name for the extracted constants:")
        if not ok or not name:
            return
        overwrite = False
        if name in self.db.names:
            reply = QMessageBox.question(
                self, "Material exists",
                f"{name!r} is already in the database. Replace it?\n\n"
                f"Any layer currently using it will pick up the new values on "
                f"the next compute.")
            if reply != QMessageBox.StandardButton.Yes:
                return
            overwrite = True
        try:
            self.db.add_material(name, r.lam_nm, r.n, r.k, overwrite=overwrite)
        except Exception as exc:
            QMessageBox.critical(self, "Could not add material", str(exc))
            return
        if self.on_materials_changed is not None:
            self.on_materials_changed()
        self.update_materials(self.db)
        self.status_label.setText(
            f"Added {name!r}, {r.lam_nm.min():.0f} to {r.lam_nm.max():.0f} nm. "
            f"It is selectable as a layer on the Stack definition, Thickness Sweep "
            f"and IQE tabs. It lives in memory only: export the database from "
            f"the Kramers-Kronig tab to keep it.")

    def _nk_text(self) -> str:
        """The same columns the file gets, uncertainties included when present."""
        r = self.result
        if r is None:
            return ""
        cols, names = [r.lam_nm, r.n, r.k], ["wavelength_nm", "n", "k"]
        if r.n_sigma is not None:
            cols += [r.n_sigma, r.k_sigma]
            names += ["n_sigma", "k_sigma"]
        return table_text(names, cols, fmt="%.6f")

    def export(self):
        if self.result is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Export extracted n and k", "extracted_nk.csv",
            "CSV files (*.csv);;Text files (*.txt);;All files (*)")
        if not path:
            return
        r = self.result
        cols = [r.lam_nm, r.n, r.k]
        header = ["wavelength_nm", "n", "k"]
        if r.n_sigma is not None:
            cols += [r.n_sigma, r.k_sigma]
            header += ["n_sigma", "k_sigma"]
        try:
            np.savetxt(path, np.column_stack(cols), delimiter=",",
                       header=",".join(header), comments="",
                       fmt="%.6f", encoding="utf-8")
        except Exception as exc:
            QMessageBox.critical(self, "Export failed", str(exc))
            return
        self.status_label.setText(f"Wrote {path}")

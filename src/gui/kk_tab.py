"""
Kramers-Kronig tab: compute one optical constant from the other.

Two input sources:

  File          a two-column {wavelength_nm, value} table, the standalone tool's
                original use case, for turning a measured k into an n.

  Material      any material already in the loaded nk database. Since that table
                has both constants, the tabulated value of the computed one is
                overlaid and the residual reported. That is a Kramers-Kronig
                consistency check on the very data the TMM stack is built from:
                if a material's tabulated n disagrees with the transform of its
                own k, the pair is not physically consistent, and every R, T and
                Tf computed from it inherits that error.

Direction defaults to k -> n, which is the well-conditioned one. n -> k is
available but flagged in the interface, since over a finite measured window its
error is about two orders of magnitude larger (see tmm.kramers_kronig).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QFormLayout, QGroupBox, QLabel,
    QPushButton, QRadioButton, QButtonGroup, QComboBox, QSpinBox, QCheckBox,
    QDoubleSpinBox, QFileDialog, QInputDialog, QMessageBox, QScrollArea,
    QApplication,
)

from tmm.io_utils import import_xy_file
from tmm.kramers_kronig import MAX_POINTS, resample, transform

from .export_dialog import ExportDataDialog
from .notation import InfoDot
from .scroll_guard import harden_focus
from .material_combo import MaterialComboBox, fill_material_combo
from .work import announced
from .theme import muted
from .plot_canvas import NKPlot


#: Behind the question mark beside the Anchor heading.
ANCHOR_HELP = (
    "Over a 325 to 1000 nm window the unanchored transform omits every "
    "absorption feature outside it, which is most of the integral, so it "
    "returns values near n = 1.<br><br>"
    "Anchoring to one independently known index removes that constant "
    "offset and leaves the dispersion, which is the part a finite "
    "measurement determines.<br><br>"
    "Pick a transparent wavelength, where k is small and n is best known."
)


class KKTab(QWidget):
    def __init__(self, db, on_materials_changed=None, sources: dict | None = None,
                 parent=None):
        super().__init__(parent)
        self.db = db
        # Shelves for the grouped material dropdown, from the workbook's
        # Sources sheet. Absent is fine: everything then lists under "Other".
        self.sources = sources or {}
        self.on_materials_changed = on_materials_changed
        self.result = None
        self.file_data = None       # (lambda_nm, values) from an imported file
        self.file_label = ""

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        outer.addWidget(scroll)
        content = QWidget()
        scroll.setWidget(content)
        layout = QVBoxLayout(content)

        # --- source --------------------------------------------------------
        source_box = QGroupBox("Input data")
        source_layout = QVBoxLayout(source_box)

        self.source_group = QButtonGroup(self)
        self.radio_material = QRadioButton("Material from the loaded nk database")
        self.radio_file = QRadioButton("Two-column file (wavelength_nm, value)")
        self.radio_material.setChecked(True)
        self.source_group.addButton(self.radio_material)
        self.source_group.addButton(self.radio_file)

        material_row = QHBoxLayout()
        material_row.addWidget(self.radio_material)
        self.material_combo = MaterialComboBox()
        fill_material_combo(self.material_combo, db.names, self.sources,
                            session=getattr(db, "session_added", None),
                            quality=db.data_quality)
        material_row.addWidget(self.material_combo, stretch=1)
        source_layout.addLayout(material_row)

        file_row = QHBoxLayout()
        file_row.addWidget(self.radio_file)
        self.import_btn = QPushButton("Import file...")
        self.import_btn.clicked.connect(self.import_file)
        # A second door for the same tab. The two-column reader guesses, and a
        # file of alpha in m^-1 beside a wavelength in micrometers has nothing
        # in it to guess from: the numbers are as plausible one way as the
        # other, and the transform of the wrong one returns a well formed n of
        # ten million. This one asks instead, the way the EQE and reflectance
        # imports do, and computes k = alpha lambda / 4 pi from the answers.
        self.import_alpha_btn = QPushButton("Import α file...")
        self.import_alpha_btn.setToolTip(
            "Import an absorption coefficient and convert it to k. You choose "
            "which columns hold the abscissa and α, and what units each is in; "
            "k = α λ / 4π follows from those.")
        self.import_alpha_btn.clicked.connect(self.import_alpha_file)
        self.file_label_widget = QLabel("(none)")
        file_row.addWidget(self.import_btn)
        file_row.addWidget(self.import_alpha_btn)
        file_row.addWidget(self.file_label_widget, stretch=1)
        source_layout.addLayout(file_row)
        layout.addWidget(source_box)

        # --- transform -----------------------------------------------------
        opts_box = QGroupBox("Transform")
        opts_form = QFormLayout(opts_box)

        self.direction_combo = QComboBox()
        self.direction_combo.addItem("k -> n  (well conditioned)", "k->n")
        self.direction_combo.addItem("n -> k  (sensitive to window width)", "n->k")
        self.direction_combo.currentIndexChanged.connect(self._update_direction_note)
        opts_form.addRow("Direction:", self.direction_combo)

        self.trim_spin = QSpinBox()
        self.trim_spin.setRange(0, 50)
        self.trim_spin.setValue(2)
        opts_form.addRow("Trim edge points:", self.trim_spin)

        self.resample_check = QCheckBox(f"Resample to at most {MAX_POINTS} points")
        self.resample_check.setChecked(True)
        opts_form.addRow(self.resample_check)

        # --- anchor --------------------------------------------------------
        anchor_box = QGroupBox("")
        anchor_outer = QVBoxLayout(anchor_box)
        anchor_head = QHBoxLayout()
        anchor_title = QLabel("Anchor (singly-subtractive form, k → n only)")
        anchor_title_font = anchor_title.font()
        anchor_title_font.setBold(True)
        anchor_title.setFont(anchor_title_font)
        anchor_head.addWidget(anchor_title)
        # The paragraph explaining why an anchor is needed at all used to sit
        # under the last field, five lines of it, and it set the height of the
        # box every time the tab was opened. Behind the question mark, where
        # the rest of this program keeps the same kind of text.
        anchor_head.addWidget(InfoDot(ANCHOR_HELP))
        anchor_head.addStretch(1)
        anchor_outer.addLayout(anchor_head)
        anchor_form = QFormLayout()
        anchor_outer.addLayout(anchor_form)
        self.anchor_check = QCheckBox("Anchor the transform to a known n")
        self.anchor_check.setChecked(True)
        self.anchor_check.toggled.connect(self._update_anchor_enabled)
        anchor_form.addRow(self.anchor_check)

        self.anchor_lambda_spin = QDoubleSpinBox()
        self.anchor_lambda_spin.setRange(1.0, 100000.0)
        self.anchor_lambda_spin.setDecimals(0)
        self.anchor_lambda_spin.setValue(950.0)
        self.anchor_lambda_spin.valueChanged.connect(self._sync_anchor_from_db)
        anchor_form.addRow("Anchor wavelength (nm):", self.anchor_lambda_spin)

        self.anchor_from_db_check = QCheckBox("Take the anchor value from the tabulated n")
        self.anchor_from_db_check.setChecked(True)
        self.anchor_from_db_check.toggled.connect(self._update_anchor_enabled)
        anchor_form.addRow(self.anchor_from_db_check)

        self.anchor_n_spin = QDoubleSpinBox()
        self.anchor_n_spin.setRange(0.0, 100.0)
        self.anchor_n_spin.setDecimals(4)
        self.anchor_n_spin.setValue(1.5)
        anchor_form.addRow("n at that wavelength:", self.anchor_n_spin)

        # Side by side and the same width. Two short forms stacked left the
        # panel a column of half-empty rows, and every field in them was as
        # wide as the window because a QFormLayout grows its fields.
        for spin in (self.trim_spin, self.anchor_lambda_spin, self.anchor_n_spin):
            spin.setMaximumWidth(110)
        self.direction_combo.setMaximumWidth(260)
        pair_row = QHBoxLayout()
        pair_row.addWidget(opts_box, 1)
        pair_row.addWidget(anchor_box, 1)
        layout.addLayout(pair_row)

        self.material_combo.currentIndexChanged.connect(self._sync_anchor_from_db)
        self.radio_material.toggled.connect(self._update_anchor_enabled)
        self._update_anchor_enabled()

        self.direction_note = QLabel("")
        self.direction_note.setWordWrap(True)
        layout.addWidget(self.direction_note)
        self._update_direction_note()

        # --- run -----------------------------------------------------------
        run_row = QHBoxLayout()
        self.run_btn = QPushButton("Compute Kramers-Kronig")
        self.run_btn.clicked.connect(self.compute)
        self.export_btn = QPushButton("Export n, k, α...")
        self.export_btn.clicked.connect(self.export)
        self.export_btn.setEnabled(False)
        run_row.addWidget(self.run_btn)
        run_row.addWidget(self.export_btn)
        run_row.addStretch(1)
        layout.addLayout(run_row)

        use_row = QHBoxLayout()
        self.add_material_btn = QPushButton("Add to stack materials...")
        self.add_material_btn.clicked.connect(self.add_to_materials)
        self.add_material_btn.setEnabled(False)
        self.add_material_btn.setToolTip(
            "Register this n,k pair as a material, selectable immediately on the "
            "Stack definition, Thickness Sweep and IQE tabs.")
        self.save_db_btn = QPushButton("Save materials database as...")
        self.save_db_btn.clicked.connect(self.save_database)
        self.save_db_btn.setToolTip(
            "Write every material, including ones added here, to an .xlsx in the "
            "format 'Load materials file...' reads.")
        use_row.addWidget(self.add_material_btn)
        use_row.addWidget(self.save_db_btn)
        use_row.addStretch(1)
        layout.addLayout(use_row)

        self.status_label = QLabel("Pick a source and click Compute Kramers-Kronig.")
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)

        # --- view ----------------------------------------------------------
        view_row = QHBoxLayout()
        view_row.addWidget(QLabel("X axis:"))
        self.x_group = QButtonGroup(self)
        self.radio_wl = QRadioButton("Wavelength (nm)")
        self.radio_ev = QRadioButton("Photon energy (eV)")
        self.radio_wl.setChecked(True)
        self.x_group.addButton(self.radio_wl)
        self.x_group.addButton(self.radio_ev)
        self.radio_wl.toggled.connect(self._redraw)
        view_row.addWidget(self.radio_wl)
        view_row.addWidget(self.radio_ev)
        self.log_k_check = QCheckBox("Log k axis")
        self.log_k_check.toggled.connect(self._redraw)
        view_row.addWidget(self.log_k_check)
        view_row.addStretch(1)
        layout.addLayout(view_row)

        self.plot = NKPlot()
        self.plot.setMinimumHeight(460)
        layout.addWidget(self.plot, stretch=1)

        for note in (self.direction_note, self.status_label):
            muted(note)
        harden_focus(self)


    # -- inputs -------------------------------------------------------------

    def update_materials(self, db):
        """Called when the main window swaps the nk database at runtime."""
        self.db = db
        current = self.material_combo.currentText()
        self.material_combo.blockSignals(True)
        self.material_combo.clear()
        fill_material_combo(self.material_combo, db.names, self.sources,
                            session=getattr(db, "session_added", None),
                            current=current, quality=db.data_quality)
        if current in db.names:
            self.material_combo.setCurrentText(current)
        self.material_combo.blockSignals(False)

    def _update_anchor_enabled(self):
        """The anchor is defined for k -> n, and its value can only be read from
        the database when the input is a database material."""
        is_kn = self.direction_combo.currentData() == "k->n"
        on = self.anchor_check.isChecked() and is_kn
        self.anchor_check.setEnabled(is_kn)
        self.anchor_lambda_spin.setEnabled(on)
        from_db_possible = on and self.radio_material.isChecked()
        self.anchor_from_db_check.setEnabled(from_db_possible)
        self.anchor_n_spin.setEnabled(on and not (from_db_possible and self.anchor_from_db_check.isChecked()))
        self._sync_anchor_from_db()

    def _sync_anchor_from_db(self):
        """Mirror the tabulated n at the anchor wavelength into the spinbox, so
        the value in use is always visible even when it is read automatically."""
        if not (self.radio_material.isChecked() and self.anchor_from_db_check.isChecked()):
            return
        name = self.material_combo.currentText()
        if not name:
            return
        try:
            # read inside the measured range only: beyond it nk() holds the
            # edge value, which would show as a tabulated n that was never measured
            grid = np.asarray(self.db.wavelength, dtype=float)
            lo, hi = self.db.coverage_nm(name)
            lam = grid[(grid >= lo) & (grid <= hi)] if np.isfinite(lo) else grid
            n_tab = np.real(self.db.nk(name, lam))
            self.anchor_n_spin.setValue(float(np.interp(self.anchor_lambda_spin.value(), lam, n_tab)))
        except Exception:
            pass

    def _update_direction_note(self):
        if self.direction_combo.currentData() == "n->k":
            self.direction_note.setText(
                "n -> k is inherently more sensitive to how much of the spectrum was measured "
                "than k -> n. Against a Lorentz oscillator over the same window, the mean error "
                "is about 3e-2 for n -> k versus 5e-4 for k -> n. Treat the computed k as a "
                "sanity check, not as a source of database values."
            )
        else:
            self.direction_note.setText(
                "k -> n is the well-conditioned direction: the w'*k(w') weighting suppresses the "
                "contribution of the unmeasured far infrared."
            )

    def import_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Import two-column data", "",
            "Data files (*.dat *.txt *.csv);;All files (*)")
        if not path:
            return
        try:
            lam, values = import_xy_file(path)
        except Exception as e:
            QMessageBox.critical(self, "Import failed", str(e))
            return
        lam, values, note = self._checked_units(lam, values)
        if lam is None:
            return
        self.file_data = (lam, values)
        self.file_label = Path(path).stem
        self.file_label_widget.setText(
            f"{Path(path).name}  ({len(lam)} points){note}")
        self.radio_file.setChecked(True)

    def import_alpha_file(self):
        """Import an absorption coefficient, converted to k on the way in."""
        path, _ = QFileDialog.getOpenFileName(
            self, "Import absorption coefficient", "",
            "Data files (*.dat *.txt *.csv);;All files (*)")
        if not path:
            return
        from .import_dialog import SpectrumImportDialog
        dialog = SpectrumImportDialog(path, role="alpha", parent=self)
        if dialog.file is None or not dialog.exec():
            return
        spec = dialog.spectrum
        if spec is None or spec.x.size == 0:
            return
        self.file_data = (np.asarray(spec.x, dtype=float),
                          np.asarray(spec.y, dtype=float))
        self.file_label = Path(path).stem
        self.file_label_widget.setText(
            f"{Path(path).name}  ({spec.x.size} points, k from α)")
        # k -> n is the only direction this makes sense in: what was
        # imported is an absorption, and n is what is wanted from it.
        index = self.direction_combo.findData("k->n")
        if index >= 0:
            self.direction_combo.setCurrentIndex(index)
        self.radio_file.setChecked(True)

    def _checked_units(self, lam, values):
        """
        Stop an absorption coefficient being transformed as if it were k.

        Both are a second column beside a wavelength and both get called the
        absorption, so the two get swapped; the transform then returns a
        perfectly well formed n of 10^7 and the anchor sits invisibly at 1.9 on
        an axis twenty million tall. That is what happened with a file whose
        header said k and whose values were alpha in m^-1.

        Nothing is converted without being asked. The dialog shows what the
        numbers would mean in each unit, including the band gap each reading
        implies, which is what settles it for the person who measured the film.
        """
        from tmm.unit_check import check_k_column, k_from_alpha

        if self.direction_combo.currentData() != "k->n":
            return lam, values, ""          # the column is n, and n is not bounded
        verdict = check_k_column(lam, values)
        if not verdict.looks_wrong:
            return lam, values, ""

        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle("These are not extinction coefficients")
        box.setText(verdict.message())
        box.setInformativeText(
            "Convert, or keep the numbers as they are and transform them "
            "unchanged.")
        buttons = {}
        for reading in verdict.alternatives:
            label = f"Convert from {reading.unit}"
            buttons[box.addButton(label, QMessageBox.ButtonRole.AcceptRole)] = reading
        keep = box.addButton("Keep as k", QMessageBox.ButtonRole.DestructiveRole)
        cancel = box.addButton(QMessageBox.StandardButton.Cancel)
        likely = verdict.best_alternative()
        box.setDefaultButton(next((b for b, r in buttons.items() if r is likely),
                                  cancel))
        box.exec()

        clicked = box.clickedButton()
        if clicked is cancel:
            return None, None, ""
        if clicked is keep:
            return lam, values, "  (kept as k)"
        reading = buttons[clicked]
        per_cm = reading.unit == "cm^-1"
        return (lam, k_from_alpha(lam, values, per_cm=per_cm),
                f"  (converted from {reading.unit})")

    # -- compute ------------------------------------------------------------

    @announced
    def compute(self):
        direction = self.direction_combo.currentData()
        known_is_k = direction == "k->n"

        if self.radio_material.isChecked():
            name = self.material_combo.currentText()
            if not name:
                QMessageBox.warning(self, "No material", "The loaded database has no materials.")
                return
            # Only where the dataset has numbers. The workbook grid runs 210 to
            # 2500 nm and nk() holds a column's edge value beyond its data, so
            # transforming the whole grid integrated a k that was never
            # measured: ITO (Minenkov 2024) stops at 1688 nm, its k was held at
            # 1.75 to 2500 nm, and the computed n climbed to 5 (until 5.4.8).
            grid = np.asarray(self.db.wavelength, dtype=float)
            lo, hi = self.db.coverage_nm(name)
            lam = grid[(grid >= lo) & (grid <= hi)] if np.isfinite(lo) else grid
            nk = self.db.nk(name, lam)
            values = np.imag(nk) if known_is_k else np.real(nk)
            reference = np.real(nk) if known_is_k else np.imag(nk)
            label = name
        else:
            if self.file_data is None:
                QMessageBox.warning(self, "No file", "Import a two-column file first.")
                return
            lam, values = self.file_data
            reference = None
            label = self.file_label

        if len(lam) > MAX_POINTS:
            if not self.resample_check.isChecked():
                QMessageBox.warning(
                    self, "Too many points",
                    f"{len(lam)} points exceeds the {MAX_POINTS}-point limit of the N² kernel. "
                    f"Tick the resample option or thin the data first.")
                return
            lam_r, values = resample(lam, values, MAX_POINTS)
            if reference is not None:
                _, reference = resample(lam, reference, MAX_POINTS)
            lam = lam_r

        use_anchor = self.anchor_check.isChecked() and known_is_k
        anchor_lambda = self.anchor_lambda_spin.value() if use_anchor else None
        anchor_n = self.anchor_n_spin.value() if use_anchor else None
        if use_anchor and not (lam.min() < anchor_lambda < lam.max()):
            QMessageBox.warning(
                self, "Anchor outside the data",
                f"The anchor wavelength {anchor_lambda:g} nm must lie inside "
                f"{lam.min():.1f} to {lam.max():.1f} nm.")
            return

        self.run_btn.setEnabled(False)
        QApplication.processEvents()
        try:
            self.result = transform(lam, values, direction,
                                    trim_edge_points=self.trim_spin.value(),
                                    reference=reference,
                                    anchor_lambda_nm=anchor_lambda,
                                    anchor_n=anchor_n)
        except Exception as e:
            QMessageBox.critical(self, "Transform failed", str(e))
            return
        finally:
            self.run_btn.setEnabled(True)

        self._redraw()
        self.export_btn.setEnabled(True)
        self.add_material_btn.setEnabled(True)
        self._suggested_name = f"{label}_KK"
        # what the transform was run on, so the consistency panel can name it
        self.result_label = label

        r = self.result
        anchor_txt = (f", anchored to n = {r.anchor_value:.4f} at {r.anchor_lambda_nm:g} nm"
                      if r.anchor_lambda_nm is not None else ", unanchored")
        lines = [
            f"{label}: {direction} over {r.lambda_nm.min():.1f} to {r.lambda_nm.max():.1f} nm, "
            f"{r.n_input_points} input points, {len(r.lambda_nm)} after trimming{anchor_txt}."
        ]
        if r.reference is not None:
            constant = "n" if known_is_k else "k"
            lines.append(f"Against the tabulated {constant}: RMSE {r.rmse:.4g} over the full "
                         f"window, {r.rmse_central:.4g} over the central 80%. "
                         f"Worst point {r.max_abs_error:.4g} at {r.worst_lambda_nm:.0f} nm.")
            lines.append(self._verdict(r, known_is_k))
        else:
            lines.append("No tabulated counterpart in a plain two-column file, so there is "
                         "nothing to check the transform against. Edge values carry the "
                         "largest truncation error.")
        self.status_label.setText("\n".join(lines))

    def _verdict(self, result, known_is_k: bool) -> str:
        """
        Turn the residual into a statement about the dataset.

        The judgement uses the central-window RMSE, since edge residuals are the
        method's own truncation error rather than a property of the data.
        Thresholds are calibrated on the bundled 325 to 1000 nm database anchored
        at 950 nm, where transparent materials land near 0.01 and strong absorbers
        near 0.1 to 0.2. They are not universal; a wider measured window should
        give tighter residuals across the board.
        """
        if not known_is_k:
            return ("The n -> k direction cannot separate a bad dataset from its own truncation "
                    "error. Rerun as k -> n before concluding anything about the data.")
        if not np.isfinite(result.rmse):
            return "Residual could not be evaluated."
        if result.anchor_lambda_nm is None:
            return ("Unanchored, so this residual is dominated by the spectral weight outside the "
                    "measured window and says little about the data. Enable the anchor to get a "
                    "meaningful consistency check.")

        central = result.rmse_central if np.isfinite(result.rmse_central) else result.rmse
        edge_dominated = np.isfinite(result.rmse_central) and result.rmse > 1.5 * result.rmse_central

        if central < 0.08:
            verdict = "Consistent with Kramers-Kronig at the level this finite window can resolve."
        elif central < 0.25:
            verdict = ("Moderate residual. Typical for a strong absorber whose features extend past "
                       "the measured window; not on its own evidence of a bad dataset.")
        else:
            verdict = ("Large residual across the whole window, not just the edges: the tabulated n "
                       "and k do not look Kramers-Kronig consistent even after anchoring. Check "
                       "whether they come from different sources or samples. Any R, T or Tf "
                       "computed from this material inherits the error.")

        if edge_dominated:
            verdict += (" The residual is concentrated at the window edges, which is where the "
                        "unmeasured spectrum contributes most, so the central value is the one to "
                        "judge by.")
        return verdict

    def _redraw(self):
        if self.result is None:
            return
        self.plot.plot(
            self.result,
            x_mode="energy" if self.radio_ev.isChecked() else "wavelength",
            log_k=self.log_k_check.isChecked(),
        )

    # -- output -------------------------------------------------------------

    def add_to_materials(self):
        """
        Register the computed n,k pair as a material so it can be used as a layer.

        The result keeps its own wavelength grid; MaterialDatabase interpolates
        per material. If that grid is narrower than the database's, the TMM would
        silently clamp to edge values outside it, so that case is flagged before
        the material is added rather than after a stack quietly goes wrong.
        """
        if self.result is None:
            return
        r = self.result

        name, ok = QInputDialog.getText(self, "Add material", "Material name:",
                                        text=getattr(self, "_suggested_name", "KK_material"))
        name = name.strip()
        if not ok or not name:
            return

        overwrite = False
        if name in self.db.names:
            reply = QMessageBox.question(
                self, "Material exists",
                f"{name!r} is already in the database. Replace it?\n\n"
                f"Any layer currently using it will pick up the new values on the next compute.")
            if reply != QMessageBox.StandardButton.Yes:
                return
            overwrite = True

        db_lo, db_hi = self.db.range_nm()
        lo, hi = float(r.lambda_nm.min()), float(r.lambda_nm.max())
        if lo > db_lo + 1e-9 or hi < db_hi - 1e-9:
            reply = QMessageBox.question(
                self, "Narrower than the database",
                f"This result covers {lo:.1f} to {hi:.1f} nm, while the database covers "
                f"{db_lo:.1f} to {db_hi:.1f} nm.\n\n"
                f"Outside its own range the material is clamped to its edge n and k values, "
                f"so a stack computed over the full database range would use flat, made-up "
                f"optical constants there. Keep the wavelength range on the Stack definition tab "
                f"inside {lo:.1f} to {hi:.1f} nm when using it.\n\nAdd it anyway?")
            if reply != QMessageBox.StandardButton.Yes:
                return

        try:
            self.db.add_material(name, r.lambda_nm, r.n, r.k, overwrite=overwrite)
        except Exception as e:
            QMessageBox.critical(self, "Could not add material", str(e))
            return

        if self.on_materials_changed is not None:
            self.on_materials_changed()
        self.update_materials(self.db)
        self.material_combo.setCurrentText(name)

        self.status_label.setText(
            f"Added {name!r} ({lo:.1f} to {hi:.1f} nm, {len(r.lambda_nm)} points). "
            f"It is now selectable as a layer on the Stack definition, Thickness Sweep and IQE tabs. "
            f"It lives in memory only: use 'Save materials database as...' to keep it."
        )

    def save_database(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save materials database", "nk_data.xlsx",
                                              "Excel files (*.xlsx);;All files (*)")
        if not path:
            return
        try:
            self.db.save_xlsx(path)
        except Exception as e:
            QMessageBox.critical(self, "Save failed", str(e))
            return
        QMessageBox.information(
            self, "Saved",
            f"Wrote {len(self.db.names)} materials to:\n{path}\n\n"
            f"Name it 'nk_data.xlsx' and put it next to the executable to have it "
            f"loaded automatically at startup.")

    def export(self):
        if self.result is None:
            return
        r = self.result
        columns = {
            "Refractive index n": r.n,
            "Extinction coefficient k": r.k,
            "Absorption coefficient [cm⁻¹]": r.alpha_per_cm,
        }
        if r.reference is not None:
            constant = "n" if r.direction == "k->n" else "k"
            columns[f"{constant} (tabulated, for comparison)"] = r.reference
            columns[f"{constant} residual (computed minus tabulated)"] = r.computed - r.reference
        dlg = ExportDataDialog(r.lambda_nm, columns, parent=self,
                               title="Export Kramers-Kronig result")
        dlg.exec()

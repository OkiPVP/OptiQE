"""
Bandgap alignment dialog: reconcile the absorber's tabulated n,k with the
measured EQE edge.

Eg,PV comes from the device (the dEQE/dE peak). Eg,Tauc comes from the optical
constants file (the Tauc extrapolation of the tabulated k). When they disagree,
every TMM quantity near the absorption edge is computed for a material with the
wrong gap, and Tf, the generation profile and the collection analysis all inherit
that error.

The remedy offered here is a rigid shift of the absorber's wavelength axis, the
same convention the bundled database already uses for its "...shift" entries. The
shift is solved numerically rather than taken from hc/Eg differences, because a
rigid shift in lambda also rescales alpha = 4*pi*k/lambda and reweights the
(alpha*E)^p axis, so the analytic estimate misses by tens of meV.

This is an assumption the user has to own: it asserts the absorber is the same
material with a displaced gap. That is reasonable for a composition tweak and
wrong for a genuinely different absorber, which is why nothing happens without an
explicit confirmation here.
"""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QFormLayout, QGroupBox, QLabel,
    QPushButton, QComboBox, QDoubleSpinBox, QCheckBox, QLineEdit,
    QMessageBox, QScrollArea, QWidget, QFileDialog,
)

from tmm.bandgap import (
    HC_EV_NM, eg_pv_from_eqe, solve_shift_for_gap, solve_shift_on_model, tauc_bandgap,
    wavelength_shift_for_gap,
)

from .notation import InfoDot, set_tip
from .plot_canvas import BandgapPlot
from .scroll_guard import harden_focus


#: How this dialog names what it registers: the original, then the shift in
#: whole nanometers, p for plus and m for minus. Read back by base_material.
_SHIFTED = __import__("re").compile(r"^(?P<base>.+)_shift[pm]\d+nm$")


def base_material(db, name: str) -> str:
    """The material a shifted copy was made from, or the name itself.

    Only when the original is still in the database: a copy restored from a
    project without its original is aligned as it is, since there is nothing
    else to start from.
    """
    match = _SHIFTED.match(name or "")
    if match and match.group("base") in getattr(db, "names", ()):
        return match.group("base")
    return name


class BandgapAlignDialog(QDialog):
    def __init__(self, db, material: str, results, active_layer: int,
                 on_apply=None, parent=None, edge_fn=None):
        """
        db:           MaterialDatabase holding the absorber
        material:     name of the absorber currently in the stack
        results:      DeviceResult list from the IQE tab, carrying Eg,PV each
        on_apply:     callback(new_material_name) once the shifted pair is registered
        edge_fn:      edge_fn(lam, n, k, results) -> E_g,PV of the modeled absorber
                      absorptance with these n,k put in the absorber, on each result's
                      own fitted stack (averaged). When given, the shift is solved on
                      it directly, so one alignment lands on the target.
        """
        super().__init__(parent)
        self.setWindowTitle("Align absorber n,k to the measured bandgap")
        self.setWindowFlags(self.windowFlags() | Qt.WindowType.WindowMaximizeButtonHint)
        screen_w = getattr(parent, "screen_w", 1280)
        screen_h = getattr(parent, "screen_h", 900)
        self.resize(max(int(screen_w * 0.75), 860), max(int(screen_h * 0.8), 680))

        self.db = db
        # Every alignment starts from the original material. The absorber in the
        # stack may already be a shifted copy, and shifting that again filed a
        # shift on top of a shift under a name like X_shiftp44nm_shiftp3nm, one
        # more entry in the list each time. The arithmetic came out the same, but
        # the list filled with generations of one material and the name no longer
        # said what the data was. Now the copy is recognized, the original is
        # aligned, and the result replaces the copy.
        base = base_material(db, material)
        self.replaces = material if base != material else None
        self.material = base
        self.results = [r for r in results if np.isfinite(r.eg_pv_ev)]
        self.active_layer = active_layer
        self.on_apply = on_apply
        self.edge_fn = edge_fn
        self.applied = None
        self.solution = None

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        outer.addWidget(scroll)
        content = QWidget()
        scroll.setWidget(content)
        layout = QVBoxLayout(content)

        # --- target --------------------------------------------------------
        target_box = QGroupBox("Target: the photovoltaic bandgap from the EQE edge")
        target_form = QFormLayout(target_box)

        self.device_combo = QComboBox()
        self.device_combo.addItem("Mean of all devices", None)
        for i, r in enumerate(self.results):
            self.device_combo.addItem(f"{r.label}   Eg,PV = {r.eg_pv_ev:.4f} eV", i)
        self.device_combo.currentIndexChanged.connect(self._refresh)
        target_form.addRow("Take Eg,PV from:", self.device_combo)

        self.target_spin = QDoubleSpinBox()
        self.target_spin.setDecimals(4)
        self.target_spin.setRange(0.1, 6.0)
        self.target_spin.setSingleStep(0.01)
        self.target_spin.valueChanged.connect(self._refresh)
        target_form.addRow("Target Eg (eV):", self.target_spin)
        layout.addWidget(target_box)

        # --- tauc settings --------------------------------------------------
        tauc_box = QGroupBox("Tauc extraction from the tabulated k")
        tauc_form = QFormLayout(tauc_box)
        self.exponent_combo = QComboBox()
        self.exponent_combo.addItem("Direct allowed:  (αE)²", 2.0)
        self.exponent_combo.addItem("Indirect allowed:  √(αE)", 0.5)
        self.exponent_combo.currentIndexChanged.connect(self._refresh)
        tauc_form.addRow("Transition:", self.exponent_combo)

        # These three are the parameters tauc_bandgap actually takes. The dialog
        # used to offer a pair of "fractions of max(alpha)" and pass them as an
        # `alpha_window` keyword, which the function stopped accepting when its
        # window search was rewritten. Nothing caught it because no test opened
        # this dialog, and a TypeError raised inside a Qt slot kills the process
        # outright rather than reporting itself.
        self.onset_spin = QDoubleSpinBox()
        self.onset_spin.setDecimals(0)
        self.onset_spin.setRange(1.0, 1.0e6)
        self.onset_spin.setSingleStep(1000.0)
        self.onset_spin.setValue(1.0e4)
        set_tip(self.onset_spin,
                "Where the Tauc-linear region is declared to begin, as an absolute "
                "absorption coefficient. The default 1e4 /cm is the E04 threshold. "
                "An absolute level rather than a fraction of the dataset's own peak, "
                "because a dataset with a sub-gap floor never gets low enough for a "
                "fraction to mean anything and the fit then lands inside the floor.")
        tauc_form.addRow("Onset at α (1/cm):", self.onset_spin)

        self.start_span_spin = QDoubleSpinBox()
        self.start_span_spin.setDecimals(3)
        self.start_span_spin.setRange(0.01, 2.0)
        self.start_span_spin.setSingleStep(0.01)
        self.start_span_spin.setValue(0.05)
        set_tip(self.start_span_spin,
                "How far above the onset the fitted window may begin. This is what makes "
                "it the first linear range near the onset rather than the straightest "
                "stretch anywhere.")
        tauc_form.addRow("Window may start within (eV):", self.start_span_spin)

        self.max_span_spin = QDoubleSpinBox()
        self.max_span_spin.setDecimals(3)
        self.max_span_spin.setRange(0.05, 3.0)
        self.max_span_spin.setSingleStep(0.05)
        self.max_span_spin.setValue(0.35)
        set_tip(self.max_span_spin,
                "Longest window allowed. A real absorber's Tauc curve is straighter well "
                "above its gap than at the band edge, so an unconstrained search walks "
                "off into the UV and returns nonsense.")
        tauc_form.addRow("Longest window (eV):", self.max_span_spin)

        for spin in (self.onset_spin, self.start_span_spin, self.max_span_spin):
            spin.valueChanged.connect(self._refresh)
            spin.setFixedWidth(130)

        tauc_form.addRow("", InfoDot(
            "The linear range is found by a search. Every contiguous window of at "
            "least five points that begins near the absorption onset is fitted, and "
            "among those whose R² is within 0.001 of the best, the longest wins. "
            "Eg is the x-intercept of that line, not the point where the data leaves "
            "the axis. R² rather than the residual scatter because (αE)² "
            "crosses several decades over an edge, so a scatter criterion prefers a flat "
            "piece of sub-gap tail; the longest window inside a tolerance rather than "
            "the best R² outright because on this grid any five points score "
            "1.0000. These three bounds are what keep the search on the band edge."))
        layout.addWidget(tauc_box)

        # --- result ---------------------------------------------------------
        self.summary = QLabel("")
        self.summary.setWordWrap(True)
        self.summary.setTextFormat(Qt.TextFormat.RichText)
        layout.addWidget(self.summary)

        apply_box = QGroupBox("Apply")
        apply_form = QFormLayout(apply_box)
        self.name_edit = QLineEdit()
        apply_form.addRow("New material name:", self.name_edit)
        self.apply_to_stack = QCheckBox("Point the active layer at it and recompute")
        self.apply_to_stack.setChecked(True)
        apply_form.addRow(self.apply_to_stack)
        # The reflectance fit trades the absorber thickness against its n: on the
        # worked example a 1 nm shift of n,k moves the fitted thickness by about
        # 2 nm, and that moves the modeled edge again. Done by the caller.
        self.repeat_check = QCheckBox(
            "Refit the thicknesses and repeat until the edges agree (up to 5 rounds)")
        self.repeat_check.setChecked(edge_fn is not None)
        self.repeat_check.setEnabled(edge_fn is not None)
        self.apply_to_stack.toggled.connect(
            lambda on: self.repeat_check.setEnabled(on and edge_fn is not None))
        apply_form.addRow(self.repeat_check)
        self.save_check = QCheckBox("Also write the whole database to an .xlsx afterwards")
        apply_form.addRow(self.save_check)
        layout.addWidget(apply_box)

        btn_row = QHBoxLayout()
        self.ok_btn = QPushButton("Update n,k to match the bandgap")
        self.ok_btn.clicked.connect(self._apply)
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        btn_row.addWidget(self.ok_btn)
        btn_row.addWidget(cancel)
        btn_row.addStretch(1)
        layout.addLayout(btn_row)

        self.plot = BandgapPlot()
        self.plot.setMinimumHeight(360)
        layout.addWidget(self.plot, stretch=1)

        if self.results:
            self.target_spin.setValue(float(np.mean([r.eg_pv_ev for r in self.results])))
        self._refresh()
        harden_focus(self)

    # -- computation --------------------------------------------------------

    def _tauc_kwargs(self) -> dict:
        """The window bounds, in the form tauc_bandgap and the solver take."""
        return {
            "onset_alpha_cm1": self.onset_spin.value(),
            "start_span_ev": self.start_span_spin.value(),
            "max_span_ev": self.max_span_spin.value(),
        }

    def _refresh(self):
        idx = self.device_combo.currentData()
        if idx is not None and idx < len(self.results):
            self.target_spin.blockSignals(True)
            self.target_spin.setValue(self.results[idx].eg_pv_ev)
            self.target_spin.blockSignals(False)
        elif self.results and self.sender() is self.device_combo:
            self.target_spin.blockSignals(True)
            self.target_spin.setValue(float(np.mean([r.eg_pv_ev for r in self.results])))
            self.target_spin.blockSignals(False)

        target = self.target_spin.value()
        exponent = self.exponent_combo.currentData()
        tauc_kwargs = self._tauc_kwargs()

        # Only where the dataset has numbers. The workbook grid runs 210 to
        # 2500 nm and nk() holds a column's edge value beyond its data, so the
        # fit could land in a tail nobody measured, and the shifted copy was
        # registered with that tail as data (until 5.4.9).
        grid = np.asarray(self.db.wavelength, dtype=float)
        lo, hi = self.db.coverage_nm(self.material)
        lam = grid[(grid >= lo) & (grid <= hi)] if np.isfinite(lo) else grid
        nk = self.db.nk(self.material, lam)
        n, k = np.real(nk), np.imag(nk)

        tauc = tauc_bandgap(lam, k, exponent=exponent, **tauc_kwargs)
        if not np.isfinite(tauc.eg_ev):
            # Both no-edge refusals are made against the onset set above, which
            # is the one way to fit such data on purpose.
            hint = ("<br><br>This is judged against the onset set above. If you know "
                    "the edge is there, lower it for a weak absorber, or raise it past "
                    "a sub-gap floor or the absorption at the red end."
                    if "onset" in tauc.message else "")
            self.summary.setText(f"<b>Could not extract a Tauc gap from {self.material}:</b> "
                                 f"{tauc.message}{hint}")
            self.ok_btn.setEnabled(False)
            self.plot.plot(tauc, None, None, self.material)
            return

        # Like for like (5.4.15). The measured E_g,PV comes from the EQE edge; a
        # Tauc gap of the same material is a different quantity, about 20 meV
        # higher for MAPbI3, so matching the one to the other shifted even
        # exact optical constants: the worked example, whose EQE is generated
        # from this stack's own MAPbI3 (Haddad 2020), was told to move it by
        # 9 nm. The same estimator applied to the modeled absorptance of the
        # absorber gives the edge these n,k put where the EQE is measured, and
        # a rigid shift moves that edge with the data. The distance between
        # the two edges is carried onto the Tauc gap the solver works with.
        model_pv = self._model_pv(idx)
        if np.isfinite(model_pv):
            dlam = HC_EV_NM / target - HC_EV_NM / model_pv
            tauc_target = HC_EV_NM / (HC_EV_NM / tauc.eg_ev + dlam)
        else:
            tauc_target = target
        delta, achieved, msg = solve_shift_for_gap(
            lam, k, tauc_target, exponent=exponent, **tauc_kwargs)
        estimate = wavelength_shift_for_gap(tauc.eg_ev, tauc_target)
        # The shift that actually lands the modeled edge on the EQE's, solved on
        # that edge with the optics re-run (2026-10-22). The Tauc route above
        # assumes the modeled edge moves nanometer for nanometer with the data,
        # and in a thin film it moves less, so one press used to leave a residual
        # and the next press, starting again from the original, undid part of
        # the last one.
        self.model_solution = None
        if self.edge_fn is not None and np.isfinite(model_pv):
            chosen = ([self.results[idx]] if idx is not None and idx < len(self.results)
                      else list(self.results))
            d_model, pv_model, msg_model = solve_shift_on_model(
                lambda d: self.edge_fn(lam + d, n, k, chosen), target,
                guess_nm=delta if np.isfinite(delta) else 0.0)
            if np.isfinite(d_model):
                self.model_solution = (d_model, pv_model)
                delta = d_model
                msg = msg_model
                achieved = tauc_bandgap(lam + delta, k, exponent=exponent,
                                        **tauc_kwargs).eg_ev
            elif msg_model:
                msg = (msg + " " if msg else "") + msg_model
        self.solution = (lam, n, k, delta, achieved, tauc)

        mismatch_mev = (tauc_target - tauc.eg_ev) * 1000
        tauc_shifted = tauc_bandgap(lam + delta, k, exponent=exponent, **tauc_kwargs)

        parts = [
            f"<b>E<sub>g,PV</sub> (measured EQE edge)</b> = {target:.4f} eV  ({HC_EV_NM/target:.1f} nm)<br>",
            f"<b>E<sub>g,Tauc</sub> ({self.material})</b> = {tauc.eg_ev:.4f} eV  ({HC_EV_NM/tauc.eg_ev:.1f} nm), "
            f"R&sup2; = {tauc.r2:.4f}, fitted over "
            f"{tauc.fit_window_ev[0]:.3f} to {tauc.fit_window_ev[1]:.3f} eV "
            f"({tauc.n_points} points)<br>"
            if tauc.fit_window_ev else
            f"<b>E<sub>g,Tauc</sub> ({self.material})</b> = {tauc.eg_ev:.4f} eV, "
            f"R&sup2; = {tauc.r2:.4f}<br>",
            (f"<b>E<sub>g,PV</sub> of the modeled absorber absorptance</b> with these n,k = "
             f"{model_pv:.4f} eV  ({HC_EV_NM/model_pv:.1f} nm): the same estimator as for the "
             f"EQE, so the two edges are compared like for like<br>"
             if np.isfinite(model_pv) else
             "<i>No modeled absorptance of the absorber for this selection, so the Tauc gap "
             "is matched to the EQE gap directly; these are different definitions and can "
             "differ by tens of meV for correct optical constants.</i><br>"),
            f"<b>Mismatch</b> = {mismatch_mev:+.1f} meV<br><br>",
        ]
        # A Tauc extrapolation fails quietly, so anything the extraction is
        # unsure about is stated here rather than left for the plot to imply.
        if tauc.warning:
            parts.append(f"<b>Warning:</b> {tauc.warning}. Read the Tauc plot before "
                         f"trusting this gap.<br><br>")
        if abs(mismatch_mev) < 5:
            parts.append("These already agree to within 5 meV. Shifting would be noise.<br>")
        parts.append(
            f"<b>Required shift</b> = {delta:+.2f} nm "
            f"(the hc/Eg estimate alone would say {estimate:+.2f} nm, off by "
            f"{abs(delta-estimate):.2f} nm)<br>"
            f"After shifting, E<sub>g,Tauc</sub> = {tauc_shifted.eg_ev:.4f} eV "
            f"(residual {1000*abs(tauc_shifted.eg_ev-tauc_target):.2f} meV)")
        if self.model_solution is not None:
            parts.append(
                f"<br><b>Shift solved on the modeled edge</b>: with it, E<sub>g,PV</sub> of the "
                f"modeled absorber absorptance is {self.model_solution[1]:.4f} eV "
                f"(residual {1000*abs(self.model_solution[1]-target):.2f} meV), on the "
                f"thicknesses of the last analysis. Refitting the thicknesses afterwards "
                f"can still move it a little.")
        if msg:
            parts.append(f"<br><i>{msg}</i>")

        lo_new, hi_new = lam.min() + delta, lam.max() + delta
        db_lo, db_hi = self.db.range_nm()
        if lo_new > db_lo or hi_new < db_hi:
            parts.append(
                f"<br><br>The shifted data spans {lo_new:.1f} to {hi_new:.1f} nm while the "
                f"database spans {db_lo:.1f} to {db_hi:.1f} nm. Outside its own range the "
                f"material is clamped to its edge n and k, so keep the computation range "
                f"inside the overlap.")

        self.summary.setText("".join(parts))
        # bool(), not the numpy bool: PySide6 rejects numpy.bool_, and an exception
        # raised inside a Qt signal handler aborts the process without a traceback
        self.ok_btn.setEnabled(bool(np.isfinite(delta)))
        # only the sign is spelled out: a hyphen in the material name turned into
        # "m" made the copy unrecognisable as a copy, so shifts stacked (2026-10-22)
        self.name_edit.setText(f"{self.material}_shift"
                               + f"{delta:+.0f}nm".replace("+", "p").replace("-", "m"))

        self.plot.plot(tauc, tauc_shifted, self.results, self.material,
                       target_ev=target, delta_nm=delta, tauc_target_ev=tauc_target)

    def _model_pv(self, idx) -> float:
        """E_g,PV of the modeled absorber absorptance: the selected device's, or
        the mean over all of them when no single one is chosen."""
        chosen = ([self.results[idx]] if idx is not None and idx < len(self.results)
                  else list(self.results))
        vals = []
        for r in chosen:
            a = getattr(r, "A_active", None)
            if a is None:
                continue
            try:
                vals.append(eg_pv_from_eqe(r.wavelength_nm, a).eg_ev)
            except Exception:
                continue
        vals = [v for v in vals if np.isfinite(v)]
        return float(np.mean(vals)) if vals else float("nan")

    # -- apply --------------------------------------------------------------

    def repeats(self) -> bool:
        """Whether the caller should refit and align again after this apply."""
        return self.apply_to_stack.isChecked() and self.repeat_check.isChecked()

    def _apply(self):
        if self.solution is None:
            return
        lam, n, k, delta, achieved, _ = self.solution
        name = self.name_edit.text().strip()
        if not name:
            QMessageBox.warning(self, "Name required", "Give the shifted material a name.")
            return

        overwrite = name in self.db.names
        # A shifted copy of this same material is ours to replace, and asking
        # every time is asking something the user already answered. Anything
        # else by that name, a workbook material above all, still asks.
        ours = base_material(self.db, name) == self.material and name != self.material
        if overwrite and not ours:
            reply = QMessageBox.question(
                self, "Material exists",
                f"{name!r} already exists in the database. Replace it?")
            if reply != QMessageBox.StandardButton.Yes:
                return

        try:
            self.db.add_material(name, lam + delta, n, k, overwrite=overwrite)
        except Exception as e:
            QMessageBox.critical(self, "Could not register the material", str(e))
            return

        if self.save_check.isChecked():
            path, _ = QFileDialog.getSaveFileName(self, "Save materials database",
                                                  "nk_data.xlsx", "Excel files (*.xlsx)")
            if path:
                try:
                    self.db.save_xlsx(path)
                except Exception as e:
                    QMessageBox.critical(self, "Save failed", str(e))

        if self.on_apply is not None:
            replaced = self.replaces if self.replaces not in (None, name) else None
            self.on_apply(name, self.apply_to_stack.isChecked(), replaced)

        self.applied = (name, delta)
        if self.repeats():
            self.accept()   # the caller refits and reports
            return
        QMessageBox.information(
            self, "Applied",
            f"Registered {name!r}: {self.material} shifted by {delta:+.2f} nm, "
            f"Eg,Tauc now {achieved:.4f} eV.\n\n"
            f"The thicknesses were fitted against the old optical constants, so refit them "
            f"before reading anything into the new results.")
        self.accept()

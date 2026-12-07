"""
Try other materials for one layer, from the IQE tab.

Pick a layer, the thickness range to fit it in and the n,k sets to try; each is
put in the layer, its thickness fitted to every loaded device's reflectance or
transmittance as the IQE tab fits it, and the sets are ranked by how well the
modeled spectrum then matches the measured one. "Use this material" writes the
winner, with its fitted thickness, into the Stack tab.

Asked for on 2026-10-07: the only way to try another ITO was to go to the Stack
tab, change it, come back and rerun, once per candidate. The computation is
tmm.material_screen; this is the window around it.
"""

from __future__ import annotations

import re

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QCheckBox, QComboBox, QDialog, QDoubleSpinBox,
    QFormLayout, QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem,
    QMessageBox, QProgressBar, QPushButton, QTableWidget, QTableWidgetItem,
    QVBoxLayout,
)

from tmm.material_screen import screen_layer_materials

from . import i18n
from .clipboard import copy_button, rows_text
from .notation import SymbolLabel
from .theme import style_result_table

COLUMNS = ["Rank", "Material", "d (nm)", "Other fitted layers", "R RMSE (pp)",
           "T RMSE (pp)", "A RMSE (pp)", "Note"]


def base_name(material: str) -> str:
    """The material a name is of, before its qualifiers: "ITO (Minenkov 2024)"
    and "ITO [NanoCS, 10 Ω/sq] (Palm 2022)" are both ITO.

    (2026-11-28) Only the trailing " [qualifier]" and " (Author Year)" groups are
    taken off. Cutting at the first bracket made every formula with a
    parenthesis, "Cs₀.₀₅(MA₀.₁₇FA₀.₈₃)₀.₉₅Pb(Br₀.₁₇I₀.₈₃)₃ [1.63] (Tejada 2022)",
    the material "Cs₀.₀₅"."""
    name = material.strip()
    while True:
        cut = re.sub(r"\s+(\([^()]*\)|\[[^\[\]]*\])$", "", name)
        if cut == name:
            return name
        name = cut


class MaterialScreenDialog(QDialog):
    def __init__(self, devices, *, db, layers, thicknesses, active_layer, ticked,
                 bounds_for, fit_kwargs, apply_fn, parent=None):
        """
        devices      the IQE tab's devices (label, wl, r_meas, t_meas)
        ticked       {layer index: (min, max)} of the layers ticked for fitting
        bounds_for   layer index -> (min, max) the IQE tab would use for it
        fit_kwargs   everything else screen_layer_materials takes, as the IQE
                     tab's fit uses it (lam, targets, roughness, weights, ...)
        apply_fn     apply_fn(layer index, material, thickness nm), which writes
                     the choice into the Stack tab
        """
        super().__init__(parent)
        self.setWindowTitle("Try other materials")
        self.setWindowFlags(self.windowFlags() | Qt.WindowType.WindowMaximizeButtonHint)
        self.resize(980, 760)
        self.devices, self.db, self.layers = devices, db, list(layers)
        self.thicknesses, self.active = list(thicknesses), active_layer
        self.ticked, self.bounds_for = dict(ticked), bounds_for
        self.fit_kwargs, self.apply_fn = fit_kwargs, apply_fn
        self.rows, self._stop = [], False

        layout = QVBoxLayout(self)
        intro = SymbolLabel(
            f"Each n,k set ticked below is put in the chosen layer and its thickness "
            f"fitted to the {fit_kwargs.get('fit_target', 'R')} of all "
            f"{len(devices)} loaded device(s), with the IQE tab's settings. The sets "
            f"are ranked by the RMSE between modeled and measured spectra, averaged "
            f"over the devices. Two sets within a few tenths of a point are not told "
            f"apart by the measurement, and a set that wins at the edge of its "
            f"thickness range may only be winning because the range stops there.")
        intro.setWordWrap(True)
        layout.addWidget(intro)

        form = QFormLayout()
        self.layer_combo = QComboBox()
        for i, name in enumerate(self.layers):
            if 0 < i < len(self.layers) - 1:
                tag = " (absorber)" if i == active_layer else ""
                self.layer_combo.addItem(f"[{i}] {name}{tag}", i)
        form.addRow("Layer:", self.layer_combo)
        range_row = QHBoxLayout()
        self.min_spin, self.max_spin = QDoubleSpinBox(), QDoubleSpinBox()
        for spin in (self.min_spin, self.max_spin):
            spin.setRange(0.0, 100000.0)
            spin.setDecimals(0)
            spin.setSuffix(" nm")
            range_row.addWidget(spin)
        range_row.insertWidget(1, QLabel("to"))
        range_row.addStretch(1)
        form.addRow("Thickness range:", range_row)
        layout.addLayout(form)

        self.refit_check = QCheckBox("")
        self.refit_check.setChecked(True)
        layout.addWidget(self.refit_check)
        self.global_check = QCheckBox("Search every fitted layer's whole range")
        self.global_check.setToolTip(
            "Off, each fit starts from the Stack tab's thicknesses, as the IQE tab's "
            "fit does. On, it searches every fitted layer's whole range first, which "
            "can move a refitted absorber to another fringe order for every candidate.")
        layout.addWidget(self.global_check)

        filter_row = QHBoxLayout()
        self.filter_edit = QLineEdit()
        self.filter_edit.setPlaceholderText("Filter the list, for example ITO or Palm")
        self.filter_edit.textChanged.connect(self._filter)
        filter_row.addWidget(self.filter_edit, 1)
        for text, slot in (("Same material", self._tick_same),
                           ("Tick shown", self._tick_shown),
                           ("Untick all", self._untick_all)):
            btn = QPushButton(text)
            btn.clicked.connect(slot)
            filter_row.addWidget(btn)
        layout.addLayout(filter_row)
        self.material_list = QListWidget()
        self.material_list.setMinimumHeight(170)
        for name in db.names:
            item = QListWidgetItem(name)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Unchecked)
            self.material_list.addItem(item)
        self.material_list.itemChanged.connect(self._sync_run_button)
        layout.addWidget(self.material_list, 1)

        run_row = QHBoxLayout()
        self.run_btn = QPushButton("Run")
        self.run_btn.clicked.connect(self.run)
        self.stop_btn = QPushButton("Stop")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self._request_stop)
        self.use_btn = QPushButton("Use this material")
        self.use_btn.setEnabled(False)
        self.use_btn.clicked.connect(self.use_selected)
        self.copy_btn = copy_button(self._table_text, "Copy the ranking, tab separated.")
        self.copy_btn.setEnabled(False)
        for w in (self.run_btn, self.stop_btn, self.use_btn, self.copy_btn):
            run_row.addWidget(w)
        run_row.addStretch(1)
        layout.addLayout(run_row)
        self.progress = QProgressBar()
        layout.addWidget(self.progress)
        self.summary = SymbolLabel("")
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)

        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.itemSelectionChanged.connect(
            lambda: self.use_btn.setEnabled(self._selected_row() is not None))
        style_result_table(self.table)
        layout.addWidget(self.table, 2)

        self.layer_combo.currentIndexChanged.connect(self._on_layer_changed)
        # the absorber-free layer most people come here for is the electrode
        # in front of it, so start on the first layer that is not the absorber
        start = next((k for k in range(self.layer_combo.count())
                      if self.layer_combo.itemData(k) != active_layer), 0)
        self.layer_combo.setCurrentIndex(start)
        self._on_layer_changed()
        i18n.retranslate(self)

    # -- choosing -------------------------------------------------------------

    def layer_index(self) -> int:
        return int(self.layer_combo.currentData())

    def _others(self) -> dict:
        """The other layers refitted with it: those ticked on the IQE tab."""
        if not self.refit_check.isChecked():
            return {}
        return {i: b for i, b in self.ticked.items() if i != self.layer_index()}

    def _on_layer_changed(self, *_):
        idx = self.layer_index()
        lo, hi = self.bounds_for(idx)
        self.min_spin.setValue(round(lo))
        self.max_spin.setValue(round(hi))
        others = [f"[{i}] {self.layers[i]}" for i in sorted(self.ticked) if i != idx]
        self.refit_check.setText(
            "Refit the layers ticked on the IQE tab with it: " + ", ".join(others)
            if others else "No other layer is ticked for fitting on the IQE tab")
        self.refit_check.setEnabled(bool(others))
        self._tick_same()

    def _filter(self, text: str):
        # (2026-11-26) The dropdowns' rule (match_material), so "ITO" no longer
        # lists MAPbI3 on glass/ITO; an author name typed here still finds its
        # datasets when no material begins with it ("Palm").
        from tmm.sources import match_author, match_material

        names = [self.material_list.item(k).text()
                 for k in range(self.material_list.count())]
        keep = set(match_material(text, names))
        if text.strip() and not keep:
            keep = set(match_author(text, names))
        for k in range(self.material_list.count()):
            item = self.material_list.item(k)
            item.setHidden(bool(text.strip()) and item.text() not in keep)

    def _set_checked(self, predicate):
        self.material_list.blockSignals(True)
        for k in range(self.material_list.count()):
            item = self.material_list.item(k)
            item.setCheckState(Qt.CheckState.Checked if predicate(item)
                               else Qt.CheckState.Unchecked)
        self.material_list.blockSignals(False)
        self._sync_run_button()

    def _tick_same(self):
        """Every set of the layer's own material, the one under it included.

        (2026-11-28) The stack may hold a short alias ("ITOM", "FAPI_K", "AgC"),
        which is no material's base name, so the button ticked nothing: the
        name is resolved to its library column first."""
        name = self.layers[self.layer_index()]
        resolve = getattr(self.db, "resolve", None)
        if resolve is not None:
            try:
                name = resolve(name)
            except Exception:
                pass
        base = base_name(name).lower()
        self._set_checked(lambda item: base_name(item.text()).lower() == base)

    def _tick_shown(self):
        self._set_checked(lambda item: not item.isHidden()
                          or item.checkState() == Qt.CheckState.Checked)

    def _untick_all(self):
        self._set_checked(lambda item: False)

    def candidates(self) -> list[str]:
        return [self.material_list.item(k).text() for k in range(self.material_list.count())
                if self.material_list.item(k).checkState() == Qt.CheckState.Checked]

    def _sync_run_button(self, *_):
        n = len(self.candidates())
        self.run_btn.setText(f"Run ({n} sets)" if n else "Run")
        self.run_btn.setEnabled(n > 0)

    # -- running --------------------------------------------------------------

    def _request_stop(self):
        self._stop = True

    def run(self):
        candidates = self.candidates()
        lo, hi = self.min_spin.value(), self.max_spin.value()
        if not candidates or not hi > lo:
            QMessageBox.warning(self, i18n.tr("Nothing to run"),
                                i18n.tr("Tick at least one material and give a "
                                        "thickness range whose upper end is above "
                                        "its lower end."))
            return
        self._stop = False
        self.run_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.progress.setMaximum(len(candidates))
        self.progress.setValue(0)

        def on_progress(done, total):
            self.progress.setValue(done)
            QApplication.processEvents()

        try:
            self.rows = screen_layer_materials(
                self.devices, db=self.db, layers=self.layers, layer_index=self.layer_index(),
                candidates=candidates, bounds=(lo, hi), base_thicknesses=self.thicknesses,
                other_fit=list(self._others().items()),
                global_search=self.global_check.isChecked(),
                progress=on_progress, should_stop=lambda: self._stop, **self.fit_kwargs)
        except Exception as exc:
            QMessageBox.critical(self, i18n.tr("Screen failed"), str(exc))
            self.rows = []
        finally:
            self.run_btn.setEnabled(True)
            self.stop_btn.setEnabled(False)
        self._fill_table()

    def _fill_table(self):
        self.table.setRowCount(0)
        for rank, row in enumerate(self.rows, 1):
            others = ", ".join(f"[{i}] {v:.0f}" for i, v in sorted(row.others_nm.items()))
            note = row.error or ("stopped at the edge of the range for a device"
                                 if row.at_bound else "")
            cells = [str(rank) if not row.error else "-", row.material,
                     f"{row.thickness_nm:.0f}" if np.isfinite(row.thickness_nm) else "-",
                     others or "-",
                     f"{row.rmse_r:.2f}" if np.isfinite(row.rmse_r) else "-",
                     f"{row.rmse_t:.2f}" if np.isfinite(row.rmse_t) else "-",
                     f"{row.rmse_a:.2f}" if np.isfinite(getattr(row, "rmse_a", np.nan)) else "-",
                     note]
            r = self.table.rowCount()
            self.table.insertRow(r)
            for c, text in enumerate(cells):
                self.table.setItem(r, c, QTableWidgetItem(text))
        self.table.resizeColumnsToContents()
        ok = [r for r in self.rows if not r.error]
        self.copy_btn.setEnabled(bool(self.rows))
        if ok:
            best = ok[0]
            current = self.layers[self.layer_index()]
            mine = next((r for r in ok if r.material == current), None)
            line = (f"Best: {best.material}, {best.thickness_nm:.0f} nm, "
                    f"{best.score:.2f} pp.")
            if mine is not None and mine is not best:
                line += (f" The layer's present material, {current}, scores "
                         f"{mine.score:.2f} pp at {mine.thickness_nm:.0f} nm.")
            if best.at_bound:
                line += " The best stopped at the edge of its range: widen it and run again."
            self.summary.setText(line)
            self.table.selectRow(0)
        else:
            self.summary.setText("No material could be fitted; the notes say why.")

    def _selected_row(self):
        rows = self.table.selectionModel().selectedRows() if self.table.selectionModel() else []
        if not rows or not self.rows:
            return None
        row = self.rows[rows[0].row()]
        return None if row.error else row

    def use_selected(self):
        row = self._selected_row()
        if row is None:
            return
        self.apply_fn(self.layer_index(), row.material, row.thickness_nm)
        self.layers[self.layer_index()] = row.material
        self.summary.setText(
            f"[{self.layer_index()}] is now {row.material} at "
            f"{row.thickness_nm:.0f} nm in the Stack tab. Run the analysis again to "
            f"recompute the IQE with it.")

    def _table_text(self) -> str:
        body = [[self.table.item(r, c).text() if self.table.item(r, c) else ""
                 for c in range(self.table.columnCount())]
                for r in range(self.table.rowCount())]
        return rows_text(COLUMNS, body)

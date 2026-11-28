"""
Thickness sweep: the absorber's maximum photocurrent as a function of one or
two layer thicknesses.

The quantity swept is J_SC,max, the current the active layer would deliver if
every absorbed photon were collected. It is an optical ceiling and carries no
transport in it, which is why it is not called J_SC.

Either box can be switched off. With both on the result is a surface over two
thicknesses, drawn as a heatmap or in 3D; with one on it is a curve of
J_SC,max against that layer's thickness, which is the question actually asked
most of the time and used to require sweeping a second layer over a range of
one just to get at it.

The stack is inherited from the Stack definition tab and resynced whenever this
tab is shown, so there is nothing to load by hand.
"""

from __future__ import annotations

import numpy as np
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QFormLayout, QGroupBox, QLabel,
    QComboBox, QDoubleSpinBox, QPushButton, QProgressBar, QRadioButton,
    QButtonGroup, QMessageBox, QFileDialog, QApplication, QScrollArea,
    QCheckBox,
)

from tmm.photocurrent import flux_on_grid
from tmm.sweep import jsc_sweep
from .plot_canvas import SweepPlot
from .clipboard import copy_button, rows_text
from .i18n import skip
from .notation import CSV_ENCODING, SymbolLabel
from .theme import size_to_value


class _TrimmedSpinBox(QDoubleSpinBox):
    """
    Spin box that shows three decimals only when it is using them.

    A step of 5 nm reads "5" and a step of 0.125 nm reads "0.125". Qt formats a
    QDoubleSpinBox to its decimals() and pads with zeros, which is how the sweep
    came to offer "5.400".
    """

    def textFromValue(self, value: float) -> str:
        text = f"{value:.{self.decimals()}f}".rstrip("0").rstrip(".")
        return text or "0"


class LayerRangeBox(QGroupBox):
    """One layer and the range to sweep it over.

    Checkable, and that is the whole of the one-dimensional sweep: an unchecked
    box is a layer held at the thickness the stack gives it.
    """

    #: Points across the default range. Twenty-five is fine enough to place an
    #: interference maximum and coarse enough that a two-layer sweep of 625
    #: points still finishes while the user waits.
    POINTS = 25

    def __init__(self, title: str, parent=None):
        super().__init__(title, parent)
        self.setCheckable(True)
        self.setChecked(True)
        form = QFormLayout(self)
        # "[3] MAPbI3": a layer index and a material name.
        self.combo = skip(QComboBox())
        # Capped at the width of a thickness. A form layout hands the field
        # the whole row otherwise, which on a maximized window was 690 px for
        # a number never longer than "100000.000".
        # Whole nanometers, like the stack table since 4.71. Two decimals on a
        # thickness are finer than any film is made and finer than any of these
        # fields can be read at, and they cost the width that made 195.00 show
        # as 195.0.
        self.min_spin = size_to_value(QDoubleSpinBox(), "100000")
        self.min_spin.setDecimals(0)
        self.min_spin.setRange(0, 1_000_000)
        self.max_spin = size_to_value(QDoubleSpinBox(), "100000")
        self.max_spin.setDecimals(0)
        self.max_spin.setRange(0, 1_000_000)
        # The exception, and the reason it is one: a 3 nm monolayer is swept in
        # fractions of a nanometer or not at all. The step keeps its decimals
        # and drops the trailing zeros, so a 5 nm step reads "5" and a 0.125 nm
        # step still reads 0.125.
        self.step_spin = size_to_value(_TrimmedSpinBox(), "10000.000")
        self.step_spin.setDecimals(3)
        self.step_spin.setRange(0.001, 1_000_000)
        self.step_spin.setValue(10)
        form.addRow("Layer:", self.combo)
        form.addRow("Min (nm):", self.min_spin)
        form.addRow("Max (nm):", self.max_spin)
        form.addRow("Step (nm):", self.step_spin)

        self._layer_defaults: dict[int, float] = {}
        self.combo.currentIndexChanged.connect(self._on_layer_changed)

    def set_layers(self, layers: list[tuple[int, str]], default_index: int, default_value: float,
                   layer_defaults: dict[int, float] | None = None):
        """Repopulates the layer dropdown from the current stack (so material
        names/renames stay in sync), preserving the user's previously chosen
        layer and its min/max/step if that layer still exists, and only
        falling back to (default_index, default_value) on first load or if
        the previously chosen layer was removed from the stack."""
        self._layer_defaults = dict(layer_defaults or {})
        previous_idx = self.combo.currentData()
        valid_indices = {idx for idx, _ in layers}

        self.combo.blockSignals(True)
        self.combo.clear()
        for idx, name in layers:
            self.combo.addItem(f"[{idx}] {name}", idx)

        keep_range = previous_idx is not None and previous_idx in valid_indices
        target_idx = previous_idx if keep_range else default_index
        pos = self.combo.findData(target_idx)
        if pos >= 0:
            self.combo.setCurrentIndex(pos)
        self.combo.blockSignals(False)

        if not keep_range:
            self._apply_range_for_value(default_value)

    def _on_layer_changed(self, _index: int):
        idx = self.combo.currentData()
        if idx in self._layer_defaults:
            self._apply_range_for_value(self._layer_defaults[idx])

    def _apply_range_for_value(self, default_value: float):
        # Half the layer's own thickness either side of it, so the range is
        # centered on what the stack actually declares and scales with it,
        # whether that is a 3 nm SAM or a 600 nm absorber.
        lo = max(default_value * 0.5, 0)
        hi = default_value * 1.5 if default_value > 0 else 100.0
        self.min_spin.setValue(lo)
        self.max_spin.setValue(hi)
        span = hi - lo
        step = span / (self.POINTS - 1) if span > 0 else 1.0
        # Whole nanometers above one, so a 600 nm absorber sweeps 5 and not
        # 5.400. Below one, the nearest of 0.5, 0.25, 0.2, 0.1, 0.05, ... (the
        # 1-2-2.5-5 series), so a 10 nm layer sweeps 0.5 and not 10/24 = 0.417
        # (2026-11-25). A step that is already exact in three decimals, such
        # as 3/24 = 0.125 for a 3 nm monolayer, is kept. A typed step keeps
        # its own decimals.
        if step < 1 and abs(step - round(step, 3)) < 1e-9:
            step = round(step, 3)
        elif step < 1:
            import math
            nice = [m * 10.0 ** e for e in (-3, -2, -1) for m in (1, 2, 2.5, 5)]
            step = min(nice, key=lambda n: abs(math.log(n / step)))
        else:
            step = max(round(step), 1)
        self.step_spin.setValue(max(step, 0.001))

    def layer_index(self) -> int:
        return self.combo.currentData()

    def values(self) -> np.ndarray:
        lo, hi, step = self.min_spin.value(), self.max_spin.value(), self.step_spin.value()
        if hi < lo or step <= 0:
            return np.array([lo])
        n = int(round((hi - lo) / step)) + 1
        return np.linspace(lo, hi, n)


class SweepTab(QWidget):
    def __init__(self, get_stack_fn, db, am15_wl, am15_irr, parent=None):
        super().__init__(parent)
        self.get_stack_fn = get_stack_fn
        self.db = db
        self.am15_wl = am15_wl
        self.am15_irr = am15_irr
        self.last_grid = None
        self.last_a_values = None
        self.last_b_values = None
        self.last_labels = None
        #: None for a surface, "A" or "B" for the layer swept on its own.
        self.last_one_d = None

        outer_layout = QVBoxLayout(self)
        outer_layout.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        outer_layout.addWidget(scroll)

        content = QWidget()
        scroll.setWidget(content)
        # 5.4.15: the controls in a column a third of the width, the result to
        # the right of them. Stacked above the plot they pushed it below the
        # fold, and the two layer boxes side by side left most of a maximized
        # window empty.
        main = QHBoxLayout(content)
        controls = QWidget()
        layout = QVBoxLayout(controls)
        layout.setContentsMargins(0, 0, 0, 0)
        main.addWidget(controls, stretch=1)

        top_row = QHBoxLayout()
        # A SymbolLabel, so J_SC,max is set with a real subscript rather than
        # printed with the underscore the source spells it with.
        self.active_label = SymbolLabel("Target layer: (no stack yet)")
        # wraps on a narrow screen instead of widening the tab (2026-10-26)
        self.active_label.setWordWrap(True)
        top_row.addWidget(self.active_label, stretch=1)
        # Above the sweep boxes, because it governs what the map of them looks
        # like. Ticked, the color scale is whatever the data covers, which is
        # matplotlib's default and shows the finest structure. Unticked, it runs
        # from zero to a fifth above the highest current in the sweep, which is
        # the scale to read when the question is how much the thickness is
        # worth rather than where exactly the optimum sits.
        self.auto_range_check = QCheckBox("Auto range")
        self.auto_range_check.setChecked(True)
        self.auto_range_check.setToolTip(
            "On: the color scale covers the range the sweep produced.<br>"
            "Off: it runs from J<sub>SC</sub> = 0 to 1.2 times the highest "
            "value in the sweep, so a map that barely varies looks like one.")
        self.auto_range_check.toggled.connect(self._replot_current)
        top_row.addWidget(self.auto_range_check)
        layout.addLayout(top_row)

        self.box_a = LayerRangeBox("Layer A")
        self.box_b = LayerRangeBox("Layer B")
        for box in (self.box_a, self.box_b):
            box.toggled.connect(self._on_box_toggled)
        layout.addWidget(self.box_a)
        layout.addWidget(self.box_b)

        view_row = QHBoxLayout()
        self.view_label = QLabel("View:")
        view_row.addWidget(self.view_label)
        self.view_group = QButtonGroup(self)
        self.radio_2d = QRadioButton("2D heatmap")
        self.radio_2d.setToolTip("Draw a two-layer sweep as a color map.")
        self.radio_3d = QRadioButton("3D surface")
        self.radio_3d.setToolTip("Draw a two-layer sweep as a surface.")
        self.radio_2d.setChecked(True)
        self.view_group.addButton(self.radio_2d)
        self.view_group.addButton(self.radio_3d)
        self.radio_2d.toggled.connect(self._replot_current)
        view_row.addWidget(self.radio_2d)
        view_row.addWidget(self.radio_3d)
        view_row.addStretch(1)
        layout.addLayout(view_row)
        view_row = QHBoxLayout()
        self.run_btn = QPushButton("Run sweep")
        self.run_btn.setToolTip("Compute the maximum photocurrent of the active layer over the thickness range(s) set here, and mark the maximum.")
        self.run_btn.clicked.connect(self.run_sweep)
        view_row.addWidget(self.run_btn)
        self.export_btn = QPushButton("Export sweep data...")
        self.export_btn.setToolTip("Save the table of the sweep to a file.")
        self.export_btn.clicked.connect(self.export_sweep)
        self.export_btn.setEnabled(False)
        self.copy_btn = copy_button(
            self._sweep_text,
            "Copy the sweep grid to the clipboard, tab separated, with the "
            "second axis across the top row.")
        self.copy_btn.setEnabled(False)
        view_row.addWidget(self.export_btn)
        view_row.addWidget(self.copy_btn)
        layout.addLayout(view_row)

        self.progress = QProgressBar()
        self.progress.setValue(0)
        layout.addWidget(self.progress)

        self.best_label = QLabel("")
        self.best_label.setWordWrap(True)
        layout.addWidget(self.best_label)
        layout.addStretch(1)

        self.plot = SweepPlot()
        self.plot.setMinimumHeight(400)
        main.addWidget(self.plot, stretch=2)

        self._stack_cache = None
        self.refresh_layers()
        self._on_box_toggled()

    def _on_box_toggled(self, _checked: bool = False):
        """Keep at least one box on, and hide the view controls for a curve.

        A heatmap and a 3D surface are both ways of drawing two variables. With
        one layer swept there is one variable and one sensible drawing, so the
        choice is taken away rather than left offering two identical results.
        """
        if not self.box_a.isChecked() and not self.box_b.isChecked():
            # Turning off the last one would leave nothing to sweep, so the
            # other comes back on instead of refusing the click.
            other = self.box_b if self.sender() is self.box_a else self.box_a
            other.blockSignals(True)
            other.setChecked(True)
            other.blockSignals(False)
        both = self.box_a.isChecked() and self.box_b.isChecked()
        for widget in (self.view_label, self.radio_2d, self.radio_3d):
            widget.setVisible(both)

    def refresh_layers(self):
        stack = self.get_stack_fn()
        self._stack_cache = stack
        layers = stack["layers"]
        fittable = [(i, layers[i]) for i in range(1, len(layers) - 1)]
        if not fittable:
            # One layer is enough now that a single-variable sweep exists, so
            # this only fires on a stack with no interior layer at all.
            return
        default_a = fittable[0]
        default_b = fittable[1] if len(fittable) > 1 else fittable[0]
        layer_defaults = {i: stack["thicknesses"][i] for i, _ in fittable}
        self.box_a.set_layers(fittable, default_a[0], stack["thicknesses"][default_a[0]], layer_defaults)
        self.box_b.set_layers(fittable, default_b[0], stack["thicknesses"][default_b[0]], layer_defaults)
        active = stack["activeLayer"]
        active_name = layers[active] if 0 <= active < len(layers) else "?"
        self.active_label.setText(
            "J_SC,max delivered by the declared active layer "
            f"(see stack definition): [{active}] {active_name}")

    def run_sweep(self):
        stack = self.get_stack_fn()
        self._stack_cache = stack
        layers = stack["layers"]
        active = stack["activeLayer"]
        if active == 0 or active == len(layers) - 1:
            QMessageBox.warning(self, "Invalid active layer",
                                 "The active layer (the one J_SC,max is taken from) can't be the front "
                                 "or exit layer. "
                                 "Set it via the Active radio button on the Stack definition tab.")
            return

        base = np.array(stack["thicknesses"], dtype=float)
        layer_a_idx = self.box_a.layer_index()
        layer_b_idx = self.box_b.layer_index()
        sweep_a = self.box_a.isChecked()
        sweep_b = self.box_b.isChecked()
        both = sweep_a and sweep_b
        if both and layer_a_idx == layer_b_idx:
            QMessageBox.warning(self, "Choose two different layers",
                                "Layer A and Layer B must be different when both are swept.")
            return

        # An unchecked box contributes its layer at the thickness the stack
        # already gives it, which is one value, so the grid comes back with a
        # single row or column and is drawn as a curve.
        a_values = self.box_a.values() if sweep_a else np.array([base[layer_a_idx]])
        b_values = self.box_b.values() if sweep_b else np.array([base[layer_b_idx]])
        swept = [(n, v) for n, v, on in (("A", a_values, sweep_a), ("B", b_values, sweep_b)) if on]
        thin = [n for n, v in swept if len(v) < 2]
        if thin:
            QMessageBox.warning(
                self, "Range too narrow",
                f"Layer {' and '.join(thin)} gives fewer than 2 points with the current "
                f"min, max and step. The step has to be smaller than max minus min.")
            return
        total = len(a_values) * len(b_values)
        if total > 2000:
            reply = QMessageBox.question(
                self, "Large sweep",
                f"This will run {total} TMM calculations, which may take a while. Continue?",
            )
            if reply != QMessageBox.StandardButton.Yes:
                return

        lam_min, lam_max = self.db.range_nm(layers)
        lam = np.arange(
            max(stack["lambdaMin"], lam_min),
            min(stack["lambdaMax"], lam_max) + stack["lambdastep"],
            stack["lambdastep"],
        )
        try:
            n = self.db.stack_nk(layers, lam)
        except KeyError as e:
            QMessageBox.critical(self, "Material error", str(e))
            return

        base_thicknesses = base
        d_front_nm = stack["dGlassmm"] * 1e6
        is_glass = any(k in layers[0].lower() for k in ("glass", "sio2"))
        flux = flux_on_grid(self.am15_wl, self.am15_irr, lam)

        self.progress.setMaximum(total)
        self.progress.setValue(0)
        self.run_btn.setEnabled(False)

        def on_progress(done, total_):
            self.progress.setValue(done)
            QApplication.processEvents()

        try:
            grid = jsc_sweep(
                n, base_thicknesses, lam, flux,
                layer_a_idx, a_values, layer_b_idx, b_values,
                active_layer_idx=active,
                n0=1.0, is_front_glass=is_glass, d_front_nm=d_front_nm,
                # The same position step the Stack tab's own compute uses, so a
                # point of this sweep at the stack's current thickness reports
                # the photocurrent the Results panel reports and not one a
                # fraction of a percent away from it.
                step_nm=max(stack["lambdastep"], 1.0),
                progress_callback=on_progress,
                incoherent=stack.get("incoherentLayers"),
            )
        except Exception as e:
            QMessageBox.critical(self, "Sweep failed", str(e))
            return
        finally:
            self.run_btn.setEnabled(True)

        self.last_grid = grid
        self.last_a_values = a_values
        self.last_b_values = b_values
        self.last_one_d = None if both else ("A" if sweep_a else "B")
        self.last_labels = (
            f"[{layer_a_idx}] {layers[layer_a_idx]} thickness (nm)",
            f"[{layer_b_idx}] {layers[layer_b_idx]} thickness (nm)",
            f"J_SC,max [{active}] {layers[active]} (mA/cm²)",
        )
        self.export_btn.setEnabled(True)
        self.copy_btn.setEnabled(True)

        best_idx = np.unravel_index(grid.argmax(), grid.shape)
        best_a, best_b, best_z = a_values[best_idx[0]], b_values[best_idx[1]], grid[best_idx]
        if both:
            where = f"layer A = {best_a:.1f} nm, layer B = {best_b:.1f} nm"
        else:
            where = f"{best_a if sweep_a else best_b:.1f} nm"
        self.best_label.setText(
            f"Best in this sweep: J_SC,max = {best_z:.3f} mA/cm² at {where}")
        self._replot_current()

    def _replot_current(self):
        if self.last_grid is None:
            return
        a_label, b_label, z_label = self.last_labels
        if self.last_one_d is not None:
            if self.last_one_d == "A":
                x, x_label, y = self.last_a_values, a_label, self.last_grid[:, 0]
            else:
                x, x_label, y = self.last_b_values, b_label, self.last_grid[0, :]
            self.plot.plot_1d(x, x_label, y, z_label)
            return
        if self.radio_3d.isChecked():
            self.plot.plot_3d(self.last_a_values, a_label, self.last_b_values, b_label, self.last_grid, z_label)
        else:
            self.plot.plot_2d(self.last_a_values, a_label, self.last_b_values,
                              b_label, self.last_grid, z_label,
                              zlim=self._colour_range())

    def _colour_range(self):
        """(low, high) for the 2D map, or None when Auto range is on."""
        if self.auto_range_check.isChecked() or self.last_grid is None:
            return None
        import numpy as _np
        top = float(_np.nanmax(self.last_grid))
        if not _np.isfinite(top) or top <= 0:
            return None
        return (0.0, 1.2 * top)

    def _sweep_text(self) -> str:
        """The grid as the file writes it, with tabs."""
        if self.last_grid is None:
            return ""
        a_label, b_label, _z = self.last_labels
        corner = a_label + chr(92) + b_label      # "A\B", the grid's own corner cell
        header = [corner] + [f"{v:g}" for v in self.last_b_values]
        rows = [[f"{a:g}"] + [f"{v:.6g}" for v in self.last_grid[i]]
                for i, a in enumerate(self.last_a_values)]
        return rows_text(header, rows)

    def export_sweep(self):
        if self.last_grid is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export sweep data", "", "Text files (*.txt);;CSV files (*.csv);;All files (*)")
        if not path:
            return
        delimiter = "," if path.lower().endswith(".csv") else "\t"
        a_label, b_label, z_label = self.last_labels
        header = delimiter.join([f"{a_label}\\{b_label}"] + [f"{v:g}" for v in self.last_b_values])
        rows = []
        for i, a_val in enumerate(self.last_a_values):
            rows.append(delimiter.join([f"{a_val:g}"] + [f"{v:.6g}" for v in self.last_grid[i]]))
        try:
            with open(path, "w", encoding=CSV_ENCODING) as f:
                f.write(header + "\n")
                f.write("\n".join(rows) + "\n")
        except Exception as e:
            QMessageBox.critical(self, "Export failed", str(e))
            return
        QMessageBox.information(self, "Exported", f"Wrote sweep grid ({z_label}) to:\n{path}")

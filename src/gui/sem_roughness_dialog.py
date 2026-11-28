"""
Roughness from SEM: interface roughness, correlation length and layer thickness
statistics read off a cross-sectional micrograph.

The analysis is Kurt Taretto's (tmm.sem_roughness); this window is the part the
command line left to the user. The script cannot find the scale bar or the
interfaces by itself, so it asked for a pixel size and, for each interface, a
band of rows to search and a contrast polarity, typed into a config block. Here
they are read off the image instead: two clicks on the ends of the scale bar,
a few clicks along each interface, and the polarity suggested from them and
left for the user to confirm.

Each interface is traced inside a corridor that follows the clicked line
(5.4.5). It used to be a band of rows between two clicks, and a band cannot
follow an undulating surface: narrow, the trace ran along the band's edge
wherever the surface left it, which the report noted in one line nobody could
be expected to find; wide, it could hop to a neighboring edge. Where a trace
still touches the corridor, the columns are marked on the image and the window
offers to widen the corridor and run again.

The materials on either side of an interface are picked from this program's
own library, which is what the scattering estimate needs. With "every dataset
of each material" ticked, all the library's datasets for the two materials are
paired and the median is reported with the spread, which is the script's way
of showing that the choice of n,k is itself an uncertainty.
"""

from __future__ import annotations

import pathlib

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from PySide6.QtCore import Qt
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDoubleSpinBox, QFileDialog, QFormLayout,
    QGroupBox, QHBoxLayout, QLabel, QMessageBox, QPlainTextEdit, QPushButton,
    QScrollArea, QSpinBox, QSplitter, QTableWidget, QTableWidgetItem, QTabWidget,
    QVBoxLayout, QWidget,
)

from tmm import sem_roughness as sem
from tmm.sources import base_name

from .clipboard import copy_button
from .material_combo import MaterialComboBox, fill_material_combo

NONE = "(none)"
POLARITIES = (("dark above, bright below", "dark_to_bright"),
              ("bright above, dark below", "bright_to_dark"))
COLUMNS = ("Name", "Guide", "± rows", "Contrast", "Material above",
           "Material below")
#: Half-width of the search corridor around a guide, in image rows, when an
#: interface is first added. Wide enough to forgive a click a few rows off the
#: edge, narrow enough to keep a neighboring edge out.
DEFAULT_HALF_WIDTH = 20
GUIDE_ROLE = Qt.ItemDataRole.UserRole + 7


class _Canvas(FigureCanvasQTAgg):
    def __init__(self, rows=1, height_ratios=None):
        self.fig = Figure(figsize=(7, 5), layout="constrained")
        super().__init__(self.fig)
        grid = self.fig.add_gridspec(rows, 1, height_ratios=height_ratios)
        self.axes = [self.fig.add_subplot(grid[i, 0]) for i in range(rows)]


class SemRoughnessDialog(QDialog):
    def __init__(self, library, sources, parent=None, on_apply=None):
        """
        library   the MaterialDatabase whose n,k the scattering estimate uses
        sources   its provenance, for the material lists
        on_apply  optional callable(sigma_nm, lc_nm, name): hands one traced
                  interface's roughness to whoever opened this window
        """
        super().__init__(parent)
        self.setWindowTitle("Roughness from SEM")
        self.setWindowFlags(self.windowFlags() | Qt.WindowType.WindowMaximizeButtonHint
                            | Qt.WindowType.WindowMinimizeButtonHint)
        self.resize(1400, 860)
        self.library = library
        self.sources = sources
        self.on_apply = on_apply
        self.image = None
        self.image_path = None
        self.result = None
        self._mode = None          # "scale" | "guide" | None
        self._clicks = []

        outer = QHBoxLayout(self)
        split = QSplitter(Qt.Orientation.Horizontal)
        outer.addWidget(split)

        # --- the controls -----------------------------------------------------
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        panel = QWidget()
        scroll.setWidget(panel)
        col = QVBoxLayout(panel)

        img_box = QGroupBox("Image")
        img_row = QHBoxLayout(img_box)
        self.open_btn = QPushButton("Open image...")
        self.open_btn.clicked.connect(self._open_image)
        self.file_label = QLabel("no image")
        self.file_label.setWordWrap(True)
        img_row.addWidget(self.open_btn)
        img_row.addWidget(self.file_label, 1)
        col.addWidget(img_box)

        scale_box = QGroupBox("Scale")
        scale_form = QFormLayout(scale_box)
        self.bar_nm = QDoubleSpinBox()
        self.bar_nm.setRange(0.0, 1e7)
        self.bar_nm.setDecimals(0)
        self.bar_nm.setSuffix(" nm")
        self.bar_nm.setValue(1000.0)
        self.bar_px = QDoubleSpinBox()
        self.bar_px.setRange(0.0, 1e6)
        self.bar_px.setDecimals(1)
        self.bar_px.setSuffix(" px")
        self.measure_btn = QPushButton("Measure on image")
        self.measure_btn.setToolTip("Click the two ends of the scale bar on the image.")
        self.measure_btn.clicked.connect(lambda: self._start_mode("scale"))
        px_row = QHBoxLayout()
        px_row.addWidget(self.bar_px, 1)
        px_row.addWidget(self.measure_btn)
        self.nm_per_px_label = QLabel("—")
        for w in (self.bar_nm, self.bar_px):
            w.valueChanged.connect(self._update_scale)
        scale_form.addRow("Scale bar length:", self.bar_nm)
        scale_form.addRow("Its length on the image:", px_row)
        scale_form.addRow("Pixel size:", self.nm_per_px_label)
        col.addWidget(scale_box)

        region_box = QGroupBox("Columns analyzed (0 and 0 for the full width)")
        region_row = QHBoxLayout(region_box)
        self.x0 = QSpinBox()
        self.x1 = QSpinBox()
        for w in (self.x0, self.x1):
            w.setRange(0, 100000)
            w.setSuffix(" px")
        region_row.addWidget(QLabel("from"))
        region_row.addWidget(self.x0)
        region_row.addWidget(QLabel("to"))
        region_row.addWidget(self.x1)
        region_row.addStretch(1)
        col.addWidget(region_box)

        iface_box = QGroupBox("Interfaces, top to bottom")
        iface_col = QVBoxLayout(iface_box)
        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.verticalHeader().setVisible(False)
        self.table.setMinimumHeight(170)
        iface_col.addWidget(self.table)
        btns = QHBoxLayout()
        self.add_btn = QPushButton("Add interface: click along it")
        self.add_btn.setToolTip(
            "Click on the interface a few times, left to right, wherever it "
            "bends; right-click or press Finish when done. The tracker searches "
            "a corridor that follows the line through your clicks, ± the rows "
            "set in the table, so a neighboring edge stays out of it.")
        self.add_btn.clicked.connect(lambda: self._start_mode("guide"))
        self.finish_btn = QPushButton("Finish")
        self.finish_btn.setEnabled(False)
        self.finish_btn.clicked.connect(self._finish_guide)
        self.remove_btn = QPushButton("Remove selected")
        self.remove_btn.clicked.connect(self._remove_rows)
        btns.addWidget(self.add_btn)
        btns.addWidget(self.finish_btn)
        btns.addWidget(self.remove_btn)
        btns.addStretch(1)
        iface_col.addLayout(btns)
        col.addWidget(iface_box)

        track_box = QGroupBox("Tracking")
        track_form = QFormLayout(track_box)
        self.grad_sigma = QDoubleSpinBox()
        self.grad_sigma.setRange(0.0, 20.0)
        self.grad_sigma.setValue(1.0)
        self.grad_sigma.setSuffix(" px")
        self.step_penalty = QDoubleSpinBox()
        self.step_penalty.setRange(0.0, 20.0)
        self.step_penalty.setValue(0.8)
        self.max_step = QSpinBox()
        self.max_step.setRange(1, 20)
        self.max_step.setValue(2)
        self.max_step.setSuffix(" px")
        track_form.addRow("Smoothing before the gradient:", self.grad_sigma)
        track_form.addRow("Penalty per pixel of jump:", self.step_penalty)
        track_form.addRow("Largest jump between columns:", self.max_step)
        col.addWidget(track_box)

        optics_box = QGroupBox("Scattering estimate (needs the materials)")
        optics_form = QFormLayout(optics_box)
        band_row = QHBoxLayout()
        self.lam0 = QSpinBox()
        self.lam1 = QSpinBox()
        for w, v in ((self.lam0, 400), (self.lam1, 1000)):
            w.setRange(200, 3000)
            w.setValue(v)
            w.setSuffix(" nm")
            band_row.addWidget(w)
        self.side_combo = QComboBox()
        self.side_combo.addItem("top of the image", "top")
        self.side_combo.addItem("bottom of the image", "bottom")
        self.reduce_combo = QComboBox()
        self.reduce_combo.addItem("mean", "mean")
        self.reduce_combo.addItem("max", "max")
        self.flag_combo = QComboBox()
        self.flag_combo.addItem("S, Kirchhoff scalar limit", "S")
        self.flag_combo.addItem("S gated, propagating part only", "S_gated")
        self.all_datasets = QCheckBox("Every dataset of each material, median and spread")
        self.all_datasets.setChecked(True)
        optics_form.addRow("Wavelengths:", band_row)
        optics_form.addRow("Light enters from the:", self.side_combo)
        optics_form.addRow("Over the band, take the:", self.reduce_combo)
        optics_form.addRow("Flag the interface with the highest:", self.flag_combo)
        optics_form.addRow(self.all_datasets)
        col.addWidget(optics_box)

        run_row = QHBoxLayout()
        self.run_btn = QPushButton("Run analysis")
        self.run_btn.clicked.connect(self._run)
        self.export_btn = QPushButton("Export results...")
        self.export_btn.setEnabled(False)
        self.export_btn.clicked.connect(self._export)
        self.copy_btn = copy_button(
            self.clipboard_text,
            "Copy the interfaces and layers as a table, tab separated, ready to "
            "paste into a spreadsheet.")
        run_row.addWidget(self.run_btn)
        run_row.addWidget(self.export_btn)
        run_row.addWidget(self.copy_btn)
        run_row.addStretch(1)
        col.addLayout(run_row)

        if on_apply is not None:
            apply_row = QHBoxLayout()
            self.apply_combo = QComboBox()
            self.apply_btn = QPushButton("Use its σ and Lc in the stack")
            self.apply_btn.setToolTip(
                "Put this interface's rms roughness and its correlation length "
                "(the 1/e point of the autocorrelation, which is the L of a "
                "Gaussian one) on the stack's rough interface, in whole "
                "nanometers. If no interface of the stack is ticked rough yet, "
                "you are asked which one it is.")
            self.apply_btn.clicked.connect(self._apply)
            self.apply_btn.setEnabled(False)
            apply_row.addWidget(QLabel("Interface:"))
            apply_row.addWidget(self.apply_combo, 1)
            apply_row.addWidget(self.apply_btn)
            col.addLayout(apply_row)

        self.status = QLabel("Open a cross-sectional SEM image to begin.")
        self.status.setWordWrap(True)
        col.addWidget(self.status)
        col.addStretch(1)
        split.addWidget(scroll)

        # --- the views --------------------------------------------------------
        self.tabs = QTabWidget()
        self.img_canvas = _Canvas()
        img_page = QWidget()
        img_lay = QVBoxLayout(img_page)
        self._toolbar = NavigationToolbar2QT(self.img_canvas, img_page)
        img_lay.addWidget(self._toolbar)
        img_lay.addWidget(self.img_canvas, 1)
        self.tabs.addTab(img_page, "Image and traces")
        self.acf_canvas = _Canvas()
        self.tabs.addTab(self.acf_canvas, "Autocorrelation")
        self.thick_canvas = _Canvas()
        self.tabs.addTab(self.thick_canvas, "Layer thickness")
        self.report_box = QPlainTextEdit()
        self.report_box.setReadOnly(True)
        mono = QFont("Consolas")
        mono.setStyleHint(QFont.StyleHint.Monospace)
        self.report_box.setFont(mono)
        self.report_box.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.tabs.addTab(self.report_box, "Report")
        split.addWidget(self.tabs)
        split.setSizes([700, 700])

        self.img_canvas.mpl_connect("button_press_event", self._on_click)
        self._draw_image()
        # built after the main window's language walk, so it walks itself
        from . import i18n
        i18n.retranslate(self)

    # -- image ---------------------------------------------------------------
    def load_array(self, img, name="image"):
        """Use an image already in memory (also what the tests call)."""
        self.image = np.asarray(img, dtype=float)
        self.image_path = None
        self.result = None
        self.file_label.setText(f"{name}, {self.image.shape[1]} x {self.image.shape[0]} px")
        self.x1.setMaximum(self.image.shape[1])
        self.x0.setMaximum(self.image.shape[1])
        self._draw_image()
        self.status.setText("Set the scale, then add each interface by clicking "
                            "above and below it.")

    def _open_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Open SEM image", "",
            "Images (*.tif *.tiff *.png *.jpg *.jpeg *.bmp);;All files (*)")
        if not path:
            return
        try:
            img = sem.load_gray(path)
        except Exception as exc:
            QMessageBox.warning(self, "Could not open the image", str(exc))
            return
        self.load_array(img, pathlib.Path(path).name)
        self.image_path = path

    # -- saved with the project (5.4.7) ----------------------------------------
    def state(self) -> dict | None:
        """
        Everything needed to reopen this window as it was: the image itself,
        as a lossless 8-bit PNG (the loader reads every image as 8-bit gray,
        so nothing is lost), the scale, the columns, every interface's guide
        and settings, and the tracking and scattering settings. None without an
        image. The results are not stored: they are recomputed by Run, from
        exactly these inputs.
        """
        if self.image is None:
            return None
        import base64
        import io
        from PIL import Image
        buf = io.BytesIO()
        Image.fromarray(np.clip(np.rint(self.image), 0, 255).astype(np.uint8)).save(
            buf, format="PNG", optimize=True)
        name = pathlib.Path(self.image_path).name if self.image_path else \
            self.file_label.text().split(",")[0]
        return {
            "image_png": base64.b64encode(buf.getvalue()).decode("ascii"),
            "name": name,
            "path": self.image_path,
            "bar_nm": self.bar_nm.value(),
            "bar_px": self.bar_px.value(),
            "x_range": [self.x0.value(), self.x1.value()],
            "grad_sigma": self.grad_sigma.value(),
            "step_penalty": self.step_penalty.value(),
            "max_step": self.max_step.value(),
            "band_nm": [self.lam0.value(), self.lam1.value()],
            "side": self.side_combo.currentData(),
            "reduce": self.reduce_combo.currentData(),
            "flag_on": self.flag_combo.currentData(),
            "all_datasets": self.all_datasets.isChecked(),
            "interfaces": [{"name": r["name"], "x": r["guide"]["x"], "y": r["guide"]["y"],
                            "half_width": r["guide"]["half_width"],
                            "polarity": r["polarity"], "above": r["above"],
                            "below": r["below"]}
                           for r in sorted(self._rows(), key=lambda d: d["row"])],
        }

    def apply_state(self, state: dict | None):
        """Reopen the window as `state` left it; None clears it."""
        self.table.setRowCount(0)
        self.result = None
        if hasattr(self, "export_btn"):
            self.export_btn.setEnabled(False)
        if not state or not state.get("image_png"):
            self.image = None
            self.image_path = None
            self.file_label.setText("no image")
            self._draw_image()
            self.status.setText("Open a cross-sectional SEM image to begin.")
            return
        import base64
        import io
        from PIL import Image
        img = np.asarray(Image.open(io.BytesIO(base64.b64decode(state["image_png"])))
                         .convert("L"), dtype=float)
        self.load_array(img, state.get("name") or "image")
        self.image_path = state.get("path")
        for spin, key in ((self.bar_nm, "bar_nm"), (self.bar_px, "bar_px"),
                          (self.grad_sigma, "grad_sigma"),
                          (self.step_penalty, "step_penalty"), (self.max_step, "max_step")):
            if state.get(key) is not None:
                spin.setValue(state[key])
        x0, x1 = (state.get("x_range") or [0, 0])[:2]
        self.x0.setValue(int(x0))
        self.x1.setValue(int(x1))
        lo, hi = (state.get("band_nm") or [self.lam0.value(), self.lam1.value()])[:2]
        self.lam0.setValue(int(lo))
        self.lam1.setValue(int(hi))
        for combo, key in ((self.side_combo, "side"), (self.reduce_combo, "reduce"),
                           (self.flag_combo, "flag_on")):
            at = combo.findData(state.get(key))
            if at >= 0:
                combo.setCurrentIndex(at)
        self.all_datasets.setChecked(bool(state.get("all_datasets", True)))
        for spec in state.get("interfaces") or []:
            self._add_row(spec["x"], spec["y"], name=spec.get("name"),
                          polarity=spec.get("polarity"),
                          half_width=spec.get("half_width", DEFAULT_HALF_WIDTH))
            r = self.table.rowCount() - 1
            for col, key in ((4, "above"), (5, "below")):
                at = self.table.cellWidget(r, col).findText(spec.get(key) or "")
                if at >= 0:
                    self.table.cellWidget(r, col).setCurrentIndex(at)
        self._update_scale()
        self._draw_image()
        n = self.table.rowCount()
        self.status.setText(
            f"Restored from the session: the image, its scale and {n} interface"
            f"{'' if n == 1 else 's'}. Run the analysis to see the results again.")

    def nm_per_px(self) -> float:
        px = self.bar_px.value()
        return self.bar_nm.value() / px if px > 0 else float("nan")

    def _update_scale(self, *_):
        v = self.nm_per_px()
        self.nm_per_px_label.setText(f"{v:.4g} nm per pixel" if np.isfinite(v) else "—")

    # -- clicking on the image ------------------------------------------------
    def _start_mode(self, mode):
        if self.image is None:
            QMessageBox.information(self, "No image", "Open an image first.")
            return
        self._mode, self._clicks = mode, []
        self.tabs.setCurrentIndex(0)
        self.finish_btn.setEnabled(mode == "guide")
        self.status.setText(
            "Click one end of the scale bar, then the other." if mode == "scale" else
            "Click along the interface, left to right, wherever it bends. "
            "Right-click or press Finish when done; Esc cancels.")

    def _on_click(self, event):
        if self._mode is None or event.inaxes is None or event.xdata is None:
            return
        # a click that only pans or zooms the view is not a point
        if self._toolbar.mode:
            return
        if self._mode == "guide" and (getattr(event, "button", 1) == 3
                                      or getattr(event, "dblclick", False)):
            self._finish_guide()
            return
        self._clicks.append((float(event.xdata), float(event.ydata)))
        ax = self.img_canvas.axes[0]
        ax.plot(event.xdata, event.ydata, "+", color="#ffb000", ms=12, mew=2)
        if self._mode == "guide" and len(self._clicks) > 1:
            xs, ys = zip(*sorted(self._clicks))
            ax.plot(xs, ys, ":", color="#ffb000", lw=1.2)
        self.img_canvas.draw_idle()
        if self._mode == "scale" and len(self._clicks) == 2:
            (xa, _), (xb, _) = self._clicks
            self.bar_px.setValue(abs(xb - xa))
            self.status.setText(f"Scale bar measured as {abs(xb - xa):.1f} px.")
            self._mode, self._clicks = None, []
            self._draw_image()

    def _finish_guide(self):
        """End a guide: at least two points, then it becomes an interface."""
        clicks, self._clicks = self._clicks, []
        self._mode = None
        self.finish_btn.setEnabled(False)
        if len(clicks) < 2:
            self.status.setText("An interface needs at least two points along it.")
            self._draw_image()
            return
        xs, ys = zip(*sorted(clicks))
        if len(xs) == 2 and abs(xs[1] - xs[0]) < 5:
            self.status.setText("Those two points are one above the other; click "
                                "along the interface, not across it.")
            self._draw_image()
            return
        self._add_row(list(xs), list(ys))
        self._draw_image()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Escape and self._mode is not None:
            self._mode, self._clicks = None, []
            self.finish_btn.setEnabled(False)
            self.status.setText("Cancelled.")
            self._draw_image()
            return
        super().keyPressEvent(event)

    # -- the interface table --------------------------------------------------
    def _material_combo(self):
        combo = MaterialComboBox()
        fill_material_combo(combo, self.library.names, self.sources,
                            quality=getattr(self.library, "data_quality", None))
        combo.insertItem(0, NONE)
        combo.setCurrentIndex(0)
        # sized for a short name; the list itself opens as wide as it needs
        combo.setMinimumContentsLength(14)
        combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        return combo

    def _add_row(self, xs, ys, name=None, polarity=None, half_width=DEFAULT_HALF_WIDTH):
        r = self.table.rowCount()
        self.table.insertRow(r)
        self.table.setItem(r, 0, QTableWidgetItem(name or f"interface {r + 1}"))
        guide = QTableWidgetItem(f"{len(xs)} points, rows {min(ys):.0f}-{max(ys):.0f}")
        guide.setFlags(guide.flags() & ~Qt.ItemFlag.ItemIsEditable)
        guide.setData(GUIDE_ROLE, (list(map(float, xs)), list(map(float, ys))))
        self.table.setItem(r, 1, guide)
        spin = QSpinBox()
        spin.setRange(2, 400)
        spin.setValue(int(half_width))
        spin.setToolTip("How far above and below the guide the tracker may go, "
                        "in image rows.")
        spin.valueChanged.connect(lambda *_: self._draw_image())
        # Three digits and the arrows, no more: the column was sized to the
        # widest thing in it and gave a number that never passes 400 the room
        # of a material name.
        from PySide6.QtGui import QFontMetrics
        spin.setMaximumWidth(QFontMetrics(spin.font()).horizontalAdvance("400") + 34)
        self.table.setCellWidget(r, 2, spin)
        pol = QComboBox()
        for label, key in POLARITIES:
            pol.addItem(label, key)
        guess = polarity or sem.suggest_polarity_guided(self.image, xs, ys, half_width)
        pol.setCurrentIndex(pol.findData(guess))
        pol.setToolTip("Suggested from the brightness across the corridor; check "
                       "it against the image.")
        self.table.setCellWidget(r, 3, pol)
        self.table.setCellWidget(r, 4, self._material_combo())
        self.table.setCellWidget(r, 5, self._material_combo())
        self.table.resizeColumnsToContents()
        from PySide6.QtGui import QFontMetrics
        header = QFontMetrics(self.table.horizontalHeader().font()).horizontalAdvance(
            COLUMNS[2]) + 18
        self.table.setColumnWidth(2, max(spin.maximumWidth() + 6, header))
        self.status.setText(f"Interface {r + 1} added along {len(xs)} points.")

    def _remove_rows(self):
        for r in sorted({i.row() for i in self.table.selectedIndexes()}, reverse=True):
            self.table.removeRow(r)
        self._draw_image()

    def _rows(self):
        out = []
        for r in range(self.table.rowCount()):
            item = self.table.item(r, 0)
            xs, ys = self.table.item(r, 1).data(GUIDE_ROLE)
            out.append({
                "row": r,
                "name": (item.text() if item else f"interface {r + 1}").strip(),
                "guide": {"x": list(xs), "y": list(ys),
                          "half_width": float(self.table.cellWidget(r, 2).value())},
                "polarity": self.table.cellWidget(r, 3).currentData(),
                "above": self.table.cellWidget(r, 4).currentText(),
                "below": self.table.cellWidget(r, 5).currentText(),
            })
        # top to bottom, which is the order the layers between them are read in
        return sorted(out, key=lambda d: float(np.mean(d["guide"]["y"])))

    def _datasets(self, chosen):
        """The library entries a chosen material stands for."""
        if not chosen or chosen == NONE:
            return None
        if not self.all_datasets.isChecked():
            return [chosen]
        stem = base_name(chosen)
        return sorted(n for n in self.library.names if base_name(n) == stem)

    # -- running --------------------------------------------------------------
    def config(self) -> dict:
        interfaces, needed = [], set()
        for row in self._rows():
            spec = {"name": row["name"], "guide": row["guide"], "polarity": row["polarity"],
                    "_row": row["row"]}
            above, below = self._datasets(row["above"]), self._datasets(row["below"])
            if above and below:
                spec["material_above"], spec["material_below"] = above, below
                needed.update(above)
                needed.update(below)
            interfaces.append(spec)
        x0, x1 = self.x0.value(), self.x1.value()
        return {
            "nm_per_px": self.nm_per_px(),
            "grad_sigma": self.grad_sigma.value(),
            "step_penalty": self.step_penalty.value(),
            "max_step": self.max_step.value(),
            "x_range": [x0, x1] if x1 > x0 else None,
            "optics": {"eval_band_nm": [self.lam0.value(), self.lam1.value()],
                       "illumination_side": self.side_combo.currentData(),
                       "reduce": self.reduce_combo.currentData(),
                       "flag_on": self.flag_combo.currentData(),
                       "min_overlap_frac": 0.95},
            "interfaces": interfaces,
            "_needed": sorted(needed),
        }

    def _run(self):
        if self.image is None:
            QMessageBox.information(self, "No image", "Open an image first.")
            return
        cfg = self.config()
        problems = []
        if not np.isfinite(cfg["nm_per_px"]) or cfg["nm_per_px"] <= 0:
            problems.append("set the scale: the scale bar's length in nm and in pixels")
        if not cfg["interfaces"]:
            problems.append("add at least one interface")
        rows = self.image.shape[0]
        for spec in cfg["interfaces"]:
            g = spec["guide"]
            if min(g["y"]) - g["half_width"] < 0 or max(g["y"]) + g["half_width"] > rows:
                problems.append(f"'{spec['name']}': its corridor runs off the image; "
                                f"narrow it or click further from the edge")
        if self.lam1.value() <= self.lam0.value():
            problems.append("the wavelength band runs backwards")
        if problems:
            QMessageBox.warning(self, "Not ready", "Before running:\n\n- " + "\n- ".join(problems))
            return
        needed = cfg.pop("_needed")
        table_rows = [spec.pop("_row") for spec in cfg["interfaces"]]
        db = sem.database_from_library(self.library, needed) if needed else None
        try:
            self.result = sem.analyse(self.image, cfg, db=db)
        except Exception as exc:
            QMessageBox.warning(self, "The analysis failed", str(exc))
            return
        text = sem.report(self.result)
        if self.result.get("notes"):
            text += "\n\nNOTES\n" + "\n".join(f"- {n}" for n in self.result["notes"])
        self.report_box.setPlainText(text)
        self.export_btn.setEnabled(True)
        if self.on_apply is not None:
            self.apply_combo.clear()
            for i in self.result["interfaces"]:
                self.apply_combo.addItem(
                    f"{i['name']}: σ {i['sigma_nm']:.1f} nm, Lc {i['Lc_nm']:.0f} nm")
            self.apply_btn.setEnabled(bool(self.result["interfaces"]))
        self._draw_image()
        self._draw_results()
        worst = [i["name"] for i in self.result["interfaces"] if i["is_highest_scattering"]]
        self.status.setText(
            "Done. Check the traces on the image before trusting the numbers."
            + (f" Highest scattering: {worst[0]}." if worst else ""))
        self._check_touches(table_rows)

    def _check_touches(self, table_rows):
        """
        Say so, loudly, when a trace ran along the edge of its corridor.

        There the corridor decided where the interface is, not the image, and
        sigma describes the corridor. The script's own note on this is one line
        of the report; this is a dialog, the columns are marked on the image,
        and it offers the usual remedy.
        """
        n = self.result["n_columns"]
        hit = []
        for iface, row in zip(self.result["interfaces"], table_rows):
            k = len(iface.get("touch_columns", ()))
            if k > max(3, 0.005 * n):
                hit.append((iface["name"], row, k))
        if not hit:
            return
        lines = "\n".join(f"  {name}: {k} of {n} columns ({100 * k / n:.0f} %)"
                           for name, _, k in hit)
        self.status.setText("Some traces run along the edge of their search corridor "
                            "(marked red on the image): their σ is not trustworthy.")
        answer = QMessageBox.question(
            self, "Trace touches its search corridor",
            "These traces run along the edge of their search corridor, at the "
            "columns marked red on the image:\n\n" + lines + "\n\n"
            "There the corridor, not the image, decided where the interface is, "
            "so σ and Lc describe the corridor. Usually the interface leaves the "
            "corridor there: add points where it bends, or widen the corridor.\n\n"
            "Double the corridor of these interfaces and run again?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.Yes)
        if answer != QMessageBox.StandardButton.Yes:
            return
        widened = False
        for _, row, _ in hit:
            spin = self.table.cellWidget(row, 2)
            if spin.value() < spin.maximum():
                spin.setValue(min(spin.maximum(), 2 * spin.value()))
                widened = True
        if widened:             # at the widest there is nothing left to try
            self._run()

    # -- drawing --------------------------------------------------------------
    def _draw_image(self):
        ax = self.img_canvas.axes[0]
        ax.clear()
        if self.image is None:
            ax.text(0.5, 0.5, "Open an image", ha="center", va="center",
                    transform=ax.transAxes)
            ax.set_axis_off()
            self.img_canvas.draw_idle()
            return
        ax.set_axis_on()
        ax.imshow(self.image, cmap="gray", aspect="equal")
        ax.grid(False)          # a grid over a micrograph reads as structure
        ax.set_xlabel("column (px)")
        ax.set_ylabel("row (px)")
        from .theme import series_color
        cols = np.arange(self.image.shape[1], dtype=float)
        rows = self._rows() if self.table.rowCount() else []
        # the guide and its corridor, in the interface's own color
        for i, row in enumerate(rows):
            g = row["guide"]
            centre = sem.guide_rows(self.image.shape[1], g["x"], g["y"])
            c = series_color(i)
            ax.plot(g["x"], g["y"], "+", color=c, ms=9, mew=1.5)
            for side in (-1, 1):
                ax.plot(cols, centre + side * g["half_width"], "--", color=c,
                        lw=0.8, alpha=0.8)
        x0, x1 = self.x0.value(), self.x1.value()
        if x1 > x0:
            ax.axvline(x0, color="#ffb000", lw=1, ls="--")
            ax.axvline(x1, color="#ffb000", lw=1, ls="--")
        if self.result is not None:
            offset = x0 if x1 > x0 else 0
            order = {r["name"]: i for i, r in enumerate(rows)}
            for k, iface in enumerate(self.result["interfaces"]):
                i = order.get(iface["name"], k)
                tag = ("  [highest scattering]" if iface["is_highest_scattering"]
                       else "  [roughest]" if iface["is_roughest"] else "")
                x = np.arange(len(iface["rows_px"])) + offset
                ax.plot(x, iface["rows_px"], lw=1.6, color=series_color(i),
                        label=f"{iface['name']}: σ {iface['sigma_nm']:.1f} nm{tag}")
                touch = np.asarray(iface.get("touch_columns", ()), dtype=int)
                if touch.size:
                    ax.plot(x[touch], np.asarray(iface["rows_px"])[touch], ".",
                            color="#dc267f", ms=3,
                            label=f"{iface['name']}: touches its corridor")
            ax.legend(fontsize=8, loc="lower left", framealpha=0.85)
            ax.set_title("Traced interfaces: check them before trusting the numbers",
                         fontsize=9)
        self.img_canvas.draw_idle()

    def _draw_results(self):
        from .theme import series_color
        res = self.result
        ax = self.acf_canvas.axes[0]
        ax.clear()
        lcs = [i["Lc_nm"] for i in res["interfaces"] if np.isfinite(i["Lc_nm"])]
        for k, i in enumerate(res["interfaces"]):
            ax.plot(i["acf_lag_nm"], i["acf"], lw=1.4, color=series_color(k),
                    label=f"{i['name']}  Lc = {i['Lc_nm']:.0f} nm")
        ax.axhline(1 / np.e, color="grey", ls=":", lw=0.8)
        if lcs:
            ax.set_xlim(0, 4 * max(lcs))
        ax.set_ylim(-0.4, 1.05)
        ax.set_xlabel("lag r (nm)")
        ax.set_ylabel("C(r)")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        self.acf_canvas.draw_idle()

        ax = self.thick_canvas.axes[0]
        ax.clear()
        nm = res["nm_per_px"]
        for k, layer in enumerate(res["layers"]):
            tag = "  [most variable]" if layer["is_most_variable"] else ""
            ax.plot(np.arange(len(layer["thickness_nm"])) * nm, layer["thickness_nm"],
                    lw=1.0, color=series_color(k),
                    label=(f"{layer['name']}{tag}: {layer['thickness_mean_nm']:.0f} "
                           f"± {layer['thickness_rms_nm']:.0f} nm"))
        if not res["layers"]:
            ax.text(0.5, 0.5, "Two interfaces make a layer", ha="center",
                    va="center", transform=ax.transAxes)
        ax.set_xlabel("x (nm)")
        ax.set_ylabel("local thickness (nm)")
        if res["layers"]:
            ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        self.thick_canvas.draw_idle()

    # -- out ------------------------------------------------------------------
    def _export(self):
        if self.result is None:
            return
        folder = QFileDialog.getExistingDirectory(self, "Export results to")
        if not folder:
            return
        try:
            sem.write_outputs(self.result, folder, self.image, plot=True)
        except Exception as exc:
            QMessageBox.warning(self, "Export failed", str(exc))
            return
        QMessageBox.information(
            self, "Exported",
            f"Written to {folder}: profiles.csv, summary.csv, report.txt, overview.png"
            + (", scattering_by_nk_pair.csv" if any(
                i["scatter"] and "error" not in i["scatter"]
                for i in self.result["interfaces"]) else ""))

    def clipboard_text(self) -> str:
        """The interfaces, then the layers, one row each, tab separated."""
        if self.result is None:
            raise ValueError("run the analysis first")
        out = ["\t".join(["interface", "sigma (nm)", "sigma stat err (%)", "Lc 1/e (nm)",
                          "Lc gauss (nm)", "Lc exp (nm)", "alpha", "contrast",
                          "sigma converged", "S median (%)", "S gated median (%)",
                          "highest scattering", "roughest"])]
        for i in self.result["interfaces"]:
            f = i["fits"]
            sc = i["scatter"] if i["scatter"] and "error" not in i["scatter"] else None
            out.append("\t".join(str(v) for v in (
                i["name"], f"{i['sigma_nm']:.2f}", f"{i['sigma_stat_err_pct']:.0f}",
                f"{i['Lc_nm']:.1f}", f"{f['gauss']['L_nm']:.1f}", f"{f['exp']['L_nm']:.1f}",
                f"{f['self_affine'].get('alpha', float('nan')):.3f}", f"{i['contrast']:.3f}",
                i["sigma_converged"], f"{100 * sc['S_median']:.3f}" if sc else "",
                f"{100 * sc['S_gated_median']:.3f}" if sc else "",
                i["is_highest_scattering"], i["is_roughest"])))
        if self.result["layers"]:
            out.append("")
            out.append("\t".join(["layer", "thickness mean (nm)", "thickness rms (nm)",
                                  "CV (%)", "interface correlation", "most variable"]))
            for layer in self.result["layers"]:
                out.append("\t".join(str(v) for v in (
                    layer["name"], f"{layer['thickness_mean_nm']:.1f}",
                    f"{layer['thickness_rms_nm']:.1f}", f"{layer['thickness_cv_pct']:.1f}",
                    f"{layer['interface_correlation']:.3f}", layer["is_most_variable"])))
        return "\n".join(out)

    def _apply(self):
        if self.result is None or self.on_apply is None:
            return
        i = self.result["interfaces"][self.apply_combo.currentIndex()]
        self.on_apply(float(i["sigma_nm"]), float(i["Lc_nm"]), i["name"])
        self.status.setText(f"σ and Lc of {i['name']} sent to Fit R / T.")

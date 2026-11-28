"""
Fit configuration dialog: pick up to MAX_FIT_LAYERS layers to fit (with bounds),
import R and/or T experimental data, optionally enable the single
rough-interface correction, run the fit, and show the result overlaid on the
experimental data.

Mirrors the notebook's FitDialog.
"""

from __future__ import annotations

import pathlib

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QFormLayout, QGroupBox, QLabel,
    QCheckBox, QDoubleSpinBox, QComboBox, QPushButton, QFileDialog,
    QMessageBox, QWidget, QGridLayout, QScrollArea, QSizePolicy,
    QTableWidget, QTableWidgetItem,
)

from tmm.io_utils import trim_dataset
from tmm.fitting import (A_KINDS, MAX_FIT_LAYERS, FitConfig, ExperimentalData, run_fit,
                         solve_trial)
from tmm.roughness import sigma_limit
from tmm.stack import run_tmm
from .plot_canvas import FitComparisonPlot
from .export_dialog import ExportDataDialog
from .landscape_dialog import LandscapeDialog, ScanParam
from . import i18n
from .i18n import skip
from tmm.measurement_error import describe_reduced_chi2
from .error_input import ErrorInput
from .notation import InfoDot, SymbolLabel, nm_with_error
from .scroll_guard import harden_focus
from .work import announced
from .theme import compact_combo, fit_columns, muted, style_result_table

# Why a measurement's geometry has to be declared, said once and shown wherever
# the question is asked. Both tabs use it, so both say the same thing.
GEOMETRY_TIP = (
    "Which quantity your instrument collects. With a smooth stack the two are "
    "identical and this changes nothing. As soon as a rough interface scatters "
    "light they differ: the model's total includes the diffuse part and a "
    "detector at the mirror angle does not, so fitting one against the other "
    "biases the roughness and every thickness that trades against it.")


def measured_as_combo(quantity: str) -> QComboBox:
    """
    A specular / hemispherical selector for one measured spectrum.

    Defaults to hemispherical because that is what the model returned before the
    distinction was exposed anywhere, so an existing project reopens with the
    behavior it was saved under.
    """
    combo = QComboBox()
    combo.addItem("Hemispherical (integrating sphere)", True)
    combo.addItem("Specular (detector at the mirror angle)", False)
    combo.setToolTip(f"How {quantity} was measured. {GEOMETRY_TIP}")
    # 30, not 18: the closed box read "Hemispherical (integrating sp"
    compact_combo(combo, chars=30)
    return combo


#: The two bracket fields and the answer, in the widths LayerCheckRow gives
#: them, so a header built from these sits exactly over its columns.
# 84 since 2026-11-12: at 72 a disabled field showed "240.00" as "240.0("
LAYER_SPIN_WIDTH = 84
#: wide enough for "1234 ± 12 nm"; fixed, so a filled row keeps its brackets in line (2026-11-11)
LAYER_FITTED_WIDTH = 110


class LayerRowHeader(QWidget):
    """Column names for a list of LayerCheckRow, as one row above them.

    The columns were labeled inside every row, so a stack of six layers
    printed "min" and "max" six times each and the word "fitted" beside a value
    that was usually blank. A heading says it once, and the last column is
    named for what it holds rather than for what happened to it.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        name = QLabel("Layer")
        layout.addWidget(name, stretch=2)
        for text, width in (("Min (nm)", LAYER_SPIN_WIDTH),
                            ("Max (nm)", LAYER_SPIN_WIDTH),
                            ("Fit value", LAYER_FITTED_WIDTH)):
            label = QLabel(text)
            label.setMinimumWidth(width)
            label.setMaximumWidth(width)
            layout.addWidget(label)
        for label in self.findChildren(QLabel):
            font = label.font()
            font.setBold(True)
            label.setFont(font)
            label.setStyleSheet("color: palette(mid);")


class LayerCheckRow(QWidget):
    def __init__(self, index: int, name: str, thickness: float, parent=None):
        super().__init__(parent)
        self.index = index
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        # The caption is a layer index, a material name and a thickness,
        # none of which is language.
        self.checkbox = skip(QCheckBox(f"[{index}] {name} ({thickness:.0f} nm)"))
        self.min_spin = QDoubleSpinBox()
        self.min_spin.setDecimals(0)
        self.min_spin.setRange(0, 1_000_000)
        self.min_spin.setValue(max(thickness * 0.5, 0))
        self.max_spin = QDoubleSpinBox()
        self.max_spin.setDecimals(0)
        self.max_spin.setRange(0, 1_000_000)
        self.max_spin.setValue(thickness * 1.5 if thickness > 0 else 100.0)
        # Half the width they had. Each holds a thickness in nanometers, which
        # is four digits at the very most, and the box they sit in now shares
        # the row with two others.
        for spin in (self.min_spin, self.max_spin):
            spin.setMaximumWidth(LAYER_SPIN_WIDTH)
            spin.setMinimumWidth(LAYER_SPIN_WIDTH)
        layout.addWidget(self.checkbox, stretch=2)
        # The words min, max and fitted used to be repeated on every row, once
        # per layer, which is a column heading printed down the page. They are
        # a header row now: LayerRowHeader above the list, built with the same
        # widths so the three columns line up under it.
        layout.addWidget(self.min_spin)
        layout.addWidget(self.max_spin)

        # The third number in the row: what the fit returned for this layer.
        # The min and max were visible and the answer was not, so the one thing
        # the row exists to produce had to be looked up elsewhere. Empty until
        # a fit has run, so the column costs nothing before then.
        self.fitted_label = QLabel("")
        self.fitted_label.setFixedWidth(LAYER_FITTED_WIDTH)
        self.fitted_label.setToolTip("The fitted thickness for this layer. "
                                     "Red means it stopped on the bracket "
                                     "beside it rather than on a minimum.")
        layout.addWidget(self.fitted_label)

    def set_fitted(self, text: str, at_bound: bool = False):
        """Show the fit's answer for this layer, red when a bracket set it."""
        self.fitted_label.setText(text or "")
        self.fitted_label.setStyleSheet("color: #c0392b; font-weight: 600;"
                                        if at_bound and text else "")


#: Shown once, the first time a spread is switched on in a session. A spread
#: multiplies the work by its quadrature count, and a fit that was seconds
#: becomes minutes, so it is worth saying before the user starts it rather than
#: after.
SPREAD_WARNING = (
    "Averaging over a thickness spread solves the stack once per quadrature "
    "point, {n} of them, at every trial thickness the fit visits.\n\n"
    "A fit that takes seconds without a spread can take several minutes with "
    "one. The spread is held at the value you set here and is not itself "
    "fitted: it is applied so that the thicknesses being fitted are not "
    "distorted by a film roughness the model would otherwise have to absorb "
    "into them.")


def _average_repeats(curves):
    """
    Mean of several measurements of one spectrum, on their common grid.

    The grid is the first file's, restricted to the range every file covers,
    since a repeat that stops early cannot contribute where it has no data and
    extrapolating it would invent agreement. Returns (lam, mean, spread), and
    spread is None for a single file.
    """
    if not curves:
        return np.array([]), np.array([]), None
    _name, lam, values = curves[0]
    order = np.argsort(lam)
    lam, values = lam[order], values[order]
    if len(curves) == 1:
        return lam, values, None
    lo = max(float(np.min(c[1])) for c in curves)
    hi = min(float(np.max(c[1])) for c in curves)
    inside = (lam >= lo) & (lam <= hi)
    grid = lam[inside]
    if grid.size < 2:
        return np.array([]), np.array([]), None
    stack = []
    for _n, l, v in curves:
        o = np.argsort(l)
        stack.append(np.interp(grid, l[o], v[o]))
    stack = np.vstack(stack)
    return grid, stack.mean(axis=0), stack.std(axis=0, ddof=1)


class FitDialog(QDialog):
    def __init__(self, materials: list[str], thicknesses: list[float], n: np.ndarray,
                 lam: np.ndarray, n0: float, is_front_glass: bool, d_front_nm: float,
                 rough_interface=None, rough_sigma: float = 0.0, rough_lc: float = 50.0,
                 spread=None, parent=None, host=None, embedded: bool = False,
                 incoherent=None):
        super().__init__(parent)
        #: per-layer incoherent flags, applied at every trial solve like the
        #: roughness and the spread are
        self.incoherent = incoherent
        # The main window, which applies a fit to the stack. It was always the
        # Qt parent, and self.parent() was how it was reached; from 5.4.3 this
        # is a sub-tab of Optical stack as well as a dialog, and a widget in a
        # tab is parented by the tab, so the window is passed in explicitly.
        self._host = host if host is not None else parent
        self.embedded = embedded
        # The thickness spread set on the stack, carried through the fit exactly
        # as the roughness is: fixed, not optimized, but applied at every trial
        # thickness. It matters more than it looks. Averaging over a spread
        # removes the interference fringes, and the fringes are what a thickness
        # fit reads, so fitting without a spread the film really has pushes that
        # missing broadening into the thickness instead.
        self.spread = spread
        self.setWindowTitle("Fit layer thickness(es)")
        if embedded:
            # a page of the Optical stack tab: no frame, no size of its own
            self.setWindowFlags(Qt.WindowType.Widget)
        else:
            self.setWindowFlags(self.windowFlags() | Qt.WindowType.WindowMaximizeButtonHint
                                 | Qt.WindowType.WindowMinimizeButtonHint)
            screen_w = getattr(self._host, "screen_w", 1280)
            screen_h = getattr(self._host, "screen_h", 950)
            screen_scale = getattr(self._host, "screen_scale", 0.80)
            # the fit dialog needs relatively more vertical room than the main
            # window (two stacked plots), so it uses a slightly larger fraction
            # of the screen.
            dialog_scale = min(screen_scale + 0.10, 0.95)
            self.resize(max(int(screen_w * dialog_scale), 800),
                        max(int(screen_h * dialog_scale), 750))
            self.setMinimumSize(700, 650)

        self.materials = materials
        self.base_thicknesses = np.array(thicknesses, dtype=float)
        self.n = n
        self.lam = lam
        self.n0 = n0
        self.is_front_glass = is_front_glass
        self.d_front_nm = d_front_nm

        self.Rexp = None
        self.Texp = None
        #: [(filename, ExperimentalData)] when several files were imported at
        #: once. The fit runs once per file rather than once on their average.
        self.r_files: list = []
        self.t_files: list = []
        #: an absorbance spectrum, the third dataset (2026-10-26)
        self.Aexp = None
        self.a_files: list = []
        #: every file as read, over its whole range (2026-11-11). The fit uses
        #: the copies trimmed to the stack's range above; the plot draws these,
        #: so a spectrum is never shown cut at the edge of some layer's n,k.
        self.raw: dict = {"R": [], "T": [], "A": []}
        #: every fit of this panel, oldest first: what it drew and the settings
        #: it was run with, so Back can return to the one before (2026-10-26)
        self.history: list = []
        self._fit_counter = 0
        self.fit_result = None
        #: Whether the user has moved the sigma bracket by hand. Until they do,
        #: it follows whatever the stack says sigma can physically reach, so
        #: changing the correlation length or the interface re-defaults it.
        #: Once they have, it is theirs and nothing here overwrites it.
        self._sigma_bracket_touched = False

        outer_layout = QVBoxLayout(self)
        outer_layout.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        outer_layout.addWidget(scroll)

        content = QWidget()
        scroll.setWidget(content)
        layout = QVBoxLayout(content)

        # --- what to fit, and on what surface ---------------------------------
        #
        # Side by side at 60/40 rather than stacked. The two are one decision:
        # roughness and layer thickness trade against each other against a
        # reflectance, so a sigma set at the bottom of a scrolling panel while
        # the layer list is at the top invites setting one without looking at
        # the other. The checklist is the wider of the two because its rows
        # carry a name and two brackets; the roughness box is three fields.
        fit_what = QHBoxLayout()
        fit_what.setSpacing(10)

        layer_box = QGroupBox(
            f"Select 1 to {MAX_FIT_LAYERS} layers to fit "
            f"(front layer 0 and exit layer are not fittable)")
        layer_layout = QVBoxLayout(layer_box)
        self.layer_rows: list[LayerCheckRow] = []
        # the same heading as on the IQE tab, over the same rows (2026-11-11)
        layer_layout.addWidget(LayerRowHeader())
        for i, (mat, th) in enumerate(zip(materials, thicknesses)):
            if i == 0 or i == len(materials) - 1:
                continue
            row = LayerCheckRow(i, mat, th)
            row.checkbox.toggled.connect(self._enforce_layer_cap)
            layer_layout.addWidget(row)
            self.layer_rows.append(row)
        layer_layout.addStretch(1)
        # With one layer to choose from there is nothing to choose: tick it, as
        # a saved tick (restore_state) still overrides.
        if len(self.layer_rows) == 1:
            self.layer_rows[0].checkbox.setChecked(True)
        fit_what.addWidget(layer_box, 50)

        # "Single" is in the title because it is a limit of the model, not a
        # default: the correction is derived for one boundary, and the stack
        # table enforces the same thing. Saying so here is the answer to "does
        # this allow more than one".
        rough_box = QGroupBox("Single rough interface (optional)")
        rough_outer = QVBoxLayout(rough_box)
        rough_head = QHBoxLayout()
        self.rough_check = QCheckBox("Enable")
        rough_head.addWidget(self.rough_check)
        rough_head.addWidget(InfoDot(
            "One interface at a time. The scattering correction is derived for "
            "a single rough boundary, so the model has no way to represent two, "
            "and the stack table enforces the same limit.<br><br>"
            "These three fields start from whatever the Stack definition tab "
            "declares. Changing them here changes what the fit is run with. "
            "They are written back to the stack only if the fitted thicknesses "
            "are, so with the auto-apply box below unticked the stack is left "
            "exactly as it was and nothing set here escapes this dialog."))
        rough_head.addStretch(1)
        rough_outer.addLayout(rough_head)
        rough_form = QFormLayout()
        rough_form.setFieldGrowthPolicy(
            QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        # Entries are two material names with a dash between them.
        self.interface_combo = skip(QComboBox())
        for i in range(len(materials) - 1):
            self.interface_combo.addItem(f"{materials[i]} - {materials[i+1]}", i)
        # 40% of a dialog is not enough for two full material names, and a combo
        # sized to its longest entry would set the width of the whole row.
        compact_combo(self.interface_combo, chars=20)
        self.sigma_spin = QDoubleSpinBox()
        self.sigma_spin.setDecimals(0)
        self.sigma_spin.setRange(0.0, 1000.0)
        self.sigma_spin.setValue(0.0)
        self.lc_spin = QDoubleSpinBox()
        self.lc_spin.setDecimals(0)
        self.lc_spin.setRange(1.0, 10000.0)
        self.lc_spin.setValue(50.0)
        # The unit moves out of the caption and into the field, so the two
        # captions are short enough for a narrow column.
        self.sigma_spin.setSuffix(" nm")
        self.lc_spin.setSuffix(" nm")
        rough_form.addRow("Interface:", self.interface_combo)
        rough_form.addRow("Roughness σ:", self.sigma_spin)
        rough_form.addRow("Correlation Lc:", self.lc_spin)
        from tmm.roughness import CONFORMAL_TIP
        self.conformal_check = QCheckBox("Conformal layer")
        self.conformal_check.setToolTip(CONFORMAL_TIP)
        self.conformal_check.toggled.connect(lambda _c: self._update_sigma_limit())
        rough_form.addRow("", self.conformal_check)
        rough_outer.addLayout(rough_form)
        rough_outer.addLayout(self._build_float_row(
            "sigma", "Fit σ",
            "Float the roughness instead of holding it. The bracket below "
            "starts at what this stack can actually describe, which is usually "
            "a good deal less than it looks: see the note under it."))
        self.sigma_limit_label = SymbolLabel("")
        self.sigma_limit_label.setWordWrap(True)
        self.sigma_limit_label.setMinimumWidth(0)
        self.sigma_limit_label.setSizePolicy(QSizePolicy.Policy.Ignored,
                                             QSizePolicy.Policy.Minimum)
        muted(self.sigma_limit_label)
        rough_outer.addWidget(self.sigma_limit_label)
        rough_outer.addStretch(1)
        fit_what.addWidget(self._build_spread_box(materials, thicknesses), 25)
        fit_what.addWidget(rough_box, 25)
        layout.addLayout(fit_what)

        # --- the measurements -------------------------------------------------
        data_box = QGroupBox("Experimental data")
        data_form = QGridLayout(data_box)
        self.use_r_check = QCheckBox("Fit R")
        self.use_t_check = QCheckBox("Fit T")
        self.import_r_btn = QPushButton("Import R file...")
        self.import_r_btn.setToolTip("Load a measured reflectance spectrum to fit the stack against.")
        self.import_t_btn = QPushButton("Import T file...")
        self.import_t_btn.setToolTip("Load a measured transmittance spectrum to fit the stack against.")
        self.r_label = QLabel("(none)")
        self.t_label = QLabel("(none)")
        self.import_r_btn.clicked.connect(lambda: self._import_data("R"))
        self.import_t_btn.clicked.connect(lambda: self._import_data("T"))
        # Beside the button that loads the file, because it is a property of
        # that file. Asked once per spectrum: an integrating-sphere R next to a
        # specular T is an ordinary combination, and one selector for both could
        # not say so.
        self.r_geometry_combo = measured_as_combo("R")
        self.t_geometry_combo = measured_as_combo("T")
        # The measurement error of each spectrum, in the row of the button
        # that loads it. Seeded from the IQE tab when that tab has one, since
        # it is usually the same instrument, and independent after that.
        self.r_error_input = ErrorInput("R")
        self.t_error_input = ErrorInput("T")
        seed = getattr(getattr(self._host, "collection_tab", None),
                       "measurement_errors", None)
        if callable(seed):
            try:
                errors = seed()
                self.r_error_input.set_error(errors.get("r"))
                self.t_error_input.set_error(errors.get("t"))
            except Exception:
                pass
        data_form.addWidget(self.use_r_check, 0, 0)
        data_form.addWidget(self.import_r_btn, 0, 1)
        data_form.addWidget(self.r_error_input, 0, 2)
        data_form.addWidget(QLabel("measured as"), 0, 3)
        data_form.addWidget(self.r_geometry_combo, 0, 4)
        data_form.addWidget(self.r_label, 0, 5)
        data_form.addWidget(self.use_t_check, 1, 0)
        data_form.addWidget(self.import_t_btn, 1, 1)
        data_form.addWidget(self.t_error_input, 1, 2)
        data_form.addWidget(QLabel("measured as"), 1, 3)
        data_form.addWidget(self.t_geometry_combo, 1, 4)
        data_form.addWidget(self.t_label, 1, 5)
        # Absorbance, the third import (2026-10-26). What the file holds is
        # asked beside it, as the geometry is for R and T: an absorptance and an
        # optical density are different quantities and the model is put in the
        # form of the one chosen before it is compared.
        self.use_a_check = QCheckBox("Fit A")
        self.import_a_btn = QPushButton("Import A file...")
        self.import_a_btn.setToolTip("Load a measured absorptance or absorbance spectrum to fit the stack against.")
        self.a_label = QLabel("(none)")
        self.import_a_btn.clicked.connect(lambda: self._import_data("A"))
        self.a_kind_combo = skip(QComboBox())
        for key, text in A_KINDS.items():
            self.a_kind_combo.addItem(text, key)
        self.a_kind_combo.setToolTip(
            "What the absorbance file holds. A = 1 - R - T is the fraction "
            "absorbed (integrating sphere). OD = -log10 T is the optical density "
            "of a plain UV-vis measurement; the corrected form divides T by 1 - R "
            "first. The model is converted to the same quantity.")
        self.a_kind_combo.currentIndexChanged.connect(lambda *_: self._plot_current())
        self.a_error_input = ErrorInput("A")
        data_form.addWidget(self.use_a_check, 2, 0)
        data_form.addWidget(self.import_a_btn, 2, 1)
        data_form.addWidget(self.a_error_input, 2, 2)
        data_form.addWidget(QLabel("holds"), 2, 3)
        data_form.addWidget(self.a_kind_combo, 2, 4)
        data_form.addWidget(self.a_label, 2, 5)
        data_form.addWidget(InfoDot(
            GEOMETRY_TIP + "<br><br>The ± fields beside each import are that "
            "spectrum's measurement error, σ = √((p·X/100)² + a²). With both R "
            "and T errors set (or only the one you fit), each residual is "
            "divided by its σ, the fit minimizes χ², and the result reports χ² "
            "per degree of freedom. All zero is the unweighted fit."), 0, 6, 2, 1)
        data_form.setColumnStretch(5, 1)
        layout.addWidget(data_box)

        # start from whatever the Stack definition tab already declares
        if rough_interface is not None:
            pos = self.interface_combo.findData(rough_interface)
            if pos >= 0:
                self.interface_combo.setCurrentIndex(pos)
            self.sigma_spin.setValue(rough_sigma)
            self.lc_spin.setValue(rough_lc)
            self.rough_check.setChecked(rough_sigma > 0)

        # A reflectance repeats every fringe, so its cost surface has one
        # minimum per fringe order and a local fit returns whichever one it
        # started nearest. On the bundled perovskite stack, over a 350 to 1000
        # nm bracket, starting at 710 nm gave 358 nm and starting at 900 nm
        # gave 663 nm, both converged. Ticked, the whole bracket is searched
        # first and the answer stops depending on what was in the box.
        self.global_search_check = QCheckBox(
            "Search the whole bracket before fitting")
        self.global_search_check.setChecked(False)
        self.global_search_check.setToolTip(
            "A reflectance is periodic in thickness, so the fit has one "
            "minimum per fringe order and a plain descent returns whichever "
            "one it started in.<br><br>"
            "Ticked, the bracket is searched first, so the answer does not "
            "depend on the starting thickness, and the other orders are "
            "reported with how much worse they fit. Adds a second or two.<br><br>"
            "Unticked, the default, the fit descends from the thickness in "
            "the box, which is what every version before 5.3.1 did. Leave it "
            "clear when the thickness you typed is already close; tick it when "
            "it is a guess.")
        layout.addWidget(self.global_search_check)

        self.auto_apply_check = QCheckBox("Auto-apply fitted thickness(es) to the stack and recompute")
        self.auto_apply_check.setChecked(True)
        self.auto_apply_check.setToolTip(
            "Writes the fitted thicknesses into the stack and recomputes. The min and "
            "max brackets above are left as you set them, so running the fit again "
            "starts from the value just applied and returns the same answer.")
        layout.addWidget(self.auto_apply_check)

        self.reset_bounds_btn = QPushButton("Reset brackets to current thickness ±50%")
        self.reset_bounds_btn.clicked.connect(self._reset_bounds)
        self.reset_bounds_btn.setToolTip(
            "Recentres every min/max above on its layer's current thickness. Kept "
            "manual on purpose: doing it automatically after each fit is what made "
            "repeat fits walk instead of converge.")
        # its own width, at the left: stretched across the page it was a
        # 1500 px button, wider than the plot under it
        layout.addWidget(self.reset_bounds_btn, 0, Qt.AlignmentFlag.AlignLeft)

        self.free_warn_label = SymbolLabel("")
        self.free_warn_label.setWordWrap(True)
        self.free_warn_label.setMinimumWidth(0)
        self.free_warn_label.setSizePolicy(QSizePolicy.Policy.Ignored,
                                           QSizePolicy.Policy.Minimum)
        self.free_warn_label.setVisible(False)
        layout.addWidget(self.free_warn_label)

        btn_row2 = QHBoxLayout()
        self.run_btn = QPushButton("Run Fit")
        self.run_btn.clicked.connect(self._run_fit)
        self.run_btn.setToolTip("Fit the ticked layer thickness(es) to the imported spectra. Tick at least one layer, and one of Fit R, Fit T or Fit A with its file loaded.")
        self.landscape_btn = QPushButton("Cost landscape...")
        self.landscape_btn.clicked.connect(self._open_landscape)
        self.landscape_btn.setToolTip(
            "Walk layer thickness against roughness and look at the cost surface. "
            "These two trade against each other, and a single optimum hides that.")
        self.export_btn = QPushButton("Export fit data...")
        self.export_btn.setToolTip("Save the measured and the fitted spectra of the last fit to a file.")
        self.export_btn.clicked.connect(self._open_export_dialog)
        self.export_btn.setEnabled(False)
        self.screen_btn = QPushButton("Try other materials...")
        self.screen_btn.setProperty("tool", True)
        self.screen_btn.setToolTip(
            "Pick a layer, its thickness range and a set of n,k datasets; each is "
            "put in the layer and its thickness fitted to the imported R or T, "
            "and the sets are ranked by how well the model then matches the "
            "measurement. The best can be written into the Stack tab from there.")
        self.screen_btn.clicked.connect(self._open_material_screen)
        self.back_btn = QPushButton("◀ Back")
        self.back_btn.setToolTip(
            "Delete the newest fit and return to the one before it, with the "
            "settings it was run with. If the newest fit was written to the "
            "stack, the stack gets back the thicknesses and roughness it had "
            "before that fit.")
        self.back_btn.clicked.connect(self.go_back)
        self.back_btn.setEnabled(False)
        btn_row2.addWidget(self.run_btn)
        btn_row2.addWidget(self.back_btn)
        btn_row2.addWidget(self.screen_btn)
        btn_row2.addWidget(self.landscape_btn)
        btn_row2.addWidget(self.export_btn)
        btn_row2.addStretch(1)
        layout.addLayout(btn_row2)

        # Wrapped, and allowed to shrink. A fit that stops on a bracket writes
        # three sentences naming the layer and what to do about it, and a QLabel
        # without word wrap reports that whole paragraph as its minimum width.
        # The dialog cannot go below the widest widget it contains, so the
        # window grew to fit one line of prose and every panel inside it got a
        # horizontal scrollbar. The sentence is worth keeping; the width is not.
        self.result_label = QLabel("")
        self.result_label.setWordWrap(True)
        self.result_label.setMinimumWidth(0)
        self.result_label.setSizePolicy(QSizePolicy.Policy.Ignored,
                                        QSizePolicy.Policy.Minimum)
        self.per_file = QTableWidget(0, 0)
        style_result_table(self.per_file)
        self.per_file.setVisible(False)
        self.per_file.setMaximumHeight(210)
        self.per_file.setToolTip(
            "One row per imported file, each fitted on its own. The last row is "
            "the mean and the sample standard deviation across the files, which "
            "is the measurement uncertainty on the thickness: a difference "
            "between two samples smaller than this is not a difference.")

        self.result_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse)
        # The paragraph lives in a window of its own from 5.3. It is still
        # written to this label, because several methods amend it afterwards by
        # reading its text back, and the label is what the per-file table and
        # the tests read; it is simply not shown here any more, where it pushed
        # the controls down the panel and wrapped to whatever width was left.
        self.result_label.setVisible(False)
        layout.addWidget(self.result_label)
        layout.addWidget(self.per_file)

        self.plot = FitComparisonPlot()
        self.plot.setMinimumHeight(500)
        # Above the plot, beside the axis it changes (5.4.3).
        self.auto_range_check = QCheckBox("Auto range (y axis)")
        self.auto_range_check.setToolTip(
            "Scale the R and T axes to what they show rather than 0 to 1. A "
            "reflectance of a few percent is otherwise a line along the bottom.")
        self.auto_range_check.toggled.connect(self.plot.set_auto_range)
        layout.addWidget(self.auto_range_check)
        layout.addWidget(self.plot, stretch=1)

        # so the brackets start in the same state a toggle would leave them in,
        # rather than all enabled until the first click
        self._enforce_layer_cap()

        # Everything the sigma limit depends on, so the number under the
        # roughness box is never describing a stack that has since changed.
        self.interface_combo.currentIndexChanged.connect(self._update_sigma_limit)
        self.lc_spin.valueChanged.connect(self._update_sigma_limit)
        self.sigma_spin.valueChanged.connect(self._update_sigma_limit)
        self.spread_sigma_spin.valueChanged.connect(self._update_sigma_limit)
        self.spread_check.toggled.connect(self._update_sigma_limit)
        self.sigma_hi_spin.valueChanged.connect(self._mark_sigma_bracket_touched)
        self.spread_layer_combo.currentIndexChanged.connect(self._sync_spread_bracket)
        self.spread_sigma_spin.valueChanged.connect(self._sync_spread_bracket)
        self.spread_layer_combo.currentIndexChanged.connect(self._update_sigma_limit)
        self._sync_spread_bracket()
        # "Fit σ" floats something that has to exist first: a roughness on an
        # interface, a spread on a layer. Each is tickable only while its own
        # Enable box is.
        self.rough_check.toggled.connect(self._sync_float_checks)
        self.spread_check.toggled.connect(self._sync_float_checks)
        self._sync_float_checks()
        self._enforce_free_cap()

        # Let the page be as tall as its contents and scroll, instead of
        # compressing to fit.
        #
        # The scroll area was here already and its bar worked, but it had 83 px
        # of travel on an 867 px page, because QScrollArea only scrolls past a
        # widget's *minimum* height and a QGroupBox will squash to almost
        # nothing. So the plot, which asks for 500 px, took most of the window
        # and the three boxes above it gave up their space rather than pushing
        # the page down. Pinning the content to its own sizeHint is what makes
        # the scrollbar describe the whole dialog: every section keeps the
        # height it asked for and the page grows instead.
        content.setMinimumHeight(content.sizeHint().height())
        harden_focus(self)

    def reject(self):
        """Esc closes a dialog; on a tab it would hide the page for good."""
        if self.embedded:
            return
        super().reject()

    def capture_state(self) -> dict:
        """What the user has set up here, to survive a rebuild against a new
        stack: the measurements and how they were read, their errors, the
        options, and which layers were being fitted between which brackets.
        The roughness and the spread are not carried: they come from the stack,
        and the stack is what just changed."""
        return {
            "Rexp": self.Rexp, "Texp": self.Texp,
            "raw": {key: list(files) for key, files in self.raw.items()},
            "r_files": list(self.r_files), "t_files": list(self.t_files),
            "r_label": (self.r_label.text(), self.r_label.toolTip()),
            "t_label": (self.t_label.text(), self.t_label.toolTip()),
            "use_r": self.use_r_check.isChecked(), "use_t": self.use_t_check.isChecked(),
            "Aexp": self.Aexp, "a_files": list(self.a_files),
            "a_label": (self.a_label.text(), self.a_label.toolTip()),
            "use_a": self.use_a_check.isChecked(), "a_error": self.a_error_input.error(),
            "a_kind": self.a_kind_combo.currentIndex(),
            "history": list(self.history), "fit_counter": self._fit_counter,
            "r_error": self.r_error_input.error(), "t_error": self.t_error_input.error(),
            "r_geometry": self.r_geometry_combo.currentIndex(),
            "t_geometry": self.t_geometry_combo.currentIndex(),
            "global_search": self.global_search_check.isChecked(),
            "auto_apply": self.auto_apply_check.isChecked(),
            "auto_range": self.auto_range_check.isChecked(),
            "layers": {row.index: (self.materials[row.index], row.checkbox.isChecked(),
                                   row.min_spin.value(), row.max_spin.value())
                       for row in self.layer_rows},
        }

    def restore_state(self, state: dict) -> None:
        """Put a captured set-up back, re-read against this stack's range."""
        if not state:
            return
        lo, hi = float(np.min(self.lam)), float(np.max(self.lam))

        def trimmed(data):
            if data is None:
                return None
            lam_t, val_t = trim_dataset(data.lam, data.values, lo, hi)
            return ExperimentalData(lam=lam_t, values=val_t) if lam_t.size >= 2 else None

        for which, label_widget in (("r", self.r_label), ("t", self.t_label),
                                    ("a", self.a_label)):
            raw = (state.get("raw") or {}).get(which.upper()) or []
            if raw:
                # re-cut from the whole file, so a wider stack range gets its
                # points back instead of keeping the cut the old one made
                files = [(n, trimmed(d)) for n, d in raw]
                self.raw[which.upper()] = [(n, d) for (n, d), (_n, t) in zip(raw, files)
                                           if t is not None]
                files = [(n, d) for n, d in files if d is not None]
                main = files[0][1] if files else None
            else:
                files = [(n, trimmed(d)) for n, d in state.get(f"{which}_files") or []]
                files = [(n, d) for n, d in files if d is not None]
                main = trimmed(state.get(which.upper() + "exp"))
            if which == "r":
                self.Rexp, self.r_files = main, files
            elif which == "t":
                self.Texp, self.t_files = main, files
            else:
                self.Aexp, self.a_files = main, files
            text, tip = state.get(f"{which}_label", ("(none)", ""))
            label_widget.setText(text if main is not None else "(none)")
            label_widget.setToolTip(tip if main is not None else "")
        self.use_r_check.setChecked(bool(state.get("use_r")) and self.Rexp is not None)
        self.use_t_check.setChecked(bool(state.get("use_t")) and self.Texp is not None)
        self.use_a_check.setChecked(bool(state.get("use_a")) and self.Aexp is not None)
        self.a_error_input.set_error(state.get("a_error"))
        self.a_kind_combo.setCurrentIndex(state.get("a_kind", 0))
        self.history = list(state.get("history") or [])
        self._fit_counter = int(state.get("fit_counter", len(self.history)))
        self.back_btn.setEnabled(bool(self.history))
        self.r_error_input.set_error(state.get("r_error"))
        self.t_error_input.set_error(state.get("t_error"))
        self.r_geometry_combo.setCurrentIndex(state.get("r_geometry", 0))
        self.t_geometry_combo.setCurrentIndex(state.get("t_geometry", 0))
        self.global_search_check.setChecked(bool(state.get("global_search")))
        self.auto_apply_check.setChecked(bool(state.get("auto_apply", True)))
        self.auto_range_check.setChecked(bool(state.get("auto_range")))
        # A layer keeps its tick and brackets only if it is still the same
        # material at the same place in the stack.
        saved = state.get("layers") or {}
        for row in self.layer_rows:
            old = saved.get(row.index)
            if old is None or old[0] != self.materials[row.index]:
                continue
            _, checked, lo_v, hi_v = old
            row.min_spin.setValue(lo_v)
            row.max_spin.setValue(hi_v)
            row.checkbox.setChecked(checked)
        self._enforce_layer_cap()
        self._plot_current()

    def _mark_sigma_bracket_touched(self, *_):
        self._sigma_bracket_touched = True

    def _sync_float_checks(self, *_):
        """Offer "Fit σ" only for a roughness or spread that is switched on."""
        for enable, fit in ((self.rough_check, self.fit_sigma_check),
                            (self.spread_check, self.fit_spread_check)):
            on = enable.isChecked()
            if not on and fit.isChecked():
                fit.setChecked(False)
            fit.setEnabled(on)

    def _sync_spread_bracket(self, *_):
        """The spread's fit bracket gets the same cap its own field has.

        Twenty percent of the layer's thickness, for the reason in
        _sync_spread_cap: past that the truncated Gaussian reaches a negative
        thickness and the average stops describing a film.
        """
        cap = self.spread_sigma_spin.maximum()
        for spin in (self.spread_lo_spin, self.spread_hi_spin):
            spin.setMaximum(cap)
        if self.spread_hi_spin.value() <= 0 or self.spread_hi_spin.value() > cap:
            self.spread_hi_spin.setValue(cap)

    def _build_float_row(self, key: str, label: str, tip: str) -> QHBoxLayout:
        """The "fit this, between these" row shared by sigma and the spread.

        Both parameters need the same three widgets and the same enabling
        rules, and writing them twice is how the two drift apart.
        """
        row = QHBoxLayout()
        check = QCheckBox(label)
        check.setToolTip(tip)
        lo = QDoubleSpinBox()
        hi = QDoubleSpinBox()
        for spin in (lo, hi):
            spin.setDecimals(0)
            spin.setRange(0.0, 10000.0)
            spin.setSuffix(" nm")
            spin.setMaximumWidth(92)
            spin.setEnabled(False)
        check.toggled.connect(lo.setEnabled)
        check.toggled.connect(hi.setEnabled)
        # Via the layer cap, which grays out the checklist and then calls the
        # free-parameter cap itself. Connecting straight to the free cap would
        # leave a third layer tickable while two other parameters were already
        # floating; connecting both ways would recurse.
        check.toggled.connect(self._enforce_layer_cap)
        row.addWidget(check)
        row.addWidget(lo)
        row.addWidget(QLabel("to"))
        row.addWidget(hi)
        row.addStretch(1)
        setattr(self, f"fit_{key}_check", check)
        setattr(self, f"{key}_lo_spin", lo)
        setattr(self, f"{key}_hi_spin", hi)
        return row

    def _free_parameter_count(self) -> int:
        return (sum(1 for r in self.layer_rows if r.checkbox.isChecked())
                + int(self.fit_sigma_check.isChecked())
                + int(self.fit_spread_check.isChecked()))

    def _enforce_free_cap(self, *_):
        """Stop the fit being handed more free parameters than one spectrum holds.

        A reflectance carries a limited number of independent features, and
        thickness, roughness and spread all act on the same ones: they broaden
        or displace the same fringes. Past three the optimizer is choosing among
        equivalent answers, and it will still return one, with the confident
        look of a converged fit. The cap is the same MAX_FIT_LAYERS the layer
        checklist already enforces, now counted over every free parameter
        rather than over the layers alone.
        """
        if not (hasattr(self, "fit_spread_check") and hasattr(self, "free_warn_label")
                and hasattr(self, "run_btn")):
            return
        free = self._free_parameter_count()
        over = free > MAX_FIT_LAYERS
        self.free_warn_label.setVisible(over)
        if over:
            self.free_warn_label.setText(
                f"{free} free parameters against one spectrum. Thickness, "
                f"roughness and spread move the same fringes, so past "
                f"{MAX_FIT_LAYERS} the fit is picking between answers that "
                f"describe the data equally well. Untick one.")
        self.run_btn.setEnabled(not over)
        self._update_sigma_limit()

    def _update_sigma_limit(self, *_):
        """Show what bounds sigma here, and default the bracket to it.

        The number is recomputed whenever anything it depends on moves: the
        interface, the correlation length, the spread, or the fit window. Only
        the upper bracket is pushed, and only while the user has not moved it
        themselves, so a deliberately wider bracket survives a change to Lc.
        """
        # Called from several signals, some of which can fire while the dialog
        # is still being built, so every widget it reads is checked for first.
        if not (hasattr(self, "sigma_limit_label") and hasattr(self, "spread_check")):
            return
        idx = self.interface_combo.currentData()
        # the hard cap from the neighboring layers (2026-11-12), before the
        # softer limits of the scalar correction below
        if hasattr(self, "conformal_check") and self.base_thicknesses is not None:
            from tmm.roughness import roughness_cap
            thick = [float(v) for v in self.base_thicknesses]
            if thick:
                thick[0] = thick[-1] = 0.0
            cap, why = roughness_cap(thick, idx, self.conformal_check.isChecked())
            self.sigma_spin.blockSignals(True)
            self.sigma_spin.setMaximum(min(cap, 1000.0) if cap >= 1.0 else 0.0)
            self.sigma_spin.blockSignals(False)
            self.sigma_spin.setToolTip("RMS roughness of the interface."
                                       + (" " + why if why else ""))
            # the bracket of a fitted σ ends at the same cap, so a fit cannot
            # return a roughness the layers do not allow
            if hasattr(self, "sigma_hi_spin"):
                self.sigma_hi_spin.setMaximum(min(cap, 1000.0) if cap >= 1.0 else 0.0)
        n_here = 1.5
        if idx is not None and self.n is not None and self.n.shape[1] > idx + 1:
            pair = np.real(self.n[:, idx:idx + 2])
            n_here = float(np.nanmax(pair)) if pair.size else 1.5
        lam_min = float(np.min(self.lam)) if self.lam is not None and len(self.lam) else 300.0
        spread_on = (self.spread_layer_combo.currentData()
                     if self.spread_check.isChecked() else None)
        spread_sigma = self.spread_sigma_spin.value() if spread_on is not None else 0.0

        # The two layers the interface separates, each with its own budget: a
        # boundary's excursions reach into both, and a thickness spread takes
        # only from the layer it is set on. Until 5.4.3 the spread was taken
        # from the thinner layer whichever layer carried it, so a 50 nm spread
        # on a 1000 nm BiOI emptied the budget of the 100 nm NiOx below it and
        # the bracket was pinned at 0.0 nm whatever the correlation length.
        candidates = []
        for j in (idx, idx + 1) if idx is not None else ():
            if not (0 <= j < len(self.base_thicknesses)):
                continue
            d = float(self.base_thicknesses[j])
            if d <= 0:          # the ambient and exit media are not films
                continue
            candidates.append((j, sigma_limit(
                lam_min, n_here, self.lc_spin.value(), d,
                spread_sigma if j == spread_on else 0.0,
                sigma_nm=self.sigma_spin.value())))
        if not candidates:
            candidates = [(None, sigma_limit(lam_min, n_here, self.lc_spin.value(),
                                             1e6, 0.0, sigma_nm=self.sigma_spin.value()))]
        where, limit = min(candidates, key=lambda c: c[1].geometry_nm)

        # The film has to hold the roughness, and that is the bound the fit
        # bracket starts from. The other two are where the scalar correction
        # stops being exact, which is worth knowing but is not a wall: past them
        # sigma is an effective roughness, and the user asked for the bracket to
        # stop being set by them (5.4.3).
        film = limit.geometry_nm
        theory = min(limit.smoothness_nm, limit.slope_nm)
        name = (f"[{where}] {self.materials[where]}"
                if where is not None and where < len(self.materials) else "the film")
        text = (f"Up to about {film:.0f} nm fits inside {name} "
                f"({self.base_thicknesses[where]:.0f} nm"
                + (", less its thickness spread" if where == spread_on and spread_sigma > 0
                   else "") + ")."
                if where is not None else "")
        if theory < film:
            why = ("the surface stops being optically smooth at the blue end of "
                   "the fit window" if limit.smoothness_nm <= limit.slope_nm else
                   "the facets get too steep for the tangent-plane treatment at "
                   "this correlation length")
            text += (f" Above {theory:.1f} nm the scalar correction is outside its "
                     f"range ({why}): a larger σ still fits, but read it as an "
                     f"effective roughness.")
        if np.isfinite(limit.valid_above_nm) and limit.valid_above_nm > lam_min:
            text += (f" The σ set above is only describable beyond "
                     f"{limit.valid_above_nm:.0f} nm; below that the scalar "
                     f"correction overstates what leaves the specular beam.")
        self.sigma_limit_label.setText(text.strip())
        if not self._sigma_bracket_touched:
            self.sigma_hi_spin.blockSignals(True)
            self.sigma_hi_spin.setValue(round(film if np.isfinite(film) else limit.limit_nm, 1))
            self.sigma_hi_spin.blockSignals(False)

    def _build_spread_box(self, materials, thicknesses) -> QGroupBox:
        """A thickness distribution on one layer, applied throughout the fit.

        Not a fitted parameter. A real film has a thickness distribution, and a
        fit that ignores one has to absorb it into the thicknesses it does fit,
        which is the error this removes. The value is set here and held.
        """
        box = QGroupBox("Thickness spread (optional)")
        outer = QVBoxLayout(box)
        head = QHBoxLayout()
        self.spread_check = QCheckBox("Enable")
        self.spread_check.toggled.connect(self._on_spread_toggled)
        self.spread_check.clicked.connect(self._warn_about_spread)
        head.addWidget(self.spread_check)
        head.addWidget(InfoDot(
            "One layer at a time, Gaussian, truncated at three standard "
            "deviations. Averaging over it damps the interference fringes, "
            "which is what a rough or non-uniform film does to a measured "
            "spectrum, so a fit run without a spread the film really has "
            "pushes the error into the thickness instead.<br><br>"
            "Held fixed through the fit, exactly as the roughness is."))
        head.addStretch(1)
        outer.addLayout(head)
        form = QFormLayout()
        form.setFieldGrowthPolicy(
            QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self.spread_layer_combo = skip(QComboBox())
        for i, name in enumerate(materials):
            if i == 0 or i == len(materials) - 1:
                continue
            self.spread_layer_combo.addItem(f"[{i}] {name}", i)
        compact_combo(self.spread_layer_combo, chars=16)
        self.spread_sigma_spin = QDoubleSpinBox()
        self.spread_sigma_spin.setRange(0.0, 1_000_000.0)
        self.spread_sigma_spin.setDecimals(0)
        self.spread_sigma_spin.setSuffix(" nm")
        self.spread_sigma_spin.setMaximumWidth(90)
        form.addRow("Layer:", self.spread_layer_combo)
        form.addRow("Spread σ:", self.spread_sigma_spin)
        outer.addLayout(form)
        outer.addLayout(self._build_float_row(
            "spread", "Fit σ",
            "Float the thickness distribution instead of holding it. Capped at "
            "a fifth of the layer's own thickness, the same cap the field above "
            "uses, because past that the truncated Gaussian reaches negative "
            "thickness."))
        outer.addStretch(1)
        self._spread_thicknesses = list(thicknesses)
        self._spread_warned = False
        self.spread_layer_combo.currentIndexChanged.connect(self._sync_spread_cap)
        self._sync_spread_cap()
        # A spread already set on the stack opens the box showing it.
        if self.spread is not None and getattr(self.spread, "active", False):
            pos = self.spread_layer_combo.findData(getattr(self.spread, "layer", -1))
            if pos >= 0:
                self.spread_layer_combo.setCurrentIndex(pos)
            self.spread_sigma_spin.setValue(float(getattr(self.spread, "sigma_nm", 0.0)))
            self.spread_check.setChecked(True)
        self._on_spread_toggled(self.spread_check.isChecked())
        return box

    def _sync_spread_cap(self, *_):
        """Cap the spread at a fifth of the layer it is applied to.

        Beyond that the truncated Gaussian starts reaching negative thickness
        and the average stops describing a film at all.
        """
        idx = self.spread_layer_combo.currentData()
        thickness = 0.0
        if idx is not None and 0 <= idx < len(self._spread_thicknesses):
            thickness = float(self._spread_thicknesses[idx])
        cap = max(thickness * 0.2, 0.1)
        self.spread_sigma_spin.setMaximum(cap)
        # Translated as a whole sentence with the number substituted in, not
        # glued together from fragments: word order is not the same in every
        # language, and a fragment is not a translatable unit.
        self.spread_sigma_spin.setToolTip(
            i18n.tr("At most 20% of the layer's own thickness, "
                    "so {cap} nm here.").format(cap=f"{cap:.1f}"))

    def _on_spread_toggled(self, checked: bool):
        for widget in (self.spread_layer_combo, self.spread_sigma_spin):
            widget.setEnabled(checked)

    def _warn_about_spread(self, checked: bool):
        """Say what a spread costs, once per dialog, on a real click."""
        if not checked or self._spread_warned:
            return
        self._spread_warned = True
        from tmm.thickness_average import ThicknessSpread
        QMessageBox.information(
            self, "Thickness spread",
            SPREAD_WARNING.format(
                n=ThicknessSpread.__dataclass_fields__["n_samples"].default))

    def _spread_for_fit(self):
        """The spread to run the fit with, or None."""
        if not getattr(self, "spread_check", None) or not self.spread_check.isChecked():
            return None
        sigma = self.spread_sigma_spin.value()
        idx = self.spread_layer_combo.currentData()
        if sigma <= 0 or idx is None:
            return None
        from tmm.thickness_average import ThicknessSpread
        return ThicknessSpread(layer=int(idx), sigma_nm=float(sigma))

    def _enforce_layer_cap(self, *_):
        """
        Stop the checklist at MAX_FIT_LAYERS instead of refusing after the fact.

        Ticking a fourth box and being told no when Run Fit is pressed is a worse
        interaction than not being able to tick it, and it hides where the limit
        is: the disabled boxes say "three" without anyone having to read the
        title. Boxes already ticked stay enabled so a choice can be changed
        without clearing the whole list first.
        """
        ticked = [row for row in self.layer_rows if row.checkbox.isChecked()]
        # The cap is over every free parameter, not over the layers alone, so a
        # floated roughness takes one of the three slots. Without that the
        # checklist would offer a third layer while sigma and the spread were
        # already floating, which is five free parameters against one spectrum.
        others = (int(getattr(self, "fit_sigma_check", None) is not None
                      and self.fit_sigma_check.isChecked())
                  + int(getattr(self, "fit_spread_check", None) is not None
                        and self.fit_spread_check.isChecked()))
        at_cap = len(ticked) + others >= MAX_FIT_LAYERS
        for row in self.layer_rows:
            on = row.checkbox.isChecked()
            row.checkbox.setEnabled(on or not at_cap)
            row.min_spin.setEnabled(on)
            row.max_spin.setEnabled(on)
        self._enforce_free_cap()

    def _import_data(self, which: str):
        """
        Import R or T through the same column picker the IQE panel uses.

        It used to be a bare file dialog followed, for a .log, by a list of
        column names and, for anything else, by nothing at all: the first two
        columns were taken as wavelength and value and the percentage question
        was answered by a guess nobody saw. The two paths into this program
        therefore trusted the same file to different degrees, and this was the
        one feeding the thicknesses every later result is built on.

        SpectrumImportDialog shows the file, lets the abscissa and the ordinate
        be named, asks whether the values are percentages, and previews the
        converted numbers rather than the raw ones. That is the whole reason it
        exists, and there was no reason for this dialog not to use it.
        """
        from .import_dialog import SpectrumImportDialog

        role = {"R": "reflectance", "T": "transmittance", "A": "absorbance"}[which]
        paths, _ = QFileDialog.getOpenFileNames(
            self, f"Import {which} data", "",
            "Measurement files (*.log *.dat *.csv *.txt *.tsv *.asc);;"
            "All files (*)")
        if not paths:
            return

        # One column picker, not one per file. Repeat measurements come off the
        # same instrument with the same columns, and answering the same three
        # questions five times is how a person stops reading them. The choice
        # made for the first file is applied to the rest, and any file that
        # cannot supply those columns is named rather than skipped quietly.
        dlg = SpectrumImportDialog(paths[0], role=role, parent=self)
        if not dlg.exec() or dlg.spectrum is None:
            return
        curves = [(pathlib.Path(paths[0]).name,
                   np.asarray(dlg.spectrum.x, dtype=float),
                   np.asarray(dlg.spectrum.y, dtype=float))]
        rejected = []
        for other in paths[1:]:
            try:
                spectrum = dlg.spectrum_from(other)
            except Exception as exc:
                rejected.append(f"{pathlib.Path(other).name}: {exc}")
                continue
            if spectrum is None:
                rejected.append(f"{pathlib.Path(other).name}: no such columns")
                continue
            curves.append((pathlib.Path(other).name,
                           np.asarray(spectrum.x, dtype=float),
                           np.asarray(spectrum.y, dtype=float)))
        if rejected:
            QMessageBox.warning(
                self, "Some files were not read",
                "These were left out because the columns chosen for the first "
                "file are not in them:\n\n" + "\n".join(rejected))

        # Each file kept whole, not averaged into one curve. Averaging first
        # and fitting once reports a thickness for a spectrum nothing measured,
        # and hides the thing worth knowing: how much the answer moves between
        # nominally identical measurements. Each is fitted on its own, and the
        # spread across the fitted thicknesses is the uncertainty.
        loaded, short = [], []
        for name, lam_data, values in curves:
            lam_trim, values_trim = trim_dataset(lam_data, values,
                                                 self.lam.min(), self.lam.max())
            if lam_trim.size < 2:
                short.append(f"{name}: {lam_data.min():.0f}-{lam_data.max():.0f} nm")
                continue
            loaded.append((name, ExperimentalData(lam=lam_trim, values=values_trim)))
        if short:
            QMessageBox.warning(
                self, "Nothing in range",
                f"This stack is solved over {self.lam.min():.0f} to "
                f"{self.lam.max():.0f} nm, and these files do not reach it:\n\n"
                + "\n".join(short))
        if not loaded:
            return
        kept = {name for name, _d in loaded}
        self.raw[which] = [(name, ExperimentalData(lam=l, values=v))
                           for name, l, v in curves if name in kept]

        data = loaded[0][1]
        names = [name for name, _d in loaded]
        if len(loaded) == 1:
            label = names[0]
            tip = names[0]
        else:
            label = f"{len(loaded)} files, fitted separately"
            tip = ("\n".join(names) + "\n\n"
                   + "Each of these is fitted on its own and the thicknesses "
                     "are reported one per file, with their mean and spread. "
                     "The spread is the measurement uncertainty on the "
                     "thickness, which an average of the spectra would hide.")

        if which == "R":
            self.Rexp = data
            self.r_files = loaded
            self.r_label.setText(label)
            self.r_label.setToolTip(tip)
            self.use_r_check.setChecked(True)
        elif which == "T":
            self.Texp = data
            self.t_files = loaded
            self.t_label.setText(label)
            self.t_label.setToolTip(tip)
            self.use_t_check.setChecked(True)
        else:
            self.Aexp = data
            self.a_files = loaded
            self.a_label.setText(label)
            self.a_label.setToolTip(tip)
            self.use_a_check.setChecked(True)
        # drawn at once (2026-10-26), with whatever fit is current
        self._plot_current()

    @announced
    def _run_fit(self):
        selected = [row for row in self.layer_rows if row.checkbox.isChecked()]
        if not (1 <= len(selected) <= MAX_FIT_LAYERS):
            QMessageBox.warning(
                self, "Selection required",
                f"Select 1 to {MAX_FIT_LAYERS} layers to fit.")
            return
        if not self._has_data():
            QMessageBox.warning(self, "Data required",
                                "Import and enable at least R, T or A experimental data.")
            return
        cfg = self._config(selected)
        settings = self._fit_settings()
        thick_before = self.base_thicknesses.copy()
        stack = getattr(self._host, "last_stack", None) or {}
        rough_before = (stack.get("roughInterface"), float(stack.get("roughSigma", 0.0)),
                        float(stack.get("roughLc", 50.0)))
        self._run_configured(cfg, selected, settings, thick_before, rough_before)

    def _has_data(self) -> bool:
        return bool((self.use_r_check.isChecked() and self.Rexp)
                    or (self.use_t_check.isChecked() and self.Texp)
                    or (self.use_a_check.isChecked() and self.Aexp))

    def _config(self, selected):
        """The FitConfig of what is set up in this panel, for these layer rows."""
        return FitConfig(
            incoherent=self.incoherent,
            fit_layer_indices=[row.index for row in selected],
            bounds=[(row.min_spin.value(), row.max_spin.value()) for row in selected],
            use_R=self.use_r_check.isChecked(),
            use_T=self.use_t_check.isChecked(),
            Rexp=self.Rexp if self.use_r_check.isChecked() else None,
            Texp=self.Texp if self.use_t_check.isChecked() else None,
            roughness_mode=self.rough_check.isChecked(),
            sigma=self.sigma_spin.value(),
            k_interface=self.interface_combo.currentData() if self.rough_check.isChecked() else None,
            Lc=self.lc_spin.value(),
            r_hemispherical=bool(self.r_geometry_combo.currentData()),
            t_hemispherical=bool(self.t_geometry_combo.currentData()),
            spread=self._spread_for_fit(),
            # Each only floats when its own box is enabled as well as ticked:
            # fitting a roughness with the roughness correction switched off
            # would optimize a number the solve never reads.
            fit_sigma=self.rough_check.isChecked() and self.fit_sigma_check.isChecked(),
            sigma_bounds=(self.sigma_lo_spin.value(), self.sigma_hi_spin.value()),
            fit_spread=(self._spread_for_fit() is not None
                        and self.fit_spread_check.isChecked()),
            spread_bounds=(self.spread_lo_spin.value(), self.spread_hi_spin.value()),
            global_search=self.global_search_check.isChecked(),
            r_error=self.r_error_input.error(),
            t_error=self.t_error_input.error(),
            use_A=self.use_a_check.isChecked(),
            Aexp=self.Aexp if self.use_a_check.isChecked() else None,
            a_kind=self.a_kind_combo.currentData(),
            a_error=self.a_error_input.error(),
        )

    def _run_configured(self, cfg, selected, settings, thick_before, rough_before):
        self.run_btn.setEnabled(False)
        self.run_btn.setText("Fitting...")
        try:
            runs = self._fit_each_file(cfg)
        except Exception as e:
            QMessageBox.critical(self, "Fit failed", str(e))
            return
        finally:
            self.run_btn.setEnabled(True)
            self.run_btn.setText("Run Fit")
        if not runs:
            return
        result = self._show_per_file(runs)
        self._show_fitted(runs)

        self.fit_result = result
        lines = [f"success={result.success}  cost={result.cost:.6g}"]
        for idx, val in result.fitted_thicknesses.items():
            side = result.at_bound.get(idx)
            flag = f"   <- on its {side}imum, the bracket set this" if side else ""
            lines.append(f"  layer[{idx}] {self.materials[idx]}: "
                          f"{nm_with_error(val, result.stat_errors.get(idx))} "
                          f"(was {self.base_thicknesses[idx]:.0f} nm, started from "
                          f"{result.x0.get(idx, float('nan')):.0f} nm){flag}")
        if result.fitted_sigma is not None:
            side = result.extra_at_bound.get("sigma")
            flag = f"   <- on its {side}imum, the bracket set this" if side else ""
            lines.append(f"  roughness σ: {result.fitted_sigma:.2f} nm "
                         f"(was {self.sigma_spin.value():.2f} nm){flag}")
        if result.fitted_spread_nm is not None:
            side = result.extra_at_bound.get("spread")
            flag = f"   <- on its {side}imum, the bracket set this" if side else ""
            lines.append(f"  thickness spread σ: {result.fitted_spread_nm:.2f} nm "
                         f"(was {self.spread_sigma_spin.value():.2f} nm){flag}")
        if result.fitted_sigma is not None or result.fitted_spread_nm is not None:
            lines.append(
                "A fitted roughness or spread is more sensitive to the optical "
                "constants than to the measurement: on a synthetic stack a 2% "
                "error in n moved σ four times further than 2% noise on R did. "
                "Read it as a property of this n,k as much as of the film, and "
                "check it against the cost landscape before quoting it.")
        # The other fringe orders, which is the thing a single number cannot
        # say. A reflectance that prefers 358 nm over 516 nm by a factor of
        # 1.7 in cost has not determined the thickness, and the way to know
        # that is to be shown what else fits.
        if getattr(result, "stat_errors", None):
            text = ("The ± is the one-sigma statistical error of the fit, "
                    + result.stat_basis + ".")
            chi = getattr(result, "chi2_reduced", float("nan"))
            if getattr(result, "weighted", False) and chi == chi and chi > 1.0:
                scaled = ", ".join(
                    f"[{i}] {nm_with_error(result.fitted_thicknesses[i], sd)}"
                    for i, sd in sorted(result.stat_errors_scaled.items())
                    if i in result.fitted_thicknesses)
                text += (f" The model does not fit within them (χ²/dof = {chi:.3g}), "
                         f"so the error it actually supports is larger by "
                         f"√(χ²/dof) = {chi ** 0.5:.3g}: {scaled}.")
            text += (" Statistical only: an error in the optical constants moves "
                     "the thickness too, and is not in this number.")
            lines.append(text)
        if getattr(result, "weighted", False):
            lines.append("Weighted by the stated errors (R "
                         + self.r_error_input.error().describe() + ", T "
                         + self.t_error_input.error().describe() + "): "
                         + describe_reduced_chi2(result.chi2_reduced))
        elif getattr(result, "weight_note", ""):
            lines.append("Not weighted: " + result.weight_note + ".")
        if result.alternatives:
            names = ", ".join(
                f"[{i}]" for i in sorted(result.fitted_thicknesses))
            best = result.cost if result.cost > 0 else float("nan")
            lines.append(
                "Other minima in the same brackets, searched whole. "
                + f"{names} = "
                + ";  ".join(
                    " / ".join(f"{v:.0f}" for v in point)
                    + f" nm, fitting {cost / best:.1f}x worse"
                    for point, cost in result.alternatives)
                + ".  A thickness the data prefers by less than about twice "
                  "the cost is not determined by this measurement.")
        elif result.searched_globally:
            lines.append(
                "The bracket was searched whole and holds one minimum, so the "
                "answer does not depend on the thickness it started from.")
        if result.bound_limited:
            lines.append(result.bound_warning(self.materials))

        applied = False
        if result.success and self.auto_apply_check.isChecked() and hasattr(self._host, "apply_fitted_thicknesses"):
            # What the stack kept, not what the fit found: a thickness cell
            # holds whole nanometers, so the two differ by up to half of one
            # and the dialog should show the figure being computed with.
            applied = (self._host.apply_fitted_thicknesses(
                result.fitted_thicknesses) or result.fitted_thicknesses)
            self.base_thicknesses = np.array(
                [applied.get(i, t) for i, t in enumerate(self.base_thicknesses)]
            )
            # the checklist shows each layer's thickness in brackets; leaving those
            # at the pre-fit values makes a second fit start from stale numbers
            self._refresh_layer_labels()
            # A fitted sigma or spread goes back into this dialog's own fields
            # first, so the stack and the dialog publish the same number and a
            # second run starts from the answer rather than from the guess.
            if result.fitted_sigma is not None:
                self.sigma_spin.setValue(float(result.fitted_sigma))
            if result.fitted_spread_nm is not None:
                self.spread_sigma_spin.setValue(float(result.fitted_spread_nm))
            if hasattr(self._host, "apply_fitted_roughness"):
                self._host.apply_fitted_roughness(
                    self.interface_combo.currentData() if self.rough_check.isChecked() else None,
                    self.sigma_spin.value(), self.lc_spin.value())
            if hasattr(self._host, "apply_fitted_spread"):
                spread = self._spread_for_fit()
                self._host.apply_fitted_spread(
                    spread.layer if spread is not None else None,
                    self.spread_sigma_spin.value() if spread is not None else 0.0)
            applied = True
        lines.append("(applied to stack and recomputed)" if applied
                     else "(NOT applied, checkbox off or fit failed)")
        self.result_label.setText("\n".join(lines))
        self._publish_result()

        self._push_history(
            "; ".join(f"[{i}] {v:.0f} nm" for i, v in sorted(result.fitted_thicknesses.items()))
            + (f", σ {result.fitted_sigma:.1f} nm" if result.fitted_sigma is not None else ""),
            result.lam, result.R_at_fit, result.T_at_fit, result.A_at_fit, settings,
            thick_before if applied else None, rough_before if applied else None,
            {i: v for i, v in result.fitted_thicknesses.items()})
        self.export_btn.setEnabled(True)
        if result.success and not applied:
            self._offer_to_apply(result)

    def _pairs(self):
        """
        [(label, Rexp, Texp)] to fit, one entry per imported file.

        With one file on each side this is the single fit it has always been.
        With several, the files are paired in the order they were imported,
        because that is the order they were measured in and nothing else in the
        file says which reflectance belongs to which transmittance. When one
        side has a single file and the other has several, the single one is used
        with each of them, which is what a shared reference measurement is.
        """
        use_r = self.use_r_check.isChecked() and self.Rexp is not None
        use_t = self.use_t_check.isChecked() and self.Texp is not None
        use_a = self.use_a_check.isChecked() and self.Aexp is not None
        r_list = (self.r_files or ([("reflectance", self.Rexp)] if use_r else [])) if use_r else []
        t_list = (self.t_files or ([("transmittance", self.Texp)] if use_t else [])) if use_t else []
        a_list = (self.a_files or [("absorbance", self.Aexp)]) if use_a else []
        count = max(len(r_list), len(t_list), len(a_list), 1)
        out = []
        for i in range(count):
            r_name, r_data = r_list[min(i, len(r_list) - 1)] if r_list else ("", None)
            t_name, t_data = t_list[min(i, len(t_list) - 1)] if t_list else ("", None)
            a_name, a_data = a_list[min(i, len(a_list) - 1)] if a_list else ("", None)
            label = " / ".join(dict.fromkeys(n for n in (r_name, t_name, a_name) if n))
            out.append((label or f"run {i + 1}", r_data, t_data, a_data))
        return out

    def _fit_each_file(self, cfg):
        """Run the fit once per file. Returns [(label, FitResult)]."""
        from dataclasses import replace as _replace

        runs = []
        for label, r_data, t_data, a_data in self._pairs():
            one = _replace(cfg, Rexp=r_data, Texp=t_data, Aexp=a_data)
            runs.append((label, run_fit(self.base_thicknesses, self.n, self.lam,
                                        one, n0=self.n0,
                                        is_front_glass=self.is_front_glass,
                                        d_front_nm=self.d_front_nm)))
        return runs

    def _show_per_file(self, runs):
        """
        Fill the per-file table and return the result to carry forward.

        The one carried forward is the first file's, so that the plot and the
        stack show a fit of something that was actually measured. The mean sits
        in the table beside it, where it belongs: it is a summary of several
        fits, not itself a fit of anything.
        """
        indices = sorted({i for _l, r in runs for i in r.fitted_thicknesses})
        if len(runs) < 2:
            self.per_file.setVisible(False)
            return runs[0][1]

        headers = (["File"] + [f"{self.materials[i]} (nm)" for i in indices]
                   + ["Cost", "Converged"])
        self.per_file.clear()
        self.per_file.setColumnCount(len(headers))
        self.per_file.setHorizontalHeaderLabels(headers)
        self.per_file.setRowCount(len(runs) + 1)
        for row, (label, res) in enumerate(runs):
            cells = ([label]
                     + [f"{res.fitted_thicknesses.get(i, float('nan')):.2f}"
                        for i in indices]
                     + [f"{res.cost:.4g}", "yes" if res.success else "no"])
            for col, text in enumerate(cells):
                self.per_file.setItem(row, col, QTableWidgetItem(text))

        summary = ["mean +/- sd"]
        for i in indices:
            values = np.array([r.fitted_thicknesses.get(i, np.nan) for _l, r in runs],
                              dtype=float)
            good = values[np.isfinite(values)]
            summary.append(f"{good.mean():.2f} +/- {good.std(ddof=1):.2f}"
                           if good.size > 1 else f"{good.mean():.2f}")
        summary += ["", f"{sum(1 for _l, r in runs if r.success)} of {len(runs)}"]
        for col, text in enumerate(summary):
            item = QTableWidgetItem(text)
            font = item.font()
            font.setBold(True)
            item.setFont(font)
            self.per_file.setItem(len(runs), col, item)
        fit_columns(self.per_file)
        self.per_file.setVisible(True)
        return runs[0][1]

    def _offer_to_apply(self, result):
        """
        Ask whether a fit run with auto-apply off should go to the stack anyway.

        Without this the numbers were reported and then quietly dropped. The
        checkbox is off for a reason, usually because the fit is being tried
        rather than trusted, so the answer must not be assumed either way: the
        result is on screen and the plot is drawn before the question is asked,
        so it can be looked at first. No is the default button, which keeps the
        unticked checkbox meaning what it says for anyone who presses Return.
        """
        parent = self._host
        if not hasattr(parent, "apply_fitted_thicknesses"):
            return
        moved = "\n".join(
            f"    [{idx}] {self.materials[idx]}:  "
            f"{self.base_thicknesses[idx]:.1f} -> {val:.1f} nm"
            for idx, val in sorted(result.fitted_thicknesses.items()))
        rough_line = ""
        if self.rough_check.isChecked() and self.sigma_spin.value() > 0:
            rough_line = (
                f"\n\nThe rough interface set here would go with them: "
                f"{self.interface_combo.currentText()}, "
                f"\u03c3 {self.sigma_spin.value():.0f} nm, "
                f"Lc {self.lc_spin.value():.0f} nm.")
        answer = QMessageBox.question(
            self, "Carry the fit to the stack?",
            f"The fit converged and the auto-apply box is off, so the stack "
            f"still holds its old thicknesses:\n\n{moved}{rough_line}\n\n"
            f"Write these into the Stack definition tab and recompute?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No)
        if answer != QMessageBox.StandardButton.Yes:
            self.result_label.setText(
                self.result_label.text()
                + "\n(left in this dialog; the stack was not changed)")
            self._publish_result()
            return

        # applied after all: Back must be able to undo it like an auto-applied fit
        if self.history:
            stack = getattr(parent, "last_stack", None) or {}
            self.history[-1]["thick_before"] = self.base_thicknesses.copy()
            self.history[-1]["rough_before"] = (
                stack.get("roughInterface"), float(stack.get("roughSigma", 0.0)),
                float(stack.get("roughLc", 50.0)))
        applied = (parent.apply_fitted_thicknesses(result.fitted_thicknesses)
                   or result.fitted_thicknesses)
        self.base_thicknesses = np.array(
            [applied.get(i, t)
             for i, t in enumerate(self.base_thicknesses)])
        self._refresh_layer_labels()
        if hasattr(parent, "apply_fitted_roughness"):
            parent.apply_fitted_roughness(
                self.interface_combo.currentData() if self.rough_check.isChecked() else None,
                self.sigma_spin.value(), self.lc_spin.value())
        self.result_label.setText(
            self.result_label.text().replace(
                "(NOT applied, checkbox off or fit failed)",
                "(applied to stack and recomputed, on request)"))
        self._publish_result()

    def _publish_result(self):
        """Put whatever the result label holds into the report window.

        The label is kept as the place the text is assembled, because three
        methods amend it by reading it back, and it is what the tests read.
        This is the only thing that shows it."""
        text = self.result_label.text().strip()
        if not text:
            return
        from .notation import richify_markup
        from .result_popup import report_window
        report_window(self, "_report_popup", "Thickness fit result",
                      richify_markup(text))

    def _open_landscape(self):
        """Cost surface of this fit: layer thicknesses against sigma."""
        if not self._has_data():
            QMessageBox.warning(self, "Data required",
                                "Import and enable R, T or A data before scanning.")
            return

        base = {f"d{row.index}": float(self.base_thicknesses[row.index])
                for row in self.layer_rows}
        base["sigma"] = self.sigma_spin.value()
        base["Lc"] = self.lc_spin.value()
        k_interface = self.interface_combo.currentData()

        def build(params):
            ths = self.base_thicknesses.copy()
            for row in self.layer_rows:
                ths[row.index] = params[f"d{row.index}"]
            sigma = float(params.get("sigma", 0.0))
            return run_tmm(self.n, ths, self.lam, n0=self.n0,
                           is_front_glass=self.is_front_glass,
                           d_front_nm=self.d_front_nm,
                           sigma=sigma,
                           k_interface=k_interface if sigma > 0 else None,
                           Lc=float(params.get("Lc", 50.0)),
                           compute_profile=False, incoherent=self.incoherent)

        def objective(params):
            res = build(params)
            err = 0.0
            if self.use_r_check.isChecked() and self.Rexp is not None:
                pred = np.interp(self.Rexp.lam, self.lam, res.R)
                err += float(np.mean((pred - self.Rexp.values) ** 2))
            if self.use_t_check.isChecked() and self.Texp is not None:
                pred = np.interp(self.Texp.lam, self.lam, res.T)
                err += float(np.mean((pred - self.Texp.values) ** 2))
            if self.use_a_check.isChecked() and self.Aexp is not None:
                from tmm.fitting import absorbance_model
                model = absorbance_model(res, self.a_kind_combo.currentData())
                pred = np.interp(self.Aexp.lam, self.lam, model)
                err += float(np.mean((pred - self.Aexp.values) ** 2))
            return np.sqrt(err)

        def extras(params):
            res = build(params)
            return {"mean R": float(np.mean(res.R)), "mean T": float(np.mean(res.T))}

        scan_params = []
        for row in self.layer_rows:
            scan_params.append(ScanParam(
                f"d{row.index}", f"d[{row.index}] {self.materials[row.index]}",
                float(self.base_thicknesses[row.index]),
                row.min_spin.value(), row.max_spin.value(), unit="nm"))
        scan_params.append(ScanParam("sigma", "roughness σ",
                                     self.sigma_spin.value(), 0.0, 200.0, unit="nm"))
        scan_params.append(ScanParam("Lc", "correlation length Lc",
                                     self.lc_spin.value(), 1.0, 1000.0, unit="nm"))

        dlg = LandscapeDialog("reflectance fit", scan_params, objective, base,
                              extras_fn=extras, parent=self._host or self)
        dlg.exec()

    def _refresh_layer_labels(self):
        """
        Rewrite the bracketed thickness shown on each checklist row. The min and max
        are deliberately left alone.

        An earlier version re-centered the bracket on the fitted value here, on the
        reasoning that a repeat fit should start where the last one landed. That
        made repeat fits walk instead of converge. If a fit stops on a bound, which
        happens whenever a layer is poorly determined by reflectance alone,
        re-centring reopens the bracket 1.5 times wider on the side the optimizer
        was already pushing toward, so the next fit runs to the new bound and the
        one after that goes further still, each step dragging the other fitted
        thicknesses with it while the cost falls the whole way, so nothing looks
        wrong.

        It also silently overwrote brackets the user had typed, including on rows
        that were not part of the fit. The bracket is an input, so it stays an
        input; use "Reset brackets" to recentre it deliberately.
        """
        for row in self.layer_rows:
            th = float(self.base_thicknesses[row.index])
            row.checkbox.setText(f"[{row.index}] {self.materials[row.index]} ({th:.0f} nm)")

    def _screen_devices(self, use_r: bool, use_t: bool, use_a: bool = False):
        """The imported R and T as the device dicts the material screen takes:
        one per imported file, T interpolated onto the wavelengths of R when both
        were imported (files of R and T are paired by position when there are as
        many of each, otherwise every R file is paired with the averaged T)."""
        def files(single, listed, prefix):
            if listed:
                return list(listed)
            return [(prefix, single)] if single is not None else []
        r_files = files(self.Rexp, self.r_files, "R") if use_r else []
        t_files = files(self.Texp, self.t_files, "T") if use_t else []
        devices = []
        if r_files:
            for i, (name, rdat) in enumerate(r_files):
                t_meas = None
                if t_files:
                    tdat = t_files[i][1] if len(t_files) == len(r_files) else self.Texp
                    t_meas = np.interp(rdat.lam, tdat.lam, tdat.values)
                devices.append({"label": str(name), "wl": np.asarray(rdat.lam, float),
                                "r_meas": np.asarray(rdat.values, float), "t_meas": t_meas})
        else:
            for name, tdat in t_files:
                devices.append({"label": str(name), "wl": np.asarray(tdat.lam, float),
                                "r_meas": None, "t_meas": np.asarray(tdat.values, float)})
        # the absorbance (2026-11-01): on the wavelengths of the R or T it goes
        # with, or one device per absorbance file when it is fitted alone
        a_files = files(self.Aexp, self.a_files, "A") if use_a else []
        if a_files and devices:
            for i, dev in enumerate(devices):
                adat = a_files[i][1] if len(a_files) == len(devices) else self.Aexp
                dev["a_meas"] = np.interp(dev["wl"], adat.lam, adat.values)
        elif a_files:
            for name, adat in a_files:
                devices.append({"label": str(name), "wl": np.asarray(adat.lam, float),
                                "r_meas": None, "t_meas": None,
                                "a_meas": np.asarray(adat.values, float)})
        return devices

    def _open_material_screen(self):
        """Rank n,k sets for one layer by the R or T match, as on the IQE tab."""
        use_r = self.use_r_check.isChecked() and self.Rexp is not None
        use_t = self.use_t_check.isChecked() and self.Texp is not None
        use_a = self.use_a_check.isChecked() and self.Aexp is not None
        if not (use_r or use_t or use_a):
            QMessageBox.warning(self, "Data required",
                                "Import and enable R, T or A experimental data first.")
            return
        db = getattr(self._host, "db", None)
        if db is None or not self.layer_rows:
            QMessageBox.information(self, "Not available",
                                    "This window has no material database to try.")
            return
        from .material_screen_dialog import MaterialScreenDialog
        rows = {row.index: row for row in self.layer_rows}
        ticked = {row.index: (row.min_spin.value(), row.max_spin.value())
                  for row in self.layer_rows if row.checkbox.isChecked()}
        thick = self.base_thicknesses

        def bounds_for(idx):
            row = rows.get(idx)
            if row is not None and row.max_spin.value() > row.min_spin.value():
                return row.min_spin.value(), row.max_spin.value()
            return 0.5 * float(thick[idx]), 1.5 * float(thick[idx])

        rough_on = self.rough_check.isChecked()
        fit_kwargs = dict(
            lam=self.lam, fit_target=(("R" if use_r else "") + ("T" if use_t else "")
                                      + ("A" if use_a else "")),
            n0=self.n0, is_front_glass=self.is_front_glass, d_front_nm=self.d_front_nm,
            sigma=self.sigma_spin.value() if rough_on else 0.0,
            k_interface=self.interface_combo.currentData() if rough_on else None,
            Lc=self.lc_spin.value(),
            r_hemispherical=bool(self.r_geometry_combo.currentData()),
            t_hemispherical=bool(self.t_geometry_combo.currentData()),
            incoherent=self.incoherent, r_error=self.r_error_input.error(),
            t_error=self.t_error_input.error(),
            a_kind=self.a_kind_combo.currentData(), a_error=self.a_error_input.error())
        active = next(iter(ticked), self.layer_rows[0].index)
        MaterialScreenDialog(self._screen_devices(use_r, use_t, use_a), db=db,
                             layers=self.materials, thicknesses=thick, active_layer=active,
                             ticked=ticked, bounds_for=bounds_for, fit_kwargs=fit_kwargs,
                             apply_fn=self._apply_screened_material,
                             parent=self._host or self).exec()

    def _apply_screened_material(self, index: int, material: str, thickness_nm: float):
        applier = getattr(self._host, "apply_layer_material", None)
        if applier is None:
            QMessageBox.information(self, "Not available",
                                    "This window cannot write to the stack.")
            return
        applier(index, material, thickness_nm)
        # the Fit R / T page rebuilds itself from the stack once control returns
        page = getattr(self._host, "fit_page", None)
        if page is not None:
            # rebuilt for the new material, then the fit drawn in it (2026-10-26)
            def show():
                page.sync()
                if page.dialog is not None:
                    page.dialog.show_model_fit(
                        f"{material}, {thickness_nm:.0f} nm (Try other materials)")
            QTimer.singleShot(0, show)
        # (2026-11-28) Writing to the stack rebuilds the Fit R / T page, which
        # deletes this dialog and its widgets: touching result_label then raised
        # "libshiboken: Internal C++ object (QLabel) already deleted".
        from shiboken6 import isValid
        if isValid(self) and isValid(self.result_label):
            self.result_label.setText(
                f"[{index}] is now {material} at {thickness_nm:.0f} nm in the Stack tab.")

    # -- fit history (2026-10-26) ------------------------------------------

    def _fit_settings(self) -> dict:
        """Everything a fit is run with, so Back can put it back."""
        return {
            "layers": {row.index: (self.materials[row.index], row.checkbox.isChecked(),
                                   row.min_spin.value(), row.max_spin.value())
                       for row in self.layer_rows},
            "rough": self.rough_check.isChecked(),
            "interface": self.interface_combo.currentIndex(),
            "sigma": self.sigma_spin.value(), "lc": self.lc_spin.value(),
            "fit_sigma": self.fit_sigma_check.isChecked(),
            "sigma_lo": self.sigma_lo_spin.value(), "sigma_hi": self.sigma_hi_spin.value(),
            "spread": self.spread_check.isChecked(),
            "spread_layer": self.spread_layer_combo.currentIndex(),
            "spread_sigma": self.spread_sigma_spin.value(),
            "fit_spread": self.fit_spread_check.isChecked(),
            "spread_lo": self.spread_lo_spin.value(), "spread_hi": self.spread_hi_spin.value(),
            "use_r": self.use_r_check.isChecked(), "use_t": self.use_t_check.isChecked(),
            "use_a": self.use_a_check.isChecked(), "a_kind": self.a_kind_combo.currentIndex(),
            "global_search": self.global_search_check.isChecked(),
        }

    def _apply_fit_settings(self, s: dict) -> None:
        for row in self.layer_rows:
            old = (s.get("layers") or {}).get(row.index)
            if old is None or old[0] != self.materials[row.index]:
                continue
            _, checked, lo_v, hi_v = old
            row.min_spin.setValue(lo_v)
            row.max_spin.setValue(hi_v)
            row.checkbox.setChecked(checked)
        self.rough_check.setChecked(s["rough"])
        self.interface_combo.setCurrentIndex(s["interface"])
        self.sigma_spin.setValue(s["sigma"])
        self.lc_spin.setValue(s["lc"])
        self.sigma_lo_spin.setValue(s["sigma_lo"])
        self.sigma_hi_spin.setValue(s["sigma_hi"])
        self.fit_sigma_check.setChecked(s["fit_sigma"])
        self.spread_check.setChecked(s["spread"])
        self.spread_layer_combo.setCurrentIndex(s["spread_layer"])
        self.spread_sigma_spin.setValue(s["spread_sigma"])
        self.spread_lo_spin.setValue(s["spread_lo"])
        self.spread_hi_spin.setValue(s["spread_hi"])
        self.fit_spread_check.setChecked(s["fit_spread"])
        self.use_r_check.setChecked(s["use_r"] and self.Rexp is not None)
        self.use_t_check.setChecked(s["use_t"] and self.Texp is not None)
        self.use_a_check.setChecked(s["use_a"] and self.Aexp is not None)
        self.a_kind_combo.setCurrentIndex(s["a_kind"])
        self.global_search_check.setChecked(s["global_search"])
        self._enforce_layer_cap()

    def _push_history(self, label, lam, R, T, A, settings, thick_before=None,
                      rough_before=None, fitted=None):
        self._fit_counter += 1
        self.history.append({
            "index": self._fit_counter - 1, "label": f"fit {self._fit_counter}: {label}",
            "lam": np.asarray(lam), "R": R, "T": T, "A": A,
            "a_kind": self.a_kind_combo.currentData(), "settings": settings,
            "thick_before": thick_before, "rough_before": rough_before,
            "fitted": fitted or {}})
        self.back_btn.setEnabled(True)
        self._plot_current()

    def _plot_current(self):
        """The measurements, the newest fit, and up to three before it."""
        if not hasattr(self, "plot"):
            return
        cur = self.history[-1] if self.history else None
        kind = self.a_kind_combo.currentData()
        r_err, t_err = self.r_error_input.error(), self.t_error_input.error()
        a_err = self.a_error_input.error()

        def same_kind(entry):
            return dict(entry, A=entry["A"] if entry.get("a_kind") == kind else None)

        previous = [same_kind(e) for e in self.history[-4:-1]]

        def shown(key, fitted):
            """The whole file when there is one, else the fitted copy."""
            if fitted is None:
                return None
            files = self.raw.get(key) or []
            return files[0][1] if files else fitted

        R_d, T_d, A_d = shown("R", self.Rexp), shown("T", self.Texp), shown("A", self.Aexp)
        self.plot.plot(
            cur["lam"] if cur else self.lam,
            cur["R"] if cur else None, cur["T"] if cur else None,
            Rexp=(R_d.lam, R_d.values) if R_d else None,
            Texp=(T_d.lam, T_d.values) if T_d else None,
            r_sigma=(r_err.sigma(R_d.values) if R_d and r_err.enabled else None),
            t_sigma=(t_err.sigma(T_d.values) if T_d and t_err.enabled else None),
            A=(same_kind(cur)["A"] if cur else None),
            Aexp=(A_d.lam, A_d.values) if A_d else None,
            a_sigma=(a_err.sigma(A_d.values) if A_d and a_err.enabled else None),
            a_name="A" if kind == "absorptance" else "OD",
            previous=previous,
            fit_index=cur["index"] if cur else None,
            fit_label=cur["label"] if cur else "fit",
            fit_range=(float(np.min(self.lam)), float(np.max(self.lam))),
            range_note=self.range_note([d for d in (R_d, T_d, A_d) if d is not None]))

    def range_note(self, shown) -> str:
        """
        Why the fit stops short of the data, or "" when it does not.

        Herman, 2026-11-11: the spectra looked cut at the limits of the stack's
        n,k. They were: the stack is solved over the Stack tab's range, narrowed
        to the data of every layer that is not extended past it (metals and
        transparent conductors, MaterialDatabase.range_nm), and the files were
        trimmed to that on import. The data are now drawn whole, and this names
        what stops the fit.
        """
        if not shown:
            return ""
        lo, hi = float(np.min(self.lam)), float(np.max(self.lam))
        d_lo = min(float(np.min(d.lam)) for d in shown)
        d_hi = max(float(np.max(d.lam)) for d in shown)
        step = float(np.median(np.diff(self.lam))) if np.size(self.lam) > 1 else 1.0
        if d_lo >= lo - step and d_hi <= hi + step:
            return ""
        db = getattr(self._host, "db", None)
        limits = []
        if db is not None:
            for name in dict.fromkeys(self.materials):
                try:
                    if db.extends(name):
                        continue
                    c_lo, c_hi = db.coverage_nm(name)
                except Exception:
                    continue
                if ((d_lo < lo - step and c_lo >= lo - step)
                        or (d_hi > hi + step and c_hi <= hi + step)):
                    limits.append(f"{name} ({c_lo:.0f}-{c_hi:.0f} nm)")
        why = ("by the n,k data of " + ", ".join(limits) if limits
               else "by the wavelength range set on the Stack definition tab")
        return (f"Data {d_lo:.0f}-{d_hi:.0f} nm; fitted over {lo:.0f}-{hi:.0f} nm only "
                f"(shaded part not fitted), limited {why}.")

    def _show_fitted(self, runs):
        """
        Each fitted layer's thickness in its own row, beside its brackets, as on
        the IQE tab (Herman, 2026-11-11: "both should look identical"). The
        column was there and never filled. One file: the value with its error;
        several: the range across them, the per-file numbers being in the table.
        """
        for row in self.layer_rows:
            values = [r.fitted_thicknesses[row.index] for _l, r in runs
                      if row.index in r.fitted_thicknesses]
            if not values:
                row.set_fitted("")
                continue
            hit = any(r.at_bound.get(row.index) for _l, r in runs)
            if len(values) == 1:
                one = next(r for _l, r in runs if row.index in r.fitted_thicknesses)
                text = nm_with_error(values[0], one.stat_errors.get(row.index))
            else:
                lo, hi = min(values), max(values)
                text = f"{lo:.0f}-{hi:.0f} nm" if round(hi) != round(lo) else f"{lo:.0f} nm"
            row.set_fitted(text, hit)

    def go_back(self):
        """Delete the newest fit, put the stack back as it was before it, and
        return to the fit before it with the settings that fit was run with."""
        if not self.history:
            return
        gone = self.history.pop()
        host = self._host
        if gone.get("thick_before") is not None and hasattr(host, "apply_fitted_thicknesses"):
            before = {i: float(gone["thick_before"][i]) for i in gone["fitted"]}
            applied = host.apply_fitted_thicknesses(before) or before
            self.base_thicknesses = np.array(
                [applied.get(i, t) for i, t in enumerate(self.base_thicknesses)])
            self._refresh_layer_labels()
            if gone.get("rough_before") is not None and hasattr(host, "apply_fitted_roughness"):
                host.apply_fitted_roughness(*gone["rough_before"])
        self._apply_fit_settings(self.history[-1]["settings"] if self.history
                                 else gone["settings"])
        self.back_btn.setEnabled(bool(self.history))
        self.fit_result = None
        shown = self.history[-1].get("fitted", {}) if self.history else {}
        for row in self.layer_rows:
            v = shown.get(row.index)
            row.set_fitted("" if v is None else f"{v:.0f} nm")
        self._plot_current()

    def show_model_fit(self, label: str):
        """Draw the stack as it now stands against the measurements, as a fit
        entry: what Try other materials wrote into the stack, shown here."""
        if not self._has_data():
            return
        cfg = self._config([])
        result = solve_trial(np.zeros(0), self.base_thicknesses, [], self.n, self.lam,
                             cfg, self.n0, self.is_front_glass, self.d_front_nm)
        from tmm.fitting import absorbance_model
        A = (absorbance_model(result, cfg.a_kind, cfg.r_hemispherical, cfg.t_hemispherical)
             if self.Aexp is not None else None)
        self._push_history(label, self.lam, result.R, result.T, A, self._fit_settings())

    def _reset_bounds(self):
        """Recentre every bracket on its layer's current thickness, on request."""
        for row in self.layer_rows:
            th = float(self.base_thicknesses[row.index])
            row.min_spin.setValue(max(th * 0.5, 0.0))
            row.max_spin.setValue(th * 1.5 if th > 0 else 100.0)
        self.result_label.setText(
            "Brackets reset to the current thickness of each layer, plus and minus 50%.")
        self._publish_result()

    def _open_export_dialog(self):
        if self.fit_result is None:
            return
        result = self.fit_result
        columns = {
            "Total reflectance (fitted model)": result.R_at_fit,
            "Total transmittance (fitted model)": result.T_at_fit,
            "Total absorptance (fitted model)": 1 - result.R_at_fit - result.T_at_fit,
        }
        if self.Rexp is not None:
            columns["Total reflectance (measured)"] = np.interp(
                result.lam, self.Rexp.lam, self.Rexp.values)
            columns["Reflectance residual (model minus measured)"] = (
                result.R_at_fit - np.interp(result.lam, self.Rexp.lam, self.Rexp.values))
        if self.Texp is not None:
            columns["Total transmittance (measured)"] = np.interp(
                result.lam, self.Texp.lam, self.Texp.values)
        header_notes = [
            f"Fit converged: {result.success}",
            f"Final cost (sum of squared residuals): {result.cost:.6g}",
            "Fitted thicknesses (nm): " + ", ".join(
                f"[{i}] {self.materials[i]} = {v:.3f}"
                + (f" (on its {result.at_bound[i]}imum)" if i in result.at_bound else "")
                for i, v in result.fitted_thicknesses.items()),
        ]
        if result.bound_limited:
            header_notes.append(result.bound_warning(self.materials))
        if self.rough_check.isChecked() and self.sigma_spin.value() > 0:
            k = self.interface_combo.currentData()
            name = (f"{self.materials[k]}-{self.materials[k+1]}"
                    if k is not None and k + 1 < len(self.materials) else "?")
            header_notes.append(
                f"Rough interface: {name} (index {k}), "
                f"sigma = {self.sigma_spin.value():.0f} nm, "
                f"Lc = {self.lc_spin.value():.0f} nm")
        else:
            header_notes.append("Rough interface: none, every interface is smooth")

        dlg = ExportDataDialog(result.lam, columns, parent=self, title="Export fit data",
                               notes=header_notes)
        dlg.exec()

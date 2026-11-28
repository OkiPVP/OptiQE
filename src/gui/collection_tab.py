"""
IQE / collection-efficiency tab.

Joins the two halves of the workflow that used to live in separate tools:

    EQE .log --> RS column --> TMM thickness fit --> Tf(lambda)
             \\-> EQE column ------------------------> IQE = EQE / [(1-R-T)*Tf]
                                                          |
                               strong / weak / Urbach fits +

One .log file per device supplies both the reflectance the optical model is
fitted to and the EQE the collection analysis consumes, so the optical and the
electrical halves are guaranteed to describe the same measurement.

The layer stack comes from the Stack definition tab (same pattern as SweepTab), so
the absorber material used for alpha is by construction the same one used for
Tf. That was the other silent inconsistency in the standalone script, where
alpha came from a separate nk text file with hardcoded column numbers.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGroupBox, QLabel,
    QPushButton, QCheckBox, QComboBox, QDoubleSpinBox, QTableWidget,
    QTableWidgetItem, QFileDialog, QMessageBox, QScrollArea,
    QApplication, QProgressBar, QAbstractItemView, QFrame, QSizePolicy,
)

from tmm import provenance
from tmm.bandgap import HC_EV_NM
from tmm.collection import (COMMON_PREFIX, HAND_SET_PREFIX, analyze_measurement,
                            apply_common_windows, as_fraction, common_windows)
from tmm.fitting import MAX_FIT_LAYERS
from tmm.io_utils import Spectrum, import_iqe_log_columns, import_xy_file
from tmm.stack import roughness_applies_to_front_stack

from .clipboard import copy_button, rows_text
from .export_dialog import ExportDataDialog
from tmm.measurement_error import MeasurementError
from .error_input import ErrorInput
from .fit_dialog import (GEOMETRY_TIP, LayerCheckRow, LayerRowHeader,
                         measured_as_combo)
from .import_dialog import SpectrumImportDialog
from .scroll_guard import harden_focus
from .theme import (compact_combo, empty_message, fit_columns, muted,
                    run_action, style_result_table)
from .plot_canvas import CollectionPlot, MeasurementPreviewPlot, PlotPanel
from .bandgap_dialog import BandgapAlignDialog
from .sigma_scan_dialog import SigmaScanDialog
from .uncertainty_dialog import UncertaintyDialog
from .i18n import skip
from .flow_layout import stacking_columns, wrapping_row
from .notation import (CSV_ENCODING, InfoDot, nm_with_error, RichTextCheckBox, SymbolLabel,
                       fmt_value, set_tip, tip_html)
from .rich_combo import RichComboBox


def _row_holder(parent_layout, row_layout) -> QWidget:
    """Put a row layout on a widget of its own, so the row can be hidden whole
    (Basic mode, 2026-11-25), and add it to `parent_layout`."""
    holder = QWidget()
    row_layout.setContentsMargins(0, 0, 0, 0)
    holder.setLayout(row_layout)
    parent_layout.addWidget(holder)
    return holder

# Anything the spectrum reader can open. The .log format keeps its own entry so
# the file dialog opens on it by default, since it is still the common case.
MEASUREMENT_FILTER = (
    "Measurement files (*.log *.dat *.csv *.txt *.tsv *.asc);;"
    "Instrument logs (*.log);;All files (*)"
)


def _refine_of(devices, label: str) -> int:
    """How many points per measured point the device behind a result carries."""
    for device in devices:
        if device.label == label:
            return int(getattr(device, "refine", 1))
    return 1


def _refine_grid(wl, eqe, r, factor: int):
    """
    Put `factor - 1` interpolated points between every pair the instrument
    measured.

    The EQE is interpolated between the logarithms of its values rather than
    between the values. In the sub-gap tail the EQE is an exponential in photon
    energy, which is the whole content of an Urbach fit, and a straight line
    drawn between two points of an exponential lies above it: interpolating
    linearly would bend the tail and bias the energy read off its slope.
    Log-linear interpolation is exact there and second-order accurate
    everywhere else. Non-positive values, which is noise below the floor, fall
    back to linear because their logarithm does not exist.

    A reflectance is not an exponential and is interpolated linearly.
    """
    import numpy as _np

    wl = _np.asarray(wl, float)
    order = _np.argsort(wl)
    wl, eqe = wl[order], _np.asarray(eqe, float)[order]
    fine = _np.interp(_np.linspace(0.0, wl.size - 1.0, (wl.size - 1) * factor + 1),
                      _np.arange(wl.size, dtype=float), wl)
    positive = eqe > 0
    if positive.all():
        out_eqe = _np.exp(_np.interp(fine, wl, _np.log(eqe)))
    else:
        out_eqe = _np.interp(fine, wl, eqe)
        if positive.sum() > 2:
            # the part that has a logarithm gets the exact treatment anyway
            lo, hi = wl[positive].min(), wl[positive].max()
            span = (fine >= lo) & (fine <= hi)
            out_eqe[span] = _np.exp(_np.interp(fine[span], wl[positive],
                                               _np.log(eqe[positive])))
    out_r = None if r is None else _np.interp(fine, wl, _np.asarray(r, float)[order])

    # Put the measurement back exactly where it was. Every factor-th point of
    # the new grid is one the instrument actually reported, and interpolating
    # it through a logarithm and back returns it to within round-off rather
    # than to itself. Round-off is harmless here and the guarantee is not: a
    # reader comparing an export against the instrument file should find the
    # measured rows identical, with the invented ones between them.
    fine[::factor] = wl
    out_eqe[::factor] = eqe
    if out_r is not None:
        out_r[::factor] = _np.asarray(r, float)[order]
    return fine, out_eqe, out_r


@dataclass
class DeviceInput:
    """
    One device's measured spectra, wherever they came from.

    The tool began by reading EQE and reflectance out of a single instrument .log,
    which guarantees the optical and electrical halves describe the same
    measurement. That guarantee is worth keeping as the default, so `r` stays None
    when the reflectance is a column of the EQE file and is filled in only when
    the user deliberately attaches a separate file. `r_label` records which,
    so the table can say so rather than leaving it to be assumed.
    """
    label: str
    path: Path
    eqe: Spectrum | None = None          # None means "read the named column from path"
    r: Spectrum | None = None            # None means "same file" or "model", per the tab
    t: Spectrum | None = None
    notes: list = field(default_factory=list)
    #: How many points to put where the instrument measured one. 1 is the
    #: measurement as it came. See CollectionTab.toggle_refine for what this
    #: can and cannot do.
    refine: int = 1

    @property
    def eqe_label(self) -> str:
        return self.eqe.column_name if self.eqe is not None else "EQE column"

    @property
    def is_log(self) -> bool:
        """
        Whether this device's spectra come from an instrument .log read by
        column name.

        A .log opened through the column picker is not one for these purposes:
        its EQE arrived as an explicit column choice and there is no second
        column waiting to be named a reflectance, so the reflectance-column
        setting does not apply to it either.
        """
        return self.eqe is None and self.path.suffix.lower() == ".log"

    def r_label(self, fallback: str) -> str:
        """
        What the Reflectance cell should say.

        The fallback used to be the .log column name for every device, which was
        a lie for anything else: a two-column .dat carries no reflectance at
        all, and the table said "RS" over it. Now a device that is not a .log
        says either the name of the file its R was attached from or that there
        is none.
        """
        if self.r is not None:
            return Path(self.r.source).name
        return fallback if self.is_log else "(none, modeled)"

    def t_label(self, fallback: str) -> str:
        if self.t is not None:
            return Path(self.t.source).name
        return fallback

# The two abscissae are adjacent on purpose. Reading fC(0) against alpha^-1 and
# against <x> in neighboring columns is the whole point of computing both: the
# gap between them is how much the semi-infinite Beer-Lambert approximation is
# worth on this device.
#: What a value that stopped on its own bracket is drawn in. Chosen to
#: stay legible on both themes rather than to be the brightest red
#: available: it marks a number to look at, not an error.
BOUND_COLOUR = QColor("#c0392b")

# "Fitted thicknesses (nm)" was dropped in 5.3: every fitted value now appears
# in the Fit value column of the layers-to-fit list, beside the bracket that
# produced it, which is where it is read. A summary cell holding "[1] 118, [3]
# 250" was the same information at one remove and cost a column of a table that
# already has seventeen.
SUMMARY_COLUMNS = [
    "Device", "Thickness (nm)",
    "fC(0) vs α⁻¹", "fC(0) vs ⟨x⟩", "fC(0) stat", "fC(0) syst", "fC(0) syst vs ⟨x⟩",
    "fC'(0) vs α⁻¹ (nm⁻¹)", "fC'(0) vs ⟨x⟩ (nm⁻¹)", "R² strong",
    "Average fC", "Weak-fit slope (nm)", "R² weak", "f_path", "A_par low α",
    "Eg,PV (eV)", "mean A_par",
    "Urbach (meV)", "R² Urbach", "R fit cost",
    "Performance",
]

#: The results the tab is run for, set in bold in the table.
RESULT_COLUMNS = ("fC(0) vs α⁻¹", "Average fC", "f_path")

# Eighteen columns of full names do not fit any window, and a results table you
# have to scroll sideways is a table you cannot read across, which for these
# columns is the whole point: fC(0) against one abscissa next to fC(0) against
# the other. So the header carries a short form and the full name with its unit
# lives in the tooltip. The keys above are unchanged, because they are what the
# exported CSV is headed with and what a saved file has to keep matching.
SUMMARY_HEADERS = {
    "Device": ("Device", "Device label, from the EQE file name"),
    "Thickness (nm)": ("d (nm)", "Absorber thickness, fitted if fitting is on"),
    "fC(0) vs α⁻¹": ("fC(0) α⁻¹", "Collection efficiency at the front face, from the "
                                  "fit against α⁻¹. The reported value."),
    "fC(0) vs ⟨x⟩": ("fC(0) ⟨x⟩", "The same fit against ⟨x⟩, the first moment of the "
                                  "generation profile, which is the variable the "
                                  "expansion is linear in. For comparison."),
    "fC(0) stat": ("stat", "Regression standard error of the intercept inside the "
                           "chosen window"),
    "fC(0) syst": ("syst α⁻¹", "Half the spread of fC(0) over every window that fits "
                               "statistically as well, against α⁻¹"),
    "fC(0) syst vs ⟨x⟩": ("syst ⟨x⟩", "The same systematic term for the ⟨x⟩ fit"),
    "fC'(0) vs α⁻¹ (nm⁻¹)": ("fC'(0) α⁻¹ (nm⁻¹)",
                                  "Slope of the collection efficiency with depth, "
                                  "against α⁻¹. fC is a fraction and the depth is in "
                                  "nm, so the slope is per nm."),
    "fC'(0) vs ⟨x⟩ (nm⁻¹)": ("fC'(0) ⟨x⟩ (nm⁻¹)",
                                  "The same slope against ⟨x⟩. It inherits the nk "
                                  "table's calibration error where fC(0) does not."),
    "R² strong": ("R² str", "R² of the strong-absorption fit. Reported, never used to "
                            "choose between windows."),
    "Average fC": ("⟨fC⟩", "Average collection efficiency over the absorber, "
                           "from the weakly absorbed tail: the slope of the EQE "
                           "against α, through the origin, divided by the slope "
                           "of 1 - R - T against α. Dimensionless. Up to 5.5 "
                           "the EQE slope was divided by d alone, which put the "
                           "light-path enhancement f_path into ⟨fC⟩."),
    "Weak-fit slope (nm)": ("slope (nm)", "The slope of the EQE against α in the "
                                          "weakly absorbed tail, fitted through "
                                          "the origin: f_path·⟨fC⟩·d, in "
                                          "nanometers."),
    "R² weak": ("R² weak", "R² of the EQE line in the weak-absorption fit"),
    "f_path": ("f_path", "Light-path enhancement of the stack: the slope of "
                         "1 - R - T against α in the weakly absorbed tail, "
                         "divided by the absorber thickness. Must be positive."),
    "A_par low α": ("A_par (low α)", "Mean parasitic absorptance where absorption "
                                     "is weak: the intercept of the 1 - R - T line "
                                     "at α = 0. Must be positive; a negative value "
                                     "means the window, the optical constants or "
                                     "the model are wrong for this sample."),
    "Eg,PV (eV)": ("Eg,PV (eV)", "Photovoltaic bandgap from the EQE edge"),
    "mean A_par": ("A_par", "Mean parasitic absorptance: every layer except the "
                            "absorber, including any scattered component"),
    "Urbach (meV)": ("EU (meV)", "Urbach energy from the sub-gap tail"),
    "R² Urbach": ("R² EU", "R² of the Urbach fit"),
    "R fit cost": ("fit cost", "Residual of the thickness fit against the measured "
                               "spectra"),
    "Performance": ("Verdict", "Traffic light over fC(0), fC'(0) and the Urbach energy"),
}


def _named_gap_ev(material: str):
    """The gap a material carries in its own name, in eV, or None.

    The library names a column "Formula [1.58] (Author Year)", and that bracket
    is the E04 gap: the energy where absorption reaches 1e4 per cm. It is not
    the Tauc gap, and printing the two next to each other without saying so is
    how one material came to appear to have two band gaps.
    """
    import re
    m = re.search(r"\[\s*(\d(?:\.\d+)?)\s*\]", str(material or ""))
    if not m:
        return None
    try:
        value = float(m.group(1))
    except ValueError:
        return None
    # a plausible photovoltaic gap, so a bracket holding something else (a
    # thickness, a percentage) is not read as one
    return value if 0.3 <= value <= 5.0 else None


class CollectionTab(QWidget):
    def __init__(self, get_stack_fn, is_front_glass_fn, db,
                 on_absorber_material_changed=None, parent=None):
        super().__init__(parent)
        self.get_stack_fn = get_stack_fn
        self.is_front_glass_fn = is_front_glass_fn
        self.db = db
        self.on_absorber_material_changed = on_absorber_material_changed

        self.devices: list[DeviceInput] = []
        self.transmission_path: Path | None = None
        self.results: list = []
        self.layer_rows: list[LayerCheckRow] = []
        #: material name -> (text, hit a bracket), so a fitted thickness
        #: survives refresh_stack rebuilding every row. See
        #: _restore_fitted_on_rows.
        self._fitted_by_material: dict = {}
        #: material -> (min, max) the user set by hand. See _remember_bounds.
        self._layer_bounds: dict[str, tuple[float, float]] = {}

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        outer.addWidget(scroll)
        self._scroll = scroll
        content = QWidget()
        scroll.setWidget(content)
        layout = QVBoxLayout(content)

        # --- devices -------------------------------------------------------
        #
        # Two columns. On the left the buttons and the list, which is what it
        # always was; on the right a plot of everything loaded so far. A file
        # name in a table is not evidence that the file was read the way it was
        # meant to be, and the three failures this catches, a reflectance column
        # picked wrong, a spectrum in percent beside one in fractions, and an
        # attached file that does not span the EQE, all used to surface much
        # later as an IQE that made no sense.
        files_box = QGroupBox("Measurements")
        # the plot goes under the list on a narrow screen (2026-10-26)
        files_columns = stacking_columns(QVBoxLayout(files_box), spacing=10)
        files_layout = QVBoxLayout()
        files_columns.addLayout(files_layout, 3)
        btn_row = wrapping_row(files_layout)
        self.add_files_btn = QPushButton("Add EQE files...")
        self.add_files_btn.clicked.connect(self.add_files)
        set_tip(self.add_files_btn,
                "Instrument .log files are read directly. Any other delimited file "
                "opens a column picker, so a two-column .dat, a .csv with a photon "
                "energy axis, or an EQE in percent can be used just as well.")
        self.attach_r_btn = QPushButton("Attach R to selected...")
        self.attach_r_btn.clicked.connect(lambda: self.attach_spectrum("reflectance"))
        set_tip(self.attach_r_btn,
                "Use a reflectance measured in a separate file for the selected "
                "device(s), instead of a column of its EQE file.")
        self.attach_t_btn = QPushButton("Attach T to selected...")
        self.attach_t_btn.setToolTip("Attach a measured transmittance file to the device(s) selected in the list.")
        self.attach_t_btn.clicked.connect(lambda: self.attach_spectrum("transmittance"))
        self.detach_btn = QPushButton("Detach R and T")
        self.detach_btn.clicked.connect(self.detach_spectra)
        set_tip(self.detach_btn,
                "Go back to taking R and T from the settings below rather than from "
                "files attached to individual devices.")
        # The "Interpolate x2" button is gone (Herman, 2026-11-25). It added
        # points, not information, and the fits it could help were only the
        # hand-set windows. toggle_refine stays, so a session saved with a
        # refined device still opens on the grid it was analyzed on.
        self.clear_files_btn = QPushButton("Clear")
        self.clear_files_btn.setToolTip("Remove every loaded measurement from this tab.")
        self.clear_files_btn.clicked.connect(self.clear_files)
        for btn in (self.add_files_btn, self.attach_r_btn, self.attach_t_btn,
                    self.detach_btn, self.clear_files_btn):
            btn_row.addWidget(btn)
        btn_row.addStretch(1)

        # How well each loaded spectrum is known, directly under the buttons
        # that load it, because it is a property of the measurement and not of
        # any analysis. These weight the thickness fit (R and T) and the
        # collection-model fit (the IQE, through all three). All zero is the
        # unweighted fit this tab always ran.
        error_row = wrapping_row(files_layout)
        self._error_row_holder = error_row.parentWidget()
        error_caption = QLabel("Measurement error:")
        error_row.addWidget(error_caption)
        self.eqe_error_input = ErrorInput("EQE", label="EQE")
        self.r_error_input = ErrorInput("R", label="R")
        self.t_error_input = ErrorInput("T", label="T")
        for i, widget in enumerate((self.eqe_error_input, self.r_error_input,
                                    self.t_error_input)):
            if i:
                error_row.addSpacing(10)
            error_row.addWidget(widget)
        error_row.addWidget(InfoDot(
            "Each measured point is weighted by its own error, "
            "σ = √((p·X/100)² + a²), so the fits minimize χ² instead of a plain "
            "sum of squares and report χ² per degree of freedom, which is about "
            "1 when the model fits within these errors.<br><br>"
            "R and T weight the thickness fit. The IQE fit on the Collection "
            "model tab is weighted by the propagated IQE error, "
            "σ<sub>IQE</sub>² = (σ<sub>EQE</sub>/D)² + (IQE σ<sub>D</sub>/D)², "
            "σ<sub>D</sub>² = σ<sub>R</sub>² + σ<sub>T</sub>², the three "
            "treated as independent.<br><br>"
            "A fit that uses R and T weights only when both have an error, since "
            "weighted and unweighted residuals cannot be added. Leave everything "
            "at zero for the unweighted fit."))
        error_row.addStretch(1)

        # How R and T were measured, directly under the buttons that load them.
        # One selector per quantity: an integrating-sphere R beside a specular T
        # is an ordinary combination and a single selector could not say so.
        # This replaces the one that used to sit under the reflectance-column
        # picker in the Optical model box, where it read as a property of that
        # column rather than of the measurement.
        geom_row = wrapping_row(files_layout)
        self._geom_row_holder = geom_row.parentWidget()
        self.r_geometry_combo = measured_as_combo("R")
        self.t_geometry_combo = measured_as_combo("T")
        r_caption = QLabel("R measured as:")
        # One caption width for both rows, so the first field of each starts at
        # the same x and the two rows read as a form (Herman, 2026-11-25).
        caption_w = max(error_caption.sizeHint().width(), r_caption.sizeHint().width())
        for caption in (error_caption, r_caption):
            caption.setFixedWidth(caption_w)
        geom_row.addWidget(r_caption)
        geom_row.addWidget(self.r_geometry_combo, 1)
        geom_row.addSpacing(12)
        geom_row.addWidget(QLabel("T measured as:"))
        geom_row.addWidget(self.t_geometry_combo, 1)
        geom_row.addWidget(InfoDot(
            GEOMETRY_TIP + " A specular measurement also cannot supply the total "
            "the IQE denominator needs, so the modeled diffuse part is added "
            "back to it and the analysis says so in its notes."))

        self.file_table = QTableWidget(0, 5)
        self.file_table.setHorizontalHeaderLabels(
            ["Device", "EQE", "Reflectance", "Transmittance", "Grid"])
        self.file_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.file_table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.file_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.file_table.setMinimumHeight(120)
        self.file_table.setMaximumHeight(180)
        files_layout.addWidget(self.file_table)

        self.preview_plot = MeasurementPreviewPlot()
        self.preview_plot.setMinimumHeight(200)
        files_columns.addWidget(self.preview_plot, 2)
        layout.addWidget(files_box)

        # --- settings, two columns -----------------------------------------
        #
        # One column of full-width group boxes left every control stretched
        # across the window and pushed the results below the fold. These four
        # boxes are all narrow by nature: a combo, a few spin boxes, a button.
        # Side by side they fit the width they need and the table and plots move
        # up into view.
        # stacked one under the other on a screen too narrow for both (2026-10-26)
        columns = stacking_columns(layout, spacing=10)
        left_col = QVBoxLayout()
        right_col = QVBoxLayout()
        left_col.setSpacing(8)
        right_col.setSpacing(8)
        columns.addLayout(left_col, stretch=1)
        columns.addLayout(right_col, stretch=1)

        # --- optics --------------------------------------------------------
        optics_box = QGroupBox("Optical model")
        optics_layout = QVBoxLayout(optics_box)

        self.stack_label = SymbolLabel("(load the stack first)")
        self.stack_label.setWordWrap(True)
        optics_layout.addWidget(self.stack_label)

        # No load button. The stack is pulled in whenever this tab is shown,
        # by _sync_tab in the main window, so a button that only repeated what
        # had already happened was an invitation to wonder what it was for.

        method_row = QHBoxLayout()
        method_row.addWidget(QLabel("IQE method:"))
        # 2026-11-25 (Herman): one name for the front-stack transmittance in
        # the whole program, the symbol Tf, set with a real subscript. The combo
        # paints its entries as rich text (RichComboBox), which is what used to
        # rule the symbol out here.
        self.method_combo = RichComboBox()
        self.method_combo.addItem(
            "Active layer: EQE / (1 - R - T - A_par)", "rt_apar")
        self.method_combo.addItem(
            "Active layer: EQE / [(1 - R - T) Tf]", "rt_tf")
        self.method_combo.addItem(
            "Whole device: EQE / (1 - R - T)", "rt")
        self.method_combo.addItem(
            "Tf only: EQE / Tf", "tf")
        set_tip(self.method_combo,
                "A_par is the modeled absorptance of every layer other than the absorber, "
                "including any scattered component redistributed by the roughness model. "
                "Tf is the front-stack transmittance, T / (1 - R) of the layers in front "
                "of the absorber. The whole-device IQE = EQE/(1-R-T) is reported "
                "alongside either way.")
        method_row.addWidget(self.method_combo, stretch=1)
        self._method_holder = _row_holder(optics_layout, method_row)

        self.fit_check = QCheckBox("Fit thickness(es) to each device's own measurement")
        self.fit_check.setChecked(True)
        optics_layout.addWidget(self.fit_check)

        target_row = QHBoxLayout()
        target_row.addWidget(QLabel("Fit to:"))
        self.fit_target_combo = QComboBox()
        self.fit_target_combo.addItem("Reflectance", "R")
        self.fit_target_combo.addItem("Transmittance", "T")
        self.fit_target_combo.addItem("Reflectance and transmittance", "RT")
        set_tip(self.fit_target_combo,
                "Whichever spectrum is not fitted is still modeled by the TMM, so a "
                "device with only a measured T is fitted on T and its R comes from the "
                "model. When both are fitted, each contributes the same total weight "
                "regardless of how many points it has, so a densely sampled R cannot "
                "outvote a sparse T.")
        target_row.addWidget(self.fit_target_combo, stretch=1)
        self._target_holder = _row_holder(optics_layout, target_row)

        # Which column of a .log carries R. Only meaningful for a .log, so it is
        # switched off entirely when nothing loaded is one: a live control that
        # governs nothing is worse than a grayed one, because it invites the
        # belief that changing it did something.
        self.r_column_row = QHBoxLayout()
        self.r_column_label = QLabel("Reflectance column:")
        self.r_column_row.addWidget(self.r_column_label)
        # Filled from the columns of whatever file the user loaded.
        self.r_column_combo = skip(QComboBox())
        self.r_column_combo.addItems(["RS", "RD"])
        self.r_column_combo.currentIndexChanged.connect(self._refresh_file_table)
        self.r_column_row.addWidget(self.r_column_combo)
        self.r_column_row.addStretch(1)
        self._r_column_holder = _row_holder(optics_layout, self.r_column_row)

        # Where T comes from when no file supplies one. This used to be a box of
        # its own titled "Measured transmittance", which was two things at once:
        # this choice, and a loader for a shared T file. The loader is gone,
        # since selecting every row and attaching one does the same job from the
        # table above, and what is left is a statement about the optical model,
        # so it lives with the optical model.
        t_source_row = QHBoxLayout()
        t_source_row.addWidget(QLabel("Transmittance source:"))
        self.t_mode_combo = QComboBox()
        # Opaque stays first, and therefore the default. It was the default in
        # the box this replaces, and the first entry of a combo is what every
        # analysis run without touching it uses: putting the modeled T at the
        # top would have changed the IQE denominator of every existing device
        # by moving a control, not by anyone choosing anything. On the bundled
        # five that alone was enough to make the strong-absorption fit against
        # the generation moment stop finding a falling window.
        self.t_mode_combo.addItem("Opaque device (T = 0)", "opaque")
        self.t_mode_combo.addItem("Model T from the stack", "model")
        set_tip(self.t_mode_combo,
                "T enters the 1-R-T factor the EQE is divided by. Modeling it is "
                "the sensible default for a semi-transparent device with no measured "
                "spectrum, since the TMM already knows the stack and guessing T = 0 "
                "would be worse. Either way, a T attached to a device in the table "
                "above takes precedence over this for that device.")
        t_source_row.addWidget(self.t_mode_combo, stretch=1)
        self._t_source_holder = _row_holder(optics_layout, t_source_row)

        # The wavelength range of the analysis, before the layers it is fitted
        # over. It follows the Stack tab's range until it is edited here, and is
        # then the tab's own (saved with the project).
        lam_row = QHBoxLayout()
        lam_row.addWidget(QLabel("Wavelength range (nm):"))
        self.lam_min_spin = QDoubleSpinBox()
        self.lam_max_spin = QDoubleSpinBox()
        for spin in (self.lam_min_spin, self.lam_max_spin):
            spin.setRange(100.0, 20000.0)
            spin.setDecimals(0)
            spin.setSingleStep(25.0)
            spin.setFixedWidth(90)
        self.lam_min_spin.setValue(325.0)
        self.lam_max_spin.setValue(1000.0)
        set_tip(self.lam_min_spin,
                "Shortest wavelength of the analysis grid. Left as it is, it follows "
                "the range set on the Stack definition tab.")
        set_tip(self.lam_max_spin,
                "Longest wavelength of the analysis grid. Left as it is, it follows "
                "the range set on the Stack definition tab.")
        self._lam_touched = False
        self._lam_setting = False
        for spin in (self.lam_min_spin, self.lam_max_spin):
            spin.valueChanged.connect(self._on_lam_edited)
        lam_row.addWidget(self.lam_min_spin)
        lam_row.addWidget(QLabel("to"))
        lam_row.addWidget(self.lam_max_spin)
        lam_row.addStretch(1)
        optics_layout.addLayout(lam_row)

        layers_header = QHBoxLayout()
        layers_header.addWidget(QLabel(f"Layers to fit (1-{MAX_FIT_LAYERS}):"))
        layers_header.addWidget(InfoDot(
            "Tf depends only on the layers in front of the absorber. Fitting the "
            "absorber alone gives a per-device thickness but one Tf for the whole "
            "set, which is physically what Tf is for devices sharing a substrate."))
        layers_header.addStretch(1)
        optics_layout.addLayout(layers_header)

        self.layers_box = QGroupBox("")
        layers_box_layout = QVBoxLayout(self.layers_box)
        # the rows are rebuilt on every stack change by taking everything out of
        # layers_layout, so they sit in a holder of their own and the roughness
        # section under them is left alone
        layers_holder = QWidget()
        layers_holder.setContentsMargins(0, 0, 0, 0)
        self.layers_layout = QVBoxLayout(layers_holder)
        self.layers_layout.setContentsMargins(0, 0, 0, 0)
        layers_box_layout.addWidget(layers_holder)
        optics_layout.addWidget(self.layers_box)

        # 5.4.16: swap a layer's n,k for each of a set and rank them by the
        # reflectance match, without a trip to the Stack tab per candidate.
        # Just below the layer box it acts on (5.6), in the tint the app gives a
        # button that opens its own window, so it is not mistaken for a layer row.
        self.screen_btn = QPushButton("Try other materials...")
        self.screen_btn.setProperty("tool", True)
        set_tip(self.screen_btn,
                "Pick a layer, its thickness range and a set of n,k datasets; each "
                "is put in the layer and its thickness fitted to the loaded "
                "devices, and the sets are ranked by how well the model then "
                "matches the measured reflectance or transmittance. The best can "
                "be written into the Stack tab from there.")
        self.screen_btn.clicked.connect(self.open_material_screen)
        screen_row = QHBoxLayout()
        screen_row.addWidget(self.screen_btn)
        screen_row.addStretch(1)
        self._screen_holder = _row_holder(optics_layout, screen_row)
        left_col.addWidget(optics_box)

        # --- roughness -----------------------------------------------------
        #
        # Inside the box of the layers it trades against (5.8), under their rows.
        # Roughness and layer thickness are degenerate against a reflectance:
        # whichever is set first decides what the other comes out as, so the two
        # belong on one reading path. In the right-hand column it was possible to
        # fit thicknesses without ever having looked at sigma.
        self.rough_section = QWidget()
        rough_section_layout = QVBoxLayout(self.rough_section)
        rough_section_layout.setContentsMargins(0, 0, 0, 0)
        layers_box_layout.addWidget(self.rough_section)
        rule = QFrame()
        rule.setFrameShape(QFrame.Shape.HLine)
        rule.setFrameShadow(QFrame.Shadow.Sunken)
        rough_section_layout.addWidget(rule)
        rough_head = QHBoxLayout()
        rough_head.addWidget(QLabel("Interface roughness"))
        self.rough_check = QCheckBox("Enable")
        rough_head.addWidget(self.rough_check)
        self.rough_info = InfoDot("")
        rough_head.addWidget(self.rough_info)
        rough_head.addStretch(1)
        self.scan_btn = QPushButton("Scan σ...")
        set_tip(self.scan_btn,
                "Sweep σ and show what it does to the reflectance match, the fitted "
                "thickness, Tf and fC(0), instead of handing it to an optimizer that "
                "would hide the degeneracy.")
        self.scan_btn.clicked.connect(self.open_sigma_scan)
        rough_head.addWidget(self.scan_btn)
        rough_section_layout.addLayout(rough_head)
        self.interface_combo = skip(QComboBox())
        # as wide as the longest label, "layer above - layer below (front)"
        self.interface_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.interface_combo.setMinimumContentsLength(34)
        self.interface_combo.setSizePolicy(QSizePolicy.Policy.Expanding,
                                           QSizePolicy.Policy.Fixed)
        interface_row = QHBoxLayout()
        interface_row.addWidget(QLabel("Interface:"))
        interface_row.addWidget(self.interface_combo, stretch=1)
        rough_section_layout.addLayout(interface_row)
        self.sigma_spin = QDoubleSpinBox()
        self.sigma_spin.setRange(0.0, 1000.0)
        self.sigma_spin.setDecimals(0)
        self.sigma_spin.setValue(0.0)
        self.lc_spin = QDoubleSpinBox()
        self.lc_spin.setRange(1.0, 10000.0)
        self.lc_spin.setDecimals(0)
        self.lc_spin.setValue(50.0)
        for spin in (self.sigma_spin, self.lc_spin):
            spin.setFixedWidth(90)
        sigma_row = QHBoxLayout()
        sigma_row.addWidget(QLabel("σ (nm):"))
        sigma_row.addWidget(self.sigma_spin)
        sigma_row.addSpacing(12)
        sigma_row.addWidget(QLabel("Lc (nm):"))
        sigma_row.addWidget(self.lc_spin)
        sigma_row.addSpacing(12)
        from tmm.roughness import CONFORMAL_TIP
        self.conformal_check = QCheckBox("Conformal layer")
        set_tip(self.conformal_check, CONFORMAL_TIP)
        self.conformal_check.toggled.connect(self._update_roughness_note)
        sigma_row.addWidget(self.conformal_check)
        sigma_row.addStretch(1)
        rough_section_layout.addLayout(sigma_row)
        self.sigma_spin.setToolTip("RMS roughness of the interface, in nm")
        self.lc_spin.setToolTip("Lateral correlation length of the roughness, in nm")
        self.rough_check.toggled.connect(self._update_roughness_note)
        self.interface_combo.currentIndexChanged.connect(self._update_roughness_note)
        self.t_mode_combo.currentIndexChanged.connect(self._on_t_mode_changed)
        left_col.addStretch(1)

        # The bandgap box used to be a group box inside the Optical model group
        # box, which drew two borders around one thing and made the left column
        # nine hundred pixels tall while the right column held nothing at all.
        # It is its own concern: what the absorber's edge is, rather than how
        # the IQE is formed from a measurement. Out here it fills the column
        # that was empty and lifts everything below it into view.
        right_col.addWidget(self._build_gap_box())

        # The result beside the settings that produce it (2026-11-12). The
        # thickness fit had a box of its own here, two panels for one curve; the
        # fitted R is now drawn on the measurement plot at the top right, over
        # the reflectance it was fitted to, and this column holds what the
        # analysis is run for: fC(0), <fC> and f_path in large type, with the
        # notes that qualify them underneath instead of across the page.
        # 2026-11-19 (Herman): the Result box is gone. fC(0), <fC> and f_path
        # are set in bold in the results table, and the fit windows take this
        # place: Auto ranges on top, then one group per region, sub-gap, weak
        # and strong absorption, whose bounds show only when Auto ranges is
        # unticked. The run messages and fit warnings go under the table.
        self.headline_label = None
        self.status_label = SymbolLabel("Add one or more EQE files, then click Run analysis.")
        self.status_label.setWordWrap(True)
        self.fit_box = QGroupBox("Fit windows")
        self._fit_box_layout = QVBoxLayout(self.fit_box)
        right_col.addWidget(self.fit_box, 1)
        # Takes the column's spare height when Basic mode hides the fit
        # windows, so the Bandgap box keeps its own height instead of
        # stretching with its text floating in the middle (2026-11-25).
        right_col.addStretch(0)
        self._right_col = right_col

        # --- run -----------------------------------------------------------
        # Outside the scrolled page since 2026-11-11, in a bar under it. The
        # page is three screens tall and this row sat 1200 px down it, so the
        # one button the tab exists for was off screen when the tab opened, at
        # 1600x900 and at 1366x768 alike. The example's message and the Quick
        # start both say "press Run analysis"; a new user could not see it.
        run_row = wrapping_row(outer)
        run_row.setContentsMargins(10, 6, 10, 6)
        self.run_btn = QPushButton("Run analysis")
        self.run_btn.clicked.connect(self.run_analysis)
        set_tip(self.run_btn, "For each device: fit the ticked layer thickness(es) to the device's own measurement, form the IQE, and fit fC(0), the weak-absorption slope and the Urbach tail. Needs at least one EQE file. The results appear below the optical model.")
        self.uncertainty_btn = QPushButton("Optical-constant uncertainty...")
        self.uncertainty_btn.clicked.connect(self.open_uncertainty)
        set_tip(self.uncertainty_btn,
                "Re-run the whole chain over perturbed optical constants and report the "
                "spread of fC(0) and fC'(0). α comes from a tabulated k, so the x axis "
                "of the strong-absorption fit carries the error of that table.")
        self.export_summary_btn = QPushButton("Export summary CSV...")
        self.export_summary_btn.setToolTip("Save the results table, one row per device, as a CSV file.")
        self.export_summary_btn.clicked.connect(self.export_summary)
        self.export_summary_btn.setEnabled(False)
        # Only the summary gets one here. The spectra button opens the shared
        # export dialog, which carries its own copy button next to its own
        # save button, and a second one out here would copy a different table
        # from the one the dialog is showing.
        self.copy_summary_btn = copy_button(
            self._summary_text,
            "Copy the summary table to the clipboard, tab separated, one row "
            "per device.")
        self.copy_summary_btn.setEnabled(False)
        self.export_spectra_btn = QPushButton("Export spectra...")
        self.export_spectra_btn.setToolTip("Choose which analyzed spectra of each device to save, and save them.")
        self.export_spectra_btn.clicked.connect(self.export_spectra)
        self.export_spectra_btn.setEnabled(False)
        run_row.addWidget(self.run_btn)
        # Fitting here adjusts each device against its own reflectance, so with
        # several devices there is no single thickness to write back and the
        # results stayed on this tab. With one device that reasoning does not
        # hold and the expectation that the stack follows is a fair one, asked
        # for twice. The button says which case it is in rather than being
        # silently absent.
        self.apply_fit_btn = QPushButton("Apply fitted d to stack")
        self.apply_fit_btn.setEnabled(False)
        self.apply_fit_btn.clicked.connect(self._apply_fitted_to_stack)
        run_row.addWidget(self.apply_fit_btn)
        run_row.addSpacing(16)
        run_row.addWidget(self.uncertainty_btn)
        run_row.addWidget(self.export_summary_btn)
        run_row.addWidget(self.copy_summary_btn)
        run_row.addWidget(self.export_spectra_btn)
        run_row.addStretch(1)
        run_action(self.run_btn)

        self.progress = QProgressBar()
        self.progress.setValue(0)
        layout.addWidget(self.progress)

        self.table = QTableWidget(0, len(SUMMARY_COLUMNS))
        self.table.setHorizontalHeaderLabels(
            [SUMMARY_HEADERS[k][0] for k in SUMMARY_COLUMNS])
        for i, key in enumerate(SUMMARY_COLUMNS):
            item = self.table.horizontalHeaderItem(i)
            if item is not None:
                # the full name and unit, since the visible header is abbreviated
                item.setToolTip(tip_html(f"{key}: {SUMMARY_HEADERS[key][1]}"))
        self.table.setMinimumHeight(160)
        layout.addWidget(self.table)
        layout.addWidget(self.status_label)

        # one wrapping row for the shading and the fit windows (2026-11-12)
        shade_row = wrapping_row(layout)
        self._shade_row_holder = shade_row.parentWidget()
        self.shade_check = RichTextCheckBox("Shade red where A_par/A_act >")
        self.shade_check.setChecked(True)
        self.shade_spin = QDoubleSpinBox()
        self.shade_spin.setRange(0.0, 100.0)
        self.shade_spin.setDecimals(1)
        self.shade_spin.setSingleStep(0.5)
        self.shade_spin.setValue(10.0)
        self.shade_spin.setSuffix(" %")
        # A percentage with one decimal is five characters. At its natural
        # width the field was as wide as the sentence beside it; at 0.6 of it
        # the value was cramped against the arrows, so 5.4.15 made it half as
        # wide again.
        self.shade_spin.setMaximumWidth(
            int(self.shade_spin.sizeHint().width() * 0.9))
        shade_tip = (
            "A_par/A_act is the light absorbed outside the absorber divided by "
            "the light absorbed in it, from the optical model. Where it exceeds "
            "this value the wavelengths are shaded red on the two "
            "strong-absorption panels.\n\n"
            "The same value limits the automatic strong-absorption window: "
            "points above it are left out of the fit against α⁻¹ and ⟨x⟩. "
            "There the IQE is a measured EQE divided by an absorptance that the "
            "optical model had to apportion between the layers. The default is "
            "10%. Unticked, nothing is shaded and every point may enter the "
            "window. A change takes effect at the next Run analysis.")
        set_tip(self.shade_check, shade_tip)
        set_tip(self.shade_spin, shade_tip)
        self.shade_check.toggled.connect(self._on_parasitic_limit_changed)
        self.shade_spin.valueChanged.connect(self._on_parasitic_limit_changed)
        shade_row.addWidget(self.shade_check)
        shade_row.addWidget(self.shade_spin)
        shade_row.addWidget(InfoDot(shade_tip))

        # --- hand-set fit windows -----------------------------------------
        #
        # Each of the four analyses below picks its own window automatically,
        # by residual standard error inside physical bounds. That is the right
        # default and it is what these boxes override, one analysis at a time,
        # after the next Run analysis.
        #
        # The reason to expose it at all is that the choice is not free: on the
        # bundled example device, moving the strong-absorption window from
        # 95-130 nm to 110-180 nm moves fC(0) from 0.951 to 0.921. A reader who
        # cannot see that number move cannot judge how much of it is the device
        # and how much is the window, and a reviewer will ask.
        #
        # Ticking Auto ranges puts every analysis back on its own search
        # without clearing what is typed, so a window can be compared against
        # the automatic one and back again.
        self.auto_ranges_check = QCheckBox("Auto ranges")
        self.auto_ranges_check.setChecked(True)
        auto_tip = (
            "Each analysis searches for its own fit window. This is the default. "
            "Untick to type the bounds of each window in this box. The typed "
            "values are kept when the box is ticked again, so the two can be "
            "compared.")
        set_tip(self.auto_ranges_check, auto_tip)
        self.auto_ranges_check.toggled.connect(self._sync_range_inputs)

        fit_layout = self._fit_box_layout
        auto_row = QHBoxLayout()
        auto_row.addWidget(self.auto_ranges_check)
        auto_row.addWidget(InfoDot(auto_tip))
        auto_row.addStretch(1)
        fit_layout.addLayout(auto_row)
        # 5.4.7: with several devices loaded, one window per analysis for all
        # of them, so they are compared on the same stretch of spectrum. This
        # is the restriction's release.
        self.separate_windows_check = QCheckBox("Do not use the same window for every device")
        self.separate_windows_check.setChecked(False)
        separate_tip = (
            "With several devices loaded, each analysis fits every device over "
            "one window, so fC(0), the collection length and the Urbach energy "
            "of two devices are compared on the same part of the spectrum. Of "
            "the windows the devices find for themselves, the one that fits all "
            "of them best is used, scored by the scatter of each device in it "
            "against the scatter in its own window. Tick to fit each device in "
            "its own window. A window typed by hand applies to every device. "
            "Available only with Auto ranges ticked.")
        set_tip(self.separate_windows_check, separate_tip)
        sep_row = QHBoxLayout()
        sep_row.addWidget(self.separate_windows_check)
        sep_row.addWidget(InfoDot(separate_tip))
        sep_row.addStretch(1)
        fit_layout.addLayout(sep_row)
        self._common_windows = {}
        self.range_summary = SymbolLabel("")
        self.range_summary.setWordWrap(True)
        muted(self.range_summary)

        #: (key, caption, unit, tooltip) for each overridable analysis. The key
        #: is what tmm.collection.analyze_measurement expects.
        self._range_specs = [
            ("urbach", "E", "eV",
             "Photon energy range for the Urbach fit, in eV, the axis of the "
             "Urbach panel. It has to lie below the absorption edge; above it "
             "ln(IQE) falls with photon energy and the analysis reports that "
             "instead of an Urbach energy."),
            ("weak", "α", "cm⁻¹",
             "Range of the absorption coefficient for the weak-absorption fit. "
             "Both lines are fitted over it: 1 - R - T against α, whose slope "
             "gives f_path and whose intercept is A_par, and the EQE against α "
             "through the origin, whose slope over the first gives ⟨fC⟩. Its "
             "automatic ceiling is where α·d reaches 0.3."),
            ("strong", "α⁻¹", "nm",
             "Range of α⁻¹ for the strong-absorption fit, whose intercept is "
             "fC(0). The automatic search runs up to half the absorber "
             "thickness, over the points where A_par/A_act is below the limit "
             "set beside the plots."),
            ("moment", "⟨x⟩", "nm",
             "The same fit against the mean generation depth ⟨x⟩. ⟨x⟩ is the "
             "variable the expansion is linear in; α⁻¹ is its approximation "
             "for a semi-infinite absorber."),
        ]
        #: region heading -> keys, in the order of the box
        regions = [("Sub-gap absorption (Urbach)", ("urbach",)),
                   ("Weak absorption", ("weak",)),
                   ("Strong absorption", ("strong", "moment"))]
        self._region_labels = []
        self.range_inputs = {}
        for key, caption, unit, tip in self._range_specs:
            label = QLabel(f"{caption}:")
            lo = QDoubleSpinBox(); hi = QDoubleSpinBox()
            for box in (lo, hi):
                if unit == "eV":
                    # A photon energy runs from about 1 to 4 eV, so one decimal
                    # would quantize the window to steps of 0.1 eV, which is
                    # wider than some Urbach tails are.
                    box.setRange(0.0, 10.0)
                    box.setDecimals(3)
                    box.setSingleStep(0.01)
                else:
                    box.setRange(0.0, 1e7)
                    # whole numbers: nm, and an α in cm⁻¹ is no finer
                    box.setDecimals(0)
                box.setMaximumWidth(84)
                box.setSuffix(f" {unit}")
                set_tip(box, tip)
            set_tip(label, tip)
            dash = QLabel("to")
            muted(dash)
            self.range_inputs[key] = (lo, hi, label, dash)
            # so the summary beside the checkbox answers while the number is
            # being typed, rather than only after the next run
            for box in (lo, hi):
                box.valueChanged.connect(self._sync_range_summary)
        for heading, keys in regions:
            head = QLabel(heading)
            bold_font = head.font()
            bold_font.setBold(True)
            head.setFont(bold_font)
            fit_layout.addWidget(head)
            self._region_labels.append(head)
            for key in keys:
                lo, hi, label, dash = self.range_inputs[key]
                row_l = QHBoxLayout()
                row_l.setContentsMargins(12, 0, 0, 0)
                for widget in (label, lo, dash, hi):
                    row_l.addWidget(widget)
                row_l.addStretch(1)
                fit_layout.addLayout(row_l)
        fit_layout.addWidget(self.range_summary)
        fit_layout.addStretch(1)
        self._sync_range_inputs()

        self.plot = PlotPanel(CollectionPlot)
        self.plot.setMinimumHeight(470)
        layout.addWidget(self.plot, stretch=1)

        style_result_table(self.table)
        style_result_table(self.file_table, stretch_last=False)
        empty_message(self.file_table,
                      "Add EQE files to list them here. A .log carries its own "
                      "reflectance; any other delimited file opens a column "
                      "picker.")
        empty_message(self.table,
                      "One row per device appears here after Run analysis.")
        # every combo here can otherwise size itself to its longest entry and
        # drag the column it sits in past the width of the window
        for combo in (self.method_combo, self.fit_target_combo, self.t_mode_combo,
                      self.interface_combo, self.r_column_combo):
            compact_combo(combo)
        self._sync_r_column_enabled()
        muted(self.gap_label)
        harden_focus(self)

        self.refresh_stack()

    # -- stack sync ---------------------------------------------------------

    # Fit bounds the user set by hand, keyed on the material rather than on the
    # row index.
    #
    # `refresh_stack` destroys every row and builds it again, and it runs on
    # every switch back to this tab. Until 4.69 that discarded whatever was in
    # the min and max boxes and put back 0.5 and 1.5 times the layer thickness,
    # so going to the stack tab to change a material and coming back silently
    # reset the fit window. Loading a project had the same defect from the other
    # direction, since the settings are applied after a refresh and the next
    # refresh threw them away.
    #
    # Only values the user actually changed are remembered. A row nobody has
    # touched keeps following its layer's thickness, which is what the default
    # is for. The key is the material because a layer's index is not stable:
    # 4.68 made rows draggable, and inserting or moving a layer renumbers
    # everything below it while the material stays what it is.

    def _remember_bounds(self, row) -> None:
        """Record this row's window as one the user chose."""
        material = getattr(row, "material", None)
        if material:
            self._layer_bounds[material] = (row.min_spin.value(), row.max_spin.value())

    def _restore_bounds(self, row, material: str) -> None:
        """Put back a window the user chose for this row, if there is one.

        The material is tried first, which is what keeps a bracket with its
        layer when rows are dragged. Falling back to the row's position is what
        keeps it when the material at that position is swapped: the key changes,
        the user's intent does not, and the default that came back instead,
        0.5 and 1.5 times the thickness, is not even a function of the material.
        Reported as the range resetting on every trip to the Stack tab.
        """
        row.material = material
        saved = self._layer_bounds.get(material)
        if saved is None:
            saved = getattr(self, "_bounds_by_index", {}).get(row.index)
            if saved is not None:
                # it is this material's bracket now, so a later drag keeps it
                self._layer_bounds[material] = saved
        if saved is not None:
            for spin, value in zip((row.min_spin, row.max_spin), saved):
                spin.blockSignals(True)
                spin.setValue(float(value))
                spin.blockSignals(False)
        for spin in (row.min_spin, row.max_spin):
            spin.valueChanged.connect(lambda _v, r=row: self._remember_bounds(r))

    def _on_lam_edited(self, *_):
        if not self._lam_setting:
            self._lam_touched = True

    def _follow_stack_range(self, stack):
        """Until the range has been typed here, show the Stack tab's."""
        if self._lam_touched:
            return
        self._lam_setting = True
        try:
            self.lam_min_spin.setValue(float(stack["lambdaMin"]))
            self.lam_max_spin.setValue(float(stack["lambdaMax"]))
        finally:
            self._lam_setting = False

    def refresh_stack(self):
        """Rebuild the fittable-layer rows from whatever stack is set up on the
        Stack definition tab, preserving which layers were already checked."""
        stack = self.get_stack_fn()
        self._follow_stack_range(stack)
        layers = stack["layers"]
        active = stack["activeLayer"]

        previously_checked = {row.index for row in self.layer_rows if row.checkbox.isChecked()}
        # what each position was holding, so a bracket survives the material
        # under it being changed. Only rows the user actually set are recorded,
        # which is what _layer_bounds already means.
        self._bounds_by_index = {
            row.index: self._layer_bounds[row.material]
            for row in self.layer_rows
            if getattr(row, "material", None) in self._layer_bounds}
        while self.layers_layout.count():
            item = self.layers_layout.takeAt(0)
            widget = item.widget()
            if widget:
                # setParent(None) as well as deleteLater: taking a widget out of a
                # layout does not unparent it, and deleteLater only runs when
                # control returns to the event loop. Between those two facts the
                # old rows keep painting at their last geometry, on top of the new
                # ones. Anything that rebuilds the stack and then draws without
                # yielding, a screenshot or a project load, shows both sets.
                widget.setParent(None)
                widget.deleteLater()
        self.layer_rows = []
        # One heading over the list, rebuilt with it because the whole layout
        # is torn down above.
        self.layers_layout.addWidget(LayerRowHeader())

        for i, (mat, th) in enumerate(zip(layers, stack["thicknesses"])):
            if i == 0 or i == len(layers) - 1:
                continue
            row = LayerCheckRow(i, mat, th)
            row.checkbox.setChecked(i in previously_checked if previously_checked else i == active)
            row.checkbox.toggled.connect(self._enforce_layer_cap)
            self._restore_bounds(row, mat)
            self.layers_layout.addWidget(row)
            self.layer_rows.append(row)
            # these rows are built after the tab's own harden_focus ran, and are
            # rebuilt every time the stack changes, so each new set has to be
            # hardened as it is made rather than once at construction
            harden_focus(row)

        self._enforce_layer_cap()
        self._restore_fitted_on_rows()

        active_name = layers[active] if 0 <= active < len(layers) else "?"
        self.stack_label.setText(
            f"Stack: {' / '.join(layers)}\n"
            f"Absorber: [{active}] {active_name} (set by the Active radio button on the Stack definition tab). "
            f"α and Tf both come from this material."
        )

        previous_interface = self.interface_combo.currentData()
        self.interface_combo.blockSignals(True)
        self.interface_combo.clear()
        for i in range(len(layers) - 1):
            front = " (front of absorber)" if i < active else " (behind absorber)"
            self.interface_combo.addItem(f"{layers[i]} - {layers[i+1]}{front}", i)
        if previous_interface is not None:
            pos = self.interface_combo.findData(previous_interface)
            if pos >= 0:
                self.interface_combo.setCurrentIndex(pos)
        self.interface_combo.blockSignals(False)
        view = self.interface_combo.view()
        view.setMinimumWidth(view.sizeHintForColumn(0) + 30)
        self._update_roughness_note()
        # the bandgap box describes this absorber, so it moves with the stack
        self._update_gap_readout(getattr(self, "results", []) or [], layers, active)

    def _enforce_layer_cap(self, *_):
        """
        Stop the checklist at MAX_FIT_LAYERS rather than refusing after the fact.

        Same reasoning as the fit dialog's: a limit that can be exceeded and
        then complained about hides where it is, and R and T are two smooth
        curves that cannot determine four thicknesses however well the optimizer
        converges. Rows already ticked stay live so a choice can be changed
        without clearing the list first.
        """
        ticked = [row for row in self.layer_rows if row.checkbox.isChecked()]
        at_cap = len(ticked) >= MAX_FIT_LAYERS
        for row in self.layer_rows:
            on = row.checkbox.isChecked()
            row.checkbox.setEnabled(on or not at_cap)
            row.min_spin.setEnabled(on)
            row.max_spin.setEnabled(on)

    def _update_roughness_note(self):
        """Roughness at or behind the absorber changes the measured R the fit
        targets, but not Tf, since the truncated stack ends at the absorber.
        Say so explicitly rather than letting it be silently dropped."""
        self._apply_rough_cap()
        if not self.rough_check.isChecked():
            self.rough_info.set_info(
                "Off: Tf is computed for a perfectly smooth stack. Turn this on if the known "
                "layer thicknesses do not reproduce the measured reflectance."
            )
            return
        active = self.get_stack_fn()["activeLayer"]
        k = self.interface_combo.currentData()
        if k is None:
            self.rough_info.set_info("Load a stack with at least two layers.")
        elif k < active:
            self.rough_info.set_info(
                "This interface is in front of the absorber, so the correction applies to both "
                "the reflectance fit and Tf."
            )
        else:
            self.rough_info.set_info(
                "This interface is at or behind the absorber. It affects the reflectance fit but "
                "NOT Tf, because the Tf calculation truncates the stack at the absorber. "
                "σ and n,k errors are degenerate here: a good R fit at large σ is not by "
                "itself evidence of roughness."
            )

    def _apply_rough_cap(self):
        """Cap σ at what the layers at the chosen interface allow (2026-11-12).
        See tmm.roughness.roughness_cap for the rule and why it is a hard one."""
        if not hasattr(self, "conformal_check"):
            return
        from tmm.roughness import roughness_cap
        try:
            stack = self.get_stack_fn()
            thick = [float(v) for v in stack["thicknesses"]]
        except Exception:
            return
        if thick:
            thick[0] = thick[-1] = 0.0          # the two media, not films
        k = self.interface_combo.currentData()
        cap, why = roughness_cap(thick, k, self.conformal_check.isChecked())
        self.sigma_spin.setMaximum(min(cap, 1000.0) if cap >= 1.0 else 0.0)
        self.sigma_spin.setToolTip("RMS roughness of the interface, in nm."
                                   + (" " + why if why else ""))

    # -- inputs -------------------------------------------------------------

    def add_files(self):
        """
        Add devices. An instrument .log is read by name; anything else is offered
        to the column picker, because a bare .dat says nothing about which column
        is which, whether the abscissa is nm or eV, or whether the EQE is a
        percentage.
        """
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Select EQE files", "", MEASUREMENT_FILTER)
        added = 0
        for p in paths:
            path = Path(p)
            if any(d.path == path for d in self.devices):
                continue
            device = DeviceInput(label=path.stem, path=path)
            if path.suffix.lower() != ".log":
                dlg = SpectrumImportDialog(str(path), role="eqe", parent=self.window())
                if dlg.file is None or not dlg.exec():
                    continue
                device.eqe = dlg.spectrum
            self.devices.append(device)
            added += 1
        self._refresh_file_table()
        self.status_label.setText(
            f"{len(self.devices)} device(s) loaded"
            + (f", {added} added." if added else "."))

    def load_arrays(self, label, wavelength_nm, eqe, reflectance=None,
                    transmittance=None, replace=True):
        """
        Add a device from arrays already in memory rather than from a file.

        Used by the worked example, which is generated rather than measured, so
        there is no file to read and no column to pick. Kept general because the
        same path serves anything computed elsewhere in the session.

        `replace` clears the list first, which is what the example wants: it is
        a demonstration, not an addition to somebody's half-finished analysis.
        """
        import numpy as np

        from tmm.io_utils import Spectrum

        if replace:
            self.devices.clear()
        lam = np.asarray(wavelength_nm, dtype=float)
        device = DeviceInput(
            label=label,
            path=Path(f"<generated: {label}>"),
            eqe=Spectrum(x=lam, y=np.asarray(eqe, float),
                         column_name="EQE", source="generated"),
        )
        if reflectance is not None:
            device.r = Spectrum(x=lam, y=np.asarray(reflectance, float),
                                column_name="R", source="generated")
        if transmittance is not None:
            device.t = Spectrum(x=lam, y=np.asarray(transmittance, float),
                                column_name="T", source="generated")
        self.devices.append(device)
        self._refresh_file_table()
        self.status_label.setText(
            f"{len(self.devices)} device(s) loaded. {label} was generated, not "
            f"measured.")
        return device

    def toggle_refine(self):
        """
        Halve the measurement step of the selected devices, or put it back.

        What this can do and what it cannot is worth stating, because the
        obvious expectation is wrong. Every automatic fit window in this tool is
        required to cover 50 nm of spectrum, not a number of points: the minimum
        is computed from the grid, so it doubles when the grid halves and a fit
        that failed for want of span still fails. A sub-gap tail 40 nm wide is
        40 nm wide however many points are put in it.

        Where it helps is a window set by hand. That path asks only for three
        points inside the range you typed, so a narrow window on a 10 nm grid
        can hold two and be refused, and the same window on an interpolated
        5 nm grid holds four or five.

        The points are interpolated, so they are not independent measurements.
        A regression through them keeps the same slope and reports a smaller
        standard error than the data supports, which is why every device that
        carries them says so in the table, in the analysis notes and in the
        export header.
        """
        rows = self._selected_rows() or list(range(len(self.devices)))
        if not rows:
            QMessageBox.information(self, "No devices",
                                    "Add at least one EQE file first.")
            return
        targets = [self.devices[i] for i in rows]
        # One button, so it toggles: if anything selected is already refined,
        # this press is the one that puts it back.
        going_back = any(d.refine > 1 for d in targets)
        for device in targets:
            device.refine = 1 if going_back else 2
        self._refresh_file_table()
        what = "the measured grid" if going_back else "an interpolated half step"
        self.status_label.setText(
            f"{len(targets)} device(s) now on {what}. Run analysis again to use it.")

    def attach_spectrum(self, role: str):
        """Give the selected device(s) an R or T measured in its own file."""
        rows = self._selected_rows()
        if not rows:
            QMessageBox.information(self, "No device selected",
                                    "Select one or more devices in the table first.")
            return
        if len(rows) == 1:
            title = f"Select the {role} file for {self.devices[rows[0]].label}"
        else:
            title = f"Select one {role} file to apply to {len(rows)} devices"
        path, _ = QFileDialog.getOpenFileName(self, title, "", MEASUREMENT_FILTER)
        if not path:
            return
        dlg = SpectrumImportDialog(path, role=role, parent=self.window())
        if dlg.file is None or not dlg.exec():
            return
        for row in rows:
            if role == "reflectance":
                self.devices[row].r = dlg.spectrum
            else:
                self.devices[row].t = dlg.spectrum
        self._refresh_file_table()
        self.status_label.setText(
            f"Attached {Path(path).name} as {role} to {len(rows)} device(s). "
            f"Run the analysis again to use it.")

    def detach_spectra(self):
        rows = self._selected_rows() or list(range(len(self.devices)))
        for row in rows:
            self.devices[row].r = None
            self.devices[row].t = None
        self._refresh_file_table()

    def _selected_rows(self) -> list[int]:
        return sorted({i.row() for i in self.file_table.selectedIndexes()
                       if i.row() < len(self.devices)})

    def _refresh_file_table(self):
        r_fallback = self.r_column_combo.currentText()
        t_fallback = {"opaque": "T = 0",
                      "model": "modelled"}.get(self.t_mode_combo.currentData(), "")
        self.file_table.setRowCount(len(self.devices))
        for row, device in enumerate(self.devices):
            values = [device.label, device.eqe_label,
                      device.r_label(r_fallback), device.t_label(t_fallback),
                      "measured" if device.refine <= 1
                      else f"interpolated x{device.refine}"]
            for col, text in enumerate(values):
                self.file_table.setItem(row, col, QTableWidgetItem(text))
        self.file_table.resizeColumnsToContents()
        self._sync_r_column_enabled()
        self._refresh_preview()

    def _sync_r_column_enabled(self):
        """
        The reflectance-column picker applies to instrument .log files and to
        nothing else.

        With no .log loaded it governs nothing at all, and leaving it live
        implied that R came from a column of whatever had been loaded, which for
        a .dat imported through the column picker is not true: that device has
        no reflectance unless one is attached. The control is switched off and
        says why, rather than being left to be discovered.
        """
        applies = [d for d in self.devices if d.is_log and d.r is None]
        on = bool(applies)
        self.r_column_combo.setEnabled(on)
        self.r_column_label.setEnabled(on)
        if on:
            tip = (f"Which column of an instrument .log carries the "
                   f"reflectance. In use for {len(applies)} device(s). Ignored "
                   f"for any device with its own attached R file.")
        elif self.devices:
            tip = ("Switched off: nothing loaded reads its reflectance from a "
                   ".log column. R comes from the files attached in the table, "
                   "or from the optical model where none is attached.")
        else:
            tip = ("Which column of an instrument .log carries the "
                   "reflectance. Switched off until such a file is loaded.")
        set_tip(self.r_column_combo, tip)
        set_tip(self.r_column_label, tip)

    def _preview_spectra(self, device):
        """
        One device's raw spectra for the preview panel, on their own grids.

        Deliberately independent of the optical model: this runs before any
        stack is loaded, must not raise, and must show what the file contains
        rather than what the analysis will make of it. The only processing is
        `as_fraction`, which is the same percent-or-unity test the analysis
        applies, so a file that trips it the wrong way is visible here as a
        curve a hundred times too tall instead of arriving later as a wrong IQE.
        """
        out = {"label": device.label, "EQE": None, "R": None, "T": None}
        try:
            if device.eqe is not None:
                out["EQE"] = (device.eqe.x, as_fraction(device.eqe.y))
            else:
                wanted = ["EQE"]
                column = self.r_column_combo.currentText()
                if device.r is None and device.is_log:
                    wanted.append(column)
                x, cols = import_iqe_log_columns(str(device.path), wanted)
                out["EQE"] = (x, as_fraction(cols["EQE"]))
                if column in cols:
                    out["R"] = (x, as_fraction(cols[column]))
        except Exception:
            return out
        for role, spectrum in (("R", device.r), ("T", device.t)):
            if spectrum is not None:
                out[role] = (spectrum.x, as_fraction(spectrum.y))
        return out

    def _refresh_preview(self):
        if not self.devices:
            self.preview_plot._empty()
            return
        # the fitted R (and T, when it was fitted) of each analyzed device, by
        # label, so the curve the thickness fit produced lies on its measurement
        fits = {}
        for res in getattr(self, "results", None) or []:
            measured = getattr(res, "R_used", None)
            if getattr(res, "R_model", None) is not None and measured is not None \
                    and len(measured):
                fits[res.label] = res
        self.preview_plot.plot([self._preview_spectra(d) for d in self.devices],
                               fits=fits)

    def load_paths(self, paths):
        """
        Add devices from paths without opening a dialog.

        For scripts, tests and figure generation. Only for files whose columns can
        be resolved unaided, which in practice means instrument .log files; a
        two-column .dat also works, since the guess has nothing to get wrong. The
        interactive route goes through add_files so the guess can be corrected.
        """
        self.devices = [DeviceInput(label=Path(p).stem, path=Path(p)) for p in paths]
        self._refresh_file_table()
        return len(self.devices)

    def _show_headline(self, results):
        """fC(0) from the α⁻¹ extrapolation with its total error, for one device;
        the range for several. A value the data does not support is not put in
        large type: the line then points at the warnings."""
        label = getattr(self, "headline_label", None)
        if label is None:
            return
        good = []
        for res in results or []:
            s = getattr(res, "strong", None)
            if s is None or getattr(s, "unsupported", ""):
                continue
            if np.isfinite(getattr(s, "fc0", np.nan)):
                good.append((res, s))
        if not results:
            label.setVisible(False)
            return
        if not good:
            text = "fC(0) is not supported by the data. See the fit warnings below."
        elif len(good) == 1 and len(results) == 1:
            res, s = good[0]
            total = getattr(s, "fc0_total", np.nan)
            text = f"fC(0) = {s.fc0:.3f}"
            if np.isfinite(total):
                text += f" ± {total:.3f}"
        else:
            values = [s.fc0 for _, s in good]
            text = (f"fC(0) from {min(values):.3f} to {max(values):.3f} "
                    f"over {len(good)} of {len(results)} devices")
        # <fC> and f_path from the weak-absorption fit, beside fC(0) and in the
        # same type (2026-11-12): the three numbers the tab is run for.
        if good:
            for name, attr, fmt in (("⟨fC⟩", "mean_fc", "{:.3f}"),
                                    ("f_path", "f_path", "{:.2f}")):
                values = [getattr(getattr(r, "weak", None), attr, np.nan) for r in results]
                values = [v for v in values if v is not None and np.isfinite(v)]
                if not values:
                    continue
                if len(results) == 1:
                    text += f"      {name} = " + fmt.format(values[0])
                else:
                    text += (f"      {name} " + fmt.format(min(values)) + " to "
                             + fmt.format(max(values)))
            if len(results) == 1:
                text += f"      ({results[0].label})"
        label.setText(text)
        from PySide6.QtGui import QFont
        from .theme import current_point_size
        font = label.font()
        font.setPointSizeF(current_point_size() + 5)
        font.setWeight(QFont.Weight.DemiBold)
        label.setFont(font)
        label.setVisible(True)

    def clear_files(self):
        self.devices = []
        if getattr(self, "headline_label", None) is not None:
            self.headline_label.setVisible(False)
        self._refresh_file_table()
        self.status_label.setText("Add one or more EQE files, then click Run analysis.")

    def _on_t_mode_changed(self):
        """
        Two sources for T when no file supplies one, and the table has to say
        which is in force for each device.

        A third mode used to load one shared T file here. It went with the box
        that held it: selecting every row in the table and attaching a file does
        the same thing, per device, and leaves a record of which file it was.
        """
        self.transmission_path = None
        self._refresh_file_table()

    # -- access for the collection-model tab --------------------------------

    def get_loaded_devices(self):
        """Measurements currently loaded here, trimmed to the model wavelength
        range, so the fC tab can fit them without re-implementing the loading."""
        ctx = self._model_context()
        if ctx is None:
            return None, []
        devices = []
        for device in self.devices:
            try:
                wl, eqe, r_meas, t_meas = self._load_measurement(device, ctx["lam"], ctx["T_meas_source"])
            except Exception:
                continue
            devices.append({"label": device.label, "wl": wl, "eqe": eqe,
                            "r_meas": r_meas, "t_meas": t_meas})
        return ctx, devices

    def current_roughness(self):
        """(sigma, k_interface, Lc) as configured here, so the fC tab's optics
        match whatever the IQE tab is using."""
        on = self.rough_check.isChecked()
        return (self.sigma_spin.value() if on else 0.0,
                self.interface_combo.currentData() if on else None,
                self.lc_spin.value())

    # -- shared setup for the dialogs that re-run the analysis ---------------

    def _dialog_inputs(self):
        """
        Devices and model description for the roughness scan and the uncertainty
        propagation.

        Both dialogs re-run the same analysis this tab runs, so they must be
        handed the same optics. Building that description in one place is the
        only way to be sure the two cannot drift apart from the tab or from each
        other. Shows its own error dialogs and returns (None, None) if the setup
        is not usable.
        """
        if not self.devices:
            QMessageBox.warning(self, "No data", "Add at least one EQE file first.")
            return None, None

        ctx = self._model_context()
        if ctx is None:
            return None, None

        devices, failures = [], []
        for device in self.devices:
            try:
                wl, eqe, r_meas, t_meas = self._load_measurement(device, ctx["lam"], ctx["T_meas_source"])
            except Exception as e:
                failures.append(f"{device.path.name}: {e}")
                continue
            devices.append({"label": device.label, "wl": wl, "eqe": eqe,
                            "r_meas": r_meas, "t_meas": t_meas})
        if not devices:
            QMessageBox.critical(self, "No usable devices",
                                 "\n".join(failures) or "No data could be read.")
            return None, None

        selected = [row for row in self.layer_rows if row.checkbox.isChecked()]
        do_fit = self.fit_check.isChecked() and 1 <= len(selected) <= MAX_FIT_LAYERS
        active = ctx["active"]
        rough_on = self.rough_check.isChecked()

        model = {
            "n": ctx["n"],
            "lam": ctx["lam"],
            "base_thicknesses": ctx["base_thicknesses"],
            "active_layer": active,
            "layers": ctx["layers"],
            "k_absorber_fn": lambda wl: np.imag(self.db.nk(ctx["layers"][active], wl)),
            "n0": 1.0,
            "is_front_glass": ctx["is_glass"],
            "d_front_nm": ctx["d_front_nm"],
            "incoherent": ctx["incoherent"],
            "k_interface": self.interface_combo.currentData(),
            "Lc": self.lc_spin.value(),
            "fit_layer_indices": [row.index for row in selected] if do_fit else None,
            "fit_bounds": [(row.min_spin.value(), row.max_spin.value()) for row in selected] if do_fit else None,
        }
        # the propagation needs to run the analysis itself, with the optical
        # constants replaced. Everything else must stay exactly as configured
        # here, otherwise the spread it reports describes a different model than
        # the one the tab reported the central value for.
        sigma = self.sigma_spin.value() if rough_on else 0.0
        k_interface = self.interface_combo.currentData() if rough_on else None

        def analyze_fn(device, stack_n, k_meas, d_offset):
            base = np.array(ctx["base_thicknesses"], dtype=float, copy=True)
            base[active] = base[active] + d_offset
            return analyze_measurement(
                # Local. This runs once per realization, and the realizations
                # are perturbations of an answer already found: a bracket
                # search inside each one would cost minutes and would let a
                # realization jump fringe order, reporting the search as part
                # of the measurement's uncertainty.
                global_search=False,
                r_error=self.measurement_errors()["r"],
                t_error=self.measurement_errors()["t"],
                label=device["label"], wavelength_nm=device["wl"], eqe=device["eqe"],
                R_meas=device["r_meas"], n=stack_n, lam=ctx["lam"],
                base_thicknesses=base, active_layer=active, k_absorber=k_meas,
                n0=1.0, is_front_glass=ctx["is_glass"], d_front_nm=ctx["d_front_nm"],
                fit_layer_indices=model["fit_layer_indices"],
                fit_bounds=model["fit_bounds"],
                sigma=sigma, k_interface=k_interface, Lc=self.lc_spin.value(),
                T_meas=device.get("t_meas"), use_modeled_T=ctx["use_modeled_T"],
                mode=ctx["mode"], fit_target=self.fit_target_combo.currentData(),
                # the same windows the run used, shared ones included
                windows={**self._common_windows, **self.fit_windows()},
                apar_ratio_limit=self.apar_ratio_limit(),
                r_hemispherical=bool(self.r_geometry_combo.currentData()),
                t_hemispherical=bool(self.t_geometry_combo.currentData()),
                is_back_incoherent=ctx["is_back_incoherent"],
                d_back_nm=ctx["d_back_nm"],
                incoherent=ctx["incoherent"],
                # the propagation reads only the fits, so the diagnostic spectra
                # every realization would otherwise build are pure cost
                diagnostics=False)

        model["analyze_fn"] = analyze_fn
        return devices, model

    # -- roughness scan -----------------------------------------------------

    def open_sigma_scan(self):
        """Sigma stays manual; this shows the tradeoff it controls instead of
        handing it to an optimizer that would hide the degeneracy."""
        if self.interface_combo.currentData() is None:
            QMessageBox.warning(self, "No interface", "Load a stack with at least two layers.")
            return
        devices, model = self._dialog_inputs()
        if devices is None:
            return
        SigmaScanDialog(devices, model, parent=self.window()).exec()

    # -- trying other materials ----------------------------------------------

    def open_material_screen(self):
        """Rank n,k sets for one layer by the R or T match (5.4.16)."""
        devices, model = self._dialog_inputs()
        if devices is None:
            return
        ctx = self._model_context()
        if ctx is None:
            return
        from .material_screen_dialog import MaterialScreenDialog
        rows = {row.index: row for row in self.layer_rows}
        ticked = {row.index: (row.min_spin.value(), row.max_spin.value())
                  for row in self.layer_rows if row.checkbox.isChecked()}
        thick = ctx["base_thicknesses"]

        def bounds_for(idx):
            row = rows.get(idx)
            if row is not None and row.max_spin.value() > row.min_spin.value():
                return row.min_spin.value(), row.max_spin.value()
            return 0.5 * float(thick[idx]), 1.5 * float(thick[idx])

        rough_on = self.rough_check.isChecked()
        errors = self.measurement_errors()
        fit_kwargs = dict(
            lam=ctx["lam"], fit_target=self.fit_target_combo.currentData(), n0=1.0,
            is_front_glass=ctx["is_glass"], d_front_nm=ctx["d_front_nm"],
            sigma=self.sigma_spin.value() if rough_on else 0.0,
            k_interface=self.interface_combo.currentData() if rough_on else None,
            Lc=self.lc_spin.value(),
            r_hemispherical=bool(self.r_geometry_combo.currentData()),
            t_hemispherical=bool(self.t_geometry_combo.currentData()),
            incoherent=ctx["incoherent"], r_error=errors.get("r"), t_error=errors.get("t"))
        MaterialScreenDialog(devices, db=self.db, layers=ctx["layers"],
                             thicknesses=thick, active_layer=ctx["active"],
                             ticked=ticked, bounds_for=bounds_for, fit_kwargs=fit_kwargs,
                             apply_fn=self._apply_screened_material,
                             parent=self.window()).exec()

    def _apply_screened_material(self, index: int, material: str, thickness_nm: float):
        applier = getattr(self.window(), "apply_layer_material", None)
        if applier is None:
            QMessageBox.information(self, "Not available",
                                    "This window cannot write to the stack.")
            return
        applier(index, material, thickness_nm)
        self.refresh_stack()
        self.status_label.setText(
            f"[{index}] is now {material} at {thickness_nm:.0f} nm in the Stack tab. "
            f"Run analysis to recompute with it.")

    # -- uncertainty propagation --------------------------------------------

    def open_uncertainty(self):
        """
        The error bar the tab already shows covers the choice of fit window. This
        covers the other axis: alpha is derived from a tabulated k, and the fit
        treats that axis as exact.
        """
        devices, model = self._dialog_inputs()
        if devices is None:
            return
        UncertaintyDialog(devices, model, parent=self.window()).exec()

    # -- analysis -----------------------------------------------------------

    def _model_context(self):
        """Shared setup for the analysis and the roughness scan: wavelength grid,
        interpolated n, stack geometry, and the optional measured T. Shows its own
        error dialogs and returns None if the setup is not usable."""
        stack = self.get_stack_fn()
        layers = stack["layers"]
        active = stack["activeLayer"]
        if active < 1 or active >= len(layers) - 1:
            QMessageBox.warning(
                self, "Invalid absorber",
                "The absorber cannot be the front or the exit layer. Set it with the "
                "Active radio button on the Stack definition tab.",
            )
            return None

        db_min, db_max = self.db.range_nm(layers)
        lo = float(self.lam_min_spin.value()) if self._lam_touched else float(stack["lambdaMin"])
        hi = float(self.lam_max_spin.value()) if self._lam_touched else float(stack["lambdaMax"])
        if hi <= lo:
            QMessageBox.warning(self, "Invalid range",
                                "The wavelength range must end after it starts.")
            return None
        lam = np.arange(max(lo, db_min), min(hi, db_max) + stack["lambdastep"],
                        stack["lambdastep"])
        if len(lam) < 2:
            QMessageBox.warning(self, "Invalid range", "Wavelength range does not overlap the materials database.")
            return None

        try:
            n = self.db.stack_nk(layers, lam)
        except KeyError as e:
            QMessageBox.critical(self, "Material error", str(e))
            return None

        # A shared T file, from a project saved before 4.45. The tab no longer
        # offers to load one, because attaching a file to every selected device
        # does the same job and records which file it was, but a project that
        # already names one must still reproduce its numbers rather than
        # silently falling back to a modeled T. Nothing sets this path any
        # more; only a saved project can.
        T_meas_source = None
        t_mode = self.t_mode_combo.currentData()
        if self.transmission_path is not None:
            try:
                T_meas_source = import_xy_file(str(self.transmission_path))
            except Exception as e:
                QMessageBox.critical(self, "Transmittance import failed", str(e))
                return None

        return {
            "stack": stack, "layers": layers, "active": active, "lam": lam, "n": n,
            "base_thicknesses": np.array(stack["thicknesses"], dtype=float),
            "d_front_nm": stack["dGlassmm"] * 1e6,
            "is_glass": self.is_front_glass_fn(),
            "T_meas_source": T_meas_source,
            "use_modeled_T": t_mode == "model",
            "mode": self.method_combo.currentData(),
            "is_back_incoherent": bool(stack.get("isBackGlass", False)),
            "d_back_nm": stack.get("dBackmm", 0.0) * 1e6,
            "incoherent": stack.get("incoherentLayers"),
        }

    def _load_measurement(self, device, lam, T_meas_source):
        """
        One device's spectra on one grid, trimmed to the model's range.

        The EQE grid is the grid. Everything else is interpolated onto it, because
        the IQE is formed per EQE point and there is nowhere else for the answer to
        live. A separately measured R or T is therefore resampled, which is worth
        knowing: if it was measured on a coarser grid than the EQE, the extra
        resolution in the result is interpolation and not measurement.

        `device` may be a DeviceInput or, for callers that still pass one, a path.
        """
        if not isinstance(device, DeviceInput):
            device = DeviceInput(label=Path(device).stem, path=Path(device))

        r_column = self.r_column_combo.currentText()
        if device.eqe is not None:
            wl_all, eqe_all = device.eqe.x, device.eqe.y
            r_all = None
        else:
            # the instrument .log, read by column name as before
            wanted = ["EQE"] + ([] if device.r is not None else [r_column])
            wl_all, cols = import_iqe_log_columns(str(device.path), wanted)
            eqe_all = cols["EQE"]
            r_all = cols[r_column] if device.r is None else None

        if getattr(device, "refine", 1) > 1:
            wl_all, eqe_all, r_all = _refine_grid(
                wl_all, eqe_all, r_all, int(device.refine))

        mask = (wl_all >= lam.min()) & (wl_all <= lam.max())
        wl = wl_all[mask]
        if wl.size < 10:
            raise ValueError(f"only {wl.size} points overlap {lam.min():.0f}-{lam.max():.0f} nm")
        eqe = eqe_all[mask]

        if device.r is not None:
            r_meas = np.interp(wl, device.r.x, device.r.y, left=np.nan, right=np.nan)
        elif r_all is not None:
            r_meas = r_all[mask]
        else:
            r_meas = None      # no measured reflectance: the model supplies it

        if device.t is not None:
            t_meas = np.interp(wl, device.t.x, device.t.y, left=np.nan, right=np.nan)
        elif T_meas_source is not None:
            t_meas = np.interp(wl, T_meas_source[0], T_meas_source[1])
        else:
            t_meas = None

        # An attached file need not span the EQE. np.interp would otherwise hold
        # its end values flat across the gap, inventing a measurement, so the
        # extrapolated region is filled with NaN above and dropped here instead.
        # Losing points is visible; a flat invented reflectance is not.
        keep = np.isfinite(wl) & np.isfinite(eqe)
        for values in (r_meas, t_meas):
            if values is not None:
                keep &= np.isfinite(values)
        if not keep.all():
            dropped = int((~keep).sum())
            device.notes = [f"{dropped} of {wl.size} EQE points fall outside the range "
                            f"of an attached R or T file and were dropped"]
            wl, eqe = wl[keep], eqe[keep]
            r_meas = None if r_meas is None else r_meas[keep]
            t_meas = None if t_meas is None else t_meas[keep]
            if wl.size < 10:
                raise ValueError(
                    f"only {wl.size} points are covered by every attached file")
        else:
            device.notes = []
        if getattr(device, "refine", 1) > 1:
            # Said on every result that used them, because a reader looking at
            # the point count and the error bar has no other way to know that
            # half the points were not measured.
            device.notes.append(
                f"{device.label}: the grid was interpolated to {device.refine} "
                f"points per measured point, so the error bars below are "
                f"optimistic: interpolated points are not independent")
        return wl, eqe, r_meas, t_meas

    def measurement_errors(self) -> dict:
        """The stated errors, {"eqe", "r", "t"} -> MeasurementError."""
        return {"eqe": self.eqe_error_input.error(),
                "r": self.r_error_input.error(),
                "t": self.t_error_input.error()}

    def parasitic_threshold(self):
        """The shading threshold as a fraction, or None when it is switched off."""
        if not self.shade_check.isChecked():
            return None
        return self.shade_spin.value() / 100.0

    def _sync_range_inputs(self):
        """Hide the range boxes while the analyses are searching for
        themselves (2026-11-12). They were grayed, eight boxes reading 0 across
        the page; the Auto ranges tick is what keeps the feature in view, and
        what was typed is kept and comes back when it is unticked."""
        on = not self.auto_ranges_check.isChecked()
        for widgets in self.range_inputs.values():
            for widget in widgets:
                widget.setEnabled(on)
                widget.setVisible(on)
        for head in getattr(self, "_region_labels", []):
            head.setVisible(on)
        # A window typed by hand is common to every device, so the choice of
        # one window per device only means something while the search runs.
        sep = getattr(self, "separate_windows_check", None)
        if sep is not None:
            sep.setEnabled(not on)
            sep.setToolTip(sep.toolTip() if not on else
                           "Available with Auto ranges ticked: a window typed by "
                           "hand applies to every device.")
        self._sync_range_summary()

    def _sync_range_summary(self):
        """Say which analyses a hand-set window will actually reach.

        Unticking Auto ranges enables four pairs of boxes, and a pair counts
        only when both ends are set and the upper one is above the lower. Until
        that is true the run searches as before, which looks exactly like the
        override being ignored. This says, before the run rather than after it,
        which of the four are armed.
        """
        if not hasattr(self, "range_summary"):
            return
        if self.auto_ranges_check.isChecked():
            self.range_summary.setText("")
            return
        armed = self.fit_windows()
        if not armed:
            self.range_summary.setText(
                "Each analysis searches for its own window until a pair of bounds "
                "is complete. A pair is complete when its upper bound is above its "
                "lower bound; a lower bound of 0 is valid except for the Urbach "
                "energy.")
        else:
            self.range_summary.setText(
                "Set by hand: " + ", ".join(sorted(armed)) + ". The other "
                "analyses search for their own window.")

    def fit_windows(self) -> dict:
        """The hand-set windows, as analyze_measurement takes them.

        Empty while Auto ranges is ticked, and a pair is skipped unless its
        high end is above its low one. A half-filled pair is someone part way
        through typing, not an instruction; a low end of 0 is an instruction.
        """
        if self.auto_ranges_check.isChecked():
            return {}
        out = {}
        for key, (lo, hi, _label, _dash) in self.range_inputs.items():
            a, b = lo.value(), hi.value()
            # Zero is a real lower end for α, α⁻¹ and ⟨x⟩: "0 to 5000 cm⁻¹" is
            # how a weak range is naturally typed, and until 5.4.16 it was read
            # as unset, so the search ran instead and said the same thing
            # whatever was typed. The Urbach range is inverted to wavelength
            # below, so it alone needs a positive lower end.
            if b > a and (a > 0 or key != "urbach"):
                out[key] = (a, b)
        # The Urbach box is typed in eV, because that is the axis its panel is
        # drawn on and the energy is what a user reads off it. The analysis
        # takes wavelengths, so the pair is converted here and swapped: the
        # lower energy is the longer wavelength.
        if "urbach" in out:
            lo_ev, hi_ev = out["urbach"]
            out["urbach"] = (HC_EV_NM / hi_ev, HC_EV_NM / lo_ev)
        return out

    def apar_ratio_limit(self):
        """The A_par/A_act limit on the strong window, None when unticked."""
        return self.parasitic_threshold()

    def _on_parasitic_limit_changed(self, *_):
        """Redraw the shading at once; the fit window follows at the next run."""
        self._redraw_plot()
        if getattr(self, "results", None):
            self.status_label.setText(
                "The A_par/A_act limit changed. Click Run analysis to apply it to "
                "the strong-absorption window.\n" + self.status_label.plainText())

    def _redraw_plot(self):
        """Redraw without re-running the analysis. The A_par/A_act limit also
        bounds the strong window, but only from the next Run analysis, so the
        numbers on screen always belong to one run."""
        if not getattr(self, "results", None):
            return
        self.plot.plot(self.results, parasitic_threshold=self.parasitic_threshold())
        self._refresh_preview()

    def run_analysis(self):
        if not self.devices:
            QMessageBox.warning(self, "No data", "Add at least one EQE file.")
            return

        selected = [row for row in self.layer_rows if row.checkbox.isChecked()]
        do_fit = self.fit_check.isChecked()
        if do_fit and not (1 <= len(selected) <= MAX_FIT_LAYERS):
            QMessageBox.warning(
                self, "Selection required",
                f"Select 1 to {MAX_FIT_LAYERS} layers to fit, or turn the fit off.")
            return

        ctx = self._model_context()
        if ctx is None:
            return
        layers, active, lam, n = ctx["layers"], ctx["active"], ctx["lam"], ctx["n"]
        base_thicknesses = ctx["base_thicknesses"]
        d_front_nm, is_glass = ctx["d_front_nm"], ctx["is_glass"]
        T_meas_source = ctx["T_meas_source"]

        self.run_btn.setEnabled(False)
        self.progress.setMaximum(len(self.devices))
        self.progress.setValue(0)
        results, failures = [], []

        rough_on = self.rough_check.isChecked()
        sigma = self.sigma_spin.value() if rough_on else 0.0
        k_interface = self.interface_combo.currentData() if rough_on else None
        Lc = self.lc_spin.value()

        try:
            for i, device in enumerate(self.devices):
                try:
                    results.append(self._analyze_one(
                        device, lam, n, base_thicknesses, layers, active,
                        d_front_nm, is_glass, selected, do_fit, T_meas_source,
                        sigma, k_interface, Lc, ctx["use_modeled_T"],
                        ctx["mode"], ctx["is_back_incoherent"], ctx["d_back_nm"],
                        ctx["incoherent"],
                    ))
                except Exception as e:
                    failures.append(f"{device.path.name}: {e}")
                self.progress.setValue(i + 1)
                QApplication.processEvents()
        finally:
            self.run_btn.setEnabled(True)

        # One window per analysis for every device, unless released (5.4.7).
        # Hand-set windows are common already and are left as typed.
        self._common_windows = {}
        if len(results) >= 2 and not self.separate_windows_check.isChecked():
            shared = common_windows(results)
            for key in self.fit_windows():
                shared.pop(key, None)
            apply_common_windows(results, shared)
            self._common_windows = shared

        self.results = results
        self._fill_table(results)
        self._show_headline(results)
        self._show_fitted_on_rows(results)
        self._sync_apply_fit_button()
        self._redraw_plot()
        self.export_summary_btn.setEnabled(bool(results))
        self.copy_summary_btn.setEnabled(bool(results))
        self.export_spectra_btn.setEnabled(bool(results))

        self._update_gap_readout(results, layers, active)

        lines = [f"Analyzed {len(results)}/{len(self.devices)} device(s)."]
        if results:
            # Tf is built from the truncated stack with the absorber semi-infinite,
            # so only layers in FRONT of the absorber can make it device-specific.
            # Comparing the interpolated Tf arrays would be misleading here, since
            # each log has its own wavelength grid.
            front_fitted = [row.index for row in selected if row.index < active] if do_fit else []
            tf_means = [r.Tf.mean() for r in results]
            if front_fitted:
                names = ", ".join(f"[{i}] {layers[i]}" for i in front_fitted)
                lines.append(f"Tf is device-specific ({names} fitted per device); "
                              f"mean Tf spans {min(tf_means):.4f} to {max(tf_means):.4f}.")
            else:
                lines.append(f"Tf is common to all devices (mean {tf_means[0]:.4f}): no layer in front of "
                              f"the absorber was fitted, and the absorber is semi-infinite in the Tf "
                              f"calculation, so its thickness cannot change Tf.")
            if rough_on and sigma > 0:
                if roughness_applies_to_front_stack(sigma, k_interface, active):
                    lines.append(f"Roughness σ = {sigma:.0f} nm at {layers[k_interface]}-"
                                  f"{layers[k_interface+1]} applied to both the fit and Tf.")
                else:
                    lines.append(f"Roughness σ = {sigma:.0f} nm applied to the reflectance fit only: "
                                  f"the chosen interface is at or behind the absorber, so it cannot "
                                  f"enter Tf.")
            # the shortest fc window follows the measurement grid, so say what it
            # worked out to rather than leaving it implicit
            steps = sorted({r.min_points for r in results if r.min_points})
            if steps:
                grids = sorted({round(float(np.median(np.diff(np.sort(r.wavelength_nm)))), 2)
                                for r in results})
                lines.append(
                    f"Shortest fC fit window: {'/'.join(str(s) for s in steps)} points, "
                    f"set by the {'/'.join(f'{g:g}' for g in grids)} nm measurement step "
                    f"so a window always covers at least 50 nm of spectrum.")
            # the error bar on the published number, stated where it is read
            bars = [f"{r.label}: {r.strong.fc0_text()}" for r in results
                    if np.isfinite(r.strong.fc0)]
            if bars:
                lines.append("fC(0) with its error bar, statistical from the chosen "
                             "window and systematic from every window that fits as "
                             "well:  " + " | ".join(bars))
            # Said on its own line rather than left among the warnings. An
            # intercept the data cannot carry is not a caveat on the number,
            # it is a statement that the number should not be read, and the
            # error bar above does not contain it: the bar spans the windows
            # the search could not tell apart, all of which sit equally far
            # from the origin.
            unsupported = []
            for r in results:
                for fit, axis in ((r.strong, "α⁻¹"), (r.strong_moment, "⟨x⟩")):
                    flag = getattr(fit, "unsupported", "") if fit is not None else ""
                    if flag:
                        unsupported.append(f"{r.label} vs {axis}: {flag}")
            if unsupported:
                lines.append("fC(0) NOT SUPPORTED by the data:  "
                             + " | ".join(unsupported)
                             + ".  Treat these as upper limits at best.")
            cautions = []
            for r in results:
                for fit, axis in ((r.strong, "α⁻¹"), (r.strong_moment, "⟨x⟩")):
                    note = getattr(fit, "caution", "") if fit is not None else ""
                    if note:
                        cautions.append(f"{r.label} vs {axis}: {note}")
            if cautions:
                lines.append("fC(0) extrapolated well past its window, the tied "
                             "windows agreeing within ±0.05:  " + " | ".join(cautions))
            # A window supplied by hand is a confirmation, not a warning, and
            # it used to be printed among the warnings where it read as one
            # more complaint. Reported as the feature doing nothing, because
            # the only evidence it had worked looked like evidence it had not.
            every = {note for r in results for note in r.notes}
            hand = sorted(n for n in every if n.startswith(HAND_SET_PREFIX))
            common = {n for n in every if n.startswith(COMMON_PREFIX)}
            notes = sorted(every - set(hand) - common)
            if hand:
                lines.append("Hand-set fit windows in force: "
                             + "; ".join(h[len(HAND_SET_PREFIX):].lstrip(", ")
                                         for h in hand))
            if self._common_windows:
                lines.append("One window for all " + str(len(results))
                             + " devices: " + self.describe_common_windows()
                             + ". Tick 'Do not use the same window for every "
                               "device' to fit each in its own.")
            elif len(results) >= 2 and self.separate_windows_check.isChecked():
                lines.append("Each device fitted in its own window.")
            if notes:
                lines.append("Fit warnings: " + "; ".join(notes))
        if failures:
            lines.append("Failed: " + " | ".join(failures))
        self.status_label.setText("\n".join(lines))
        self._show_results()

    def _show_results(self):
        """Scroll the page to the results. Run analysis is pressed from the bar
        under the page, usually with the measurements in view, and the results
        start two screens further down: without this nothing visible changes."""
        scroll = getattr(self, "_scroll", None)
        if scroll is None:
            return
        from PySide6.QtWidgets import QApplication
        QApplication.processEvents()
        from PySide6.QtCore import QPoint
        top = self.table.mapTo(scroll.widget(), QPoint(0, 0)).y()
        scroll.verticalScrollBar().setValue(max(0, top - 8))

    def _analyze_one(self, device, lam, n, base_thicknesses, layers, active,
                     d_front_nm, is_glass, selected, do_fit, T_meas_source,
                     sigma=0.0, k_interface=None, Lc=50.0, use_modeled_T=False,
                     mode="rt_apar", is_back_incoherent=False, d_back_nm=0.0,
                     incoherent=None):
        wl, eqe, r_meas, T_meas = self._load_measurement(device, lam, T_meas_source)
        errors = self.measurement_errors()

        return analyze_measurement(
            r_error=errors["r"],
            t_error=errors["t"],
            label=device.label,
            wavelength_nm=wl,
            eqe=eqe,
            R_meas=r_meas,
            n=n,
            lam=lam,
            base_thicknesses=base_thicknesses,
            active_layer=active,
            k_absorber=np.imag(self.db.nk(layers[active], wl)),
            n0=1.0,
            is_front_glass=is_glass,
            d_front_nm=d_front_nm,
            fit_layer_indices=[row.index for row in selected] if do_fit else None,
            fit_bounds=[(row.min_spin.value(), row.max_spin.value()) for row in selected] if do_fit else None,
            sigma=sigma,
            k_interface=k_interface,
            Lc=Lc,
            T_meas=T_meas,
            use_modeled_T=use_modeled_T,
            mode=mode,
            fit_target=self.fit_target_combo.currentData(),
            r_hemispherical=bool(self.r_geometry_combo.currentData()),
            is_back_incoherent=is_back_incoherent,
            d_back_nm=d_back_nm,
            incoherent=incoherent,
            windows=self.fit_windows(),
            apar_ratio_limit=self.apar_ratio_limit(),
        )

    # -- project persistence -------------------------------------------------

    def describe_common_windows(self) -> str:
        """The shared windows of the last run, in each analysis's own units."""
        parts = []
        w = self._common_windows
        if "strong" in w:
            parts.append(f"strong α⁻¹ {w['strong'][0]:.0f}-{w['strong'][1]:.0f} nm")
        if "moment" in w:
            parts.append(f"strong ⟨x⟩ {w['moment'][0]:.0f}-{w['moment'][1]:.0f} nm")
        if "weak" in w:
            parts.append(f"weak α {w['weak'][0]:.3g}-{w['weak'][1]:.3g} cm⁻¹")
        if "urbach" in w:
            lo, hi = sorted(HC_EV_NM / v for v in w["urbach"])
            parts.append(f"Urbach {lo:.3f}-{hi:.3f} eV")
        return ", ".join(parts)

    def _range_settings(self) -> dict:
        return {"auto": self.auto_ranges_check.isChecked(),
                "separate": self.separate_windows_check.isChecked(),
                # the A_par/A_act limit bounds the strong window since
                # 2026-11-19, so it is part of what produced a result
                "aparRatioOn": self.shade_check.isChecked(),
                "aparRatioPercent": self.shade_spin.value(),
                "values": {k: [w[0].value(), w[1].value()]
                           for k, w in self.range_inputs.items()}}

    def _apply_range_settings(self, data: dict):
        if not isinstance(data, dict):
            return
        self.auto_ranges_check.setChecked(bool(data.get("auto", True)))
        self.separate_windows_check.setChecked(bool(data.get("separate", False)))
        # Absent in projects saved before 2026-11-19, whose shading threshold
        # was A_par alone and was not saved: they open on the default limit.
        if "aparRatioPercent" in data:
            self.shade_check.setChecked(bool(data.get("aparRatioOn", True)))
            self.shade_spin.setValue(float(data["aparRatioPercent"]))
        for key, pair in (data.get("values") or {}).items():
            widgets = self.range_inputs.get(key)
            if widgets and isinstance(pair, (list, tuple)) and len(pair) == 2:
                values = [float(pair[0]), float(pair[1])]
                # Projects saved before 4.63 carry the Urbach window in nm, and
                # the box now holds eV. No photon energy in this analysis is
                # above 10 eV and no wavelength below it, so the two cannot be
                # confused, and an old project reopens with the same window
                # rather than with a pair of numbers that mean nothing.
                if key == "urbach" and max(values) > 10.0:
                    values = sorted(HC_EV_NM / v for v in values if v > 0) or [0.0, 0.0]
                widgets[0].setValue(values[0])
                widgets[1].setValue(values[1])
        self._sync_range_inputs()

    def settings(self) -> dict:
        """Everything on this tab that changes a result, for the project file."""
        from tmm.project import spectrum_to_dict
        return {
            # Kept for a project opened by an older build, which reads this and
            # nothing else. "devices" below is what this build restores from.
            "logs": [str(d.path) for d in self.devices],
            # Every measurement, arrays included. A path was not enough: it
            # records which file was used and not which column of it, so a
            # project reopened after the files moved came back empty and one
            # reopened in place had to be told again which column was the EQE.
            "devices": [
                {
                    "label": d.label,
                    "path": str(d.path),
                    "refine": int(d.refine),
                    "notes": list(d.notes or []),
                    "eqe": spectrum_to_dict(d.eqe),
                    "r": spectrum_to_dict(d.r),
                    "t": spectrum_to_dict(d.t),
                }
                for d in self.devices
            ],
            "fit_target": self.fit_target_combo.currentData(),
            "r_hemispherical": bool(self.r_geometry_combo.currentData()),
            "t_hemispherical": bool(self.t_geometry_combo.currentData()),
            "method": self.method_combo.currentData(),
            "t_mode": self.t_mode_combo.currentData(),
            "t_file": str(self.transmission_path) if self.transmission_path else None,
            "r_column": self.r_column_combo.currentText(),
            "fit_enabled": self.fit_check.isChecked(),
            "refined": {d.label: d.refine for d in self.devices if d.refine > 1},
            "fit_layers": [
                {"index": row.index, "checked": row.checkbox.isChecked(),
                 "min": row.min_spin.value(), "max": row.max_spin.value()}
                for row in self.layer_rows
            ],
            "lambda_range": ([self.lam_min_spin.value(), self.lam_max_spin.value()]
                             if self._lam_touched else None),
            "roughness": {
                "enabled": self.rough_check.isChecked(),
                "interface": self.interface_combo.currentData(),
                "sigma": self.sigma_spin.value(),
                "Lc": self.lc_spin.value(),
                "conformal": self.conformal_check.isChecked(),
            },
            "fit_ranges": self._range_settings(),
            "measurement_errors": {k: v.to_dict()
                                   for k, v in self.measurement_errors().items()},
        }

    def apply_settings(self, data: dict):
        """Restore a saved state. Missing keys keep their current value, so a
        project written by an older build still opens."""
        from pathlib import Path as _P

        self._apply_range_settings(data.get("fit_ranges") or {})
        saved_errors = data.get("measurement_errors") or {}
        for key, widget in (("eqe", self.eqe_error_input),
                            ("r", self.r_error_input),
                            ("t", self.t_error_input)):
            widget.set_error(MeasurementError.from_dict(saved_errors.get(key)))

        def pick(combo, value):
            if value is None:
                return
            pos = combo.findData(value)
            if pos >= 0:
                combo.setCurrentIndex(pos)

        pick(self.method_combo, data.get("method"))
        pick(self.t_mode_combo, data.get("t_mode"))
        if data.get("r_column"):
            self.r_column_combo.setCurrentText(data["r_column"])
        if "fit_enabled" in data:
            self.fit_check.setChecked(bool(data["fit_enabled"]))

        # Carried, not offered. See _model_context: a project from before 4.45
        # can still name one shared transmittance file, and it is honored so
        # the project reopens with the numbers it was saved with.
        t_file = data.get("t_file")
        if t_file and _P(t_file).exists():
            self.transmission_path = _P(t_file)
            self.status_label.setText(
                f"Using the shared transmittance file this session was saved "
                f"with, {_P(t_file).name}. Newer sessions attach T to each "
                f"device from the table instead.")

        pick(self.fit_target_combo, data.get("fit_target"))
        if "r_hemispherical" in data:
            pick(self.r_geometry_combo, bool(data["r_hemispherical"]))
        if "t_hemispherical" in data:
            pick(self.t_geometry_combo, bool(data["t_hemispherical"]))

        # Devices are restored by path only. Anything imported through the column
        # picker, and any separately attached R or T, is not: the project file
        # records which file was used and not which column of it, so silently
        # re-reading with a fresh guess could restore a different spectrum than
        # the one the saved results came from. Re-import those deliberately.
        self.devices = []
        self.missing_sources = []
        saved_devices = data.get("devices")
        if saved_devices:
            from tmm.project import spectrum_from_dict
            for entry in saved_devices:
                path = _P(entry.get("path", "") or entry.get("label", ""))
                eqe = spectrum_from_dict(entry.get("eqe"))
                r = spectrum_from_dict(entry.get("r"))
                t = spectrum_from_dict(entry.get("t"))
                # Embedded arrays are enough on their own. The path is still
                # carried so the table can show where it came from, and it is
                # only reported as missing when there is nothing embedded to
                # fall back on.
                if eqe is None and not path.exists():
                    self.missing_sources.append(str(path))
                    continue
                self.devices.append(DeviceInput(
                    label=entry.get("label") or path.stem, path=path,
                    eqe=eqe, r=r, t=t, notes=list(entry.get("notes") or []),
                    refine=int(entry.get("refine", 1) or 1)))
        else:
            for entry in data.get("logs", []):
                path = _P(entry)
                if path.exists():
                    self.devices.append(DeviceInput(label=path.stem, path=path))
                else:
                    self.missing_sources.append(str(path))
        missing = len(self.missing_sources)
        self._refresh_file_table()

        refined = data.get("refined") or {}
        for device in self.devices:
            device.refine = int(refined.get(device.label, 1))
        if refined:
            self._refresh_file_table()

        self.refresh_stack()
        for saved in data.get("fit_layers", []):
            row = next((r for r in self.layer_rows if r.index == saved.get("index")), None)
            if row is None:
                continue
            row.checkbox.setChecked(bool(saved.get("checked", False)))
            if "min" in saved:
                row.min_spin.setValue(float(saved["min"]))
            if "max" in saved:
                row.max_spin.setValue(float(saved["max"]))

        lam_range = data.get("lambda_range")
        if lam_range:
            self._lam_setting = True
            try:
                self.lam_min_spin.setValue(float(lam_range[0]))
                self.lam_max_spin.setValue(float(lam_range[1]))
            finally:
                self._lam_setting = False
            self._lam_touched = True
        rough = data.get("roughness", {})
        if rough:
            pick(self.interface_combo, rough.get("interface"))
            conformal = bool(rough.get("conformal", False))
            if "conformal" not in rough:
                # saved before 5.15: keep its σ where a conformal layer admits it
                from tmm.roughness import roughness_cap
                try:
                    thick = [float(v) for v in self.get_stack_fn()["thicknesses"]]
                    thick[0] = thick[-1] = 0.0
                    k = self.interface_combo.currentData()
                    s_old = float(rough.get("sigma", 0.0))
                    conformal = (s_old > roughness_cap(thick, k, False)[0]
                                 and s_old <= roughness_cap(thick, k, True)[0])
                except Exception:
                    conformal = False
            self.conformal_check.setChecked(conformal)
            self._apply_rough_cap()
            self.sigma_spin.setValue(float(rough.get("sigma", 0.0)))
            self.lc_spin.setValue(float(rough.get("Lc", 50.0)))
            self.rough_check.setChecked(bool(rough.get("enabled", False)))

        if missing:
            self.status_label.setText(
                f"{missing} measurement(s) from the session could not be found and "
                f"were skipped. The rest of the settings were restored.")

    # -- bandgap ------------------------------------------------------------

    def _build_gap_box(self) -> QGroupBox:
        """The bandgap readout, built where it is used.

        It sits inside the optical-model box, under the transmittance source,
        because everything in it is a statement about the absorber's optical
        constants. It used to occupy a column of its own on the far side of the
        tab, which put the gap of the absorber further from the model that uses
        it than from the fit settings that do not.
        """
        gap_box = QGroupBox("Bandgap")
        gap_layout = QVBoxLayout(gap_box)
        self.gap_label = SymbolLabel("Run the analysis to read Eg,PV from the EQE edge.")
        self.gap_label.setWordWrap(True)
        gap_layout.addWidget(self.gap_label)
        gap_row = QHBoxLayout()
        # The recompute button is gone (2026-11-12): the readout follows the
        # stack and the absorber on its own, so pressing it confirmed what was
        # already shown.
        self.align_btn = QPushButton("Align n,k to the bandgap...")
        self.align_btn.clicked.connect(self.open_bandgap_dialog)
        self._set_align_state(False, self.ALIGN_NEEDS_RUN)
        gap_row.addWidget(self.align_btn)
        self.gap_info = InfoDot(
            "Shift the absorber's wavelength axis so its Tauc gap lands on the "
            "measured Eg,PV, register the result as a new material, and point the "
            "stack at it.")
        gap_row.addWidget(self.gap_info)
        gap_row.addStretch(1)
        gap_layout.addLayout(gap_row)
        return gap_box

    # -- Basic mode (2026-11-25) ---------------------------------------------
    #
    # What a first analysis needs: load EQE (and R, T), pick the layers to fit,
    # Run, read fC(0), <fC> and f_path. Hidden in Basic: the measurement errors,
    # the R and T geometry, the IQE method and the fit target (their defaults
    # are the documented ones), the reflectance-column picker, the screening of
    # other materials, the roughness section, the fit windows, the shading
    # limit and the optical-constant uncertainty. The results table keeps the
    # columns a first reading needs. Hiding changes no value;
    # advanced_in_use names any hidden value that still differs from its
    # default, so the main window can say so.
    BASIC_COLUMNS = ("Device", "Thickness (nm)", "fC(0) vs α⁻¹", "fC(0) syst",
                     "Average fC", "f_path", "Eg,PV (eV)", "Urbach (meV)",
                     "Performance")

    def set_basic(self, basic: bool) -> None:
        self._basic = bool(basic)
        for widget in (self._error_row_holder, self._geom_row_holder,
                       self._method_holder, self._target_holder,
                       self._r_column_holder, self._screen_holder,
                       self.rough_section, self.fit_box, self.uncertainty_btn,
                       self._shade_row_holder):
            widget.setVisible(not self._basic)
        # the trailing stretch takes the spare height only while fit_box is hidden
        self._right_col.setStretch(self._right_col.count() - 1, 1 if self._basic else 0)
        for i, key in enumerate(SUMMARY_COLUMNS):
            self.table.setColumnHidden(i, self._basic and key not in self.BASIC_COLUMNS)

    def advanced_in_use(self) -> list:
        """Settings Basic mode hides that are not at their defaults, in words."""
        found = []
        if any(e.enabled for e in self.measurement_errors().values()):
            found.append("measurement errors on EQE, R or T")
        if self.r_geometry_combo.currentIndex() or self.t_geometry_combo.currentIndex():
            found.append("R or T measured as specular")
        if self.method_combo.currentIndex() != 0:
            found.append(f"the IQE method {self.method_combo.currentText()!r}")
        if self.fit_target_combo.currentIndex() != 0:
            found.append(f"thicknesses fitted to {self.fit_target_combo.currentText()}")
        if self.rough_check.isChecked():
            found.append("interface roughness in the IQE analysis")
        if not self.auto_ranges_check.isChecked():
            found.append("fit windows set by hand")
        if self.separate_windows_check.isChecked():
            found.append("a separate fit window for every device")
        if not self.shade_check.isChecked() or abs(self.shade_spin.value() - 10.0) > 1e-9:
            found.append("a changed A_par/A_act limit")
        return found

    def reset_advanced(self) -> None:
        """Put every control Basic mode hides back to its default."""
        for widget in (self.eqe_error_input, self.r_error_input, self.t_error_input):
            widget.set_error(None)
        for combo in (self.r_geometry_combo, self.t_geometry_combo, self.method_combo,
                      self.fit_target_combo):
            combo.setCurrentIndex(0)
        self.rough_check.setChecked(False)
        self.auto_ranges_check.setChecked(True)
        self.separate_windows_check.setChecked(False)
        self.shade_check.setChecked(True)
        self.shade_spin.setValue(10.0)

    #: Why the Align button is off, said on the button itself (2026-11-25).
    #: Herman changed the example's MAPbI3 to Jung 2021 and found it grayed with
    #: no reason given: that dataset's k never falls below the E04 threshold
    #: (alpha is still 3.4e4 /cm at 892 nm, the end of its data), so it has no
    #: Tauc gap and there is nothing to shift onto the device's Eg,PV.
    ALIGN_TIP = ("Align the absorber's n and k to the bandgap read from the EQE "
                 "edge. Opens its own window.")
    ALIGN_NEEDS_RUN = ("Off until the analysis has run: the alignment needs Eg,PV, "
                       "which is read from each device's EQE edge. Click Run analysis.")
    ALIGN_NO_TAUC = ("Off for this absorber: its tabulated k does not fall through the "
                     "absorption edge inside its own wavelength range, so it has no Tauc "
                     "gap to shift onto Eg,PV. Choose another dataset for the absorber "
                     "on the Stack definition tab.")
    ALIGN_NO_ABSORBER = ("Off: no layer between the front and exit media is marked "
                         "Active on the Stack definition tab.")

    def _set_align_state(self, enabled: bool, why: str = "") -> None:
        """Enable the Align button, or disable it with the reason as its tooltip."""
        self.align_btn.setEnabled(enabled)
        set_tip(self.align_btn, self.ALIGN_TIP if enabled else why)

    def refresh_gap_readout(self):
        """
        Recompute the box against whatever stack is set up now.

        The numbers in it describe the absorber, so changing the absorber, or
        loading a different stack, leaves the sentence describing a material
        that is no longer in the device. It used to be written once, when the
        analysis ran, and then left to go stale in view.
        """
        try:
            stack = self.get_stack_fn()
        except Exception:
            return
        self._update_gap_readout(getattr(self, "results", []) or [],
                                 stack["layers"], stack["activeLayer"])

    def _update_gap_readout(self, results, layers, active):
        """Compare the EQE-derived gap against the Tauc gap of the tabulated k."""
        from tmm.bandgap import tauc_bandgap

        self._gap_material = layers[active] if 0 <= active < len(layers) else None
        self._gap_active = active
        gaps = [r.eg_pv_ev for r in results if np.isfinite(r.eg_pv_ev)]
        if self._gap_material is None:
            self.gap_label.setText(
                "The absorber is the front or the exit layer, so there is no gap "
                "to read. Set it with the Active radio button on the Stack definition tab.")
            self._set_align_state(False, self.ALIGN_NO_ABSORBER)
            return

        # read inside the measured range only: beyond it nk() holds the edge
        # value, and a Tauc line fitted there is a gap nobody measured
        grid = np.asarray(self.db.wavelength, dtype=float)
        lo, hi = self.db.coverage_nm(self._gap_material)
        lam = grid[(grid >= lo) & (grid <= hi)] if np.isfinite(lo) else grid
        tauc = tauc_bandgap(lam, np.imag(self.db.nk(self._gap_material, lam)))

        # With no measurement the tabulated gap is still worth showing: it is
        # the number every generation profile in the tab is computed against,
        # and seeing it before running anything is how a badly aligned absorber
        # gets caught early. Saying only "no usable EQE edge" threw it away.
        if not gaps:
            if np.isfinite(tauc.eg_ev):
                # Plain text with the same spelling the rest of this method
                # uses. SymbolLabel escapes what it is given before it marks up
                # the symbols it knows, so a hand-written <sub> arrives on
                # screen as the literal characters.
                self.gap_label.setText(
                    f"Eg,Tauc of {self._gap_material}: {tauc.eg_ev:.4f} eV, from "
                    f"the tabulated k. Run the analysis to compare it against "
                    f"the devices' own EQE edge."
                    + (f"  Tauc fit is suspect: {tauc.warning}." if tauc.warning else ""))
            else:
                self.gap_label.setText(
                    f"No Tauc gap could be extracted from {self._gap_material}: "
                    f"{str(tauc.message).rstrip('.')}. Align n,k needs one, so it is off for this "
                    f"material.")
            self._set_align_state(False, self.ALIGN_NEEDS_RUN if np.isfinite(tauc.eg_ev)
                                  else self.ALIGN_NO_TAUC)
            return

        mean_pv = float(np.mean(gaps))
        spread = float(np.ptp(gaps)) if len(gaps) > 1 else 0.0

        text = (f"Eg,PV from the EQE edge: {mean_pv:.4f} eV mean over {len(gaps)} device(s)"
                + (f", spread {spread*1000:.0f} meV" if len(gaps) > 1 else "") + ".  ")
        if np.isfinite(tauc.eg_ev):
            diff_mev = (mean_pv - tauc.eg_ev) * 1000
            text += (f"Eg,Tauc of {self._gap_material}: {tauc.eg_ev:.4f} eV.  "
                     f"Mismatch {diff_mev:+.0f} meV.")
            # Two gaps for the same material, side by side, is a fair thing to
            # be confused by: the number in brackets is part of the material's
            # NAME and is its E04, the energy where absorption reaches
            # 1e4 per cm, while the one reported here is the Tauc extrapolation.
            # They are different definitions and they do not agree, so the line
            # said 'FA0.8Cs0.2PbI3 [1.58] ... 1.5628 eV' with nothing to say why.
            named = _named_gap_ev(self._gap_material)
            if named is not None and abs(named - tauc.eg_ev) * 1000 >= 5:
                text += (f"  The [{named:.2f}] in the name is its E04, a "
                         f"different threshold, not a second Tauc value.")
            # The consequence of a mismatch is an explanation, not a result, so it
            # lives behind the info dot with everything else that only needs
            # reading once. The warning that there IS a mismatch stays in view.
            if tauc.warning:
                text += f"  Tauc fit is suspect: {tauc.warning}."
            if abs(diff_mev) >= 20:
                text += "  Mismatch is significant."
                self.gap_info.set_info(
                    f"The tabulated optical constants of {self._gap_material} describe a "
                    f"gap {diff_mev:+.0f} meV from the device's. Everything near the "
                    f"absorption edge, Tf and the generation profile included, is "
                    f"computed for the wrong material. Align n,k to fix it.")
            else:
                self.gap_info.set_info(
                    "Shift the absorber's wavelength axis so its Tauc gap lands on the "
                    "measured Eg,PV, register the result as a new material, and point "
                    "the stack at it.")
            self._set_align_state(True)
        else:
            text += (f"Could not extract a Tauc gap from {self._gap_material}: "
                     f"{str(tauc.message).rstrip('.')}. Align n,k needs one, so it is off for this "
                     f"material.")
            self._set_align_state(False, self.ALIGN_NO_TAUC)
        self.gap_label.setText(text)

    def open_bandgap_dialog(self):
        if not self.results or not getattr(self, "_gap_material", None):
            return
        dlg = BandgapAlignDialog(
            self.db, self._gap_material, self.results, self._gap_active,
            on_apply=self._apply_shifted_material, parent=self.window(),
            edge_fn=self._absorber_edge_fn())
        dlg.exec()
        if dlg.applied is not None and dlg.repeats():
            self._align_until_converged(dlg)

    def _align_until_converged(self, dlg, rounds: int = 5, tol_ev: float = 5e-4):
        """Refit, then align again on the new thicknesses, until the modeled
        E_g,PV is within tol_ev of the target.

        The thickness fit to R trades the absorber thickness against its n, so
        every alignment moves the fitted thickness and that moves the modeled
        edge again (worked example: 0.5 to 2.3 meV left after one round from a
        5 to 8 nm error, under 0.5 meV after two). Each round starts from the
        original material, so the rounds do not accumulate copies."""
        target, idx = dlg.target_spin.value(), dlg.device_combo.currentData()
        history = [dlg.applied[1]]
        mismatch = float("nan")
        for _ in range(rounds):
            self.run_analysis()
            if not self.results or not getattr(self, "_gap_material", None):
                break
            again = BandgapAlignDialog(
                self.db, self._gap_material, self.results, self._gap_active,
                on_apply=self._apply_shifted_material, parent=self.window(),
                edge_fn=self._absorber_edge_fn())
            if idx is not None:
                again.device_combo.setCurrentIndex(again.device_combo.findData(idx))
            again.target_spin.setValue(target)
            mismatch = again._model_pv(idx) - target
            if not np.isfinite(mismatch) or abs(mismatch) < tol_ev:
                break
            again._apply()
            if again.applied is None:
                break
            history.append(again.applied[1])
        else:
            self.run_analysis()
            mismatch = (BandgapAlignDialog(
                self.db, self._gap_material, self.results, self._gap_active,
                parent=self.window())._model_pv(idx) - target) if self.results else float("nan")
        shifts = ", ".join(f"{d:+.2f}" for d in history)
        verdict = ("aligned" if np.isfinite(mismatch) and abs(mismatch) < tol_ev
                   else "NOT aligned, check the thickness fit")
        self.status_label.setText(
            self.status_label.plainText() + f"\nBandgap alignment {verdict}: modeled Eg,PV "
            f"{1000 * mismatch:+.2f} meV from the target {target:.4f} eV after "
            f"{len(history)} shift(s) of the original n,k ({shifts} nm), thicknesses refitted "
            f"after each.")

    def _absorber_edge_fn(self):
        """For the bandgap dialog: edge_fn(lam, n, k, results), the E_g,PV of
        the modeled absorber absorptance with (lam, n, k) put in the absorber,
        on each result's own fitted thicknesses and this tab's roughness, as the
        analysis computes it; averaged over the results. None if the stack is
        not usable."""
        ctx = self._model_context()
        if ctx is None:
            return None
        from tmm.bandgap import eg_pv_from_eqe
        from tmm.stack import run_tmm
        sigma, k_interface, Lc = self.current_roughness()
        active = ctx["active"]
        grid = ctx["lam"]

        def edge_fn(lam_nk, n_nk, k_nk, results):
            n = np.array(ctx["n"], dtype=complex)
            n[:, active] = (np.interp(grid, lam_nk, n_nk)
                            + 1j * np.interp(grid, lam_nk, k_nk))
            vals = []
            for r in results:
                th = np.array(ctx["base_thicknesses"], dtype=float)
                for i, v in (getattr(r, "fitted_thicknesses", None) or {}).items():
                    th[int(i)] = float(v)
                full = run_tmm(n, th, grid, n0=1.0, is_front_glass=ctx["is_glass"],
                               d_front_nm=ctx["d_front_nm"],
                               is_back_incoherent=ctx["is_back_incoherent"],
                               d_back_nm=ctx["d_back_nm"], sigma=sigma,
                               k_interface=k_interface, Lc=Lc,
                               incoherent=ctx["incoherent"])
                A = np.interp(r.wavelength_nm, grid, full.layer_absorbance[active])
                try:
                    vals.append(eg_pv_from_eqe(r.wavelength_nm, A).eg_ev)
                except Exception:
                    continue
            vals = [v for v in vals if np.isfinite(v)]
            return float(np.mean(vals)) if vals else float("nan")
        return edge_fn

    def _apply_shifted_material(self, name: str, point_stack_at_it: bool,
                                replaces: str | None = None):
        """Called back when the dialog has registered the shifted n,k pair."""
        if self.on_absorber_material_changed is not None:
            self.on_absorber_material_changed(self._gap_active, name,
                                              point_stack_at_it, replaces)
        self.refresh_stack()
        if point_stack_at_it:
            self.status_label.setText(
                f"Active layer now uses {name!r}. The thicknesses on record were fitted "
                f"against the previous optical constants: click Run analysis again to refit "
                f"them and recompute Tf with the aligned n,k.")

    # -- output -------------------------------------------------------------

    @staticmethod
    def _cell_text(key, value):
        """One table cell, with nanometers written as whole numbers.

        The house rule is that nothing in nm carries decimals: no film is made
        to a tenth of a nanometer and no column here can be read at that
        precision. The stack table has enforced it since 4.73, and this table,
        added later, did not, so a fitted absorber came out as 698.654 nm.

        Matched on "(nm)" exactly rather than on "nm", because the two slope
        columns are headed (nm⁻¹) and sit around 1e-5, where rounding to whole
        numbers would print every one of them as zero.
        """
        if isinstance(key, str) and key.endswith("(nm)"):
            try:
                v = float(value)
            except (TypeError, ValueError):
                return fmt_value(value)
            return "" if not np.isfinite(v) else f"{v:.0f}"
        return fmt_value(value)

    def _restore_fitted_on_rows(self):
        """Put the fitted values back after the rows have been rebuilt.

        refresh_stack destroys every row and builds it again, and it runs on
        every switch back to this tab. The fitted values appeared after an
        analysis and then vanished the first time the user looked at another
        tab, which is why they were reported as missing. Remembered by material
        name rather than by row index, exactly as the fit brackets are: a layer
        that was renamed or removed loses its value instead of inheriting
        somebody else's.
        """
        for row in self.layer_rows:
            name = self._row_material(row)
            text, hit = self._fitted_by_material.get(name, ("", False))
            row.set_fitted(text, hit)

    def _row_material(self, row):
        """The material a row refers to, which is what its value is keyed on."""
        stack = self.get_stack_fn()
        layers = stack.get("layers") or []
        return layers[row.index] if 0 <= row.index < len(layers) else str(row.index)

    def _apply_fitted_to_stack(self):
        """Write this analysis's fitted thicknesses into the Stack tab."""
        fitted = [r.fitted_thicknesses for r in (self.results or [])
                  if r.fitted_thicknesses]
        if len(fitted) != 1:
            return
        applier = getattr(self.window(), "apply_fitted_thicknesses", None)
        if applier is None:
            QMessageBox.information(self, "Not available",
                                    "This window cannot write to the stack.")
            return
        applied = applier(fitted[0]) or fitted[0]
        self.refresh_stack()
        self.status_label.setText(
            "Applied to the stack: "
            + ", ".join(f"[{i}] {v:.0f} nm" for i, v in sorted(applied.items()))
            + ".  The stack tab now holds these, and Tf and the parasitic "
              "absorptance will be recomputed from them on the next run.")

    def _sync_apply_fit_button(self):
        """Enable the write-back only when one device's fit can define the stack."""
        if not hasattr(self, "apply_fit_btn"):
            return
        fitted = [r for r in (self.results or []) if r.fitted_thicknesses]
        self.apply_fit_btn.setEnabled(len(fitted) == 1)
        if not fitted:
            self.apply_fit_btn.setToolTip(
                "Run an analysis with thickness fitting on, and this writes the "
                "fitted thicknesses into the Stack definition tab.")
        elif len(fitted) > 1:
            self.apply_fit_btn.setToolTip(
                f"{len(fitted)} devices were each fitted against their own "
                f"reflectance, so there is no single thickness to write. The "
                f"per-device values are in the results table and on the rows "
                f"above. Load one device to write its fit back.")
        else:
            self.apply_fit_btn.setToolTip(
                "Write this device's fitted thicknesses into the Stack "
                "definition tab and recompute from them.")

    def _show_fitted_on_rows(self, results):
        """Put each layer's fitted thickness back on its own row in the checklist.

        The checklist is per stack and the fit is per device, so with one device
        the row shows its number and with several it shows the range across
        them, which is the quantity worth seeing there: a spread of a few
        nanometers across five cells is agreement, and a spread of a hundred is
        not. The per-device numbers are in the results table, one column.
        """
        fitted = [r.fitted_thicknesses for r in results if r.fitted_thicknesses]
        bound = [r.fit_at_bound for r in results if r.fit_at_bound]
        self._fitted_by_material = {}
        for row in self.layer_rows:
            values = [f[row.index] for f in fitted if row.index in f]
            if not values:
                row.set_fitted("")
                continue
            hit = any(row.index in b for b in bound)
            if len(values) == 1:
                one = next(r for r in results if row.index in r.fitted_thicknesses)
                text = nm_with_error(values[0], one.fit_stat_errors.get(row.index))
            else:
                lo, hi = min(values), max(values)
                text = (f"{lo:.0f}-{hi:.0f} nm" if round(hi) != round(lo)
                        else f"{lo:.0f} nm")
            row.set_fitted(text, hit)
            self._fitted_by_material[self._row_material(row)] = (text, hit)

    def _fill_table(self, results):
        self.table.setRowCount(len(results))
        for r, res in enumerate(results):
            row = res.summary_row()
            for c, key in enumerate(SUMMARY_COLUMNS):
                item = QTableWidgetItem(self._cell_text(key, row[key]))
                if key == "Performance":
                    from .theme import status_color
                    role = {"GREEN": "ok", "YELLOW": "warn", "RED": "fail"}.get(
                        str(row[key]).strip().upper())
                    if role:
                        item.setForeground(QBrush(QColor(status_color(role))))
                        bold = item.font()
                        bold.setBold(True)
                        item.setFont(bold)
                # A thickness that stopped on its bracket was set by the bracket
                # and not by the data. That already appears in the notes, but a
                # note is a paragraph and this is a number in a table: the point
                # of the color is that it is visible without reading anything.
                # Same idea for fC(0): a number the data does not support is
                # still printed, because it is the best the fit could do, but
                # it is printed in the color that means "read the note". On
                # the cell that prompted this the window was 2 nm wide and 85
                # nm from the origin, and the table showed 0.0950 with nothing
                # to distinguish it from a measurement.
                flag = ""
                if key == "fC(0) vs α⁻¹":
                    flag = getattr(res.strong, "unsupported", "")
                elif key == "fC(0) vs ⟨x⟩" and res.strong_moment is not None:
                    flag = getattr(res.strong_moment, "unsupported", "")
                if flag:
                    item.setForeground(QBrush(BOUND_COLOUR))
                    item.setToolTip("Not supported by the data: " + flag
                                    + ". See the fit warnings below the table.")
                else:
                    fit = (res.strong if key == "fC(0) vs α⁻¹" else
                           res.strong_moment if key == "fC(0) vs ⟨x⟩" else None)
                    note = getattr(fit, "caution", "") if fit is not None else ""
                    if note:
                        item.setToolTip("Extrapolated: " + note + ".")
                # the three numbers the tab is run for, in bold (2026-11-19)
                if key in RESULT_COLUMNS:
                    font = item.font()
                    font.setBold(True)
                    item.setFont(font)
                self.table.setItem(r, c, item)
        # squeeze to the window rather than to the contents: eighteen columns at
        # their natural width do not fit, and a table you scroll sideways cannot
        # be read across, which is exactly what these paired columns are for
        fit_columns(self.table)

    def _summary_text(self) -> str:
        """The summary table, the same rows and formatting the CSV gets."""
        rows = [res.summary_row() for res in self.results]
        return rows_text(SUMMARY_COLUMNS, [
            [value if isinstance(value, str)
             else ("" if not np.isfinite(value) else f"{value:.6g}")
             for value in (row[key] for key in SUMMARY_COLUMNS)]
            for row in rows])

    def export_summary(self):
        if not self.results:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export summary", "IQE_summary.csv",
                                              "CSV files (*.csv);;All files (*)")
        if not path:
            return
        rows = [res.summary_row() for res in self.results]
        try:
            # csv.writer, not a manual join: the "Eg,PV (eV)" header contains a
            # comma, so joining by hand wrote a header with one more field than
            # every data row and every column after it was read one place out.
            # Device labels come from file names and can contain commas too.
            with open(path, "w", newline="", encoding=CSV_ENCODING) as f:
                writer = csv.writer(f)
                writer.writerow(SUMMARY_COLUMNS)
                for row in rows:
                    writer.writerow([
                        value if isinstance(value, str)
                        else ("" if not np.isfinite(value) else f"{value:.6g}")
                        for value in (row[key] for key in SUMMARY_COLUMNS)
                    ])
        except Exception as e:
            QMessageBox.critical(self, "Export failed", str(e))
            return
        QMessageBox.information(self, "Exported", f"Wrote {len(rows)} device(s) to:\n{path}")

    def export_spectra(self):
        """Per-wavelength export for one device. Devices are on their own
        wavelength grids, so they cannot share a single table."""
        if not self.results:
            return
        idx = max(self.file_table.currentRow(), 0)
        if idx >= len(self.results):
            idx = 0
        res = self.results[idx]
        # Readable names, and no duplicates: this used to export res.iqe twice,
        # once as "IQE" and once as "IQE_active", while the modeled quantities
        # that explain the curve were not exported at all.
        columns = {
            "External quantum efficiency": res.eqe,
            "Internal quantum efficiency of the absorber": res.iqe,
            "Internal quantum efficiency of the whole device": res.iqe_overall,
            "Absorbed fraction (EQE divided by this gives the IQE)": res.absorbed_fraction,
            "Tf: fraction of non-reflected light reaching the absorber": res.Tf,
            "Absorption coefficient of the absorber [cm⁻¹]": res.alpha_cm1,
        }
        if res.R_used is not None:
            columns["Total reflectance (measured)"] = res.R_used
        if res.T_used is not None:
            columns["Total transmittance (used in 1 - R - T)"] = res.T_used
        if res.R_model is not None:
            columns["Total reflectance (modeled at the fitted thicknesses)"] = res.R_model
        if res.A_active is not None:
            columns["Absorptance of the absorber (modeled)"] = res.A_active
        if res.A_par is not None:
            columns["Parasitic absorptance of all other layers (modeled)"] = res.A_par

        # the columns are named by role, so which material and which thicknesses
        # they describe belongs in the header
        stack = self.get_stack_fn()
        layers, active = stack["layers"], stack["activeLayer"]
        notes = [
            f"Device: {res.label}",
            f"Absorber: [{active}] {layers[active]}, {res.thickness_nm:.0f} nm",
            f"IQE method: {self.method_combo.currentText()}",
            # Written into every export, because a file of numbers outlives the
            # window that produced it and half of these rows may be interpolated.
            "Measurement grid: " + (
                f"interpolated to {_refine_of(self.devices, res.label)} points per "
                f"measured point; interpolated points are not independent and the "
                f"standard errors below are optimistic"
                if _refine_of(self.devices, res.label) > 1 else "as measured"),
            "Stack, front to exit: " + " / ".join(f"[{i}] {m}" for i, m in enumerate(layers)),
        ]
        if res.fitted_thicknesses:
            notes.append("Fitted thicknesses: " + ", ".join(
                f"[{i}] {layers[i]} = "
                + nm_with_error(v, res.fit_stat_errors.get(i))
                + (f" (on its {res.fit_at_bound[i]}imum)" if i in res.fit_at_bound else "")
                for i, v in sorted(res.fitted_thicknesses.items())))
            notes.append(f"Reflectance fit cost: {res.fit_cost:.6g}, converged: {res.fit_success}")
        if np.isfinite(res.eg_pv_ev):
            notes.append(f"Eg,PV from the EQE edge: {res.eg_pv_ev:.4f} eV")
        notes.append(f"fC(0) = {res.strong.fc0_text()}")
        notes.append(provenance.build_line())

        dlg = ExportDataDialog(res.wavelength_nm, columns, parent=self,
                               title=f"Export spectra: {res.label}", notes=notes)
        dlg.exec()

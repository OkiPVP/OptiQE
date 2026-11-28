"""
Collection model tab: the analytical fC(x) expressions, as a calculator and as a fit.

Material agnostic by design. Nothing here assumes a perovskite, a thickness, or a
transport regime; the user picks the model and supplies the parameters. Two modes:

  Calculator   evaluate fC(x) and the IQE it implies for parameters typed in.
               Needs no measurement, which makes the tab useful for exploring the
               models before any data exists.

  Fit          adjust at most two parameters against a measured IQE spectrum
               loaded on the IQE tab, through the TMM generation profile.

Everything here happens at the IQE level, IQE = EQE / (1 - R - T - A_par). That
is the level the collection models are written at: fC(x) is the fraction of the
carriers generated at depth x that reach a contact, and it says nothing about
how many carriers were generated. Comparing a model of fC against a measured
EQE asks it to account for the optics as well, and the optics are already known
from the transfer-matrix solve, so the sensible thing is to divide them out of
the measurement rather than multiply them into the model. Versions up to 4.44
did the latter.

Choosing the model is the user's call, and it is a physical decision the software
cannot make: a drift model and an ambipolar diffusion model describe mutually
exclusive situations (an unscreened field versus a field screened by mobile
ions), and applying both to the same short-circuit spectrum would be
inconsistent. The tab shows each model's assumptions and flags parameter
combinations that leave its validity domain, but it does not choose for you.
"""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QFormLayout, QGroupBox, QLabel,
    QPushButton, QCheckBox, QComboBox, QDoubleSpinBox, QTableWidget,
    QTableWidgetItem, QHeaderView, QMessageBox, QScrollArea, QApplication,
)

from tmm.fc_models import (AMBIPOLAR_MODELS, CANONICAL_MODELS, CELL_TYPES,
                           DATA_BRACKET_SIGMAS, MODELS, NM_PER_CM, length_from_three,
                           cell_type_of, fc_from_pair, material_bracket, material_class,
                           validity_warnings)
from tmm.measurement_error import describe_reduced_chi2
from tmm.fc_fit import (MAX_FREE_PARAMS, MIN_A_ACTIVE_FOR_IQE, FCConstraint,
                        max_free_params,
                        build_profile_context, check_feasibility, fit_fc,
                        absorber_share, model_iqe)
from tmm.stack import front_stack_transmission, run_tmm

from .export_dialog import ExportDataDialog
from .rich_combo import RichComboBox
from .landscape_dialog import LandscapeDialog, ScanParam
from .plot_canvas import FCPlot
from .notation import (RichTextButton, RichTextCheckBox, ScientificSpinBox,
                       SymbolLabel, fmt_value, richify, set_tip)
from .clipboard import copy_button, rows_text
from .scroll_guard import harden_focus
from .work import announced
from .theme import compact_combo, muted, size_to_value, style_result_table

PARAM_COLUMNS = ["Parameter", "Value", "Unit", "Fit", "Min", "Max", "Fit value"]

#: A fitted value that stopped on its own bracket, in the color the IQE tab
#: uses for the same thing. The value is a limit rather than a measurement, and
#: that belongs on the number itself, not only in the paragraph about it.
BOUND_COLOUR = QColor("#c0392b")


def landscape_in_display_units(model, base):
    """The cost landscape's parameters in the units of the parameter table.

    Lengths are stored in cm and scanned in nm, as they are entered. The dialog
    works in the display units throughout, so the objective and the extras are
    handed back through `to_model`, which returns the model's own units.
    Returns (ScanParam list, base values as shown, to_model).
    """
    scale = {p.key: _display(p)[1] for p in model.params}

    def to_model(params):
        return {k: (v / scale[k] if k in scale else v) for k, v in params.items()}

    scan_params = []
    for p in model.params:
        unit, factor = _display(p)
        scan_params.append(ScanParam(p.key, p.symbol, base[p.key] * factor,
                                     p.lo * factor, p.hi * factor, log=p.log, unit=unit))
    base_shown = {k: (v * scale[k] if k in scale else v) for k, v in base.items()}
    return scan_params, base_shown, to_model


def _display(param):
    """Lengths are stored in cm but entered in nm, which is how everything else
    in this tool is expressed. Returns (unit label, cm -> display factor)."""
    if param.unit == "cm":
        return "nm", NM_PER_CM
    if param.unit == "cm⁻¹":            # a slope, shown per nm like the IQE tab's
        return "nm⁻¹", 1.0 / NM_PER_CM
    return param.unit, 1.0


def _spin_for(unit: str):
    """A value field for a parameter shown in `unit`: whole numbers for nm,
    full stored precision for a slope per nm, four decimals otherwise."""
    if unit == "nm":
        return ScientificSpinBox(decimals=0)
    if unit == "nm⁻¹":
        return ScientificSpinBox(decimals=4, precision=12)
    if unit == "":                      # fC(0), fC(d): held as measured, shown to four
        return ScientificSpinBox(decimals=4, precision=12)
    return ScientificSpinBox(decimals=4)


def _fmt_shown(value: float, unit: str) -> str:
    """A fitted value as the table and the report write it: no decimals on nm."""
    return f"{value:.0f}" if unit == "nm" else fmt_value(value, 4)


class ParamRow:
    def __init__(self, param, table, row: int, on_change):
        self.param = param
        unit, factor = _display(param)
        self.factor = factor

        self._row = row
        table.setItem(row, 0, QTableWidgetItem(param.symbol))
        table.item(row, 0).setToolTip(param.note)

        # Significant figures rather than decimal places, and capped at the
        # width of a number instead of taking the whole column: the bounds
        # column was 1100 px wide and read 1000000.0000.
        self.value = size_to_value(_spin_for(unit), "-1.0000e+09")
        self.value.setRange(param.lo * factor, param.hi * factor)
        self.value.setValue(param.default * factor)
        self.value.valueChanged.connect(on_change)
        table.setCellWidget(row, 1, self.value)

        table.setItem(row, 2, QTableWidgetItem(unit))

        self.fit = QCheckBox()
        self.fit.toggled.connect(on_change)
        holder = QWidget()
        lay = QHBoxLayout(holder)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.fit, alignment=Qt.AlignmentFlag.AlignCenter)
        table.setCellWidget(row, 3, holder)

        self.lo = size_to_value(_spin_for(unit), "-1.0000e+09")
        self.lo.setRange(param.lo * factor, param.hi * factor)
        self.lo.setValue(param.lo * factor)
        table.setCellWidget(row, 4, self.lo)

        self.hi = size_to_value(_spin_for(unit), "-1.0000e+09")
        self.hi.setRange(param.lo * factor, param.hi * factor)
        self.hi.setValue(param.hi * factor)
        table.setCellWidget(row, 5, self.hi)

        # A declared parameter keeps its value box and loses the rest. The
        # checkbox is disabled rather than absent so the column still reads as
        # a column, and the brackets go with it because a bracket on something
        # that cannot be fitted is furniture.
        if getattr(param, "fixed", False):
            self.fit.setEnabled(False)
            self.fit.setToolTip(
                "Declared, not fitted. " + param.note)
            for spin in (self.lo, self.hi):
                spin.setEnabled(False)
                spin.setToolTip("No bracket: this parameter is declared.")
            table.item(row, 0).setText(f"{param.symbol}  (declared)")

    def value_cgs(self) -> float:
        return self.value.value() / self.factor

    def bounds_cgs(self) -> tuple:
        return self.lo.value() / self.factor, self.hi.value() / self.factor

    def set_pinned(self, pinned: bool, why: str = "set by the constraint",
                   detail: str = ("Hard constraint is on, so this parameter is "
                                  "settled by the measured fC(0) and fC'(0), not "
                                  "by the IQE curve.")):
        """Mark this row as decided by the constraint rather than by the fit."""
        table = self.value.parent()
        while table is not None and not hasattr(table, "item"):
            table = table.parent()
        item = table.item(self._row, 0) if table is not None else None
        if item is None:
            return
        base = self.param.symbol
        item.setText(f"{base}  ({why})" if pinned else base)
        note = self.param.note
        if pinned:
            note += "  " + detail
        item.setToolTip(note)

    def set_value_cgs(self, v: float):
        self.value.blockSignals(True)
        self.value.setValue(v * self.factor)
        self.value.blockSignals(False)


class FCTab(QWidget):
    def __init__(self, get_stack_fn, is_front_glass_fn, db, collection_tab, parent=None):
        super().__init__(parent)
        self.get_stack_fn = get_stack_fn
        self.is_front_glass_fn = is_front_glass_fn
        self.db = db
        self.collection_tab = collection_tab

        self.rows: dict = {}
        #: the Fit ticks as the user left them, while the constraint holds them
        #: at "La only"; None when the constraint is not doing that
        self._ticks_before_pair: dict | None = None
        self.ctx = None
        self.devices = []
        self.last_fit = None
        self.last_fc = None
        self.last_eqe_model = None

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        outer.addWidget(scroll)
        content = QWidget()
        scroll.setWidget(content)
        layout = QVBoxLayout(content)

        # --- model ---------------------------------------------------------
        model_box = QGroupBox("Model")
        model_layout = QVBoxLayout(model_box)

        # The cell comes first and the models follow from it. Picking from a
        # flat list of six meant deciding which of three ambipolar forms
        # applied before deciding whether the cell was ambipolar at all, which
        # is the wrong way round and is how the general four-velocity form got
        # chosen for cells that had no use for it.
        # The canonical forms first (2026-11-12, Herman). They need fC(0) and
        # fC'(0), which the IQE tab measures, and leave one length to fit. The
        # models written in interface velocities and diffusion coefficients are
        # the same curves with more parameters than a spectrum determines, so
        # they are behind "Advanced".
        canon_row = QHBoxLayout()
        # Rich text (2026-11-25): every C of "fC(0) and fC'(0)" as a subscript.
        self.canonical_combo = RichComboBox()
        for key, m in CANONICAL_MODELS.items():
            self.canonical_combo.addItem(m.name, key)
        self.canonical_combo.currentIndexChanged.connect(self.rebuild_params)
        self.canonical_label = QLabel("Collection model:")
        canon_row.addWidget(self.canonical_label)
        canon_row.addWidget(self.canonical_combo, stretch=1)
        self.advanced_check = QCheckBox("Advanced")
        set_tip(self.advanced_check,
                "Show the models written in interface velocities and diffusion "
                "coefficients (minority-carrier diffusion, uniform field, the three "
                "ambipolar forms, the pn structure). The canonical forms describe "
                "the same ambipolar fC(x) with three numbers, two of which the IQE "
                "tab measures.")
        self.advanced_check.toggled.connect(self._on_advanced_toggled)
        # Its own row, at the left, above the model rows (Herman, 2026-11-19):
        # at the end of the canonical row it jumped from right to left when
        # ticking it hid the canonical label and combo beside it.
        adv_row = QHBoxLayout()
        adv_row.addWidget(self.advanced_check)
        adv_row.addStretch(1)
        model_layout.addLayout(adv_row)
        model_layout.addLayout(canon_row)

        cell_row = QHBoxLayout()
        self.cell_combo = QComboBox()
        for key, (label, _keys) in CELL_TYPES.items():
            self.cell_combo.addItem(label, key)
        self.cell_combo.currentIndexChanged.connect(self._on_cell_type_changed)
        self.cell_label = QLabel("Cell structure:")
        cell_row.addWidget(self.cell_label)
        cell_row.addWidget(self.cell_combo, stretch=1)
        model_layout.addLayout(cell_row)

        row = QHBoxLayout()
        self.model_combo = RichComboBox()
        self.model_combo.currentIndexChanged.connect(self.rebuild_params)
        self.model_label = QLabel("Collection model:")
        row.addWidget(self.model_label)
        row.addWidget(self.model_combo, stretch=1)
        model_layout.addLayout(row)
        self._populate_models()
        self.model_note = SymbolLabel("")
        self.model_note.setWordWrap(True)
        model_layout.addWidget(self.model_note)
        layout.addWidget(model_box)

        # --- parameters ----------------------------------------------------
        self.param_box = param_box = QGroupBox("Parameters")
        self._sync_param_box_title()
        param_layout = QVBoxLayout(param_box)
        self.param_table = QTableWidget(0, len(PARAM_COLUMNS))
        self.param_table.setHorizontalHeaderLabels(PARAM_COLUMNS)
        self.param_table.verticalHeader().setVisible(False)
        # Was Stretch, which gave the Max column every pixel the window had
        # and made a five-row table look like a spreadsheet with one enormous
        # field in it. Sized to the fields, with the parameter name taking
        # whatever is left.
        header = self.param_table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.param_table.setMinimumHeight(220)
        param_layout.addWidget(self.param_table)

        sync_row = QHBoxLayout()
        # The button that took d from the stack is gone. It was doing by hand
        # what the tab already did for itself on every model rebuild, and now
        # does before every calculate and every fit, so pressing it could only
        # ever confirm what was already true. Its message above the plots went
        # with it.
        self.seed_btn = RichTextButton("Seed from the IQE tab's fC(0)")
        self.seed_btn.clicked.connect(self.seed_from_taretto)
        self.seed_btn.setToolTip(
            "Use the model-free fC(0) from the strong-absorption analysis as a starting "
            "guess for the extraction velocity, holding the other parameters as typed.")
        sync_row.addWidget(self.seed_btn)
        sync_row.addStretch(1)
        param_layout.addLayout(sync_row)

        self.warn_label = SymbolLabel("")
        self.warn_label.setWordWrap(True)
        param_layout.addWidget(self.warn_label)
        layout.addWidget(param_box)

        # --- actions -------------------------------------------------------
        # --- actions, in the order they are performed ------------------------
        #
        # Load, then choose a device, then a range, then calculate, then fit.
        # The box used to open with Calculate, which is the step that needs
        # nothing loaded, and buried the button that loads the measurement
        # underneath the settings that describe it. Reading down the box now
        # follows the work: nothing below a control depends on anything above
        # it being skipped.
        act_box = QGroupBox("Evaluate and fit")
        act_layout = QVBoxLayout(act_box)

        # Calculate first: it is the one step that needs nothing loaded, and a
        # forward evaluation of the model is what most visits to this tab are
        # for. Everything under it is the fit, in the order the fit needs it.
        calc_row = QHBoxLayout()
        self.calc_btn = RichTextButton("Calculate fC(x) and IQE")
        self.calc_btn.clicked.connect(self.calculate)
        calc_row.addWidget(self.calc_btn)
        calc_row.addStretch(1)
        act_layout.addLayout(calc_row)

        load_row = QHBoxLayout()
        self.load_btn = QPushButton("Load measurements from the IQE tab")
        self.load_btn.setToolTip("Take the measurements loaded on the IQE tab, so that a model can be fitted to them.")
        self.load_btn.clicked.connect(self.load_devices)
        load_row.addWidget(self.load_btn)
        load_row.addStretch(1)
        act_layout.addLayout(load_row)

        fit_form = QFormLayout()
        self.device_combo = QComboBox()
        fit_form.addRow("Measured device:", self.device_combo)
        rng_row = QHBoxLayout()
        self.lam_min = QDoubleSpinBox()
        self.lam_min.setRange(1, 10000)
        self.lam_min.setDecimals(0)
        self.lam_min.setValue(350)
        self.lam_max = QDoubleSpinBox()
        self.lam_max.setRange(1, 10000)
        self.lam_max.setDecimals(0)
        self.lam_max.setValue(850)
        rng_row.addWidget(self.lam_min)
        rng_row.addWidget(QLabel("to"))
        rng_row.addWidget(self.lam_max)
        rng_row.addWidget(QLabel("nm"))
        rng_row.addStretch(1)
        fit_form.addRow("Fit wavelength range:", rng_row)
        act_layout.addLayout(fit_form)

        # Calculate leads the action row and the three that act on a fit follow
        # it, so the one button that works with no measurement is not sitting
        # among three that are grayed out until there is one.
        # Which measured quantity the fit reproduces. Immediately before the
        # button that runs it, because it changes what the fit means and not
        # merely how it is drawn.
        level_row = QHBoxLayout()
        level_row.addWidget(QLabel("Fit against:"))
        # Rich text (2026-11-25): the f of Tf as a subscript.
        self.level_combo = RichComboBox()
        self.level_combo.addItem(
            "Active layer  IQE = EQE / (1 - R - T - parasitic)", "iqe")
        self.level_combo.addItem(
            "Whole device  IQE = EQE / (1 - R - T)", "iqe_device")
        self.level_combo.addItem(
            "Front stack  IQE = EQE / [(1 - R - T) Tf]", "iqe_tf")
        # Redraw on a change, so the selector visibly does something without
        # the user having to know that Calculate is what applies it.
        self.level_combo.currentIndexChanged.connect(self._on_level_changed)
        compact_combo(self.level_combo, chars=34)
        set_tip(self.level_combo,
                "Both divide the measured EQE by an absorptance the optical "
                "model computed; they differ in which one.<br><br>"
                "<b>Active layer</b> divides by the absorber's own absorptance, "
                "so the parasitic layers are removed from the measurement "
                "before the transport model sees it. This is the level the "
                "fC(x) models are written at.<br><br>"
                "<b>Whole device</b> divides by everything the stack absorbed. "
                "It is the IQE usually quoted, and it charges the absorber with "
                "the parasitic losses, so a fitted collection efficiency comes "
                "out lower by roughly the parasitic fraction.<br><br>"
                "<b>Front stack</b> divides by (1 - R - T) times Tf, the share of "
                "the non-reflected light that crosses the front layers. It "
                "removes the front layers' losses for one pass and leaves those "
                "of the layers behind the absorber in.")
        level_row.addWidget(self.level_combo, stretch=1)
        act_layout.addLayout(level_row)

        fit_row = QHBoxLayout()
        self.fit_btn = QPushButton("Fit to IQE")
        self.fit_btn.clicked.connect(self.run_fit)
        self.fit_btn.setEnabled(False)
        self.landscape_btn = QPushButton("Cost landscape...")
        self.landscape_btn.clicked.connect(self.open_landscape)
        self.landscape_btn.setEnabled(False)
        self.landscape_btn.setToolTip(
            "Walk one or two parameters and look at the cost surface. This is how to "
            "tell a determined parameter from one the optimizer merely landed on.")
        self.export_btn = QPushButton("Export...")
        self.export_btn.setToolTip("Save what this tab has calculated to a file.")
        self.export_btn.clicked.connect(self.export)
        self.export_btn.setEnabled(False)
        self.copy_btn = copy_button(
            self.clipboard_text,
            "Copy the model and the measurement as columns: fC(x) first, then "
            "the IQE it produces, and after a fit the measured EQE, R and both "
            "measured IQEs beside the fitted one.")
        self.copy_btn.setEnabled(True)
        fit_row.addWidget(self.fit_btn)
        fit_row.addWidget(self.landscape_btn)
        fit_row.addWidget(self.export_btn)
        fit_row.addWidget(self.copy_btn)
        fit_row.addStretch(1)

        con_row = QHBoxLayout()
        # Plain text, not HTML: RichTextCheckBox puts its argument through
        # richify, which escapes first, so markup handed in here arrives on
        # screen as its own source code.
        self.constrain_check = RichTextCheckBox(
            "Constrain to fC(0) and fC'(0) from the IQE tab")
        self.constrain_check.setToolTip(
            "Require the model to reproduce the intercept and slope that the "
            "strong-absorption analysis measured, IQE = fC(0) + fC'(0)⟨x⟩.\n\n"
            "These are properties of the same fC(x) the model describes, so this "
            "enforces consistency between the transport model, the TMM generation "
            "profile and the linear-limit analysis.\n\n"
            "The slope is taken against ⟨x⟩, the first moment of the generation "
            "profile, not against α⁻¹: the expansion is exact to first order in "
            "⟨x⟩, while α⁻¹ is the Beer-Lambert special case a stack with a back "
            "reflector does not satisfy.")
        self.constrain_check.toggled.connect(self._on_param_changed)
        # `clicked` rather than `toggled`, so restoring a saved state does not
        # open a modal nobody asked for and a headless test does not wait on it.
        self.constrain_check.clicked.connect(self._warn_about_constraint)
        self._constraint_warned = False
        con_row.addWidget(self.constrain_check)

        self.constrain_mode = QComboBox()
        self.constrain_mode.addItems(["weighted by its error bar", "hard"])
        compact_combo(self.constrain_mode, chars=22)
        self.constrain_mode.setToolTip(
            "Weighted adds the two numbers as extra data points, each divided by "
            "its own sigma. Where the measurement is informative it constrains; "
            "where it is not, it steps back. fC'(0) is often unresolved, so this "
            "is the safer default.\n\n"
            "Hard forces the model to reproduce both exactly, which reduces the "
            "free parameter count but treats two uncertain numbers as certain.")
        self._constrain_mode_tip = self.constrain_mode.toolTip()
        self.constrain_mode.currentIndexChanged.connect(self._on_param_changed)
        con_row.addWidget(self.constrain_mode)
        con_row.addStretch(1)
        act_layout.addLayout(con_row)
        act_layout.addLayout(fit_row)
        layout.addWidget(act_box)

        self.status_label = SymbolLabel(
            "Pick a model, set the parameters, and click Calculate. No measurement is "
            "needed for that. To fit, load EQE files on the IQE tab first.")
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)

        self.plot = FCPlot()
        self.plot.setMinimumHeight(400)
        layout.addWidget(self.plot, stretch=1)

        # The fC(x) panel's y range: 0 to 1 by default, the curve alone so a
        # shallow U shape fills the panel, or typed.
        ylim_row = QHBoxLayout()
        ylim_row.addWidget(SymbolLabel("fC(x) axis:"))
        self.fc_ylim_combo = QComboBox()
        self.fc_ylim_combo.addItem("0 to 1", "unit")
        self.fc_ylim_combo.addItem("Fit the curve", "fit")
        self.fc_ylim_combo.addItem("Set by hand", "manual")
        self.fc_ylim_lo = ScientificSpinBox(decimals=4)
        self.fc_ylim_hi = ScientificSpinBox(decimals=4)
        for spin, v in ((self.fc_ylim_lo, 0.0), (self.fc_ylim_hi, 1.0)):
            spin.setRange(-1e3, 1e3)
            spin.setValue(v)
            spin.setFixedWidth(90)
        ylim_row.addWidget(self.fc_ylim_combo)
        ylim_row.addWidget(QLabel("from"))
        ylim_row.addWidget(self.fc_ylim_lo)
        ylim_row.addWidget(QLabel("to"))
        ylim_row.addWidget(self.fc_ylim_hi)
        ylim_row.addStretch(1)
        layout.addLayout(ylim_row)
        self.fc_ylim_combo.currentIndexChanged.connect(self._on_fc_ylim)
        self.fc_ylim_lo.valueChanged.connect(self._on_fc_ylim)
        self.fc_ylim_hi.valueChanged.connect(self._on_fc_ylim)
        self._on_fc_ylim()

        self._on_advanced_toggled(False)
        style_result_table(self.param_table, stretch_last=False)
        muted(self.model_note)
        harden_focus(self)

    # -- model / parameters -------------------------------------------------

    def _populate_models(self):
        """Fill the model list with the ones the chosen cell structure has.

        The row is hidden when the structure offers a single model, because a
        dropdown with one entry is a label that looks like a choice. Three of
        the four structures are in that position; only the ambipolar one has
        several forms worth choosing between.
        """
        cell = self.cell_combo.currentData() or next(iter(CELL_TYPES))
        keys = CELL_TYPES[cell][1]
        self.model_combo.blockSignals(True)
        self.model_combo.clear()
        for key in keys:
            m = MODELS[key]
            self.model_combo.addItem(f"{m.name}   [{m.equation}]", key)
        self.model_combo.setCurrentIndex(0)
        self.model_combo.blockSignals(False)
        single = len(keys) == 1
        advanced = self._advanced()
        self.model_combo.setVisible(advanced and not single)
        self.model_label.setVisible(advanced and not single)

    def _on_cell_type_changed(self, *_):
        self._populate_models()
        self.rebuild_params()

    def _advanced(self) -> bool:
        check = getattr(self, "advanced_check", None)
        return bool(check is not None and check.isChecked())

    def _canonical(self) -> bool:
        """Whether a canonical form is the model, i.e. Advanced is unticked."""
        return not self._advanced()

    def _on_advanced_toggled(self, *_):
        """Swap the canonical forms for the velocity models and back."""
        advanced = self._advanced()
        self.canonical_combo.setVisible(not advanced)
        self.canonical_label.setVisible(not advanced)
        self.cell_combo.setVisible(advanced)
        self.cell_label.setVisible(advanced)
        self._populate_models()
        # The constraint is how a velocity model is tied to fC(0) and fC'(0).
        # In a canonical form those two ARE the parameters, so it has nothing
        # to do and is taken off the page.
        for name in ("constrain_check", "constrain_mode"):
            widget = getattr(self, name, None)
            if widget is not None:
                widget.setVisible(advanced)
        self.rebuild_params()

    @property
    def model(self):
        if self._canonical():
            return CANONICAL_MODELS[self.canonical_combo.currentData()]
        return MODELS[self.model_combo.currentData()]

    def _iqe_values(self, res) -> dict:
        """{key: (value, sigma)} of what the IQE tab measured for one device,
        in the units of the model (the slope per cm). sigma is nan when the IQE
        tab has no error for the value."""
        out = {}
        s = getattr(res, "strong_moment", None)
        if s is None or not np.isfinite(getattr(s, "fc0", np.nan)):
            s = getattr(res, "strong", None)
        if s is not None and np.isfinite(getattr(s, "fc0", np.nan)):
            out["fc0"] = (float(s.fc0), float(getattr(s, "fc0_total", np.nan)))
            slope = float(getattr(s, "fc_prime", np.nan))
            lo, hi = getattr(s, "fc_prime_lo", np.nan), getattr(s, "fc_prime_hi", np.nan)
            # the spread across the windows that fit as well, else the
            # statistical error, as for the constraint
            sp = (0.5 * (hi - lo) if np.isfinite(lo) and np.isfinite(hi) and hi > lo
                  else float(getattr(s, "fc_prime_se", np.nan)))
            if np.isfinite(slope):
                out["fc_prime"] = (slope * NM_PER_CM, sp * NM_PER_CM)
        wk = getattr(res, "weak", None)
        mean = float(getattr(wk, "mean_fc", np.nan)) if wk is not None else np.nan
        if np.isfinite(mean):
            lo, hi = getattr(wk, "mean_fc_lo", np.nan), getattr(wk, "mean_fc_hi", np.nan)
            sm = 0.5 * (hi - lo) if np.isfinite(lo) and np.isfinite(hi) and hi > lo else np.nan
            out["fc_mean"] = (mean, float(sm))
        self._iqe_unsupported = getattr(s, "unsupported", "") if s is not None else ""
        return out

    def take_from_iqe(self, force: bool = False) -> bool:
        """
        Put fC(0), fC'(0) and <fC>, whichever the form has, from the IQE tab
        into the table, each with a bracket of +-3 sigma of the IQE tab's own
        error for it (fc_models.DATA_BRACKET_SIGMAS).

        The bracket is what a value may move over when its Fit box is ticked.
        A value is held by default. One whose error is not small against it
        (under three sigma from zero, or no error at all) gets no such bracket:
        it keeps the model's whole range and the note says so, because a
        bracket of +-3 sigma around an unresolved number is not a constraint.

        Done whenever the IQE tab has a new result for the device selected
        here, and not again until it changes, so a value typed over it stays.
        `force` is the button: take them now whatever was typed.
        """
        if not self._canonical() or "fc0" not in self.rows:
            return False
        results = getattr(self.collection_tab, "results", None)
        if not results:
            return False
        idx = max(self.device_combo.currentIndex(), 0)
        res = results[idx] if idx < len(results) else results[0]
        found = self._iqe_values(res)
        if "fc0" not in found:
            return False
        used = {k: v for k, v in found.items() if k in self.rows}
        stamp = (self.model.key, res.label, tuple(sorted(used.items())))
        if not force and stamp == getattr(self, "_iqe_pair_stamp", None):
            return False
        self._iqe_pair_stamp = stamp

        n_sigma = DATA_BRACKET_SIGMAS
        parts, loose = [], []
        self._iqe_brackets = {}
        for key, (value, sigma) in used.items():
            row = self.rows[key]
            row.set_value_cgs(value)
            f = row.factor
            shown = f"{value * f:.3e}" if key == "fc_prime" else f"{value * f:.4f}"
            unit = " nm⁻¹" if key == "fc_prime" else ""
            resolved = bool(np.isfinite(sigma) and sigma > 0 and abs(value) > n_sigma * sigma)
            if resolved:
                lo = max(value - n_sigma * sigma, row.param.lo)
                hi = min(value + n_sigma * sigma, row.param.hi)
                err = f"{sigma * f:.1e}" if key == "fc_prime" else f"{sigma * f:.4f}"
                parts.append(f"{row.param.symbol} = {shown} ± {err}{unit}")
                self._iqe_brackets[key] = (lo * f, hi * f, sigma * f)
            else:
                lo, hi = row.param.lo, row.param.hi
                parts.append(f"{row.param.symbol} = {shown}{unit}")
                loose.append(row.param.symbol)
            row.lo.setValue(lo * f)
            row.hi.setValue(hi * f)
        text = "From the IQE tab (" + res.label + "): " + ", ".join(parts) + "."
        if self._iqe_brackets:
            text += (f" Each is held unless its Fit box is ticked; ticked, it may move "
                     f"within ±{n_sigma:g}σ of that error, which is its Min and Max.")
        if loose:
            text += (f" {', '.join(loose)}: the IQE tab's error is not under a third "
                     f"of the value, so there is no ±{n_sigma:g}σ bracket and a fit "
                     f"would move it over its whole range. Hold it, or use the "
                     f"form with the other quantity.")
        # the field-free forms close with three numbers: say what they give
        if ("field_V_per_cm" not in self.rows and "d" in self.rows
                and all(k in found for k in ("fc0", "fc_prime", "fc_mean"))):
            d_cm = self.rows["d"].value_cgs()
            L3 = length_from_three(d_cm, found["fc0"][0], found["fc_prime"][0],
                                   found["fc_mean"][0])
            sym = "La" if "La" in self.rows else "L"
            if np.isfinite(L3):
                text += (f" With no fit, fC(0), fC'(0) and ⟨fC⟩ together give "
                         f"{sym} = {L3 * NM_PER_CM:.0f} nm.")
            else:
                text += (f" No {sym} reproduces fC(0), fC'(0) and ⟨fC⟩ together, "
                         f"so the three are not consistent with this form.")
        if getattr(self, "_iqe_unsupported", ""):
            text += (f" The IQE tab flags this fC(0) as not supported by the data "
                     f"({self._iqe_unsupported}); whatever is fitted here inherits it.")
        self._iqe_note = text
        self.status_label.setText(text)
        self._on_param_changed()
        return True

    def rebuild_params(self):
        m = self.model
        self.model_note.setText(f"{m.equation}. {m.description}")
        # 5.4.15: the pn structure has no single extraction velocity for fC(0) to
        # seed, so the button is off for it until the seeding is worked out
        if hasattr(self, "seed_btn"):
            pn = m.key == "pn_junction"
            canonical = self._canonical()
            self.seed_btn.setRichText(
                richify("Take the values from the IQE tab") if canonical
                else richify("Seed from the IQE tab's fC(0)"))
            self.seed_btn.setEnabled(not pn)
            self.seed_btn.setToolTip(
                "Not available for the pn structure yet: it has no single extraction "
                "velocity for fC(0) to seed." if pn else
                "Read the values of the strong-absorption fit on the IQE tab into the "
                "table again, over anything typed here. They are also taken on their "
                "own whenever that analysis is run again." if canonical else
                "Use the model-free fC(0) from the strong-absorption analysis as a starting "
                "guess for the extraction velocity, holding the other parameters as typed.")

        self.param_table.setRowCount(len(m.params))
        self.rows = {}
        self._ticks_before_pair = None      # the old rows, and their ticks, are gone
        for i, p in enumerate(m.params):
            self.rows[p.key] = ParamRow(p, self.param_table, i, self._on_param_changed)
        self._clear_fit_values()
        self.param_table.resizeRowsToContents()
        self._fit_table_height()
        self._apply_material_brackets(force=True)
        self._sync_param_box_title()
        self.sync_thickness(quiet=True)
        if self._canonical():
            # What is left to fit once the IQE tab has given the front values:
            # the diffusion length. In the drift form the field is held, since
            # the data fix one combination of L and E and not both.
            for key in ("La", "L"):
                if key in self.rows:
                    self.rows[key].fit.blockSignals(True)
                    self.rows[key].fit.setChecked(True)
                    self.rows[key].fit.blockSignals(False)
            self._iqe_pair_stamp = None
            self.take_from_iqe()
        self._on_param_changed()

    def showEvent(self, event):
        """Take d from the stack every time the tab comes forward.

        This is what the "Take d from the stack" button used to do on
        request. The thickness is not this tab's to own: it comes from the
        reflectance fit, and a stale copy here fits a transport model to a
        film of the wrong thickness without saying so."""
        super().showEvent(event)
        try:
            self.sync_thickness(quiet=True)
            self.take_from_iqe()
        except Exception:
            pass

    def _free_cap(self) -> int:
        """How many parameters this model allows to be fitted at once."""
        model = getattr(self, "model", None)
        return max_free_params(getattr(model, "key", "")) if model else MAX_FREE_PARAMS

    def _sync_param_box_title(self):
        cap = self._free_cap()
        cls = getattr(self, "_bracket_class", None)
        brackets = f"; brackets for {cls}" if cls else ""
        self.param_box.setTitle(f"Parameters (tick at most {cap} to fit{brackets})")

    def _fit_table_height(self):
        """Every row on view: the four-interface ambipolar model has seven, and a
        table capped at 220 px hid two of them behind a scroll bar."""
        t = self.param_table
        rows = sum(t.rowHeight(i) for i in range(t.rowCount()))
        h = t.horizontalHeader().height() + rows + 2 * t.frameWidth() + 4
        if t.horizontalScrollBar().isVisible():
            h += t.horizontalScrollBar().height()
        t.setMinimumHeight(max(h, 120))
        t.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

    def _apply_material_brackets(self, force: bool = False):
        """Brackets of the lengths and diffusion coefficients for the absorber in
        the stack (fc_models.MATERIAL_RANGES), set again only when its class
        changes, so brackets typed or restored from a project are kept."""
        try:
            stack = self.get_stack_fn()
            active = stack["activeLayer"]
            name = stack["layers"][active] if 0 <= active < len(stack["layers"]) else ""
        except Exception:
            return
        cls = material_class(name)
        if not force and cls == getattr(self, "_bracket_class", None):
            return
        self._bracket_class = cls
        for key, row in self.rows.items():
            br = material_bracket(key, cls)
            if br is None and not force:
                continue
            lo, hi = br if br is not None else (row.param.lo, row.param.hi)
            lo, hi = lo * row.factor, hi * row.factor
            row.lo.setValue(lo)
            row.hi.setValue(hi)
            v = row.value.value()
            if br is not None and not lo <= v <= hi:
                row.value.setValue(float(np.sqrt(lo * hi)) if row.param.log and lo > 0
                                   else 0.5 * (lo + hi))
        self._sync_param_box_title()

    def _show_fit_values(self, fit):
        """Write each fitted parameter into its own row, red on a bound.

        The values were reported only in the paragraph, as one line each
        among six, so reading what came out meant reading prose beside the
        table that asked the question. Same color rule as the thickness fit
        on the IQE tab: a value resting on its bracket is a limit."""
        col = PARAM_COLUMNS.index("Fit value")
        at_bound = set(getattr(fit, "at_bound", ()) or ())
        for i, p in enumerate(self.model.params):
            unit, factor = _display(p)
            if fit is None or p.key not in (fit.free_keys or ()):
                item = QTableWidgetItem("")
            else:
                item = QTableWidgetItem(_fmt_shown(fit.values[p.key] * factor, unit))
                if p.key in at_bound:
                    item.setForeground(QBrush(BOUND_COLOUR))
                    item.setToolTip("Stopped on its bracket, so this is a "
                                    "limit and not a value. Widen the bracket, "
                                    "or treat the parameter as undetermined.")
            item.setFlags(Qt.ItemFlag.ItemIsEnabled)
            self.param_table.setItem(i, col, item)

    def _clear_fit_values(self):
        col = PARAM_COLUMNS.index("Fit value")
        for i in range(self.param_table.rowCount()):
            item = QTableWidgetItem("")
            item.setFlags(Qt.ItemFlag.ItemIsEnabled)
            self.param_table.setItem(i, col, item)

    def _values(self) -> dict:
        return {k: r.value_cgs() for k, r in self.rows.items()}

    def _profile_depth(self):
        """
        How deep the generation profile runs, in cm, or None if there is none.

        The models are evaluated on this grid, so it is the depth they are asked
        about, which is not always the d they were given.
        """
        ctx = getattr(self, "ctx", None)
        return None if ctx is None else float(getattr(ctx, "d_cm", 0.0)) or None

    def _free_keys(self) -> list:
        if self._pair_mode():
            return ["La"] if "La" in self.rows else []
        return [k for k, r in self.rows.items() if r.fit.isChecked()]

    def _pair_mode(self) -> bool:
        """
        The constraint on an ambipolar model: La is the only free parameter.

        In the ambipolar case fC(x) = fC(0) cosh(x/La) + fC'(0) La sinh(x/La)
        whatever the interfaces do, so once fC(0) and fC'(0) are taken from the
        IQE tab nothing else is left to fit. The other models keep the older
        constraint, which adds the pair to the fit as two residuals.
        """
        return (self.constrain_check.isChecked()
                and self.model.key in AMBIPOLAR_MODELS)

    def _sync_pair_ticks(self, pair: bool) -> None:
        """Show La as the one ticked box while the constraint holds it so, and
        give the user's own ticks back when the constraint is lifted."""
        if pair and self._ticks_before_pair is None:
            self._ticks_before_pair = {k: r.fit.isChecked() for k, r in self.rows.items()}
        if pair:
            wanted = {k: k == "La" for k in self.rows}
        elif self._ticks_before_pair is not None:
            wanted, self._ticks_before_pair = self._ticks_before_pair, None
        else:
            return
        for k, r in self.rows.items():
            if getattr(r.param, "fixed", False) or k not in wanted:
                continue
            r.fit.blockSignals(True)
            r.fit.setChecked(wanted[k])
            r.fit.blockSignals(False)

    def _hard_constraint(self) -> bool:
        """Whether the fit is being driven by fC(0) and fC'(0) rather than by the IQE."""
        return (self.constrain_check.isChecked() and not self._canonical()
                and self.constrain_mode.currentText().startswith("hard"))

    def _on_param_changed(self):
        pair = self._pair_mode()
        self._sync_pair_ticks(pair)
        free = self._free_keys()
        # hard cap: once two are ticked, the rest cannot be
        at_cap = len(free) >= self._free_cap()
        pinned = self._hard_constraint()
        # The pair is exact here, so the weighted/hard choice has nothing to act on.
        self.constrain_mode.setEnabled(not pair)
        self.constrain_mode.setToolTip(
            "Grayed: with an ambipolar model the constraint takes fC(0) and fC'(0) "
            "as exact and La is the only free parameter, so there is nothing to "
            "weigh." if pair else self._constrain_mode_tip)
        for k, r in self.rows.items():
            # A declared parameter is never fittable, whatever the cap says.
            # This loop runs on every value change and would otherwise re-enable
            # the boxes ParamRow disabled when it built the row.
            if getattr(r.param, "fixed", False):
                r.fit.setEnabled(False)
                r.lo.setEnabled(False)
                r.hi.setEnabled(False)
                continue
            if pair:
                # Every Fit box grayed, La's ticked to show it is the one free
                # parameter; only La's bracket stays editable.
                r.fit.setEnabled(False)
                r.fit.setToolTip(
                    "Grayed: with the constraint on, La is the only free parameter "
                    "(fC(x) = fC(0) cosh(x/La) + fC'(0) La sinh(x/La)). Untick the "
                    "constraint to choose parameters yourself.")
                r.lo.setEnabled(k == "La")
                r.hi.setEnabled(k == "La")
                r.set_pinned(k != "La", "not used with the constraint",
                             "With the constraint on, fC(x) is fixed by the measured "
                             "fC(0) and fC'(0) and La is the only free parameter; "
                             "this value plays no part in the fit.")
                continue
            r.fit.setEnabled(r.fit.isChecked() or not at_cap)
            r.fit.setToolTip("")
            # In hard mode the two constraint residuals are weighted far above
            # the measurement, so whichever parameters are ticked are settled by
            # fC(0) and fC'(0) and not by the IQE curve. Their brackets still
            # apply but no longer decide anything, so they are grayed and the
            # row says who is deciding.
            decided = pinned and r.fit.isChecked()
            r.lo.setEnabled(r.fit.isChecked() and not decided)
            r.hi.setEnabled(r.fit.isChecked() and not decided)
            r.set_pinned(decided)

        warns = validity_warnings(self.model.key, self._values(), self._profile_depth())
        if warns:
            self.warn_label.setText("Warning: " + "  ".join(warns))
            self.warn_label.setStyleSheet("color: #b36b00;")
        else:
            self.warn_label.setText("")
            self.warn_label.setStyleSheet("")
        can_fit = bool(self.devices) and 1 <= len(free) <= self._free_cap()
        self.fit_btn.setEnabled(can_fit)
        # A disabled button that says nothing is a dead end: the two reasons it
        # can be disabled are unrelated to each other and neither is visible
        # from the button itself. Qt shows a tooltip on a disabled widget, so
        # the button carries its own explanation and names the one thing to do
        # about it.
        if can_fit and pair:
            self.fit_btn.setToolTip(
                "Fit La alone to the measured IQE of the device selected above, "
                "with fC(x) = fC(0) cosh(x/La) + fC'(0) La sinh(x/La) and fC(0), "
                "fC'(0) taken from the IQE tab.")
        elif can_fit:
            self.fit_btn.setToolTip(
                "Fit the ticked parameter(s) to the measured IQE of the device "
                "selected above.")
        elif not self.devices:
            self.fit_btn.setToolTip(
                "No measurement loaded. Click 'Load measurements from the IQE "
                "tab' above; there is nothing to fit to until then.")
        elif not free:
            self.fit_btn.setToolTip(
                "No parameter is free. Tick the Fit box beside one or two rows "
                "of the parameter table above to say what the fit is allowed to "
                "vary; everything else is held at the value shown.")
        else:
            self.fit_btn.setToolTip(
                f"At most {self._free_cap()} parameters can be fitted at once, "
                f"and {len(free)} are ticked.")
        self.landscape_btn.setEnabled(bool(self.devices))

    def sync_thickness(self, quiet: bool = False):
        """Take d from the active layer of the current stack, which is the value
        the reflectance fit on the IQE tab produced."""
        if "d" not in self.rows:
            return
        stack = self.get_stack_fn()
        active = stack["activeLayer"]
        if not (0 <= active < len(stack["thicknesses"])):
            return
        self._apply_material_brackets()
        d_nm = float(stack["thicknesses"][active])
        if d_nm <= 0:
            return
        self.rows["d"].set_value_cgs(d_nm / NM_PER_CM)
        self._on_param_changed()

    def _warn_about_constraint(self, checked: bool):
        """Say what ticking the constraint does, once per session."""
        if not checked or self._constraint_warned:
            return
        self._constraint_warned = True
        if self._pair_mode():
            QMessageBox.information(
                self, "Constraining to fC(0) and fC'(0)",
                "For an ambipolar model, fC(x) = fC(0) cosh(x/La) + fC'(0) La "
                "sinh(x/La) whatever the interfaces do. The intercept and slope "
                "measured on the IQE tab are taken as exact, so La is the only "
                "free parameter and every Fit box is greyed.\n\n"
                "The other parameters are not used while this is ticked. Only "
                "La's bracket and the fit wavelength range can be set. Untick "
                "it to get your own Fit ticks back.")
            return
        QMessageBox.information(
            self, "Constraining to fC(0) and fC'(0)",
            "The intercept and slope measured on the IQE tab are added to the "
            "fit as two extra residuals.\n\n"
            "Weighted by its error bar: each is divided by its own sigma, so it "
            "counts as two more data points. Nothing is overridden; where the "
            "measurement is uninformative the constraint quietly stops "
            "mattering.\n\n"
            "Hard: the same two residuals are weighted far above the "
            "measurement, so they dominate. With at most two free parameters "
            "that means the ticked parameters are settled by fC(0) and fC'(0) "
            "and the IQE curve contributes almost nothing to them. Those rows "
            "are grayed and marked while it is on. Use it when the pair is well "
            "resolved and the point is to cut the parameter count, not when you "
            "want the IQE curve to have a say.")

    def _constraint(self):
        """
        Build the fC(0) / fC'(0) constraint from the IQE tab, or None.

        The slope is taken from the fit against <x>, the first moment of the
        generation profile, NOT against alpha^-1. IQE = fC(0) + fC'(0)<x> is
        exact to first order; alpha^-1 is the semi-infinite Beer-Lambert special
        case where <x> happens to equal 1/alpha, which a stack with a back
        reflector does not satisfy.
        """
        if not self.constrain_check.isChecked() or self._canonical():
            return None, ""
        results = getattr(self.collection_tab, "results", None)
        if not results:
            return None, ("Run the analysis on the IQE tab first: the "
                          "constraint comes from its strong-absorption fit.")
        idx = max(self.device_combo.currentIndex(), 0)
        res = results[idx] if idx < len(results) else results[0]
        s = getattr(res, "strong_moment", None)
        if s is None or not np.isfinite(getattr(s, "fc0", np.nan)):
            return None, (f"{res.label} has no strong-absorption fit against "
                          f"⟨x⟩, so there is nothing to constrain with.")
        # A window given rather than searched (typed, or shared by several
        # devices) can come with no spread across windows, lo == hi. That is a
        # missing error bar, not a zero one, so the statistical error stands in.
        if (np.isfinite(s.fc_prime_lo) and np.isfinite(s.fc_prime_hi)
                and s.fc_prime_hi > s.fc_prime_lo):
            sp = 0.5 * (s.fc_prime_hi - s.fc_prime_lo)
        else:
            sp = s.fc_prime_se
        resolved = bool(np.isfinite(sp) and sp > 0 and abs(s.fc_prime) > 2 * sp)
        # A hard constraint replaces the spectrum with two numbers, so those
        # two numbers have to be worth more than the spectrum. From 5.2.8 the
        # IQE tab says when they are not: an intercept extrapolated far past
        # the window that produced it, or taken from a scan that never
        # generates carriers near the front face, is flagged there. Forcing a
        # fit to reproduce such a number exactly is the fastest way to carry a
        # bad extrapolation into a transport parameter, so hard mode is
        # refused and the pair is used as evidence instead of as a fact.
        unsupported = getattr(s, "unsupported", "")
        pair = self._pair_mode()
        mode = ("hard" if self.constrain_mode.currentIndex() == 1 and not pair
                else "weighted")
        downgraded = bool(unsupported) and mode == "hard"
        if downgraded:
            mode = "weighted"
        con = FCConstraint(
            fc0=float(s.fc0),
            fc0_sigma=float(s.fc0_total if np.isfinite(s.fc0_total) else 0.01),
            fc_prime_per_nm=float(s.fc_prime),
            fc_prime_sigma=float(sp),
            mode=mode,
            resolved=resolved)
        note = (f"Constrained to {res.label}: f<sub>C</sub>(0) = {con.fc0:.4f} "
                f"&plusmn; {con.fc0_sigma:.4f}, "
                f"f<sub>C</sub>&prime;(0) = {con.fc_prime_per_nm:.3e} "
                f"&plusmn; {con.fc_prime_sigma:.1e} nm⁻¹, against "
                f"⟨x⟩.")
        if pair:
            note += (" Both are taken as exact: f<sub>C</sub>(x) = f<sub>C</sub>(0) "
                     "cosh(x/L<sub>a</sub>) + f<sub>C</sub>&prime;(0) L<sub>a</sub> "
                     "sinh(x/L<sub>a</sub>), and L<sub>a</sub> is the only free "
                     "parameter.")
            if unsupported:
                note += (f" <b>f<sub>C</sub>(0) is flagged as not supported by "
                         f"the data on the IQE tab</b> ({unsupported}), and "
                         f"L<sub>a</sub> inherits that extrapolation.")
        if downgraded:
            note += (f" <b>Hard mode was refused</b> and the constraint is "
                     f"weighted instead: the IQE tab reports this f<sub>C</sub>(0) "
                     f"as not supported by the data ({unsupported}). A hard "
                     f"constraint would make the fit reproduce it exactly.")
        if not resolved and pair:
            note += (" The slope is NOT resolved (its error bar exceeds its "
                     "value) and is taken as exact here, so L<sub>a</sub> "
                     "inherits that uncertainty.")
        elif not resolved:
            note += (" The slope is NOT resolved (its error bar exceeds its "
                     "value), so in weighted mode it will barely constrain "
                     "anything, which is the correct behavior.")
        return con, note

    def seed_from_taretto(self):
        """fc(0) from the strong-absorption intercept is model free, so it makes a
        good starting point for whichever extraction velocity the model uses."""
        results = getattr(self.collection_tab, "results", None)
        if results and self._canonical():
            if not self.take_from_iqe(force=True):
                QMessageBox.information(
                    self, "fC(0) not usable",
                    "The IQE tab has no strong-absorption fit for this device.")
            return
        if not results:
            QMessageBox.information(self, "No analysis yet",
                                    "Run the analysis on the IQE tab first; this uses its fC(0).")
            return
        idx = max(self.device_combo.currentIndex(), 0)
        res = results[idx] if idx < len(results) else results[0]
        fc0 = res.strong.fc0
        if not np.isfinite(fc0) or fc0 <= 0 or fc0 >= 1:
            QMessageBox.information(self, "fC(0) not usable",
                                    f"fC(0) = {fc0} for {res.label}; nothing to seed from.")
            return

        vals = self._values()
        key = next((k for k in ("Sext_eff", "Sext", "Sext_f") if k in self.rows), None)
        if key is None:
            return
        # invert the leading term of eq 22:  fC(0) ~ 1 - d*Da/(La^2*Sext)
        Lkey = "La" if "La" in vals else "L"
        Dkey = "Da" if "Da" in vals else "D"
        seed = vals["d"] * vals[Dkey] / (vals[Lkey] ** 2 * (1.0 - fc0))
        p = self.rows[key].param
        seed = float(np.clip(seed, p.lo, p.hi))
        self.rows[key].set_value_cgs(seed)
        self.status_label.setText(
            f"Seeded {p.symbol} = {seed:.4g} cm s⁻¹ from fC(0) = {fc0:.4f} ({res.label}), "
            f"using the leading term of eq 22. This is a starting guess, not a result.")
        self._on_param_changed()

    # -- project persistence -------------------------------------------------

    def settings(self) -> dict:
        return {
            "model": self.model.key,
            "params": {k: r.value_cgs() for k, r in self.rows.items()},
            # the user's own ticks, not the "La only" the constraint is showing
            "free": ([k for k, on in self._ticks_before_pair.items() if on]
                     if self._ticks_before_pair is not None else self._free_keys()),
            "bounds": {k: list(r.bounds_cgs()) for k, r in self.rows.items()},
            "lam_range": [self.lam_min.value(), self.lam_max.value()],
            "level": self.level_combo.currentData(),
        }

    def apply_settings(self, data: dict):
        key = data.get("model")
        if key in CANONICAL_MODELS:
            self.advanced_check.setChecked(False)
            self.canonical_combo.setCurrentIndex(self.canonical_combo.findData(key))
            self.rebuild_params()
        elif key:
            # a project saved with a velocity model opens on it, in Advanced
            self.advanced_check.setChecked(True)
            # The cell structure first: the model list only holds that
            # structure's models, so a saved pn project would find nothing in
            # a combo still showing the single-layer ones. Derived from the
            # model rather than stored, so a project saved before the selector
            # existed still opens on the right structure.
            cell = cell_type_of(key)
            pos = self.cell_combo.findData(cell)
            if pos >= 0 and pos != self.cell_combo.currentIndex():
                self.cell_combo.setCurrentIndex(pos)    # repopulates the models
            pos = self.model_combo.findData(key)
            if pos >= 0:
                self.model_combo.setCurrentIndex(pos)   # rebuilds the parameter rows
            self.rebuild_params()
        for k, v in (data.get("params") or {}).items():
            if k in self.rows:
                self.rows[k].set_value_cgs(float(v))
        for k, (lo, hi) in (data.get("bounds") or {}).items():
            if k in self.rows:
                self.rows[k].lo.setValue(float(lo) * self.rows[k].factor)
                self.rows[k].hi.setValue(float(hi) * self.rows[k].factor)
        for k, row in self.rows.items():
            row.fit.setChecked(k in (data.get("free") or []))
        rng = data.get("lam_range")
        if rng and len(rng) == 2:
            self.lam_min.setValue(float(rng[0]))
            self.lam_max.setValue(float(rng[1]))
        # absent in projects saved before the level was stored: those keep the current one
        pos = self.level_combo.findData(data.get("level"))
        if pos >= 0:
            self.level_combo.setCurrentIndex(pos)
        self._on_param_changed()

    # -- optics -------------------------------------------------------------

    def _build_context(self):
        """TMM generation profile for the current stack, restricted to the absorber."""
        ctx_info, devices = self.collection_tab.get_loaded_devices()
        if ctx_info is None:
            return None, []
        stack = ctx_info["stack"]
        active = ctx_info["active"]
        step_nm = max(stack["lambdastep"], 1.0)
        sigma, k_interface, Lc = self.collection_tab.current_roughness()

        result = run_tmm(
            ctx_info["n"], ctx_info["base_thicknesses"], ctx_info["lam"],
            n0=1.0, is_front_glass=ctx_info["is_glass"], d_front_nm=ctx_info["d_front_nm"],
            sigma=sigma, k_interface=k_interface, Lc=Lc,
            compute_profile=True, step_nm=step_nm,
            incoherent=ctx_info.get("incoherent"),
        )
        _, _, Tf = front_stack_transmission(
            ctx_info["n"], ctx_info["base_thicknesses"], ctx_info["lam"], active,
            n0=1.0, is_front_glass=ctx_info["is_glass"], d_front_nm=ctx_info["d_front_nm"],
            sigma=sigma, k_interface=k_interface, Lc=Lc,
            incoherent=ctx_info.get("incoherent"))
        ctx = build_profile_context(result, ctx_info["base_thicknesses"], active, step_nm,
                                    Tf=Tf)
        return ctx, devices

    def load_devices(self):
        try:
            ctx, devices = self._build_context()
        except Exception as e:
            QMessageBox.critical(self, "Could not build the optical profile", str(e))
            return
        if ctx is None or not devices:
            QMessageBox.information(
                self, "No measurements",
                "Load EQE .log files on the IQE / Collection Efficiency tab first.")
            return

        self.ctx, self.devices = ctx, devices
        self.device_combo.clear()
        for d in devices:
            self.device_combo.addItem(d["label"])
        self.take_from_iqe()
        self.lam_min.setValue(max(self.lam_min.value(), float(ctx.lam_nm.min())))
        self.lam_max.setValue(min(self.lam_max.value(), float(ctx.lam_nm.max())))
        self.status_label.setText(
            f"Loaded {len(devices)} measurement(s). Absorber profile: {ctx.x_cm.size} points "
            f"over {ctx.d_cm*NM_PER_CM:.0f} nm, {ctx.lam_nm.min():.0f} to {ctx.lam_nm.max():.0f} nm.")
        self._on_param_changed()

    # -- actions ------------------------------------------------------------

    def _on_fc_ylim(self, *_):
        mode = self.fc_ylim_combo.currentData()
        manual = mode == "manual"
        self.fc_ylim_lo.setEnabled(manual)
        self.fc_ylim_hi.setEnabled(manual)
        self.plot.set_fc_ylim(mode, self.fc_ylim_lo.value(), self.fc_ylim_hi.value())

    def _on_level_changed(self, *_):
        """Recompute the forward curve at the newly chosen level, if there is one."""
        drawn = self.ctx is not None or getattr(self, "_calc_ctx", None) is not None
        if drawn and self.last_fc is not None:
            self.calculate()

    def _denominator_label(self) -> str:
        """What the measured IQE on the right panel was divided by, for its title."""
        return {"iqe_device": "1-R-T", "iqe_tf": "(1-R-T) T_f"}.get(
            self.level_combo.currentData(), "1-R-T-A_{par}")

    def _level_name(self, plain: bool = False) -> str:
        """The level as a series name, or as a column header when `plain`."""
        names = {"iqe_device": ("IQE, whole device", "IQE_whole_device"),
                 "iqe_tf": ("IQE, front stack Tf", "IQE_front_stack_Tf")}
        pair = names.get(self.level_combo.currentData(),
                         ("IQE, active layer", "IQE_active_layer"))
        return pair[1] if plain else pair[0]

    def _model_curve_at_level(self, values, ctx=None):
        """(series label, curve) for the model at the level "Fit against" names.

        Calculate used to plot the active-layer IQE whatever that selector
        said, so switching it and pressing Calculate redrew an identical curve
        and the selector looked broken. It was not: the fit honored it, but a
        forward evaluation is what a user tries first, and the two disagreed.

        The device-level scaling here is the same one fc_fit.predict applies,
        for the same reason it applies it: the model produces the absorber's
        collection efficiency, and against a measurement whose denominator is
        everything the stack absorbed, the comparable quantity is that
        efficiency times the absorber's share of it.
        """
        ctx = self.ctx if ctx is None else ctx
        grid = model_iqe(self.model, values, ctx)
        level = self.level_combo.currentData()
        if level not in ("iqe_device", "iqe_tf"):
            return "IQE, active layer (model)", grid
        try:
            share = absorber_share(ctx, level)
        except ValueError:          # a context without 1-R-T or Tf
            return "IQE, active layer (model)", grid
        return f"{self._level_name()} (model)", grid * share

    def _stack_context(self):
        """
        The absorber's generation profile from the current stack alone.

        What Calculate draws the IQE through when no measurement is loaded.
        The IQE a collection function implies needs only the optics, the
        profile of generation across the absorber, and the stack defines that
        whether or not anybody has measured the device. Until 5.4.7 the
        profile was built only by Load measurements, so a forward calculation
        on a stack with no data drew fC(x) and left the IQE panel empty.
        """
        try:
            ctx, _devices = self._build_context()
        except Exception:
            return None
        return ctx

    def calculate(self):
        """Forward evaluation. Works with no measurement loaded at all."""
        self.sync_thickness(quiet=True)
        values = self._values()
        d_cm = values["d"]
        x = np.linspace(0.0, d_cm, 400)
        try:
            fc = self.model.evaluate(x, values)
        except Exception as e:
            QMessageBox.critical(self, "Evaluation failed", str(e))
            return

        self.last_fc = (x, fc)
        # What Solar operation's Jsc,EQE reads (5.4.7), with the stack it was
        # calculated on, so a reversal since can be undone on fC too.
        stack = self.get_stack_fn()
        self.calculated_fc = {"x_cm": x, "fc": fc, "d_cm": float(d_cm),
                              "layers": list(stack["layers"]),
                              "active": int(stack["activeLayer"])}
        eqe_curves = {}
        # The loaded measurement's profile when there is one, else the stack's.
        ctx = self.ctx if self.ctx is not None else self._stack_context()
        from_stack = self.ctx is None and ctx is not None
        self._calc_ctx = ctx
        if ctx is not None:
            try:
                label, curve = self._model_curve_at_level(values, ctx)
                eqe_curves[label] = (ctx.lam_nm, curve)
            except Exception:
                pass

        self.plot.plot(x * NM_PER_CM, fc, eqe_curves=eqe_curves,
                       denominator=self._denominator_label())
        self.export_btn.setEnabled(True)

        lines = [f"fC(0) = {fc[0]:.4f},  fC(d) = {fc[-1]:.4f},  mean = {fc.mean():.4f}."]
        if from_stack and eqe_curves:
            lines.append("No measurement loaded: the IQE is the one this fC(x) "
                         "implies through the current stack's generation profile.")
        if fc.min() < -1e-9 or fc.max() > 1 + 1e-9:
            lines.append("fC leaves [0, 1], so this parameter set is outside the model's "
                         "validity domain. Check the warning above.")
        self.status_label.setText(" ".join(lines))

    @announced
    def run_fit(self):
        if self.ctx is None or not self.devices:
            QMessageBox.information(self, "No data", "Load measurements first.")
            return
        self.sync_thickness(quiet=True)
        free = self._free_keys()
        if not 1 <= len(free) <= self._free_cap():
            QMessageBox.warning(self, "Selection required",
                                f"Tick 1 to {self._free_cap()} parameters to fit.")
            return

        dev = self.devices[max(self.device_combo.currentIndex(), 0)]
        values = self._values()
        bounds = {k: self.rows[k].bounds_cgs() for k in free}

        constraint, note = self._constraint()
        if constraint is None and note:
            QMessageBox.information(self, "Constraint unavailable", note)
            return

        # Feasibility is asked of the MODEL, with every parameter free, not of
        # the current tick boxes: a pair unreachable with (La, Sb) free can be
        # perfectly reachable with (La, Sext) free, and that is a statement
        # about the fit configuration rather than about the physics. When the
        # model genuinely cannot reach the measured pair, the fit is discarded
        # rather than shown as a best effort, because a constrained fit to an
        # unreachable target is not a measurement of anything.
        pair = constraint is not None and self._pair_mode()
        if constraint is not None and not pair:
            feas = check_feasibility(self.model.key, values, None, constraint)
            if not feas.feasible:
                self.status_label.setText(
                    f"<b>{self.model.name} is excluded by the constraint.</b> "
                    f"{feas.reason} No fit was performed: a constrained fit to a "
                    f"target the model cannot reach measures nothing. Try a model "
                    f"with more freedom, or check the absorber k, since f<sub>C</sub>"
                    f"&prime;(0) absorbs optical-constant calibration error.")
                QMessageBox.information(
                    self, "Model excluded",
                    f"{self.model.name} cannot reproduce the measured "
                    f"fC(0) and fC'(0) for any admissible parameters.\n\n"
                    f"{feas.reason}\n\nNothing was fitted.")
                return

        self.fit_btn.setEnabled(False)
        QApplication.processEvents()
        try:
            # The errors live on the IQE tab, beside the files they describe,
            # and this tab's measurements come from there too.
            errors = {}
            getter = getattr(self.collection_tab, "measurement_errors", None)
            if callable(getter):
                errors = getter()
            fit = fit_fc(self.model.key, values, free, self.ctx,
                         dev["wl"], dev["eqe"], bounds=bounds,
                         lam_range=(self.lam_min.value(), self.lam_max.value()),
                         constraint=None if pair else constraint,
                         pair=constraint if pair else None,
                         level=self.level_combo.currentData(),
                         eqe_error=errors.get("eqe"),
                         r_error=errors.get("r"), t_error=errors.get("t"),
                         r_meas=dev.get("r_meas"), t_meas=dev.get("t_meas"))
        except Exception as e:
            QMessageBox.critical(self, "Fit failed", str(e))
            return
        finally:
            self.fit_btn.setEnabled(True)

        self.last_fit = fit
        for k in free:
            self.rows[k].set_value_cgs(fit.values[k])
        self._show_fit_values(fit)

        level_name = self._level_name()
        x = np.linspace(0.0, fit.values["d"], 400)
        fc = (fc_from_pair(x, fit.values["La"], constraint.fc0, constraint.slope_per_cm())
              if pair else self.model.evaluate(x, fit.values))
        self.last_fc = (x, fc)
        self.last_eqe_model = fit.eqe_model
        # Everything on the right panel is at the level the fit minimized. The
        # measured series is the IQE the fit actually saw, on the points that
        # survived trimming, rather than the raw EQE it was derived from: a
        # figure that plots a model against something other than what it was
        # fitted to cannot be used to judge the fit.
        self.plot.plot(
            x * NM_PER_CM, fc,
            eqe_curves={f"{level_name} (model)": (self.ctx.lam_nm, fit.iqe_model),
                        f"{level_name} (start)": (self.ctx.lam_nm, fit.initial_iqe)},
            eqe_measured=(fit.lam_fit, fit.iqe_measured),
            denominator=self._denominator_label(),
            measured_sigma=getattr(fit, "iqe_sigma", None),
        )
        self.export_btn.setEnabled(True)

        n_used = 0 if fit.lam_fit is None else len(fit.lam_fit)
        lines = [f"{dev['label']}: {'converged' if fit.success else 'did NOT converge'}, "
                 f"RMSE {fit.rmse:.5f} on IQE over {n_used} points."]
        # A fit that returned its own starting point reads as a converged one in
        # every other line here, and the two curves on the right lie exactly on
        # top of each other because they are the same curve. Said first, and in
        # the color that means read this.
        if fit.stalled:
            lines.insert(0, f"<b style='color:#c0392b'>No fit was made:</b> "
                            f"{fit.stalled}")
        elif np.isfinite(fit.rmse_start):
            lines.append(f"   RMSE on the spectrum went from {fit.rmse_start:.5f} "
                         f"at the starting values to {fit.rmse:.5f}.")
        if getattr(fit, "weighted", False):
            lines.append("   Weighted by the IQE error propagated from the stated "
                         "EQE, R and T errors: "
                         + describe_reduced_chi2(fit.chi2_reduced))
        elif getattr(fit, "weight_note", ""):
            lines.append("   Not weighted: " + fit.weight_note + ".")
        # The constraint was built, validated and applied, and then never said
        # out loud. A fit driven by two numbers from another tab should name
        # them where its result is read.
        if constraint is not None and note:
            lines.append("   " + note)
        if fit.n_dropped_opaque:
            lo, hi = fit.dropped_band_nm
            lines.append(
                f"   {fit.n_dropped_opaque} point(s) between {lo:.0f} and "
                f"{hi:.0f} nm were left out: the absorber's modeled absorptance "
                f"there is below {MIN_A_ACTIVE_FOR_IQE:g}, so EQE divided by it "
                f"is the optical model's error rather than a collection "
                f"efficiency. Narrow the fit range above if you want the cut to "
                f"be yours rather than automatic.")
        if np.isfinite(fit.max_fc_required):
            lines.append(f"   Optics check: EQE/A_active needs fC up to {fit.max_fc_required:.3f} "
                         f"(median {fit.median_fc_required:.3f})."
                         + ("  Above 1, so the stack cannot explain the data and no transport "
                            "model will fix it. Correct the architecture first."
                            if fit.max_fc_required > 1.0 else ""))
        for k in free:
            p = self.model.param(k)
            unit, factor = _display(p)
            val = fit.values[k] * factor
            err = fit.stderr.get(k)
            # an uncertainty larger than the value itself means the data does not
            # constrain the parameter, whatever the optimizer reported
            if err is not None and np.isfinite(err) and abs(err) <= abs(fit.values[k]):
                err_txt = f" +- {abs(err)*factor:.4g}"
            elif err is not None and np.isfinite(err):
                err_txt = f"  (uncertainty {abs(err)/max(abs(fit.values[k]), 1e-30):.0f}x the value: undetermined)"
            elif err is not None:
                err_txt = "  (undetermined by this data)"
            else:
                err_txt = ""
            sc = getattr(fit, "stderr_scaled", {}).get(k)
            chi = getattr(fit, "chi2_reduced", np.nan)
            if (fit.weighted and err_txt.startswith(" +-") and sc is not None
                    and np.isfinite(sc) and np.isfinite(chi) and chi > 1.0):
                err_txt += f" (+- {abs(sc)*factor:.4g} scaled by √(χ²/dof))"
            bound_txt = "   [at bound: this is a limit, not a value]" if k in fit.at_bound else ""
            shown = f"{val:.0f}" if unit == "nm" else f"{val:.5g}"
            lines.append(f"   {p.symbol} = {shown}{err_txt} {unit}{bound_txt}")
        if free and getattr(fit, "stderr_basis", ""):
            note = f"   The +- is the one-sigma statistical error of the fit, {fit.stderr_basis}."
            chi = getattr(fit, "chi2_reduced", np.nan)
            if fit.weighted and np.isfinite(chi) and chi > 1.0:
                note += (f" χ²/dof = {chi:.3g}: the model does not fit within those "
                         f"errors, so the scaled value in brackets is the one to quote.")
            lines.append(note)
        lines.append(f"   fC(0) = {fc[0]:.4f}, fC(d) = {fc[-1]:.4f}")
        if self._canonical():
            moved = [k for k in free if k in getattr(self, "_iqe_brackets", {})]
            if moved:
                lines.append(
                    "   " + ", ".join(self.model.param(k).symbol for k in moved)
                    + f" was fitted inside ±{DATA_BRACKET_SIGMAS:g}σ of its error on the "
                      "IQE tab (its Min and Max in the table), not over its whole range.")
            held = [self.model.param(k).symbol for k in ("fc0", "fc_prime", "fc_mean")
                    if k in self.rows and k not in free]
            if held:
                lines.append("   " + ", ".join(held) + " held at the value in the table.")

        if pair:
            # the other parameters are not used, so their validity domain is moot;
            # what can still go wrong is the curve through the pair leaving [0, 1]
            if fc.min() < -1e-9 or fc.max() > 1 + 1e-9:
                lines.append("   Warning: fC leaves [0, 1] for this L<sub>a</sub>, so "
                             "the measured fC(0) and fC&prime;(0) are not compatible "
                             "with a collection efficiency here. Check the IQE tab's "
                             "window and the absorber k.")
        else:
            warns = validity_warnings(self.model.key, fit.values, self._profile_depth())
            if warns:
                lines.append("   Warning: " + " ".join(warns))
        if len(free) >= 2:
            lines.append("   Two correlated parameters can trade against each other. Refit from "
                         "a few different starting values before trusting the pair.")
        # The report goes to a window of its own from 5.3. It was a label
        # above the plots, where a fit that says six things about itself
        # pushed the two panels down and wrapped to whatever width was left.
        from .notation import richify_markup
        from .result_popup import report_window
        report_window(self, "_report_popup", "Collection model fit",
                      richify_markup("\n".join(lines)))
        self.status_label.setText("")
        self._on_param_changed()

    def open_landscape(self):
        """
        Cost surface of the fit over the model's own parameters.

        At the IQE level, like the fit itself. A landscape drawn on a different
        objective from the one that was minimized is not the landscape the
        optimizer walked, and its minimum need not sit where the fit landed,
        which makes it worse than no landscape at all.
        """
        if self.ctx is None or not self.devices:
            QMessageBox.information(self, "No data", "Load measurements first.")
            return
        dev = self.devices[max(self.device_combo.currentIndex(), 0)]
        model = self.model
        base = self._values()
        lam_lo, lam_hi = self.lam_min.value(), self.lam_max.value()

        A_all = np.interp(dev["wl"], self.ctx.lam_nm, self.ctx.A_active)
        mask = ((dev["wl"] >= lam_lo) & (dev["wl"] <= lam_hi)
                & (dev["wl"] >= self.ctx.lam_nm.min()) & (dev["wl"] <= self.ctx.lam_nm.max())
                & (A_all >= MIN_A_ACTIVE_FOR_IQE))
        lam_fit = dev["wl"][mask]
        iqe_fit = dev["eqe"][mask] / A_all[mask]
        if lam_fit.size < 5:
            QMessageBox.warning(
                self, "Not enough points",
                "Widen the fit wavelength range. Points where the absorber's "
                "modeled absorptance is below "
                f"{MIN_A_ACTIVE_FOR_IQE:g} are excluded, because the measured "
                "IQE there is mostly optical-model error.")
            return

        def objective(params):
            grid = model_iqe(model, params, self.ctx)
            pred = np.interp(lam_fit, self.ctx.lam_nm, grid)
            return float(np.sqrt(np.mean((pred - iqe_fit) ** 2)))

        def extras(params):
            fc = model.evaluate(np.array([0.0, params["d"]]), params)
            return {"fC(0)": float(fc[0]), "fC(d)": float(fc[-1])}

        scan_params, base_shown, to_model = landscape_in_display_units(model, base)
        dlg = LandscapeDialog(f"{model.name} vs {dev['label']}", scan_params,
                              lambda params: objective(to_model(params)), base_shown,
                              extras_fn=lambda params: extras(to_model(params)),
                              parent=self.window())
        dlg.exec()

    def clipboard_text(self) -> str:
        """Everything this tab holds, as one tab separated table.

        Two blocks, because they are on different abscissas and pretending
        otherwise would mean interpolating one onto the other and writing a
        number nothing computed. First fC against position, which exists as
        soon as Calculate has been pressed. Then, against wavelength, the
        IQE the model produces, and after a fit the measured EQE and R
        beside both measured IQEs and the fitted curve.

        The fitted column is named for the level it was fitted at, so a
        pasted column says which quantity it is rather than leaving that to
        be remembered.
        """
        import numpy as _np

        if self.last_fc is None:
            raise ValueError("nothing calculated yet")
        x_nm, fc = self.last_fc
        lines = [rows_text(["Position from the front (nm)",
                            "fC(x)"],
                           [[f"{a:.1f}", f"{b:.6f}"]
                            for a, b in zip(x_nm, fc)])]

        if self.ctx is None:
            # No measurement: the model IQE through the stack's own profile,
            # the curve Calculate drew, and nothing measured beside it.
            calc = getattr(self, "_calc_ctx", None)
            if calc is None:
                return lines[0]
            label, curve = self._model_curve_at_level(self._values(), calc)
            head = f"{self._level_name(plain=True)} (model)"
            lines.append(rows_text(["Wavelength (nm)", head],
                                   [[f"{a:.1f}", f"{b:.6f}"]
                                    for a, b in zip(calc.lam_nm, curve)]))
            return (chr(10) + chr(10)).join(lines)

        level_name = self._level_name(plain=True)
        lam = _np.asarray(self.ctx.lam_nm, dtype=float)
        headers = ["Wavelength (nm)"]
        columns = []

        model_label, model_curve = self._model_curve_at_level(self._values())
        fit = self.last_fit
        if fit is not None and fit.iqe_model is not None:
            model_curve = fit.iqe_model
        headers.append("IQE_whole_device (model)"
                       if "whole device" in model_label
                       else "IQE_active_layer (model)")
        columns.append(_np.asarray(model_curve, dtype=float))

        if fit is not None:
            device = self.devices[max(self.device_combo.currentIndex(), 0)]
            wl = _np.asarray(device["wl"], dtype=float)
            def on_lam(values):
                values = _np.asarray(values, dtype=float)
                if values.shape != wl.shape:
                    return _np.full(lam.shape, _np.nan)
                return _np.interp(lam, wl, values, left=_np.nan, right=_np.nan)

            headers.append("EQE (measured)")
            columns.append(on_lam(device["eqe"]))
            r_meas = device.get("r_meas")
            headers.append("R (measured)")
            columns.append(on_lam(r_meas) if r_meas is not None
                           else _np.full(lam.shape, _np.nan))
            # Both denominators, from the same measured EQE, so the two
            # differ by the parasitic absorptance and nothing else.
            with _np.errstate(invalid="ignore", divide="ignore"):
                a_act = _np.asarray(self.ctx.A_active, dtype=float)
                a_dev = getattr(self.ctx, "A_device", None)
                eqe_on_lam = on_lam(device["eqe"])
                headers.append("IQE_active_layer (measured)")
                columns.append(_np.where(a_act > MIN_A_ACTIVE_FOR_IQE,
                                         eqe_on_lam / _np.where(
                                             a_act > MIN_A_ACTIVE_FOR_IQE,
                                             a_act, 1.0), _np.nan))
                headers.append("IQE_whole_device (measured)")
                if a_dev is None:
                    columns.append(_np.full(lam.shape, _np.nan))
                else:
                    a_dev = _np.asarray(a_dev, dtype=float)
                    columns.append(_np.where(
                        a_dev > MIN_A_ACTIVE_FOR_IQE,
                        eqe_on_lam / _np.where(a_dev > MIN_A_ACTIVE_FOR_IQE,
                                               a_dev, 1.0), _np.nan))
            headers.append(level_name + " (fitted)")
            columns.append(_np.asarray(fit.iqe_model, dtype=float))

        body = []
        for i, w in enumerate(lam):
            row = [f"{w:.1f}"]
            for column in columns:
                value = column[i] if i < column.size else _np.nan
                row.append("" if not _np.isfinite(value) else f"{value:.6f}")
            body.append(row)
        lines.append(rows_text(headers, body))
        return (chr(10) + chr(10)).join(lines)

    def export(self):
        if self.last_fc is None:
            return
        x_nm, fc = self.last_fc
        if self.last_eqe_model is not None and self.ctx is not None:
            # Both levels, because the fit runs on one and the instrument
            # measures the other, and a file with only one of them cannot be
            # checked against either. The absorptance that connects them is the
            # third column, so the relation is reproducible from the file alone.
            with np.errstate(invalid="ignore", divide="ignore"):
                iqe = np.where(self.ctx.A_active > MIN_A_ACTIVE_FOR_IQE,
                               self.last_eqe_model
                               / np.where(self.ctx.A_active > MIN_A_ACTIVE_FOR_IQE,
                                          self.ctx.A_active, 1.0),
                               np.nan)
            columns = {
                "Internal quantum efficiency (modeled, what the fit minimized)": iqe,
                "External quantum efficiency (modeled)": self.last_eqe_model,
                "Absorptance of the absorber (modeled)": self.ctx.A_active,
            }
            dlg = ExportDataDialog(self.ctx.lam_nm, columns, parent=self,
                                   title="Export modeled IQE and EQE")
        else:
            # the independent variable here is a position inside the absorber,
            # not a wavelength, so there is no photon energy to convert to
            dlg = ExportDataDialog(x_nm, {"Collection efficiency fC": fc},
                                   parent=self, title="Export fC(x)",
                                   x_label="Position from the front of the absorber",
                                   x_unit="nm", x_symbol="x", allow_energy=False)
        dlg.exec()

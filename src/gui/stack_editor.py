"""
Layer stack editor widget: material dropdown + thickness per row, add/remove/
insert, wavelength range, front-glass thickness (mm), active-layer selector.

Mirrors the notebook's InputDialog. Row 0 is always the front layer (handled
incoherently if its material name contains "glass" or "SiO2", using the
separate glass-thickness-in-mm field rather than its own thickness cell).
The last row is always the semi-infinite exit medium (thickness ignored).
"""

from __future__ import annotations

import numpy as np

from PySide6.QtCore import QEvent, Qt, Signal
from PySide6.QtGui import QFont, QFontMetrics
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QTableWidget, QTableWidgetItem,
    QComboBox, QDoubleSpinBox, QPushButton, QLabel, QRadioButton, QCheckBox,
    QSpinBox,
    QButtonGroup, QGroupBox, QGridLayout, QFileDialog, QMessageBox, QSizePolicy,
    QApplication,
)

from tmm.io_utils import save_stack_settings, load_stack_settings

from tmm.nk_quality import SEVERITY as _SEVERITY
from tmm.sources import (AMBIENT_NAMES, SLAB_PREFIXES, base_name,
                         is_slab_material)

from . import i18n
from .material_combo import MaterialComboBox, fill_material_combo
from .notation import SymbolLabel, set_tip
from .theme import center_in_cell, muted, narrow, run_action

# Kept as an alias so that anything importing it still works. The test itself
# moved to tmm.sources, where it is done on the material's base name: the old
# substring search matched "FAPbI3 on glass", a perovskite film, and missed
# "SiO2" whenever the name was spelled with a subscript.
GLASS_KEYWORDS = SLAB_PREFIXES

#: What the Data column says for a material there is nothing to grade: air,
#: a metal, a stated constant. It used to say "n/a", which in a five-row stack
#: with three of them reads as three pieces of missing data rather than as
#: three questions that do not arise.
UNGRADED = "ungraded"

# (header, tooltip). The headers are kept short because their combined width sets
# how wide the whole left panel has to open, and a long one squeezes the plots on
# a laptop screen. What each column means goes in the tooltip instead, and `d` is
# the symbol used for a layer thickness everywhere else in the tool anyway.
STACK_HEADERS = [
    ("Material", "Optical constants used for this layer, from the materials database"),
    ("Data", "How much this material's optical constants can be trusted, as the "
             "worse of two checks. Kramers-Kronig: whether the tabulated n "
             "follows from its own k, Consistent or Inconsistent against the "
             "level exactly causal data reach. Sub-gap floor: how far absorption falls below the material's "
             "own edge, Clean over four and a half decades through to Severe "
             "under two. A column can pass one and fail the other. Hover a cell "
             "for both verdicts and their numbers"),
    # The heading keeps the unit of the ordinary case and the exception marks
    # itself. Since 4.70 a thick layer at either end carries millimeters here
    # while every film carries nanometers, and spelling both units into every
    # cell cost a hundred pixels of a column that shares the panel with the
    # plots. So a film reads "130" under a heading that says nm, and a slab
    # reads "1.1 mm", which is the row that is not what the heading says.
    ("d (nm)", "Layer thickness. A film is in nm, as the heading says. A "
          "window, substrate or encapsulant at either end of the stack is "
          "solved as a thick incoherent slab and is in mm. The front and exit "
          "layers are otherwise semi-infinite and their cells are disabled"),
    ("Incoh.", "Solve this layer incoherently: no interference inside it, only "
               "intensities, which is what a layer much thicker than the light's "
               "coherence length does. At the first or last row it makes the "
               "layer a thick slab whose thickness is in mm; anywhere else the "
               "thickness stays in nm, so a 1 mm glass reads 1000000. Glasses, "
               "foils and encapsulants start ticked; MgF₂ and SiO₂ do not, "
               "because they are as often a 100 nm coating as a window. The "
               "absorber is always solved coherently, since its generation "
               "profile is its field"),
    ("Active", "The absorber. Sets which layer α, T<sub>f</sub> and the collection "
               "analysis refer to"),
    ("Rough\nbelow", "Marks the boundary between this layer and the one below it as "
                    "rough. Only one interface at a time is supported"),
    ("σ (nm)", "RMS roughness of that interface, in nm"),
    ("Lc (nm)", "Lateral correlation length of the roughness, in nm"),
    ("Spread", "Treat this layer's thickness as a distribution rather than a "
               "single value. The thickness in the d column becomes the mean. "
               "Only one layer at a time. Different from roughness: roughness "
               "takes light out of the specular direction at a boundary, a "
               "spread keeps every ray specular and varies the path it travels. "
               "Both can be on at once, because a film can be uneven and rough"),
    ("σd (nm)", "Standard deviation of that layer's thickness, in nm. Capped at "
                "10% of the layer's own thickness: beyond that the distribution "
                "is wide enough that its low-thickness tail stops describing "
                "the same film"),
]

#: The cap on a thickness spread, as a fraction of the layer's own thickness.
#: Ten per cent is the figure the feature was specified against. It is a real
#: limit and not a spin box default: a Gaussian of sigma = 0.1 d already puts
#: weight at half the nominal thickness three standard deviations out, and
#: wider than that the average stops being a description of one film.
MAX_SPREAD_FRACTION = 0.10

# Named because a column was inserted in the middle of them once and every
# literal index in this file had to move by one.
(COL_MATERIAL, COL_KK, COL_D, COL_INCOH, COL_ACTIVE,
 COL_ROUGH, COL_SIGMA, COL_LC, COL_SPREAD, COL_SD) = range(len(STACK_HEADERS))


#: Base names of slab-shelf materials that start unticked in the Incoh. column
#: when they sit inside the stack: each is a 100 nm antireflection or buffer
#: coat as often as it is a window.
THIN_COATING_PREFIXES = ("mgf", "sio")


def starts_incoherent(material: str, sources: dict | None) -> bool:
    """Whether a layer of this material inside the stack starts ticked Incoh."""
    if not is_slab_material(material, sources):
        return False
    return not base_name(material).startswith(THIN_COATING_PREFIXES)


class StackEditor(QWidget):
    computeRequested = Signal()
    stackChanged = Signal()

    def __init__(self, material_names: list[str], sources: dict | None = None,
                 parent=None, db=None):
        super().__init__(parent)
        self.material_names = material_names
        # Held only to grade a material's Kramers-Kronig consistency on demand.
        # The workbook carries a precomputed copy of the same verdict, but a
        # material added at runtime has no row there, and one loaded from an
        # older workbook has no column, so the database is the authority and
        # the sheet is the fallback.
        self.db = db
        if sources is not None:
            self.sources = sources
        # Grouping the dropdown needs each material's shelf, which lives on the
        # Sources sheet. A workbook without one still lists everything, under
        # a single "Other" heading.
        self.sources = sources or {}
        #: material -> whether the user overrode its slab treatment. Keyed on
        #: the material rather than the row, because a row's index moves when
        #: the stack is reordered. See set_slab.
        self._slab_choice: dict[str, bool] = {}
        self._active_group = QButtonGroup(self)
        self._active_group.setExclusive(True)
        #: one per row, shown only on the row whose spread is ticked
        #: the count itself, which belongs to the solve rather than to a layer
        self._spread_samples = 15

        layout = QVBoxLayout(self)

        # --- load and save, above everything ---------------------------------
        #
        # These two act on the whole panel, so they belong before it rather than
        # after. Buried in the settings band at the bottom they read as part of
        # the wavelength grid, and the order of the panel implied that a stack is
        # something you build and then save, when the first thing anyone does on
        # opening the tool is load one they already have.
        #
        # The word "stack" is dropped from the labels because the heading over
        # them says it. The tooltips carry the full sentence.
        self.load_btn = QPushButton("Load stack...")
        self.load_btn.setToolTip("Load a stack and its settings from a JSON file")
        self.save_btn = QPushButton("Save stack...")
        self.save_btn.setToolTip("Save the stack and these settings to a JSON file")
        self.load_btn.clicked.connect(self._load_stack_dialog)
        self.save_btn.clicked.connect(self._save_stack_dialog)
        # Copying the stack out is a different job from saving it. A saved JSON
        # goes back into this program; what gets pasted into a manuscript, a
        # lab notebook or an email is a table, and retyping one from the screen
        # is where transcription errors come from.
        self.copy_btn = QPushButton("Copy stack")
        self.copy_btn.setToolTip(
            "Copy the stack to the clipboard as a tab separated table: layer "
            "number, material, thickness, which layer is active, the data "
            "verdict, and the roughness of any rough interface. Paste straight "
            "into a spreadsheet or a manuscript.")
        self.copy_btn.clicked.connect(self._copy_stack_to_clipboard)

        # Kurt Taretto's cross-section analysis, beside Load because it is the
        # other way a stack's numbers come in: trace the interfaces of an SEM
        # micrograph for each one's roughness and each layer's thickness. It
        # lived on the Fit R / T page until 5.4.7, which is where the numbers
        # were used and not where anybody looked for them.
        self.sem_btn = QPushButton("Analyze SEM x-section")
        self.sem_btn.setProperty("tool", True)
        self.sem_btn.setToolTip(
            "Open a cross-sectional SEM image and measure each interface's rms "
            "roughness and correlation length, and each layer's thickness "
            "spread, from the traced interfaces. Apply puts one interface's "
            "roughness on the stack's rough interface.")
        self.sem_btn.clicked.connect(self._open_sem_roughness)

        io_top = QHBoxLayout()
        io_top.setContentsMargins(0, 0, 0, 0)
        io_top.addWidget(self.load_btn, 1)
        io_top.addWidget(self.sem_btn, 1)
        io_top.addWidget(self.save_btn, 1)
        io_top.addWidget(self.copy_btn, 1)
        io_top.addStretch(1)
        layout.addLayout(io_top)

        # Columns 3-5 declare the single rough interface. The checkbox sits on the
        # layer whose *lower* boundary is rough, so it reads as sitting between that
        # layer and the next one down, and its two parameters appear beside it only
        # once it is ticked.
        self.table = QTableWidget(0, len(STACK_HEADERS))
        self.table.setProperty("ownColumns", True)
        self.table.setHorizontalHeaderLabels([h for h, _ in STACK_HEADERS])
        for col, (_, tip) in enumerate(STACK_HEADERS):
            self.table.horizontalHeaderItem(col).setToolTip(tip)
        self.table.horizontalHeader().setStretchLastSection(False)
        self._size_columns()
        self._size_table_height()
        # The minimum that keeps the last column from being clipped is set by
        # _apply_min_width, from _size_columns and again whenever rows change.
        # It used to be set here from natural_width(), which is the width the
        # PANEL should ask for and includes a scrollbar allowance and this
        # widget's layout margins: too wide for the table itself, and measured
        # before the row-number header existed, so it was wrong in both
        # directions at once.
        layout.addWidget(self.table)

        # Hidden unless the stack names its own ambient, as Air / Glass / ...
        # The solve steps over those rows and says so here rather than in a
        # tooltip nobody hovers, because a row that is on screen and not in the
        # calculation has to account for itself. See _ignored_rows.
        self.buried_row = QWidget()
        buried_layout = QHBoxLayout(self.buried_row)
        buried_layout.setContentsMargins(0, 0, 0, 0)
        self.buried_note = SymbolLabel("")
        self.buried_note.setWordWrap(True)
        buried_layout.addWidget(self.buried_note, 1)
        self.buried_fix_btn = QPushButton("Tidy up")
        self.buried_fix_btn.setToolTip(
            "Remove the rows that name the ambient. The solve already leaves "
            "them out, so this changes the table and not the result.")
        self.buried_fix_btn.clicked.connect(self._remove_buried_ambient)
        buried_layout.addWidget(self.buried_fix_btn)
        self.buried_row.setVisible(False)
        layout.addWidget(self.buried_row)

        # The parenthesis was 350 px of label saying what the tooltip already
        # says at length, on a panel competing with the plots for width.
        self.reverse_check = QCheckBox("Reverse stack order")
        self.reverse_check.setToolTip(
            "Illuminate from the other side. Flips the layer order in place, so what "
            "was the exit medium becomes the "
            "front. The active layer, the rough interface and every thickness follow. "
            "Ticking it twice returns to the original order.")
        self.reverse_check.toggled.connect(self._on_reverse_toggled)
        layout.addWidget(self.reverse_check)

        # Shown only while an interface is ticked rough (2026-11-12): whether
        # the thin layer at it follows the surface or levels it decides how
        # large σ can be. See tmm.roughness.roughness_cap.
        from tmm.roughness import CONFORMAL_TIP
        self.conformal_check = QCheckBox("Conformal layer at the rough interface")
        self.conformal_check.setToolTip(i18n.tr(CONFORMAL_TIP))
        self.conformal_check.setVisible(False)
        self.conformal_check.toggled.connect(lambda _c: self._apply_rough_cap())
        self.conformal_check.toggled.connect(lambda _c: self.stackChanged.emit())
        layout.addWidget(self.conformal_check)

        btn_row = QHBoxLayout()
        self.add_btn = QPushButton("Add layer")
        # "Remove selected" and "Insert above selected" name their object twice,
        # once on the button and again on the row the user has just clicked. The
        # object moves to the tooltip, and the row gets its width back.
        self.remove_btn = QPushButton("Remove")
        self.remove_btn.setToolTip("Remove the selected rows from the stack.")
        self.insert_btn = QPushButton("Insert above")
        self.insert_btn.setToolTip("Insert a new layer above the selected row.")
        self.add_btn.setToolTip("Add a new layer at the end of the stack.")
        for button in (self.add_btn, self.insert_btn, self.remove_btn):
            btn_row.addWidget(narrow(button))
        btn_row.addStretch(1)
        layout.addLayout(btn_row)
        self.add_btn.clicked.connect(lambda: self.add_layer_row())
        self.remove_btn.clicked.connect(self._remove_selected)
        self.insert_btn.clicked.connect(self._insert_above_selected)

        # --- stack settings -------------------------------------------------
        #
        # Five numbers and three buttons, in one band across the panel.
        #
        # The label was on the left of each number and the unit inside it, so a
        # row read "Slab thickness (mm): front [ ] back [ ]" and spent more width
        # on words than on figures. The name of each field now sits above it,
        # small and quiet, which puts all five on one line and lets the fields
        # line up in columns: front over from, back over to. Nothing says "to"
        # or "step" in the middle of a row any more, because the caption over
        # the box has already said it.
        #
        # Each box is then only as wide as the number it holds. They were all
        # 96 px whether they showed 1.100 or 1.00, which is where the slack in
        # the old row came from.
        self.form_box = form_box = QGroupBox("Calculate spectra")
        # Five numbers and a button need what they need. Without this the box
        # takes a share of every pixel the panel has spare, which is space the
        # layer table could be using to show another two rows.
        form_box.setSizePolicy(QSizePolicy.Policy.Preferred,
                               QSizePolicy.Policy.Maximum)
        inner = QHBoxLayout(form_box)
        inner.setContentsMargins(10, 4, 10, 6)
        fields = QGridLayout()
        fields.setHorizontalSpacing(10)
        fields.setVerticalSpacing(2)
        inner.addLayout(fields, 0)

        def caption(text: str, scale: float = 0.85, centre: bool = True) -> QLabel:
            """The name of the field under it: small, quiet, sized to itself.

            Fixed vertically, which is the whole reason this box used to be
            twice as tall as its contents. A Preferred label grows into any
            slack the layout has, so twelve pixels of text was sitting in
            sixty-six, three rows of it, and the box read as mostly air."""
            label = QLabel(text)
            label.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
            if centre:
                label.setAlignment(Qt.AlignmentFlag.AlignCenter)
                label.setSizePolicy(QSizePolicy.Policy.Preferred,
                                    QSizePolicy.Policy.Fixed)
            font = label.font()
            font.setPointSizeF(max(font.pointSizeF() * scale, 7.0))
            label.setFont(font)
            # the fraction of the interface font this caption is, so it can be
            # recomputed when that font changes rather than staying pinned to
            # the absolute size it was given here
            label.setProperty("captionScale", scale)
            muted(label)
            return label

        def number(widest: str, low: float, high: float, decimals: int,
                   value: float) -> QDoubleSpinBox:
            """A spin box no wider than the number it has to show.

            Sized from the text rather than set to a round number of pixels: the
            font comes from the theme and from the system, so a width that fits
            "10000.0" on one machine truncates it on another. The chrome is the
            stepper column, the stylesheet's padding and the border, measured
            once below.

            `widest` is the value the field is expected to hold, not always the
            largest its range allows. A 100 nm step across a 500 nm span is six
            points and nobody sets one; sizing every box for a number nobody
            types is what made them all the same width whether they showed
            1.100 or 1.00. A larger value still scrolls inside the field rather
            than being lost, which is the trade the table's numeric columns
            already make."""
            box = QDoubleSpinBox()
            box.setRange(low, high)
            box.setDecimals(decimals)
            box.setValue(value)
            # the string it was sized for, so the width can be measured again
            # when the interface font changes under it
            box.setProperty("widestValue", widest)
            box.setMaximumWidth(QFontMetrics(box.font()).horizontalAdvance(widest)
                                + self._SPIN_CHROME)
            return box

        # One decimal, matching the row that displays it. A tenth of a
        # millimeter of solar glass is worth 0.5 uA/cm2 of absorber
        # photocurrent on the 10 ppm iron Vogt glass and 19 uA/cm2 on the
        # 703 ppm one, measured on the bundled stack, so the step is coarse
        # against the numbers this tool reports and fine against how well
        # anybody knows the thickness of their own superstrate. The two boxes
        # keep the same decimals as the cells they back: a store holding
        # 1.125 behind a cell reading 1.1 would compute one number and print
        # another.
        self.glass_mm_spin = number("100.0", 0.0, 100.0, 1, 1.1)
        self.back_mm_spin = number("100.0", 0.0, 100.0, 1, 1.1)
        self.back_mm_spin.setToolTip(
            "Used only when the LAST layer is glass-like, in which case it is treated "
            "as a thick incoherent substrate instead of a semi-infinite exit medium.")
        # One decimal, not two. The wavelength grid is built in nanometers and
        # nobody sets a band edge to a hundredth of one, so the second decimal
        # was buying nothing and costing width in three boxes at once.
        self.lam_min_spin = number("9999.9", 1, 10000, 1, 325)
        self.lam_max_spin = number("9999.9", 1, 10000, 1, 850)
        self.lam_step_spin = number("10.00", 0.1, 100, 2, 1.0)

        # The unit is said once over the group it applies to, not five times.
        # Spelling it into every caption made "Front slab (mm)" the widest thing
        # in its column, so the captions were setting the column widths and the
        # boxes could not shrink under them however narrow their contents were.
        # Two spanning headings carry the units; the word over each box is then
        # four or five letters and the box itself decides the column.
        # The two slab boxes used to lead this row. They are set in the layer's
        # own row now, in millimeters, which is where somebody looking for the
        # thickness of a piece of glass looks. The widgets survive as the place
        # those millimeters are kept; see _apply_row_units.
        fields.addWidget(caption("Wavelength (nm)", scale=0.9), 0, 0, 1, 3)
        for column, (word, box) in enumerate((
                ("from", self.lam_min_spin),
                ("to", self.lam_max_spin),
                ("step", self.lam_step_spin))):
            fields.addWidget(caption(word), 1, column)
            fields.addWidget(box, 2, column)
        fields.setColumnStretch(fields.columnCount(), 1)

        # The Data column now reports whether each material was measured over
        # the range being computed, so moving a band edge can turn a clean row
        # into a held one. Restate the column when either edge moves.
        for _spin in (self.lam_min_spin, self.lam_max_spin):
            _spin.valueChanged.connect(lambda *_: self.refresh_kk_column())

        self.compute_btn = QPushButton("Compute R / T / A")
        self.compute_btn.clicked.connect(self._request_compute)
        run_action(self.compute_btn)

        # Beside the fields, taking the rest of the row.
        #
        # Not separated from them by a stretch: a gap down the middle of a
        # bordered box reads as something missing. Compute carries the stretch
        # itself, so the row is full at any width and there is nothing between
        # the last number and the action but the spacing every other pair of
        # widgets gets. Load and Save left this row for the top of the panel:
        # they act on the whole stack, not on these five numbers.
        io_row = QHBoxLayout()
        io_row.addWidget(narrow(self.compute_btn))
        io_row.addStretch(1)
        actions = QVBoxLayout()
        actions.addStretch(1)
        actions.addLayout(io_row)
        inner.addSpacing(12)
        inner.addLayout(actions, 1)

        # One full-width row, and whatever the caller adds goes underneath it as
        # the next one. Side by side was the wrong shape: the settings need
        # about half the panel and three buttons in a column need a fifth of it,
        # so the two boxes could only be made to fill the width by leaving a
        # hole between them.
        self.settings_column = QVBoxLayout()
        self.settings_column.setSpacing(6)
        self.settings_column.addWidget(form_box)
        layout.addLayout(self.settings_column)

        self._install_row_drag()

        # A new window (start-up or New session) holds only the exit medium:
        # the user builds the stack, or opens the example or a saved session
        # (Herman, 2026-11-19). The example device is one click away.
        self.add_layer_row("Air", 0.0)

    # -- sizing --------------------------------------------------------------
    #
    # Column widths used to be fixed pixel counts, which is fragile: the header
    # font comes from the theme and from the system, so a width that fits
    # "Rough below" on one machine elides it on another. They are now measured
    # from the header text itself, with a per-column minimum for what the cell
    # widget needs, so no header can be clipped whatever the font turns out to be.

    _HEADER_PADDING = 26   # stylesheet padding, sort indicator and section border
    _CELL_PADDING = 10     # so a cell widget never touches the column edge

    # Everything a QDoubleSpinBox needs around its digits: the 15 px stepper
    # column the stylesheet gives it, its 7 px of left padding and 2 px of
    # right, the border, and a few pixels so a value never sits hard against
    # the buttons. Kept in step with the two rules in theme.py by hand, since a
    # stylesheet cannot be measured.
    _SPIN_CHROME = 32

    def add_panel_row(self, widget) -> None:
        """
        Put a caller's group box in the next row under the stack settings.

        The "After computing" actions belong immediately below the settings, not
        beside them: three buttons in a column next to a box of numbers left a
        hole between the two that no amount of stretching filled honestly. As a
        row of its own it spreads its buttons across the full width, and the two
        boxes read as two lines of one control panel.

        Results goes here too, for one reason that is purely visual and worth
        stating: this widget has 9 px layout margins of its own, so a box added
        to the panel outside it comes out 18 px wider than the boxes inside and
        the three do not line up. Adding them all through here is what makes the
        left edges agree.

        The editor does not own any of these and should not, so it offers the
        row rather than the widget.

        Each row is pinned to the height it asks for, for the same reason the
        settings box is: the panel's spare height belongs to the layer table,
        not spread thinly across three boxes of fixed content.
        """
        widget.setSizePolicy(widget.sizePolicy().horizontalPolicy(),
                             QSizePolicy.Policy.Maximum)
        self.settings_column.addWidget(widget)

    def resize_to_font(self) -> None:
        """Re-measure everything that was sized from the interface font.

        The settings boxes are as wide as the number they hold and the table
        columns as wide as their headers, both measured once at the size the
        window was built at. After a change of text size those measurements are
        stale in the one direction that shows: larger text inside a width that
        was right for smaller text is clipped text.
        """
        from PySide6.QtGui import QFontMetrics

        for box in (self.glass_mm_spin, self.back_mm_spin, self.lam_min_spin,
                    self.lam_max_spin, self.lam_step_spin):
            widest = box.property("widestValue")
            if widest:
                box.setMaximumWidth(
                    QFontMetrics(box.font()).horizontalAdvance(str(widest))
                    + self._SPIN_CHROME)
        from PySide6.QtWidgets import QApplication

        base = QApplication.font()
        for label in self.form_box.findChildren(QLabel):
            scale = label.property("captionScale")
            if scale:
                font = QFont(base)
                font.setPointSizeF(max(base.pointSizeF() * float(scale), 7.0))
                label.setFont(font)
        # The quadrature count is sized for three digits plus the arrows, and
        # those digits are wider at Large.
        for spin in self._sample_boxes_now():
            spin.setMinimumWidth(
                QFontMetrics(spin.font()).horizontalAdvance("2001") + 26)
        self._size_columns()
        self.table.resizeRowsToContents()

    #: Set on the table so theme.remeasure does not resize its columns for it;
    #: _size_columns below is the authority and measures rather more than the
    #: text each cell happens to hold.
    OWN_COLUMNS = True

    def _size_columns(self):
        """
        Width each column needs, measured rather than guessed.

        Fixed pixel widths were wrong twice over. The header font comes from the
        theme and from the system, so a width that fits "Rough below" on one
        machine elides it on another. And a spin box is wider than its digits: the
        stylesheet gives it padding and two 18 px stepper buttons, so a 66 px
        column clipped "50.0" to "50.(" and the last column lost its right edge
        entirely. Both the header and the actual cell widget are now asked how
        much room they want.
        """
        from PySide6.QtGui import QFontMetrics
        from PySide6.QtWidgets import QCheckBox, QDoubleSpinBox, QRadioButton

        # one throwaway of each kind, styled exactly as the real cells are
        sample_combo = QComboBox()
        sample_combo.addItems(self.material_names[:40] or ["Material"])
        def spin_width(maximum: float, decimals: int) -> int:
            """Width of a spin box holding the largest value its column allows.

            Measured per column rather than once: a thickness may run to a
            millimeter in nanometers, while sigma stops at 1000, and sizing every
            numeric column for the widest of them wastes panel width that the
            plots want."""
            probe = QDoubleSpinBox()
            probe.setRange(0.0, maximum)
            probe.setDecimals(decimals)
            probe.setValue(maximum)
            return probe.sizeHint().width()

        indicator = max(QCheckBox().sizeHint().width(), QRadioButton().sizeHint().width())
        # A roughness, a correlation length and a thickness spread are all in
        # nanometers and all whole numbers, so one width serves the three.
        nm_box = (QFontMetrics(self.table.font()).horizontalAdvance("500")
                  + self._SPIN_CHROME)

        # The material column has to hold the whole name, because the names now
        # carry their source: "Glass [soda-lime, 703 ppm Fe] (Vogt 2016)" is 240 px of
        # text and the old 220 px cap clipped it. Sized to what the combo asks
        # for, with headroom, since a name is worth reading in full.
        #
        # The cap went to 430 px when the names started carrying a full
        # stoichiometry, and that was the wrong trade: it sized every row for the
        # single longest name, took over half the window for the panel and left
        # the plots a strip. It is back at 300, and the name that does not fit is
        # not lost, because each combo now carries its full text as a tooltip and
        # shows it in full when the list drops down. Eliding a label is cheap;
        # spending 140 px of every row on the worst case is not.
        #
        # The units keep their parentheses. Dropping them in 4.24.1 was an
        # attempt to buy width back from the header floor, and it did return
        # 52 px, but 4.24.2 found where the width was really going, which was the
        # settings form demanding 1001 px for three numbers. With that fixed the
        # panel has room and "σ (nm)" reads as a unit rather than as two words.
        #
        # The numeric columns give that width back. Sizing them to hold the
        # largest value their range allows reserved 166, 138 and 145 px for
        # numbers nobody types: a layer is a few hundred nanometers, not the
        # millimeter the thickness range permits, and the spin box's width is
        # mostly its buttons rather than its digits, so sizing by the probe value
        # saved only a dozen pixels. These are set outright instead. A value long
        # enough to overflow still scrolls inside the field rather than being
        # lost, and the header floor below keeps the titles readable.
        # The thickness column went from 110 px to 66, which is where the room
        # for the Kramers-Kronig column came from. 110 was sized for a spin box
        # holding a millimeter in nanometers; a layer is a few hundred, and the
        # spin box lost 14 px of its own chrome in 4.31.2. The header floor
        # below will not let it go under the width of the heading whatever this
        # says, so a value can still be read.
        widget_width = {
            COL_MATERIAL: min(max(sample_combo.sizeHint().width(), 240), 300),
            COL_KK: QFontMetrics(self.table.font()).horizontalAdvance("Inconsistent") + 14,
            # Wide enough for a value and its unit together, since 4.70 puts
            # the unit in the cell and a column sized for the digits alone
            # clipped it off every row. The slab is what sets it: "1.1 mm" is
            # wider than the "1000" a film shows now that nanometers are whole
            # numbers. Sized for a superstrate rather than for the top of the
            # range, since the range only reaches 100 mm so that a slab dragged
            # into the middle of a stack keeps its value; a longer value
            # scrolls inside the field, which is the trade every numeric column
            # here already makes.
            COL_D: QFontMetrics(self.table.font()).horizontalAdvance(
                self._MM_UNIT[3]) + self._SPIN_CHROME,
            COL_INCOH: indicator,
            COL_ACTIVE: indicator,
            COL_ROUGH: indicator,
            # A roughness and a correlation length are whole numbers since
            # 4.73 and are sized for a three-digit value; the thickness spread
            # keeps a decimal for the reason given where it is built. All three
            # now ask for less than their own headings, so the heading is what
            # sets these columns and there is nothing left to win here.
            COL_SIGMA: nm_box,                 # sigma, nm
            COL_LC: nm_box,                    # Lc, nm
            COL_SPREAD: indicator,
            COL_SD: QFontMetrics(self.table.font()).horizontalAdvance(
                "50.0") + self._SPIN_CHROME,   # sigma_d, one decimal
        }

        # A row has to be at least as tall as what is put in it. The vertical
        # header's default was 30 px while every cell widget asked for 34, so
        # each one overflowed its row by four pixels and the columns came out
        # visibly staggered down the table. Measured from a real widget rather
        # than set to a number, since the stylesheet decides the height and it
        # has changed twice.
        self.table.verticalHeader().setDefaultSectionSize(
            max(sample_combo.sizeHint().height(),
                spin_width and QDoubleSpinBox().sizeHint().height(),
                indicator) + 2)

        header = self.table.horizontalHeader()
        fm = QFontMetrics(header.font())
        for col in range(self.table.columnCount()):
            text = self.table.horizontalHeaderItem(col).text()
            # The widest line, not the whole string. A heading may be written
            # over two lines to stop one word setting the width of a column of
            # check boxes: "Rough below" is 78 px of text above a 16 px
            # indicator, and stacked it needs 38.
            needed = max(fm.horizontalAdvance(line)
                         for line in text.split(chr(10))) + self._HEADER_PADDING
            cell = widget_width.get(col, 70) + self._CELL_PADDING
            self.table.setColumnWidth(col, max(cell, needed))

        self._apply_min_width()

    def _apply_min_width(self):
        """
        State the width the table cannot go below.

        natural_width() tells the main window what to ask for, but that runs
        once during the first show, before every size hint has settled, and
        being a pixel short there put a horizontal scrollbar under the table and
        cut the last column in half. A minimum width does not depend on that
        timing: if the window is genuinely too narrow the PANEL scrolls, which
        is the documented behavior, instead of the table clipping its own
        contents.

        Called again whenever rows change, because the row-number header is 14
        pixels wide with no rows and 24 with them. Measuring it at construction,
        which is the only time the column sizing runs, understated the total by
        exactly the amount that brought the scrollbar back.
        """
        total = sum(self.table.columnWidth(c) for c in range(self.table.columnCount()))
        vh = self.table.verticalHeader()
        # isHidden, not isVisible: isVisible is False for any widget whose
        # ancestors are not shown yet, which during construction is all of them,
        # so the row-number column was never counted and the minimum came out
        # 22 pixels short. isHidden reports what was actually asked for.
        if not vh.isHidden():
            total += max(vh.width(), vh.sizeHint().width())
        total += 2 * self.table.frameWidth()
        # and the vertical scrollbar, which the table reserves whether or not it
        # is currently needed. Leaving it out is what still put a horizontal
        # scrollbar under a table whose minimum was supposedly exact: the columns
        # fitted the widget and then lost the width of the bar down its side.
        #
        # Measured from the scrollbar itself, not from PM_ScrollBarExtent. The
        # style metric reports the style's own idea, 12 px here, while the theme
        # stylesheet draws 24, and trusting the metric left the table exactly 12
        # px short. Whatever the theme does, the widget knows its own size.
        bar = self.table.verticalScrollBar()
        total += max(bar.sizeHint().width(),
                     self.table.style().pixelMetric(
                         self.table.style().PixelMetric.PM_ScrollBarExtent))
        self.table.setMinimumWidth(int(total))

        # No cap on the settings box any more.
        #
        # It existed to stop the settings from widening the panel past the
        # table, which mattered while three buttons sat in a column beside them
        # and could not shrink. Now the buttons share one row and carry the
        # stretch, so the row's minimum is the five capped numbers plus three
        # button widths, comfortably under what the table already demands. The
        # cap had started doing harm instead: it held this box 17 px narrower
        # than the two below it, so three boxes meant to read as one panel did
        # not line up.

    def _size_table_height(self, visible_rows: int = 6):
        """Tall enough for a typical stack, so the table does not open as a
        two-row slot the user has to scroll or drag open."""
        header_h = self.table.horizontalHeader().height()
        row_h = self.table.verticalHeader().defaultSectionSize()
        self.table.setMinimumHeight(header_h + visible_rows * row_h + 8)

    def natural_width(self) -> int:
        """
        Width at which nothing in the table is clipped.

        The main window uses this to place the splitter, so the left panel opens
        at the size it actually needs instead of at a hardcoded fraction that was
        too small on any screen narrower than about 1500 px.

        Built on _apply_min_width's answer rather than recomputing it. The two
        used to add up the same quantities separately and drifted apart twice: the
        row-number column was counted in one and not the other, then the vertical
        scrollbar was, and each time the panel came out a few pixels under what
        the table inside it demanded, which is enough for a horizontal scrollbar
        and a clipped last column. There is now one calculation and this reads it.
        """
        self._apply_min_width()
        w = self.table.minimumWidth()

        # The caller sizes the PANEL, not the table, and this widget's own layout
        # margins sit between the two.
        margins = self.layout().contentsMargins() if self.layout() else None
        if margins is not None:
            w += margins.left() + margins.right()
        return int(w)

    def add_layer_row(self, material: str | None = None, thickness: float = 100.0):
        row = self.table.rowCount()
        self.table.insertRow(row)
        self._populate_row(row, material, thickness)
        self._refresh_row_constraints()

    def set_layer_thickness(self, index: int, value: float) -> float:
        """
        Write one layer's thickness in place, as a fit does, without rebuilding.

        `index` is the layer's position in the solved stack, not its table row;
        see row_of_layer. What comes back is the thickness the table now holds,
        which since 4.73 is rounded to a whole nanometer, so a caller keeping
        its own copy can keep the one that is actually being computed with.
        """
        row = self.row_of_layer(index)
        spin = None if row is None else self.table.cellWidget(row, COL_D)
        if spin is None:
            return float(value)
        spin.setValue(value)
        return float(spin.value())

    def _request_compute(self):
        """The button is disabled while a layer is unresolved; this is the belt
        to that braces, since the signal can also be emitted from elsewhere."""
        if self.unresolved_layers():
            self._report_unresolved()
            return
        self.computeRequested.emit()

    def unresolved_layers(self) -> dict:
        """
        Rows whose material the stack file named but this workbook does not have,
        as {row: the name the file asked for}. Empty when the stack is usable.
        """
        out = {}
        for row in range(self.table.rowCount()):
            combo = self.table.cellWidget(row, COL_MATERIAL)
            unknown = getattr(combo, "_optiqe_unknown", None) if combo else None
            if unknown:
                out[row] = unknown
        return out

    def set_layer_material(self, layer_index: int, material: str) -> bool:
        """Point a layer at a different material, e.g. after a bandgap-aligned
        n,k pair has been registered. Returns False if the material is unknown.

        `layer_index` is in the solved stack's numbering, as every caller holds
        it, and is converted to a table row here. It used to be taken as the row
        itself, which is the same number only when the table has no ambient row
        of its own. In a stack written Air / Glass / ... the two differ by one,
        and aligning the absorber's n,k to the bandgap wrote the shifted material
        into the layer in front of it: the stack came back with two absorbers,
        the new one on top of the old.
        """
        row = self.row_of_layer(layer_index)
        if row is None:
            return False
        combo = self.table.cellWidget(row, COL_MATERIAL)
        if combo is None:
            return False
        resolved = self.resolve_name(material)
        if resolved is None or resolved not in [combo.itemText(i)
                                                for i in range(combo.count())]:
            return False
        combo.setCurrentText(resolved)
        combo._optiqe_unknown = None
        return True

    def update_materials(self, material_names: list[str], sources: dict | None = None):
        """
        Swap the available material list, e.g. after loading a different nk
        workbook, keeping each row on the material it already had.

        A row whose material the new workbook does not have is marked rather than
        quietly moved. This used to fall back to the first available material,
        which is Air, so swapping to a workbook missing one column turned that
        layer into vacuum and every result after it was computed on a stack
        nobody asked for. Same failure as loading a stack by an old name, same
        answer: say so and refuse to compute.
        """
        self.material_names = material_names
        for row in range(self.table.rowCount()):
            combo = self.table.cellWidget(row, COL_MATERIAL)
            if combo is None:
                continue
            current = combo.currentText()
            resolved = self.resolve_name(current)
            combo.blockSignals(True)
            combo.clear()
            fill_material_combo(combo, material_names, self.sources,
                                session=self._session_names(),
                                current=resolved, quality=self._quality)
            if resolved:
                combo.setCurrentText(resolved)
            combo._optiqe_unknown = None if resolved else current
            combo.blockSignals(False)
        # the signals were blocked above, so the verdicts have to be restated by
        # hand; a new workbook can hold different numbers under the same name
        self.refresh_kk_column()
        self._report_unresolved()

    def _insert_above_selected(self):
        rows = sorted({idx.row() for idx in self.table.selectedIndexes()})
        row = rows[0] if rows else self.table.rowCount()
        self.table.insertRow(row)
        self._populate_row(row, None, 100.0)
        self._refresh_row_constraints()

    def _remove_selected(self):
        rows = sorted({idx.row() for idx in self.table.selectedIndexes()}, reverse=True)
        if self.table.rowCount() - len(rows) < 2:
            QMessageBox.warning(self, "Cannot remove", "Stack needs at least a front and exit layer.")
            return
        for row in rows:
            self.table.removeRow(row)
        self._refresh_row_constraints()

    # -- the Kramers-Kronig verdict, per row ----------------------------------
    #
    # Color is never the only channel: the word is always in the cell and the
    # number is always in the tooltip, so the column reads the same in
    # greyscale, in print and to a reader who cannot separate the hues.

    # The five bands before 5.4.11 stay, for a workbook whose stored strings
    # still carry them.
    _KK_ROLE = {"Consistent": "ok", "Inconsistent": "error",
                "Excellent": "ok", "Very good": "ok", "Good": "text",
                "Fair": "warning", "Bad": "error",
                "Clean": "ok", "Slight": "text", "Floor": "warning",
                "Severe": "error"}

    def kk_verdict(self, material: str):
        """
        (grade, tooltip, palette key) for how far this material can be trusted.

        The worse of the two checks, so a cell can never report a pass that the
        other contradicts, with both spelled out in the tooltip. The database
        first, because it grades whatever it holds, including a material
        registered at runtime that no sheet knows about; the workbook's stored
        strings are the fallback for a database that cannot answer.
        """
        if self.db is not None:
            try:
                kk = self.db.kk_quality(material)
                floor = self.db.sub_gap_quality(material)
                worst = self.db.data_quality(material)
                # "ungraded", not "n/a". Three rows of a five-row stack carry
                # no grade, because air and a stated constant have nothing to
                # grade, and a column of n/a reads as data that went missing
                # rather than as a question that does not arise. A word says
                # which, and the tooltip still gives the reason on every row.
                # Which check spoke, on the cell rather than only in the
                # tooltip. A pair fitted on this machine is Kramers-Kronig
                # consistent by construction and can still show "Severe" from
                # the sub-gap axis, and one word with no axis beside it reads as
                # "the extraction produced a bad pair", which is what it was
                # read as the first time it happened.
                grade = worst.grade or UNGRADED
                if worst.grade and floor.graded and worst is floor:
                    grade = f"{grade} (sub-gap)"
                return (grade,
                        kk.detail() + "<br><br>" + floor.detail(),
                        self._KK_ROLE.get(worst.grade, "disabled"))
            except Exception:
                pass
        record = self.sources.get(material)
        stored = getattr(record, "kk", "") if record is not None else ""
        floor_text = getattr(record, "sub_gap", "") if record is not None else ""
        if not stored and not floor_text:
            return (UNGRADED, "No data-quality check available for this material.",
                    "disabled")
        grades = [s.split(" (")[0] for s in (stored, floor_text) if s]
        worst = (max(grades, key=lambda g: _SEVERITY.get(g, 0))
                 if grades else UNGRADED)
        tip = "  ".join(f"{label}: {value}"
                        for label, value in (("Kramers-Kronig", stored),
                                             ("Sub-gap", floor_text)) if value)
        return (worst, tip, self._KK_ROLE.get(worst, "disabled"))

    def clamped_band(self, material: str):
        """
        The part of the computed range this material was never measured over.

        Returns (lo, hi, below_nm, above_nm) or None when the material covers
        the whole range. Outside its own range the lookup holds the edge value,
        which is silent and is the defect this reports: NiO (SETFOS) is measured
        over 380 to 780 nm, and a stack run to 1690 nm gets k = 0.4264 flat
        across the whole near infrared from it, which for a transparent oxide is
        not a small error. The consistency panel has always caught this, but only
        once somebody presses Run, and a tool whose companion paper argues that
        bad optical constants fail silently should not fail silently itself.
        """
        if self.db is None:
            return None
        try:
            lo, hi = self.db.coverage_nm(material)
        except Exception:
            return None
        if not (np.isfinite(lo) and np.isfinite(hi)):
            return None
        want_lo = float(self.lam_min_spin.value())
        want_hi = float(self.lam_max_spin.value())
        below = max(0.0, lo - want_lo)
        above = max(0.0, want_hi - hi)
        if below <= 0.0 and above <= 0.0:
            return None
        # A constant is not extrapolated by holding it. Air is n = 1 and k = 0
        # at every tabulated wavelength, and so are the transport layers entered
        # as a single index, so the held value is the measured value and there is
        # nothing to warn about. Flagging those would put a warning on most
        # stacks and teach people to ignore it, which would cost more than it
        # saves.
        try:
            _lam, n, k = self.db.raw_columns(material)
            n = np.asarray(n, dtype=float)
            k = np.asarray(k, dtype=float)
            good = np.isfinite(n) & np.isfinite(k)
            if good.any() and np.ptp(n[good]) < 1e-9 and np.ptp(k[good]) < 1e-9:
                return None
        except Exception:
            pass
        return (lo, hi, below, above)

    def _refresh_kk_cell(self, row: int):
        """Restate one row's verdict, on build and whenever its material changes."""
        from PySide6.QtGui import QColor

        from .theme import CURRENT, LIGHT

        combo = self.table.cellWidget(row, COL_MATERIAL)
        item = self.table.item(row, COL_KK)
        if combo is None or item is None:
            return
        unknown = getattr(combo, "_optiqe_unknown", None)
        if unknown:
            item.setText("not found")
            item.setToolTip(
                f"This stack asked for {unknown!r}, which is neither a material "
                f"in this workbook nor an older name for one. Nothing was "
                f"substituted. Choose the material this layer should be; "
                f"computing is refused until you do.")
            item.setForeground(QColor(CURRENT.get("error", LIGHT["error"])))
            return
        material = combo.currentText()
        grade, tip, key = self.kk_verdict(material)

        # The grade says how good the numbers are. This says whether they exist
        # over the range being computed, which is a different question and the
        # one that is easy to miss: a dataset can be Consistent and still have
        # nothing to say about two thirds of the window it is being used in.
        clamp = self.clamped_band(material)
        if clamp is not None:
            lo, hi, below, above = clamp
            bands = []
            if below > 0:
                bands.append(f"{self.lam_min_spin.value():.0f}-{lo:.0f} nm")
            if above > 0:
                bands.append(f"{hi:.0f}-{self.lam_max_spin.value():.0f} nm")
            text = f"{grade} + held" if grade else "held"
            tip = (f"<b>Measured over {lo:.0f} to {hi:.0f} nm only.</b><br>"
                   f"Outside that, n and k are held at the edge value rather "
                   f"than extrapolated, so this layer contributes a constant "
                   f"absorption over {' and '.join(bands)} that was never "
                   f"measured. Shorten the wavelength range, or choose a "
                   f"dataset that covers it.<br><br>" + tip)
            key = "warn"
        else:
            text = grade
            try:
                lo, hi = self.db.coverage_nm(material) if self.db else (0, 0)
                if np.isfinite(lo) and np.isfinite(hi):
                    tip = f"Measured over {lo:.0f} to {hi:.0f} nm.<br><br>" + tip
            except Exception:
                pass

        # And a third question, which neither of the first two asks: whether the
        # numbers that exist say anything. A band of exact zeros in k with
        # absorption on both sides is a band where the source could not resolve
        # it, and a solve reading those zeros reports a parasitic absorption
        # that is a lower bound. Two of the library's indium tin oxides are like
        # that across the visible, and nothing in the row said so.
        holes = self._unresolved_in_range(material)
        if holes:
            spans = " and ".join(f"{a:.0f}-{b:.0f} nm" for a, b in holes[:2])
            more = "" if len(holes) <= 2 else f" and {len(holes) - 2} more"
            text = f"{text} + gap" if text else "gap"
            tip = (f"<b>k is zero over {spans}{more}, inside the range being "
                   f"computed.</b><br>Absorption returns on both sides of it, so "
                   f"the zeros are what the source could not resolve rather than "
                   f"transparency. This layer's parasitic absorption over those "
                   f"bands is a lower bound. See the Sources window for how the "
                   f"column was read.<br><br>" + tip)
            key = "warn"

        item.setText(text)
        item.setToolTip(tip)
        # "warn" and "fail" are grade words, not palette keys: looked up as they
        # were, they fell back to the light theme's text color, near-black on a
        # dark row (2026-11-12)
        key = {"warn": "warning", "fail": "error"}.get(key, key)
        item.setForeground(QColor(CURRENT.get(key, LIGHT.get(key, LIGHT["text"]))))

    def _unresolved_in_range(self, material: str):
        """The unresolved-k bands of `material` that overlap what is computed."""
        if self.db is None or not material:
            return []
        try:
            bands = self.db.unresolved_k(material).bands
        except Exception:
            return []
        lo, hi = self.lam_min_spin.value(), self.lam_max_spin.value()
        return [(a, b) for a, b, _ in bands if b >= lo and a <= hi]

    def _session_names(self):
        """Materials this session added, so the dropdown can shelve them first."""
        return getattr(self.db, "session_added", set()) if self.db is not None else set()

    def _quality(self, material: str):
        """
        The verdict the dropdown sorts on, or None when there is no workbook.

        A method rather than a bound `db.data_quality` because the main window
        can swap the database underneath this editor, and a callable captured at
        construction would keep grading against the workbook that was open then.
        """
        return self.db.data_quality(material) if self.db is not None else None

    def refresh_kk_column(self):
        """Every row. After a workbook is loaded, or the theme changes."""
        for row in range(self.table.rowCount()):
            self._refresh_kk_cell(row)

    def _row_of(self, widget) -> int:
        """Which row a cell widget is in now, rather than when it was made."""
        for row in range(self.table.rowCount()):
            if self.table.cellWidget(row, COL_MATERIAL) is widget:
                return row
        return -1

    def resolve_name(self, material: str | None) -> str | None:
        """
        The current name for a material a stack file asked for, or None.

        A saved stack carries whatever the material was called when it was
        written, and 4.11 and 4.30 renamed most of the workbook to carry each
        column's source. `MaterialDatabase.LEGACY_NAMES` maps 200 old names onto
        current ones and the physics layer has always used it; this widget did
        not, so an old file's `FAPI_K` simply was not found in the dropdown.

        None means the name survives neither the alias map nor the workbook, and
        the caller must say so rather than choose something.
        """
        if not material:
            return None
        if material in self.material_names:
            return material
        if self.db is not None:
            try:
                resolved = self.db.resolve(material)
            except Exception:
                return None
            if resolved in self.material_names:
                return resolved
        return None

    def _populate_row(self, row: int, material: str | None, thickness: float):
        combo = MaterialComboBox()
        resolved = self.resolve_name(material)
        fill_material_combo(combo, self.material_names, self.sources,
                            session=self._session_names(),
                            current=resolved, quality=self._quality)
        if resolved:
            combo.setCurrentText(resolved)
        # An unfound name used to leave the combo wherever the fill parked it,
        # which is the first entry of the first shelf: Air. A stack file naming
        # four materials this workbook no longer has came up with four Air
        # layers, absorber included, and the solve then ran happily on it. The
        # name is kept on the widget instead, and compute is refused until a
        # real material is chosen.
        combo._optiqe_unknown = None if resolved else (material or "")
        combo.currentTextChanged.connect(
            lambda _t, w=combo: setattr(w, "_optiqe_unknown", None))
        self.table.setCellWidget(row, COL_MATERIAL, combo)

        # A readout rather than a field: enabled so the tooltip works, not
        # selectable or editable, since there is nothing here to change.
        verdict = QTableWidgetItem("")
        verdict.setFlags(Qt.ItemFlag.ItemIsEnabled)
        verdict.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
        self.table.setItem(row, COL_KK, verdict)
        # Looked up by identity, not captured: rows move when one is inserted
        # above them and a captured index would update the wrong cell.
        combo.currentTextChanged.connect(
            lambda _t, w=combo: self._refresh_kk_cell(self._row_of(w)))
        combo.currentTextChanged.connect(lambda _t: self._sync_compute_enabled())
        # Swapping glass for a metal changes what the row's thickness means.
        combo.currentTextChanged.connect(lambda _t: self._refresh_row_constraints())
        self._refresh_kk_cell(row)

        spin = QDoubleSpinBox()
        spin.setRange(0.0, self._NM_UNIT[2])
        spin.setDecimals(self._NM_UNIT[1])
        spin.setSuffix(self._NM_UNIT[0])
        spin.setValue(thickness)
        # By identity, like the material combo above: rows move.
        spin.valueChanged.connect(
            lambda _v, w=spin: self._on_thickness_edited(self._row_of_thickness(w)))
        spin.valueChanged.connect(lambda _v: self._apply_rough_cap())
        self.table.setCellWidget(row, COL_D, spin)

        incoh = QCheckBox()
        incoh.setToolTip("Solve this layer incoherently")
        incoh.setChecked(bool(resolved) and starts_incoherent(resolved, self.sources))
        incoh.toggled.connect(lambda checked, w=incoh: self._on_incoh_toggled(w, checked))
        self.table.setCellWidget(row, COL_INCOH, center_in_cell(incoh))
        # A new material resets the tick to what that material starts with; the
        # user's own tick stands until the material changes again.
        combo.currentTextChanged.connect(
            lambda t, w=combo: self._reset_incoh_for(self._row_of(w), t))

        radio = QRadioButton()
        radio.setToolTip("Mark this layer as the absorber")
        self._active_group.addButton(radio)
        # the absorber cannot be incoherent, so its tick follows the radio
        radio.toggled.connect(lambda _c: self._refresh_row_constraints())
        self.table.setCellWidget(row, COL_ACTIVE, center_in_cell(radio))

        rough = QCheckBox()
        rough.setToolTip("Treat the boundary below this layer as rough")
        rough.toggled.connect(lambda checked, w=rough: self._on_rough_toggled(w, checked))
        self.table.setCellWidget(row, COL_ROUGH, center_in_cell(rough))

        sigma = QDoubleSpinBox()
        sigma.setRange(0.0, 1000.0)
        sigma.setDecimals(0)
        sigma.setValue(0.0)
        sigma.setVisible(False)
        self.table.setCellWidget(row, COL_SIGMA, sigma)

        lc = QDoubleSpinBox()
        lc.setRange(1.0, 10000.0)
        lc.setDecimals(0)
        lc.setValue(50.0)
        lc.setVisible(False)
        self.table.setCellWidget(row, COL_LC, lc)

        spread = QCheckBox()
        spread.setToolTip(
            "Average the solve over a Gaussian spread of this layer's "
            "thickness. The d column becomes the mean.")
        spread.toggled.connect(
            lambda checked, w=spread: self._on_spread_toggled(w, checked))

        # The quadrature count sits beside the box that switches the spread on,
        # and appears only when it is on. It is one setting for the solve rather
        # than one per layer, so every row's box carries the same value and
        # changing it anywhere changes it everywhere.
        samples = QSpinBox()
        samples.setRange(3, 201)
        samples.setValue(self._spread_samples)
        samples.setVisible(False)
        samples.setToolTip(
            "Thickness spread samples: the quadrature points used when this "
            "layer is marked with a thickness spread. Fifteen integrate the "
            "distribution far past the precision of any measurement this will "
            "be compared against.")
        # Three digits plus the arrows. Without this the box is sized for its
        # minimum, 3, and a two or three digit count is cut off by the buttons.
        samples.setMinimumWidth(
            QFontMetrics(samples.font()).horizontalAdvance("2001") + 26)
        samples.valueChanged.connect(self._on_samples_changed)
        holder = QWidget()
        strip = QHBoxLayout(holder)
        strip.setContentsMargins(0, 0, 0, 0)
        strip.setSpacing(4)
        strip.addStretch(1)
        strip.addWidget(spread)
        strip.addWidget(samples)
        strip.addStretch(1)
        self.table.setCellWidget(row, COL_SPREAD, holder)

        sd = QDoubleSpinBox()
        sd.setRange(0.0, 1_000_000.0)
        # Whole nanometers like every other nm field (2026-11-12, Herman:
        # "eliminate once and for all the decimals in all inputs that use
        # nm"). The cap is a tenth of the layer, so a layer under 10 nm has
        # no spread to set: a sub-nanometer spread was the decimal's only use.
        sd.setDecimals(0)
        sd.setValue(0.0)
        sd.setVisible(False)
        self.table.setCellWidget(row, COL_SD, sd)
        # The cap follows the thickness, so editing d re-clamps sigma rather
        # than leaving a spread that is no longer 10% of anything.
        spin.valueChanged.connect(
            lambda _v, w=spin: self._clamp_spread(self._row_of_thickness(w)))
        sd.valueChanged.connect(lambda _v: self.stackChanged.emit())
        self._clamp_spread(row)

    def _active_radio(self, row: int):
        """The radio itself, not the container that centers it in the cell."""
        holder = self.table.cellWidget(row, COL_ACTIVE)
        return holder.findChild(QRadioButton) if holder is not None else None

    def _incoh_box(self, row: int):
        holder = self.table.cellWidget(row, COL_INCOH)
        return holder.findChild(QCheckBox) if holder is not None else None

    def _row_of_incoh(self, box) -> int:
        for row in range(self.table.rowCount()):
            if self._incoh_box(row) is box:
                return row
        return -1

    def _on_incoh_toggled(self, box, checked: bool) -> None:
        """At either end the tick is the slab choice; inside, it is the layer's."""
        row = self._row_of_incoh(box)
        if row < 0:
            return
        front, back = self.effective_ends()
        if row in (front, back):
            self.set_slab(row, checked)
            return
        self._refresh_row_constraints()
        self.stackChanged.emit()

    def _reset_incoh_for(self, row: int, material: str) -> None:
        """A layer that has just changed material starts as that material does."""
        box = self._incoh_box(row) if row >= 0 else None
        if box is None:
            return
        front, back = self.effective_ends()
        if row in (front, back):
            return          # an end follows the slab rule; the refresh syncs it
        box.blockSignals(True)
        box.setChecked(starts_incoherent(material, self.sources))
        box.blockSignals(False)

    def incoherent_layers(self) -> list:
        """
        One flag per solved layer, for run_tmm's `incoherent`.

        The two ends are their slab status, which run_tmm reads from
        is_front_glass and is_back_incoherent and not from here; the absorber
        is never incoherent; every other layer is its own tick.
        """
        front, back = self.effective_ends()
        flags = []
        for row in range(front, back + 1):
            if row in (front, back):
                flags.append(self._is_slab_row(row))
                continue
            box = self._incoh_box(row)
            radio = self._active_radio(row)
            flags.append(bool(box is not None and box.isChecked()
                              and not (radio is not None and radio.isChecked())))
        return flags

    def _rough_box(self, row: int):
        holder = self.table.cellWidget(row, COL_ROUGH)
        return holder.findChild(QCheckBox) if holder is not None else None

    def _spread_box(self, row: int):
        holder = self.table.cellWidget(row, COL_SPREAD)
        return holder.findChild(QCheckBox) if holder is not None else None

    def _sample_box(self, row: int):
        """The quadrature-count box on this row, found rather than remembered.

        There used to be a dict of these keyed on the row number. Two things go
        wrong with that and both of them bit: removing a row leaves its entry
        behind pointing at a widget Qt has already destroyed, so the next
        refresh calls setVisible on a dead C++ object and the application
        raises; and every row below a removal shifts up, so the entries that do
        survive are keyed to the wrong rows and the count is shown on the wrong
        one. Looking the widget up through the table, the way _spread_box
        above always has, has neither problem: the table is the registry.
        """
        holder = self.table.cellWidget(row, COL_SPREAD)
        return holder.findChild(QSpinBox) if holder is not None else None

    def _sample_boxes_now(self):
        """Every live quadrature box, in row order."""
        boxes = (self._sample_box(row) for row in range(self.table.rowCount()))
        return [b for b in boxes if b is not None]

    def _row_of_thickness(self, widget) -> int:
        for row in range(self.table.rowCount()):
            if self.table.cellWidget(row, COL_D) is widget:
                return row
        return -1

    def _clamp_spread(self, row: int):
        """Hold this row's sigma at or under MAX_SPREAD_FRACTION of its own d.

        Enforced on the widget rather than checked at solve time, so the number
        on screen is always one the model will actually use. A layer with no
        thickness, which is the front slab and the exit medium, gets a maximum
        of zero, which is the honest answer: there is nothing to spread.
        """
        if row < 0:
            return
        spin = self.table.cellWidget(row, COL_D)
        sd = self.table.cellWidget(row, COL_SD)
        if spin is None or sd is None:
            return
        n = self.table.rowCount()
        thickness = 0.0 if row in (0, n - 1) else spin.value()
        # whole nanometers, rounded down: a cap of 6.5 shown as 7 would let
        # a value past the cap in
        cap = float(np.floor(MAX_SPREAD_FRACTION * thickness))
        sd.setMaximum(max(cap, 0.0))
        sd.setToolTip(
            i18n.tr("Standard deviation of this layer's thickness, in nm. "
                    "At most {pct} of {d} nm, so {cap} nm.").format(
                        pct=f"{MAX_SPREAD_FRACTION:.0%}", d=f"{thickness:.6g}",
                        cap=f"{cap:.6g}")
            if thickness else
            i18n.tr("This layer has no thickness to spread."))
        if sd.value() > cap:
            sd.setValue(cap)

    # -- Basic mode (2026-11-25) ---------------------------------------------
    #
    # Basic hides the columns and buttons a first stack does not need: the
    # incoherent tick of the middle layers (the two ends are still treated as
    # thick slabs from their material), the rough interface and the thickness
    # spread with their parameter columns, the SEM cross-section analysis and
    # the reverse tick. Nothing is cleared by hiding it; advanced_in_use says
    # what a hidden control still changes, and the main window acts on it.
    _BASIC_HIDDEN_COLS = (COL_INCOH, COL_ROUGH, COL_SIGMA, COL_LC, COL_SPREAD, COL_SD)

    def set_basic(self, basic: bool) -> None:
        self._basic = bool(basic)
        for widget in (self.sem_btn, self.reverse_check):
            widget.setVisible(not self._basic)
        for col in (COL_INCOH, COL_ROUGH, COL_SPREAD):
            self.table.setColumnHidden(col, self._basic)
        self._sync_rough_columns()
        self._sync_spread_columns()
        self._apply_min_width()

    def is_basic(self) -> bool:
        return bool(getattr(self, "_basic", False))

    def _middle_incoherent(self) -> list:
        front, back = self.effective_ends()
        out = []
        for row in range(front + 1, back):
            box = self._incoh_box(row)
            if box is not None and box.isChecked():
                out.append(row)
        return out

    def advanced_in_use(self) -> list:
        """Settings Basic mode hides that are not at their defaults, in words."""
        found = []
        rough_idx, sigma, _lc = self.rough_interface()
        if rough_idx is not None:
            found.append(f"a rough interface (σ = {sigma:.0f} nm) on the stack")
        if self.thickness_spread()[0] is not None:
            found.append("a thickness spread on one layer")
        if self._middle_incoherent():
            found.append("a layer inside the stack solved incoherently")
        return found

    def reset_advanced(self) -> None:
        """Put every control Basic mode hides back to its default."""
        for row in range(self.table.rowCount()):
            for box in (self._rough_box(row), self._spread_box(row)):
                if box is not None and box.isChecked():
                    box.setChecked(False)
        for row in self._middle_incoherent():
            self._incoh_box(row).setChecked(False)

    def _sync_spread_columns(self):
        """Show the sigma column only while some layer carries a spread."""
        any_spread = any(
            (self._spread_box(row) is not None and self._spread_box(row).isChecked())
            for row in range(self.table.rowCount())) and not self.is_basic()
        if self.table.isColumnHidden(COL_SD) != (not any_spread):
            self.table.setColumnHidden(COL_SD, not any_spread)
        self._sync_sample_boxes()

    def _on_samples_changed(self, value: int) -> None:
        """One count for the solve, so every row's box follows the one edited."""
        self._spread_samples = int(value)
        for spin in self._sample_boxes_now():
            if spin.value() != value:
                spin.blockSignals(True)
                spin.setValue(value)
                spin.blockSignals(False)
        self.stackChanged.emit()

    def spread_samples(self) -> int:
        """Quadrature points for the thickness spread."""
        return int(self._spread_samples)

    def set_spread_samples(self, value: int) -> None:
        for spin in self._sample_boxes_now():
            spin.blockSignals(True)
            spin.setValue(int(value))
            spin.blockSignals(False)
        self._spread_samples = int(value)

    def _sync_sample_boxes(self) -> None:
        """Show the count on the row that carries the spread, and nowhere else."""
        for row in range(self.table.rowCount()):
            spin = self._sample_box(row)
            if spin is None:
                continue
            box = self._spread_box(row)
            spin.setVisible(bool(box is not None and box.isChecked()))

    def _on_spread_toggled(self, box, checked: bool):
        """One spread at a time, matching what run_tmm_thickness_averaged takes.

        Ticking a second layer clears the first rather than refusing, because
        refusing would leave the user to work out which of two ticks to undo.
        """
        n = self.table.rowCount()
        for row in range(n):
            cb = self._spread_box(row)
            if cb is None:
                continue
            if checked and cb is not box and cb.isChecked():
                cb.blockSignals(True)
                cb.setChecked(False)
                cb.blockSignals(False)
            sd = self.table.cellWidget(row, COL_SD)
            if sd is not None:
                sd.setVisible(cb.isChecked())
            self._clamp_spread(row)
        self._refresh_row_constraints()
        self.stackChanged.emit()

    def thickness_spread(self):
        """(layer index, sigma_nm) of the single spread layer, or (None, 0.0)."""
        n = self.table.rowCount()
        for row in range(n):
            cb = self._spread_box(row)
            if cb is not None and cb.isChecked():
                sd = self.table.cellWidget(row, COL_SD)
                return row, (sd.value() if sd else 0.0)
        return None, 0.0

    def _set_active_row(self, row: int):
        widget = self._active_radio(row)
        if widget is not None:
            widget.setChecked(True)

    # -- reordering by dragging a row ---------------------------------------
    #
    # A stack is built in an order and the order is the physics. Until 4.68 the
    # only way to put a layer somewhere else was to delete it and insert it
    # again, which loses its thickness and, if it was the absorber or carried a
    # rough interface, loses that too.
    #
    # The drag handle is the row-number strip on the left, and not the row
    # itself: every cell in a row holds a live widget, a combo box or a spin
    # box, and a press inside one of those belongs to the widget. The header is
    # the one column with nothing in it to click.
    #
    # The move is done by exchanging what the widgets hold rather than by
    # rebuilding the rows. Rebuilding means refilling a hundred and eighty six
    # materials into a combo box for every row, which is tens of milliseconds
    # and visible as a stutter under the cursor; exchanging values is immediate,
    # so the rows can follow the pointer as it crosses each boundary instead of
    # jumping into place when it is released.

    def _row_state(self, row: int) -> dict:
        """Everything a row carries, so it can be written into another row."""
        combo = self.table.cellWidget(row, COL_MATERIAL)
        radio = self._active_radio(row)
        rough, spread = self._rough_box(row), self._spread_box(row)
        sigma = self.table.cellWidget(row, COL_SIGMA)
        lc = self.table.cellWidget(row, COL_LC)
        sd = self.table.cellWidget(row, COL_SD)
        return {
            "material": combo.currentText() if combo else "",
            # A layer whose material this workbook does not have shows the name
            # it asked for rather than a substitute, and that marker has to
            # travel with the row or a move would silently resolve it.
            "unknown": getattr(combo, "_optiqe_unknown", None) if combo else None,
            # In nanometers whatever the row was showing, so a slab dragged
            # into the middle of the stack keeps its thickness instead of
            # having 1.1 read as 1.1 nm.
            "thickness": self._thickness_nm(row),
            "active": bool(radio and radio.isChecked()),
            "incoherent": bool(self._incoh_box(row) and self._incoh_box(row).isChecked()),
            "rough": bool(rough and rough.isChecked()),
            "sigma": sigma.value() if sigma else 0.0,
            "lc": lc.value() if lc else 50.0,
            "spread": bool(spread and spread.isChecked()),
            "sd": sd.value() if sd else 0.0,
        }

    def _apply_row_state(self, row: int, state: dict) -> None:
        """Write a row's contents into `row`, without rebuilding it."""
        combo = self.table.cellWidget(row, COL_MATERIAL)
        if combo is not None:
            combo.blockSignals(True)
            combo.setCurrentText(state["material"])
            combo._optiqe_unknown = state["unknown"]
            combo.blockSignals(False)
        for widget, key in ((None, "thickness"),
                            (self.table.cellWidget(row, COL_SIGMA), "sigma"),
                            (self.table.cellWidget(row, COL_LC), "lc"),
                            (self.table.cellWidget(row, COL_SD), "sd")):
            if widget is not None:
                widget.blockSignals(True)
                widget.setValue(state[key])
                widget.blockSignals(False)
        for box, key in ((self._active_radio(row), "active"),
                         (self._incoh_box(row), "incoherent"),
                         (self._rough_box(row), "rough"),
                         (self._spread_box(row), "spread")):
            if box is not None:
                box.blockSignals(True)
                box.setChecked(state[key])
                box.blockSignals(False)

    def _thickness_nm(self, row: int) -> float:
        """This row's thickness in nanometers, whatever unit its box shows."""
        spin = self.table.cellWidget(row, COL_D)
        if spin is None:
            return 0.0
        return spin.value() * 1.0e6 if self._is_slab_row(row) else spin.value()

    def _set_thickness_nm(self, row: int, nanometers: float) -> None:
        """Write a thickness given in nanometers into whatever unit the row uses."""
        spin = self.table.cellWidget(row, COL_D)
        if spin is None:
            return
        slab = self._is_slab_row(row)
        spin.blockSignals(True)
        spin.setValue(nanometers / 1.0e6 if slab else nanometers)
        spin.blockSignals(False)
        if slab:
            store = self._slab_store(row)
            store.blockSignals(True)
            store.setValue(spin.value())
            store.blockSignals(False)

    def move_layer(self, source: int, target: int) -> bool:
        """
        Move one layer to another position, carrying everything it holds.

        Returns whether anything moved. The thickness travels even through the
        two end positions, where it is disabled and reported as zero: a layer
        dragged past the front and back again is the same layer, and destroying
        its thickness on the way would make the drag a one-way trip.
        """
        n = self.table.rowCount()
        if not (0 <= source < n and 0 <= target < n) or source == target:
            return False
        states = [self._row_state(r) for r in range(n)]
        states.insert(target, states.pop(source))
        for row, state in enumerate(states):
            self._apply_row_state(row, state)
        # Units first, because what a thickness means depends on them, and the
        # material only reached its new row a moment ago.
        self._refresh_row_constraints()
        for row, state in enumerate(states):
            self._set_thickness_nm(row, state["thickness"])
        # The end rows are semi-infinite and the last one has nothing below it,
        # so whatever arrived there has to be re-checked against those rules.
        self._refresh_row_constraints()
        self.refresh_kk_column()
        self._sync_compute_enabled()
        self.table.selectRow(target)
        self.stackChanged.emit()
        return True

    def _install_row_drag(self) -> None:
        """Make the row-number strip a handle that reorders the stack."""
        header = self.table.verticalHeader()
        header.setToolTip("Drag a row by its number to move that layer through "
                          "the stack. Everything the row carries moves with it.")
        header.setCursor(Qt.CursorShape.OpenHandCursor)
        header.viewport().installEventFilter(self)
        self._drag_row = None

    def eventFilter(self, obj, event):
        header = self.table.verticalHeader()
        if obj is not header.viewport():
            return super().eventFilter(obj, event)

        kind = event.type()
        if kind == QEvent.Type.MouseButtonPress:
            if event.button() == Qt.MouseButton.LeftButton:
                row = header.logicalIndexAt(int(event.position().y()))
                self._drag_row = row if row >= 0 else None
                if self._drag_row is not None:
                    self.table.selectRow(self._drag_row)
                    header.setCursor(Qt.CursorShape.ClosedHandCursor)
        elif kind == QEvent.Type.MouseMove and self._drag_row is not None:
            # Follows the pointer one row at a time rather than jumping to
            # wherever it ended up, so the stack under the cursor is always the
            # stack that would be left if the button were released now.
            target = header.logicalIndexAt(int(event.position().y()))
            if target < 0:
                target = 0 if event.position().y() < 0 else self.table.rowCount() - 1
            while target != self._drag_row:
                step = self._drag_row + (1 if target > self._drag_row else -1)
                if not self.move_layer(self._drag_row, step):
                    break
                self._drag_row = step
            return True
        elif kind in (QEvent.Type.MouseButtonRelease, QEvent.Type.Leave):
            self._drag_row = None
            header.setCursor(Qt.CursorShape.OpenHandCursor)
        return super().eventFilter(obj, event)

    # -- thick layers, in the units they come in ----------------------------
    #
    # A window, a substrate or an encapsulant is millimeters thick. Typed into
    # a nanometer box that is 1100000, which is six zeroes to get wrong and
    # four more than the box was sized for, and until 4.70 the number was not
    # in the row at all: the thickness cell of the front and exit rows was
    # disabled and showed 0.00, while the value that mattered lived in a
    # separate pair of boxes in the Stack settings group. That is a control in
    # the wrong place. Somebody looking at a glass layer looks at the glass
    # layer's row.
    #
    # So the row's own thickness cell switches units. A slab shows millimeters
    # and a film shows nanometers, the suffix says which, and the two boxes in
    # Stack settings are gone. Those two spin boxes still exist as the place the
    # millimeter values are kept, because the stack dictionary, the project
    # format, the reverse-order command and the exports all read them by name,
    # and moving the storage as well as the control would have been two changes
    # where one was needed. They are no longer in any layout.

    #: How a row's thickness box is set up in each unit: (suffix, decimals,
    #: maximum, the widest value it has to show).
    _NM_UNIT = ("", 0, 1.0e8, "1000")
    _MM_UNIT = (" mm", 1, 100.0, "1.1 mm")

    def _material_at(self, row: int) -> str:
        combo = self.table.cellWidget(row, COL_MATERIAL)
        return combo.currentText() if combo else ""

    def _is_slab_material(self, name: str) -> bool:
        """The shelf's answer, or the override if the user gave one."""
        override = self._slab_choice.get(name)
        if override is not None:
            return override
        return is_slab_material(name, self.sources)

    def effective_ends(self) -> tuple:
        """
        The rows the solver treats as the front and exit media.

        Normally the first and the last. A stack can name its own ambient
        though, as Air / Glass / ... / Air, which is a perfectly ordinary way
        to write a device, and then the front medium is the glass and the air
        in front of it is not a layer at all.

        Skipping it is exact rather than a convenience. The ambient's index is
        1 and the layer's index is 1, so the interface between them reflects
        nothing and the layer absorbs nothing over any thickness. Dropping it
        changes no number.

        It is only skipped when what lies behind it is a slab. That condition
        is not cosmetic: a layer at row 0 is the semi-infinite entry medium and
        its tabulated thickness is ignored, so promoting an ordinary film to
        row 0 would silently throw that thickness away. A slab does not have
        that problem, because its thickness comes from its own millimeter
        value rather than from the coherent stack.
        """
        n = self.table.rowCount()
        if n < 3:
            return 0, max(n - 1, 0)

        def walk(order):
            skipped = 0
            for row in order:
                if base_name(self._material_at(row)) in AMBIENT_NAMES:
                    skipped += 1
                    continue
                return row if skipped and self._is_slab_material(
                    self._material_at(row)) else order[0]
            return order[0]

        front = walk(list(range(n)))
        back = walk(list(range(n - 1, -1, -1)))
        # Never let the two collapse onto each other or cross.
        if back <= front:
            return 0, n - 1
        return front, back

    def row_of_layer(self, index):
        """
        The table row that a solved stack's layer index refers to, or None.

        The two were the same number until 4.72, when a stack was allowed to
        name its own ambient and get_stack began handing out a layer list with
        those rows left out. Anything coming back from a fit, from a project or
        from the solver is numbered in that list and has to be put back into
        the table's numbering before it is used to find a widget.
        """
        if index is None:
            return None
        front, back = self.effective_ends()
        row = int(index) + front
        return row if front <= row <= back else None

    def layer_of_row(self, row):
        """The solved stack's index for a table row, or None if it has none."""
        if row is None:
            return None
        front, back = self.effective_ends()
        return int(row) - front if front <= row <= back else None

    def _is_ignored_row(self, row: int) -> bool:
        """Whether this row is an ambient the solver steps over."""
        front, back = self.effective_ends()
        return row < front or row > back

    def _is_slab_row(self, row: int) -> bool:
        """
        Whether this row is solved as a thick incoherent slab.

        Only the two ends can be: the solver takes one incoherent medium in
        front of the coherent stack and one behind it, and a thick layer buried
        in the middle has nowhere to go. The ends here are the effective ones,
        so a window named behind the stack's own ambient still counts.
        """
        n = self.table.rowCount()
        if n < 2 or row not in self.effective_ends():
            return False
        return self._is_slab_material(self._material_at(row))

    def _slab_store(self, row: int):
        """The spin box that keeps this end's millimeters."""
        front, _back = self.effective_ends()
        return self.glass_mm_spin if row == front else self.back_mm_spin

    def _apply_row_units(self, row: int) -> None:
        """Put the row's thickness box into the unit its layer is measured in."""
        spin = self.table.cellWidget(row, COL_D)
        if spin is None:
            return
        slab = self._is_slab_row(row)
        suffix, decimals, top, widest = self._MM_UNIT if slab else self._NM_UNIT
        # What it was, not merely whether it is about to change. A film's
        # suffix is empty, so on the first pass over a freshly built row the
        # suffix differs from the empty one it is going to get, and clearing
        # the value on "changing" alone wiped the thickness every row was
        # created with.
        was_slab = spin.suffix() == self._MM_UNIT[0]
        changing = spin.suffix() != suffix
        spin.blockSignals(True)
        if changing:
            spin.setSuffix(suffix)
            spin.setDecimals(decimals)
            spin.setRange(0.0, top)
            if was_slab and not slab:
                # Millimeters left behind in a box that now means nanometers
                # would read as a 1.1 nm film.
                spin.setValue(0.0)
        if slab:
            # Always, not only when the unit changes. Reversing the stack swaps
            # the two stores without touching a row, and a row that checked only
            # its suffix kept showing the other end's thickness.
            spin.setValue(self._slab_store(row).value())
        spin.blockSignals(False)
        if changing:
            spin.setProperty("widestValue", widest)
            set_tip(spin, self._thickness_tip(row, slab))

    def _thickness_tip(self, row: int, slab: bool) -> str:
        n = self.table.rowCount()
        if self._is_ignored_row(row):
            return ("This row names the ambient the stack already sits in, so "
                    "the solve steps over it. Nothing here is read, and "
                    "nothing is lost: an ambient layer reflects nothing at its "
                    "own interface and absorbs nothing over any thickness.")
        if slab:
            where = "front" if row == 0 else "back"
            return (f"This layer is solved as a thick incoherent slab, so its "
                    f"thickness is in millimeters. Interference inside it is "
                    f"averaged away rather than computed, which is what a "
                    f"{where} window a million wavelengths thick actually does.")
        if row in (0, n - 1):
            return ("Semi-infinite. The first and last layers are the media the "
                    "stack sits between, and a medium has no far side. Choose a "
                    "material from the Ambient, glass and substrates shelf to "
                    "make this a thick slab with a thickness in millimeters.")
        combo = self.table.cellWidget(row, COL_MATERIAL)
        name = combo.currentText() if combo else ""
        box = self._incoh_box(row)
        if box is not None and box.isChecked():
            return ("Layer thickness in nm. This layer is solved incoherently, "
                    "so it may be as thick as a real window: 1 mm is 1000000.")
        if is_slab_material(name, self.sources):
            return ("Layer thickness in nm. This material is a window or a "
                    "substrate and is being treated here as one more coherent "
                    "film. That is right for a thin coating; tick Incoh. for a "
                    "millimeter of glass.")
        return "Layer thickness in nm."

    def _on_thickness_edited(self, row: int) -> None:
        """Keep the millimeter store in step with the box the user typed into."""
        if not self._is_slab_row(row):
            return
        spin = self.table.cellWidget(row, COL_D)
        store = self._slab_store(row)
        if spin is not None and abs(store.value() - spin.value()) > 1e-12:
            store.blockSignals(True)
            store.setValue(spin.value())
            store.blockSignals(False)
            self.stackChanged.emit()

    def set_slab(self, row: int, thick: bool | None) -> None:
        """
        Override whether this row's material is solved as a slab.

        None restores the default the shelf implies. The choice is keyed on the
        material, not the row, for the same reason the fit bounds are: a layer's
        index moves when the stack is reordered and the decision belongs to what
        the layer is made of.
        """
        combo = self.table.cellWidget(row, COL_MATERIAL)
        name = combo.currentText() if combo else ""
        if not name:
            return
        if thick is None:
            self._slab_choice.pop(name, None)
        else:
            self._slab_choice[name] = bool(thick)
        self._refresh_row_constraints()
        self.stackChanged.emit()

    def _ignored_rows(self) -> list:
        """
        The rows the solve steps over, outermost first.

        These are the rows in which the stack names the ambient it already sits
        in. They are not an error and not a layer: an ambient row carries the
        ambient's own index, so the interface between the two reflects nothing
        and the row absorbs nothing over any thickness. Leaving them out of the
        solve changes no number, which is why the tool does it rather than
        complaining. See effective_ends for the one condition.
        """
        front, back = self.effective_ends()
        n = self.table.rowCount()
        return [r for r in range(n) if r < front or r > back]

    def _refresh_buried_note(self) -> None:
        """Say which rows the solver is stepping over, when there are any."""
        if not hasattr(self, "buried_row"):
            return
        front, back = self.effective_ends()
        ignored = self._ignored_rows()
        self.buried_row.setVisible(bool(ignored))
        if not ignored:
            return
        rows = ", ".join(str(r + 1) for r in ignored)
        one = len(ignored) == 1
        plural, verb = ("", "names") if one else ("s", "name")
        them = "it" if one else "them"
        ends = " and ".join(
            f"{self._material_at(r).split(' (')[0]} on row {r + 1}"
            for r in dict.fromkeys((front, back)))
        self.buried_note.setText(
            f"Row{plural} {rows} {verb} the ambient the stack already sits in, so "
            f"the solve starts and ends at {ends}. An ambient layer carries the "
            f"same index as the ambient, so the interface reflects nothing and "
            f"the layer absorbs nothing: leaving {them} out changes no number. "
            f"Tidy up removes {them} from the table.")

    def _remove_buried_ambient(self) -> None:
        """Delete the ambient rows the solve is already stepping over."""
        rows = sorted(self._ignored_rows(), reverse=True)
        if not rows or self.table.rowCount() - len(rows) < 2:
            return
        for row in rows:
            self.table.removeRow(row)
        self._reindex_radios() if hasattr(self, "_reindex_radios") else None
        self._refresh_row_constraints()
        self.refresh_kk_column()
        self._sync_compute_enabled()
        self.stackChanged.emit()

    def _apply_rough_cap(self):
        """Cap σ of the rough interface at what its neighboring layers allow."""
        check = getattr(self, "conformal_check", None)
        if check is None:
            return
        from tmm.roughness import roughness_cap
        n = self.table.rowCount()
        rough = next((r for r in range(n)
                      if self._rough_box(r) is not None and self._rough_box(r).isChecked()),
                     None)
        check.setVisible(rough is not None)
        if rough is None:
            return
        thick = []
        for r in range(n):
            spin = self.table.cellWidget(r, COL_D)
            # the end rows are media, not films, and a slab is millimeters
            edge = r in (0, n - 1) or self._is_slab_row(r)
            thick.append(0.0 if spin is None or edge else spin.value())
        cap, why = roughness_cap(thick, rough, check.isChecked())
        sigma = self.table.cellWidget(rough, COL_SIGMA)
        if sigma is not None:
            sigma.setMaximum(min(cap, 1000.0) if cap >= 1.0 else 0.0)
            sigma.setToolTip(i18n.tr("RMS roughness of the interface, in nm.")
                             + (" " + why if why else ""))

    def _refresh_row_constraints(self):
        """Row 0 (front) and the last row (exit) have their thickness cells disabled.
        The last row has no layer beneath it, so it cannot carry a rough interface."""
        self._apply_rough_cap()
        # runs after every add and remove, which is where the row-number header
        # changes width and the table's minimum has to be restated
        self._sync_rough_columns()
        self._sync_spread_columns()
        self._apply_min_width()
        self._refresh_buried_note()
        n = self.table.rowCount()
        for row in range(n):
            self._apply_row_units(row)
            spin = self.table.cellWidget(row, COL_D)
            if spin is not None:
                # An end row used to be flatly disabled. It still is when it is
                # a semi-infinite medium, and it is not when it is a slab,
                # because a slab has a thickness and this is where it is set.
                # A row the solve steps over is disabled and shows nothing,
                # since printing a thickness nobody reads is the kind of quiet
                # lie this column exists to avoid.
                front, back = self.effective_ends()
                ignored = row < front or row > back
                if ignored and spin.value():
                    spin.blockSignals(True)
                    spin.setValue(0.0)
                    spin.blockSignals(False)
                spin.setEnabled(not ignored
                                and (self._is_slab_row(row)
                                     or row not in (front, back)))
            spread = self._spread_box(row)
            if spread is not None:
                edge = row in (0, n - 1)
                spread.setEnabled(not edge)
                if edge and spread.isChecked():
                    spread.blockSignals(True)
                    spread.setChecked(False)
                    spread.blockSignals(False)
                    sd = self.table.cellWidget(row, COL_SD)
                    if sd is not None:
                        sd.setVisible(False)
                self._clamp_spread(row)

            incoh = self._incoh_box(row)
            if incoh is not None:
                front, back = self.effective_ends()
                ignored = row < front or row > back
                radio = self._active_radio(row)
                absorber = radio is not None and radio.isChecked()
                want = incoh.isChecked()
                if row in (front, back):
                    want = self._is_slab_row(row)
                    incoh.setProperty("endTick", True)
                elif incoh.property("endTick"):
                    # An end's tick is its slab status, not a choice. A row
                    # that stops being an end (a layer added after it, or each
                    # row in turn while a stack loads) starts again from what
                    # its material starts with: a 100 nm MgF2 coat that was
                    # the back slab for a moment is not incoherent inside.
                    incoh.setProperty("endTick", False)
                    want = starts_incoherent(self._material_at(row), self.sources)
                # an ambient end is the medium itself and has no slab to be
                ambient_end = (row in (front, back)
                               and base_name(self._material_at(row)) in AMBIENT_NAMES)
                if absorber or ignored or ambient_end:
                    want = False
                if incoh.isChecked() != want:
                    incoh.blockSignals(True)
                    incoh.setChecked(want)
                    incoh.blockSignals(False)
                incoh.setEnabled(not (absorber or ignored or ambient_end))
                # the thickness tip of an interior row depends on the tick
                spin_d = self.table.cellWidget(row, COL_D)
                if spin_d is not None and not self._is_slab_row(row):
                    set_tip(spin_d, self._thickness_tip(row, False))

            rough = self._rough_box(row)
            if rough is not None:
                last = row == n - 1
                if last and rough.isChecked():
                    rough.blockSignals(True)
                    rough.setChecked(False)
                    rough.blockSignals(False)
                    for col in (COL_SIGMA, COL_LC):
                        w = self.table.cellWidget(row, col)
                        if w is not None:
                            w.setVisible(False)
                rough.setEnabled(not last)

    def _sync_rough_columns(self):
        """
        Show the two roughness parameter columns only while an interface is rough.

        They are 221 px of a 1049 px table and they mean nothing until the box
        beside them is ticked, which for most stacks is never. Hiding them is
        what lets the panel fit a 1366 px screen without a horizontal scrollbar.
        The tick itself stays visible, or the feature would be undiscoverable.
        """
        any_rough = any(
            (self._rough_box(row) is not None and self._rough_box(row).isChecked())
            for row in range(self.table.rowCount())) and not self.is_basic()
        for col in (COL_SIGMA, COL_LC):
            if self.table.isColumnHidden(col) == (not any_rough):
                continue
            self.table.setColumnHidden(col, not any_rough)

    def _on_rough_toggled(self, box, checked: bool):
        """Only one rough interface is supported, so ticking one clears the rest.
        The two parameter fields exist on every row but are hidden until needed."""
        n = self.table.rowCount()
        for row in range(n):
            cb = self._rough_box(row)
            if cb is None:
                continue
            if checked and cb is not box and cb.isChecked():
                cb.blockSignals(True)
                cb.setChecked(False)
                cb.blockSignals(False)
            on = cb.isChecked()
            for col in (COL_SIGMA, COL_LC):
                w = self.table.cellWidget(row, col)
                if w is not None:
                    w.setVisible(on)
        self._refresh_row_constraints()
        self.stackChanged.emit()

    def _on_reverse_toggled(self, _checked: bool):
        """Reverse the layer order in place. Everything that refers to a layer by
        position has to follow, which is why this rebuilds from get_stack()
        rather than shuffling widgets."""
        s = self.get_stack()
        n = len(s["layers"])
        if n < 2:
            return
        rough = s.get("roughInterface")
        reversed_stack = dict(s)
        reversed_stack["layers"] = list(reversed(s["layers"]))
        reversed_stack["thicknesses"] = list(reversed(s["thicknesses"]))
        reversed_stack["activeLayer"] = n - 1 - s["activeLayer"]
        # interface k lay between layers k and k+1; after reversal those two
        # layers sit at n-1-k-1 and n-1-k, so the interface index becomes n-2-k
        reversed_stack["roughInterface"] = None if rough is None else (n - 2 - rough)
        # the front slab becomes the back slab, so its thickness travels with it
        reversed_stack["dGlassmm"] = s.get("dBackmm", 1.1)
        reversed_stack["dBackmm"] = s.get("dGlassmm", 1.1)
        if s.get("incoherentLayers") is not None:
            reversed_stack["incoherentLayers"] = list(reversed(s["incoherentLayers"]))
        self._set_stack_rows(reversed_stack)

    def rough_interface(self):
        """(index, sigma_nm, Lc_nm) of the single rough interface, or (None, 0, 50).

        The index is 0-based on the boundary between layers index and index+1,
        matching run_tmm's k_interface."""
        for row in range(self.table.rowCount() - 1):
            cb = self._rough_box(row)
            if cb is not None and cb.isChecked():
                sigma = self.table.cellWidget(row, COL_SIGMA)
                lc = self.table.cellWidget(row, COL_LC)
                return (row,
                        sigma.value() if sigma else 0.0,
                        lc.value() if lc else 50.0)
        return (None, 0.0, 50.0)

    def is_front_glass(self) -> bool:
        return self._is_slab_row(self.effective_ends()[0])

    def is_back_glass(self) -> bool:
        """Whether the LAST layer should be treated as a thick incoherent slab.

        Detected from the material name, exactly like the front. That is what makes
        "Reverse stack order" work without any special case: flipping the list moves
        a glass superstrate to the end, where this picks it up as a substrate, and
        the two slab thicknesses are swapped along with it."""
        n = self.table.rowCount()
        if n < 2:
            return False
        return self._is_slab_row(self.effective_ends()[1])

    def get_stack(self) -> dict:
        """
        The stack as the solver should see it.

        Rows the stack names for its own ambient are left out. A device written
        Air / Glass / ... / Air has nine rows and eight layers: the leading air
        is the medium the whole calculation already sits in, its index is the
        ambient's index, and the interface between them reflects nothing. See
        effective_ends for when a row qualifies and why the condition is not
        cosmetic.

        Everything indexed into the layer list is renumbered with it: the
        active layer, the rough interface and the thickness spread. What comes
        back is a stack whose indices are its own, so nothing downstream has to
        know that the table had extra rows.
        """
        front, back = self.effective_ends()
        materials, thicknesses = [], []
        active_layer = 0
        for row in range(front, back + 1):
            combo = self.table.cellWidget(row, COL_MATERIAL)
            spin = self.table.cellWidget(row, COL_D)
            radio = self._active_radio(row)
            materials.append(combo.currentText())
            # The two ends are semi-infinite in the coherent solve whatever
            # their row shows: a slab's millimeters travel separately.
            thicknesses.append(0.0 if row in (front, back) else spin.value())
            if radio.isChecked():
                active_layer = row - front
        rough_idx, sigma, lc = self.rough_interface()
        spread_idx, spread_sigma = self.thickness_spread()
        if rough_idx is not None:
            rough_idx = rough_idx - front
            if not 0 <= rough_idx < len(materials) - 1:
                rough_idx, sigma = None, 0.0
        if spread_idx is not None:
            spread_idx = spread_idx - front
            if not 0 < spread_idx < len(materials) - 1:
                spread_idx, spread_sigma = None, 0.0
        active_layer = min(max(active_layer, 0), max(len(materials) - 1, 0))
        return {
            "layers": materials,
            "thicknesses": thicknesses,
            "lambdaMin": self.lam_min_spin.value(),
            "lambdaMax": self.lam_max_spin.value(),
            "lambdastep": self.lam_step_spin.value(),
            "activeLayer": active_layer,
            "dGlassmm": self.glass_mm_spin.value(),
            "dBackmm": self.back_mm_spin.value(),
            "isBackGlass": self.is_back_glass(),
            "roughInterface": rough_idx,
            "roughSigma": sigma,
            "roughLc": lc,
            "roughConformal": bool(self.conformal_check.isChecked()),
            "spreadLayer": spread_idx,
            "spreadSigma": spread_sigma,
            "incoherentLayers": self.incoherent_layers(),
        }

    def set_stack(self, stack: dict):
        self._set_stack_rows(stack)
        self._report_unresolved()

    #: The stack a new window opened with until 2026-11-19. New windows now
    #: start with Air alone; the test suite loads this one where its checks
    #: were written against it.
    REFERENCE_STACK = (("Glass [soda-lime, 10 ppm Fe] (Vogt 2016)", 0.0),
                       ("ITO (Minenkov 2024)", 130.0),
                       ("Meo2PACZ (Phung 2022)", 3.0),
                       ("MAPbI₃ [1.61] (Haddad 2020)", 500.0),
                       ("Air", 0.0))

    def load_reference_stack(self):
        """Load REFERENCE_STACK with the absorber active, keeping the wavelength settings."""
        self.set_stack({
            "layers": [m for m, _ in self.REFERENCE_STACK],
            "thicknesses": [d for _, d in self.REFERENCE_STACK],
            "activeLayer": 3,
            "lambdaMin": self.lam_min_spin.value(),
            "lambdaMax": self.lam_max_spin.value(),
            "lambdastep": self.lam_step_spin.value(),
            "dGlassmm": self.glass_mm_spin.value(),
            "dBackmm": self.back_mm_spin.value(),
        })

    def _report_unresolved(self):
        """
        Name every layer this workbook could not supply, once, after a load.

        Silence is the thing being fixed here. A stack that quietly loses four
        layers to Air still solves, still fits a thickness, and still returns an
        R and a T that look like a device, so nothing downstream can tell that
        the model describes a different stack from the one that was asked for.
        """
        missing = self.unresolved_layers()
        self._sync_compute_enabled()
        if not missing:
            return
        from PySide6.QtWidgets import QMessageBox

        rows = "\n".join(f"    layer {row}: {name}" for row, name in missing.items())
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle("Materials not in this workbook")
        box.setText(f"{len(missing)} layer(s) of this stack name a material that is "
                    f"neither in the current workbook nor an older name for one:")
        box.setInformativeText(
            f"{rows}\n\nNothing was substituted for them, because a silently "
            f"substituted layer produces a result that looks correct and is not. "
            f"Those rows are marked 'not found' in the Data column. Choose the "
            f"material each should be, or load the workbook it came from. "
            f"Computing is refused until then.")
        # open() rather than exec(): exec() spins a nested event loop, which
        # blocks whatever called set_stack until someone clicks. Loading a
        # project should not stop halfway through on a warning, and a test that
        # loads a stack should not hang. Held on self so it outlives this call.
        box.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self._unresolved_box = box
        box.open()

    def _sync_compute_enabled(self):
        """Compute is offered only when every layer is a real material."""
        missing = self.unresolved_layers()
        if not hasattr(self, "compute_btn"):
            return
        self.compute_btn.setEnabled(not missing)
        # Back to the label rather than to nothing: the button is capped at 60%
        # of the width its text wants, so the tooltip is where the full text
        # lives and clearing it left the one button whose label is elided with
        # nothing to show.
        self.compute_btn.setToolTip(
            "Set the layers marked 'not found' before computing"
            if missing else self.compute_btn.text())

    def _set_stack_rows(self, stack: dict):
        self.table.setRowCount(0)
        for mat, th in zip(stack["layers"], stack["thicknesses"]):
            self.add_layer_row(mat, th)
        self.lam_min_spin.setValue(stack.get("lambdaMin", 325))
        self.lam_max_spin.setValue(stack.get("lambdaMax", 850))
        self.lam_step_spin.setValue(stack.get("lambdastep", 1.0))
        self.glass_mm_spin.setValue(stack.get("dGlassmm", 1.1))
        self.back_mm_spin.setValue(stack.get("dBackmm", 1.1))
        # The rows were built before those two lines ran, so the end rows are
        # still showing whatever the previous stack's slabs were.
        self._refresh_row_constraints()
        # Each row is the last one until the next is added, and a glass there
        # is the back slab, in mm; the row that follows makes it interior and
        # clears the box. Put back the nm the stack was saved with, or a 1 mm
        # glass inside the stack loads as 0 nm.
        n_rows = self.table.rowCount()
        for row, th in enumerate(stack["thicknesses"][:n_rows]):
            if 0 < row < n_rows - 1 and not self._is_slab_row(row):
                spin = self.table.cellWidget(row, COL_D)
                if spin is not None and abs(spin.value() - float(th)) > 1e-9:
                    spin.blockSignals(True)
                    spin.setValue(float(th))
                    spin.blockSignals(False)
        self._set_active_row(stack.get("activeLayer", 0))
        # Interior ticks as saved. A stack saved before 5.4.7 has none, and its
        # rows keep what their materials start with.
        flags = stack.get("incoherentLayers")
        if flags is not None:
            front, back = self.effective_ends()
            for i, flag in enumerate(flags):
                row = front + i
                if front < row < back:
                    box = self._incoh_box(row)
                    if box is not None:
                        box.blockSignals(True)
                        box.setChecked(bool(flag))
                        box.blockSignals(False)

        rough = stack.get("roughInterface")
        conformal = bool(stack.get("roughConformal", False))
        if "roughConformal" not in stack and rough is not None:
            # A stack saved before 5.15 has no tick. Where its σ is more than a
            # leveling layer allows and a conformal one admits it, the tick is
            # set, so the session opens with the σ it was saved with.
            from tmm.roughness import roughness_cap
            thick = [float(v) for v in stack.get("thicknesses", [])]
            if thick:
                thick[0] = thick[-1] = 0.0
            s_old = float(stack.get("roughSigma", 0.0))
            if (s_old > roughness_cap(thick, rough, False)[0]
                    and s_old <= roughness_cap(thick, rough, True)[0]):
                conformal = True
        self.conformal_check.blockSignals(True)
        self.conformal_check.setChecked(conformal)
        self.conformal_check.blockSignals(False)
        if rough is not None and 0 <= rough < self.table.rowCount() - 1:
            sigma = self.table.cellWidget(rough, COL_SIGMA)
            if sigma is not None:
                sigma.setMaximum(1000.0)    # the cap is set again once the tick is in
            lc = self.table.cellWidget(rough, COL_LC)
            if sigma is not None:
                sigma.setValue(float(stack.get("roughSigma", 0.0)))
            if lc is not None:
                lc.setValue(float(stack.get("roughLc", 50.0)))
            # _rough_box, not cellWidget: the cell holds a container that
            # centers the checkbox, so cellWidget returns a bare QWidget. Calling
            # setChecked on it raised on every load of a stack that had a rough
            # interface, and because the exception left this function before the
            # refresh, the interface was silently not applied: the stack loaded,
            # computed, and quietly ignored the roughness it was saved with.
            cb = self._rough_box(rough)
            if cb is not None:
                cb.setChecked(True)

        spread = stack.get("spreadLayer")
        if spread is not None and 0 < spread < self.table.rowCount() - 1:
            # The thickness has to be in place before the sigma, because the
            # cap is a fraction of it and a sigma set against a stale thickness
            # would be clamped to the wrong number.
            self._clamp_spread(spread)
            sd = self.table.cellWidget(spread, COL_SD)
            if sd is not None:
                sd.setValue(float(stack.get("spreadSigma", 0.0)))
            box = self._spread_box(spread)
            if box is not None:
                box.setChecked(True)
        self._refresh_row_constraints()
        self.stackChanged.emit()

    def set_rough_interface(self, index, sigma_nm: float, lc_nm: float):
        """Used by the fit dialog to publish the roughness it just fitted with,
        so the Stack definition tab shows the same interface the fit assumed.

        `index` is the interface in the solved stack's numbering, between its
        layers index and index + 1, which is what run_tmm took."""
        index = self.row_of_layer(index)
        for row in range(self.table.rowCount()):
            cb = self._rough_box(row)
            if cb is None:
                continue
            want = index is not None and row == index
            if cb.isChecked() != want:
                cb.blockSignals(True)
                cb.setChecked(want)
                cb.blockSignals(False)
            if want:
                sw, lw = self.table.cellWidget(row, COL_SIGMA), self.table.cellWidget(row, COL_LC)
                if sw is not None:
                    # A roughness that was measured or fitted and is more than
                    # a leveling layer allows says the thin layer follows the
                    # surface: tick Conformal where that admits it, so the
                    # number arrives whole instead of cut at the cap (5.15).
                    from tmm.roughness import roughness_cap
                    n = self.table.rowCount()
                    thick = []
                    for r in range(n):
                        spin = self.table.cellWidget(r, COL_D)
                        edge = r in (0, n - 1) or self._is_slab_row(r)
                        thick.append(0.0 if spin is None or edge else spin.value())
                    s_new = float(sigma_nm)
                    if (not self.conformal_check.isChecked()
                            and s_new > roughness_cap(thick, row, False)[0]
                            and s_new <= roughness_cap(thick, row, True)[0]):
                        self.conformal_check.blockSignals(True)
                        self.conformal_check.setChecked(True)
                        self.conformal_check.blockSignals(False)
                    cap = roughness_cap(thick, row, self.conformal_check.isChecked())[0]
                    sw.setMaximum(min(cap, 1000.0) if cap >= 1.0 else 0.0)
                    sw.setValue(s_new)
                if lw is not None:
                    lw.setValue(float(lc_nm))
            for col in (COL_SIGMA, COL_LC):
                w = self.table.cellWidget(row, col)
                if w is not None:
                    w.setVisible(want)
        self._refresh_row_constraints()
        self.stackChanged.emit()

    def set_thickness_spread(self, index, sigma_nm: float):
        """Publish a fitted thickness spread, the counterpart of
        set_rough_interface above.

        One layer at a time, like the roughness, so ticking this row unticks
        every other. `index` is a layer in the solved stack's numbering.
        Passing None clears the spread entirely, which is what a fit that
        drove sigma to zero means.

        The value goes through the same clamp the spin box applies to a typed
        one, so a fitted sigma above this layer's share of its own thickness
        lands on the cap rather than on a number the model will not use.
        """
        row = self.row_of_layer(index) if index is not None else None
        for r in range(self.table.rowCount()):
            cb = self._spread_box(r)
            if cb is None:
                continue
            want = row is not None and r == row and float(sigma_nm) > 0
            if cb.isChecked() != want:
                cb.blockSignals(True)
                cb.setChecked(want)
                cb.blockSignals(False)
            if want:
                self._clamp_spread(r)
                sd = self.table.cellWidget(r, COL_SD)
                if sd is not None:
                    sd.setValue(float(sigma_nm))
        self._sync_spread_columns()
        self._refresh_row_constraints()
        self.stackChanged.emit()

    def _open_sem_roughness(self):
        """The SEM cross-section window, kept open beside the stack."""
        from .sem_roughness_dialog import SemRoughnessDialog
        if self.db is None:
            QMessageBox.information(self, "No library",
                                    "The material library is not available here.")
            return
        win = getattr(self, "_sem_window", None)
        if win is None:
            win = SemRoughnessDialog(self.db, self.sources, parent=self,
                                     on_apply=self._apply_sem_roughness)
            self._sem_window = win
            # a project opened before the window ever was
            pending = getattr(self, "_sem_pending", None)
            if pending:
                win.apply_state(pending)
            self._sem_pending = None
        win.show()
        win.raise_()
        win.activateWindow()

    def sem_state(self) -> dict | None:
        """The SEM window's image and settings, for the project file."""
        win = getattr(self, "_sem_window", None)
        if win is not None:
            return win.state()
        return getattr(self, "_sem_pending", None)

    def set_sem_state(self, state: dict | None):
        """From a project: into the window if it exists, else held for it."""
        win = getattr(self, "_sem_window", None)
        if win is not None:
            win.apply_state(state)
            self._sem_pending = None
        else:
            self._sem_pending = state or None

    def _apply_sem_roughness(self, sigma_nm: float, lc_nm: float, name: str):
        """
        Put one traced interface's sigma and Lc on the stack's rough interface.

        Onto the interface already ticked, if there is one. If there is none the
        user is asked which it is: the trace knows its interfaces by the names
        typed in the SEM window, which need not be the stack's material names.
        """
        from PySide6.QtWidgets import QInputDialog
        lc = float(lc_nm) if np.isfinite(lc_nm) else 50.0
        index, _s, _l = self.rough_interface()
        layer = self.layer_of_row(index) if index is not None else None
        if layer is None:
            s = self.get_stack()
            names = s["layers"]
            choices = [f"{names[i]}  |  {names[i + 1]}" for i in range(len(names) - 1)]
            if not choices:
                return
            pick, ok = QInputDialog.getItem(
                self, "Which interface?",
                f"Apply σ = {sigma_nm:.0f} nm and Lc = {lc:.0f} nm from '{name}' to:",
                choices, 0, False)
            if not ok:
                return
            layer = choices.index(pick)
        # whole nanometers, as the stack keeps them (4.73)
        sigma, lc = float(round(float(sigma_nm))), float(round(lc))
        self.set_rough_interface(layer, sigma, lc)
        try:
            self.window().statusBar().showMessage(
                f"Rough interface set from the SEM trace of '{name}': "
                f"σ = {sigma:.0f} nm, Lc = {lc:.0f} nm", 6000)
        except Exception:
            pass

    def _save_stack_dialog(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save stack settings", "", "JSON (*.json)")
        if not path:
            return
        s = self.get_stack()
        save_stack_settings(path, s["layers"], s["thicknesses"], s["lambdaMin"],
                             s["lambdaMax"], s["lambdastep"], s["activeLayer"], s["dGlassmm"],
                             s.get("roughInterface"), s.get("roughSigma", 0.0),
                             s.get("roughLc", 50.0),
                             incoherent_layers=s.get("incoherentLayers"))

    def stack_as_table(self) -> str:
        """
        The stack as a tab separated table, header row included.

        Tab separated rather than comma, because that is what pastes into a
        spreadsheet cell by cell without an import dialog, and because several
        material names contain commas.

        The Kramers-Kronig verdict travels with the table on purpose. A stack
        pasted into a manuscript without it is a list of names that cannot be
        judged, and the whole argument of this tool is that the name is not
        enough.
        """
        s = self.get_stack()
        n = len(s["layers"])
        # From the stack rather than from the table, so the interface is
        # numbered the way the layers beside it are. The two differ as soon as
        # the stack names its own ambient.
        rough_idx = s.get("roughInterface")
        sigma, lc = s.get("roughSigma", 0.0), s.get("roughLc", 50.0)
        # "Data" rather than "Kramers-Kronig": the cell holds the worse of the
        # two checks, so a column can read Floor there and be perfectly
        # Kramers-Kronig consistent. Calling the exported column what the table
        # calls it stops the paste being misread.
        head = ["#", "Material", "d (nm)", "Incoherent", "Active", "Data",
                "sigma (nm)", "Lc (nm)"]
        flags = s.get("incoherentLayers") or [False] * n
        lines = ["\t".join(head)]
        for layer in range(n):
            row = self.row_of_layer(layer)
            item = None if row is None else self.table.item(row, COL_KK)
            verdict = item.text() if item is not None else ""
            if layer == 0:
                thick = "incoherent" if s["dGlassmm"] else "semi-infinite"
            elif layer == n - 1:
                thick = "semi-infinite"
            else:
                thick = f"{s['thicknesses'][layer]:.6g}"
            rough = (f"{sigma:.6g}", f"{lc:.6g}") if layer == rough_idx else ("", "")
            lines.append("\t".join([
                str(layer), s["layers"][layer], thick,
                "yes" if layer < len(flags) and flags[layer] else "",
                "yes" if layer == s["activeLayer"] else "",
                verdict, rough[0], rough[1]]))
        lines.append("")
        lines.append(f"Wavelengths\t{s['lambdaMin']:.6g} to {s['lambdaMax']:.6g} nm "
                     f"in steps of {s['lambdastep']:.6g} nm")
        if s["dGlassmm"]:
            lines.append(f"Front slab\t{s['dGlassmm']:.6g} mm, treated incoherently")
        if s.get("dBackmm"):
            lines.append(f"Back slab\t{s['dBackmm']:.6g} mm, treated incoherently")
        return "\n".join(lines)

    def _copy_stack_to_clipboard(self):
        text = self.stack_as_table()
        QApplication.clipboard().setText(text)
        # Said out loud, because a clipboard write is otherwise invisible: the
        # button looks exactly the same whether it worked or not. Wrapped
        # because this widget is also built without a main window around it in
        # the validators, where there is no status bar to talk to.
        rows = len(self.get_stack()["layers"])
        try:
            self.window().statusBar().showMessage(
                f"Copied {rows} layers to the clipboard", 4000)
        except Exception:
            pass

    def _load_stack_dialog(self):
        path, _ = QFileDialog.getOpenFileName(self, "Load stack settings", "", "JSON (*.json)")
        if not path:
            return
        try:
            self.set_stack(load_stack_settings(path))
        except Exception as e:
            QMessageBox.critical(self, "Load failed", str(e))

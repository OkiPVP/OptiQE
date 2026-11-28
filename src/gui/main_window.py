"""Main application window: stack editor + R/T/A plot + J_SC,max budget + fit launcher."""

from __future__ import annotations

import math
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QHBoxLayout, QVBoxLayout, QPushButton,
    QTableWidget, QTableWidgetItem, QMessageBox, QSplitter, QLabel, QGroupBox,
    QTabWidget, QFileDialog, QScrollArea, QComboBox, QToolBar, QSizePolicy,
    QHeaderView, QDoubleSpinBox, QDialog, QProgressDialog
)
from PySide6.QtCore import Qt, QSettings

from tmm.materials import MaterialDatabase
from tmm.sources import (citations_for as sources_for, load as load_sources,
                         lookup as source_for)
from tmm import provenance
from tmm.version import (APP_NAME, RELEASE_DATE, SETTINGS_APP, SETTINGS_ORG,
                         __version__)
from tmm import project as project_io
from tmm.photocurrent import load_am15, flux_on_grid, jsc_mA_cm2
from tmm import spectrum as spectra
from tmm.stack import front_stack_transmission
from tmm.thickness_average import ThicknessSpread, run_tmm_thickness_averaged

from .stack_editor import StackEditor
from .plot_canvas import (LayerAbsorptancePlot, ProfilePlot, RTAPlot,
                          relabel_figures)
from .flow_layout import flow_strip
from .plot_controls import CurveVisibilityBar, WavelengthPicker
from .fit_dialog import FitDialog  # noqa: F401  (kept importable from here)
from .fit_page import FitPage
from .export_dialog import ExportDataDialog
from .sweep_tab import SweepTab
from .collection_tab import CollectionTab
from .kk_tab import KKTab
from .nk_extract_tab import NKExtractTab
from .fc_tab import FCTab
from .about_tab import AboutTab
from .checks_tab import ChecksTab
from .help_tab import ChangelogTab, HelpTab, QuickStartTab
from .dataset_choice_dialog import DatasetChoiceDialog
from . import i18n
from .loss_budget_dialog import LossBudgetDialog
from .notation import (InfoDot, RichTabWidget, SymbolLabel,
                       refresh_rich_tab_titles)
from .scroll_guard import harden_focus
from .work import announced
from .theme import (size_to_value, FONT_SIZES, apply_theme, muted, point_size_for, narrow,
                    remeasure, restyle_figures,
                    style_result_table, theme_icon)

def _data_dir() -> Path:
    """Resolves to the bundled data/ folder both when running from source and
    when frozen into a PyInstaller onefile executable (sys._MEIPASS)."""
    if getattr(sys, "frozen", False):
        return Path(sys._MEIPASS) / "data"
    return Path(__file__).resolve().parent.parent.parent / "data"


def _external_dir() -> Path:
    """Folder next to the running exe (or the project root when running from
    source), used for hot-swappable data files that don't require a rebuild."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent.parent


DATA_DIR = _data_dir()
EXTERNAL_DIR = _external_dir()
EXTERNAL_MATERIALS_FILENAME = "nk_data.xlsx"


def _resolve_materials_path() -> Path:
    """Prefers an external nk_data.xlsx next to the exe (drop a new file there
    to update materials without rebuilding); falls back to the bundled default."""
    external = EXTERNAL_DIR / EXTERNAL_MATERIALS_FILENAME
    if external.exists():
        return external
    return DATA_DIR / "nk_optical_constants.xlsx"


class _ElidedLabel(QLabel):
    """A one-line label that gives up width before its neighbors do: it asks
    for little, takes what is free, and ends in an ellipsis when cut."""

    def sizeHint(self):
        hint = super().sizeHint()
        hint.setWidth(min(hint.width(), 140))
        return hint

    def minimumSizeHint(self):
        hint = super().minimumSizeHint()
        hint.setWidth(40)
        return hint

    def paintEvent(self, event):
        from PySide6.QtGui import QPainter
        painter = QPainter(self)
        painter.setPen(self.palette().windowText().color())
        text = self.fontMetrics().elidedText(
            self.text(), Qt.TextElideMode.ElideRight, self.width() - 4)
        painter.drawText(self.rect().adjusted(2, 0, -2, 0),
                         Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, text)


class MainWindow(QMainWindow):
    def __init__(self, screen_scale: float = 0.80, screen_w: int = 1280, screen_h: int = 800,
                 materials_path=None):
        super().__init__()
        self.setWindowTitle(f"{APP_NAME} {__version__}")
        self.screen_scale = screen_scale
        self.screen_w = screen_w
        self.screen_h = screen_h
        # Clamped to the screen, not only to a 900x600 floor. A window whose
        # layout minimum exceeds the display cannot be resized back into view,
        # and the parts that fall off are not recoverable by dragging: this is
        # what a 973 px control strip did on a 1366 px laptop, where the window
        # demanded 1402 px and two thirds of the stack table became unreachable.
        # The floor stays, but the screen wins over it.
        want_w = max(int(screen_w * screen_scale), 900)
        want_h = max(int(screen_h * screen_scale), 600)
        self.resize(min(want_w, screen_w), min(want_h, screen_h))

        # Settings key kept from before the rename on purpose: changing it would
        # orphan every saved preference, theme included.
        self.settings = QSettings(SETTINGS_ORG, SETTINGS_APP)
        # long plain tooltips wrap, and entities in them render (2026-11-25)
        from .notation import install_tooltip_wrapper
        if QApplication.instance() is not None:
            install_tooltip_wrapper(QApplication.instance())
        # every file dialog starts in the folder last used (2026-10-26)
        from . import file_dialogs
        file_dialogs.install()
        self.theme_mode = self.settings.value("theme", "light", type=str)
        self.font_size = self.settings.value("font_size", "normal", type=str)

        # A new session (5.4.15) opens on the workbook the old one had loaded.
        self.materials_path = Path(materials_path) if materials_path else _resolve_materials_path()
        self.db = MaterialDatabase(str(self.materials_path))
        # Where each material's constants came from. Kept beside the database
        # rather than inside it: a workbook without a Sources sheet is normal,
        # and the optics must not care whether provenance is present.
        self.sources = load_sources(str(self.materials_path))
        self.am15_wl, self.am15_irr = load_am15(str(DATA_DIR / "AM15.xls"))
        # The incident light. AM1.5G at one sun is the default and is what every
        # earlier version assumed; the point of making it a choice is that an
        # indoor device sees a lamp at a few hundred lux and a space cell sees
        # AM0, and a photocurrent quoted under the wrong illuminant is not a
        # small error but a different measurement.
        self.spectra = spectra.load(DATA_DIR)
        self.photopic = self.spectra.get(spectra.PHOTOPIC)
        self.spectrum = None
        if "AM1.5G" in self.spectra:
            self.spectrum = self.spectra["AM1.5G"].scaled_to_W_m2(spectra.ONE_SUN_W_M2)

        self.last_result = None
        self.last_stack = None
        self.last_n = None
        self.last_lam = None
        self.last_flux = None
        self.last_Tf = None
        self.last_export_columns = None
        self.last_export_notes = None

        self.tabs = RichTabWidget()
        self.setCentralWidget(self.tabs)
        self._build_toolbar()

        single_stack_tab = QWidget()
        outer = QHBoxLayout(single_stack_tab)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        outer.addWidget(splitter)

        left = QWidget()
        left_layout = QVBoxLayout(left)

        self.editor = StackEditor(self.db.names, self.sources, db=self.db)
        self.editor.computeRequested.connect(self.compute)
        left_layout.addWidget(self.editor)

        # Everything that acts on a computed result, in one place instead of three
        # loose buttons stacked down the panel.
        #
        # It sits beside the stack settings rather than under them. Two full
        # width group boxes, one holding five short numbers and the other three
        # buttons, spent the height of both on the content of one, and the
        # settings left a wide strip empty to their right. The editor offers
        # that strip; the buttons still belong here, next to the slots they
        # open.
        actions_box = QGroupBox("After computing")
        actions_layout = QHBoxLayout(actions_box)
        self.fit_btn = QPushButton("Fit R / T")
        self.fit_btn.setToolTip("Fit layer thicknesses to measured R and T, on "
                                "the Fit R / T tab beside this one")
        self.fit_btn.clicked.connect(self.open_fit_dialog)
        # The loss budget lives on the Solar operation sub-tab now, directly
        # under the photocurrent tables it itemizes, rather than beside the
        # controls that define the stack.
        self.loss_btn = QPushButton("Loss budget...")
        self.loss_btn.setToolTip("Optical loss budget: the photocurrent waterfall, "
                                 "itemized per layer")
        self.loss_btn.clicked.connect(self.open_loss_budget)
        # Beside the loss budget on Solar operation since 5.4.7: both price a
        # decision in mA/cm² of the currents shown above them, one per layer and
        # this one per dataset.
        self.dataset_btn = QPushButton("Impact of dataset choice...")
        self.dataset_btn.setToolTip(
            "What the choice of optical constants for the selected layer is "
            "worth, in mA/cm² of absorber photocurrent, across every dataset "
            "in the library for that material")
        self.dataset_btn.clicked.connect(self.open_dataset_choice)
        self.export_btn = QPushButton("Export spectra...")
        self.export_btn.setToolTip(
            "Write the computed spectra to a text file, against wavelength or "
            "photon energy, on a step you choose")
        self.export_btn.clicked.connect(self.open_export_dialog)
        # Across the row rather than down a column, each stripped of its spare
        # padding since 4.77 and never of its label since 4.80. Sharing the row
        # equally made three buttons as wide as the panel; the stretch at the
        # end takes the space they no longer need.
        for button in (self.fit_btn, self.export_btn):
            actions_layout.addWidget(narrow(button))
        actions_layout.addStretch(1)
        self.editor.add_panel_row(actions_box)

        # --- results ---------------------------------------------------------
        #
        # A quantity per column with its value under it, rather than a quantity
        # per row with its value beside it. Six results down two tables was
        # eight table rows and about 360 px of panel, most of it the left-hand
        # column repeating the word the header had already said; across, the
        # same six are two rows each and the panel stops needing to be scrolled
        # to reach the status line.
        #
        # The unit moves to the row label, which is what a row header is for.
        # Spelling it into four column headers would have made each of them
        # wider than the number underneath.
        # "Results" said nothing: everything on this tab is a result. What is
        # actually in this box is what the cell would do under illumination, and
        # every number in it is a photocurrent or a flux-weighted average, which
        # is a different kind of quantity from the R, T and A above.
        results_box = QGroupBox("Solar cell operation")
        results_layout = QVBoxLayout(results_box)

        # The light comes first, because every number below is computed against
        # it. It used to live in the application toolbar beside the project and
        # theme controls, which is where session-wide settings belong, and this
        # one is not one: change the spectrum or the intensity and every current
        # in the two tables below changes with it. A control that governs a
        # panel belongs in that panel, immediately above what it governs.
        results_layout.addLayout(self._build_light_row())

        self.jsc_table = QTableWidget(1, 5)
        self.jsc_table.setHorizontalHeaderLabels(
            ["Jsc,max total", "Jsc,max absorber", "Parasitic", "Front layer",
             "Jsc,EQE"])
        for column, tip in enumerate([
                "The optical ceiling on photocurrent: every layer's "
                "absorptance summed. No transport in it.",
                "The optical ceiling from the layer marked active, which is "
                "what a perfectly collecting device would deliver",
                "Absorbed anywhere but the active layer, so lost to "
                "photocurrent whatever the transport does",
                "Absorbed in the first layer of the stack",
                # 5.4.7
                "Requires fC(x) from the collection model. A valid fC(x) to "
                "calculate this current is only assumed when Calculate fC(x) has "
                "been clicked in the Collection Model tab.<br><br>"
                "EQE(λ) is the absorber's generation profile, normalized to the "
                "incident photon flux, integrated against fC(x) across the "
                "absorber, and this current is that EQE integrated against the "
                "spectrum above. If the stack has been reversed since, fC(x) is "
                "reversed with it. A dash means there is no fC(x) yet."]):
            self.jsc_table.horizontalHeaderItem(column).setToolTip(tip)
            self.jsc_table.setItem(0, column, self._result_item("-"))
        self.jsc_table.setVerticalHeaderLabels(["mA/cm²"])
        results_layout.addWidget(self.jsc_table)

        self.optics_table = QTableWidget(1, 2)
        self.optics_table.setHorizontalHeaderLabels(
            ["T front stack", "Tf into absorber"])
        # The two differ only in what they are a fraction OF, which is the whole
        # distinction and the reason both used to be called "into absorber".
        self.optics_table.horizontalHeaderItem(0).setToolTip(
            "Transmittance of everything in front of the absorber, with the "
            "absorber treated as semi-infinite. A fraction of the light "
            "arriving at the cell, so the front reflection is counted as a loss "
            "inside it.")
        self.optics_table.horizontalHeaderItem(1).setToolTip(
            "Tf = T / (1 - R): the same light, as a fraction of what got past "
            "the front surface rather than of what arrived. This is the one the "
            "collection analysis uses, because an EQE measurement cannot see "
            "the photons that were reflected away.")
        for column in range(2):
            self.optics_table.setItem(0, column, self._result_item("-"))
        self.optics_table.setVerticalHeaderLabels(["AM1.5 avg"])
        results_layout.addWidget(self.optics_table)
        # The loss budget itemizes exactly these currents, so it opens from
        # under them.
        loss_row = QHBoxLayout()
        loss_row.addWidget(self.loss_btn)
        loss_row.addWidget(self.dataset_btn)
        loss_row.addStretch(1)
        results_layout.addLayout(loss_row)
        # results_box is not added to the editor panel: it is the top half of
        # the Solar operation sub-tab, built below.
        self.results_box = results_box

        # The "Thickness spread" row under the table, a label and an info
        # button, is gone (5.4.3). Everything about a spread is set in the
        # stack table beside the layer it belongs to, and a heading whose only
        # content was an explanation was asked to go.

        self.status_label = SymbolLabel("Set up a stack and click Compute.")
        # without wrapping, a long status line widens the panel's size hint and
        # gives it a horizontal scrollbar the moment a stack is computed
        self.status_label.setWordWrap(True)

        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setWidget(left)
        self.left_scroll = left_scroll

        # The status line sits under the scroll area rather than inside it. On
        # a 1366x768 laptop the panel is eighteen pixels taller than its
        # viewport, and the eighteen pixels that went below the fold were the
        # line saying whether the calculation had succeeded. A status line is
        # about the panel, not part of it, so it stays where it can be read.
        left_outer = QWidget()
        left_column = QVBoxLayout(left_outer)
        left_column.setContentsMargins(0, 0, 0, 0)
        left_column.setSpacing(4)
        left_column.addWidget(left_scroll, 1)
        left_column.addWidget(self.status_label)
        splitter.addWidget(left_outer)

        right = QWidget()
        right_layout = QVBoxLayout(right)
        self.rta_plot = RTAPlot()
        self.parasitic_plot = LayerAbsorptancePlot()
        self.profile_plot = ProfilePlot()
        # Each figure gets a strip of controls directly under it rather than a
        # dialog: deciding what a plot shows is part of reading it, and a plot
        # you have to open a window to change is one you stop changing. Under
        # it, not under the next one down, which is why the energy check is now
        # a canvas of its own.
        self.rta_curves = CurveVisibilityBar(self.rta_plot, self.rta_plot.ax_main)
        self.profile_wl = WavelengthPicker()
        self.profile_wl.changed.connect(self._redraw_profile)
        # The loss budget gets its own visibility bar. A stack of eight layers
        # puts eight curves on it and the interesting comparison is usually two
        # of them against the absorber, which is a tick rather than a rebuild.
        self.parasitic_curves = CurveVisibilityBar(self.parasitic_plot,
                                                   self.parasitic_plot.ax)
        # No floor under any of the three, deliberately. The energy check it
        # replaces carried a 160 px minimum, which on a short window was not a
        # floor under one panel but a fixed slice taken out of the other two: at
        # 1366x768 the R/T/A figure came out 71 px tall and the generation
        # profile 53. Left to the stretch factors the three share what there is,
        # 122/91/91 on that screen, and the window's own minimum height falls
        # from 548 px to 452, which matters on exactly the machines where the
        # panel was reported as unusable. The legend sits inside the axes, so
        # there is nothing here that a narrow panel can collapse.
        right_layout.addWidget(self.rta_plot, stretch=4)
        right_layout.addWidget(self.rta_curves)
        right_layout.addWidget(self.parasitic_plot, stretch=3)
        right_layout.addWidget(self.parasitic_curves)
        right_layout.addWidget(self.profile_plot, stretch=3)
        right_layout.addWidget(self.profile_wl)
        # The plot column scrolls, like the stack column beside it. Until now it
        # did not, and that was the difference between a cramped window and an
        # unusable one: the three control strips under the figures are flow
        # layouts, so as the window narrows they wrap onto more lines and the
        # column needs more height, not less. On a 1920x1080 screen at 150%
        # Windows scaling the loss-budget strip takes three lines instead of
        # two, the column overflows, and the wavelength picker at the bottom
        # goes off the end with no way to bring it back.
        #
        # A floor under each figure is what makes the scrolling do anything: with
        # no floor the figures collapse toward nothing and the column always
        # "fits", which is how the strips came to be pushed off instead. 130 px
        # is about the least a labeled axis can be read at. Above that the
        # stretch factors still share the space, so on a tall window this
        # changes nothing and no scrollbar appears.
        for plot in (self.rta_plot, self.parasitic_plot, self.profile_plot):
            plot.setMinimumHeight(130)
        right_scroll = QScrollArea()
        right_scroll.setWidgetResizable(True)
        right_scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        right_scroll.setWidget(right)
        self.right_scroll = right_scroll
        splitter.addWidget(right_scroll)
        # The left panel keeps the width it needs and the plots absorb any resize,
        # rather than both sides scaling and squeezing the stack table.
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setChildrenCollapsible(False)
        self.splitter = splitter
        self._splitter_placed = False
        self.last_spread = None
        # What the left panel should be given, in pixels. None means "whatever it
        # asks for"; a number means the user dragged the handle there and that
        # choice outranks the computed width until they drag again.
        self._splitter_user_width = None
        self._placing_splitter = False
        splitter.splitterMoved.connect(self._on_splitter_moved)
        self._place_splitter()

        # Stack and its thickness sweep are the same subject seen two ways, so they
        # share one top-level tab and split below it.
        _sweep_wl, _sweep_irr = (
            (self.spectrum.wavelength_nm, self.spectrum.irradiance_mW_cm2_nm)
            if self.spectrum is not None else (self.am15_wl, self.am15_irr))
        self.sweep_tab = SweepTab(self.editor.get_stack, self.db, _sweep_wl, _sweep_irr)

        # Solar operation: what the stack defined next door does under light.
        # The photocurrents and the front-stack transmittances first, then the
        # loss budget that itemizes them, then the same currents as a function
        # of thickness. One question asked at three levels of detail, so one
        # tab rather than a results box wedged beside the stack table and a
        # separate sweep tab that had to be told which stack to use.
        operation_tab = QWidget()
        operation_outer = QVBoxLayout(operation_tab)
        operation_outer.setContentsMargins(0, 0, 0, 0)
        operation_scroll = QScrollArea()
        operation_scroll.setWidgetResizable(True)
        operation_scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        operation_outer.addWidget(operation_scroll)
        operation_body = QWidget()
        operation_scroll.setWidget(operation_body)
        operation_layout = QVBoxLayout(operation_body)
        operation_layout.addWidget(self.results_box)
        sweep_box = QGroupBox("Thickness sweep")
        sweep_box_layout = QVBoxLayout(sweep_box)
        sweep_box_layout.setContentsMargins(6, 6, 6, 6)
        sweep_box_layout.addWidget(self.sweep_tab)
        operation_layout.addWidget(sweep_box, stretch=1)

        # From 5.4.3 the stack and the fit to its measured R and T are the two
        # sub-tabs of Optical stack, and Solar operation, which is what the
        # stack does under light rather than how it is defined, is a tab of its
        # own beside it.
        self.stack_tabs = QTabWidget()
        self.stack_tabs.setObjectName("subtabs")
        self.stack_tabs.addTab(single_stack_tab, "Stack definition")
        self.fit_page = FitPage(self)
        self.stack_tabs.addTab(self.fit_page, "Fit R / T")
        self.operation_tab = operation_tab
        self.stack_tabs.currentChanged.connect(self._on_subtab_changed)
        self.tabs.addTab(self.stack_tabs, "Optical stack")
        self.tabs.addTab(operation_tab, "Solar operation")

        self.collection_tab = CollectionTab(self.editor.get_stack, self.editor.is_front_glass, self.db,
                                           on_absorber_material_changed=self.apply_absorber_material)
        self.tabs.addTab(self.collection_tab, "IQE analysis")

        self.fc_tab = FCTab(self.editor.get_stack, self.editor.is_front_glass,
                            self.db, self.collection_tab)
        # Calculate fC(x) is what makes Jsc,EQE valid; it runs first, being
        # connected first, and the cell follows it
        self.fc_tab.calc_btn.clicked.connect(self._refresh_jsc_eqe)
        self._fc_index = self.tabs.addTab(self.fc_tab, "Collection Model fC(x)")
        # Unicode has no subscript C, and QTabBar draws plain text, so this title
        # is painted as rich text by the tab bar itself.
        self._set_fc_tab_title()

        # Both of these produce optical constants rather than consuming them, so
        # they sit together: one transforms a constant you already have, the
        # other fits both of them to a measurement of the actual film.
        self.kk_tab = KKTab(self.db, on_materials_changed=self.refresh_materials,
                            sources=self.sources)
        self.nk_extract_tab = NKExtractTab(self.db, sources=self.sources,
                                           on_materials_changed=self.refresh_materials)
        self.nk_tabs = QTabWidget()
        self.nk_tabs.setObjectName("subtabs")
        self.nk_tabs.addTab(self.nk_extract_tab, "From measured R and T")
        self.nk_tabs.addTab(self.kk_tab, "Kramers-Kronig")
        # From 5.4.7 a window opened from the toolbar's "n,k tools" menu
        # rather than a tab. Obtaining optical constants is a step taken before
        # an analysis, not part of it, and it feeds the library the whole
        # session reads; it sat among the analysis tabs as if it were one.
        # One window for both, kept alive, so a fit in progress and its plots
        # are still there when it is opened again.
        self.nk_window = QDialog(self)
        self.nk_window.setWindowTitle(i18n.tr("n,k tools"))
        self.nk_window.setWindowFlags(Qt.WindowType.Window)
        self.nk_window.setModal(False)
        nk_layout = QVBoxLayout(self.nk_window)
        nk_layout.setContentsMargins(6, 6, 6, 6)
        nk_layout.addWidget(self.nk_tabs)
        self.nk_window.resize(1280, 860)

        self.checks_tab = ChecksTab(self.gather_checks)
        self.tabs.addTab(self.checks_tab, "Consistency")

        # Reference material, none of which is part of an analysis, gathered
        # behind one tab instead of three competing with the working tabs.
        self.quickstart_tab = QuickStartTab(db=self.db)
        self.help_tab = HelpTab(db=self.db)
        self.changelog_tab = ChangelogTab()
        self.about_tab = AboutTab(self.about_context)
        self.help_tabs = QTabWidget()
        self.help_tabs.setObjectName("subtabs")
        # first, and before the manual: a reader who opens Help wants the short
        # answer, and the manual is four hundred times longer than it
        self.help_tabs.addTab(self.quickstart_tab, "Quick start")
        self.help_tabs.addTab(self.help_tab, "Documentation")
        self.help_tabs.addTab(self.changelog_tab, "Changelog")
        self.help_tabs.addTab(self.about_tab, "About")
        self.tabs.addTab(self.help_tabs, "Help")

        self.tabs.currentChanged.connect(self._on_tab_changed)

        # Belt and braces alongside the application-wide scroll guard: these
        # widgets must not be focusable by the wheel alone.
        for table in (self.jsc_table, self.optics_table):
            style_result_table(table)
            # style_result_table hides the row numbers, which is right for a
            # table of many rows and wrong for one of a single row whose header
            # is the unit its values are in. Put back, and the columns share the
            # width rather than each shrinking to its own text, so the two
            # tables line up down the panel.
            header = table.verticalHeader()
            header.setVisible(True)
            # The table takes the panel's width; it does not set it. Stretch
            # sections still report the sum of their headers as a size hint, and
            # "T front stack" beside "Tf into absorber" is wider than the
            # layer table, so without this the results would decide how much of
            # the window the plots get. Ignored means the hint is disregarded
            # and the widget fills what it is given, down to its much smaller
            # minimum, where the headers elide instead.
            # A one-row table has no use for a scrollbar, and in 5.3.0 it
            # showed what one costs: the tables were capped narrower than their
            # columns, a horizontal bar appeared, and in a table exactly one row
            # tall it covered the row. The values were drawn and hidden.
            table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            table.setProperty("ownColumns", True)
            # Exactly one row: without this a QTableWidget asks for a couple of
            # hundred pixels of empty grid under it.
            #
            # Measured from rowHeight, which is what the view will actually
            # draw. The first version of this used the vertical header's
            # default section size and cut the values in half: the row is 39 px
            # and the default is 30, so the numbers were there, drawn, and
            # clipped by the widget's own height. sizeHintForRow is no better,
            # since it reports the delegate's 18 px and ignores the row the
            # header has already sized.
            # Marked so theme.remeasure can redo this arithmetic when the text
            # size changes: the row grows with the font and the fixed height
            # does not, which drew the values and then cut them in half.
            table.setProperty("fixedToRows", True)
        self._size_result_panel()
        muted(self.materials_label)
        harden_focus(self)

        # 5.4.15: five steps of undo and redo for the fields of this window.
        from .undo import FieldHistory
        self.history = FieldHistory(self)
        self.history.changed.connect(self._update_undo_actions)
        self._update_undo_actions()
        # the stack as the window opened, so opening the example can tell an
        # untouched session from one with work in it (2026-11-01)
        import copy as _copy
        self._pristine_stack = _copy.deepcopy(self.editor.get_stack())
        # the full tooltip (name, count, date, path) from the start, not only
        # after the first workbook change
        self._refresh_materials_label()
        self._basic = False
        self.set_basic_mode(self._stored_mode() == "basic", ask=False, remember=False)

    def _glyph_icon(self, glyph: str):
        """The curved arrow every editor uses for undo ("↶") or redo ("↷"), in
        the window's text color; Qt's standard icon set does not have them.

        Drawn as a path since 5.4.16. It used to be the character itself, and
        the interface font has no glyph for either, so the buttons were blank
        once they lost their caption to save toolbar width."""
        from PySide6.QtCore import QPointF, QRectF
        from PySide6.QtGui import QIcon, QPainter, QPainterPath, QPen, QPixmap, QPolygonF

        pm = QPixmap(64, 64)
        pm.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pm)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        if glyph == "↷":                       # redo is undo mirrored
            painter.translate(64, 0)
            painter.scale(-1, 1)
        colour = self.palette().windowText().color()
        rect = QRectF(16, 14, 34, 34)
        arc = QPainterPath()
        arc.arcMoveTo(rect, -40)
        arc.arcTo(rect, -40, 220)              # under the right, over the top, to the left
        painter.setPen(QPen(colour, 6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        painter.drawPath(arc)
        tip = arc.currentPosition()
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(colour)
        painter.drawPolygon(QPolygonF([QPointF(tip.x() - 11, tip.y() - 4),
                                       QPointF(tip.x() + 11, tip.y() - 4),
                                       QPointF(tip.x(), tip.y() + 12)]))
        painter.end()
        return QIcon(pm)

    def _apply_toolbar_icons(self):
        """Icons on the toolbar actions, in the theme's text color. The four
        session actions show the icon alone, with the name and shortcut in the
        tooltip, as undo and redo already do; the others keep their word beside
        it. Without an icon font nothing changes."""
        from PySide6.QtCore import QSize
        from PySide6.QtWidgets import QToolButton
        from .theme import glyph_icon

        bar = self.toolbar
        bar.setIconSize(QSize(18, 18))
        alone = (("new", self.act_new), ("open", self.act_open),
                 ("recent", self.act_recent), ("save", self.act_save))
        beside = (("publication", self.act_publication), ("example", self.act_example),
                  ("materials", self.act_materials), ("sources", self.act_sources),
                  ("nk", self.act_nk))
        for name, act in alone + beside:
            icon = glyph_icon(name)
            if icon is None:
                continue
            act.setIcon(icon)
            button = bar.widgetForAction(act)
            if not isinstance(button, QToolButton):
                continue
            if (name, act) in alone:
                button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
                if not act.toolTip() or act.toolTip() == act.text():
                    act.setToolTip(act.text())
            else:
                button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)

    def _update_undo_actions(self):
        history = getattr(self, "history", None)
        self.act_undo.setEnabled(bool(history and history.can_undo()))
        self.act_redo.setEnabled(bool(history and history.can_redo()))

    def _clear_history(self):
        if getattr(self, "history", None) is not None:
            self.history.clear()

    def new_session(self):
        """Start again: a fresh window in place of this one, on the same workbook.

        Rebuilt rather than reset field by field, so nothing is left over that a
        list of fields to clear forgot: results, plots, the n,k tools."""
        box = QMessageBox(self)
        box.setWindowTitle(i18n.tr("New session"))
        box.setText(i18n.tr("Start a new session? Everything entered in this one will be "
                            "cleared: the stack, the loaded measurements, the results and any "
                            "material added during it."))
        box.setInformativeText(i18n.tr("Save the current session first?"))
        box.setStandardButtons(QMessageBox.StandardButton.Save
                               | QMessageBox.StandardButton.Discard
                               | QMessageBox.StandardButton.Cancel)
        box.setDefaultButton(QMessageBox.StandardButton.Save)
        choice = box.exec()
        if choice == QMessageBox.StandardButton.Cancel:
            return None
        if choice == QMessageBox.StandardButton.Save and not self.save_project():
            return None
        fresh = MainWindow(self.screen_scale, self.screen_w, self.screen_h,
                           materials_path=self.materials_path)
        # held by the application: the old window was the only reference
        app = QApplication.instance()
        app._optiqe_windows = [fresh]
        if self.isMaximized():
            fresh.showMaximized()
        else:
            fresh.setGeometry(self.geometry())
            fresh.show()
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        self.close()
        return fresh

    def _build_toolbar(self):
        """
        Application-level actions, out of the working panel.

        Opening a project, swapping the materials workbook and switching theme are
        not steps in an analysis: they apply to the whole session and they were
        taking three rows at the top of the Stack definition panel, above the thing the
        tab is actually for. A toolbar is where an application puts them, and it
        gives back the vertical space the stack table wanted.
        """
        from PySide6.QtGui import QAction, QKeySequence

        bar = QToolBar("Main")
        # Named, so the stylesheet can tell the window's toolbar from the six
        # navigation toolbars under the figures.
        bar.setObjectName("mainToolbar")
        bar.setMovable(False)
        bar.setFloatable(False)
        self.addToolBar(bar)
        self.toolbar = bar

        # Shortcuts on the standard keys. An application that has none teaches
        # its user to reach for the mouse to save, and the keys people already
        # try are Ctrl+O and Ctrl+S. Set from QKeySequence rather than spelled
        # out, so the same code gives Cmd on a Mac. The tooltip says the key,
        # because a shortcut nobody can discover is a shortcut nobody uses.
        # 5.4.15: "New" clears everything to start again, after offering to
        # save; a project is a saved session, and the buttons now say so.
        self.act_new = QAction("New", self)
        self.act_new.setShortcut(QKeySequence.StandardKey.New)
        self.act_new.setToolTip(
            "Clear every input and start a fresh session. You are asked to save the "
            "current one first.  (" + self.act_new.shortcut().toString() + ")")
        self.act_new.triggered.connect(self.new_session)
        bar.addAction(self.act_new)
        self.act_open = QAction("Open session", self)
        self.act_open.setShortcut(QKeySequence.StandardKey.Open)
        self.act_open.setToolTip(
            "Reopen a stack, its runtime materials and every tab setting  ("
            + self.act_open.shortcut().toString() + ")")
        self.act_open.triggered.connect(self.open_project)
        self.act_save = QAction("Save session", self)
        self.act_save.setShortcut(QKeySequence.StandardKey.Save)
        self.act_save.setToolTip(
            "Saves the stack, the materials added at runtime with their n,k data, and "
            "the IQE and collection-model settings, so a result can be reopened exactly.  ("
            + self.act_save.shortcut().toString() + ")")
        self.act_save.triggered.connect(self.save_project)
        bar.addAction(self.act_open)
        # Open recent (2026-10-26): the last projects opened or saved, newest first.
        from PySide6.QtWidgets import QMenu as _QMenu, QToolButton as _QToolButton
        self.act_recent = QAction("Open recent", self)
        self.act_recent.setToolTip("Reopen one of the last sessions opened or saved")
        self.recent_menu = _QMenu(self)
        self.recent_menu.aboutToShow.connect(self._fill_recent_menu)
        self.act_recent.setMenu(self.recent_menu)
        bar.addAction(self.act_recent)
        recent_button = bar.widgetForAction(self.act_recent)
        if isinstance(recent_button, _QToolButton):
            recent_button.setPopupMode(_QToolButton.ToolButtonPopupMode.InstantPopup)
        bar.addAction(self.act_save)
        bar.addSeparator()

        # Undo and redo, five steps of the simple edits: numbers, choices,
        # ticks. Loading and saving are not steps (see gui/undo.py).
        self.act_undo = QAction(self._glyph_icon("↶"), "Undo", self)
        self.act_undo.setShortcut(QKeySequence.StandardKey.Undo)
        self.act_undo.setToolTip("Undo the last change to a field, and show it  ("
                                 + self.act_undo.shortcut().toString() + ")")
        self.act_undo.triggered.connect(lambda: self.history.undo())
        self.act_redo = QAction(self._glyph_icon("↷"), "Redo", self)
        self.act_redo.setShortcut(QKeySequence.StandardKey.Redo)
        self.act_redo.setToolTip("Redo the change just undone, and show it  ("
                                 + self.act_redo.shortcut().toString() + ")")
        self.act_redo.triggered.connect(lambda: self.history.redo())
        bar.addAction(self.act_undo)
        bar.addAction(self.act_redo)
        # the arrows say it, and the tooltip names it with its shortcut (5.4.16)
        from PySide6.QtWidgets import QToolButton as _QTB
        for act in (self.act_undo, self.act_redo):
            button = bar.widgetForAction(act)
            if isinstance(button, _QTB):
                button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)

        # 5.4.7: everything a paper has to state about this analysis, written
        # as a Word document with each source's DOI, instead of copied by hand
        # from six tabs.
        self.act_publication = QAction("Publication...", self)
        self.act_publication.setToolTip(
            "Write a Word document with everything needed to report this work: "
            "the model, the stack and each thickness, where every n and k came "
            "from with its DOI, the fit windows, the collection model and its "
            "parameters with their errors, the results and the figures. You tick "
            "which parts you used. The references can also be written for a "
            "citation manager.")
        self.act_publication.triggered.connect(self.open_publication)
        bar.addAction(self.act_publication)

        # A first-run path that does not require the user to have data yet. The
        # example is generated rather than measured, so its collection
        # efficiency is known exactly and the analysis can be checked against
        # the number it was built from.
        self.act_example = QAction("Open example", self)
        self.act_example.setToolTip(
            "Load a worked example: a synthetic perovskite cell whose "
            "collection efficiency is known, so you can see what the analysis "
            "does and check that it recovers the right answer.")
        self.act_example.triggered.connect(self.open_example)
        bar.addAction(self.act_example)
        bar.addSeparator()

        self.act_materials = QAction("Materials...", self)
        self.act_materials.triggered.connect(self.load_materials_file)
        bar.addAction(self.act_materials)

        self.act_sources = QAction("Sources...", self)
        self.act_sources.setToolTip(
            "Where each material's optical constants came from, and how to cite "
            "them. A published result is built on other people's measurements "
            "and owes them a reference.")
        self.act_sources.triggered.connect(self.show_sources)
        bar.addAction(self.act_sources)

        # The two ways of obtaining optical constants, a menu beside Sources
        # since 5.4.7 instead of a tab among the analyses.
        from PySide6.QtWidgets import QMenu, QToolButton
        self.act_nk = QAction("n,k tools", self)
        self.act_nk.setToolTip(
            "Calculate n and k from measured R and T spectra, or n from "
            "absorption coefficient or k alone. Add result to database.")
        self.nk_menu = QMenu(self)
        self.act_nk_rt = self.nk_menu.addAction("From measured R and T")
        self.act_nk_rt.triggered.connect(lambda: self.open_nk_window("rt"))
        self.act_nk_kk = self.nk_menu.addAction("Kramers-Kronig")
        self.act_nk_kk.triggered.connect(lambda: self.open_nk_window("kk"))
        # Kurt, 2026-11-01: tabulated n and k from a file, plotted, then added
        self.act_nk_raw = self.nk_menu.addAction("Import raw data")
        # a lambda, not the method: triggered passes checked=False, which landed in
        # paths and made the action return before its file dialog (2026-11-11)
        self.act_nk_raw.triggered.connect(lambda: self.import_raw_nk())
        self.act_nk.setMenu(self.nk_menu)
        bar.addAction(self.act_nk)
        nk_button = bar.widgetForAction(self.act_nk)
        if isinstance(nk_button, QToolButton):
            nk_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)

        # 2026-11-12: the label takes the free width and shortens itself with
        # an ellipsis when there is none. At its full 407 px it made the toolbar
        # 1683 px wide, and on a 1366 or 1600 px display the text-size and
        # language boxes dropped into the overflow arrow, where a reader who
        # needs another language does not look. The whole text is the tooltip.
        self.materials_label = _ElidedLabel(self._materials_source_text())
        self.materials_label.setToolTip(str(self.materials_path))
        self.materials_label.setSizePolicy(QSizePolicy.Policy.Expanding,
                                           QSizePolicy.Policy.Preferred)
        bar.addWidget(self.materials_label)
        self._apply_toolbar_icons()

        # Basic or Advanced (Herman, 2026-11-25). Two buttons that read as one
        # switch, so the mode in force is always on screen and the other one is
        # a click away. See set_basic_mode for what Basic hides and why.
        from PySide6.QtWidgets import QButtonGroup, QToolButton as _ModeButton
        mode_box = QWidget()
        mode_row = QHBoxLayout(mode_box)
        mode_row.setContentsMargins(4, 0, 8, 0)
        mode_row.setSpacing(0)
        self.basic_btn = _ModeButton()
        self.basic_btn.setText("Basic")
        self.basic_btn.setToolTip(
            "Basic mode: the tabs and controls a first analysis needs, with the "
            "documented defaults for everything else. Optical stack, Solar "
            "operation, IQE analysis and Help.")
        self.advanced_btn = _ModeButton()
        self.advanced_btn.setText("Advanced")
        self.advanced_btn.setToolTip(
            "Advanced mode: every tab and control, including the collection "
            "models, the consistency checks, the thickness fit to R and T, the "
            "n,k tools, roughness, measurement errors and hand-set fit windows.")
        self.mode_group = QButtonGroup(self)
        self.mode_group.setExclusive(True)
        for i, button in enumerate((self.basic_btn, self.advanced_btn)):
            button.setCheckable(True)
            button.setProperty("modeSwitch", "left" if i == 0 else "right")
            self.mode_group.addButton(button, i)
            mode_row.addWidget(button)
        self.mode_group.idClicked.connect(
            lambda i: self.set_basic_mode(i == 0, ask=True))
        bar.addWidget(mode_box)

        # The incident light used to sit here. It moved into the Solar cell
        # operation box on the Stack definition tab, directly above the currents it
        # decides. A toolbar is for what applies to the session, the project,
        # the materials workbook and the theme; the spectrum applies to a
        # calculation, and reading a Jsc with the light that produced it three
        # rows away in a different part of the window was the wrong grouping.

        # No caption on the theme and language boxes (5.4.16): their icons and
        # entries say what they are, and the toolbar needs the width.
        self.theme_combo = QComboBox()
        for text, key in (("Light", "light"), ("Dark", "dark"),
                          ("Colorblind", "cb")):
            self.theme_combo.addItem(theme_icon(key), text, key)
        self.theme_combo.setToolTip(
            "All three themes use the same colorblind safe five colors. What "
            "the Colorblind theme adds is a second channel: every curve carries "
            "its own dash pattern and marker, so two series are told apart by "
            "shape as well as by hue, which also survives a black and white "
            "printout. The neutrals are stronger in it too.")
        position = self.theme_combo.findData(self.theme_mode)
        if position >= 0:
            self.theme_combo.setCurrentIndex(position)
        self.theme_combo.currentIndexChanged.connect(self._on_theme_changed)
        bar.addWidget(self.theme_combo)

        # Beside the theme, because all three are a preference about how the
        # window looks rather than anything to do with a calculation.
        bar.addWidget(QLabel("Text"))
        self.font_combo = QComboBox()
        for key, text, _size in FONT_SIZES:
            self.font_combo.addItem(text, key)
        self.font_combo.setToolTip(
            "The size of the interface text, and of the labels on every figure "
            "with it. Normal is the size the window was laid out at. Large is "
            "for a projector or a large screen, and widens the tables and boxes "
            "to match rather than clipping them.")
        position = self.font_combo.findData(self.font_size)
        if position >= 0:
            self.font_combo.setCurrentIndex(position)
        self.font_combo.currentIndexChanged.connect(self._on_font_size_changed)
        bar.addWidget(self.font_combo)

        # Each entry is written in the language it offers, which is the
        # point of it, so it is never translated.
        self.language_combo = i18n.skip(QComboBox())
        for code in i18n.available():
            self.language_combo.addItem(i18n.flag_icon(code),
                                        i18n.LANGUAGE_NAMES[code], code)
        self.language_combo.setToolTip(
            "The interface and the manual. A phrase with no translation yet is "
            "shown in English rather than left blank, so a partly translated "
            "build is still usable.")
        position = self.language_combo.findData(i18n.current())
        if position >= 0:
            self.language_combo.setCurrentIndex(position)
        self.language_combo.currentIndexChanged.connect(self._on_language_changed)
        bar.addWidget(self.language_combo)

        self._install_shortcuts()

    # -- Basic and Advanced modes (2026-11-25) -------------------------------
    #
    # Herman: "the current version is the advanced version. Make a basic
    # version with less tabs and features ... mostly for new and
    # inexperienced users." The choice of what goes is in the manual under
    # "Basic and Advanced modes"; in short, Basic keeps the path from a stack
    # to its photocurrent and from an EQE to fC(0), and hides what diagnoses,
    # refines or extends that path:
    #
    #   tabs     Collection Model fC(x), Consistency, the Fit R / T sub-tab and
    #            the Changelog
    #   toolbar  Publication, Materials (another workbook), the n,k tools
    #   panels   Impact of dataset choice, Fit R / T beside Export, the
    #            Jsc,EQE column (it needs the collection model), and inside the
    #            stack and IQE tabs what set_basic there lists
    #
    # Nothing is reset by hiding it. A hidden setting that is not at its
    # default would change a result the user cannot see the cause of, so
    # switching to Basic offers to reset such settings, and opening a session
    # that uses them switches to Advanced and says why.

    MODE_KEY = "ui_mode"

    def _stored_mode(self) -> str:
        """The saved mode, else Basic for a new user and Advanced for anyone
        who has used the program before (any saved preference) or a test run,
        so an existing workflow does not change under its user."""
        import os

        saved = self.settings.value(self.MODE_KEY, "", type=str)
        if saved in ("basic", "advanced"):
            return saved
        if os.environ.get("OPTIQE_SETTINGS_SCOPE"):
            return "advanced"
        return "advanced" if self.settings.allKeys() else "basic"

    def is_basic_mode(self) -> bool:
        return bool(getattr(self, "_basic", False))

    def advanced_in_use(self) -> list:
        """Every setting Basic mode hides that is not at its default, in words."""
        return self.editor.advanced_in_use() + self.collection_tab.advanced_in_use()

    def set_basic_mode(self, basic: bool, ask: bool = True, remember: bool = True) -> bool:
        """Switch between Basic and Advanced. Returns the mode now in force.

        With `ask`, a switch to Basic while hidden settings differ from their
        defaults asks whether to reset them, keep them, or stay in Advanced.
        """
        basic = bool(basic)
        if basic and ask and not self.is_basic_mode():
            issues = self.advanced_in_use()
            if issues:
                box = QMessageBox(self)
                box.setWindowTitle(i18n.tr("Basic mode"))
                box.setText(i18n.tr(
                    "These settings are hidden in Basic mode but would still apply:")
                    + "\n\n" + "\n".join("  - " + item for item in issues))
                box.setInformativeText(i18n.tr(
                    "Reset them to their defaults, keep them, or stay in Advanced mode?"))
                reset = box.addButton(i18n.tr("Reset and switch"),
                                      QMessageBox.ButtonRole.AcceptRole)
                keep = box.addButton(i18n.tr("Keep and switch"),
                                     QMessageBox.ButtonRole.DestructiveRole)
                box.addButton(QMessageBox.StandardButton.Cancel)
                box.setDefaultButton(reset)
                box.exec()
                if box.clickedButton() is reset:
                    self.editor.reset_advanced()
                    self.collection_tab.reset_advanced()
                elif box.clickedButton() is not keep:
                    basic = False
        self._basic = basic

        for tabs, page in ((self.tabs, self.fc_tab), (self.tabs, self.checks_tab),
                           (self.stack_tabs, self.fit_page),
                           (self.help_tabs, self.changelog_tab)):
            index = tabs.indexOf(page)
            if index >= 0:
                tabs.setTabVisible(index, not basic)
                if basic and tabs.currentIndex() == index:
                    tabs.setCurrentIndex(0)
        for action in (self.act_publication, self.act_materials, self.act_nk):
            action.setVisible(not basic)
        for widget in (self.fit_btn, self.dataset_btn):
            widget.setVisible(not basic)
        self.jsc_table.setColumnHidden(4, basic)
        self.editor.set_basic(basic)
        self.collection_tab.set_basic(basic)
        if basic and getattr(self, "nk_window", None) is not None:
            self.nk_window.hide()

        for button, on in ((self.basic_btn, basic), (self.advanced_btn, not basic)):
            button.blockSignals(True)
            button.setChecked(on)
            button.blockSignals(False)
        if remember:
            self.settings.setValue(self.MODE_KEY, "basic" if basic else "advanced")
            self.settings.sync()
            self.status_label.setText(
                i18n.tr("Basic mode: the tabs and controls a first analysis needs.")
                if basic else
                i18n.tr("Advanced mode: every tab and control."))
        refresh_rich_tab_titles(self.tabs)
        if hasattr(self, "_place_splitter"):
            self._splitter_placed = False
            self._place_splitter()
        return basic

    def _leave_basic_if_needed(self, what: str) -> None:
        """After a session or the example is opened: if it uses settings Basic
        mode hides, show them rather than apply them out of sight."""
        if not self.is_basic_mode():
            return
        issues = self.advanced_in_use()
        if not issues:
            return
        self.set_basic_mode(False, ask=False)
        QMessageBox.information(
            self, i18n.tr("Advanced mode"),
            what + " " + i18n.tr("uses settings that Basic mode hides, so the "
                                 "window has switched to Advanced mode:")
            + "\n\n" + "\n".join("  - " + item for item in issues))

    def open_publication(self):
        """The publication report dialog (5.4.7)."""
        from .publication_dialog import PublicationDialog
        PublicationDialog(self).exec()

    def import_raw_nk(self, paths=None, name=None, show=True):
        """Tabulated n and k from one file (wavelength, n, k) or two (wavelength,
        n and wavelength, k), read through the column picker, drawn as the Sources
        window draws n,k, with a button that adds them to the loaded database."""
        from PySide6.QtWidgets import QInputDialog
        from .import_dialog import SpectrumImportDialog
        from .nk_plot_dialog import NkPlotDialog

        if not isinstance(paths, (list, tuple)):   # None, or a signal's bool
            paths, _ = QFileDialog.getOpenFileNames(
                self, i18n.tr("Import raw n,k data: one file with n and k, or two "
                              "files, n first"), "",
                "Data files (*.txt *.csv *.dat *.tsv *.asc *.nk);;All files (*)")
        paths = list(paths or [])
        if not paths:
            return None
        if len(paths) > 2:
            QMessageBox.warning(self, "Too many files",
                                "Choose one file holding n and k, or two: n and k.")
            return None
        got = {}
        for role, path in (("n", paths[0]), ("k", paths[-1])):
            dlg = SpectrumImportDialog(path, role=role, parent=self)
            if dlg.file is None:
                return None
            if show and not dlg.exec():
                return None
            spectrum = dlg.spectrum if show else dlg._extract()
            if spectrum is None:
                QMessageBox.warning(self, "Nothing read", f"No {role} values in {path}.")
                return None
            got[role] = (np.asarray(spectrum.x, float), np.asarray(spectrum.y, float))
        (ln, n_raw), (lk, k_raw) = got["n"], got["k"]
        lo, hi = max(ln.min(), lk.min()), min(ln.max(), lk.max())
        lam = np.unique(np.concatenate([ln, lk]))
        lam = lam[(lam >= lo) & (lam <= hi)]
        if lam.size < 2:
            QMessageBox.warning(self, "No common range",
                                f"n covers {ln.min():.0f}-{ln.max():.0f} nm and k "
                                f"{lk.min():.0f}-{lk.max():.0f} nm: they do not overlap.")
            return None
        n = np.interp(lam, ln, n_raw)
        k = np.interp(lam, lk, k_raw)
        if name is None:
            name, ok = QInputDialog.getText(
                self, i18n.tr("Material name"),
                i18n.tr("Name, as material [qualifier] (source):"),
                text=f"{Path(paths[0]).stem} (imported)")
            if not ok or not name.strip():
                return None
        name = name.strip()

        def add():
            if np.any(k < 0) or np.any(n <= 0):
                QMessageBox.warning(self, "Not added",
                                    "n must be positive and k must not be negative.")
                return ""
            if name in self.db.names:
                QMessageBox.warning(self, "Name in use",
                                    f"{name!r} is already in the database; import "
                                    f"again with another name.")
                return ""
            self.db.add_material(name, lam, n, k)
            self.refresh_materials()
            return (f"Added {name!r}, {lam.min():.0f}-{lam.max():.0f} nm, {lam.size} "
                    f"points. It is a layer choice now; save the session or the "
                    f"database to keep it.")

        plot = NkPlotDialog(self.db, [name], parent=self,
                            curves=[(name, lam, n, k)], add_fn=add)
        if show:
            plot.exec()
        return plot

    def open_nk_window(self, which: str = "rt"):
        """Show the n,k tools window on one of its two pages."""
        page = self.kk_tab if which == "kk" else self.nk_extract_tab
        self.nk_tabs.setCurrentWidget(page)
        self.nk_window.show()
        self.nk_window.raise_()
        self.nk_window.activateWindow()

    def _install_shortcuts(self):
        """
        The keys an application is expected to answer to.

        Everything here already had a button; none of it is reachable only from
        the keyboard. F5 is the one that earns its place: setting a thickness
        and recomputing is the loop this application is used in, and reaching
        for the mouse every time around it is the difference between trying
        five thicknesses and trying twenty.
        """
        from PySide6.QtGui import QKeySequence, QShortcut

        def bind(keys, slot, tip):
            shortcut = QShortcut(QKeySequence(keys), self)
            shortcut.activated.connect(slot)
            return shortcut, tip

        for keys, slot, tip in (
            ("F5", self._shortcut_compute, "Compute"),
            ("Ctrl+Return", self._shortcut_compute, "Compute"),
            ("Ctrl+F", self._shortcut_find, "Find, on the tab that has a search box"),
            ("Ctrl+Shift+S", self.show_sources, "Sources"),
        ):
            bind(keys, slot, tip)

    def _shortcut_compute(self):
        """Recompute whatever the visible tab computes.

        F5 on the stack tab is Compute; on the consistency tab it is Run all
        checks. The key means "do this tab's work again", which is the same
        promise on both and is why it is one key rather than three.
        """
        current = self.tabs.currentWidget()
        if current is self.checks_tab:
            self.checks_tab.run_btn.click()
        elif current is self.collection_tab:
            self.collection_tab.run_btn.click()
        elif current is self.fc_tab:
            self.fc_tab.calc_btn.click()
        elif self.editor.compute_btn.isEnabled():
            self.editor.compute_btn.click()

    def _shortcut_find(self):
        """Focus the search box of whatever is showing, if it has one."""
        from PySide6.QtWidgets import QLineEdit

        current = self.tabs.currentWidget()
        while hasattr(current, "currentWidget") and current.currentWidget() is not None:
            current = current.currentWidget()
        if current is None:
            return
        box = next((c for c in current.findChildren(QLineEdit) if c.isVisible()), None)
        if box is not None:
            box.setFocus()
            box.selectAll()

    #: What the thickness spread is and what it is not, said once.
    SPREAD_HELP = (
        "A film is not one thickness across the illuminated spot. Where it "
        "varies, the interference fringes a single-thickness calculation "
        "predicts are washed out, and no single thickness will reproduce a "
        "measured reflectance that has already been smoothed by that "
        "variation.<br><br>"
        "This is not the rough-interface correction, and the two can be on "
        "together. Roughness takes light out of the specular direction at one "
        "boundary; a thickness spread keeps every ray specular and varies the "
        "path it travels. A film can be both uneven and rough.<br><br>"
        "The solve is repeated at each sampled thickness and the "
        "<i>intensities</i> are averaged: reflectance, transmittance, every "
        "layer's absorptance and the generation profile. Amplitudes are never "
        "averaged, because that is coherent averaging and it keeps the fringes "
        "the averaging exists to remove. Where the varying layer is the "
        "absorber, its generation profile is averaged on normalized depth and "
        "reported on the mean thickness, so it still integrates to the mean "
        "absorptance.<br><br>"
        "Sigma is a standard deviation in nm, the distribution is Gaussian cut "
        "at three of them, and the samples are Gauss-Legendre nodes on that "
        "interval. Fifteen reproduce the distribution's mean and variance to "
        "better than one part in a million; raise it only if a fringe survives "
        "that should not.<br><br>"
        "<b>It applies to the Stack definition solve only.</b> The thickness fit, "
        "the IQE tab, the thickness sweep and the cost landscapes still run at "
        "a single thickness, so a spread set here does not reach them.")

    def _build_spread_box(self):
        """
        The optional thickness distribution for one layer, as one wrapping row.

        Not a group box. The left panel has a height budget, checked by
        validate_dialogs against a 1000 px window, and a fourth titled box with
        its own margins spent about ninety pixels of it to hold four controls.
        A flow strip holds the same four in one row, wraps rather than widening
        the panel when the splitter is dragged narrow, and the checkbox's own
        label is the heading.
        """
        holder = QWidget()
        row = flow_strip(holder, margin=2, hspace=6, vspace=2)

        # Which layer carries the spread, and how wide it is, now live in the
        # stack table beside that layer's thickness: they are properties of a
        # layer, and a combo box here made the user say twice which layer they
        # meant. What is left is the one setting that belongs to the solve
        # rather than to any layer.
        # The sample count moved into the stack table in 4.77, beside the
        # checkbox that switches the spread on, so the panel keeps only the
        # explanation. Nothing about the spread is set from here any more.
        self.spread_label = QLabel("Thickness spread")
        row.addWidget(self.spread_label)
        row.addWidget(InfoDot(self.SPREAD_HELP))

        self._sync_spread_enabled()
        return holder

    def _sync_spread_enabled(self):
        """Gray the sample count out until some layer actually carries a spread."""
        if not hasattr(self, "spread_label"):
            return
        layer, _sigma = self.editor.thickness_spread()
        on = layer is not None
        self.spread_label.setEnabled(on)

    def _current_spread(self, stack):
        """The ThicknessSpread the stack table describes, or None.

        Read from the table rather than from a control of its own, so there is
        one place that says which layer is uneven and by how much. The table
        already holds that layer's thickness, which is what the spread is a
        fraction of, and it caps sigma at MAX_SPREAD_FRACTION of it.
        """
        row, sigma = self.editor.thickness_spread()
        # The table's row, which is the solved stack's layer index only while
        # the stack does not name its own ambient. The spread is handed to the
        # solver, so it travels in the solver's numbering.
        layer = self.editor.layer_of_row(row)
        if layer is None or sigma <= 0.0:
            return None
        return ThicknessSpread(layer=int(layer), sigma_nm=float(sigma),
                               n_samples=int(self.editor.spread_samples()))

    #: Room either side of the widest thing in a result column. The theme's
    #: header padding is tight on purpose, because the IQE results table is
    #: eighteen columns wide; these two tables are four and two, and can breathe.
    RESULT_COLUMN_PAD = 22

    def _size_result_panel(self):
        """The spectrum row and both result tables, each exactly as big as it
        needs to be, and the two tables drawn on one grid.

        Measured, never capped. Every column is at least as wide as its heading
        and its value, the Jsc columns share one width, and each optics column
        spans exactly two of them, so the tables have the same width and their
        column lines continue from one to the next. The unit headers share a
        width too, so the value columns start at the same x in both.

        Runs at build, after every compute, since the values replace the "-"
        placeholders, and on every change of text size.
        """
        jsc = getattr(self, "jsc_table", None)
        optics = getattr(self, "optics_table", None)
        if jsc is None or optics is None:
            return
        pad = self.RESULT_COLUMN_PAD

        def natural(table, column):
            header = table.horizontalHeader().sectionSizeHint(column)
            cell = table.sizeHintForColumn(column)
            return max(header, cell) + pad

        jsc_col = max(natural(jsc, c) for c in range(jsc.columnCount()))
        optics_col = max(natural(optics, c) for c in range(optics.columnCount()))
        # One width for both tables. With four Jsc columns each optics column
        # spanned exactly two and the column lines ran on; with Jsc,EQE (5.4.7)
        # there are five, so the optics columns span two and a half and the
        # Jsc width is rounded so that both tables still end at the same x.
        n_j, n_o = jsc.columnCount(), optics.columnCount()
        jsc_col = max(jsc_col, -(-optics_col * n_o // n_j))
        while (n_j * jsc_col) % n_o:
            jsc_col += 1
        optics_col = n_j * jsc_col // n_o

        unit_width = max(t.verticalHeader().sizeHint().width()
                         for t in (jsc, optics)) + pad // 2
        for table, width in ((jsc, jsc_col), (optics, optics_col)):
            header = table.horizontalHeader()
            header.setStretchLastSection(False)
            header.setSectionResizeMode(QHeaderView.ResizeMode.Fixed)
            for column in range(table.columnCount()):
                table.setColumnWidth(column, width)
            table.verticalHeader().setFixedWidth(unit_width)
            table.resizeRowsToContents()
            frame = 2 * table.frameWidth()
            header_height = max(header.height(), header.sizeHint().height())
            table.setFixedSize(unit_width + width * table.columnCount() + frame,
                               header_height + table.rowHeight(0) + frame)
            table.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)

        for combo in (getattr(self, "spectrum_combo", None),
                      getattr(self, "unit_combo", None)):
            if combo is not None:
                combo.setFixedWidth(combo.sizeHint().width())

    def jsc_eqe(self):
        """
        The photocurrent the collection model's fC(x) implies for this stack,
        (mA/cm², note), or (None, why not).

        EQE(λ) = ∫ G(x,λ) fC(x) dx over the absorber, with G the generation
        profile normalized to the incident photon flux, which is
        A_active(λ) times the G-weighted mean of fC: tmm.fc_fit.eqe_from_fc, the
        same expression the Collection Model tab draws. The current is that EQE
        against the spectrum on this tab.

        fC(x) is the one Calculate fC(x) last produced, and only that: until it
        is clicked there is no fC(x) to trust. It is defined from the absorber's
        illuminated face, so if the stack has been reversed since, it is
        reversed too, fC(d - x). It is carried on the absorber's relative depth,
        so a thickness changed since still has an fC to read.
        """
        from tmm.fc_fit import build_profile_context, eqe_from_fc
        info = getattr(self.fc_tab, "calculated_fc", None)
        result, stack = self.last_result, self.last_stack
        if info is None:
            return None, "no fC(x): click Calculate fC(x) on the Collection Model tab"
        if result is None or stack is None:
            return None, "compute the stack first"
        active = stack["activeLayer"]
        if not 1 <= active <= len(stack["layers"]) - 2:
            return None, "the absorber is at an end of the stack"
        try:
            ctx = build_profile_context(result, np.array(stack["thicknesses"], float),
                                        active, max(stack["lambdastep"], 1.0))
        except Exception as exc:
            return None, str(exc)
        now = tuple(stack["layers"])
        then = tuple(info["layers"])
        mirrored = now != then and now == tuple(reversed(then))
        u_fc = np.asarray(info["x_cm"], float) / float(info["d_cm"])
        u = ctx.x_cm / ctx.d_cm
        fc = np.interp(1.0 - u if mirrored else u, u_fc, np.asarray(info["fc"], float))
        eqe = eqe_from_fc(fc, ctx)
        value = jsc_mA_cm2(eqe, self.last_flux, self.last_lam)
        note = "fC(x) reversed with the stack" if mirrored else "fC(x) as calculated"
        if now != then and not mirrored:
            note += "; the stack has changed since Calculate"
        return value, note

    def _refresh_jsc_eqe(self):
        """Fill the Jsc,EQE cell from the last compute and the last Calculate."""
        if getattr(self, "last_flux", None) is None:
            return
        value, note = self.jsc_eqe()
        if value is None:
            self.jsc_table.setItem(0, 4, self._result_item("-", note))
        else:
            self.jsc_table.setItem(0, 4, self._result_item(
                f"{value:.2f}", f"{value:.4f} mA/cm², {note}"))
        self._size_result_panel()

    def _result_item(self, text: str, tip: str = "") -> QTableWidgetItem:
        """A result cell: centered, read-only, with its full value as the tip."""
        item = QTableWidgetItem(text)
        item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
        item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
        # The numbers this tab exists for, set larger and heavier than the
        # labels around them (2026-11-12): they were the same size and weight
        # as every caption on the page.
        from PySide6.QtGui import QFont
        from .theme import current_point_size
        font = item.font()
        font.setPointSizeF(current_point_size() + 2.5)
        font.setWeight(QFont.Weight.DemiBold)
        item.setFont(font)
        if tip:
            item.setToolTip(tip)
        return item

    def _build_light_row(self):
        """
        The incident spectrum and its level, as one row.

        Kept as its own method because it is built while the left panel is being
        assembled, before the toolbar exists, and because what it returns has to
        fit a panel a third of the window wide rather than a full-width toolbar.
        The captions are therefore short and the tooltips carry the rest.
        """
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 2)

        # "Light" named the physics; "Spectrum" names the control, which is a
        # choice of spectrum and nothing else. The intensity beside it is the
        # other half and was already labeled for itself.
        row.addWidget(QLabel("Spectrum"))
        self.spectrum_combo = QComboBox()
        for key in ("AM1.5G", "AM0"):
            if key in self.spectra:
                self.spectrum_combo.addItem(key, key)
        self.spectrum_combo.addItem("Load spectrum...", "__file__")
        self.spectrum_combo.setToolTip(
            "The spectrum every photocurrent in this session is computed "
            "against. AM1.5G at 1000 W/m2 is the terrestrial standard and the "
            "default. AM0 is the extraterrestrial spectrum, for space. For "
            "indoor work load your lamp's measured spectrum and set the "
            "illuminance in lux: the 2026 consensus on indoor photovoltaic "
            "measurement asks for 50, 200 and 1000 lx, and for a lamp matching "
            "one of the CIE white LED illuminants. A color temperature does "
            "not determine a spectrum, so there is no canned indoor light here "
            "and measuring your own is the point.")
        self.spectrum_combo.currentIndexChanged.connect(self._on_spectrum_changed)
        # As wide as its own longest entry, "Load spectrum...", and no wider:
        # _size_result_panel fixes it there. 5.3.0 capped it in pixels, below
        # what the arrow needs, and the arrow collapsed into a bar.
        self.spectrum_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToContents)
        row.addWidget(self.spectrum_combo, 0)

        self.intensity_spin = QDoubleSpinBox()
        self.intensity_spin.setRange(0.001, 100000.0)
        self.intensity_spin.setDecimals(2)
        self.intensity_spin.setValue(spectra.ONE_SUN_W_M2)
        # Measured for its widest likely value and re-measured with the text
        # size, like every other capped number in the tool. It was 88 px, which
        # fits "1000.00" at Normal and clips it to "1000.0(" at Large.
        size_to_value(self.intensity_spin, "10000.00")
        self.intensity_spin.setToolTip(
            "How much of it. In W/m2 this is the total irradiance, 1000 for one "
            "sun. In lux it is what a light meter in the room would read, and "
            "the conversion runs through the eye's response, so the same lux is "
            "about five times more power for sunlight than for a white LED.")
        self.intensity_spin.valueChanged.connect(self._on_spectrum_changed)
        row.addWidget(self.intensity_spin)

        self.unit_combo = QComboBox()
        self.unit_combo.addItem("W/m\u00b2", "W/m2")
        self.unit_combo.addItem("lux", "lux")
        self.unit_combo.setToolTip(
            "Set the level as an irradiance or as an illuminance. Outdoor and "
            "space work uses W/m2; indoor work uses lux, because that is what "
            "the lighting standards and the light meter speak.")
        self.unit_combo.currentIndexChanged.connect(self._on_intensity_unit_changed)
        self.unit_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToContents)
        row.addWidget(self.unit_combo)
        # The row ends here. Without a stretch the unit selector took the rest
        # of the panel, a two-item list in a field half a window wide.
        row.addStretch(1)
        return row

    MIN_PLOT_WIDTH = 460     # below this the R/T/A figure stops being readable
    MIN_LEFT_WIDTH = 380
    #: below this beside the stack table, the plots go under it instead
    NARROW_PLOT_WIDTH = 380

    def _left_panel_width(self) -> int:
        """
        Width at which nothing in the left panel is clipped.

        Measuring the stack table alone was not enough. The table is usually the
        widest single widget but not always: the buttons under it, and the
        materials row above it, can be wider, and when they are the panel opens
        with a horizontal scrollbar even though the table fits. This takes the
        whole panel's size hint and the table's own natural width, whichever is
        larger, and adds room for the vertical scrollbar that the panel always has.
        """
        panel = self.left_scroll.widget()
        # The editor sits inside the panel's own layout, so its requirement has
        # to be compared against the panel width including that layout's
        # margins. Without them the two terms are measured from different
        # origins and the larger one still comes up short, which is how the
        # stack table ended up two pixels shy of its own columns.
        editor_need = self.editor.natural_width()
        panel_layout = panel.layout()
        if panel_layout is not None:
            m = panel_layout.contentsMargins()
            editor_need += m.left() + m.right()
        content = max(panel.sizeHint().width(), editor_need)
        content += self.left_scroll.verticalScrollBar().sizeHint().width()
        content += 2 * self.left_scroll.frameWidth() + 4
        return int(content)

    def _place_splitter(self):
        """
        Open the splitter at the width the left panel actually needs.

        The sizes used to be the fixed pair (450, 750). Qt scales those to the real
        splitter width, so on a 1024 px window the left side opened at about 384 px
        against a panel needing closer to 900, which is why it looked compressed
        and had to be dragged open on every launch.

        The width is capped so the plots keep MIN_PLOT_WIDTH. If the window is too
        narrow for both, the panel keeps a horizontal scrollbar, which is the
        honest outcome rather than a silently clipped interface.
        """
        # The splitter's own width, less the handle between the two panes, not
        # the window's. They differ by the window's margins plus the handle,
        # about 25 px here, and the difference is taken entirely out of the
        # plots: the floor below was being computed against a budget 25 px
        # larger than the space actually being divided, so a panel wide enough
        # to reach the floor left the figures 435 px against the 460 they are
        # promised. The window width stays as the fallback for the first call,
        # before the splitter has any geometry at all.
        total = self.splitter.width()
        if total <= 0:
            total = max(self.width(), 900)
        total = max(total - self.splitter.handleWidth(), 600)
        wanted = self._left_panel_width()
        # A screen too narrow for the stack table and a readable plot side by
        # side gets them one above the other (2026-10-26), instead of a panel
        # that scrolls sideways. A handle the user dragged keeps its place.
        narrow = (self._splitter_user_width is None
                  and wanted + self.NARROW_PLOT_WIDTH > total)
        orientation = Qt.Orientation.Vertical if narrow else Qt.Orientation.Horizontal
        if self.splitter.orientation() != orientation:
            self._placing_splitter = True
            try:
                self.splitter.setOrientation(orientation)
            finally:
                self._placing_splitter = False
        if narrow:
            self.left_scroll.setMinimumWidth(0)
            height = max(self.splitter.height(), 400)
            self._placing_splitter = True
            try:
                self.splitter.setSizes([int(height * 0.55), int(height * 0.45)])
            finally:
                self._placing_splitter = False
            return
        # on a narrow window the plot floor is relaxed, since holding 460 px back
        # for a figure there only guarantees that the controls are the part that
        # gets clipped
        if self._splitter_user_width is not None:
            wanted = self._splitter_user_width
        floor = min(self.MIN_PLOT_WIDTH, int(0.42 * total))
        # the plots give up width down to NARROW_PLOT_WIDTH before the stack
        # table is made to scroll sideways (2026-10-26)
        floor = max(min(floor, total - wanted), self.NARROW_PLOT_WIDTH)
        left = min(wanted, max(total - floor, self.MIN_LEFT_WIDTH))
        left = max(left, min(self.MIN_LEFT_WIDTH, total // 2))
        self.left_scroll.setMinimumWidth(min(left, self.MIN_LEFT_WIDTH))
        self._placing_splitter = True
        try:
            self.splitter.setSizes([int(left), int(max(total - left, floor))])
        finally:
            self._placing_splitter = False

    def _on_splitter_moved(self, *_):
        """The user dragged the handle. Remember where they put it.

        Without this, re-placing the splitter on every resize would undo the
        drag the moment the window changed size, which is worse than not
        re-placing at all.
        """
        if self._placing_splitter or self.splitter.orientation() == Qt.Orientation.Vertical:
            return
        sizes = self.splitter.sizes()
        if sizes and sizes[0] > 0:
            self._splitter_user_width = int(sizes[0])

    def resizeEvent(self, event):
        """Re-place the splitter whenever the window changes size.

        It used to be placed once, on first show, and Qt then handled every
        resize with the stretch factors: the left pane has factor 0, so growing
        the window fed the plots alone and the panel never got any of it, while
        shrinking took the space out of the panel because that is where the
        slack was. Maximize, restore, maximize left the panel narrower than it
        started and there was no way back short of restarting, since re-widening
        the window only widened the figures. Placing it again here means the
        panel gets what it needs at every size, and _splitter_user_width means a
        deliberate drag still survives the next resize.
        """
        super().resizeEvent(event)
        if getattr(self, "_splitter_placed", False) and not self._placing_splitter:
            self._place_splitter()

    def showEvent(self, event):
        """Place the splitter once, on first show.

        At construction the splitter has no geometry, so setSizes there is applied
        against a width of zero and Qt falls back to its own distribution. Doing it
        again here, where the geometry is real, is what makes the panel open at the
        right width without the user dragging it. The rich-text tab titles need the
        same treatment: they take their color from the palette, which is only
        settled once the stylesheet has been applied."""
        super().showEvent(event)
        if not self._splitter_placed:
            self._splitter_placed = True
            self._place_splitter()
            refresh_rich_tab_titles(self.tabs)

    def _set_fc_tab_title(self):
        """The one tab title the retranslation walk cannot reach.

        It is painted as rich text with an empty tab text, so there is nothing
        for the walk to find and replace. Only the words are translated; the
        symbol stays f_C(x) in every language."""
        self.tabs.set_rich_tab_title(
            self._fc_index,
            i18n.tr("Collection Model") + " f<sub>C</sub>(x)",
            tooltip=i18n.tr("Analytical collection efficiency fC(x)"))

    def _on_language_changed(self):
        """Switch the interface language live, without restarting.

        The walk replaces text on widgets that already exist. A dialog opened
        afterwards is built in the new language because its own strings go
        through `tr` as they are created, and one already open is translated
        when it is next opened rather than under the user's cursor.
        """
        code = self.language_combo.currentData()
        i18n.set_language(code)
        i18n.retranslate(self)
        # Columns were sized to the English headings. "Rough below" is two
        # short words and "Rugosa por debajo de" is four, so without this the
        # heading is clipped in every language but the one it was laid out in.
        if hasattr(self.editor, "_size_columns"):
            self.editor._size_columns()
        # A translated label is a different length, so the same re-measure the
        # text size needs is needed here.
        self._remeasure_all()
        self._size_result_panel()
        # The tab bar paints its own titles, so it has to be told to repaint,
        # and the manual is a different file per language.
        self._set_fc_tab_title()
        refresh_rich_tab_titles(self.tabs)
        # a window title is not text the walk reaches
        self.nk_window.setWindowTitle(i18n.tr("n,k tools"))
        for tab in (self.quickstart_tab, self.help_tab, self.changelog_tab):
            # Only one that has already been read: an unopened manual renders in
            # the language in force when it is first shown, which is this one.
            if getattr(tab, "_rendered", False) and hasattr(tab, "reload"):
                tab.reload()
        # A figure's text is written when it is drawn, so a plot already on
        # screen kept the language it was drawn in while the menus around it
        # changed. The labels are re-applied from their stored English source
        # rather than the figure being recomputed: no number moves.
        axes = relabel_figures(self)
        self.status_label.setText(
            i18n.tr("Language set to") + f" {self.language_combo.currentText()}. "
            + f"{axes} " + i18n.tr("axes relabelled") + ".")

    def _on_theme_changed(self):
        """Switch palette live.

        rcParams only reach figures created afterwards, so the existing canvases
        have to be recoloured and redrawn explicitly; otherwise the plots stay in
        the old palette until the next recompute."""
        mode = self.theme_combo.currentData()
        app = QApplication.instance()
        if app is not None:
            # no point size: apply_theme keeps whatever is in force, so
            # switching theme does not put a chosen text size back to Normal
            apply_theme(app, mode)
        self.theme_mode = mode
        # Written through to disk now, not when Qt gets round to it. QSettings
        # defers the write, so a program closed hard straight after a change
        # opened next time with the change forgotten.
        self.settings.setValue("theme", mode)
        self.settings.sync()
        n = restyle_figures(self, mode)
        self._refresh_theme_icons()
        for widget in (self.materials_label,):
            muted(widget)
        # the KK column's colors are item foregrounds, set once from the
        # palette, so they do not follow a stylesheet change on their own
        self.editor.refresh_kk_column()
        # The documents carry their own stylesheet, built from the palette when
        # they were rendered, so they need re-rendering rather than restyling.
        for tab in (getattr(self, "quickstart_tab", None),
                    getattr(self, "help_tab", None),
                    getattr(self, "changelog_tab", None)):
            if tab is not None and hasattr(tab, "apply_theme"):
                tab.apply_theme()
        refresh_rich_tab_titles(self.tabs)
        self.status_label.setText(f"Theme set to {self.theme_combo.currentText().lower()}. "
                                  f"{n} figure(s) restyled.")

    def _on_font_size_changed(self):
        """Resize the interface, and everything that was measured against it.

        Column widths, spin-box widths and the info dots were all measured from
        the font at the size they were built at, so a larger font alone would
        leave a wider interface inside the same narrow columns. Re-measuring is
        the whole of the work; nothing is recomputed and no fitted number can
        move.
        """
        key = self.font_combo.currentData()
        app = QApplication.instance()
        if app is not None:
            apply_theme(app, self.theme_mode, point_size=point_size_for(key))
        self.font_size = key
        self.settings.setValue("font_size", key)
        self.settings.sync()

        if hasattr(self.editor, "resize_to_font"):
            self.editor.resize_to_font()
        # Everything measured against the old font, across every tab and every
        # open dialog: narrowed buttons, capped numeric fields, table columns,
        # table rows and the fixed height of the one-row result tables.
        self._remeasure_all()
        self._size_result_panel()
        # The figures carry the old label sizes until they are redrawn, and the
        # documents carry a stylesheet built at the old point size.
        restyle_figures(self, self.theme_mode)
        for tab in (getattr(self, "quickstart_tab", None),
                    getattr(self, "help_tab", None),
                    getattr(self, "changelog_tab", None)):
            if tab is not None and hasattr(tab, "apply_theme"):
                tab.apply_theme()
        refresh_rich_tab_titles(self.tabs)
        self.status_label.setText(
            i18n.tr("Text size") + f": {self.font_combo.currentText().lower()}.")

    def _remeasure_all(self) -> dict:
        """Re-measure this window and every dialog it owns. See theme.remeasure."""
        done = remeasure(self)
        for child in self.findChildren(QDialog):
            for key, value in remeasure(child).items():
                done[key] = done.get(key, 0) + value
        return done

    def _refresh_theme_icons(self):
        """
        Redraw the sun, moon and disc in the new palette's ink.

        They are pixmaps, not glyphs, so nothing about them follows a stylesheet
        change: a dark-on-white sun stays dark on white after a switch to the
        dark theme, where it is very nearly invisible. theme_icon caches per
        color, so this costs one drawing pass the first time each theme is used
        and nothing after that.
        """
        # the undo and redo arrows are drawn in the text color of the theme
        if getattr(self, "act_undo", None) is not None:
            self.act_undo.setIcon(self._glyph_icon("↶"))
            self.act_redo.setIcon(self._glyph_icon("↷"))
        for row in range(self.theme_combo.count()):
            key = self.theme_combo.itemData(row)
            if key:
                self.theme_combo.setItemIcon(row, theme_icon(key))
        if getattr(self, "act_nk", None) is not None:
            self._apply_toolbar_icons()

    def _on_tab_changed(self, index: int):
        """Keeps the Thickness Sweep and IQE tabs' layer lists in sync with
        whatever stack is currently set up on the Stack definition tab,
        automatically, instead of requiring a manual refresh click."""
        refresh_rich_tab_titles(self.tabs)
        widget = self.tabs.widget(index)
        if widget is self.stack_tabs:
            widget = self.stack_tabs.currentWidget()
        self._sync_tab(widget)

    def _on_subtab_changed(self, _index: int):
        self._sync_tab(self.stack_tabs.currentWidget())

    def _sync_tab(self, widget):
        """Keep whichever view just became visible in step with the stack."""
        if widget is getattr(self, "operation_tab", None):
            # The sweep is inside this tab now, and it takes its layers from
            # the stack next door, so it has to be resynced when the tab is
            # shown rather than by a button the user has to remember.
            self.sweep_tab.db = self.db
            self.sweep_tab.refresh_layers()
        elif widget is self.sweep_tab:
            self.sweep_tab.db = self.db
            self.sweep_tab.refresh_layers()
        elif widget is getattr(self, "fit_page", None):
            self.fit_page.sync()
        elif widget is self.collection_tab:
            self.collection_tab.db = self.db
            self.collection_tab.refresh_stack()
        elif widget is self.fc_tab:
            self.fc_tab.db = self.db
            self.fc_tab.sync_thickness(quiet=True)

    def _materials_source_text(self) -> str:
        """
        Which workbook is loaded, how many materials it holds, and when it was
        written.

        The date is here because of a specific and repeated failure. A file named
        nk_data.xlsx sitting beside the executable silently replaces the bundled
        workbook, which is a deliberate feature and the right one, but a stale
        copy then hides every material added since it was made. That has happened
        three times in this project, each time presenting as "the new materials
        are missing" with nothing on screen to explain it. An overriding file now
        says so, and says how old it is.

        Still the file name rather than the full path: the path was the widest
        thing in the left panel and set how wide the panel had to open. It
        remains the tooltip.
        """
        # 5.4.16: the count and a date, nothing else, because the toolbar ran
        # out of width and the language box fell off its end. The file name,
        # the path, materials added at runtime and a missing Sources sheet are
        # in the tooltip (_refresh_materials_label). An overriding file keeps
        # one word on screen, for the reason above.
        # Kurt, 2026-11-01: the workbook's name on screen as well, so it is
        # clear which database is in use. Herman, 2026-11-25: the count alone,
        # to save toolbar width; the date goes with the version of the tool,
        # and the file name and date are in the tooltip. An external workbook
        # still says so on screen, for the reason above.
        extra = (" " + i18n.tr("(external file)")
                 if self.materials_path.name == EXTERNAL_MATERIALS_FILENAME else "")
        return f"{len(self.db.names)} " + i18n.tr("materials") + extra

    def _materials_stamp(self) -> str:
        """The release date, or an external workbook's own file date."""
        if self.materials_path.name != EXTERNAL_MATERIALS_FILENAME:
            return RELEASE_DATE
        try:
            return datetime.fromtimestamp(
                self.materials_path.stat().st_mtime).strftime("%Y-%m-%d")
        except OSError:
            return "date unknown"

    def _refresh_materials_label(self):
        self.materials_label.setText(self._materials_source_text())
        tip = (f"Current database: {self.materials_path.name}, "
               f"{len(self.db.names)} materials, {self._materials_stamp()}\n"
               f"{self.materials_path}")
        added = len(getattr(self.db, "_wl", {}))
        if added:
            tip += "\n" + f"{added} of them added at runtime."
        if not self.sources:
            from tmm.sources import LAST_LOAD_NOTE

            tip += ("\n\nNo provenance: "
                    + (LAST_LOAD_NOTE or "this workbook records no sources")
                    + ".\nThe materials work; they simply cannot be cited.")
        if self.materials_path.name == EXTERNAL_MATERIALS_FILENAME:
            tip += ("\n\nThis file replaces the workbook built into this build. "
                    "Delete it to go back to the bundled one.")
        self.materials_label.setToolTip(tip)

    def show_sources(self):
        """The provenance table, scoped to the current stack by default."""
        from .sources_dialog import SourcesDialog

        try:
            stack = self.editor.get_stack()
            mats = list(stack.get("layers", []))
        except Exception:
            mats = []
        # Opened either way. Refusing when the workbook has no Sources sheet
        # hid the one list that answers the next question, which is what the
        # file does contain: a co-author read the refusal as the window being
        # broken, with 188 working materials behind it. The dialog says what is
        # missing in its own banner and lists every material as unattributed.
        SourcesDialog(self.sources, mats, parent=self, db=self.db,
                      workbook=self.materials_path.name).exec()

    def load_materials_file(self):
        """Swap the active materials n,k database at runtime, no rebuild needed.
        Also: drop a file named 'nk_data.xlsx' next to the .exe and it will be
        used automatically on the next launch instead of the bundled default."""
        path, _ = QFileDialog.getOpenFileName(self, "Load materials nk file", "", "Excel files (*.xlsx)")
        if not path:
            return
        try:
            new_db = MaterialDatabase(path)
        except Exception as e:
            QMessageBox.critical(self, "Load failed", str(e))
            return

        # Materials extracted or transformed during this session live in memory
        # only, so loading a workbook used to delete them without a word: a user
        # who had just fitted n and k, added them, then reloaded the workbook to
        # look for them, found them gone twice over. They are carried across.
        carried = []
        for name in sorted(getattr(self.db, "session_added", ())):
            if name in new_db.names:
                continue                      # the file has one of its own now
            try:
                lam, n, k = self.db.raw_columns(name)
                new_db.add_material(name, lam, n, k)
                carried.append(name)
            except Exception:
                continue

        self.db = new_db
        self.materials_path = Path(path)
        self.sources = load_sources(path)
        self._refresh_materials_label()
        self.refresh_materials()
        self._clear_history()
        kept = (f" {len(carried)} material(s) added during this session were "
                f"carried over: {', '.join(carried[:3])}"
                f"{'...' if len(carried) > 3 else ''}." if carried else "")
        self.status_label.setText(
            f"Loaded {len(new_db.names)} materials from {path}. "
            f"Any layer using a material not in this file was reset to the first "
            f"available material.{kept}"
        )

    def save_project(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Save session", "session" + project_io.EXTENSION,
            project_io.SAVE_FILTER)
        if not path:
            return False
        path = project_io.with_extension(path)
        materials = project_io.collect_materials(self.db)
        materials["path"] = str(self.materials_path)
        try:
            project_io.save_project(
                path,
                stack=self.editor.get_stack(),
                materials=materials,
                collection=self.collection_tab.settings(),
                fc=self.fc_tab.settings(),
                sem=self.editor.sem_state(),
            )
        except Exception as e:
            QMessageBox.critical(self, "Save failed", str(e))
            return False
        self._add_recent(path)
        self.status_label.setText(f"Session saved to {path}")
        return True

    RECENT_KEY = "recent_projects"
    RECENT_MAX = 8

    def recent_projects(self) -> list[str]:
        """The remembered sessions that still exist, newest first."""
        stored = self.settings.value(self.RECENT_KEY, [], type=list) or []
        return [p for p in stored if p and Path(p).exists()][: self.RECENT_MAX]

    def _add_recent(self, path) -> None:
        path = str(Path(path).resolve())
        keep = [p for p in self.recent_projects()
                if Path(p).resolve() != Path(path)]
        self.settings.setValue(self.RECENT_KEY, [path, *keep][: self.RECENT_MAX])

    def _fill_recent_menu(self):
        self.recent_menu.clear()
        recent = self.recent_projects()
        if not recent:
            empty = self.recent_menu.addAction("No recent sessions")
            empty.setEnabled(False)
            return
        for p in recent:
            act = self.recent_menu.addAction(Path(p).name)
            act.setToolTip(p)
            act.setStatusTip(p)
            act.triggered.connect(lambda _=False, p=p: self.open_project_path(p))
        self.recent_menu.addSeparator()
        self.recent_menu.addAction("Clear list").triggered.connect(
            lambda: self.settings.setValue(self.RECENT_KEY, []))

    def open_project(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open session", "",
                                              project_io.OPEN_FILTER)
        if not path:
            return
        self.open_project_path(path)

    def open_project_path(self, path):
        """Open a saved session from a known path: the Open dialog, the Open
        recent menu, and a .oqe file double-clicked in Explorer all end here."""
        path = str(path)
        if not Path(path).exists():
            QMessageBox.warning(self, "Session not found", f"{path} does not exist.")
            return
        from . import file_dialogs
        file_dialogs.remember(path)
        steps = ["Reading the file", "Materials", "Stack", "IQE and measurements",
                 "Collection model", "SEM image", "Computing the stack"]
        progress = QProgressDialog(f"Opening {Path(path).name}", "", 0, len(steps), self)
        progress.setWindowTitle("Opening session")
        progress.setCancelButton(None)
        progress.setWindowModality(Qt.WindowModality.WindowModal)
        progress.setMinimumDuration(0)
        progress.setAutoClose(True)
        progress.setAutoReset(True)

        def step(i):
            progress.setLabelText(f"Opening {Path(path).name}: {steps[i]}...")
            progress.setValue(i)
            QApplication.processEvents()

        step(0)
        try:
            data = project_io.load_project(path)
        except Exception as e:
            progress.cancel()
            QMessageBox.critical(self, "Could not open the session", str(e))
            return
        try:
            self._open_project_data(path, data, step)
            self._add_recent(path)
        finally:
            progress.setValue(len(steps))      # closes the pop-up
            progress.close()

    def _open_project_data(self, path, data, step):
        notes = []
        step(1)
        # a different materials workbook, if it is still where it was
        wanted = (data.get("materials") or {}).get("path")
        if wanted and Path(wanted).exists() and Path(wanted) != self.materials_path:
            try:
                self.db = MaterialDatabase(wanted)
                self.materials_path = Path(wanted)
                notes.append(f"loaded materials from {Path(wanted).name}")
            except Exception as e:
                notes.append(f"could not load {Path(wanted).name}: {e}")
        elif wanted and not Path(wanted).exists():
            notes.append(f"materials file {Path(wanted).name} not found, kept the current one")

        restored = project_io.restore_materials(self.db, data.get("materials", {}))
        if restored:
            notes.append(f"restored {len(restored)} embedded material(s)")
        self.refresh_materials()

        step(2)
        if data.get("stack"):
            self.editor.set_stack(data["stack"])
        step(3)
        if data.get("collection"):
            self.collection_tab.apply_settings(data["collection"])
        step(4)
        if data.get("fc"):
            self.fc_tab.apply_settings(data["fc"])
        step(5)
        # the SEM image and its traces, or a cleared window for a project without
        self.editor.set_sem_state(data.get("sem"))
        if data.get("sem"):
            notes.append(f"SEM image {data['sem'].get('name', '')} restored")

        # Named, not counted. A project that quietly opens with four of its six
        # measurements is a project that will be analyzed as if it had six.
        lost = list(getattr(self.collection_tab, "missing_sources", []) or [])
        if lost:
            QMessageBox.warning(
                self, "Measurements not found",
                f"{len(lost)} measurement(s) this session refers to could not "
                f"be read, and were left out:" + chr(10) + chr(10)
                + chr(10).join("    " + name for name in lost) + chr(10) + chr(10)
                + "Everything else was restored. Sessions saved by this build "
                  "carry their measurements inside the file, so re-saving this "
                  "one after adding them back will make it self-contained.")

        step(6)
        self.compute()
        self._stack_replaced()
        self._clear_history()
        summary = project_io.describe(data)
        self.status_label.setText(
            f"Opened {Path(path).name}: {summary}."
            + ("  " + "; ".join(notes) if notes else ""))
        self._leave_basic_if_needed(i18n.tr("This session"))

    def apply_absorber_material(self, layer_index: int, material: str,
                                point_stack_at_it: bool, replaces: str | None = None):
        """A bandgap-aligned n,k pair was registered: publish it to every tab and,
        if asked, point the layer at it and recompute.

        `replaces` is the shifted copy the absorber held before, when the new
        pair was aligned from the same original. Once the layer points at the
        new pair, the old copy is taken out of the list, unless some other layer
        still uses it. Each alignment replaces the last rather than adding a
        generation to the material list.
        """
        self.refresh_materials()
        if not point_stack_at_it:
            return
        if self.editor.set_layer_material(layer_index, material):
            if replaces and replaces != material:
                in_use = replaces in self.editor.get_stack()["layers"]
                if not in_use and self.db.remove_material(replaces):
                    self.refresh_materials()
            self.compute()

    def refresh_materials(self):
        """Push the current database out to every tab. Called both when a new
        materials file is loaded and when the Kramers-Kronig tab registers a
        computed n,k pair, so a new material becomes usable as a layer without a
        restart or a round trip through a spreadsheet."""
        self._refresh_materials_label()
        # loading a file replaces the database object, and the editor grades its
        # rows through whichever one it holds
        self.editor.db = self.db
        self.editor.update_materials(self.db.names, self.sources)
        self.sweep_tab.db = self.db
        self.collection_tab.db = self.db
        self.collection_tab.refresh_stack()
        self.kk_tab.update_materials(self.db)
        self.nk_extract_tab.update_materials(self.db)

    @announced
    def compute(self):
        stack = self.editor.get_stack()
        # A new session starts with Air alone (2026-11-20), and one layer has no
        # interface: the transfer matrix needs an incident medium and at least
        # one more layer.
        if len(stack["layers"]) < 2:
            self.status_label.setText(
                "Add at least one layer below the ambient medium, then click Compute.")
            return
        lam_min, lam_max = self.db.range_nm(stack["layers"])
        range_note = self.db.range_note(stack["layers"], stack["lambdaMin"], stack["lambdaMax"])
        lam = np.arange(
            max(stack["lambdaMin"], lam_min),
            min(stack["lambdaMax"], lam_max) + stack["lambdastep"],
            stack["lambdastep"],
        )
        if len(lam) < 2:
            QMessageBox.warning(self, "Invalid range", "Wavelength range does not overlap the materials database.")
            return

        try:
            n = self.db.stack_nk(stack["layers"], lam)
        except KeyError as e:
            QMessageBox.critical(self, "Material error", str(e))
            return

        thicknesses = np.array(stack["thicknesses"], dtype=float)
        d_front_nm = stack["dGlassmm"] * 1e6
        is_glass = self.editor.is_front_glass()

        is_back_glass = bool(stack.get("isBackGlass", False))
        d_back_nm = stack.get("dBackmm", 0.0) * 1e6
        rough_idx = stack.get("roughInterface")
        sigma = float(stack.get("roughSigma", 0.0)) if rough_idx is not None else 0.0
        lc = float(stack.get("roughLc", 50.0))

        self._sync_spread_enabled()
        spread = self._current_spread(stack)
        solve_kwargs = dict(
            n0=1.0, is_front_glass=is_glass, d_front_nm=d_front_nm,
            is_back_incoherent=is_back_glass, d_back_nm=d_back_nm,
            sigma=sigma, k_interface=rough_idx if sigma > 0 else None, Lc=lc,
            incoherent=stack.get("incoherentLayers"),
        )
        averaged = run_tmm_thickness_averaged(
            n, thicknesses, lam, spread,
            compute_profile=True, step_nm=max(stack["lambdastep"], 1.0),
            **solve_kwargs)
        result = averaged.result
        self.last_spread = averaged if (spread and spread.active) else None

        self.last_result = result
        self.last_stack = stack
        self.last_n = n
        self.last_lam = lam

        A_total = result.A_total
        active = stack["activeLayer"]
        extra_curves = {}
        Tf = None
        if active >= 1:
            front_kwargs = dict(
                n0=1.0, is_front_glass=is_glass, d_front_nm=d_front_nm,
                sigma=sigma, k_interface=rough_idx if sigma > 0 else None, Lc=lc,
                incoherent=stack.get("incoherentLayers"))
            if self.last_spread is not None and spread.layer < active:
                # The spread is on a layer the light crosses before it reaches
                # the absorber, so it is part of what decides how much arrives.
                # Averaged as intensities here too, for the same reason.
                T_front = Tf = 0.0
                for th_i, w_i in zip(averaged.thicknesses_nm, averaged.weights):
                    ths = thicknesses.copy()
                    ths[spread.layer] = th_i
                    _, tf_i, tfi_i = front_stack_transmission(
                        n, ths, lam, active, **front_kwargs)
                    T_front = T_front + w_i * tf_i
                    Tf = Tf + w_i * tfi_i
            else:
                _, T_front, Tf = front_stack_transmission(
                    n, thicknesses, lam, active, **front_kwargs)
            # Not "T (...)": that reads as the model's own T, which is a
            # different quantity, and the old label said PVK when the absorber
            # can now be silicon, CdTe, CIGS or an organic blend. These two are
            # the light that reaches the absorber, so they say so.
            extra_curves = {
                "T front stack": T_front,
                "Tf into absorber": Tf,
            }
        self.last_Tf = Tf
        self.rta_plot.plot(lam, result.R, result.T, A_total,
                           extra_curves=extra_curves)
        # the same limits the shared x axis used to give them, now that they are
        # two figures rather than two panels of one
        self.parasitic_plot.plot(lam, result.layer_absorbance, stack["layers"],
                                 active, xlim=self.rta_plot.ax_main.get_xlim())

        self.rta_curves.refresh()
        self.parasitic_curves.refresh()

        self.last_profile = None
        if result.profile is not None and result.profile["x"].size > 0:
            self.last_profile = (result.profile["x"], result.profile["G"], lam)
            self.profile_wl.spread(float(lam.min()), float(lam.max()))
        self._redraw_profile()

        flux = self.flux_for(lam)
        jsc_layers = [jsc_mA_cm2(result.layer_absorbance[i], flux, lam) for i in range(len(stack["layers"]))]
        jsc_total = sum(jsc_layers)
        jsc_active = jsc_layers[active]
        parasitic = jsc_total - jsc_active
        glass_jsc = jsc_layers[0]

        for i, val in enumerate([jsc_total, jsc_active, parasitic, glass_jsc]):
            self.jsc_table.setItem(0, i, self._result_item(
                f"{val:.2f}", f"{val:.4f} mA/cm²"))
        self.last_flux = flux
        self._refresh_jsc_eqe()

        if Tf is not None:
            flux_weight = np.trapz(flux, lam)
            T_avg = np.trapz(T_front * flux, lam) / flux_weight
            Tf_avg = np.trapz(Tf * flux, lam) / flux_weight
            # A percentage, once. "0.8595 (85.95%)" was the same number written
            # twice and it set the width of the whole table; the fraction is
            # in the tooltip for anyone copying it into a calculation.
            self.optics_table.setItem(0, 0, self._result_item(
                f"{T_avg * 100:.2f} %", f"{T_avg:.5f}"))
            self.optics_table.setItem(0, 1, self._result_item(
                f"{Tf_avg * 100:.2f} %", f"{Tf_avg:.5f}"))
        else:
            for column in range(2):
                self.optics_table.setItem(0, column,
                                          self._result_item("front layer active"))
        self._size_result_panel()

        echeck_err = np.abs(result.echeck - 1.0)
        rough_txt = ""
        if is_back_glass:
            rough_txt += (f"  Back slab: {stack['layers'][-1]} treated incoherently, "
                          f"{stack.get('dBackmm', 0.0):.3f} mm.")
        if sigma > 0 and rough_idx is not None and rough_idx + 1 < len(stack["layers"]):
            rough_txt = (f"  Rough interface: {stack['layers'][rough_idx]} - "
                         f"{stack['layers'][rough_idx+1]}, σ {sigma:.0f} nm, Lc {lc:.0f} nm.")
        spread_txt = ""
        if self.last_spread is not None:
            spread_txt = "  " + self.last_spread.note()
        self.status_label.setText(
            f"Computed {len(lam)} points. Energy-check error: mean {echeck_err.mean()*100:.2f}%, "
            f"max {echeck_err.max()*100:.2f}%.{rough_txt}{spread_txt}"
            + (f"  {range_note}" if range_note else "")
        )

        # Readable column names. They become the header of the exported file, so
        # they say what the quantity is rather than how it is spelled in the code:
        # a file whose columns read "Tf_T_over_1-R_front_stack" needs this source to
        # interpret, which defeats the point of exporting it.
        #
        # Quantities that exist once per stack are named by their role, not by the
        # material currently filling it. "reaching the absorber" means the same
        # thing in every stack, so the same column lines up across exports from
        # different devices; "reaching MAPIK" would not, and would silently rename
        # itself the moment the active layer changed. Which material was the
        # absorber is recorded in the file header instead, where it cannot break a
        # column match. Per-layer columns are the exception and do carry the
        # material, since the layer index alone says nothing.
        # Square brackets are reserved for the unit, since the export dialog inserts
        # the independent variable just before them. A layer's role and the "should
        # be 1" of the energy check are neither, so they are written into the phrase
        # instead of bracketed.
        export_columns = {
            "Total reflectance": result.R,
            "Total transmittance": result.T,
            "Total absorptance": A_total,
            "Energy check R + T + A": result.echeck,
            "Energy check error [%]": echeck_err * 100,
        }
        for i, material in enumerate(stack["layers"]):
            if i == active:
                where = f"the absorber, layer {i} {material}"
            elif i == 0:
                where = f"the front layer {i} {material}"
            elif i == len(stack["layers"]) - 1:
                where = f"the exit layer {i} {material}"
            else:
                where = f"layer {i} {material}"
            export_columns[f"Absorptance in {where}"] = result.layer_absorbance[i]
        if Tf is not None:
            export_columns["Transmittance of the front stack up to the absorber"] = T_front
            export_columns["Tf: fraction of non-reflected light reaching the absorber"] = Tf
        self.last_export_columns = export_columns
        self.last_export_notes = self._export_notes(stack, active, lam, sigma, rough_idx, lc)

    def about_context(self) -> dict:
        """The few runtime facts the About tab cannot see for itself, so its
        environment report names the data a result actually came from."""
        try:
            lo, hi = self.db.range_nm()
        except Exception:
            lo = hi = None
        return {
            "materials_path": self.materials_path,
            "materials_count": len(self.db.names),
            "wavelength_range": (lo, hi) if lo is not None else None,
            "theme": self.theme_mode,
        }

    def gather_checks(self) -> dict:
        """
        Collect what the session currently holds, for the Consistency tab.

        Nothing is recomputed except the loss budget and the Tauc gap, both of
        which are cheap and both of which come from arrays that already exist. A
        missing piece is left out rather than faked, so the panel reports it as
        not applicable instead of passing a check it never ran.
        """
        from tmm.bandgap import tauc_bandgap
        from tmm.loss_budget import loss_budget

        kwargs: dict = {
            "devices": list(getattr(self.collection_tab, "results", []) or []),
            "kk_result": getattr(self.kk_tab, "result", None),
            "kk_material": getattr(self.kk_tab, "result_label", ""),
        }

        if self.last_result is not None and self.last_stack is not None:
            kwargs["tmm_result"] = self.last_result
            kwargs["layer_names"] = self.last_stack["layers"]
            kwargs["materials_db"] = self.db
            kwargs["stack_materials"] = self.last_stack["layers"]
            kwargs["Tf"] = self.last_Tf
            flux = self.flux_for(self.last_lam)
            try:
                kwargs["budget"] = loss_budget(
                    self.last_result, self.last_stack["layers"],
                    self.last_stack["activeLayer"], flux, self.last_lam)
            except Exception:
                kwargs["budget"] = None

            layers = self.last_stack["layers"]
            active = self.last_stack["activeLayer"]
            if 0 <= active < len(layers):
                name = layers[active]
                kwargs["absorber_name"] = name
                # so the sub-gap check can price its finding in photocurrent
                # rather than only grading it
                kwargs["active_index"] = active
                kwargs["flux"] = flux
            if self.spectrum is not None:
                kwargs["spectrum_span"] = (float(self.spectrum.wavelength_nm.min()),
                                           float(self.spectrum.wavelength_nm.max()))
                kwargs["spectrum_name"] = self.spectrum.name
                try:
                    lam = self.db.wavelength
                    k = np.imag(self.db.nk(name, lam))
                    # The measured range only, for the gap and for the sub-gap
                    # check alike. Past it nk() continues the column (1e-8 since
                    # 5.10, the last value held before), and the check read that
                    # as padding: the example failed with "k constant over
                    # 1649 nm from 851 nm" (Kurt, 2026-11-01).
                    lo, hi = self.db.coverage_nm(name)
                    inside = ((lam >= lo) & (lam <= hi) if np.isfinite(lo)
                              else np.ones(np.shape(lam), dtype=bool))
                    kwargs["absorber_lam"] = lam[inside]
                    kwargs["absorber_k"] = k[inside]
                    kwargs["eg_tauc_ev"] = tauc_bandgap(lam[inside], k[inside]).eg_ev
                except Exception:
                    pass

        return kwargs

    def flux_for(self, lam):
        """
        Photon flux of the chosen spectrum on `lam`.

        One place, so every photocurrent in the application, the Jsc table, the
        loss budget and the thickness sweep, is computed against the same
        illuminant. Falls back to the AM1.5 workbook that shipped before the
        spectra file existed, so an install without it keeps working rather
        than losing its photocurrent.
        """
        if self.spectrum is None:
            return flux_on_grid(self.am15_wl, self.am15_irr, lam)
        return flux_on_grid(self.spectrum.wavelength_nm,
                            self.spectrum.irradiance_mW_cm2_nm, lam)

    def spectrum_summary(self) -> str:
        """One line naming the illuminant, for an export header or a note."""
        if self.spectrum is None:
            return "AM1.5G, 1000 W/m2 (bundled workbook)"
        lux = self.spectrum.lux(self.photopic)
        out = f"{self.spectrum.name}, {self.spectrum.total_W_m2():.4g} W/m2"
        # isfinite rather than the lux == lux idiom that was here: it reads as a
        # typo, and it let an infinite value through, which a lux computed from a
        # spectrum with a zero photopic integral can be.
        if math.isfinite(lux) and lux > 0:
            out += f" ({lux:.0f} lx)"
        return out

    def _on_spectrum_changed(self):
        """Rescale the chosen spectrum and recompute against it."""
        name = self.spectrum_combo.currentData()
        if name == "__file__":
            path, _ = QFileDialog.getOpenFileName(
                self, "Load a measured spectrum", "",
                "Spectrum files (*.txt *.csv *.dat *.spd);;All files (*)")
            if not path:
                self._select_spectrum(self.spectrum.name if self.spectrum else "AM1.5G")
                return
            try:
                loaded = spectra.from_file(path)
            except Exception as exc:
                QMessageBox.warning(self, "Could not read that spectrum", str(exc))
                self._select_spectrum(self.spectrum.name if self.spectrum else "AM1.5G")
                return
            self.spectra[loaded.name] = loaded
            self.spectrum_combo.insertItem(
                self.spectrum_combo.count() - 1, loaded.name, loaded.name)
            self._select_spectrum(loaded.name)
            name = loaded.name
        base = self.spectra.get(name)
        if base is None:
            return
        try:
            if self.unit_combo.currentData() == "lux":
                self.spectrum = base.scaled_to_lux(self.intensity_spin.value(),
                                                   self.photopic)
            else:
                self.spectrum = base.scaled_to_W_m2(self.intensity_spin.value())
        except Exception as exc:
            QMessageBox.warning(self, "Cannot set that intensity", str(exc))
            return
        # the thickness sweep integrates its own photocurrent, so it has to be
        # told as well or it would keep answering for the previous illuminant
        if self.spectrum is not None and hasattr(self, "sweep_tab"):
            self.sweep_tab.am15_wl = self.spectrum.wavelength_nm
            self.sweep_tab.am15_irr = self.spectrum.irradiance_mW_cm2_nm
        self.status_label.setText(f"Spectrum: {self.spectrum_summary()}.")
        if self.last_result is not None:
            self.compute()

    def _select_spectrum(self, name):
        position = self.spectrum_combo.findData(name)
        if position >= 0:
            self.spectrum_combo.blockSignals(True)
            self.spectrum_combo.setCurrentIndex(position)
            self.spectrum_combo.blockSignals(False)

    def _on_intensity_unit_changed(self):
        """Restate the value in the new unit rather than reinterpreting it."""
        if self.spectrum is None:
            return
        want_lux = self.unit_combo.currentData() == "lux"
        self.intensity_spin.blockSignals(True)
        if want_lux:
            self.intensity_spin.setRange(0.1, 200000.0)
            self.intensity_spin.setDecimals(0)
            self.intensity_spin.setSuffix("")
            value = self.spectrum.lux(self.photopic)
            self.intensity_spin.setValue(value if math.isfinite(value) else 200.0)
        else:
            self.intensity_spin.setRange(0.001, 100000.0)
            self.intensity_spin.setDecimals(2)
            self.intensity_spin.setValue(self.spectrum.total_W_m2())
        self.intensity_spin.blockSignals(False)
        self._on_spectrum_changed()

    def _redraw_profile(self):
        """
        Draw the generation profile at the wavelengths currently ticked.

        No recompute: run_tmm already returned the profile at every wavelength
        in the range, so choosing which of them to draw is an indexing question and
        the figure can follow the controls immediately.
        """
        if getattr(self, "last_profile", None) is None:
            return
        x, G, lam = self.last_profile
        curves = {}
        for target in self.profile_wl.values():
            idx = int(np.argmin(np.abs(lam - target)))
            curves[f"{lam[idx]:.0f} nm"] = G[idx]
        self.profile_plot.plot(x, curves)

    def _export_notes(self, stack, active, lam, sigma, rough_idx, lc) -> list:
        """
        What the columns were computed for, written into the file header.

        This is where the absorber's material name lives, rather than in a column
        name: it records which material the generic "absorber" columns refer to
        without making those columns rename themselves per stack.
        """
        layers = stack["layers"]
        notes = []
        if getattr(self, "last_spread", None) is not None:
            # first, because it changes what every column below it means
            notes.append(self.last_spread.note())
        notes += [
            "Stack, front to exit: " + " / ".join(
                f"[{i}] {m} {t:g} nm" for i, (m, t) in enumerate(zip(layers, stack["thicknesses"]))),
            f"Absorber: [{active}] {layers[active]}",
            # An exported photocurrent is meaningless without the light it was
            # computed under, and the light is now a choice.
            f"Incident spectrum: {self.spectrum_summary()}",
            f"Wavelength range: {lam.min():.1f} to {lam.max():.1f} nm, "
            f"step {stack['lambdastep']:g} nm",
            "The energy check column is R + T + A and should equal 1 at every point",
        ]
        if self.editor.is_front_glass():
            notes.append(f"Front slab treated incoherently: {stack['dGlassmm']:g} mm")
        if stack.get("isBackGlass"):
            notes.append(f"Back slab treated incoherently: {stack.get('dBackmm', 0.0):g} mm")
        flags = stack.get("incoherentLayers") or []
        inner = [layers[i] for i in range(1, len(layers) - 1)
                 if i < len(flags) and flags[i]]
        if inner:
            notes.append("Incoherent layers inside the stack: " + ", ".join(inner))
        if sigma > 0 and rough_idx is not None and rough_idx + 1 < len(layers):
            notes.append(f"Rough interface: {layers[rough_idx]} - {layers[rough_idx+1]}, "
                         f"sigma = {sigma:g} nm, Lc = {lc:g} nm")
        else:
            notes.append("Rough interface: none, every interface is smooth")
        notes.append(f"Materials file: {self.materials_path}")

        # The optical constants are other people's measurements, and a result
        # computed from them owes those measurements a citation. Putting the
        # references in the file header means whoever opens the export later has
        # them without having to reconstruct which materials were used. Only
        # verified attributions are written: an unverified guess in a header is
        # how a wrong reference ends up in somebody's bibliography.
        if self.sources:
            cites = sources_for(self.sources, layers)
            if cites:
                notes.append(f"Optical constants, {len(cites)} source(s) to cite:")
                for i, s in enumerate(cites, start=1):
                    notes.append(f"  [{i}] {s.plain_reference()}"
                                 + (f" https://doi.org/{s.doi}"
                                    if s.doi and s.doi.lower() not in s.plain_reference().lower()
                                    else ""))
            missing = [m for m in dict.fromkeys(layers)
                       if (source_for(self.sources, m) is not None
                           and not source_for(self.sources, m).citable)]
            if missing:
                notes.append("Materials with no verified published source: "
                             + ", ".join(missing))

        notes.append(provenance.build_line())
        return notes

    def open_export_dialog(self):
        if self.last_result is None or self.last_export_columns is None:
            QMessageBox.information(self, "Compute first", "Click Compute at least once before exporting.")
            return
        dlg = ExportDataDialog(self.last_lam, self.last_export_columns, parent=self,
                               title="Export computed spectra",
                               notes=getattr(self, "last_export_notes", None))
        dlg.exec()

    def open_loss_budget(self):
        """Where the photocurrent goes, itemized per layer."""
        if self.last_result is None or self.last_stack is None:
            QMessageBox.information(self, "Compute first",
                                    "Click Compute at least once before opening the budget.")
            return
        if not self._ensure_current_result("the budget"):
            return
        flux = self.flux_for(self.last_lam)
        dlg = LossBudgetDialog(self.last_result, self.last_stack["layers"],
                               self.last_stack["activeLayer"], flux, self.last_lam,
                               parent=self)
        dlg.exec()

    def _session_has_work(self) -> bool:
        """Whether replacing the session would lose something: a stack changed
        since the window opened, or measurements loaded."""
        if getattr(self.collection_tab, "devices", None):
            return True
        pristine = getattr(self, "_pristine_stack", None)
        return pristine is not None and self.editor.get_stack() != pristine

    def _stack_replaced(self):
        """Bring the tabs that keep their own copy of the stack up to date.

        The IQE tab rebuilds its layer rows when it is shown, so a stack
        replaced while it was the open tab (the example opened from it, or a
        session opened with it in front) kept the previous stack's rows and
        was analyzed with them (Kurt, 2026-11-01)."""
        self.collection_tab.refresh_stack()
        if hasattr(self.fc_tab, "sync_thickness"):
            self.fc_tab.sync_thickness(quiet=True)

    def open_example(self):
        """
        Load the worked example and run it, so the first window a new user sees
        has something in it.

        The device is synthetic on purpose. Nobody has to worry about whose
        measurement it is, and because the collection efficiency was imposed
        rather than measured, the number the analysis returns can be compared
        against the number that went in. The message afterwards says both.
        """
        from tmm.example_device import build_example, example_stack

        # Kurt, 2026-11-01: the example replaced the session without asking.
        if self._session_has_work():
            choice = QMessageBox.question(
                self, i18n.tr("Open example"),
                i18n.tr("The example replaces the current stack and measurements. "
                        "Save the current session first?"),
                QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Discard
                | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Save)
            if choice == QMessageBox.StandardButton.Cancel:
                return
            if choice == QMessageBox.StandardButton.Save and not self.save_project():
                return

        try:
            example = build_example(self.db)
        except Exception as e:
            QMessageBox.critical(self, "Could not build the example", str(e))
            return

        self.editor.set_stack(example_stack())
        self.compute()
        self._stack_replaced()

        self.collection_tab.load_arrays(
            example.label, example.lam_nm, example.eqe, example.reflectance)
        self.tabs.setCurrentWidget(self.collection_tab)
        self._clear_history()
        self._leave_basic_if_needed(i18n.tr("The example"))

        QMessageBox.information(
            self, "Worked example loaded",
            f"A synthetic perovskite cell, glass / ITO / MeO-2PACz / MAPbI₃ "
            f"480 nm / PCBM / BCP / Ag.\n\n"
            f"Its EQE was generated from this stack's own modeled generation "
            f"profile with a collection efficiency of "
            f"fC(x) = {example.true_fc0:.2f} exp(-x / {example.true_L_nm:.0f} nm) "
            f"imposed on it, plus a little noise.\n\n"
            f"So fC(0) is {example.true_fc0:.2f} and dfC/dx at the front face is "
            f"{example.true_fc_slope:.2e} per nm. Press Run analysis on the IQE tab and "
            f"see how close the extraction gets, and whether the true value "
            f"falls inside the uncertainty it reports.")

    def open_dataset_choice(self):
        """
        Price the choice of optical constants for one layer.

        Uses the stack exactly as it stands, so the row marked current in the
        dialog reproduces the number already on screen. That is the point: the
        comparison differs from the user's own result in one input and nothing
        else.
        """
        if self.last_result is None or self.last_stack is None:
            QMessageBox.information(
                self, "Compute first",
                "Click Compute at least once, so there is a result for the "
                "comparison to be made against.")
            return
        stack = self.last_stack
        row = self.editor.table.currentRow()
        if row < 0 or row >= len(stack["layers"]):
            row = stack["activeLayer"]
        flux = self.flux_for(self.last_lam)

        def adopt(name):
            combo = self.editor.table.cellWidget(row, 0)
            if combo is not None:
                combo.setCurrentText(name)

        dlg = DatasetChoiceDialog(
            self.db, stack["layers"], stack["thicknesses"], self.last_lam,
            flux, stack["activeLayer"], row,
            solve_kwargs=self._solve_kwargs_for(stack), sources=self.sources,
            on_apply=adopt, parent=self)
        dlg.exec()

    def _solve_kwargs_for(self, stack) -> dict:
        """The geometry settings compute() used, so a comparison matches it."""
        rough_idx = stack.get("roughInterface")
        sigma = float(stack.get("roughSigma", 0.0)) if rough_idx is not None else 0.0
        return dict(
            n0=1.0,
            is_front_glass=self.editor.is_front_glass(),
            d_front_nm=stack["dGlassmm"] * 1e6,
            is_back_incoherent=bool(stack.get("isBackGlass", False)),
            d_back_nm=stack.get("dBackmm", 0.0) * 1e6,
            sigma=sigma,
            k_interface=rough_idx if sigma > 0 else None,
            Lc=float(stack.get("roughLc", 50.0)),
            incoherent=stack.get("incoherentLayers"),
        )

    def open_thickness_landscape(self):
        """Cost surface of the reflectance fit, over layer thicknesses and roughness.

        This is the view that shows the sigma/thickness trade-off directly, instead
        of leaving it to be inferred from a fit that pinned a parameter at a bound."""
        if self.last_result is None or self.last_stack is None:
            QMessageBox.information(self, "Compute first",
                                    "Click Compute at least once first.")
            return
        QMessageBox.information(
            self, "Open it from the fit dialog",
            "The landscape needs the experimental R or T that the fit targets, so it "
            "is launched from inside 'Fit layer thickness(es) to data...'.")

    @staticmethod
    def _stack_identity(stack):
        """What has to match for a computed result to describe this stack.

        Materials and thicknesses, and the wavelength grid they were solved on.
        Not the roughness or the spread: those are read live by the dialog and
        changing one does not invalidate the optical constants.
        """
        if not stack:
            return None
        return (tuple(stack.get("layers") or ()),
                tuple(float(t) for t in (stack.get("thicknesses") or ())),
                stack.get("lambdaMin"), stack.get("lambdaMax"),
                stack.get("lambdastep"))

    def _ensure_current_result(self, what: str) -> bool:
        """Recompute when the stack has moved on since the last Compute.

        Every dialog here is built from `last_stack`, which is whatever Compute
        last produced. Changing a material and opening one without pressing
        Compute described the previous stack: the old names, the old
        thicknesses and the old layer count, against optical constants that no
        longer belonged to any of them. In the fit dialog that is worse than
        cosmetic, because it writes its answers back into a stack it has
        mislabelled.

        Returns False when there is nothing usable to open with.
        """
        if (self._stack_identity(self.editor.get_stack())
                == self._stack_identity(self.last_stack)):
            return True
        self.compute()
        if self.last_result is None:
            return False
        if (self._stack_identity(self.editor.get_stack())
                != self._stack_identity(self.last_stack)):
            QMessageBox.warning(
                self, "Could not recompute",
                f"The stack has changed since the last Compute and it could not "
                f"be recomputed, so {what} would be set up against the previous "
                f"stack. Fix whatever Compute reported and try again.")
            return False
        return True

    def open_fit_dialog(self):
        """Go to the Fit R / T tab, which is where the thickness fit lives now."""
        if self.last_result is None:
            QMessageBox.information(self, "Compute first", "Click Compute at least once before fitting.")
            return
        self.tabs.setCurrentWidget(self.stack_tabs)
        if self.stack_tabs.currentWidget() is self.fit_page:
            self.fit_page.sync()
        else:
            self.stack_tabs.setCurrentWidget(self.fit_page)

    def apply_fitted_thicknesses(self, fitted: dict[int, float]) -> dict:
        """
        Write fitted layer thicknesses into the stack editor and recompute, so
        the user does not have to retype fit results by hand.

        What comes back is what the editor now holds, layer by layer. Since
        4.73 a thickness cell is a whole number of nanometers, so a fitted
        486.4 is kept as 486, and a caller that remembered the fitted figure
        instead would be showing a thickness nothing is being computed with.
        """
        applied = {}
        for idx, val in fitted.items():
            applied[idx] = self.editor.set_layer_thickness(idx, val)
        self.compute()
        return applied

    def apply_layer_material(self, index: int, material: str,
                             thickness_nm: float | None = None):
        """Put a material, and optionally its fitted thickness, in one layer of
        the stack and recompute: the write-back of the IQE tab's "Try other
        materials" (5.4.16)."""
        self.editor.set_layer_material(index, material)
        if thickness_nm is not None and np.isfinite(thickness_nm):
            self.editor.set_layer_thickness(index, thickness_nm)
        self.compute()

    def apply_fitted_roughness(self, index, sigma_nm: float, lc_nm: float):
        """Publish the roughness a fit used to the Stack definition tab, so the two
        views cannot silently disagree about which interface is rough."""
        self.editor.set_rough_interface(index, sigma_nm, lc_nm)
        self.compute()

    def apply_fitted_spread(self, index, sigma_nm: float):
        """The same for a fitted thickness spread.

        Worth having for the same reason the roughness version is: once the
        spread can be fitted rather than typed, a value that stayed in the fit
        dialog would leave the Stack tab computing with a different film from
        the one the fit just described.
        """
        self.editor.set_thickness_spread(index, sigma_nm)
        self.compute()

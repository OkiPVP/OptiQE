"""
Open every dialog, with real data behind it.

This exists because two shipped builds could not open the bandgap dialog at all.
One called `tauc_bandgap(alpha_window=...)`, a keyword that had been removed when
the Tauc window search was rewritten; the other carried a mathtext label whose
backslash had been eaten, `$(\\x07lpha E)^2$`, which matplotlib refuses to parse.
Both are one-line mistakes and both were invisible, because PyQt does not let an
exception leave a slot: it calls qFatal and the process disappears without a
window, a message or a log line. From the outside it looks like a crash with no
cause.

Nothing in the suite opened a dialog, so nothing could have caught either. The
modules imported cleanly, the physics was tested, and the button was dead.

Each check below constructs a dialog and lets it lay itself out. That is enough:
both failures happened during construction, in the first refresh a dialog does of
its own contents. Where a dialog has a cheap action it is exercised too.

Usage:
    python tests/validate_dialogs.py [log_directory]
"""

import os
import sys
# Advanced mode, as in the other suite tests: without it the mode follows the
# Windows user's saved settings, and a clean clone starts in Basic.
os.environ.setdefault("OPTIQE_SETTINGS_SCOPE", "suite")
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
from PySide6.QtWidgets import QApplication, QLabel

from gui.scroll_guard import install_scroll_guard, install_spin_symbols
from gui.theme import apply_theme

# The measured devices are not distributed with the code. Point OPTIQE_DEVICE_DATA
# at the folder that holds kurt_fc/ and kurt_IQE/; without it the checks that
# need a measurement are skipped and say so.
DEVICE_DATA = Path(os.environ.get("OPTIQE_DEVICE_DATA", "")) if os.environ.get("OPTIQE_DEVICE_DATA") else None
DEFAULT_LOG_DIR = (DEVICE_DATA / "kurt_fc" / "iqe" / "new" if DEVICE_DATA
                   else Path(__file__).resolve().parent / "no_device_data")
MATERIALS = ["GlassSL10ppm", "ITOM", "Meo2PACZ", "FAPI_K", "PCBM (Gevaerts 2011)", "BCP (Liu 2005)", "AgC", "Air"]

_passes = 0
_failures = []


def check(label, ok, detail=""):
    global _passes
    if ok:
        _passes += 1
        print(f"  PASS  {label:<54s} {detail}")
    else:
        _failures.append(label)
        print(f"  FAIL  {label:<54s} {detail}")


def _tagged(root, gid):
    """
    The first line on any live canvas under `root` carrying `gid`.

    With gid None it returns the first line carrying no OptiQE tag at all,
    which is what the restyle has to leave alone: an axes also holds threshold
    rules and measured-point series whose dashes mean something specific.
    """
    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg

    for canvas in root.findChildren(FigureCanvasQTAgg):
        for ax in canvas.figure.get_axes():
            for line in ax.get_lines():
                tag = line.get_gid() or ""
                if (gid is None and not tag.startswith("optiqe:")) or tag == gid:
                    return line
    return None


def _caption_above(box, spin):
    """
    Whether `spin` has a label sitting over it rather than beside it.

    The names used to be to the left of the numbers with the unit spelled into
    each one, which is what made the row wide. Checked geometrically rather than
    by reading the layout, because what matters is where it lands.
    """
    from PySide6.QtWidgets import QLabel

    for label in box.findChildren(QLabel):
        over = (label.geometry().bottom() <= spin.geometry().top()
                and label.geometry().center().x() >= spin.geometry().left()
                and label.geometry().center().x() <= spin.geometry().right())
        if over:
            return True
    return False


def opens(label, build, app):
    """
    Construct one dialog and report whether it survived.

    The exception is caught and printed rather than allowed to escape, so one
    broken dialog does not hide the state of the others.
    """
    try:
        dlg = build()
        app.processEvents()
        dlg.show()
        app.processEvents()
        ok, detail = True, f"{dlg.width()}x{dlg.height()}"
        dlg.close()
        dlg.deleteLater()
        app.processEvents()
    except BaseException as e:
        ok = False
        detail = f"{type(e).__name__}: {e}"
        print(traceback.format_exc())
    check(f"{label} opens", ok, detail)
    return ok


def main():
    log_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_LOG_DIR
    app = QApplication.instance() or QApplication(sys.argv)
    install_scroll_guard(app)
    install_spin_symbols(app)
    apply_theme(app, "light")

    from gui.main_window import MainWindow

    window = MainWindow(screen_scale=0.85, screen_w=1700, screen_h=1000)

    window.editor.load_reference_stack()  # new windows start with Air alone (2026-11-20)
    window.show()
    app.processEvents()
    window.compute()
    app.processEvents()

    tab = window.collection_tab
    window.tabs.setCurrentWidget(tab)
    tab.refresh_stack()
    app.processEvents()

    print("\n=== 1. Dialogs that need no measurement ===\n")

    from gui.export_dialog import ExportDataDialog
    from gui.fit_dialog import FitDialog

    stack = window.editor.get_stack()
    opens("Thickness fit", lambda: FitDialog(
        stack["layers"], stack["thicknesses"], window.last_n, window.last_lam,
        1.0, window.editor.is_front_glass(), stack["dGlassmm"] * 1e6,
        parent=window), app)

    lam = window.last_lam
    opens("Export data", lambda: ExportDataDialog(
        lam, {"Reflectance": window.last_result.R}, parent=window,
        title="Export", notes=["test"]), app)

    print("\n=== 2. Dialogs that need devices ===\n")
    logs = sorted(Path(log_dir).glob("*.log"))
    if not logs:
        # Without devices some actions answer with a message box, which would wait
        # for a click that never comes offscreen. Print it instead of blocking.
        from PySide6.QtWidgets import QMessageBox as _QMB

        def _no_block(answer):
            def show(*args, **kwargs):
                text = [a for a in args if isinstance(a, str)]
                print(f"  [message box, not shown: {text[0][:60] if text else ''}]")
                return answer
            return staticmethod(show)
        for _name in ("information", "warning", "critical"):
            setattr(_QMB, _name, _no_block(_QMB.StandardButton.Ok))
        _QMB.question = _no_block(_QMB.StandardButton.No)
        print(f"  skipped: needs the device logs (set OPTIQE_DEVICE_DATA); no .log files in {log_dir}")
    else:
        tab.load_paths(logs)
        for row in tab.layer_rows:
            row.checkbox.setChecked(row.index == 3)
            if row.index == 3:
                row.min_spin.setValue(300.0)
                row.max_spin.setValue(900.0)
        app.processEvents()
        tab.run_analysis()
        app.processEvents()
        check("the analysis produced results", bool(tab.results),
              f"{len(tab.results)} device(s)")

        devices, model = tab._dialog_inputs()
        check("the tab describes its model", devices is not None)

        from gui.bandgap_dialog import BandgapAlignDialog
        from gui.sigma_scan_dialog import SigmaScanDialog
        from gui.uncertainty_dialog import UncertaintyDialog

        opens("Roughness scan", lambda: SigmaScanDialog(devices, model, parent=window), app)
        opens("Optical-constant uncertainty",
              lambda: UncertaintyDialog(devices, model, parent=window), app)

        # The one that was broken. Constructing it runs the Tauc extraction, the
        # shift solver and the figure, which is where both failures were.
        check("the bandgap button is offered", tab.align_btn.isEnabled())
        ok = opens("Bandgap alignment", lambda: BandgapAlignDialog(
            tab.db, tab._gap_material, tab.results, tab._gap_active,
            on_apply=tab._apply_shifted_material, parent=window), app)

        if ok:
            # and it has to produce an answer, not merely survive
            dlg = BandgapAlignDialog(tab.db, tab._gap_material, tab.results,
                                     tab._gap_active, parent=window)
            app.processEvents()
            check("it solved for a shift", dlg.solution is not None)
            if dlg.solution is not None:
                delta = dlg.solution[3]
                check("the shift is finite and sane", np.isfinite(delta) and abs(delta) < 400,
                      f"{delta:+.2f} nm")
            check("it offers a name for the shifted material",
                  bool(dlg.name_edit.text()), dlg.name_edit.text())
            check("the apply button is enabled", dlg.ok_btn.isEnabled())
            # every Tauc control must re-run the solve without falling over
            for spin, value in ((dlg.onset_spin, 5.0e3),
                                (dlg.start_span_spin, 0.15),
                                (dlg.max_span_spin, 0.5)):
                try:
                    spin.setValue(value)
                    app.processEvents()
                    moved = True
                except BaseException as e:
                    moved = False
                    print(traceback.format_exc())
                check(f"changing {spin.objectName() or 'a Tauc bound'} re-solves", moved)
            # The Tauc gap is an extrapolation, so the summary has to say what it
            # was extrapolated from. Before 4.39 it reported only Eg and R2, and
            # the window it used was 0.014 eV wide without ever saying so.
            summary = dlg.summary.text()
            check("the summary names the fitted window",
                  "fitted over" in summary and "points)" in summary,
                  summary[summary.find("fitted over"):][:52])
            check("an unwarned material shows no warning",
                  "<b>Warning:</b>" not in summary)
            dlg.close()
            dlg.deleteLater()
            app.processEvents()

            # A dataset whose alpha never falls below 3.8e4 /cm has no sub-edge
            # data to anchor a Tauc line, and the dialog must say so rather than
            # quietly returning the number it managed to fit. It was warned
            # until 5.4.9 and is refused now, with the reason.
            # (MAPbI3 (Ball 2015) was this case until 5.4.7 removed it.)
            floored = "CsPbI\u2083 \u03b1-phase on Si (Yuan 2020)"
            check("the floored example is in the workbook", floored in tab.db.names)
            if floored in tab.db.names:
                warned = BandgapAlignDialog(tab.db, floored, tab.results,
                                            tab._gap_active, parent=window)
                app.processEvents()
                text = warned.summary.text()
                check("a floored dataset is refused in the dialog, with the reason",
                      "Could not extract a Tauc gap" in text
                      and "lies beyond the data" in text,
                      text[text.find("</b>") + 4:][:70])
                check("and nothing can be applied from it",
                      not warned.ok_btn.isEnabled())
                warned.close()
                warned.deleteLater()
                app.processEvents()

            # 5.4.9: the three Tauc fits the GUI makes read only measured
            # wavelengths. They used the whole 210-2500 nm grid, where nk()
            # holds a column's edge value, and for InSb (Djurisic 2000), whose
            # data stops at 1238 nm, the IQE tab showed an unwarned 0.395 eV
            # fitted entirely inside that hold.
            absorber = tab._gap_material
            lo, hi = tab.db.coverage_nm(absorber)
            dlg = BandgapAlignDialog(tab.db, absorber, tab.results,
                                     tab._gap_active, parent=window)
            app.processEvents()
            used = dlg.solution[0] if dlg.solution is not None else np.array([np.nan])
            check("the bandgap dialog fits only where the absorber has data",
                  np.nanmin(used) >= lo - 1e-9 and np.nanmax(used) <= hi + 1e-9,
                  f"{np.nanmin(used):.0f} to {np.nanmax(used):.0f} nm, "
                  f"data {lo:.0f} to {hi:.0f} nm")
            dlg.close()
            dlg.deleteLater()
            app.processEvents()

            import tmm.bandgap as bandgap_module
            spans = []
            real_tauc = bandgap_module.tauc_bandgap

            def spy(lam_in, k_in, *args, **kwargs):
                spans.append((float(np.min(lam_in)), float(np.max(lam_in))))
                return real_tauc(lam_in, k_in, *args, **kwargs)

            bandgap_module.tauc_bandgap = spy
            try:
                tab.refresh_gap_readout()
                n_tab = len(spans)
                window.gather_checks()
            finally:
                bandgap_module.tauc_bandgap = real_tauc
            check("the IQE tab's gap and the consistency checks' read it there too",
                  n_tab >= 1 and len(spans) > n_tab
                  and all(a >= lo - 1e-9 and b <= hi + 1e-9 for a, b in spans),
                  f"{len(spans)} fit(s) over "
                  f"{', '.join(f'{a:.0f}-{b:.0f}' for a, b in spans)} nm")

        from gui.landscape_dialog import LandscapeDialog
        check("landscape dialog is importable", LandscapeDialog is not None)

    print("\n=== 2x. The window fits a small screen and the splitter can move ===\n")
    # Reported from a second machine: a third of the left panel hidden and the
    # center handle frozen. One cause. The wavelength picker was a QHBoxLayout,
    # whose minimum width is the sum of its children and cannot be given up, so
    # six checkbox and spin box pairs plus a caption and a button pinned it at
    # 973 px. That became the right pane's minimum, then the window's, 1402 px,
    # wider than a 1366 px laptop screen. The splitter was left 6 px of travel,
    # and setSizes could not give the left panel more than 386 of the 1235 it
    # asked for. Both bars wrap now, so their floor is one item wide.
    from gui.main_window import MainWindow as _MW

    for sw, sh in ((1366, 768), (1280, 720)):
        small = _MW(screen_scale=0.8, screen_w=sw, screen_h=sh)
        small.show()
        app.processEvents()
        check(f"the window fits a {sw}x{sh} screen",
              small.width() <= sw and small.height() <= sh,
              f"{small.width()}x{small.height()}")
        check(f"its layout minimum also fits {sw} px",
              small.minimumSizeHint().width() <= sw,
              f"minimum {small.minimumSizeHint().width()} px")

        sp = small.splitter
        min_l = max(sp.widget(0).minimumSizeHint().width(), sp.widget(0).minimumWidth())
        min_r = max(sp.widget(1).minimumSizeHint().width(), sp.widget(1).minimumWidth())
        slack = sp.width() - min_l - min_r - sp.handleWidth()
        check(f"the splitter has real travel at {sw} px", slack >= 150,
              f"{slack} px of slack")
        check(f"the left panel gets more than its bare minimum at {sw} px",
              sp.sizes()[0] > min_l + 100,
              f"{sp.sizes()[0]} px against a {min_l} px minimum")
        small.close()
        small.deleteLater()
        app.processEvents()

    # --- maximize, restore, maximize ------------------------------------
    # Reported from the second machine: maximized looked right, restoring hid
    # most of the left panel, dragging the handle right hit its limit almost at
    # once, and maximizing again did not bring the panel back. The splitter was
    # placed once on first show and Qt handled every resize after that with the
    # stretch factors. The left pane has factor 0, so growth went entirely to
    # the plots and shrinkage came out of the panel: one restore narrowed it
    # permanently.
    #
    # Since 2026-10-26 a window too narrow for the stack table and 380 px of
    # plot puts the plots under the table instead (Herman: on another laptop the
    # content did not fit the width). The offscreen font is about 1.7 times
    # wider than Segoe UI, so the table asks for about 1070 px here, and the
    # side-by-side cycle is run on a window wide enough for it.
    from PySide6.QtCore import Qt as _Qt
    cyc = _MW(screen_scale=0.8, screen_w=2000, screen_h=1000)
    cyc.show()
    app.processEvents()
    cyc.resize(1092, 614)
    app.processEvents()
    check("a narrow window puts the plots under the stack table",
          cyc.splitter.orientation() == _Qt.Orientation.Vertical,
          f"{cyc.splitter.orientation()}")
    check("and the stack panel then has the whole width",
          cyc.left_scroll.width() >= cyc.splitter.width() - 4,
          f"{cyc.left_scroll.width()} of {cyc.splitter.width()} px")
    cyc.resize(2000, 1000)
    app.processEvents()
    grown = cyc.splitter.sizes()[0]
    check("a wide one puts them back beside it, the panel at its full width",
          cyc.splitter.orientation() == _Qt.Orientation.Horizontal
          and grown >= cyc._left_panel_width() - 5,
          f"{cyc.splitter.orientation()}, {grown} px of {cyc._left_panel_width()}")
    cyc.resize(1092, 614)
    app.processEvents()
    cyc.resize(2000, 1000)
    app.processEvents()
    regrown = cyc.splitter.sizes()[0]
    check("and recovers its width after maximize, restore, maximize",
          regrown >= grown - 5, f"{grown} then {regrown} px")

    # a deliberate drag outranks the automatic placement
    cyc.splitter.setSizes([700, cyc.splitter.width() - 700])
    cyc._on_splitter_moved()
    cyc.resize(1500, 800)
    app.processEvents()
    cyc.resize(2000, 1000)
    app.processEvents()
    check("a manual drag survives a resize",
          abs(cyc.splitter.sizes()[0] - 700) < 40,
          f"user chose 700, got {cyc.splitter.sizes()[0]} back")
    cyc.close()
    cyc.deleteLater()
    app.processEvents()

    # --- 4.44 interface work --------------------------------------------
    from gui.stack_editor import COL_KK, COL_LC, COL_MATERIAL, COL_SIGMA

    tbl = window.editor.table
    check("the roughness parameter columns are hidden until used",
          tbl.isColumnHidden(COL_SIGMA) and tbl.isColumnHidden(COL_LC))
    narrow = sum(tbl.columnWidth(c) for c in range(tbl.columnCount())
                 if not tbl.isColumnHidden(c))
    rough_box = window.editor._rough_box(1)
    rough_box.setChecked(True)
    app.processEvents()
    check("ticking a rough interface reveals them",
          not tbl.isColumnHidden(COL_SIGMA) and not tbl.isColumnHidden(COL_LC))
    wide = sum(tbl.columnWidth(c) for c in range(tbl.columnCount())
               if not tbl.isColumnHidden(c))
    check("and they are worth real width", wide - narrow > 150,
          f"{narrow} px hidden against {wide} px shown")
    rough_box.setChecked(False)
    app.processEvents()
    check("unticking hides them again", tbl.isColumnHidden(COL_SIGMA))

    # 4.53: a material used outside its measured range has its n and k held at
    # the edge value, silently. The consistency panel has always caught it, but
    # only once somebody presses Run. The Data column now says so passively.
    ed = window.editor
    # measured 424-793 nm only, so a 325-850 nm solve holds it at both edges
    ed.add_layer_row("PbI₂ (Frisenda 2017)", 20.0)
    app.processEvents()

    def data_cell(name):
        for r in range(ed.table.rowCount()):
            c = ed.table.cellWidget(r, COL_MATERIAL)
            if c is not None and c.currentText() == name:
                return ed.table.item(r, COL_KK)
        return None

    ed.lam_min_spin.setValue(325); ed.lam_max_spin.setValue(850)
    app.processEvents()
    narrow = data_cell("PbI₂ (Frisenda 2017)")
    check("a material used past its measured range is flagged in the Data column",
          narrow is not None and "held" in narrow.text(), narrow.text() if narrow else "-")
    check("and the tooltip names the range it was actually measured over",
          narrow is not None and "424" in narrow.toolTip() and "793" in narrow.toolTip(),
          narrow.toolTip()[:70] if narrow is not None else "-")
    absorber = data_cell("MAPbI₃ [1.61] (Haddad 2020)")
    check("a material that covers the range is not flagged",
          absorber is not None and "held" not in absorber.text(),
          absorber.text() if absorber else "-")

    # --- copying the stack out ------------------------------------------------
    #
    # What is checked is that the table carries the things a reader needs to
    # judge the stack, not just its shape: the data verdict for every layer, and
    # the roughness of the one rough interface. A paste that lists only names
    # and thicknesses is the thing this tool exists to argue against.
    table = ed.stack_as_table()
    lines = table.splitlines()
    header = lines[0].split("\t")
    check("the copied stack is tab separated with a header row",
          header[0] == "#" and "Material" in header and "d (nm)" in header,
          " | ".join(header))
    check("and names its verdict column the way the table does",
          "Data" in header and "Kramers-Kronig" not in header)
    body = [ln.split("\t") for ln in lines[1:] if ln and ln[0].isdigit()]
    # columns by name: 5.4.7 put Incoherent ahead of Active
    c_active, c_data = header.index("Active"), header.index("Data")
    c_sigma = header.index("sigma (nm)")
    check("every layer of the stack is in it",
          len(body) == ed.table.rowCount(),
          f"{len(body)} rows against {ed.table.rowCount()} layers")
    check("exactly one layer is marked active",
          sum(1 for r in body if r[c_active] == "yes") == 1)
    check("every layer carries a data verdict",
          all(r[c_data].strip() for r in body),
          "; ".join(f"{r[1][:18]}={r[c_data]}" for r in body[:3]))
    check("the front and exit layers are named, not given a number",
          body[0][2] in ("incoherent", "semi-infinite")
          and body[-1][2] == "semi-infinite",
          f"{body[0][2]!r} and {body[-1][2]!r}")
    check("the wavelength grid is stated under the table",
          any(ln.startswith("Wavelengths\t") for ln in lines))
    rough_idx, sigma, _lc = ed.rough_interface()
    if rough_idx is not None:
        check("the rough interface carries its sigma, and only that row does",
              body[rough_idx][c_sigma] and sum(1 for r in body if r[c_sigma]) == 1,
              f"row {rough_idx} has sigma {body[rough_idx][c_sigma]}")

    # --- the per-layer thickness spread ---------------------------------------
    #
    # The cap is the part worth testing. A spread is a fraction of the layer's
    # own thickness, so it cannot be a fixed number in a spin box: editing the
    # thickness has to move the ceiling with it, or the stack quietly carries a
    # sigma that is no longer 10% of anything.
    from gui.stack_editor import COL_D as _COL_D, COL_SD, MAX_SPREAD_FRACTION
    n_rows = ed.table.rowCount()
    interior = next(r for r in range(1, n_rows - 1)
                    if ed.table.cellWidget(r, _COL_D).value() > 0)
    check("no layer carries a spread to begin with",
          ed.thickness_spread() == (None, 0.0), str(ed.thickness_spread()))
    check("and the sigma column is hidden until one does",
          ed.table.isColumnHidden(COL_SD))

    ed._spread_box(interior).setChecked(True)
    d = ed.table.cellWidget(interior, _COL_D).value()
    sd = ed.table.cellWidget(interior, COL_SD)
    check("ticking a layer reveals the sigma column",
          not ed.table.isColumnHidden(COL_SD))
    check("and caps sigma at a tenth of that layer's own thickness",
          abs(sd.maximum() - np.floor(MAX_SPREAD_FRACTION * d)) < 1e-9,
          f"max {sd.maximum():.4g} against {np.floor(MAX_SPREAD_FRACTION * d):.4g}")
    sd.setValue(d)                       # ask for 100%, far over the cap
    check("a sigma over the cap is held at it, not accepted",
          abs(sd.value() - np.floor(MAX_SPREAD_FRACTION * d)) < 1e-9,
          f"asked {d:.4g}, got {sd.value():.4g}")
    ed.table.cellWidget(interior, _COL_D).setValue(d / 2.0)
    check("halving the thickness halves the ceiling and pulls sigma down with it",
          abs(sd.value() - np.floor(MAX_SPREAD_FRACTION * d / 2.0)) < 1e-9,
          f"sigma now {sd.value():.4g}")
    ed.table.cellWidget(interior, _COL_D).setValue(d)

    check("the front and exit layers cannot carry a spread",
          not ed._spread_box(0).isEnabled()
          and not ed._spread_box(n_rows - 1).isEnabled())

    other = next(r for r in range(1, n_rows - 1)
                 if r != interior
                 # whole nm from 5.15: a layer under 1/MAX nm has no spread to set
                 and MAX_SPREAD_FRACTION * ed.table.cellWidget(r, _COL_D).value() >= 1)
    ed._spread_box(other).setChecked(True)
    check("only one layer at a time carries a spread",
          ed.thickness_spread()[0] == other
          and not ed._spread_box(interior).isChecked(),
          f"spread on layer {ed.thickness_spread()[0]}")

    ed.table.cellWidget(other, COL_SD).setValue(
        MAX_SPREAD_FRACTION * ed.table.cellWidget(other, _COL_D).value())
    saved = ed.get_stack()
    check("the spread is saved with the stack",
          saved["spreadLayer"] == other and saved["spreadSigma"] > 0,
          f"layer {saved['spreadLayer']}, sigma {saved['spreadSigma']:.4g}")
    ed.set_stack(saved)
    check("and comes back on reload",
          ed.thickness_spread()[0] == other
          and abs(ed.thickness_spread()[1] - saved["spreadSigma"]) < 1e-9,
          str(ed.thickness_spread()))
    ed._spread_box(other).setChecked(False)

    # widening the range past where the data stops has to flag it too
    ed.lam_max_spin.setValue(1200)
    app.processEvents()
    absorber = data_cell("MAPbI₃ [1.61] (Haddad 2020)")
    check("widening the computed range past the data flags it immediately",
          absorber is not None and "held" in absorber.text(),
          absorber.text() if absorber else "-")
    air = data_cell("Air")
    check("but a constant medium is never flagged, holding a constant is exact",
          air is not None and "held" not in air.text(), air.text() if air else "-")
    ed.lam_max_spin.setValue(850)
    app.processEvents()

    # 4.51: loading a stack that carries a rough interface used to raise
    # "'QWidget' object has no attribute 'setChecked'", because the cell holds a
    # container that centers the checkbox rather than the checkbox itself. The
    # dialog was the visible half; the silent half was that the exception left
    # set_stack early, so the interface was never applied and the stack computed
    # as if it were smooth.
    saved = window.editor.get_stack()
    saved["roughInterface"] = 1
    # 5.15: row 2 of the example is a 3 nm layer, so 12 nm of roughness under
    # it is admitted only as a conformal coating
    saved["roughConformal"] = True
    saved["roughSigma"] = 12.0
    saved["roughLc"] = 60.0
    raised = ""
    try:
        window.editor.set_stack(saved)
    except Exception as exc:
        raised = f"{type(exc).__name__}: {exc}"
    app.processEvents()
    check("loading a stack with a rough interface raises nothing", not raised,
          raised or "no exception")
    reloaded = window.editor._rough_box(1)
    check("and the interface it was saved with is actually applied",
          reloaded is not None and reloaded.isChecked(),
          f"row 1 ticked: {reloaded is not None and reloaded.isChecked()}")
    check("with the sigma it was saved with",
          abs(window.editor.get_stack().get("roughSigma", 0.0) - 12.0) < 1e-9,
          f"sigma {window.editor.get_stack().get('roughSigma')}")

    # 4.73: roughness and correlation length are whole nanometers. A project
    # written by an earlier version can hold a fraction, and the rule is the
    # one the millimeter store follows: what is kept is what is shown, because
    # a box reading 13 over a model using 12.5 is worse than either figure.
    saved["roughSigma"] = 12.5
    saved["roughLc"] = 60.4
    window.editor.set_stack(saved)
    app.processEvents()
    back = window.editor.get_stack()
    shown = window.editor.table.cellWidget(1, COL_SIGMA)
    check("an older project's fractional sigma is rounded, not kept in secret",
          abs(back["roughSigma"] - 13.0) < 1e-9
          and abs(back["roughSigma"] - shown.value()) < 1e-9
          and abs(back["roughLc"] - 60.0) < 1e-9,
          f"sigma {back['roughSigma']} shown {shown.value()}, "
          f"Lc {back['roughLc']}")
    saved["roughSigma"] = 12.0
    saved["roughLc"] = 60.0
    window.editor.set_stack(saved)
    app.processEvents()
    reloaded = window.editor._rough_box(1)
    reloaded.setChecked(False)
    app.processEvents()
    # The figure is font dependent and this suite runs on whatever the
    # offscreen platform falls back to, which is wider than the interface font.
    # On Segoe UI the same table is 787 px; the ceiling is set above the
    # fallback so the check is about the columns and not about the font. It
    # rose from 1000 in 4.70, when the thickness column gained room for a
    # slab's millimeters, and fell again in 4.73 with the decimals: 1045 to
    # 1008 on the fallback font, so the ceiling came down with it. 5.4.7 added
    # the Incoh. column, one check box wide: 1034 on the fallback font. 5.4.11
    # sized the Data column for "Inconsistent" rather than "Very good": 1073.
    check("the table's natural width fell with them",
          window.editor.natural_width() < 1090,
          f"{window.editor.natural_width()} px")

    # the material dropdown is searchable by any part of a name, which is what a
    # prefix search cannot do: "4AMP" and "Song" are both mid-name.
    combo = tbl.cellWidget(0, 0)
    for probe, want in (("4amp", "4AMP"), ("song", "Song"), ("agbi", "AgBi")):
        combo._search = probe
        row = combo._jump()
        hit = combo.itemText(row) if row >= 0 else ""
        check(f"typing {probe!r} in the material list finds a match",
              row >= 0 and want.lower() in hit.lower(),
              f"{hit[:44]} ({combo._matches()} matches)")
    combo._search = "perovskite absorbers"
    check("a shelf heading is never selected by the search",
          combo._jump() < 0, "headings stay inert")
    combo._search = "zzzznotamaterial"
    check("an unmatched fragment selects nothing", combo._jump() < 0)
    combo._clear_search()

    # This used to assert the literal "178 materials", which made every addition
    # to the library a test failure and said nothing about whether the label was
    # correct. What matters is that the number shown is the number the database
    # actually holds, so it is read from the database rather than written down.
    check("the toolbar shows the material count",
          f"{len(window.db.names)} materials" in window.materials_label.text(),
          f"{window.materials_label.text()} against a database of "
          f"{len(window.db.names)}")

    # the specific widget that caused it
    picker_min = window.profile_wl.minimumSizeHint().width()
    check("the wavelength picker does not impose a wide floor",
          picker_min < 400, f"{picker_min} px")

    print("\n=== 2y. A stack file's material names are resolved, not guessed ===\n")
    # The bug this replaces: an incoming name that the dropdown did not contain
    # left the combo where fill_material_combo parked it, which is the first
    # entry of the first shelf, Air. A stack written before the 4.11 and 4.30
    # renames named four materials by their old names and loaded as four Air
    # layers, absorber included. Everything downstream then ran on Air: k = 0,
    # alpha = 0, fC(0) nan, and the solve still produced a plausible R and T.
    editor = window.editor
    legacy = {
        "layers": ["GlassSL10ppm", "ITOM", "Meo2PACZ", "FAPI_K",
                   "PCBM (Gevaerts 2011)", "BCP (Liu 2005)", "AgC", "Air"],
        "thicknesses": [0, 130, 3, 600, 20, 5, 80, 0], "activeLayer": 3,
        "lambdaMin": 325, "lambdaMax": 850, "lambdastep": 1.0, "dGlassmm": 1.1,
    }
    editor.set_stack(legacy)
    app.processEvents()
    loaded = editor.get_stack()["layers"]
    check("no layer of a legacy-named stack falls back to Air",
          loaded.count("Air") == 1, f"{loaded.count('Air')} Air layer(s): {loaded}")
    check("every legacy name resolves to its current material",
          all(editor.resolve_name(old_name) == got
              for old_name, got in zip(legacy["layers"], loaded)),
          str(loaded[:4]))
    check("the absorber is a real absorber, not the ambient",
          "FAPbI" in loaded[3], loaded[3])
    check("a fully resolvable stack reports nothing unresolved",
          editor.unresolved_layers() == {}, str(editor.unresolved_layers()))
    check("and compute stays available", editor.compute_btn.isEnabled())

    # a name that is neither current nor an alias must be refused, not replaced
    bad = dict(legacy)
    bad["layers"] = list(legacy["layers"])
    bad["layers"][1] = "NotAMaterial"
    editor.set_stack(bad)
    app.processEvents()
    missing = editor.unresolved_layers()
    check("an unknown material is reported rather than substituted",
          missing == {1: "NotAMaterial"}, str(missing))
    cell = editor.table.item(1, COL_KK)
    check("its row is marked in the Data column",
          cell is not None and cell.text() == "not found",
          cell.text() if cell is not None else "no cell")
    check("compute is refused while a layer is unresolved",
          not editor.compute_btn.isEnabled())
    fixed = editor.set_layer_material(1, "ITOM")
    app.processEvents()
    check("choosing a material for that row clears the flag",
          fixed and editor.unresolved_layers() == {}, str(editor.unresolved_layers()))
    check("and compute comes back", editor.compute_btn.isEnabled())
    editor.set_stack(legacy)
    app.processEvents()

    print("\n=== 2z. Parasitic-absorption shading ===\n")
    canvas = tab.plot.canvas
    # 5.16: the control is A_par/A_act and doubles as the strong-window limit (10%)
    check("the threshold control defaults to 10%", tab.shade_spin.value() == 10.0,
          f"{tab.shade_spin.value()} %")
    check("and is on by default", tab.shade_check.isChecked())
    check("it is reported as a fraction, not a percent",
          abs(tab.parasitic_threshold() - 0.10) < 1e-12,
          f"{tab.parasitic_threshold()}")

    if not logs:
        print("  skipped: needs the device logs (set OPTIQE_DEVICE_DATA)")
    else:
        # Counted by gid rather than by patch: the panels also carry a band marking
        # the window each fit used, which is a different statement and must not be
        # removed when the parasitic shading is turned off.
        def bands(ax, kind="parasitic"):
            return [p for p in ax.patches if p.get_gid() == kind]

        tab._redraw_plot()
        app.processEvents()
        shaded = [len(bands(ax)) for ax in canvas._all_axes]
        # 5.16: only the two strong-absorption panels (bottom row) are shaded
        check("the two strong-absorption panels carry the band, the others none",
              shaded[-2:] == [n for n in shaded[-2:] if n > 0] and not any(shaded[:-2]),
              str(shaded))

        tab.shade_check.setChecked(False)
        app.processEvents()
        check("unticking removes it from every panel",
              all(not bands(ax) for ax in canvas._all_axes),
              str([len(bands(ax)) for ax in canvas._all_axes]))
        check("and the threshold reads as None", tab.parasitic_threshold() is None)
        check("but the fit-window band stays, since it says something else",
              any(bands(ax, "fit-window") for ax in canvas._all_axes),
              str([len(bands(ax, "fit-window")) for ax in canvas._all_axes]))

        # raising the threshold must never shade MORE
        tab.shade_check.setChecked(True)
        tab.shade_spin.setValue(3.0)
        app.processEvents()
        low = sum(p.get_width() for p in bands(canvas.ax_strong))
        tab.shade_spin.setValue(25.0)
        app.processEvents()
        high = sum(p.get_width() for p in bands(canvas.ax_strong))
        check("a higher threshold shades no more than a lower one", high <= low + 1e-9,
              f"3% covers {low:.1f}, 25% covers {high:.1f} (x units)")
        tab.shade_spin.setValue(3.0)
        app.processEvents()

        # the control is cosmetic: it must not move a fitted number
        before = [(r.strong.fc0, r.thickness_nm) for r in tab.results]
        tab.shade_spin.setValue(12.0)
        app.processEvents()
        after = [(r.strong.fc0, r.thickness_nm) for r in tab.results]
        check("changing it re-fits nothing", before == after)
        tab.shade_spin.setValue(3.0)
        app.processEvents()

    print("\n=== 2z2. What the strong-absorption panels show about their fit ===\n")
    if not logs:
        print("  skipped: needs the device logs (set OPTIQE_DEVICE_DATA)")
    else:

        # A fit window set by hand sits outside the searched bounds, and the line
        # used to be drawn from 0 to d/3 whatever the window was, so a window of
        # 210 to 250 nm on a 637 nm absorber got a line that stopped at 212 and
        # never crossed the points it describes.
        tab.auto_ranges_check.setChecked(False)
        lo_s, hi_s, _l, _d = tab.range_inputs["strong"]
        lo_s.setValue(210.0)
        hi_s.setValue(250.0)
        tab.run_analysis()
        app.processEvents()
        used = tab.results[0].strong.window_nm
        check("a hand-set strong window is the window that was fitted",
              # ends at 236 nm since the FAPbI3 (Ndione 2016) n,k figure trace of
              # 2026-12-06: its 1/alpha has no point between 236.3 and 253.1 nm
              # (checked 2026-12-07); the 11-28 data reached 248 nm
              used is not None and 205.0 <= used[0] <= 215.0 and 230.0 <= used[1] <= 250.0,
              str(used))
        reach = max((float(np.nanmax(ln.get_xdata())) for ln in canvas.ax_strong.lines
                     if len(ln.get_xdata())), default=0.0)
        check("and the fit line is drawn as far as that window",
              reach >= used[1] - 1e-6,
              f"line reaches {reach:.0f} nm, window ends {used[1]:.0f} nm")
        solid = [ln for ln in canvas.ax_strong.lines
                 if ln.get_linestyle() == "-" and ln.get_linewidth() >= 2.5]
        check("the stretch that was fitted is drawn solid over the extrapolation",
              bool(solid), f"{len(solid)} solid segment(s)")
        check("and the window is marked on the panel",
              any(p.get_gid() == "fit-window" for p in canvas.ax_strong.patches),
              str(len([p for p in canvas.ax_strong.patches
                       if p.get_gid() == "fit-window"])))
        labels = [t.get_text() for t in canvas.ax_strong.get_xticklabels()
                  if t.get_visible()]
        check("the vs-alpha panel keeps its x tick labels",
              any(t.strip() for t in labels), f"{len(labels)} labels")

        # A moment window with nothing in it must say so, not blame the stack for
        # having no generation profile when the panel is full of points.
        tab.range_inputs["moment"][0].setValue(245.0)
        tab.range_inputs["moment"][1].setValue(250.0)
        tab.run_analysis()
        app.processEvents()
        moment = tab.results[0].strong_moment
        check("an empty hand-set moment window reports what it found",
              moment is not None and "point" in (moment.message or ""),
              (moment.message if moment is not None else "no fit object"))
        title = canvas.ax_moment.get_title()
        check("and the panel says that rather than 'no generation profile'",
              "generation profile" not in title, title[:70])
        tab.range_inputs["moment"][0].setValue(0.0)
        tab.range_inputs["moment"][1].setValue(0.0)
        tab.auto_ranges_check.setChecked(True)
        tab.run_analysis()
        app.processEvents()

    print("\n=== 2z3. The Urbach window is typed in eV ===\n")
    lo_u, hi_u, label_u, _dash_u = tab.range_inputs["urbach"]
    check("the box asks for eV, which is the axis its panel is drawn on",
          lo_u.suffix().strip() == "eV" and "E" in label_u.text(),
          f"{label_u.text()} {lo_u.suffix()}")
    check("and it has the decimals an eV window needs",
          lo_u.decimals() >= 3, f"{lo_u.decimals()} decimals")
    tab.auto_ranges_check.setChecked(False)
    lo_u.setValue(1.45)
    hi_u.setValue(1.60)
    got = tab.fit_windows().get("urbach")
    want = (1239.84193 / 1.60, 1239.84193 / 1.45)
    check("the analysis receives it as the wavelengths it works in, ends swapped",
          got is not None and abs(got[0] - want[0]) < 1e-6
          and abs(got[1] - want[1]) < 1e-6,
          f"{got[0]:.2f}-{got[1]:.2f} nm" if got else "nothing")
    tab._apply_range_settings({"auto": False,
                               "values": {"urbach": [775.0, 855.0]}})
    check("a project saved when the box held nm reopens in eV",
          1.4 < lo_u.value() < 1.7 and 1.4 < hi_u.value() < 1.7,
          f"{lo_u.value():.3f}-{hi_u.value():.3f} eV")
    # Leave the tab as it was found: a later section checks that an untouched
    # set of boxes is not read as an instruction, and it shares this tab.
    for widgets in tab.range_inputs.values():
        widgets[0].setValue(0.0)
        widgets[1].setValue(0.0)
    tab.auto_ranges_check.setChecked(True)
    if logs:
        tab.run_analysis()
        app.processEvents()

    print("\n=== 2z4. Project files are .oqe, and .tmmproj still opens ===\n")
    import tempfile as _tempfile
    from tmm import project as _project

    check("a new project is saved as .oqe", _project.EXTENSION == ".oqe",
          _project.EXTENSION)
    check("and the open dialog still offers the old extension",
          ".tmmproj" in _project.OPEN_FILTER, _project.OPEN_FILTER)
    check("a name typed without one gets it",
          _project.with_extension("run3") == "run3.oqe",
          _project.with_extension("run3"))
    check("a name carrying a number keeps all of it",
          _project.with_extension("MAPI 1.5 um") == "MAPI 1.5 um.oqe",
          _project.with_extension("MAPI 1.5 um"))
    check("and a name that already ends in one is left alone",
          _project.with_extension("old.tmmproj") == "old.tmmproj"
          and _project.with_extension("x.json") == "x.json",
          f'{_project.with_extension("old.tmmproj")}, {_project.with_extension("x.json")}')

    _tmp = Path(_tempfile.mkdtemp())
    _stack = window.editor.get_stack()
    for _name in ("new.oqe", "old.tmmproj"):
        _path = _tmp / _name
        _project.save_project(str(_path), stack=_stack,
                              materials={"path": str(window.materials_path)})
        _back = _project.load_project(str(_path))
        check(f"a project written as {_name} reopens with its stack",
              _back["stack"]["layers"] == _stack["layers"],
              f"{len(_back['stack']['layers'])} layer(s)")

    print("\n=== 2z5. The stack settings box is the size of its contents ===\n")

    # It used to be given every spare pixel the panel had: twelve-pixel captions
    # sat in sixty-six-pixel rows, three rows of them, and the box read as mostly
    # air while the layer table went short.
    box = window.editor.form_box
    check("the settings box asks for no more height than it needs",
          box.height() <= box.sizeHint().height() + 2,
          f"{box.height()} px against a hint of {box.sizeHint().height()}")
    captions = [l for l in box.findChildren(QLabel) if l.property("captionScale")]
    check("and its captions are the height of their text",
          captions and all(l.height() <= l.sizeHint().height() + 2 for l in captions),
          f"{captions[0].height()} px for {captions[0].sizeHint().height()} px of text"
          if captions else "no captions")
    check("so the spare height goes to the layer table",
          window.editor.table.height() > 2 * box.height(),
          f"table {window.editor.table.height()} px, settings {box.height()} px")

    print("\n=== 2z6. The text size control ===\n")

    def measured():
        app.processEvents()
        return dict(point=QApplication.font().pointSize(),
                    spin=window.editor.lam_min_spin.maximumWidth(),
                    column=window.editor.table.horizontalHeader().sectionSize(1),
                    caption=captions[0].font().pointSizeF() if captions else 0.0,
                    plot=__import__("matplotlib").rcParams["axes.labelsize"])

    normal = measured()
    check("the toolbar offers Normal and Large",
          [window.font_combo.itemData(i) for i in range(window.font_combo.count())]
          == ["normal", "large"],
          ", ".join(window.font_combo.itemText(i)
                    for i in range(window.font_combo.count())))
    check("and opens on the size the window was laid out at",
          window.font_combo.currentData() == "normal" and normal["point"] == 10,
          f"{window.font_combo.currentText()}, {normal['point']} pt")

    window.font_combo.setCurrentIndex(window.font_combo.findData("large"))
    large = measured()
    check("Large is a larger interface font", large["point"] > normal["point"],
          f"{normal['point']} pt to {large['point']} pt")
    check("the figures follow it", large["plot"] > normal["plot"],
          f"{normal['plot']} to {large['plot']} pt axis labels")
    check("the settings boxes are re-measured, not clipped",
          large["spin"] > normal["spin"],
          f"{normal['spin']} px to {large['spin']} px")
    check("and so are the table columns",
          large["column"] > normal["column"],
          f"{normal['column']} px to {large['column']} px")
    check("the captions scale with it rather than staying pinned",
          large["caption"] > normal["caption"],
          f"{normal['caption']:.1f} pt to {large['caption']:.1f} pt")

    # A theme is a different preference and must not reset this one.
    window.theme_combo.setCurrentIndex(window.theme_combo.findData("dark"))
    app.processEvents()
    check("changing the theme leaves the text size alone",
          QApplication.font().pointSize() == large["point"],
          f"{QApplication.font().pointSize()} pt")
    window.theme_combo.setCurrentIndex(window.theme_combo.findData("light"))
    window.font_combo.setCurrentIndex(window.font_combo.findData("normal"))
    back = measured()
    check("and going back to Normal restores what was measured before",
          back["point"] == normal["point"] and abs(back["spin"] - normal["spin"]) <= 2,
          f"{back['point']} pt, {back['spin']} px")

    print("\n=== 2a. The fC(x) constraint tick box ===\n")
    fc_tab = window.fc_tab
    window.tabs.setCurrentWidget(fc_tab)
    # 5.15: the tab opens on the canonical forms; the constraint and the
    # velocity models this block exercises are behind Advanced
    fc_tab.advanced_check.setChecked(True)
    fc_tab.load_devices()
    app.processEvents()
    if logs:
        check("the fC tab loaded the measurements", bool(fc_tab.devices),
              f"{len(fc_tab.devices)} device(s)")

    if fc_tab.devices:
        fc_tab.constrain_check.setChecked(True)
        app.processEvents()
        con, note = fc_tab._constraint()
        check("a constraint is built from the IQE tab", con is not None,
              note[:70] if note else "")
        if con is not None:
            check("it uses the slope against the generation moment",
                  "⟨x⟩" in note)
            check("the slope carries an error bar",
                  con.fc_prime_sigma > 0,
                  f"{con.fc_prime_per_nm:.2e} +/- {con.fc_prime_sigma:.1e} /nm")
            check("weighted is the default mode", con.mode == "weighted")
            # an unresolved slope must be reported as such rather than hidden
            check("resolution is reported either way",
                  isinstance(con.resolved, bool),
                  f"resolved={con.resolved}")

        # 5.6: on an ambipolar model the constraint leaves La as the only free
        # parameter, every Fit box grayed, and the user's own ticks come back
        # when it is lifted
        fc_tab.constrain_check.setChecked(False)
        fc_tab.cell_combo.setCurrentIndex(fc_tab.cell_combo.findData("single_ambipolar"))
        for i in range(fc_tab.model_combo.count()):
            if fc_tab.model_combo.itemData(i) == "ambipolar_back":
                fc_tab.model_combo.setCurrentIndex(i)
                break
        app.processEvents()
        for key in fc_tab.rows:
            fc_tab.rows[key].fit.setChecked(key in ("Sext", "Sb"))
        app.processEvents()
        fc_tab.constrain_check.setChecked(True)
        app.processEvents()
        rows = fc_tab.rows
        check("with the constraint on, every Fit box is grayed",
              all(not r.fit.isEnabled() for r in rows.values()))
        check("La is the one that shows ticked",
              [k for k, r in rows.items() if r.fit.isChecked()] == ["La"]
              and fc_tab._free_keys() == ["La"])
        check("only La's bracket stays editable",
              rows["La"].lo.isEnabled() and rows["La"].hi.isEnabled()
              and not any(r.lo.isEnabled() or r.hi.isEnabled()
                          for k, r in rows.items() if k != "La"))
        check("and the fit wavelength range is still editable",
              fc_tab.lam_min.isEnabled() and fc_tab.lam_max.isEnabled())
        check("the weighted/hard choice is grayed too, nothing to weigh",
              not fc_tab.constrain_mode.isEnabled())
        check("and every grayed control says why",
              all("Grayed" in r.fit.toolTip() for r in rows.values())
              and fc_tab.constrain_mode.toolTip().startswith("Grayed"))
        check("the fit button is live with La alone", fc_tab.fit_btn.isEnabled())
        check("a saved project keeps the user's own ticks, not 'La only'",
              sorted(fc_tab.settings()["free"]) == ["Sb", "Sext"],
              str(fc_tab.settings()["free"]))
        fc_tab.run_fit()
        app.processEvents()
        fit = fc_tab.last_fit
        check("the fit ran through the measured pair",
              fit is not None and fit.constraint_mode == "pair"
              and fit.free_keys == ["La"],
              "" if fit is None else f"La {fit.values['La'] * 1e7:.0f} nm, "
              f"RMSE {fit.rmse:.4f}")
        fc_tab.constrain_check.setChecked(False)
        app.processEvents()
        check("unticking gives the Fit boxes back, with the ticks the user left",
              all(r.fit.isEnabled() for r in rows.values())
              and sorted(k for k, r in rows.items() if r.fit.isChecked())
              == ["Sb", "Sext"] and fc_tab.constrain_mode.isEnabled())

        # the older constraint is unchanged for a model that is not ambipolar
        fc_tab.cell_combo.setCurrentIndex(fc_tab.cell_combo.findData("single_diffusion"))
        app.processEvents()
        fc_tab.constrain_check.setChecked(True)
        app.processEvents()
        check("a model that is not ambipolar keeps its own Fit boxes",
              any(r.fit.isEnabled() for r in fc_tab.rows.values())
              and fc_tab.constrain_mode.isEnabled())
        fc_tab.constrain_check.setChecked(False)
        app.processEvents()

        fc_tab.constrain_check.setChecked(False)
        app.processEvents()
        con_off, _ = fc_tab._constraint()
        check("unticking removes the constraint entirely", con_off is None)

    print("\n=== 2b. The n,k extraction tab, end to end ===\n")
    nk_tab = window.nk_extract_tab
    # 5.4.7: a window from the toolbar's "n,k tools" menu, not a tab
    check("n,k tools is no longer a tab",
          window.tabs.indexOf(window.nk_tabs) == -1)
    window.act_nk_rt.trigger()
    app.processEvents()
    check("its menu opens the window on the R and T page",
          window.nk_window.isVisible() and window.nk_tabs.currentWidget() is nk_tab)
    window.act_nk_kk.trigger()
    app.processEvents()
    check("and on the Kramers-Kronig page",
          window.nk_tabs.currentWidget() is window.kk_tab)
    # 5.4.8: a database material is transformed over its own measured range.
    # The page used the whole 210-2500 nm grid, and nk() holds a column's edge
    # value beyond its data, so ITO (Minenkov 2024), which stops at 1688 nm,
    # was transformed with a k held at 1.75 out to 2500 nm.
    kk = window.kk_tab
    ito = window.db.resolve("ITOM")
    kk.radio_material.setChecked(True)
    kk.material_combo.setCurrentIndex(kk.material_combo.findText(ito))
    kk.compute()
    app.processEvents()
    lo, hi = window.db.coverage_nm(ito)
    got = kk.result.lambda_nm if kk.result is not None else np.array([np.nan])
    check("a database material is transformed only where it has data",
          np.nanmin(got) >= lo - 1e-9 and np.nanmax(got) <= hi + 1e-9,
          f"{np.nanmin(got):.0f} to {np.nanmax(got):.0f} nm, data {lo:.0f} to {hi:.0f} nm")
    window.open_nk_window("rt")
    app.processEvents()

    # Feed it a film it has never seen, built from the forward model itself, so
    # the whole GUI path is exercised on data whose answer is known. Anything
    # wrong in the wiring between the widgets and ExtractionConfig shows up as a
    # thickness that is not 127 nm.
    from tmm.io_utils import Spectrum
    from tmm.nk_extract import ExtractionConfig, forward
    from tmm.oscillator import DrudeTerm, OscillatorModel, TaucLorentzTerm

    lam_syn = np.arange(340.0, 1001.0, 2.0)
    truth = OscillatorModel(eps_inf=3.1,
                            tauc_lorentz=[TaucLorentzTerm(95.0, 4.55, 1.05, 3.52)],
                            drude=DrudeTerm(1.62, 0.16))
    syn_cfg = ExtractionConfig(r_geometry="front", t_reference="absolute",
                               illumination="film")
    R_syn, T_syn = forward(truth, 127.0, window.db, syn_cfg, lam_syn)
    nk_tab.r_spectrum = Spectrum(x=lam_syn, y=R_syn, column_name="R", source="synthetic")
    nk_tab.t_spectrum = Spectrum(x=lam_syn, y=T_syn, column_name="T", source="synthetic")
    # The substrate has to be the one the data was built with. Getting it wrong
    # is not harmless: GlassC in place of GlassSL10ppm moves the fitted
    # thickness by 1.8 nm and leaves 0.7 pp of residual, which is the same size
    # as the difference between competing published datasets.
    nk_tab.substrate_combo.setCurrentText("Glass [soda-lime, 10 ppm Fe] (Vogt 2016)")
    nk_tab.substrate_mm.setValue(1.10)
    nk_tab.d_spin.setValue(120.0)
    nk_tab.d_free.setChecked(True)
    nk_tab.n_draws.setValue(0)
    nk_tab.r_geometry.setCurrentIndex(0)
    nk_tab.t_reference.setCurrentIndex(0)
    nk_tab.illumination.setCurrentIndex(0)
    nk_tab.run()
    app.processEvents()

    res = nk_tab.result
    check("the tab produced a result", res is not None)
    if res is not None:
        check("thickness recovered through the GUI path",
              abs(res.thickness_nm - 127.0) < 1.0, f"{res.thickness_nm:.2f} nm")
        check("the residual reached the noise floor", res.r_rmse < 1e-3,
              f"R RMSE {100*res.r_rmse:.4f} pp")
        check("the band table was filled", nk_tab.table.rowCount() >= 4,
              f"{nk_tab.table.rowCount()} rows")
        check("output buttons became available",
              nk_tab.add_btn.isEnabled() and nk_tab.export_btn.isEnabled())

    # the geometry guard has to fire on a curve that cannot be a total reflectance
    nk_tab.r_geometry.setCurrentIndex(1)
    nk_tab._maybe_warn_geometry()
    check("the reflectance-geometry guard warns",
          "front-surface" in nk_tab.status_label.text(),
          nk_tab.status_label.text()[:60])
    nk_tab.r_geometry.setCurrentIndex(0)

    print("\n=== 3. No mathtext label is malformed ===\n")
    # The corrupted label only failed when that figure was drawn. Rendering every
    # canvas class once is cheaper than reaching every dialog that owns one.
    import gui.plot_canvas as pc
    bad = []
    for name in dir(pc):
        obj = getattr(pc, name)
        if isinstance(obj, type) and issubclass(obj, pc.FigureCanvasQTAgg) and obj is not pc.FigureCanvasQTAgg:
            try:
                canvas = obj()
                canvas.figure.canvas.draw()
            except BaseException as e:
                bad.append(f"{name}: {type(e).__name__}")
    check("every canvas class draws when empty", not bad, ", ".join(bad) or "all clean")

    # and the source carries no control characters, which is what ate the
    # backslash in the first place and is invisible on review
    stray = []
    for path in sorted((ROOT / "src").rglob("*.py")):
        for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if any(ord(c) < 32 and c != "\t" for c in line):
                stray.append(f"{path.name}:{i}")
    check("no source line contains a control character", not stray,
          ", ".join(stray) or "clean")


    print("\n=== 4. The grouped material dropdown ===\n")
    # -- the grouped material dropdown ---------------------------------------
    # A dropdown that silently drops a material, or that hands back a category
    # name where a material name was expected, would be worse than the flat list
    # it replaces. Both are checked here rather than assumed.
    from PySide6.QtCore import QEvent, Qt
    from PySide6.QtWidgets import QComboBox, QGroupBox

    from gui.collection_tab import DeviceInput
    from gui.material_combo import fill_material_combo
    from tmm.materials import MaterialDatabase
    from tmm.sources import CATEGORIES, group_by_category
    from tmm.sources import load as load_sources

    xlsx = str(ROOT / "data" / "nk_optical_constants.xlsx")
    mdb = MaterialDatabase(xlsx)
    src = load_sources(xlsx)
    grouped = group_by_category(mdb.names, src)
    listed = [m for _, members in grouped for m in members]
    check("grouping lists every material exactly once",
          sorted(listed) == sorted(mdb.names),
          f"{len(listed)} listed of {len(mdb.names)}")
    check("and only under known shelves, in their declared order",
          [c for c, _ in grouped] == [c for c in CATEGORIES if c in dict(grouped)],
          ", ".join(c for c, _ in grouped))
    check("a material with no category still appears",
          len(group_by_category(mdb.names, {})[0][1]) == len(mdb.names),
          "everything lands under Other when the sheet is missing")

    combo = QComboBox()
    fill_material_combo(combo, mdb.names, src)
    model = combo.model()
    heads = [i for i in range(combo.count())
             if not (model.item(i).flags() & Qt.ItemFlag.ItemIsEnabled)]
    check("the combo holds every material plus one row per shelf",
          combo.count() == len(mdb.names) + len(grouped),
          f"{combo.count()} rows, {len(heads)} of them headers")
    check("it opens on a material, not on a header",
          combo.currentText() in mdb.names, repr(combo.currentText()))

    stuck = []
    for h in heads:
        combo.setCurrentIndex(h)
        if combo.currentIndex() in heads:
            stuck.append(combo.itemText(h))
    check("a header cannot be made current, even by setCurrentIndex",
          not stuck, "; ".join(stuck[:2]) if stuck else f"{len(heads)} headers bounce")

    # -- true subscripts -----------------------------------------------------
    # Unicode has no subscript full stop, so "MA0.16" cannot be set correctly in
    # plain text. The stored name carries Unicode subscripts, which is what says
    # WHICH characters are subscript, and the delegate turns each run into one
    # <sub>, swallowing a full stop that sits between two of them.
    from gui.material_combo import MaterialComboBox, to_html

    cases = [
        ("MAPbI₃ [1.61 eV] (J. Haddad 2020)",
         "MAPbI<sub>3</sub> [1.61 eV] (J. Haddad 2020)"),
        ("MA₀.₁₆FA₀.₇₉",
         "MA<sub>0.16</sub>FA<sub>0.79</sub>"),
        ("MAPbI₃₋ₓClₓ",
         "MAPbI<sub>3-x</sub>Cl<sub>x</sub>"),
        ("PM6:Y6 NKF [1.41 eV] (R. Kerremans 2020)",
         "PM6:Y6 NKF [1.41 eV] (R. Kerremans 2020)"),
    ]
    wrong = [f"{a} -> {to_html(a)}" for a, b in cases if to_html(a) != b]
    check("the decimal point is drawn inside the subscript", not wrong,
          wrong[0] if wrong else "4 cases, including 3-x and a name with none")
    check("a name with no subscripts is passed through untouched",
          to_html("Air") == "Air" and "<" not in to_html("Ag (A. Ciesielski 2017)"))

    mc = MaterialComboBox()
    fill_material_combo(mc, mdb.names, src)
    check("the material combo is the one that draws rich text",
          isinstance(combo_owner := mc, MaterialComboBox) and combo_owner is mc)
    subbed = next(m for m in mdb.names if "₃" in m)
    mc.setCurrentText(subbed)
    check("but currentText still returns the stored name, not markup",
          mc.currentText() == subbed and "<sub>" not in mc.currentText())
    from PySide6.QtGui import QPixmap
    painted = True
    try:
        mc.resize(300, 28)
        mc.render(QPixmap(mc.size()))
    except BaseException as e:
        painted = False
        print(traceback.format_exc())
    check("and it paints without throwing", painted, "closed combo rendered")

    # Selecting by a name a material used to have. A non-editable QComboBox
    # ignores setCurrentText for a string it does not hold, silently, so a stale
    # name leaves the previous selection standing: that is how the extraction
    # test came to run against the wrong glass and report 128.92 nm for a film
    # that is 127.00. The aliases resolve MaterialDatabase.nk; they did not
    # reach a widget until this.
    # The rich-text path used to be entered only when a name carried a subscript,
    # which is 38 of the 99 here, so most names silently lost their smaller tags.
    from gui.material_combo import _needs_richtext

    plain = [m for m in mdb.names if not any(0x2080 <= ord(c) <= 0x209C for c in m)]
    tagged = [m for m in plain if _needs_richtext(m)]
    check("a name with tags but no subscript still draws as rich text",
          len(tagged) > 30, f"{len(tagged)} of {len(plain)} subscript-free names")
    check("and a name with neither does not",
          not _needs_richtext("Air") and not _needs_richtext("FTO"))

    mc2 = MaterialComboBox()
    fill_material_combo(mc2, mdb.names, src)
    mc2.setCurrentText("GlassSL10ppm")
    check("a combo resolves an old material name",
          mc2.currentText() == "Glass [soda-lime, 10 ppm Fe] (Vogt 2016)", mc2.currentText())
    mc2.setCurrentText("Soda-lime 10ppm Fe (M. Vogt 2016)")
    check("and one from an intermediate rename",
          mc2.currentText() == "Glass [soda-lime, 10 ppm Fe] (Vogt 2016)", mc2.currentText())
    mc2.setCurrentText("Soda-lime 10ppm Fe (Vogt 2016)")
    check("and one two renames back, through the chain",
          mc2.currentText() == "Glass [soda-lime, 10 ppm Fe] (Vogt 2016)", mc2.currentText())
    before = mc2.currentText()
    mc2.setCurrentText("not a material at all")
    check("an unknown name leaves the selection alone rather than blanking it",
          mc2.currentText() == before, mc2.currentText())

    fill_material_combo(combo, mdb.names, src, current="Air")
    check("a selection survives a refill", combo.currentText() == "Air")
    check("findText still finds a material past the headers",
          combo.findText("PCBM (Gevaerts 2011)") > 0)

    print("\n=== 2z7. The glasses are called glass ===\n")

    from tmm.sources import base_name, is_slab_material, menu_order

    check("a soda-lime column is named for the material first",
          "Glass [soda-lime, 10 ppm Fe] (Vogt 2016)" in mdb.names,
          ", ".join(n for n in mdb.names if n.startswith("Glass")))
    check("and every old spelling of it still resolves, through the chain",
          mdb.resolve("GlassSL10ppm") == "Glass [soda-lime, 10 ppm Fe] (Vogt 2016)"
          and mdb.resolve("Soda-lime clear (Rubin 1985)") in mdb.names
          and mdb.resolve("SiO₂-B (N-BK7, Schott)") in mdb.names,
          mdb.resolve("GlassSL10ppm"))
    check("a sheet of glass is solved as a slab",
          all(is_slab_material(n) for n in mdb.names if n.startswith("Glass")))
    check("and a film measured on one is not",
          not is_slab_material("FAPbI₃ on glass [1.43] (Khan 2024)")
          and not is_slab_material("Air"))
    check("a subscripted formula is matched on its plain spelling",
          is_slab_material("SiO₂ (Ma 2021)") and base_name("SiO₂ (Ma 2021)") == "sio2")
    check("so the example stack's superstrate absorbs",
          window.editor.is_front_glass())

    print("\n=== 2z8. The material list is ordered and searchable ===\n")

    grouped = dict(group_by_category(mdb.names, src, mdb.data_quality))
    tco = grouped["Transparent conductors"]
    itos = [i for i, n in enumerate(tco) if base_name(n).startswith("ito")]
    check("every dataset of one material sits with the others",
          itos and itos == list(range(itos[0], itos[-1] + 1)),
          f"ITO at positions {itos}")
    # The property, not one particular pair of end states. 4.69 started grading
    # a free-carrier crossover over the window below it, so the worst ITO went
    # from ungraded to Fair and an assertion naming those states went stale
    # while the ordering it was meant to protect was still correct.
    from tmm.nk_quality import SEVERITY as _SEV

    ito_plain = [n for n in tco if base_name(n) == "ito"]

    def _rank(name):
        verdict = mdb.data_quality(name)
        if verdict is None or not verdict.graded:
            return 99
        return _SEV.get(verdict.grade, 99)

    ranks = [_rank(n) for n in ito_plain]
    check("and they run best data first, worst last",
          len(ranks) > 2 and ranks == sorted(ranks),
          " -> ".join(f"{n.split('(')[1][:-1]}:{r}" for n, r in zip(ito_plain, ranks)))
    check("ordering reads the workbook's stored grades, so it costs nothing",
          menu_order(tco, None, src) == menu_order(tco, mdb.data_quality, src))

    mc3 = MaterialComboBox()
    fill_material_combo(mc3, mdb.names, src, quality=mdb.data_quality)
    mc3._search = "Ag"
    rows, by_source = mc3._hits()
    check("typing a material name finds the material, not an author",
          rows and mc3.itemText(rows[0]).startswith("Ag (") and not by_source,
          mc3.itemText(rows[0]) if rows else "no match")
    mc3._search = "Song"
    rows, by_source = mc3._hits()
    check("and the source is still searched when the material gives nothing",
          len(rows) == 9 and by_source, f"{len(rows)} matches, source={by_source}")
    mc3._search = "MAPbI3"
    rows, _ = mc3._hits()
    check("a flattened formula finds the subscripted name",
          rows and all("MAPbI₃" in mc3.itemText(r) for r in rows),
          f"{len(rows)} matches")
    mc3.deleteLater()

    # 5.4.1: typing filters the list across every shelf. The search used to jump
    # to the first match and leave the rest where they were, so an FAPbI3 just
    # aligned to a gap, alone on the session shelf at the top, was all that
    # "FA" showed, and "IT" stopped in the literature ITO above the commercial
    # shelf.
    from PySide6.QtCore import QEvent as _QEvent
    from PySide6.QtGui import QKeyEvent as _QKeyEvent

    _fa = next(n for n in mdb.names if n.startswith("FAPbI₃ ["))
    _shifted = _fa + "_shiftp44nm"
    mc4 = MaterialComboBox()
    fill_material_combo(mc4, list(mdb.names) + [_shifted], src,
                        quality=mdb.data_quality, session={_shifted})
    _v = mc4.view()

    def _shown():
        rows = [r for r in range(mc4.count()) if not _v.isRowHidden(r)]
        return ([mc4.itemText(r) for r in rows if not mc4._selectable(r)],
                [mc4.itemText(r) for r in rows if mc4._selectable(r)])

    mc4._search = "FA"
    mc4._update_search()
    heads, shown = _shown()
    every_fapbi3 = [n for n in mdb.names if n.startswith("FAPbI₃")]
    check("typing FA after aligning an FAPbI3 still shows every other FAPbI3",
          "Added in this session" in heads and "Perovskite absorbers" in heads
          and all(n in shown for n in every_fapbi3) and _shifted in shown,
          f"{len(shown)} shown under {heads}")
    check("and nothing that does not begin with FA",
          all(base_name(n).startswith("fa") for n in shown), f"{len(shown)} shown")
    check("the aligned copy is highlighted first",
          mc4.itemText(_v.currentIndex().row()) == _shifted)

    mc4._search = "IT"
    mc4._update_search()
    heads, shown = _shown()
    every_ito = [n for n in mdb.names if n.startswith("ITO ")]
    check("typing IT shows the literature and the commercial ITO together",
          heads == ["Transparent conductors", "Commercial TCO glass"]
          and sorted(shown) == sorted(every_ito),
          f"{len(shown)} of {len(every_ito)} ITO under {heads}")

    _before = sum(_v.isRowHidden(r) for r in range(mc4.count()))
    mc4._search = "ITzzz"
    mc4._update_search()
    check("a fragment that matches nothing leaves the list as it was",
          sum(_v.isRowHidden(r) for r in range(mc4.count())) == _before)

    _esc = _QKeyEvent(_QEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier)
    mc4._search = "IT"
    mc4._update_search()
    consumed = mc4.eventFilter(_v, _esc)
    check("Esc clears the query and brings the whole list back",
          consumed and mc4._search == ""
          and not any(_v.isRowHidden(r) for r in range(mc4.count())))
    mc4._search = "IT"
    mc4._update_search()
    mc4.hidePopup()
    check("and closing the list restores every row for next time",
          not any(_v.isRowHidden(r) for r in range(mc4.count())))
    mc4.deleteLater()

    from gui.sources_dialog import SourcesDialog

    sd = SourcesDialog(src, [], None, db=mdb)
    sd.search.setText("Ag")
    found = [sd.table.item(r, 1).text() for r in range(sd.table.rowCount())]
    check("the sources dialog filters on the material name",
          found and all("ag" in base_name(n) for n in found),
          ", ".join(found[:3]))
    sd.search.setText("Koida")
    check("and never on the reference",
          sd.table.rowCount() == 0, f"{sd.table.rowCount()} rows for an author")
    sd.deleteLater()

    print("\n=== 2z9. The manual is set for reading ===\n")

    from gui.help_tab import (MEASURE_ALPHABETS, MIN_MEASURE_PX, MarkdownTab,
                              justify)
    from gui.markdown_render import DOC_FONTS

    reader = MarkdownTab("QUICKSTART.md")
    reader.ensure_rendered()
    reader.resize(1500, 800)
    reader.show()
    app.processEvents()
    sheet = reader.view.document().defaultStyleSheet()
    check("the manual is set in a serif, not the interface sans",
          f"'{DOC_FONTS[0]}'" in sheet and "p      {" in sheet,
          DOC_FONTS[0])
    check("and justify() is what puts the alignment on, since Qt ignores the CSS",
          callable(justify))
    blocks = reader.view.document()
    aligned = [int(blocks.findBlockByNumber(i).blockFormat().alignment())
               for i in range(blocks.blockCount())]
    check("its paragraphs are justified",
          aligned.count(int(Qt.AlignmentFlag.AlignJustify)) > 10,
          f"{aligned.count(int(Qt.AlignmentFlag.AlignJustify))} of {len(aligned)} blocks")
    headings = [b for b in (blocks.findBlockByNumber(i) for i in range(blocks.blockCount()))
                if b.blockFormat().headingLevel()]
    check("and its headings are not",
          headings and all(int(b.blockFormat().alignment())
                           != int(Qt.AlignmentFlag.AlignJustify) for b in headings),
          f"{len(headings)} headings")
    from PySide6.QtGui import QFontMetricsF

    alphabet = QFontMetricsF(reader.view.font()).horizontalAdvance(
        "abcdefghijklmnopqrstuvwxyz")
    check("the text column is held to a readable measure",
          reader.view.lineWrapColumnOrWidth() == reader.view.measure()
          and reader.view.measure() <= 4.0 * alphabet + 1,
          f"{reader.view.measure()} px, {reader.view.measure() / alphabet:.1f} alphabets")
    check("which is measured from the font, with a floor for the figures",
          reader.view.measure() == int(max(MEASURE_ALPHABETS * alphabet, MIN_MEASURE_PX)),
          f"{reader.view.measure()} px against a {MIN_MEASURE_PX} px floor")
    reader.deleteLater()
    app.processEvents()

    print("\n=== 2z10. What an empty panel says ===\n")

    fresh = MainWindow()

    fresh.editor.load_reference_stack()  # new windows start with Air alone (2026-11-20)
    fresh.resize(1500, 950)
    fresh.show()
    app.processEvents()
    for label, table in (("consistency", fresh.checks_tab.table),
                         ("devices", fresh.collection_tab.file_table),
                         ("results", fresh.collection_tab.table)):
        holder = getattr(table, "_empty_label", None)
        # isHidden rather than isVisible: the label is shown, but the tab it is
        # on is not in front, and an unshown ancestor makes isVisible false.
        check(f"the {label} table says what it is waiting for",
              holder is not None and not holder.isHidden() and len(holder.text()) > 20,
              holder.text()[:48] if holder is not None else "no label")
    empty_ax = fresh.fc_tab.plot.ax_fc
    texts = [t.get_text() for t in empty_ax.texts]
    check("an empty figure carries a line of text rather than bare axes",
          any("Calculate" in t for t in texts) and not empty_ax.get_xticks().size,
          "; ".join(texts)[:60])

    print("\n=== 2z12. Two materials named for what they are ===\n")

    # Counted on the literature shelf. The commercial shelf holds ten more FTO
    # slides from one study (5.4.1), which is not what this rename was about.
    from tmm.sources import COMMERCIAL_TCO_SHELF, lookup as _lookup
    _lit_fto = [n for n in mdb.names if n.startswith("FTO ")
                and getattr(_lookup(src, n), "category", "") != COMMERCIAL_TCO_SHELF]
    # By name, not by count: the literature shelf gains FTO columns (a sixth,
    # FTO (Yuan 2020), in 5.4.7), and what the rename was about is that none of
    # them is spelled as a doped tin oxide any more.
    check("the fluorine-doped tin oxide is called FTO, like the others",
          "FTO (Zhao 2018)" in mdb.names and len(_lit_fto) >= 5
          and not any(n.startswith(("SnO₂:F", "SnO2:F")) for n in mdb.names),
          ", ".join(_lit_fto))
    check("and the Manzoor absorber carries its composition, not the paper's label",
          "FA₀.₇₅Cs₀.₂₅Pb(I₀.₈₀Br₀.₂₀)₃ [1.72] (Manzoor 2018)" in mdb.names
          and not any("Cs25" in n for n in mdb.names),
          next((n for n in mdb.names if "Manzoor" in n and "Cs₀.₂₅" in n), "missing"))
    check("both old names still resolve",
          mdb.resolve("SnO₂:F (Zhao 2018)") == "FTO (Zhao 2018)"
          and mdb.resolve("Perovskite Cs25/Br20 [1.72] (Manzoor 2018)") in mdb.names)
    check("and the note records what the composition was read from",
          "Cs40/Br30" in src["FA₀.₇₅Cs₀.₂₅Pb(I₀.₈₀Br₀.₂₀)₃ [1.72] (Manzoor 2018)"].note,
          "the paper's own statement of its labeling convention")

    print("\n=== 2z13. Dragging a row moves the layer ===\n")

    ed2 = window.editor
    ed2.set_stack({
        "layers": ["Glass [soda-lime, 10 ppm Fe] (Vogt 2016)", "ITO (Minenkov 2024)",
                   "Meo2PACZ (Phung 2022)", "MAPbI₃ [1.61] (Haddad 2020)", "Air"],
        "thicknesses": [0.0, 130.0, 3.0, 500.0, 0.0],
        "activeLayer": 3,
    })
    app.processEvents()
    ed2._rough_box(1).setChecked(True)
    ed2._spread_box(2).setChecked(True)
    app.processEvents()

    moved = ed2.move_layer(1, 3)
    after = ed2.get_stack()
    check("a layer can be moved without being deleted and rebuilt", moved)
    check("and it takes its material and thickness with it",
          after["layers"][3].startswith("ITO") and after["thicknesses"][3] == 130.0,
          f"{after['layers'][3][:18]} at {after['thicknesses'][3]} nm")
    check("the absorber mark follows its own layer",
          after["layers"][after["activeLayer"]].startswith("MAPbI"),
          f"active is row {after['activeLayer']}, {after['layers'][after['activeLayer']][:18]}")
    check("so does a rough interface", after["roughInterface"] == 3,
          f"rough on boundary {after['roughInterface']}")
    check("and so does a thickness spread", after["spreadLayer"] == 1,
          f"spread on layer {after['spreadLayer']}")

    ed2.move_layer(3, 1)
    check("moving it back restores the stack exactly",
          [m[:18] for m in ed2.get_stack()["layers"]]
          == ["Glass [soda-lime, ", "ITO (Minenkov 2024", "Meo2PACZ (Phung 20", "MAPbI₃ [1.61] (Had", "Air"],
          " / ".join(m[:14] for m in ed2.get_stack()["layers"]))

    # A thickness must survive the two ends, where it is disabled and reported
    # as zero, or a drag past the front would be a one-way trip.
    ed2.move_layer(1, 0)
    check("a thickness parked in the front row is reported as semi-infinite",
          ed2.get_stack()["thicknesses"][0] == 0.0)
    ed2.move_layer(0, 1)
    check("and comes back when the layer leaves it",
          ed2.get_stack()["thicknesses"][1] == 130.0,
          f"{ed2.get_stack()['thicknesses'][1]} nm")

    header = ed2.table.verticalHeader()
    check("the row-number strip is the handle, and says so",
          "Drag" in header.toolTip() and header.cursor().shape() in (
              Qt.CursorShape.OpenHandCursor, Qt.CursorShape.ClosedHandCursor),
          header.toolTip()[:40])

    from PySide6.QtGui import QMouseEvent
    from PySide6.QtCore import QPointF

    def _at(row):
        return QPointF(8.0, ed2.table.rowViewportPosition(row)
                       + ed2.table.rowHeight(row) / 2.0)

    def _send(kind, row, buttons=Qt.MouseButton.LeftButton):
        pos = _at(row)
        app.sendEvent(header.viewport(),
                      QMouseEvent(kind, pos, pos, Qt.MouseButton.LeftButton,
                                  buttons, Qt.KeyboardModifier.NoModifier))

    _send(QEvent.Type.MouseButtonPress, 1)
    _send(QEvent.Type.MouseMove, 3)
    _send(QEvent.Type.MouseButtonRelease, 3, Qt.MouseButton.NoButton)
    app.processEvents()
    check("and a real drag on it reorders the stack",
          ed2.get_stack()["layers"][3].startswith("ITO"),
          " / ".join(m[:12] for m in ed2.get_stack()["layers"]))
    ed2.move_layer(3, 1)
    # Leave the stack as this section found it: a rough interface or a spread
    # left ticked here is state that a later section would inherit.
    for row in range(ed2.table.rowCount()):
        for box in (ed2._rough_box(row), ed2._spread_box(row)):
            if box is not None and box.isChecked():
                box.setChecked(False)
    app.processEvents()

    print("\n=== 2z14. The thickness fit is on the tab that depends on it ===\n")

    ct = window.collection_tab
    # 5.15: the fitted R is drawn on the measurement plot at the top right and
    # the box of its own became the Result box; 5.16: the Fit windows box replaces it
    check("the IQE tab draws the reflectance fit on the measurement plot",
          not hasattr(ct, "fit_plot") and hasattr(ct, "preview_plot"))
    boxes = [b.title() for b in ct.findChildren(QGroupBox) if b.title()]
    check("and the column beside the optical model holds the result",
          "Fit windows" in boxes and "Result" not in boxes and "Thickness fit" not in boxes,
          ", ".join(sorted(set(boxes))))
    gap_x = next(b.mapTo(ct, b.rect().topLeft()).x()
                 for b in ct.findChildren(QGroupBox) if b.title() == "Bandgap")
    fit_x = next(b.mapTo(ct, b.rect().topLeft()).x()
                 for b in ct.findChildren(QGroupBox) if b.title() == "Fit windows")
    model_x = next(b.mapTo(ct, b.rect().topLeft()).x()
                   for b in ct.findChildren(QGroupBox) if b.title() == "Optical model")
    gap_y = next(b.mapTo(ct, b.rect().topLeft()).y()
                 for b in ct.findChildren(QGroupBox) if b.title() == "Bandgap")
    model_y = next(b.mapTo(ct, b.rect().topLeft()).y()
                   for b in ct.findChildren(QGroupBox) if b.title() == "Optical model")
    # beside it on a wide window, under it on a narrow one (2026-10-26)
    check("both sit in the column the optical model does not use",
          gap_x == fit_x and (gap_x > model_x or gap_y > model_y),
          f"optical model at x{model_x}, bandgap and fit at x{gap_x} and x{fit_x}")


    print("\n=== 2z15. Fit bounds set by hand survive a rebuild ===\n")

    ct_b = window.collection_tab
    window.tabs.setCurrentWidget(ct_b)
    app.processEvents()
    ct_b.refresh_stack()
    app.processEvents()
    target = next((r for r in ct_b.layer_rows if "MAPbI" in r.checkbox.text()),
                  ct_b.layer_rows[-1])
    material = target.material
    target.min_spin.setValue(404.0)
    target.max_spin.setValue(606.0)
    app.processEvents()
    check("a window typed into a layer row is recorded as chosen",
          ct_b._layer_bounds.get(material) == (404.0, 606.0),
          str(ct_b._layer_bounds.get(material)))

    ct_b.refresh_stack()          # what a visit to the stack tab and back does
    app.processEvents()
    again = next(r for r in ct_b.layer_rows if r.material == material)
    check("and it is still there after the rows are rebuilt",
          (again.min_spin.value(), again.max_spin.value()) == (404.0, 606.0),
          f"{again.min_spin.value():.0f}-{again.max_spin.value():.0f}")

    untouched = next((r for r in ct_b.layer_rows if r.material != material), None)
    check("while a row nobody touched still follows its layer's thickness",
          untouched is not None
          and untouched.material not in ct_b._layer_bounds,
          untouched.material if untouched else "no other row")

    # The key is the material, because a layer's index moves when the stack is
    # reordered and the window the user chose belongs to what is being fitted.
    window.editor.move_layer(1, 2)
    ct_b.refresh_stack()
    app.processEvents()
    moved = next(r for r in ct_b.layer_rows if r.material == material)
    check("and it follows the material when the stack is reordered",
          (moved.min_spin.value(), moved.max_spin.value()) == (404.0, 606.0),
          f"row {moved.index}: {moved.min_spin.value():.0f}-{moved.max_spin.value():.0f}")
    window.editor.move_layer(2, 1)
    ct_b._layer_bounds.clear()
    ct_b.refresh_stack()
    app.processEvents()

    print("\n=== 2z16. Interpolating a measurement onto a finer grid ===\n")

    from gui.collection_tab import _refine_grid

    decade = np.arange(800.0, 880.0 + 1e-9, 10.0)
    tail = 3e-3 * np.exp(-(decade - 800.0) / 12.0)
    fine, fine_y, _ = _refine_grid(decade, tail, None, 2)
    check("the grid gains a point between every measured pair",
          fine.size == 2 * decade.size - 1
          and abs(float(np.median(np.diff(fine))) - 5.0) < 1e-9,
          f"{decade.size} -> {fine.size} points at "
          f"{float(np.median(np.diff(fine))):.1f} nm")
    truth = 3e-3 * np.exp(-(fine - 800.0) / 12.0)
    worst = float(np.abs(fine_y / truth - 1).max())
    linear = float(np.abs(np.interp(fine, decade, tail) / truth - 1).max())
    check("and an exponential tail is reproduced exactly, not chorded",
          worst < 1e-9 < linear,
          f"log-linear {100 * worst:.4f}%, plain linear would be {100 * linear:.2f}%")
    check("the measured points are returned untouched",
          np.allclose(fine_y[::2], tail, rtol=0, atol=0))

    ct_b.devices = [DeviceInput(label="probe", path=Path("probe.dat"))]
    ct_b._refresh_file_table()
    app.processEvents()
    grid_col = ct_b.file_table.columnCount() - 1
    check("a device says which grid it is on",
          ct_b.file_table.item(0, grid_col).text() == "measured",
          ct_b.file_table.item(0, grid_col).text())
    ct_b.toggle_refine()
    app.processEvents()
    check("the button says so after it is pressed",
          ct_b.devices[0].refine == 2
          and "interpolated" in ct_b.file_table.item(0, grid_col).text(),
          ct_b.file_table.item(0, grid_col).text())
    ct_b.toggle_refine()
    app.processEvents()
    check("and pressing it again goes back to the measurement",
          ct_b.devices[0].refine == 1
          and ct_b.file_table.item(0, grid_col).text() == "measured")
    ct_b.devices = []
    ct_b._refresh_file_table()
    app.processEvents()

    print("\n=== 2z17. Grading a free-carrier crossover is a choice ===\n")

    from tmm.nk_quality import GRADE_THROUGH_CROSSOVER, set_crossover_grading

    CROSSING = ["ITO (Minenkov 2024)", "ITO rear (Manzoor 2018)",
                "FTO (Ma 2021)", "FTO (von Rottkay 1996)"]
    check("truncating and grading is the default since 4.75",
          GRADE_THROUGH_CROSSOVER is True)

    was = set_crossover_grading(False)
    mdb.clear_quality_cache()
    refused = [mdb.kk_quality(m) for m in CROSSING]
    check("so a crossover is refused a grade and says where it crosses",
          all(not v.graded and "free-carrier" in v.note for v in refused),
          refused[0].note[:58])
    # FTO (von Rottkay 1996) crosses at 1720 nm since its column is the trace of the paper's Fig. 7 (2026-12-06)
    check("and the refusal quotes the onset the paper quotes",
          all(str(nm) in v.note for v, nm in zip(refused, (1262, 1232, 1708, 1720))),
          "; ".join(v.note.split("about ")[1][:8] for v in refused))

    set_crossover_grading(True)
    mdb.clear_quality_cache()
    graded = [mdb.kk_quality(m) for m in CROSSING]
    check("switched on, each is graded over the part below its crossover",
          all(v.graded and v.truncated for v in graded),
          ", ".join(v.label() for v in graded[:2]))
    check("the grade stops short of what the column reaches",
          all(v.truncated_at_nm < v.full_span_nm[1] for v in graded),
          f"{graded[0].truncated_at_nm:.0f} of {graded[0].full_span_nm[1]:.0f} nm")
    check("the label carries where it stopped",
          all("graded to" in v.label() for v in graded), graded[0].label())
    check("and the tooltip says it is an upper bound, not a best estimate",
          all("upper bound" in v.detail() for v in graded))
    check("a metal is still refused either way",
          not mdb.kk_quality("Ag (Ciesielski 2017)").graded)

    # `was` is the shipped default, which is now on, so the off path has to be
    # asked for rather than restored.
    set_crossover_grading(False)
    mdb.clear_quality_cache()
    check("and unticking it restores the refusal rule",
          not mdb.kk_quality(CROSSING[0]).graded)
    set_crossover_grading(was)
    mdb.clear_quality_cache()

    # The sheet holds what the application shows. Before 4.75 that was the
    # refusal and refresh_kk_column pinned it there; --published still writes
    # that version for anyone reproducing the companion paper's earlier drafts.
    check("the grades stored in the workbook are the ones the table shows",
          all("graded to" in src[m].kk for m in CROSSING),
          src[CROSSING[0]].kk[:44])


    print("\n=== 2z18. A thick layer is set in its own row, in millimeters ===\n")

    # 3.2 and not 3.25: a slab thickness is one decimal since 4.71, so a
    # quarter of a millimeter is not a value the box can hold.

    from gui.stack_editor import COL_D
    from tmm.sources import SLAB_CATEGORY, is_slab_material

    ed_s = window.editor
    ed_s.set_stack({
        "layers": ["Glass [soda-lime, 10 ppm Fe] (Vogt 2016)", "ITO (Minenkov 2024)",
                   "Meo2PACZ", "MAPbI₃ [1.61] (Haddad 2020)", "Air"],
        "thicknesses": [0.0, 130.0, 3.0, 500.0, 0.0],
        "activeLayer": 3, "dGlassmm": 1.1, "dBackmm": 1.1,
    })
    app.processEvents()

    shelf = [m for m in mdb.names
             if (src.get(m).category if src.get(m) else "") == SLAB_CATEGORY]
    check("the whole ambient and substrate shelf counts as slab material",
          len(shelf) > 5
          and all(is_slab_material(m, src) for m in shelf if m != "Air"),
          f"{len(shelf)} on the shelf")
    check("except the ambient itself, which has no far side",
          not is_slab_material("Air", src))
    check("and the shelf decides it, not the spelling of the name",
          is_slab_material("Silicone Silgel 612 (McIntosh 2009)", src)
          and not is_slab_material("FAPbI₃ on glass [1.43] (Khan 2024)", src))

    front = ed_s.table.cellWidget(0, COL_D)
    check("the front glass carries its thickness in its own row",
          front.suffix().strip() == "mm" and front.isEnabled(),
          f"{front.text()!r}, enabled={front.isEnabled()}")
    # A film carries no suffix: the heading says nm and only the exception,
    # a slab in millimeters, marks itself in the cell.
    check("and the exit medium is still semi-infinite",
          ed_s.table.cellWidget(4, COL_D).suffix().strip() == ""
          and not ed_s.table.cellWidget(4, COL_D).isEnabled())
    check("a middle layer stays in nanometers",
          ed_s.table.cellWidget(2, COL_D).suffix().strip() == "")

    front.setValue(3.2)
    app.processEvents()
    check("typing millimeters into the row is what the solve uses",
          abs(ed_s.get_stack()["dGlassmm"] - 3.2) < 1e-9,
          f"{ed_s.get_stack()['dGlassmm']} mm")
    check("while the layer stays semi-infinite in the coherent list",
          ed_s.get_stack()["thicknesses"][0] == 0.0)

    ed_s.table.cellWidget(4, COL_MATERIAL).setCurrentText(
        "Glass [soda-lime, clear] (Rubin 1985)")
    app.processEvents()
    back = ed_s.table.cellWidget(4, COL_D)
    back.setValue(0.7)
    app.processEvents()
    check("a glass at the exit gets the same treatment",
          ed_s.is_back_glass() and abs(ed_s.get_stack()["dBackmm"] - 0.7) < 1e-9,
          f"{ed_s.get_stack()['dBackmm']} mm")

    ed_s.reverse_check.setChecked(True)
    app.processEvents()
    after = ed_s.get_stack()
    check("reversing the stack swaps the two and the rows follow",
          abs(after["dGlassmm"] - 0.7) < 1e-9 and abs(after["dBackmm"] - 3.2) < 1e-9
          and ed_s.table.cellWidget(0, COL_D).value() == 0.7,
          f"front {after['dGlassmm']}, row shows "
          f"{ed_s.table.cellWidget(0, COL_D).value()}")
    ed_s.reverse_check.setChecked(False)
    app.processEvents()

    # Dragging a slab into the middle must not read 3.2 mm as 3.2 nm.
    ed_s.move_layer(0, 2)
    app.processEvents()
    moved = ed_s.table.cellWidget(2, COL_D)
    check("a slab dragged into the middle keeps its thickness, in nm",
          moved.suffix().strip() == "" and abs(moved.value() - 3.2e6) < 1.0,
          f"{moved.text()}")
    ed_s.move_layer(2, 0)
    app.processEvents()
    check("and dragging it back restores the millimeters",
          ed_s.table.cellWidget(0, COL_D).suffix().strip() == "mm"
          and abs(ed_s.get_stack()["dGlassmm"] - 3.2) < 1e-6,
          ed_s.table.cellWidget(0, COL_D).text())

    # The shelf is a default. Some of its members are thin in some devices.
    ed_s.set_slab(0, False)
    app.processEvents()
    check("a layer can be told it is not a slab after all",
          not ed_s.is_front_glass()
          and ed_s.table.cellWidget(0, COL_D).suffix().strip() == "")
    ed_s.set_slab(0, None)
    app.processEvents()
    check("and put back to what its shelf implies",
          ed_s.is_front_glass()
          and ed_s.table.cellWidget(0, COL_D).suffix().strip() == "mm")

    ed_s.set_stack({
        "layers": ["Glass [soda-lime, 10 ppm Fe] (Vogt 2016)", "ITO (Minenkov 2024)",
                   "Meo2PACZ", "MAPbI₃ [1.61] (Haddad 2020)", "Air"],
        "thicknesses": [0.0, 130.0, 3.0, 500.0, 0.0],
        "activeLayer": 3, "dGlassmm": 1.1, "dBackmm": 1.1,
    })
    app.processEvents()


    print("\n=== 2z19. A window buried behind the ambient ===\n")

    ed_b = window.editor
    ed_b.set_stack({
        "layers": ["Glass [soda-lime, 10 ppm Fe] (Vogt 2016)", "ITO (Minenkov 2024)",
                   "Meo2PACZ", "MAPbI₃ [1.61] (Haddad 2020)", "Air"],
        "thicknesses": [0.0, 130.0, 3.0, 500.0, 0.0],
        "activeLayer": 3, "dGlassmm": 1.1, "dBackmm": 1.1,
    })
    app.processEvents()
    check("a slab thickness is one decimal, not three",
          ed_b.table.cellWidget(0, COL_D).decimals() == 1
          and ed_b.glass_mm_spin.decimals() == 1,
          f"row {ed_b.table.cellWidget(0, COL_D).decimals()}, "
          f"store {ed_b.glass_mm_spin.decimals()}")

    # 4.73: a film is a whole number of nanometers. The half nanometer that
    # rounding can cost is worth 4.5 uA/cm2 at most on the bundled device,
    # 0.02% of its photocurrent, which is finer than any layer is known to.
    film = ed_b.table.cellWidget(1, COL_D)
    check("a film's thickness is a whole number of nanometers",
          film.decimals() == 0 and film.suffix().strip() == "",
          f"{film.decimals()} decimals, text {film.text()!r}")
    film.setValue(486.4)
    app.processEvents()
    check("and what the cell shows is what the solver is given",
          film.value() == 486.0
          and ed_b.get_stack()["thicknesses"][1] == film.value(),
          f"cell {film.text()!r}, solver "
          f"{ed_b.get_stack()['thicknesses'][1]}")
    film.setValue(130.0)
    app.processEvents()

    rough_row = ed_b._rough_box(1)
    rough_row.setChecked(True)
    app.processEvents()
    sigma_box = ed_b.table.cellWidget(1, COL_SIGMA)
    lc_box = ed_b.table.cellWidget(1, COL_LC)
    check("a roughness and its correlation length are whole numbers too",
          sigma_box.decimals() == 0 and lc_box.decimals() == 0,
          f"sigma {sigma_box.decimals()}, Lc {lc_box.decimals()}")
    rough_row.setChecked(False)
    app.processEvents()

    # Until 5.15 the spread was the exception and kept a decimal. Herman,
    # 2026-11-12: no decimals in any input that holds nm. The cap is a tenth of
    # the layer, so a layer under 10 nm now has no spread to set.
    thin = 2                                      # Meo2PACZ, 3 nm
    ed_b._spread_box(thin).setChecked(True)
    app.processEvents()
    spread_box = ed_b.table.cellWidget(thin, COL_SD)
    check("the thickness spread is in whole nm too, so a 3 nm layer carries none",
          spread_box.decimals() == 0 and spread_box.maximum() == 0,
          f"{spread_box.decimals()} decimals, cap {spread_box.maximum():.4g} nm "
          f"on a {ed_b.table.cellWidget(thin, COL_D).value():g} nm layer")
    ed_b._spread_box(thin).setChecked(False)
    app.processEvents()
    check("and an ordinary stack has nothing to step over",
          ed_b.effective_ends() == (0, ed_b.table.rowCount() - 1)
          and not ed_b.buried_row.isVisibleTo(ed_b),
          f"effective ends {ed_b.effective_ends()}")

    # An ambient in front is only stepped over when a slab is behind it.
    # Promoting an ordinary film to row 0 would make it the semi-infinite entry
    # medium and throw its thickness away, which is the opposite of harmless.
    ed_b.set_stack({
        "layers": ["Air", "ITO (Minenkov 2024)", "MAPbI₃ [1.61] (Haddad 2020)", "Air"],
        "thicknesses": [0.0, 130.0, 500.0, 0.0],
        "activeLayer": 2, "dGlassmm": 1.1, "dBackmm": 1.1,
    })
    app.processEvents()
    check("an ambient in front of an ordinary film is left alone",
          ed_b.effective_ends() == (0, 3)
          and len(ed_b.get_stack()["layers"]) == 4,
          f"effective ends {ed_b.effective_ends()}, "
          f"{len(ed_b.get_stack()['layers'])} layers to the solver")
    ed_b.set_stack({
        "layers": ["Glass [soda-lime, 10 ppm Fe] (Vogt 2016)", "ITO (Minenkov 2024)",
                   "Meo2PACZ", "MAPbI₃ [1.61] (Haddad 2020)", "Air"],
        "thicknesses": [0.0, 130.0, 3.0, 500.0, 0.0],
        "activeLayer": 3, "dGlassmm": 1.1, "dBackmm": 1.1,
    })
    app.processEvents()

    ed_b.table.selectRow(0)
    ed_b._insert_above_selected()
    app.processEvents()
    ed_b.table.cellWidget(0, COL_MATERIAL).setCurrentText("Air")
    app.processEvents()

    check("the window is still solved as a slab, in millimeters",
          ed_b.is_front_glass()
          and ed_b.table.cellWidget(1, COL_D).suffix().strip() == "mm",
          f"front slab: {ed_b.is_front_glass()}, "
          f"row 2 shows {ed_b.table.cellWidget(1, COL_D).text()!r}")
    check("the solve steps over the ambient row",
          ed_b.effective_ends()[0] == 1 and ed_b._is_ignored_row(0),
          f"effective ends {ed_b.effective_ends()}")
    check("and hands the solver a stack without it",
          ed_b.get_stack()["layers"][0].startswith("Glass"),
          " / ".join(m.split(" (")[0][:12] for m in ed_b.get_stack()["layers"]))
    check("with the absorber renumbered to match",
          ed_b.get_stack()["layers"][ed_b.get_stack()["activeLayer"]].startswith("MAPbI"),
          f"active {ed_b.get_stack()['activeLayer']}")
    ignored_cell = ed_b.table.cellWidget(0, COL_D)
    check("the ignored row shows no thickness and cannot be typed into",
          not ignored_cell.isEnabled() and ignored_cell.value() == 0.0,
          f"{ignored_cell.text()!r}, enabled={ignored_cell.isEnabled()}")
    check("the panel says which rows are being stepped over",
          ed_b.buried_row.isVisibleTo(ed_b)
          and "ambient" in ed_b.buried_note.text()
          and "&#" not in ed_b.buried_note.text(),
          ed_b.buried_note.text()[:64])

    # A fit, a roughness and a spread all come back numbered in the stack the
    # solver was given, which is the stack without those ambient rows. Writing
    # them straight into the table would put each one a row too far down.
    ed_b.set_layer_thickness(1, 137.0)
    app.processEvents()
    check("a fitted thickness lands on the layer it was fitted for",
          ed_b.get_stack()["layers"][1].startswith("ITO")
          and ed_b.get_stack()["thicknesses"][1] == 137.0
          and ed_b.table.cellWidget(2, COL_D).value() == 137.0,
          f"layer 1 is {ed_b.get_stack()['layers'][1].split(' (')[0]} at "
          f"{ed_b.get_stack()['thicknesses'][1]} nm, table row 3 holds "
          f"{ed_b.table.cellWidget(2, COL_D).value()}")
    ed_b.set_layer_thickness(1, 130.0)
    # 5.15: 9 nm of roughness under the 3 nm layer needs it to be conformal
    ed_b.conformal_check.setChecked(True)
    ed_b.set_rough_interface(1, 9.0, 60.0)
    app.processEvents()
    check("and so does a fitted roughness",
          ed_b.get_stack().get("roughInterface") == 1
          and abs(ed_b.get_stack().get("roughSigma", 0.0) - 9.0) < 1e-9
          and ed_b._rough_box(2).isChecked(),
          f"interface {ed_b.get_stack().get('roughInterface')}, "
          f"sigma {ed_b.get_stack().get('roughSigma')}")
    ed_b.set_rough_interface(None, 0.0, 50.0)
    app.processEvents()

    ed_b.buried_fix_btn.click()
    app.processEvents()
    check("and the button tidies the table without changing the stack",
          ed_b.is_front_glass()
          and ed_b.table.cellWidget(0, COL_D).suffix().strip() == "mm"
          and abs(ed_b.get_stack()["dGlassmm"] - 1.1) < 1e-9
          and not ed_b.buried_row.isVisibleTo(ed_b),
          f"{ed_b.get_stack()['dGlassmm']} mm")

    # The same at the other end, where the exit slab lives.
    ed_b.table.cellWidget(4, COL_MATERIAL).setCurrentText(
        "Glass [soda-lime, clear] (Rubin 1985)")
    app.processEvents()
    ed_b.add_layer_row("Air", 0.0)
    app.processEvents()
    check("the back of the stack is read the same way",
          ed_b.is_back_glass() and ed_b.effective_ends()[1] == 4,
          f"effective ends {ed_b.effective_ends()}")
    ed_b.buried_fix_btn.click()
    app.processEvents()
    check("and the same button tidies that end",
          ed_b.is_back_glass() and not ed_b.buried_row.isVisibleTo(ed_b))

    print("\n=== 2z20. A thick coherent layer cannot exhaust memory ===\n")

    from tmm.physics import MAX_PROFILE_POINTS

    # 1.1 mm at one point per nanometer is 1.1 million samples per wavelength,
    # which is nine gigabytes of complex field and a dead process. It is
    # reachable: a window left in the middle of a stack has that thickness.
    db_p = mdb
    lam_p = np.arange(400.0, 800.0 + 1e-9, 2.0)
    layers_p = ["Air", "Glass [soda-lime, 10 ppm Fe] (Vogt 2016)",
                "MAPbI₃ [1.61] (Haddad 2020)", "Air"]
    nk_p = db_p.stack_nk(layers_p, lam_p)
    from tmm.stack import run_tmm as _run

    solved = _run(nk_p, np.array([0.0, 1.1e6, 500.0, 0.0]), lam_p,
                  is_front_glass=False, d_front_nm=0.0)
    check("a millimeter-thick coherent layer solves instead of dying",
          np.isfinite(solved.layer_absorbance).all(),
          f"{solved.layer_absorbance.shape[0]} layers solved")
    check("its profile is capped rather than sampled per nanometer",
          solved.profile["x"].size < 3 * MAX_PROFILE_POINTS,
          f"{solved.profile['x'].size} points, cap {MAX_PROFILE_POINTS} per layer")
    check("and a normal absorber is untouched by the cap",
          500 <= sum(1 for x in solved.profile["x"] if x > 1.1e6) <= 501,
          f"{sum(1 for x in solved.profile['x'] if x > 1.1e6)} points in a 500 nm layer")

    ed_b.set_stack({
        "layers": ["Glass [soda-lime, 10 ppm Fe] (Vogt 2016)", "ITO (Minenkov 2024)",
                   "Meo2PACZ", "MAPbI₃ [1.61] (Haddad 2020)", "Air"],
        "thicknesses": [0.0, 130.0, 3.0, 500.0, 0.0],
        "activeLayer": 3, "dGlassmm": 1.1, "dBackmm": 1.1,
    })
    app.processEvents()


    print("\n=== 2z11. One accent, and the keys ===\n")

    from PySide6.QtGui import QShortcut

    runners = [fresh.editor.compute_btn, fresh.checks_tab.run_btn,
               fresh.collection_tab.run_btn, fresh.nk_extract_tab.run_btn]
    check("every button that computes something carries the run accent",
          all(b.property("run") == "true" for b in runners),
          ", ".join(f"{b.text()}={b.property('run')}" for b in runners))
    keys = sorted(sc.key().toString() for sc in fresh.findChildren(QShortcut))
    check("the standard keys are bound",
          {"F5", "Ctrl+F", "Ctrl+Shift+S"} <= set(keys)
          and fresh.act_save.shortcut().toString() == "Ctrl+S"
          and fresh.act_open.shortcut().toString() == "Ctrl+O",
          ", ".join(keys))
    caps = [b.maximumWidth() for b in
            (fresh.sweep_tab.box_a.min_spin, fresh.sweep_tab.box_a.step_spin)]
    check("a numeric field is capped at the width of a number",
          all(0 < c < 200 for c in caps), f"{caps} px")
    fresh.fc_tab.advanced_check.setChecked(True)
    sext = fresh.fc_tab.rows["Sext"]
    check("and a value spanning decades is written in significant figures",
          "e+" in sext.value.text(), sext.value.text())
    fresh.close()
    fresh.deleteLater()
    app.processEvents()


    # --- the left panel, in rows that fit without scrolling -----------------
    #
    # Stack settings, After computing and Results are three full-width rows down
    # one column, each filling its width. They were tried side by side and it
    # was the wrong shape: the settings need about half the panel and three
    # buttons in a column need a fifth of it, so the two boxes could only be
    # made to fill the width by leaving a hole between them.
    ed = window.editor
    box = ed.form_box
    # Three, not five. The two slab thicknesses left this row in 4.70 for the
    # rows of the layers they belong to, where they are set in millimeters.
    spins = (ed.lam_min_spin, ed.lam_max_spin, ed.lam_step_spin)
    check("the wavelength numbers sit on one line",
          len({s.geometry().y() for s in spins}) == 1,
          f"{len({s.geometry().y() for s in spins})} row(s)")
    check("each caption sits above its own box, not beside it",
          all(_caption_above(box, s) for s in spins))
    check("the step box is the narrowest of them",
          ed.lam_step_spin.width() <= min(s.width() for s in spins[:2]),
          " / ".join(str(s.width()) for s in spins))
    check("and the slab boxes are out of the settings panel entirely",
          not ed.glass_mm_spin.isVisibleTo(box)
          and not ed.back_mm_spin.isVisibleTo(box))
    gap = ed.compute_btn.geometry().left() - ed.lam_step_spin.geometry().right()
    check("the stack actions share the fields' row with no hole before them",
          ed.compute_btn.geometry().left() > ed.lam_step_spin.geometry().right()
          and gap < 40, f"{gap} px between the last number and Compute")
    # Compute stopped spanning the row in 4.77, when the stack buttons had the
    # spare width taken out of them. What has to hold is that it starts where
    # the numbers end, which the check above tests, that it is narrower than the
    # row rather than filling it, and that the narrowing stopped at the label.
    label = ed.compute_btn.fontMetrics().horizontalAdvance(ed.compute_btn.text())
    check("and Compute is narrower than the row it shares with the numbers",
          ed.compute_btn.width() < box.width() // 2,
          f"{ed.compute_btn.width()} px of a {box.width()} px row")
    check("and its label survived the narrowing whole",
          ed.compute_btn.width() >= label + 4,
          f"{ed.compute_btn.width()} px for a label {label} px wide")

    # Load and Save act on the whole panel, so they sit above it. Anywhere below
    # the table they read as belonging to whatever box they landed in, and the
    # first thing anyone does on opening the tool is load a stack, not build one.
    top = min(ed.load_btn.geometry().top(), ed.save_btn.geometry().top())
    check("Load and Save sit above the layer table",
          top < ed.table.geometry().top(),
          f"buttons at y{top}, table at y{ed.table.geometry().top()}")
    check("and they are out of the stack-settings box",
          not box.geometry().contains(ed.save_btn.geometry().center()))

    # Two boxes in the stack panel, not three. What the cell does under light
    # moved to its own sub-tab in 4.61, because it is a different question from
    # how the stack is defined and it now has the thickness sweep under it.
    rows = [box] + [g for g in window.findChildren(QGroupBox)
                    if g.title() == "After computing"]
    rows.sort(key=lambda g: g.y())
    check("the stack panel holds the definition boxes and nothing else",
          [g.title() for g in rows] == ["Calculate spectra", "After computing"]
          and all(a.geometry().bottom() < b.y() for a, b in zip(rows, rows[1:])),
          " then ".join(f"{g.title()}@y{g.y()}" for g in rows))
    check("and their edges line up",
          len({g.x() for g in rows}) == 1 and len({g.width() for g in rows}) == 1,
          " / ".join(f"x{g.x()}w{g.width()}" for g in rows))

    # --- the tabs: stack and its fit, then Solar operation (5.4.3) ----------
    titles = [window.stack_tabs.tabText(i) for i in range(window.stack_tabs.count())]
    check("the optical stack splits into its definition and the fit to R and T",
          titles == ["Stack definition", "Fit R / T"], " | ".join(titles))
    check("and the top-level tab is named for what it holds",
          window.tabs.tabText(window.tabs.indexOf(window.stack_tabs)) == "Optical stack",
          window.tabs.tabText(window.tabs.indexOf(window.stack_tabs)))
    top = [window.tabs.tabText(i) for i in range(window.tabs.count())]
    acts = [a.text() for a in window.toolbar.actions() if a.text()]
    check("n,k tools is a toolbar menu, right of Sources",
          "Sources..." in acts and "n,k tools" in acts
          and acts.index("n,k tools") == acts.index("Sources...") + 1
          and "Optical constants (n, k)" not in top,
          " | ".join(acts))
    check("with the hover text asked for",
          window.act_nk.toolTip().startswith("Calculate n and k from measured R and T"),
          window.act_nk.toolTip()[:60])
    # plus Import raw data since 2026-11-01
    check("and one entry per former sub-tab, and Import raw data",
          [a.text() for a in window.nk_menu.actions()]
          == ["From measured R and T", "Kramers-Kronig", "Import raw data"])
    check("Solar operation is a tab of its own, right after Optical stack",
          window.tabs.indexOf(window.operation_tab)
          == window.tabs.indexOf(window.stack_tabs) + 1
          and top[window.tabs.indexOf(window.operation_tab)] == "Solar operation",
          " | ".join(top))

    # The fit panel stays set up while the user goes back to the stack.
    from tmm.fitting import ExperimentalData as _ED
    window.compute()
    window.open_fit_dialog()
    app.processEvents()
    panel = window.fit_page.dialog
    check("Fit R / T holds the fit panel, embedded",
          panel is not None and panel.embedded
          and window.fit_page.isAncestorOf(panel))
    _lam = np.linspace(float(window.last_lam.min()) + 5, float(window.last_lam.max()) - 5, 40)
    panel.Rexp = _ED(lam=_lam, values=np.full_like(_lam, 0.1))
    panel.r_files = [("r.csv", panel.Rexp)]
    panel.r_label.setText("r.csv")
    panel.use_r_check.setChecked(True)
    window.stack_tabs.setCurrentIndex(0)
    app.processEvents()
    window.stack_tabs.setCurrentWidget(window.fit_page)
    app.processEvents()
    check("and keeps its measurements across a visit to the stack",
          window.fit_page.dialog.Rexp is not None
          and window.fit_page.dialog.r_label.text() == "r.csv"
          and window.fit_page.dialog.use_r_check.isChecked())
    panel = window.fit_page.dialog
    check("Fit σ is offered only once its roughness or spread is enabled",
          not panel.fit_sigma_check.isEnabled() and not panel.fit_spread_check.isEnabled())
    panel.rough_check.setChecked(True)
    check("and is offered once it is", panel.fit_sigma_check.isEnabled())
    panel.rough_check.setChecked(False)
    panel.reject()
    check("Esc does not close a panel that lives on a tab", panel.isVisibleTo(window.fit_page))
    window.stack_tabs.setCurrentIndex(0)

    window.tabs.setCurrentWidget(window.operation_tab)
    app.processEvents()
    operation = next(g for g in window.findChildren(QGroupBox)
                     if g.title() == "Solar cell operation")
    check("the operation tab carries the currents",
          window.operation_tab.isAncestorOf(operation)
          and window.operation_tab.isAncestorOf(window.jsc_table))
    # The light belongs with the currents it decides, not in the toolbar with
    # the session-wide settings.
    check("the incident spectrum sits inside Solar cell operation",
          operation.isAncestorOf(window.spectrum_combo)
          and operation.isAncestorOf(window.intensity_spin)
          and operation.isAncestorOf(window.unit_combo))
    # Read off the layout rather than off pixels: the window is never shown in
    # this harness, so every geometry inside a scroll area is still zero and a
    # y-coordinate comparison compares 0 against 0.
    def row_of(widget, box):
        """Which row of `box`'s layout a widget sits in, directly or nested."""
        layout = box.layout()
        for i in range(layout.count()):
            item = layout.itemAt(i)
            if item.widget() is widget:
                return i
            sub = item.layout()
            if sub is not None:
                for j in range(sub.count()):
                    if sub.itemAt(j).widget() is widget:
                        return i
        return -1

    check("and above the currents it decides",
          0 <= row_of(window.spectrum_combo, operation) < row_of(window.jsc_table, operation),
          f"spectrum in row {row_of(window.spectrum_combo, operation)}, "
          f"currents in row {row_of(window.jsc_table, operation)}")
    check("and no longer on the toolbar",
          not window.toolbar.isAncestorOf(window.spectrum_combo))
    check("the loss budget opens from under the currents it itemizes",
          operation.isAncestorOf(window.loss_btn)
          and row_of(window.loss_btn, operation) > row_of(window.optics_table, operation),
          f"button in row {row_of(window.loss_btn, operation)}, "
          f"tables end at row {row_of(window.optics_table, operation)}")
    check("and the thickness sweep sits below them in the same tab",
          window.operation_tab.isAncestorOf(window.sweep_tab))
    sweep_box = next((g for g in window.operation_tab.findChildren(QGroupBox)
                      if g.title() == "Thickness sweep"), None)
    check("under a heading that says so", sweep_box is not None)
    check("the sweep no longer asks to be loaded",
          not hasattr(window.sweep_tab, "refresh_btn"))
    check("either layer can be swept on its own",
          window.sweep_tab.box_a.isCheckable() and window.sweep_tab.box_b.isCheckable()
          and window.sweep_tab.box_a.isChecked() and window.sweep_tab.box_b.isChecked())
    check("and the boxes are named for the layers, not for a grid",
          (window.sweep_tab.box_a.title(), window.sweep_tab.box_b.title())
          == ("Layer A", "Layer B"),
          f"{window.sweep_tab.box_a.title()} / {window.sweep_tab.box_b.title()}")
    span = window.sweep_tab.box_a.max_spin.value() - window.sweep_tab.box_a.min_spin.value()
    points = round(span / window.sweep_tab.box_a.step_spin.value()) + 1
    # About 25, not exactly: the step is rounded to a whole nanometer in 4.85,
    # so a 65 to 195 nm range steps by 5 and lands on 27 points rather than
    # 25.4. The count is a target for how fine the default sweep should be, and
    # a readable step is worth more than hitting it exactly.
    check("with about 25 points across a range centered on the stack's own thickness",
          20 <= points <= 30, f"{points} points over {span:.1f} nm")

    # 4.76: sweeping one layer while the other box pointed at the same layer
    # returned a flat line, because the unswept axis was written after the
    # swept one and overwrote it. The stack was identical at every point.
    from tmm.photocurrent import flux_on_grid, load_am15
    from tmm.sweep import jsc_sweep
    from tmm.example_device import (EXAMPLE_ACTIVE, EXAMPLE_GLASS_MM,
                                    EXAMPLE_LAYERS, EXAMPLE_THICKNESSES)
    sweep_lam = np.arange(325.0, 851.0, 10.0)
    sweep_flux = flux_on_grid(*load_am15(str(ROOT / "data" / "AM15.xls")), sweep_lam)
    sweep_n = mdb.stack_nk(EXAMPLE_LAYERS, sweep_lam)
    sweep_base = np.asarray(EXAMPLE_THICKNESSES, float)
    widths = np.linspace(240.0, 720.0, 5)

    def sweep_with(other):
        grid = jsc_sweep(sweep_n, sweep_base, sweep_lam, sweep_flux,
                         EXAMPLE_ACTIVE, widths, other,
                         np.array([sweep_base[other]]),
                         active_layer_idx=EXAMPLE_ACTIVE, n0=1.0,
                         is_front_glass=True,
                         d_front_nm=EXAMPLE_GLASS_MM * 1e6)
        return grid[:, 0]

    apart = sweep_with(1)
    together = sweep_with(EXAMPLE_ACTIVE)
    check("sweeping the absorber changes its photocurrent",
          np.ptp(apart) > 1.0, f"{np.ptp(apart):.2f} mA/cm² across 240 to 720 nm")
    check("and it does so whether or not the other box names the same layer",
          np.allclose(apart, together),
          f"{np.abs(apart - together).max():.2e} between them")
    raised = ""
    try:
        jsc_sweep(sweep_n, sweep_base, sweep_lam, sweep_flux, EXAMPLE_ACTIVE,
                  widths, EXAMPLE_ACTIVE, widths, active_layer_idx=EXAMPLE_ACTIVE,
                  n0=1.0, is_front_glass=True,
                  d_front_nm=EXAMPLE_GLASS_MM * 1e6)
    except ValueError as exc:
        raised = str(exc)
    check("sweeping one layer on both axes is refused, not averaged",
          "not defined" in raised, raised[:60] or "no error raised")
    # 4.77: several measurements of one spectrum are averaged onto their
    # common grid, and the spread between them is kept as the measurement
    # uncertainty the residual should be read against.
    from gui.fit_dialog import _average_repeats
    rng = np.random.default_rng(3)
    truth_lam = np.arange(400.0, 801.0, 5.0)
    truth = 0.15 + 0.03 * np.sin(truth_lam / 60.0)
    repeats = []
    for i, (lo, hi) in enumerate(((400, 800), (410, 800), (400, 790))):
        grid = np.arange(lo, hi + 1, 5.0)
        repeats.append((f"run{i}.csv", grid,
                        np.interp(grid, truth_lam, truth)
                        + rng.normal(0, 0.004, grid.size)))
    avg_lam, avg, avg_spread = _average_repeats(repeats)
    check("repeat measurements average onto the range they all cover",
          avg_lam.min() == 410.0 and avg_lam.max() == 790.0,
          f"{avg_lam.min():.0f} to {avg_lam.max():.0f} nm")
    on_truth = np.interp(avg_lam, truth_lam, truth)
    single = np.abs(np.interp(avg_lam, repeats[0][1], repeats[0][2]) - on_truth).mean()
    check("and the average is closer to the curve than any one of them",
          np.abs(avg - on_truth).mean() < single / 1.5,
          f"{np.abs(avg - on_truth).mean():.5f} against {single:.5f}")
    check("the spread between repeats is reported, since it bounds the fit",
          avg_spread is not None and abs(avg_spread.mean() - 0.004) < 0.002,
          f"{avg_spread.mean():.5f} against the 0.004 put in")
    check("and a single file reports no spread, having none",
          _average_repeats(repeats[:1])[2] is None)

    window.tabs.setCurrentWidget(window.stack_tabs)
    window.stack_tabs.setCurrentIndex(0)
    app.processEvents()

    # The buttons that act on the whole stack keep their full width; the ones
    # that edit it or run it gave up their spare padding in 4.77, and in 4.80
    # stopped giving up the label with it. The cap was applied to the width the
    # label itself asks for, which is below what it needs by construction, and a
    # QPushButton clips rather than elides: "Add layer" was drawn as "d la".
    full = [ed.load_btn, ed.save_btn, window.loss_btn, window.dataset_btn]
    check("the buttons that act on the whole stack are not clipped",
          all(b.width() >= b.sizeHint().width() for b in full),
          ", ".join(f"{b.text()} {b.width()}/{b.sizeHint().width()}" for b in full))
    # 5.4.7: the dataset choice sits beside the loss budget on Solar operation
    check("Impact of dataset choice sits beside Loss budget",
          window.dataset_btn.text() == "Impact of dataset choice..."
          and window.dataset_btn.parentWidget() is window.loss_btn.parentWidget(),
          window.dataset_btn.text())
    capped = [ed.add_btn, ed.insert_btn, ed.remove_btn, ed.compute_btn,
              window.fit_btn, window.export_btn]
    widths = [(b.text(), b.width(),
               b.fontMetrics().horizontalAdvance(b.text())) for b in capped]
    check("no narrowed button is drawn over its own label",
          all(w >= label + 4 for _, w, label in widths),
          ", ".join(f"{t} {w}/{label}" for t, w, label in widths if w < label + 4)
          or f"all {len(widths)} clear")
    check("and none of them keeps more than the label and its padding",
          all(w - label <= 40 for _, w, label in widths),
          ", ".join(f"{t} +{w - label}" for t, w, label in widths))
    check("the cap is a cap and not a target, so it never bites the label",
          all(b.maximumWidth() >= b.sizeHint().width() for b in capped),
          ", ".join(f"{b.text()} {b.maximumWidth()}/{b.sizeHint().width()}"
                    for b in capped if b.maximumWidth() < b.sizeHint().width())
          or f"all {len(capped)} clear")
    check("each of those says in full what it does, on hover",
          all(b.toolTip() for b in capped),
          ", ".join(b.text() for b in capped if not b.toolTip()) or
          f"all {len(capped)}")
    # A translated label is longer, and the cap was worked out from the English
    # one: "Dataset choice..." is "Eleccion del conjunto de datos..." in Spanish,
    # half as wide again. Switching language has to re-ask, not clip.
    from gui import i18n as _i18n
    _before = _i18n.current()
    for _lang in ("es", "zh"):
        _i18n.set_language(_lang)
        _i18n.retranslate(window)
        app.processEvents()
        _clipped = [b.text() for b in capped
                    if b.maximumWidth()
                    < b.fontMetrics().horizontalAdvance(b.text()) + 4]
        check(f"and the {_lang} labels are not clipped by the English cap",
              not _clipped, ", ".join(_clipped) or f"all {len(capped)} clear")
    _i18n.set_language(_before)
    _i18n.retranslate(window)
    app.processEvents()
    # And the other thing that changes the width of a label: the text size. The
    # cap is a pixel width measured against the font the button was built with,
    # so Large clipped every narrowed button until 4.84 re-measured them.
    _size_before = window.font_combo.currentData()
    for _key in ("large", "normal"):
        _at = window.font_combo.findData(_key)
        if _at < 0:
            continue
        window.font_combo.setCurrentIndex(_at)
        app.processEvents()
        _clipped = [b.text() for b in capped
                    if b.maximumWidth()
                    < b.fontMetrics().horizontalAdvance(b.text()) + 4]
        check(f"and no narrowed button is clipped at {_key} text size",
              not _clipped, ", ".join(_clipped) or f"all {len(capped)} clear")
    # The same change moves every width and height that was measured from the
    # font: capped numeric fields, table columns, table rows and the fixed
    # height of the one-row result tables. 4.85 re-measures all of them.
    from PySide6.QtGui import QFontMetrics as _FM
    from PySide6.QtWidgets import QAbstractSpinBox as _Spin
    _at = window.font_combo.findData("large")
    if _at >= 0:
        window.font_combo.setCurrentIndex(_at)
        app.processEvents()
        _tight = [str(b.property("widestValue")) for b in window.findChildren(_Spin)
                  if b.property("widestValue")
                  and b.maximumWidth()
                  < _FM(b.font()).horizontalAdvance(str(b.property("widestValue"))) + 10]
        check("and no capped numeric field is narrower than its widest value",
              not _tight, ", ".join(sorted(set(_tight))[:4]) or "all clear")
        _short = [t for t in (window.jsc_table, window.optics_table)
                  if t.height() < t.horizontalHeader().height() + t.rowHeight(0)]
        check("and the one-row result tables are as tall as the rows they draw",
              not _short, f"{len(_short)} clipped")
        # Height alone passed while the tables were broken: in 5.3.0 they were
        # capped narrower than their columns, a horizontal scrollbar appeared,
        # and it covered the one row inside a correct height. So the width is
        # checked too, column by column, and the scrollbar is checked directly.
        _narrow = []
        for _t in (window.jsc_table, window.optics_table):
            _hh = _t.horizontalHeader()
            for _c in range(_t.columnCount()):
                _need = max(_hh.sectionSizeHint(_c), _t.sizeHintForColumn(_c))
                if _t.columnWidth(_c) < _need:
                    _narrow.append(f"{_t.horizontalHeaderItem(_c).text()} "
                                   f"{_t.columnWidth(_c)}<{_need}")
        check("and every result column is as wide as its heading and its value",
              not _narrow, ", ".join(_narrow[:3]) or "all clear")
        check("and neither table can show a scrollbar over its row",
              all(t.horizontalScrollBarPolicy()
                  == Qt.ScrollBarPolicy.ScrollBarAlwaysOff
                  for t in (window.jsc_table, window.optics_table)))
        check("and the two tables are drawn to one width",
              window.jsc_table.width() == window.optics_table.width()
              and 2 * window.optics_table.columnWidth(0)
              == 5 * window.jsc_table.columnWidth(0),
              f"{window.jsc_table.width()} / {window.optics_table.width()} px")
    window.font_combo.setCurrentIndex(window.font_combo.findData(_size_before))
    app.processEvents()

    # Whole nanometers in the sweep, as in the stack table since 4.71.
    from gui.sweep_tab import LayerRangeBox as _RangeBox
    _box = window.sweep_tab.findChildren(_RangeBox)[0]
    _box._apply_range_for_value(130.0)
    check("a 130 nm layer sweeps in whole nanometers",
          (_box.min_spin.text(), _box.max_spin.text(), _box.step_spin.text())
          == ("65", "195", "5"),
          " / ".join((_box.min_spin.text(), _box.max_spin.text(),
                      _box.step_spin.text())))
    _box._apply_range_for_value(3.0)
    check("and a monolayer keeps the fractions it needs",
          _box.step_spin.text() == "0.125", _box.step_spin.text())
    # Not "the row fits inside the table's width": whether it does depends on
    # the font, and this runs with the offscreen fallback, which is about 1.7x
    # wider than the Segoe UI the application actually gets. On a font wide
    # enough the row of five numbers plus three buttons is genuinely wider than
    # the layer table and the panel does grow. What must hold either way is the
    # guarantee the splitter exists to give: the figures keep their floor.
    plots = window.splitter.sizes()[1]
    from PySide6.QtCore import Qt as _Qt2
    check("and the figures keep their minimum width whatever the panel asks",
          plots >= window.NARROW_PLOT_WIDTH
          or window.splitter.orientation() == _Qt2.Orientation.Vertical,
          f"{plots} px of plot, floor {window.MIN_PLOT_WIDTH}, "
          f"editor asks {ed.sizeHint().width()} of {ed.natural_width()}")

    # --- the R/T/A legend ---------------------------------------------------
    #
    # It used to sit in the top-right corner of the axes, where A total and T
    # both run for some stacks, so it covered data. Above the frame in one row
    # it cannot overlap anything.
    axis = window.rta_plot.ax_main
    legend = axis.get_legend()
    check("the R/T/A plot has a legend", legend is not None)
    if legend is not None:
        window.rta_plot.figure.canvas.draw()
        lb = legend.get_window_extent()
        ab = axis.get_window_extent()
        labels = [x.get_text() for x in legend.get_texts()]
        check("the legend sits above the axes, not over the curves",
              lb.y0 >= ab.y1 - 1.0, f"legend from y={lb.y0:.0f}, axes top y={ab.y1:.0f}")
        check("and it is a single row",
              getattr(legend, "_ncols", None) == len(labels),
              f"{getattr(legend, '_ncols', '?')} columns for {len(labels)} entries")
        check("the front-stack curves no longer say PVK",
              not any("PVK" in x for x in labels), " | ".join(labels))
        check("nor read as the model's own T",
              "T (model)" not in labels and "T front stack" in labels,
              " | ".join(labels))
        colours = {line.get_label(): line.get_color() for line in axis.get_lines()}
        wanted = ("Rtotal", "Ttotal", "Atotal", "T front stack")
        distinct = {colours.get(k) for k in wanted}
        check("and every curve on the axes is its own color",
              len(distinct) == 4 and None not in distinct,
              str(sorted(c for c in distinct if c)))
    headers = [window.optics_table.horizontalHeaderItem(i).text() for i in range(2)]
    check("the results table agrees with the plot's wording",
          headers == ["T front stack", "Tf into absorber"], " | ".join(headers))

    # --- the Help tab carries the indoor procedure --------------------------
    #
    # The steps live in DOCUMENTATION.md, which the Help tab renders, so this
    # checks the rendered text rather than the file: a section that stops being
    # reachable from inside the application has stopped being help.
    from PySide6.QtWidgets import QTextBrowser

    from gui.help_tab import HelpTab

    _help = HelpTab()
    # Manuals render on first show since 5.0, so a test that never shows one has
    # to ask. ensure_rendered is what showEvent calls.
    _help.ensure_rendered()
    # The manual shows one section at a time since 2026-11-25; open the one
    # that holds the procedure, as a reader would from the contents list.
    _help.show_section_containing("Testing a stack under indoor light")
    app.processEvents()
    _doc = _help.findChild(QTextBrowser).toPlainText()
    steps = ["Measure your lamp's spectrum", "Load spectrum...",
             "Set the level in lux", "Narrow the wavelength range to the lamp",
             "Read the Consistency tab", "LED-B3"]
    missing = [s for s in steps if s not in _doc]
    check("the Help tab carries the indoor measurement procedure",
          "Testing a stack under indoor light" in _doc and not missing,
          f"{len(steps) - len(missing)} of {len(steps)} steps"
          + (f", missing {missing}" if missing else ""))
    check("including the number that stops anyone dimming AM1.5G",
          "183" in _doc and "62.6 to 65.5" in _doc)
    _help.deleteLater()
    app.processEvents()

    # --- where the controls sit, and how tall everything is -----------------
    #
    # Every Show strip belongs under the curves it acts on. They used to sit
    # below the wrong panel because two figures shared one canvas and nothing
    # could be put between them. They are separate canvases now, and there are
    # two strips: one for R/T/A, one for the per-layer loss budget.
    # The plot column sits inside a scroll area, so the splitter's second widget
    # is that scroll area and the column proper is its viewport widget.
    column = window.right_scroll.widget().layout()
    order = [type(column.itemAt(i).widget()).__name__ for i in range(column.count())]
    check("each Show strip sits directly under the plot it acts on",
          order == ["RTAPlot", "CurveVisibilityBar", "LayerAbsorptancePlot",
                    "CurveVisibilityBar", "ProfilePlot", "WavelengthPicker"],
          " -> ".join(order))
    check("and the plot column can scroll when it does not fit",
          window.splitter.widget(1) is window.right_scroll
          and window.right_scroll.widgetResizable(),
          f"{type(window.splitter.widget(1)).__name__}, resizable")

    # The loss budget names every layer that absorbs anything, by material, and
    # marks which one is the absorber. Naming them by index as well is what
    # keeps two ITO electrodes in a semitransparent stack apart.
    keys = [line.get_label() for line in window.parasitic_plot.ax.get_lines()
            if not line.get_label().startswith("_")]
    check("the loss budget draws one named curve per absorbing layer",
          len(keys) >= 3 and any("parasitic total" == k for k in keys),
          ", ".join(keys))
    # Exactly one, and read off the figure rather than off the editor: the
    # editor's stack can have moved on since the last compute, and the question
    # here is what the panel is showing.
    marked = [k for k in keys if k.endswith(", absorber")]
    check("and marks exactly one curve as the absorber",
          len(marked) == 1, ", ".join(marked) or "none marked")
    check("every key carries its layer index",
          all(k.startswith("[") for k in keys if k != "parasitic total"),
          ", ".join(k for k in keys if k != "parasitic total")[:70])
    check("the loss budget's y axis is an absorptance in percent",
          "%" in window.parasitic_plot.ax.get_ylabel(),
          window.parasitic_plot.ax.get_ylabel())

    # Every plot in the column carries a floor, and the floor costs nothing.
    #
    # Until 4.51 none of them did, on the reasoning that a minimum height in a
    # column that cannot scroll is not a floor under one figure but a fixed
    # slice taken out of its neighbors: the energy check's 160 px left the
    # R/T/A figure 71 px tall on a 1366x768 screen. That reasoning was right
    # about a column that cannot scroll, and it had the side effect that the
    # figures would shrink toward nothing rather than let the column overflow,
    # so the control strips underneath were pushed off the bottom instead. The
    # column scrolls now, which turns the floor from a tax on the neighbors
    # into the thing that makes the scrollbar appear at all.
    #
    # What has to stay true is the property the old check was really protecting:
    # the window's minimum must not grow, because a window that cannot be made
    # as small as the screen cannot be placed on it. The scroll area absorbs the
    # floors, so the minimum is identical with and without them.
    floors = {n: getattr(window, n).minimumHeight()
              for n in ("rta_plot", "parasitic_plot", "profile_plot")}
    check("every plot in the column carries a readable floor",
          all(v >= 120 for v in floors.values()), str(floors))
    before = window.minimumSizeHint()
    for name in floors:
        getattr(window, name).setMinimumHeight(0)
    app.processEvents()
    after = window.minimumSizeHint()
    for name, v in floors.items():
        getattr(window, name).setMinimumHeight(v)
    app.processEvents()
    check("and the scroll area absorbs them, so the window minimum is unchanged",
          before == after,
          f"{before.width()}x{before.height()} with, "
          f"{after.width()}x{after.height()} without")

    # 1920x1080 at 150% Windows scaling is a 1280x720 logical desktop, which is
    # the display this was reported from. The minimum has to fit inside it with
    # the taskbar and title bar taken off, or the window cannot be placed.
    check("and the window fits a 1366x768 screen",
          window.minimumSizeHint().height() < 700
          and window.minimumSizeHint().width() < 1300,
          f"{window.minimumSizeHint().width()}x{window.minimumSizeHint().height()}")

    # The theme control carries a drawn sun, moon and split disc rather than a
    # typed glyph, so all three take the palette's ink and none of them depends
    # on which emoji font the machine happens to have.
    icons = [window.theme_combo.itemIcon(i).isNull()
             for i in range(window.theme_combo.count())]
    check("every theme in the list carries an icon",
          window.theme_combo.count() == 3 and not any(icons),
          f"{icons}")

    # A row has to contain what is put in it. The vertical header defaulted to
    # 30 px while every cell widget asked for 34, so each overflowed its row and
    # the columns came out staggered down the table.
    table = window.editor.table
    from gui.stack_editor import COL_MATERIAL, COL_D, COL_SIGMA
    overflow = []
    for row in range(table.rowCount()):
        for col in (COL_MATERIAL, COL_D, COL_SIGMA):
            widget = table.cellWidget(row, col)
            if widget is not None and widget.height() > table.rowHeight(row):
                overflow.append(f"r{row}c{col} {widget.height()}>{table.rowHeight(row)}")
    check("no cell widget is taller than the row holding it",
          not overflow, ", ".join(overflow[:4]) or
          f"rows {table.rowHeight(0)} px, widgets fit")

    # 4.37 took about a fifth off the controls. Bounds rather than exact
    # numbers, since the font comes from the system.
    button_h = window.editor.add_btn.sizeHint().height()
    field_h = window.editor.glass_mm_spin.sizeHint().height()
    check("buttons are about a fifth shorter than they were",
          button_h <= 32, f"{button_h} px, was 38")
    check("and so are the fields", field_h <= 33, f"{field_h} px, was 37")

    # --- choosing what each figure draws ------------------------------------
    #
    # Both figures used to decide for you: five curves on one axes whether or
    # not you wanted them, and five wavelengths chosen by linspace.
    bar, picker = window.rta_curves, window.profile_wl
    axis = window.rta_plot.ax_main
    labels = list(bar._boxes)
    check("every curve on the R/T/A plot has a box",
          labels == [ln.get_label() for ln in axis.get_lines()],
          " | ".join(labels))
    # The names are plain here and spelled per renderer: mathtext on the figure,
    # HTML on the checkbox. Both come from this one list.
    from gui.notation import mathify, richify

    check("the R/T/A quantities carry subscripts where they are drawn",
          mathify("Rtotal") == "$R_{total}$"
          and richify("Tf into absorber") == "T<sub>f</sub> into absorber"
          and {"Rtotal", "Ttotal", "Atotal"} <= set(labels),
          " | ".join(mathify(x) for x in labels))
    check("and the plain word total is left alone in prose",
          richify("A total of five materials were clamped")
          == "A total of five materials were clamped")
    check("the two front-stack curves no longer both say into absorber",
          sum("into absorber" in x for x in labels) == 1
          and "T front stack" in labels, " | ".join(labels))

    bar._boxes["Ttotal"].setChecked(False)
    app.processEvents()
    hidden = [ln.get_label() for ln in axis.get_lines() if not ln.get_visible()]
    keys = [x.get_text() for x in axis.get_legend().get_texts()]
    check("unticking a curve hides it", hidden == ["Ttotal"], str(hidden))
    check("and takes its key out of the legend",
          not any("T_{total}" in k for k in keys), " | ".join(keys))
    window.compute()
    app.processEvents()
    check("a curve hidden on purpose stays hidden across a recompute",
          not dict((ln.get_label(), ln) for ln in axis.get_lines())["Ttotal"].get_visible())
    bar._boxes["Ttotal"].setChecked(True)
    app.processEvents()
    check("and comes back when it is ticked again",
          dict((ln.get_label(), ln) for ln in axis.get_lines())["Ttotal"].get_visible()
          and any("T_{total}" in x.get_text()
                  for x in axis.get_legend().get_texts()))

    # the profile picker: the default is what the figure did before it existed
    lam = window.last_lam
    want = [round(v) for v in np.linspace(lam.min(), lam.max(), 5)]
    check("the profile still defaults to five evenly spaced wavelengths",
          [round(v) for v in picker.values()] == want,
          f"{[round(v) for v in picker.values()]} against {want}")
    drawn = lambda: [ln.get_label() for ln in window.profile_plot.ax.get_lines()]
    check("and draws one curve for each", len(drawn()) == 5, str(drawn()))

    picker.spins[0].setValue(410.0)
    app.processEvents()
    check("typing a wavelength moves that curve", "410 nm" in drawn(), str(drawn()))
    picker.boxes[5].setChecked(True)
    app.processEvents()
    check("and the spare slot adds a sixth", len(drawn()) == 6, str(drawn()))
    picker.boxes[0].setChecked(False)
    picker.boxes[5].setChecked(False)
    app.processEvents()
    check("unticking removes them again", len(drawn()) == 4, str(drawn()))
    check("the spare does not duplicate one of the five",
          picker.spins[5].value() not in [s.value() for s in picker.spins[:5]],
          f"spare {picker.spins[5].value():.0f} against "
          f"{[round(s.value()) for s in picker.spins[:5]]}")
    for b in picker.boxes[:5]:
        b.setChecked(True)
    picker.reset_btn.click()
    app.processEvents()
    check("Reset puts the even spread back",
          [round(v) for v in picker.values()] == want,
          f"{[round(v) for v in picker.values()]} against {want}")

    # --- the Kramers-Kronig column ------------------------------------------
    #
    # Whether a material's tabulated n follows from its own k, per layer, where
    # the layer is chosen. The column sits between the material and its
    # thickness because it qualifies the material, and the thickness column paid
    # for it.
    from gui.stack_editor import COL_D, COL_KK, COL_MATERIAL, STACK_HEADERS

    headers = [h for h, _ in STACK_HEADERS]
    check("the data column sits between the material and its thickness",
          COL_MATERIAL < COL_KK < COL_D and headers[COL_KK] == "Data",
          " | ".join(headers))
    # Not an absolute pixel count: the 40% cut takes the widget request from
    # 110 to 66, and what is drawn is the larger of that and the width the
    # header text needs, which depends on the font. On Segoe UI that floor is
    # 76 px; on the offscreen fallback it is wider. So the assertion is that
    # nothing beyond the floor is being spent.
    from PySide6.QtGui import QFontMetrics

    # 4.70 put the unit in the cell, so the column holds "1000.00 nm" rather
    # than "1000.00" and the heading shrank from "d (nm)" to "d". The figure to
    # hold it to is the width of a value and its unit, not a fixed count.
    floor = (QFontMetrics(ed.table.font()).horizontalAdvance("10.000 mm")
             + ed._SPIN_CHROME + ed._HEADER_PADDING)
    check("and the thickness column is sized for a slab's millimeters",
          ed.table.columnWidth(COL_D) <= floor,
          f"d is {ed.table.columnWidth(COL_D)} px against {floor}")
    verdicts = [ed.table.item(r, COL_KK) for r in range(ed.table.rowCount())]
    check("every row carries a verdict",
          all(v is not None and v.text() for v in verdicts),
          ", ".join(v.text() if v else "-" for v in verdicts))
    check("with both checks behind it in the tooltip",
          all("Kramers-Kronig" in v.toolTip() and "Sub-gap" in v.toolTip()
              for v in verdicts))
    check("and the cell is a readout, not a field",
          not (verdicts[0].flags() & Qt.ItemFlag.ItemIsEditable))

    # the verdict has to follow the material, including for a row that moved.
    #
    # This used to switch the row to Air and assert the cell changed to n/a. It
    # stopped testing anything in 4.60: the row holds the Minenkov ITO, which is
    # refused a Kramers-Kronig grade from that version on because its tabulation
    # runs past its free-carrier crossover, so the cell already read n/a and the
    # check compared n/a against n/a. Switching to a material that is graded
    # keeps the assertion about the cell restating rather than about one
    # particular word. The other material is one the verdict separates from
    # the Minenkov ITO, which is Inconsistent at the 1.5% limit of 5.4.13.
    row = 1
    combo = ed.table.cellWidget(row, COL_MATERIAL)
    was = ed.table.item(row, COL_KK).text()
    combo.setCurrentText("ITO [1.7e19 cm⁻³] (Holman 2013)")
    app.processEvents()
    now = ed.table.item(row, COL_KK).text()
    check("changing a layer's material restates its verdict",
          now not in ("", "n/a") and now != was, f"{was} -> {now}")
    combo.setCurrentText("ITO (Minenkov 2024)")
    app.processEvents()
    check("and changing it back restores the old one",
          ed.table.item(row, COL_KK).text() == was,
          f"{ed.table.item(row, COL_KK).text()} against {was}")

    # a material registered at runtime has no row in any sheet, so the grade has
    # to come from the database or it would come from nowhere
    live = window.db.kk_quality(window.db.names[0])
    check("the database grades a material directly, not only from the sheet",
          hasattr(live, "grade") and (live.graded or bool(live.note)),
          live.label())

    # The case the second axis exists for: CsPbI3:Eu gamma-phase (Valastro
    # 2021) passes Kramers-Kronig and its absorption never falls below 6.0e3 /cm
    # in the 104 nm past its edge. A cell that showed only the first would be
    # telling a reader the opposite of the truth. (MAPbI3 (Ball 2015) was this
    # case until 5.4.7 removed it, and CsPbI3 delta-phase on Si (Yuan 2020)
    # until 5.4.11 found it Inconsistent on the local residual.)
    ball = "CsPbI₃:Eu γ-phase [1.74] (Valastro 2021)"
    check("the example column is in the workbook", ball in window.db.names)
    if ball in window.db.names:
        kk = window.db.kk_quality(ball)
        floor = window.db.sub_gap_quality(ball)
        worst = window.db.data_quality(ball)
        check("a column can pass Kramers-Kronig and fail its sub-gap",
              kk.grade == "Consistent" and floor.grade == "Severe",
              f"KK {kk.grade}, sub-gap {floor.grade}")
        check("and the cell shows the worse of the two, not the flattering one",
              worst.grade == floor.grade, worst.grade)
        row = 3
        combo = ed.table.cellWidget(row, COL_MATERIAL)
        keep = combo.currentText()
        combo.setCurrentText(ball)
        app.processEvents()
        # and names the axis it came from, since 4.83: a pair fitted in this
        # application is Kramers-Kronig consistent by construction and can still
        # read Severe from the other check, which was read as "the extraction
        # produces bad pairs" the first time it happened.
        # startswith: this column stops short of the stack's range, so the cell
        # goes on to say "+ held", which is a coverage flag and not the grade
        check("which is what the table actually draws, with its axis named",
              ed.table.item(row, COL_KK).text().startswith("Severe (sub-gap)"),
              ed.table.item(row, COL_KK).text())
        combo.setCurrentText(keep)
        app.processEvents()

    # and the Consistency tab prices it in photocurrent rather than only grading
    from tmm.checks import check_data_quality

    verdict = check_data_quality(window.db, [ball], active_name=ball)
    check("the Consistency tab warns about a floored material",
          verdict.status == "warn" and "Severe" in verdict.detail,
          verdict.detail[:70])
    clean = check_data_quality(window.db, ["MAPbI₃ [1.61] (Haddad 2020)"])
    check("and passes a clean one", clean.status == "ok", clean.detail)

    # --- the results read across, not down ----------------------------------
    #
    # A quantity per column with its value under it. Six results down two tables
    # was eight rows and about 360 px of panel, most of it a left-hand column
    # repeating the word the header had already said.
    check("the Jsc results are five columns of one row",
          window.jsc_table.rowCount() == 1 and window.jsc_table.columnCount() == 5,
          f"{window.jsc_table.rowCount()}x{window.jsc_table.columnCount()}")
    check("the optics results are two columns of one row",
          window.optics_table.rowCount() == 1 and window.optics_table.columnCount() == 2)
    # isHidden, not isVisible: isVisible is False for any widget whose ancestors
    # are not shown, which offscreen is all of them. isHidden reports what was
    # actually asked for. The same distinction cost this codebase 22 px of table
    # minimum width once already.
    check("the unit is the row label, not a fifth column",
          not window.jsc_table.verticalHeader().isHidden()
          and window.jsc_table.verticalHeaderItem(0).text() == "mA/cm²",
          window.jsc_table.verticalHeaderItem(0).text())
    # the first version of this fixed the height from the vertical header's
    # 30 px default while the row is 39, and cut every value in half
    for label, table in (("Jsc", window.jsc_table), ("optics", window.optics_table)):
        needed = (table.horizontalHeader().height() + table.rowHeight(0)
                  + 2 * table.frameWidth())
        check(f"the {label} row is not clipped by the widget's own height",
              table.height() >= needed, f"{table.height()} px against {needed}")

    # A height budget rather than a comparison against this run's viewport: the
    # viewport offscreen is not the viewport on a real 1000 px window, so the
    # honest thing to guard is that the content stays under what such a window
    # leaves once the toolbar, the tab bar and the margins are taken off. It was
    # 1008 px before the results were turned on their side, which is why the
    # panel had to be scrolled to reach the status line.
    tall = window.left_scroll.widget().sizeHint().height()
    check("the whole panel stays inside a 1000 px window's height",
          tall <= 900, f"{tall} px of content, budget 900, was 1008")

    # --- the shelf headings say what the tags under them mean ---------------
    #
    # "MAPbI₃ [1.61] (Ghimire 2017)" carries a gap and a source and labels
    # neither, so 1.61 could be anything. The heading is the one place to say it
    # once per shelf. It lives in a data role rather than in the item's text, so
    # findText and the header guard keep seeing a plain category name.
    from gui.material_combo import LEGEND_ROLE

    model = combo.model()
    heads = [i for i in range(model.rowCount())
             if not (model.item(i).flags() & Qt.ItemFlag.ItemIsEnabled)]
    legends = {model.item(i).text(): model.item(i).data(LEGEND_ROLE) for i in heads}
    check("every shelf heading carries a legend",
          all(legends.values()), f"{len(heads)} shelves")
    check("an absorber shelf explains the bracket",
          legends.get("Perovskite absorbers", "").startswith("[gap in eV]"),
          legends.get("Perovskite absorbers"))
    check("a shelf with no gaps does not advertise one",
          "[gap" not in (legends.get("Metals") or ""), legends.get("Metals"))
    check("the legend stays out of the item text",
          combo.findText("Perovskite absorbers") >= 0
          and all("[gap" not in model.item(i).text() for i in heads))

    # --- the colorblind theme -----------------------------------------------
    #
    # The five colors were already colorblind safe. What this mode adds is a
    # second channel, so the thing to check is that the channel exists and that
    # it goes away again.
    from gui.theme import (apply_plot_style, patterns_on, role_line,
                           series_marker, series_style)

    apply_plot_style("cb")
    check("the pattern theme turns patterns on", patterns_on())
    dashes = [tuple(series_style(i)["dashes"]) for i in range(5)]
    check("five series get five different dash patterns",
          len(set(dashes)) == 5, str(len(set(dashes))))
    check("and five different markers",
          len({series_marker(i) for i in range(5)}) == 5)
    roles = [tuple(role_line(r).get("dashes", ())) for r in ("R", "T", "A", "err")]
    check("R, T, A and the residual are four different shapes",
          len(set(roles)) == 4, str(roles))
    apply_plot_style("light")
    check("and the ordinary theme is color only",
          not patterns_on() and "dashes" not in series_style(0)
          and series_marker(3) == "o")

    # a live figure has to follow, since rcParams only reach figures made later
    from gui.theme import restyle_figures

    line = _tagged(window, "optiqe:T")
    check("the transmittance curve is tagged on a live figure", line is not None)
    if line is not None:
        was = line.get_linestyle()
        restyle_figures(window, "cb")
        check("switching to the pattern theme restyles a figure already drawn",
              line.get_linestyle() != "-", f"{was} -> {line.get_linestyle()}")
        restyle_figures(window, "light")
        check("and switching back makes it solid again",
              line.get_linestyle() == "-" and str(line.get_marker()) == "None",
              f"{line.get_linestyle()} {line.get_marker()}")
    # A legend does not draw the artist it describes: it builds its own copy at
    # creation and nothing keeps the two in step afterwards. Restyling the lines
    # alone changed every curve and left the key describing the previous theme,
    # which is worse than no key. Checked in both directions, since going back
    # has to undo it.
    def _legend_agrees(axis):
        legend = axis.get_legend()
        if legend is None:
            return True, "no legend"
        swatches = (getattr(legend, "legend_handles", None)
                    or getattr(legend, "legendHandles", None) or [])
        lines = {ln.get_label(): ln for ln in axis.get_lines()}
        wrong = []
        for swatch, label in zip(swatches, legend.get_texts()):
            line = lines.get(label.get_text())
            if line is None or not hasattr(swatch, "get_dashes"):
                continue
            if (line.get_color() != swatch.get_color()
                    or line.get_linestyle() != swatch.get_linestyle()
                    or str(line.get_marker()) != str(swatch.get_marker())):
                wrong.append(label.get_text())
        return not wrong, ", ".join(wrong) or "all agree"

    axis = window.rta_plot.ax_main
    for mode in ("cb", "light"):
        restyle_figures(window, mode)
        agrees, detail = _legend_agrees(axis)
        check(f"the legend keys follow the curves into the {mode} theme",
              agrees, detail)

    # The object check above passed once while the drawn legend was still
    # wrong, so it is not enough on its own. A key is about a centimeter of
    # line and a dash is specified in points then scaled by the line width, so
    # a correctly styled swatch can be one dash long and render as a solid
    # line. What follows looks at pixels, and at the handle length that decides
    # whether a pattern can be seen at all.
    import io

    import matplotlib.image as mpimg

    def _legend_band():
        buffer = io.BytesIO()
        window.rta_plot.figure.savefig(buffer, format="png", dpi=100)
        buffer.seek(0)
        return mpimg.imread(buffer)[:60, :, :3]

    restyle_figures(window, "dark")
    dark_band, dark_handle = _legend_band(), axis.get_legend().handlelength
    restyle_figures(window, "cb")
    cb_band, cb_handle = _legend_band(), axis.get_legend().handlelength
    check("the drawn legend really changes with the theme",
          dark_band.shape == cb_band.shape
          and float(np.abs(dark_band - cb_band).max()) > 0.02,
          f"largest pixel change {float(np.abs(dark_band - cb_band).max()):.3f}"
          if dark_band.shape == cb_band.shape else "band sizes differ")
    check("and the keys get long enough to show a dash in the pattern theme",
          cb_handle > dark_handle, f"{dark_handle} -> {cb_handle}")

    # Matched on the lines themselves, not against the legend text: the keys are
    # spelled in mathtext and the curves carry the plain name, so comparing the
    # two found nothing and the check passed on an empty set.
    drawn_lines = [ln for ln in axis.get_lines()
                   if ln.get_label() and not ln.get_label().startswith("_")]
    styles = {(ln.get_color(),
               tuple(getattr(ln, "_unscaled_dash_pattern", (0, None))[1] or ()))
              for ln in drawn_lines}
    check("no two curves share a color and a dash in the pattern theme",
          len(styles) == len(drawn_lines),
          f"{len(styles)} distinct of {len(drawn_lines)}")
    restyle_figures(window, "cb")
    gold = {ln.get_color() for ln in axis.get_lines()
            if "into absorber" in ln.get_label()}
    check("and a curve whose color was chosen keeps it through the switch",
          gold == {"#FFB000"}, str(sorted(gold)))
    restyle_figures(window, "light")

    other = _tagged(window, None)
    check("an untagged line is left alone by the restyle",
          other is None or not (other.get_gid() or "").startswith("optiqe:"))

    # a secondary curve, a fit over its own points or a reference over an
    # extracted one, has to stay dashed even where nothing else is: solid would
    # let it compete with the thing it is drawn against
    for mode in ("light", "cb"):
        apply_plot_style(mode)
        check(f"a secondary curve keeps a dash in the {mode} theme",
              all(tuple(series_style(i, dashed=True)["dashes"]) not in ((), None)
                  for i in range(5)))
    apply_plot_style("light")


    # === the materials list, its tick boxes and the n,k plot =================
    #
    # The point of the feature is that a verdict is a summary. Two datasets can
    # both grade Very good and still disagree about the photocurrent, and the
    # reason shows in the curves. So what is checked is that a selection can be
    # made and survives filtering, and that the plot draws k logarithmically,
    # which is the only scale on which a floor at 1e-3 looks different from a
    # clean fall through 1e-6.
    from gui.sources_dialog import SourcesDialog, COL_PICK
    from gui.nk_plot_dialog import NkPlotDialog
    from PySide6.QtCore import Qt as _Qt

    sd = SourcesDialog(window.sources, db=window.db)
    heads = [sd.table.horizontalHeaderItem(c).text()
             for c in range(sd.table.columnCount())]
    check("the materials list has an unlabelled tick column first",
          heads[0] == "" and heads[1] == "Material", " | ".join(heads[:3]))
    check("and every material in the workbook is listed",
          sd.table.rowCount() == len(window.db.names),
          f"{sd.table.rowCount()} rows against {len(window.db.names)} materials")

    wanted = [n for n in window.db.names if n.startswith("MAPbI₃")][:4]
    for r in range(sd.table.rowCount()):
        if sd.table.item(r, COL_PICK + 1).text() in wanted:
            sd.table.item(r, COL_PICK).setCheckState(_Qt.CheckState.Checked)
    check("ticking rows selects those materials",
          sorted(sd.selected_materials()) == sorted(wanted),
          f"{len(sd.selected_materials())} of {len(wanted)}")

    # The trap: a tick is stored by row in the obvious implementation, and the
    # first filter change throws every one of them away, which is exactly when
    # a comparison is being set up.
    sd.search.setText("ITO")
    sd.search.setText("")
    check("and the ticks survive refiltering the table",
          sorted(sd.selected_materials()) == sorted(wanted),
          f"{len(sd.selected_materials())} left")
    sd._clear_ticks()
    check("clearing the ticks empties the selection", sd.selected_materials() == [])

    plot = NkPlotDialog(window.db, wanted)
    check("the n,k plot draws one curve per material in both panels",
          len(plot.ax_n.lines) == len(wanted)
          and len(plot.ax_k.lines) == len(wanted),
          f"{len(plot.ax_n.lines)} n and {len(plot.ax_k.lines)} k")
    check("k is on a logarithmic axis and n is not",
          plot.ax_k.get_yscale() == "log" and plot.ax_n.get_yscale() == "linear",
          f"n {plot.ax_n.get_yscale()}, k {plot.ax_k.get_yscale()}")
    check("and the two share one wavelength axis",
          plot.ax_k.get_shared_x_axes().joined(plot.ax_n, plot.ax_k))
    check("the legend stacks rather than running off the figure",
          plot.ax_n.get_legend() is not None
          and getattr(plot.ax_n.get_legend(), "_ncols", 1) == 1)
    plot._copy()
    pasted = QApplication.clipboard().text().splitlines()
    check("copying the plotted data gives a wavelength column and n,k per material",
          pasted[0].split("	")[0] == "wavelength_nm"
          and len(pasted[0].split("	")) == 1 + 2 * len(wanted),
          pasted[0][:70])
    plot.deleteLater()
    sd.deleteLater()
    app.processEvents()


    # === hand-set fit windows on the IQE panel ===============================
    #
    # The number at stake is fC(0), which is what this tool is published on. So
    # the checks are about the two ways this control can lie: silently applying
    # a window nobody asked for, and silently ignoring one somebody did.
    ct = window.collection_tab
    check("the IQE panel searches its own fit windows by default",
          ct.auto_ranges_check.isChecked() and ct.fit_windows() == {},
          str(ct.fit_windows()))
    check("and the range boxes are grayed out while it does",
          not ct.range_inputs["strong"][0].isEnabled())
    check("there is one range per overridable analysis",
          sorted(ct.range_inputs) == ["moment", "strong", "urbach", "weak"],
          ", ".join(sorted(ct.range_inputs)))

    ct.auto_ranges_check.setChecked(False)
    check("unticking auto ranges enables them",
          ct.range_inputs["strong"][0].isEnabled())
    check("but an empty range is still not an instruction",
          ct.fit_windows() == {}, str(ct.fit_windows()))

    ct.range_inputs["strong"][0].setValue(95.0)
    ct.range_inputs["strong"][1].setValue(130.0)
    check("a filled range reaches the analysis",
          ct.fit_windows() == {"strong": (95.0, 130.0)}, str(ct.fit_windows()))
    # Half a pair is someone part way through typing. Acting on it would fit a
    # window with one end at zero and report the answer as if it were asked for.
    ct.range_inputs["weak"][0].setValue(500.0)
    check("and half a pair is ignored rather than guessed at",
          "weak" not in ct.fit_windows(), str(ct.fit_windows()))
    ct.range_inputs["weak"][1].setValue(400.0)
    check("so is a range whose ends are the wrong way round",
          "weak" not in ct.fit_windows(), str(ct.fit_windows()))

    saved = ct.settings()["fit_ranges"]
    ct.auto_ranges_check.setChecked(True)
    ct.range_inputs["strong"][0].setValue(0.0)
    ct.apply_settings({"fit_ranges": saved})
    check("the ranges are saved and restored with the project",
          not ct.auto_ranges_check.isChecked()
          and ct.fit_windows().get("strong") == (95.0, 130.0),
          str(ct.fit_windows()))
    # Ticking auto again must not wipe what was typed: the point is to compare.
    ct.auto_ranges_check.setChecked(True)
    check("and re-ticking auto keeps them typed rather than clearing them",
          ct.fit_windows() == {}
          and ct.range_inputs["strong"][0].value() == 95.0,
          f"still holds {ct.range_inputs['strong'][0].value():.0f}")


    # === importing R and T into the thickness fit ============================
    #
    # The fit window used to read a file with a bare two-column reader: first
    # column wavelength, second column value, percentage decided by a guess
    # nobody saw. It now goes through the same column picker the IQE panel uses.
    # What is checked is the case that reader got wrong, because the thicknesses
    # this dialog produces are what every later result is built on: a
    # reflectance in percent, in a file with a header and a third column.
    import os as _os
    import tempfile as _tempfile
    from gui.import_dialog import SpectrumImportDialog
    from tmm.io_utils import trim_dataset

    lam_demo = np.arange(400.0, 801.0, 5.0)
    r_percent = 12.0 + 6.0 * np.sin(lam_demo / 40.0)
    demo = _os.path.join(_tempfile.gettempdir(), "optiqe_fit_import_check.csv")
    with open(demo, "w", encoding="utf-8") as fh:
        fh.write("wavelength_nm,R_percent,noise\n")
        for _w, _r in zip(lam_demo, r_percent):
            fh.write(f"{_w:.1f},{_r:.3f},0.5\n")

    imp = SpectrumImportDialog(demo, role="reflectance")
    check("the fit's importer offers every column in the file, not the first two",
          imp.y_combo.count() == 3,
          f"{imp.y_combo.count()} columns offered")
    check("and spots that the values are percentages",
          imp.percent_check.isChecked())
    imp.accept()
    sp = imp.spectrum
    check("so a reflectance given as 6 to 18 percent arrives as 0.06 to 0.18",
          sp is not None and 0.0 < sp.y.min() < 0.1 and 0.1 < sp.y.max() < 0.25,
          f"{sp.y.min():.4f} to {sp.y.max():.4f}")
    check("the wavelength axis survives the conversion",
          abs(sp.x.min() - 400.0) < 1e-6 and abs(sp.x.max() - 800.0) < 1e-6,
          f"{sp.x.min():.0f}-{sp.x.max():.0f} nm")
    # And that it still trims to the solve range, which is what the fit needs.
    lo, hi = 500.0, 700.0
    x_trim, y_trim = trim_dataset(sp.x, sp.y, lo, hi)
    check("and it trims to the wavelengths the stack is solved over",
          x_trim.min() >= lo and x_trim.max() <= hi and x_trim.size > 5,
          f"{x_trim.size} points over {x_trim.min():.0f}-{x_trim.max():.0f} nm")
    imp.deleteLater()
    _os.remove(demo)
    app.processEvents()

    # ------------------------------------------------------------------
    # The manual follows the interface language.
    #
    # The tab resolves a file by name, so a translation that is present but
    # misnamed, or one that stops rendering, both look like an ordinary English
    # manual and nothing complains. These checks read the file the tab actually
    # loaded rather than the file on disk.
    from gui import i18n, help_tab, markdown_render

    # The figures are drawn larger than they are shown and Qt is told the ratio,
    # so a screen with display scaling paints them from more pixels than the
    # page asks for instead of stretching what it was given.
    from PySide6.QtCore import QUrl
    from PySide6.QtGui import QTextDocument

    doc_widget = window.help_tab
    doc_widget.reload()
    app.processEvents()
    figures = markdown_render.figure_names(doc_widget._text)
    # one section at a time since 2026-11-25: show the one with the figure
    doc_widget.show_section_containing(f"figure:{figures[0]}")
    app.processEvents()
    resource = doc_widget.view.document().resource(
        QTextDocument.ResourceType.ImageResource, QUrl(f"figure:{figures[0]}"))
    check("a manual figure is attached as an image resource",
          resource is not None and not resource.isNull(), str(figures[:2]))
    if resource is not None and not resource.isNull():
        ratio = resource.devicePixelRatio()
        page = resource.deviceIndependentSize()
        check("it is drawn at more than one pixel per page pixel",
              ratio >= 2.0, f"{resource.width()}x{resource.height()} px at {ratio}x")
        # 666 rather than the nominal 760 because the figure is saved with a
        # tight bounding box, which trims the margins matplotlib reserves.
        check("and still takes the width the page was laid out for",
              620 <= page.width() <= 820, f"{page.width():.0f} page px wide")

    quick = window.quickstart_tab
    quick.ensure_rendered()          # lazily rendered since 5.0
    check("the Help tab opens on the quick start, ahead of the manual",
          window.help_tabs.widget(0) is quick,
          window.help_tabs.tabText(0))
    check("and it is one page, not the manual again",
          200 < len(quick._text.split()) < 2000,
          f"{len(quick._text.split())} words")
    for code, expected in (("es", "QUICKSTART.es.md"), ("zh", "QUICKSTART.zh.md"),
                           ("en", "QUICKSTART.md")):
        i18n.set_language(code)
        quick.reload()
        app.processEvents()
        check(f"the quick start switches to {expected} in {code}",
              quick._path is not None and quick._path.name == expected,
              quick._path.name if quick._path else "nothing loaded")

    doc = help_tab.MarkdownTab()
    for code, expected in (("es", "DOCUMENTATION.es.md"),
                           ("zh", "DOCUMENTATION.zh.md"),
                           ("en", "DOCUMENTATION.md")):
        i18n.set_language(code)
        doc.reload()
        app.processEvents()
        check(f"the manual switches to {expected} in {code}",
              doc._path is not None and doc._path.name == expected,
              doc._path.name if doc._path else "nothing loaded")
        check(f"and the {code} manual still has its five figures",
              len(markdown_render.figure_names(doc._text)) == 5,
              f"{len(markdown_render.figure_names(doc._text))} figures")
    i18n.set_language("zh")
    doc.reload()
    app.processEvents()
    check("the Chinese manual is actually in Chinese",
          any("一" <= ch <= "鿿" for ch in doc._text),
          f"{sum(1 for ch in doc._text if '一' <= ch <= '鿿')} han characters")
    check("and it does not claim to be an untranslated fallback",
          doc._untranslated is False)

    # The changelog has no translation, which is allowed: it falls back to
    # English and the tab says so instead of pretending.
    changelog = help_tab.MarkdownTab(help_tab.CHANGELOG_FILENAME)
    i18n.set_language("es")
    changelog.reload()
    app.processEvents()
    check("an untranslated document falls back to English and says so",
          changelog._untranslated and "ingl" in changelog.path_label.text(),
          changelog.path_label.text()[-60:])
    i18n.set_language("en")
    doc.deleteLater()
    changelog.deleteLater()
    app.processEvents()


    window.close()
    window.deleteLater()
    app.processEvents()

    print()
    if _failures:
        print(f"{len(_failures)} CHECK(S) FAILED: " + ", ".join(_failures))
        return 1
    print(f"ALL {_passes} CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

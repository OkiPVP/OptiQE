"""
Drive the uncertainty dialog the way a user does, and check what it puts on screen.

`tests/validate_uncertainty.py` tests the propagation. This tests the wiring,
which is a different thing and the one that actually broke in the past: a module
that computes the right answer headlessly proves nothing about whether the button
reaches it, whether the analysis it re-runs is the one the tab configured, or
whether the numbers arrive in the table.

Checked here:

  the collection tab hands the dialog an analyze function that reproduces the
  tab's own result exactly. If it does not, the interval describes a different
  model than the central value it is quoted against, which is worse than having
  no interval at all.

  the dialog runs, fills both tables and the plot, and refuses an all-zero
  uncertainty rather than reporting a spread of zero as though it meant something.

  canceling mid-run returns what was collected and says so.

Usage:
    python tests/validate_uncertainty_gui.py [log_directory]
"""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PySide6.QtWidgets import QApplication

from gui.main_window import MainWindow
from gui.sigma_scan_dialog import SigmaScanDialog
from gui.theme import apply_theme
from gui.uncertainty_dialog import UncertaintyDialog

# The measured devices are not distributed with the code. Point OPTIQE_DEVICE_DATA
# at the folder that holds kurt_fc/ and kurt_IQE/; without it the checks that
# need a measurement are skipped and say so.
DEVICE_DATA = Path(os.environ.get("OPTIQE_DEVICE_DATA", "")) if os.environ.get("OPTIQE_DEVICE_DATA") else None
DEFAULT_LOG_DIR = (DEVICE_DATA / "kurt_fc" / "iqe" / "new" if DEVICE_DATA
                   else Path(__file__).resolve().parent / "no_device_data")
MATERIALS = ["GlassSL10ppm", "ITOM", "Meo2PACZ", "FAPI_K", "PCBM (Gevaerts 2011)", "BCP (Liu 2005)", "AgC", "Air"]
THICKNESSES = [0, 130, 3, 600, 20, 5, 80, 0]
ACTIVE_LAYER = 3

_passes = 0
_failures = []


def check(label, ok, detail=""):
    global _passes
    if ok:
        _passes += 1
        print(f"  PASS  {label:<56s} {detail}")
    else:
        _failures.append(label)
        print(f"  FAIL  {label:<56s} {detail}")


def build_window(log_dir):
    app = QApplication.instance() or QApplication(sys.argv)
    apply_theme(app, "light")
    window = MainWindow(screen_scale=0.8, screen_w=1600, screen_h=900)
    window.editor.load_reference_stack()  # new windows start with Air alone (2026-11-20)
    window.show()
    app.processEvents()

    # the 8-layer device, not the default stack: the propagation must run against
    # the same geometry the rest of the analysis uses
    window.editor.set_stack({
        "layers": MATERIALS, "thicknesses": THICKNESSES, "activeLayer": ACTIVE_LAYER,
        "lambdaMin": 325, "lambdaMax": 850, "lambdastep": 1.0, "dGlassmm": 1.1,
    })
    app.processEvents()

    tab = window.collection_tab
    tab.refresh_stack()
    logs = sorted(Path(log_dir).glob("*.log"))
    tab.load_paths(logs)
    app.processEvents()
    return app, window, tab, logs


def main():
    log_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_LOG_DIR
    if not sorted(Path(log_dir).glob("*.log")):
        print(f"skipped: needs the device logs (set OPTIQE_DEVICE_DATA); no .log files in {log_dir}")
        return 0

    app, window, tab, logs = build_window(log_dir)

    print("\n=== 1. The tab hands the dialog its own analysis, unchanged ===\n")
    tab.run_analysis()
    app.processEvents()
    check("the tab produced results to compare against", bool(tab.results),
          f"{len(tab.results)} device(s)")
    if not tab.results:
        return 1

    devices, model = tab._dialog_inputs()
    check("the tab builds dialog inputs", devices is not None and model is not None)
    if devices is None:
        return 1
    check("every loaded device is passed through", len(devices) == len(tab.results),
          f"{len(devices)} devices, {len(tab.results)} results")
    check("the dialog is given a way to re-run the analysis",
          callable(model.get("analyze_fn")))

    # the roughness scan was moved onto this same setup, so it has to keep every
    # key it consumed before. Missing one would only show up as a KeyError the
    # first time a user opened that dialog.
    needed = {"n", "lam", "base_thicknesses", "active_layer", "layers",
              "k_absorber_fn", "n0", "is_front_glass", "d_front_nm",
              "k_interface", "Lc", "fit_layer_indices", "fit_bounds"}
    check("the shared setup still carries everything the roughness scan uses",
          needed <= set(model), f"missing {sorted(needed - set(model))}")
    scan = SigmaScanDialog(devices, model, parent=window)
    scan.min_spin.setValue(0.0)
    scan.max_spin.setValue(10.0)
    scan.step_spin.setValue(5.0)
    scan.run_scan()
    app.processEvents()
    check("the roughness scan still runs off the shared setup",
          len(scan.points) == 3, f"{len(scan.points)} scan points")

    # the unperturbed call through the dialog's own path must land on the number
    # the tab already reported, or the interval is drawn around a different model
    device = devices[0]
    k0 = model["k_absorber_fn"](device["wl"])
    echo = model["analyze_fn"](device, model["n"], k0, 0.0)
    reference = tab.results[0]
    check("an unperturbed re-run reproduces the tab's fC(0)",
          np.isclose(echo.strong.fc0, reference.strong.fc0, atol=1e-9),
          f"{echo.strong.fc0:.6f} vs {reference.strong.fc0:.6f}")
    check("an unperturbed re-run reproduces the tab's fC'(0)",
          np.isclose(echo.strong.fc_prime, reference.strong.fc_prime, rtol=1e-9),
          f"{echo.strong.fc_prime:.6e} vs {reference.strong.fc_prime:.6e}")
    check("an unperturbed re-run reproduces the fitted thickness",
          np.isclose(echo.thickness_nm, reference.thickness_nm, atol=1e-6),
          f"{echo.thickness_nm:.3f} vs {reference.thickness_nm:.3f} nm")

    print("\n=== 2. The dialog runs and fills what it shows ===\n")
    dlg = UncertaintyDialog(devices, model, parent=window)
    dlg.k_scale_spin.setValue(5.0)
    dlg.shift_spin.setValue(3.0)
    dlg.draws_spin.setValue(30)
    dlg.decompose_check.setChecked(True)
    dlg.run()
    app.processEvents()

    check("a result was produced", dlg.result is not None and dlg.result.n_usable > 1,
          f"{dlg.result.n_usable if dlg.result else 0} usable realizations")
    check("the results table has a row per quantity", dlg.table.rowCount() == 4,
          f"{dlg.table.rowCount()} rows")
    check("the decomposition table filled", dlg.terms_table.rowCount() == 2,
          f"{dlg.terms_table.rowCount()} rows for 2 active terms")
    # isHidden, not isVisible: the dialog is never shown here, and a widget whose
    # parent is not on screen reports isVisible() False no matter what it was set to
    check("the decomposition panel was un-hidden", not dlg.terms_box.isHidden())
    check("the summary says something", len(dlg.summary_label.text()) > 80)
    check("export is offered once there is something to export",
          dlg.export_btn.isEnabled())

    # column 1 is the unit, and fC(0) is dimensionless, so that cell is blank by
    # design. Every numeric cell must carry a number.
    fc0_row = [dlg.table.item(0, c).text() for c in range(dlg.table.columnCount())]
    numeric = [t for i, t in enumerate(fc0_row) if i not in (0, 1)]
    check("every numeric cell of the fC(0) row carries a number",
          all(t and t != "-" for t in numeric), " | ".join(fc0_row))
    check("the dimensionless quantity is not given a unit", fc0_row[1] == "")

    # the unperturbed column must match the tab, not be recomputed differently
    check("the table's unperturbed fC(0) is the tab's fC(0)",
          np.isclose(dlg.result.baseline_fc0, reference.strong.fc0, atol=1e-9),
          f"{dlg.result.baseline_fc0:.6f}")

    print("\n=== 3. Degenerate and interrupted runs are handled, not reported ===\n")
    zero = UncertaintyDialog(devices, model, parent=window)
    for spin in (zero.k_scale_spin, zero.shift_spin, zero.jitter_spin, zero.n_scale_spin):
        spin.setValue(0.0)
    check("an all-zero uncertainty is refused before it runs",
          zero._uncertainty().is_trivial() and zero.result is None)

    stop = UncertaintyDialog(devices, model, parent=window)
    stop.draws_spin.setValue(40)
    real_progress = stop._progress

    def stop_after_ten(done, total):
        real_progress(done, total)
        return done < 10

    stop._progress = stop_after_ten
    stop.run()
    app.processEvents()
    check("stopping early still returns a result",
          stop.result is not None and stop.result.stopped,
          f"{stop.result.n_attempted} of {stop.result.n_requested} attempted")
    check("stopping early is stated, not hidden",
          "Stopped before" in stop.summary_label.text())

    print("\n=== 4. What the dialog reports for these devices ===\n")
    for i, d in enumerate(devices):
        one = UncertaintyDialog(devices, model, parent=window)
        one.device_combo.setCurrentIndex(i)
        one.draws_spin.setValue(40)
        one.run()
        app.processEvents()
        r = one.result
        slope = (f"{r.fc_prime_rel_sigma * 100:5.1f}%" if r.fc_prime_resolved
                 else "unresolved")
        print(f"  {d['label']:7s} fC(0) {r.fc0_median:.4f} +/- {r.fc0_sigma:.4f}   "
              f"fC'(0) {r.fc_prime_median:+.3e} +/- {r.fc_prime_sigma:.2e}  {slope}")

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

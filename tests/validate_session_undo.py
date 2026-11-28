"""
5.4.15: the session buttons, undo and redo, and the smaller changes Kurt asked
for (the Sources toggle, the plot window, the IQE and sweep layouts, the pn
seed button, the like-for-like gap alignment).

    python tests/validate_session_undo.py
"""

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("OPTIQE_SETTINGS_SCOPE", "suite")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from PySide6.QtWidgets import (QApplication, QDoubleSpinBox, QHBoxLayout, QMessageBox,
                               QPushButton, QSpinBox)

app = QApplication.instance() or QApplication([])
for name in ("warning", "information", "critical"):
    setattr(QMessageBox, name, staticmethod(lambda *a, **k: None))
# reopening the example over a session with work in it asks to save (2026-11-01)
QMessageBox.question = staticmethod(lambda *a, **k: QMessageBox.StandardButton.Discard)

_failures = []


def check(label, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {label:66} {detail}")
    if not ok:
        _failures.append(label)


from gui.main_window import MainWindow  # noqa: E402

win = MainWindow()

win.editor.load_reference_stack()  # new windows start with Air alone (2026-11-20)
win.show()
win.activateWindow()
app.processEvents()

print("\n=== 1. Toolbar ===")
texts = [a.text() for a in win.toolbar.actions()]
for t in ("New", "Open session", "Save session", "Undo", "Redo"):
    check(f"the toolbar has {t!r}", t in texts)
check("undo and redo start disabled", not win.act_undo.isEnabled() and not win.act_redo.isEnabled())
check("both carry an icon", not win.act_undo.icon().isNull() and not win.act_redo.icon().isNull())

print("\n=== 2. Undo and redo ===")
win.tabs.setCurrentWidget(win.fc_tab)
app.processEvents()
spins = [s for s in win.fc_tab.findChildren(QDoubleSpinBox) if s.isEnabled() and s.isVisible()]
spin = spins[0]
win.tabs.setCurrentWidget(win.fc_tab)
app.processEvents()
spin.setFocus()
app.processEvents()
start = spin.value()
step = (spin.maximum() - spin.minimum()) / 100 or 1
if spin.decimals() == 0:            # a field in whole nm (5.15) holds whole steps
    step = max(round(step), 1)
spin.setValue(start + step)
app.processEvents()
check("a user edit is one step", len(win.history.undo_steps) == 1 and win.act_undo.isEnabled())
win.tabs.setCurrentIndex(0)
app.processEvents()
win.act_undo.trigger()
app.processEvents()
check("undo restores the value", abs(spin.value() - start) < 1e-12, f"{spin.value()} vs {start}")
check("and switches to the tab the field is on", win.tabs.currentWidget() is win.fc_tab)
check("redo is offered", win.act_redo.isEnabled())
win.tabs.setCurrentIndex(0)
win.act_redo.trigger()
app.processEvents()
check("redo puts the change back", abs(spin.value() - (start + step)) < 1e-12)
check("and shows the field again", win.tabs.currentWidget() is win.fc_tab)

# programmatic changes are not steps
n_before = len(win.history.undo_steps)
win.tabs.setCurrentIndex(0)
app.processEvents()
spin.setValue(start)          # no focus: the program setting it
app.processEvents()
check("a value set by the program is not a step", len(win.history.undo_steps) == n_before)

# five steps, each on a different field (a run on one field is one step)
win.tabs.setCurrentWidget(win.fc_tab)
app.processEvents()
for s in spins[:7]:
    s.setFocus()
    app.processEvents()
    s.setValue(s.value() + ((s.maximum() - s.minimum()) / 100 or 1))
    app.processEvents()
check("only five steps are kept", len(win.history.undo_steps) == 5, f"{len(win.history.undo_steps)}")
win.open_example()
app.processEvents()
check("loading the example clears the history", not win.history.undo_steps and not win.act_undo.isEnabled())

print("\n=== 3. New session ===")
orig_exec = QMessageBox.exec
QMessageBox.exec = lambda self: QMessageBox.StandardButton.Cancel
check("Cancel keeps the session", win.new_session() is None and win.isVisible())
QMessageBox.exec = lambda self: QMessageBox.StandardButton.Discard
fresh = win.new_session()
app.processEvents()
QMessageBox.exec = orig_exec
check("Discard opens a fresh window", fresh is not None and fresh.isVisible())
check("with no measurements loaded", fresh is not None and not fresh.collection_tab.devices)
check("on the same materials workbook", fresh is not None and fresh.materials_path == win.materials_path)
import shiboken6  # noqa: E402
check("and the old window closes and is freed", not shiboken6.isValid(win))
win = fresh

print("\n=== 4. Sources dialog ===")
from gui.sources_dialog import SourcesDialog  # noqa: E402

dlg = SourcesDialog(win.sources, stack_materials=list(win.db.names)[:5], db=win.db)
check("the toggle reads 'Materials in stack'", dlg.stack_only.text() == "Materials in stack")
t0 = time.time()
for _ in range(4):
    dlg.stack_only.setChecked(not dlg.stack_only.isChecked())
    app.processEvents()
dt = time.time() - t0
check("four toggles of the full list take seconds, not minutes", dt < 5.0, f"{dt:.2f} s")
dlg.close()

print("\n=== 5. Plot window, IQE, sweep, collection model ===")
from gui.nk_plot_dialog import NkPlotDialog  # noqa: E402

pd = NkPlotDialog(win.db, list(win.db.names)[:2])
first = pd.layout().itemAt(0).layout()
labels = [first.itemAt(i).widget().text() for i in range(first.count())
          if first.itemAt(i).widget() is not None and isinstance(first.itemAt(i).widget(), QPushButton)]
check("Copy data and Close are the first row", labels == ["Copy data", "Close"], f"{labels}")
pd.close()
ratio = win.collection_tab.shade_spin.maximumWidth() / win.collection_tab.shade_spin.sizeHint().width()
check("the A_par field is 0.9 of its natural width", abs(ratio - 0.9) < 0.02, f"{ratio:.2f}")
sweep = win.sweep_tab
main = sweep.plot.parentWidget().layout()
check("the sweep plot sits beside the controls", isinstance(main, QHBoxLayout))
check("at twice their stretch", main.stretch(0) == 1 and main.stretch(1) == 2,
      f"{main.stretch(0)}, {main.stretch(1)}")
fc = win.fc_tab
fc.advanced_check.setChecked(True)      # 5.15: the pn structure is behind Advanced
pos = fc.cell_combo.findData("pn")
fc.cell_combo.setCurrentIndex(pos)
app.processEvents()
check("the seed button is off for the pn structure", not fc.seed_btn.isEnabled())
fc.cell_combo.setCurrentIndex(fc.cell_combo.findData("single_drift"))
app.processEvents()
check("and back on for a single layer", fc.seed_btn.isEnabled())

print("\n=== 6. Gap alignment on the worked example ===")
win.open_example()
app.processEvents()
win.collection_tab.run_analysis()
app.processEvents()
from gui.bandgap_dialog import BandgapAlignDialog  # noqa: E402

results = [r for r in win.collection_tab.results if r is not None]
bd = BandgapAlignDialog(win.db, "MAPbI₃ [1.61] (Haddad 2020)", results, 3, on_apply=lambda *a: None)
bd._refresh()
delta = bd.solution[3]
check("the example's own n,k need no shift (like for like)", abs(delta) < 1.0, f"{delta:+.2f} nm")
check("and the summary names the modeled edge", "modeled absorber absorptance" in bd.summary.text())
bd.close()

print("\n=== 7. Fit windows typed from 0 (5.4.16) ===")
ct = win.collection_tab
ct.auto_ranges_check.setChecked(False)
lo_w, hi_w = ct.range_inputs["weak"][:2]
lo_w.setValue(0.0)
hi_w.setValue(5000.0)
check("a weak range typed as 0 to 5000 cm⁻¹ is applied", ct.fit_windows().get("weak") == (0.0, 5000.0),
      f"{ct.fit_windows()}")
lo_u, hi_u = ct.range_inputs["urbach"][:2]
lo_u.setValue(0.0)
hi_u.setValue(1.6)
check("an Urbach range from 0 eV is still not", "urbach" not in ct.fit_windows())
for box in (lo_w, hi_w, lo_u, hi_u):
    box.setValue(0.0)
ct.auto_ranges_check.setChecked(True)

import numpy as np  # noqa: E402
from tmm.collection import weak_fit  # noqa: E402

lam = np.arange(700.0, 900.0, 5.0)
alpha = np.where(lam < 735, 2e4 * np.exp(-(lam - 700) / 10.0), 0.0)   # k zero from 735 nm
eqe = np.clip(alpha * 600e-7 * 0.9, 0, 0.9) + 0.002
absn = 0.2 + alpha * 600e-7
auto = weak_fit(alpha, eqe, absn, 600.0, min_points=10)
check("the automatic weak fit says the zero-k points are why it stops",
      "have alpha = 0" in auto.message, auto.message[:90])
hand = weak_fit(alpha, eqe, absn, 600.0, min_points=10, window=(0.0, 5000.0))
check("and a hand range from 0 fits what there is", np.isfinite(hand.slope_nm), hand.message[:60])

print("\n=== 8. Try other materials (5.4.16) ===")
import gui.material_screen_dialog as MSD  # noqa: E402

win.open_example()
app.processEvents()
opened = []
orig_exec_d = MSD.MaterialScreenDialog.exec
MSD.MaterialScreenDialog.exec = lambda self: opened.append(self) or 0
win.collection_tab.open_material_screen()
MSD.MaterialScreenDialog.exec = orig_exec_d
check("the IQE tab opens the dialog", len(opened) == 1)
_ct = win.collection_tab
_lay = _ct.layers_box.parentWidget().layout()
# a plain row, or (since 2026-11-25) a holder widget Basic mode can hide
_row = next((i for i in range(_lay.count())
             if (_lay.itemAt(i).layout() is not None
                 and _lay.itemAt(i).layout().indexOf(_ct.screen_btn) >= 0)
             or (_lay.itemAt(i).widget() is not None
                 and _lay.itemAt(i).widget().isAncestorOf(_ct.screen_btn))), -1)
check("the button sits just below the layer stack box (5.6)",
      _row == _lay.indexOf(_ct.layers_box) + 1, f"row {_row}")
check("and is in the color the app gives a button that opens its own window",
      _ct.screen_btn.property("tool") is True)
if opened:
    dlg = opened[0]
    layer = dlg.layer_index()
    ticked_same = dlg.candidates()
    check("it starts on a layer other than the absorber, its own material ticked",
          layer != dlg.active and dlg.layers[layer] in ticked_same,
          f"[{layer}] {dlg.layers[layer]}, {len(ticked_same)} ticked")
    keep = set([m for m in ticked_same if m != dlg.layers[layer]][:3])   # so the winner is a change
    dlg._set_checked(lambda item: item.text() in keep)
    t0 = time.time()
    dlg.run()
    good = [r for r in dlg.rows if not r.error]
    check("every ticked set is fitted and ranked", len(dlg.rows) == len(keep) and good
          and all(np.isfinite(r.score) for r in good)
          and [r.score for r in good] == sorted(r.score for r in good),
          f"{len(good)} of {len(keep)} in {time.time() - t0:.1f} s")
    if good:
        dlg.table.selectRow(0)
        best = good[0]
        dlg.use_selected()
        app.processEvents()
        stack = win.editor.get_stack()
        check("Use this material writes it and its thickness into the Stack tab",
              stack["layers"][layer] == best.material
              and abs(stack["thicknesses"][layer] - round(best.thickness_nm)) <= 1,
              f"{stack['layers'][layer]} {stack['thicknesses'][layer]}")
    dlg.close()

print()
if _failures:
    print(f"{len(_failures)} FAILED")
    sys.exit(1)
print("ALL CHECKS PASSED")

"""
Kurt Taretto's amendments of 2026-11-01: the example asks to save and refreshes the
IQE tab, the sub-gap k check reads the measured range, the consistency checks in the
publication report, Copy references on ticked rows, the database label, Import raw
n,k data, and Try other materials against an absorbance.

    python tests/validate_amendments_2026_11_01.py
"""
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("OPTIQE_SETTINGS_SCOPE", "suite")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

_fail = []


def check(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name:<72s} {detail}")
    if not ok:
        _fail.append(name)


from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

app = QApplication.instance() or QApplication(sys.argv)
for _name in ("information", "warning", "critical"):
    setattr(QMessageBox, _name, staticmethod(lambda *a, **k: None))
asked = []
QMessageBox.question = staticmethod(
    lambda *a, **k: asked.append(a[1] if len(a) > 1 else "") or QMessageBox.StandardButton.Discard)

from gui.main_window import MainWindow  # noqa: E402

print("\n=== General: the example asks to save, and refreshes the IQE tab ===\n")
w = MainWindow(screen_scale=0.85, screen_w=1700, screen_h=1000)
w.show(); app.processEvents()
w.open_example(); app.processEvents()
check("an untouched session is replaced without a question", not asked, str(asked))
st = w.editor.get_stack()
st["layers"] = st["layers"][:2] + st["layers"][3:]          # drop a layer
st["thicknesses"] = st["thicknesses"][:2] + st["thicknesses"][3:]
st["activeLayer"] = st["layers"].index(next(n for n in st["layers"] if "MAPbI" in n))
w.editor.set_stack(st); w.compute(); app.processEvents()
w.tabs.setCurrentWidget(w.collection_tab); app.processEvents()
w.collection_tab.refresh_stack()
n_rows_short = len(w.collection_tab.layer_rows)
w.open_example(); app.processEvents()
check("one with work in it is asked about first", len(asked) == 1, str(asked))
n_rows = len(w.collection_tab.layer_rows)
check("opened from the IQE tab, the tab's layer rows follow the example's stack",
      n_rows == len(w.editor.get_stack()["layers"]) - 2 and n_rows == n_rows_short + 1,
      f"{n_rows_short} -> {n_rows} rows for {len(w.editor.get_stack()['layers'])} layers")

print("\n=== Consistency: the sub-gap k check reads the measured range ===\n")
w.collection_tab.run_analysis(); app.processEvents()
w.checks_tab.run_checks(); app.processEvents()
sub = next(c for c in w.checks_tab.report.checks if c.name.startswith("Tabulated k keeps"))
check("the example's absorber passes it", sub.status == "ok", sub.detail[:90])
check("and the message names the material and says what the limit is",
      "MAPbI" in sub.detail and "longer than 20 nm fails" in sub.detail)
check("the headline no longer just says 'fix the failures'",
      "Fix the failures before" not in w.checks_tab.report.headline())

print("\n=== Publication: the consistency checks in the report ===\n")
from gui.publication_dialog import PublicationDialog  # noqa: E402

pd = PublicationDialog(w)
check("the part is offered and ticked", pd.checks["checks"].isEnabled()
      and pd.checks["checks"].isChecked())
rep = pd.build()
sec = next(s for s in rep.sections if s.title == "Consistency checks")
tables = [b[1] for b in sec.blocks if b[0] == "table"]
check("it lists the warnings and failures with what to change",
      tables and tables[0].headers[0] == "Result" and len(tables[0].rows) >= 1
      and all(r[0] in ("WARN", "FAIL") for r in tables[0].rows),
      f"{len(tables[0].rows) if tables else 0} rows")

print("\n=== Sources: Copy references acts on ticked rows only ===\n")
from gui.sources_dialog import SourcesDialog, COL_PICK  # noqa: E402

dlg = SourcesDialog(w.sources, w.editor.get_stack()["layers"], parent=w, db=w.db)
dlg.search.setText("MAPbI3"); app.processEvents()
listed = dlg.table.rowCount()
dlg.table.item(0, COL_PICK).setCheckState(Qt.CheckState.Checked)
dlg.copy_refs()
copied = QApplication.clipboard().text().strip().splitlines()
check("one ticked row of several listed copies one reference",
      listed > 1 and len(copied) == 1, f"{listed} listed, {len(copied)} copied")

print("\n=== The database label ===\n")
text = w.materials_label.text()
# Since 2026-11-25 the label is the count alone (Herman: the date goes with the
# version); the workbook's name and date moved to the tooltip.
tip = w.materials_label.toolTip()
check("shows the count, and names the workbook and date in the tooltip",
      text.startswith(f"{len(w.db.names)} materials")
      and w.materials_path.name in tip and "Current database" in tip, f"{text} | {tip[:80]}")

print("\n=== n,k tools: Import raw data ===\n")
tmp = Path(tempfile.mkdtemp())
lam = np.arange(400.0, 801.0, 5.0)
n_true = 2.0 + 0.1 * np.exp(-(lam - 400) / 200)
k_true = 0.05 * np.exp(-(lam - 400) / 100)
np.savetxt(tmp / "both.txt", np.column_stack([lam, n_true, k_true]), header="wavelength n k")
np.savetxt(tmp / "n.txt", np.column_stack([lam, n_true]))
np.savetxt(tmp / "k.txt", np.column_stack([lam[10:], k_true[10:]]))
for files, name in (([tmp / "both.txt"], "Test film [one file] (raw)"),
                    ([tmp / "n.txt", tmp / "k.txt"], "Test film [two files] (raw)")):
    plot = w.import_raw_nk([str(p) for p in files], name=name, show=False)
    check(f"{len(files)} file(s): drawn before anything is added",
          plot is not None and name not in w.db.names and plot.add_btn is not None)
    plot._add(); app.processEvents()
    got = w.db.nk(name, np.array([600.0]))[0]
    lo, hi = w.db.coverage_nm(name)
    check(f"{len(files)} file(s): added with the right n and k",
          name in w.db.names and abs(got.real - np.interp(600, lam, n_true)) < 1e-6
          and abs(got.imag - np.interp(600, lam, k_true)) < 1e-6,
          f"{lo:.0f}-{hi:.0f} nm, n {got.real:.4f}, k {got.imag:.5f}")
check("two files are combined over their common range",
      w.db.coverage_nm("Test film [two files] (raw)")[0] == 450.0)
# Herman 2026-11-11: "the import raw nk data button does nothing". The calls above
# skipped the menu: triggered passed checked=False into paths and the method
# returned before its file dialog. Trigger the action itself.
import gui.main_window as _mw  # noqa: E402
asked = []
_orig = _mw.QFileDialog.getOpenFileNames
_mw.QFileDialog.getOpenFileNames = staticmethod(lambda *a, **k: (asked.append(1), ([], ""))[1])
try:
    w.act_nk_raw.trigger(); app.processEvents()
finally:
    _mw.QFileDialog.getOpenFileNames = _orig
check("the menu's Import raw data opens the file dialog", asked == [1], f"{len(asked)} dialog(s)")

print("\n=== Fit R/T: Try other materials against an absorbance ===\n")
from tmm.fitting import ExperimentalData, FitConfig, absorbance_model, solve_trial  # noqa: E402
from tmm.material_screen import screen_layer_materials  # noqa: E402

w.open_example(); app.processEvents()
stack = w.editor.get_stack()
act = stack["activeLayer"]
grid = np.asarray(w.last_lam, float)
n_stack = w.db.stack_nk(stack["layers"], grid)
th = np.asarray(stack["thicknesses"], float)
truth = solve_trial(np.zeros(0), th, [], n_stack, grid, FitConfig(fit_layer_indices=[], bounds=[]),
                    1.0, w.editor.is_front_glass(), stack["dGlassmm"] * 1e6)
a_meas = absorbance_model(truth, "absorptance")
true_mat = stack["layers"][act]
others = [m for m in w.db.names if "MAPbI" in m and m != true_mat][:2]
rows = screen_layer_materials(
    [{"label": "A only", "wl": grid, "r_meas": None, "t_meas": None, "a_meas": a_meas}],
    db=w.db, layers=stack["layers"], layer_index=act, candidates=[true_mat] + others,
    bounds=(th[act] - 60, th[act] + 60), base_thicknesses=th, lam=grid, fit_target="A",
    is_front_glass=w.editor.is_front_glass(), d_front_nm=stack["dGlassmm"] * 1e6)
check("an absorbance alone ranks the material it was made from first",
      rows[0].material == true_mat and rows[0].rmse_a < 0.05 and not rows[0].error,
      f"{rows[0].material}: {rows[0].rmse_a:.3f} pp; next {rows[1].material[:30]} {rows[1].rmse_a:.2f}")

print()
if _fail:
    print(f"{len(_fail)} CHECK(S) FAILED: " + "; ".join(_fail))
    sys.exit(1)
print("ALL CHECKS PASSED")

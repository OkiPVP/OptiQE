"""
Herman's amendments of 2026-11-11, Fit R/T:
  1. imported spectra were drawn only over the stack's solved range (the file was
     trimmed on import); now drawn whole, the unfitted part shaded and named;
  2. the fitted thicknesses sit in a column beside the brackets, as on the IQE tab.
(The two k tails are in tests/validate_flat_k_tail.py, the raw n,k import button in
tests/validate_amendments_2026_11_01.py.)

    python tests/validate_amendments_2026_11_11.py
"""
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("OPTIQE_SETTINGS_SCOPE", "suite")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np  # noqa: E402

_fail = []


def check(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name:<72s} {detail}")
    if not ok:
        _fail.append(name)


from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

app = QApplication.instance() or QApplication(sys.argv)
for _name in ("information", "warning", "critical"):
    setattr(QMessageBox, _name, staticmethod(lambda *a, **k: None))
QMessageBox.question = staticmethod(lambda *a, **k: QMessageBox.StandardButton.No)

import gui.fit_dialog as fdm  # noqa: E402
import gui.import_dialog as imd  # noqa: E402
from gui.fit_dialog import LayerCheckRow, LayerRowHeader  # noqa: E402
from gui.main_window import MainWindow  # noqa: E402
from tmm.fitting import FitConfig, solve_trial  # noqa: E402

w = MainWindow()

w.editor.load_reference_stack()  # new windows start with Air alone (2026-11-20)
w.open_example(); app.processEvents()
w.compute(); app.processEvents()
w.fit_page.sync(); app.processEvents()
fd = w.fit_page.dialog
lo, hi = float(fd.lam.min()), float(fd.lam.max())
act = w.editor.get_stack()["activeLayer"]
truth = solve_trial(np.zeros(0), fd.base_thicknesses, [], fd.n, fd.lam,
                    FitConfig(fit_layer_indices=[], bounds=[]), fd.n0,
                    fd.is_front_glass, fd.d_front_nm)

print("\n=== 1. The whole spectrum is drawn, the unfitted part shaded and named ===\n")
tmp = Path(tempfile.mkdtemp())
lam_file = np.arange(max(lo - 100, 200), hi + 151, 2.0)
np.savetxt(tmp / "R.txt", np.column_stack([lam_file, np.interp(lam_file, fd.lam, truth.R)]))
fdm.QFileDialog.getOpenFileNames = staticmethod(lambda *a, **k: ([str(tmp / "R.txt")], ""))
imd.SpectrumImportDialog.exec = lambda self: (setattr(self, "spectrum", self._extract()), 1)[1]
fd._import_data("R"); app.processEvents()
check("the fit still uses only the solved range",
      fd.Rexp is not None and fd.Rexp.lam.min() >= lo and fd.Rexp.lam.max() <= hi,
      f"{fd.Rexp.lam.min():.0f}-{fd.Rexp.lam.max():.0f} nm, solved {lo:.0f}-{hi:.0f}")
check("the whole file is kept for the plot",
      fd.raw["R"] and fd.raw["R"][0][1].lam.max() == lam_file.max())
xs = np.concatenate([np.asarray(l.get_xdata(), float) for l in fd.plot.ax_r.lines])
check("and drawn past the solved range", xs.max() > hi + 100, f"to {xs.max():.0f} nm")
check("the part outside it is shaded", len(fd.plot.ax_r.patches) >= 1)
note = fd.plot.fig.axes[0].get_title(loc="left")
check("a note says why the fit stops there", "fitted over" in note
      and ("n,k data of" in note or "Stack definition" in note), note)
print("        " + note)


class _StubDb:
    """One layer not extended past its data, ending exactly where the solve ends."""
    def extends(self, name):
        return name != fd.materials[1]

    def coverage_nm(self, name):
        return (lo, hi)


_host = fd._host
fd._host = type("H", (), {"db": _StubDb()})()
note2 = fd.range_note([fd.raw["R"][0][1]])
fd._host = _host
check("a metal or TCO that stops the range is named", f"n,k data of {fd.materials[1]}" in note2, note2)

print("\n=== 2. Fitted thickness beside the brackets, as on the IQE tab ===\n")
check("the R/T page has the IQE tab's header row", len(fd.findChildren(LayerRowHeader)) == 1)
iqe = w.collection_tab
check("both tabs build their rows from the same class",
      all(isinstance(r, LayerCheckRow) for r in fd.layer_rows + iqe.layer_rows)
      and len(iqe.findChildren(LayerRowHeader)) >= 1)
d_true = float(fd.base_thicknesses[act])
for row in fd.layer_rows:
    row.checkbox.setChecked(row.index == act)
    if row.index == act:
        row.min_spin.setValue(d_true - 40); row.max_spin.setValue(d_true + 40)
fd.auto_apply_check.setChecked(False)
fd._run_fit(); app.processEvents()
row = next(r for r in fd.layer_rows if r.index == act)
text = row.fitted_label.text()
check("the fitted layer's row shows its thickness", text.endswith("nm") and text[0].isdigit(), text)
check("in whole nanometers", "." not in text.split("nm")[0].split("±")[0], text)
check("rows not fitted stay empty",
      all(r.fitted_label.text() == "" for r in fd.layer_rows if r.index != act))
check("the RMSE is taken inside the fitted range",
      any("RMSE" in l.get_label() for l in fd.plot.ax_r.lines))

print("\n=== A rebuild re-cuts from the whole file ===\n")
state = fd.capture_state()
fd.restore_state(state)
check("restored data keep the whole file", fd.raw["R"] and fd.raw["R"][0][1].lam.max() == lam_file.max())

print(f"\n{len(_fail)} FAILED: {', '.join(_fail)}" if _fail else "\nALL CHECKS PASSED")
sys.exit(1 if _fail else 0)

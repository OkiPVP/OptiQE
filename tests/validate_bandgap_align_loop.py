"""
"Align n,k to the bandgap" in one press (2026-10-22): the shift is solved on the modeled
absorber edge, and the thicknesses are refitted and the alignment repeated until the two
E_g,PV agree. Before, it took several presses and the presses partly undid each other.

    python tests/validate_bandgap_align_loop.py
"""
import os
import sys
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


print("\n=== 1. The solver on a known edge ===\n")
from tmm.bandgap import HC_EV_NM, solve_shift_on_model  # noqa: E402

# an edge at 780 nm that moves 0.4 nm per nm of shift, as a thin film's does
edge = lambda d: HC_EV_NM / (780.0 + 0.4 * d)  # noqa: E731
target = HC_EV_NM / 774.0
d, eg, msg = solve_shift_on_model(edge, target, guess_nm=-6.0)
check("lands on the target, not on the 1:1 guess", abs(d + 15.0) < 0.05 and abs(eg - target) < 1e-4,
      f"{d:+.2f} nm (exact -15.00)")
d, eg, msg = solve_shift_on_model(lambda d: np.nan, target)
check("an edge it cannot read is refused, not guessed", not np.isfinite(d) and bool(msg), msg)

print("\n=== 2. A shifted copy is still recognized when the name has a hyphen ===\n")
from gui.bandgap_dialog import base_material  # noqa: E402


class _DB:
    names = ["Cs-FA PbI3 (X 2020)"]


name = "Cs-FA PbI3 (X 2020)_shift" + f"{-5:+.0f}nm".replace("+", "p").replace("-", "m")
check("the copy points back at the original", base_material(_DB(), name) == "Cs-FA PbI3 (X 2020)", name)

print("\n=== 3. One press on the worked example, absorber n,k off by 5 nm ===\n")
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

app = QApplication.instance() or QApplication(sys.argv)
QMessageBox.information = staticmethod(lambda *a, **k: None)
# open_example asks to save when the stack differs from the new-window one (Air alone);
# unanswered, the modal box blocks an offscreen run forever (2026-11-20).
QMessageBox.question = staticmethod(lambda *a, **k: QMessageBox.StandardButton.Discard)
from gui.main_window import MainWindow  # noqa: E402
from gui.bandgap_dialog import BandgapAlignDialog  # noqa: E402

w = MainWindow(screen_scale=0.85, screen_w=1700, screen_h=1000)

w.editor.load_reference_stack()  # new windows start with Air alone (2026-11-20)
w.show(); app.processEvents()
w.open_example(); app.processEvents()
st = w.editor.get_stack()
act = st["activeLayer"]
absorber = st["layers"][act]
db = w.db
lam = np.array(db.wavelength, float)
lo, hi = db.coverage_nm(absorber)
m = (lam >= lo) & (lam <= hi)
nk = db.nk(absorber, lam[m])
wrong = absorber + " off"
db.add_material(wrong, lam[m] + 5.0, nk.real, nk.imag, overwrite=wrong in db.names)
w.refresh_materials()
st["layers"][act] = wrong
w.editor.set_stack(st)
w.compute(); app.processEvents()
tab = w.collection_tab
tab.run_analysis(); app.processEvents()
dlg = BandgapAlignDialog(db, tab._gap_material, tab.results, tab._gap_active,
                         on_apply=tab._apply_shifted_material, parent=w,
                         edge_fn=tab._absorber_edge_fn())
target = dlg.target_spin.value()
before = dlg._model_pv(None) - target
check("the refit-and-repeat box is on by default", dlg.repeats())
dlg._apply(); app.processEvents()
tab._align_until_converged(dlg); app.processEvents()
after = BandgapAlignDialog(db, tab._gap_material, tab.results, tab._gap_active)._model_pv(None) - target
check("one press closes the mismatch to under 0.5 meV", abs(after) < 5e-4,
      f"{1000 * before:+.1f} meV -> {1000 * after:+.2f} meV")
check("the stack points at one shifted copy of the original",
      base_material(db, w.editor.get_stack()["layers"][act]) == wrong,
      w.editor.get_stack()["layers"][act])
fitted = tab.results[0].fitted_thicknesses.get(act, np.nan)
check("the refitted absorber is back near the true 480 nm", abs(fitted - 480.0) < 3.0, f"{fitted:.1f} nm")
check("the status line reports the alignment", "Bandgap alignment aligned" in tab.status_label.plainText())

print()
if _fail:
    print(f"{len(_fail)} CHECK(S) FAILED: " + "; ".join(_fail))
    sys.exit(1)
print("ALL CHECKS PASSED")

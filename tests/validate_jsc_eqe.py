"""
Jsc,EQE on Solar operation (5.4.7): the photocurrent the collection model's
fC(x) implies for the stack, through the absorber's generation profile.

Checked against what it must reduce to and against an independent evaluation:
with fC = 1 it is the absorber's optical ceiling, Jsc,max absorber, exactly; it
shows a dash until Calculate fC(x) has been clicked; and with the stack reversed
since, fC(x) is reversed too, which is checked against evaluating the reversed
function directly on the reversed stack.
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("OPTIQE_SETTINGS_SCOPE", "validate_jsc_eqe")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
from PySide6.QtWidgets import QApplication, QMessageBox

_failures = []


def check(label, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {label:62} {detail}")
    if not ok:
        _failures.append(label)


app = QApplication.instance() or QApplication([])
for name in ("warning", "information", "critical"):
    setattr(QMessageBox, name, staticmethod(lambda *a, **k: None))

from gui.main_window import MainWindow
from tmm.fc_fit import build_profile_context, eqe_from_fc
from tmm.photocurrent import jsc_mA_cm2

win = MainWindow()

win.editor.load_reference_stack()  # new windows start with Air alone (2026-11-20)
app.processEvents()
win.compute()
app.processEvents()


def cell(col):
    item = win.jsc_table.item(0, col)
    return item.text() if item else ""


print("\n=== 1. Nothing to show until Calculate ===")
check("the column is there, headed Jsc,EQE",
      win.jsc_table.horizontalHeaderItem(4).text() == "Jsc,EQE")
check("its heading says what it needs",
      win.jsc_table.horizontalHeaderItem(4).toolTip().startswith(
          "Requires fC(x) from the collection model"))
check("a dash before fC(x) is calculated", cell(4) == "-", cell(4))

print("\n=== 2. fC = 1 is the optical ceiling ===")
stack = win.editor.get_stack()
x = np.linspace(0.0, 500e-7, 400)
win.fc_tab.calculated_fc = {"x_cm": x, "fc": np.ones_like(x), "d_cm": 500e-7,
                            "layers": list(stack["layers"]),
                            "active": stack["activeLayer"]}
value, note = win.jsc_eqe()
ceiling = jsc_mA_cm2(win.last_result.layer_absorbance[stack["activeLayer"]],
                     win.last_flux, win.last_lam)
check("Jsc,EQE with fC = 1 equals Jsc,max absorber",
      value is not None and abs(value - ceiling) < 1e-6,
      f"{value:.6f} against {ceiling:.6f} mA/cm²")

print("\n=== 3. Calculate makes it valid ===")
win.fc_tab.calc_btn.click()
app.processEvents()
check("after Calculate the cell holds a current", cell(4) not in ("", "-"), cell(4))
check("no more than the ceiling", float(cell(4)) <= float(cell(1)) + 1e-9,
      f"{cell(4)} against {cell(1)}")

print("\n=== 4. A reversed stack reverses fC(x) ===")
d = 500e-7
lin = x / d
win.fc_tab.calculated_fc = {"x_cm": x, "fc": lin, "d_cm": d,
                            "layers": list(stack["layers"]),
                            "active": stack["activeLayer"]}
before, _ = win.jsc_eqe()
win.editor.reverse_check.setChecked(True)
app.processEvents()
win.compute()
app.processEvents()
after, note = win.jsc_eqe()
rev = win.editor.get_stack()
ctx = build_profile_context(win.last_result, np.array(rev["thicknesses"], float),
                            rev["activeLayer"], max(rev["lambdastep"], 1.0))
direct = jsc_mA_cm2(eqe_from_fc(1.0 - ctx.x_cm / ctx.d_cm, ctx), win.last_flux, win.last_lam)
check("the note says fC was reversed", "reversed" in note, note)
check("and the current is 1 - x/d evaluated on the reversed stack",
      after is not None and abs(after - direct) < 1e-9,
      f"{after:.6f} against {direct:.6f} mA/cm² (unreversed {before:.4f})")
win.editor.reverse_check.setChecked(False)
app.processEvents()
win.compute()
back, note = win.jsc_eqe()
check("reversed back, the first value returns",
      abs(back - before) < 1e-9 and "as calculated" in note, f"{back:.6f}")

win.close()
print()
if _failures:
    print(f"{len(_failures)} FAILED: " + ", ".join(_failures))
    sys.exit(1)
print("all checks passed")

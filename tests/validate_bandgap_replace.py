"""
Aligning the absorber's n,k to the bandgap replaces the absorber.

Reported as "every time I align n,k to the bandgap it adds on top of it". Two
faults, both checked here:

  1. the stack was addressed by layer index as if it were a table row, which it
     is only when the table has no ambient row of its own. In a stack written
     Air / Glass / ... the shifted material went into the layer in front of the
     absorber, and the stack came back with two absorbers
  2. aligning an absorber that was already a shifted copy shifted the copy and
     filed another generation, X_shiftp44nm_shiftp3nm, beside it. Every
     alignment now starts from the original and replaces the previous copy
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
import PySide6.QtWidgets  # noqa: F401
from PySide6.QtWidgets import QApplication

app = QApplication.instance() or QApplication([])

from gui.bandgap_dialog import base_material
from gui.main_window import MainWindow

_failures = []


def check(label, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {label:62} {detail}")
    if not ok:
        _failures.append(label)


ABS = "FA₀.₈Cs₀.₂PbI₃ [1.58] (Subedi 2018)"
win = MainWindow()
win.editor.load_reference_stack()  # new windows start with Air alone (2026-11-20)
app.processEvents()
db = win.db


def shifted_copy(name, nm):
    lam = np.array(db.wavelength, dtype=float)
    nk = db.nk(ABS, lam)
    db.add_material(name, lam + nm, nk.real, nk.imag, overwrite=name in db.names)
    win.refresh_materials()
    app.processEvents()


# --- the name reader and the database --------------------------------------
print("recognizing a shifted copy")
check("a copy made by the dialog reads back to its original",
      base_material(db, ABS + "_shiftp44nm") == ABS)
check("and a negative shift too", base_material(db, ABS + "_shiftm7nm") == ABS)
check("a plain material is its own original", base_material(db, ABS) == ABS)
check("a copy whose original is gone is aligned as it is",
      base_material(db, "Nowhere_shiftp3nm") == "Nowhere_shiftp3nm")

shifted_copy("Scratch_shiftp1nm", 1.0)
check("a runtime material can be removed", db.remove_material("Scratch_shiftp1nm")
      and "Scratch_shiftp1nm" not in db.names)
check("a workbook material cannot", not db.remove_material(ABS) and ABS in db.names)

# --- 1. the row offset -----------------------------------------------------
print()
print("a stack with its own ambient row")
STACK = {"layers": ["Air", "Glass (Centurioni 2005)", "ITO rear (Manzoor 2018)",
                    "Meo2PACZ", ABS, "PCBM (Haddad 2020)", "Ag (Ciesielski 2017)",
                    "Air"],
         "thicknesses": [0.0, 0.0, 121.0, 3.0, 500.0, 60.0, 80.0, 0.0],
         "lambdaMin": 325.0, "lambdaMax": 850.0, "lambdastep": 1.0,
         "activeLayer": 4, "dGlassmm": 1.1,
         "roughInterface": None, "roughSigma": 0.0, "roughLc": 50.0}
win.editor.set_stack(STACK)
app.processEvents()
front, _ = win.editor.effective_ends()
solved = win.editor.get_stack()
active = solved["activeLayer"]
check("the table carries an ambient row the solver skips", front == 1,
      f"front row {front}")
check("so the absorber's layer index and table row differ",
      win.editor.row_of_layer(active) == active + 1,
      f"layer {active}, row {win.editor.row_of_layer(active)}")

in_front = solved["layers"][active - 1]
shifted_copy(ABS + "_shiftp44nm", 44.0)
win.apply_absorber_material(active, ABS + "_shiftp44nm", True)
app.processEvents()
after = win.editor.get_stack()["layers"]
check("the absorber now holds the shifted material",
      after[active] == ABS + "_shiftp44nm", after[active][-24:])
check("and the layer in front of it is untouched",
      after[active - 1] == in_front, after[active - 1])
check("there is one perovskite in the stack, not two",
      sum(ABS in name for name in after) == 1,
      str(sum(ABS in name for name in after)))

# --- 2. a second alignment replaces the first ------------------------------
print()
print("aligning again")
shifted_copy(ABS + "_shiftp40nm", 40.0)
win.apply_absorber_material(active, ABS + "_shiftp40nm", True,
                            replaces=ABS + "_shiftp44nm")
app.processEvents()
after = win.editor.get_stack()["layers"]
check("the absorber holds the new copy", after[active] == ABS + "_shiftp40nm")
check("the previous copy is gone from the material list",
      ABS + "_shiftp44nm" not in db.names)
check("the original is still there", ABS in db.names)
check("no copy of a copy was ever named",
      not any("_shift" in n and n.count("_shift") > 1 for n in db.names))

# a copy some other layer still uses is kept
shifted_copy(ABS + "_shiftp30nm", 30.0)
STACK2 = dict(STACK)
STACK2["layers"] = list(STACK["layers"])
STACK2["layers"][4] = ABS + "_shiftp40nm"
STACK2["layers"][5] = ABS + "_shiftp40nm"          # used twice on purpose
win.editor.set_stack(STACK2)
app.processEvents()
win.apply_absorber_material(active, ABS + "_shiftp30nm", True,
                            replaces=ABS + "_shiftp40nm")
app.processEvents()
check("a copy still used by another layer is kept",
      ABS + "_shiftp40nm" in db.names)

# --- the dialog anchors to the original -------------------------------------
print()
print("the dialog")
from gui.bandgap_dialog import BandgapAlignDialog
from PySide6.QtWidgets import QMessageBox

# Opened with no measurement, the dialog says so in a message box, which offscreen
# nobody can close. The anchoring happens before that, so the boxes are stubbed.
for _name in ("information", "warning", "critical", "question"):
    setattr(QMessageBox, _name, staticmethod(lambda *a, **k: QMessageBox.StandardButton.Ok))

try:
    dlg = BandgapAlignDialog(db, ABS + "_shiftp40nm", [], active, parent=win)
    check("opened on a shifted copy, it aligns the original",
          dlg.material == ABS, dlg.material[-20:])
    check("and records the copy it will replace",
          dlg.replaces == ABS + "_shiftp40nm")
    # Opened on the original it replaces nothing. Not opened a second time to
    # show it: with no measurement the dialog searches for a shift against its
    # default target, two minutes a time, and base_material(db, ABS) == ABS is
    # already checked above, which is the whole of that branch.
    check("opened on the original, it would replace nothing",
          base_material(db, ABS) == ABS)
except Exception as exc:                       # pragma: no cover - reported
    check("the dialog opens without a measurement", False, repr(exc)[:60])

print()
if _failures:
    print(f"{len(_failures)} FAILED: " + ", ".join(_failures))
    sys.exit(1)
print("all checks passed")

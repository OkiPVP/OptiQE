"""
Incoherent layers inside the stack, from the interface (5.4.7).

What validate_incoherent_layers checks is the solver. This checks what the user
touches: the Incoh. column of the Stack definition tab, what it starts ticked,
what it refuses, what a project keeps of it, and that the main calculation
solves what the column says. And the fC tab's Calculate, which since 5.4.7
draws the model's IQE through the stack's own profile when nothing is loaded.
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("OPTIQE_SETTINGS_SCOPE", "validate_incoherent_gui")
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
from gui.stack_editor import COL_INCOH, COL_MATERIAL, starts_incoherent
from tmm.stack import run_tmm

win = MainWindow()

win.editor.load_reference_stack()  # new windows start with Air alone (2026-11-20)
app.processEvents()
ed = win.editor
default = ed.get_stack()
GLASS = default["layers"][0]
ITO = default["layers"][1]
SAM = default["layers"][2]
ABSORBER = default["layers"][3]

print("\n=== 1. What the column starts with ===")
check("the default stack's front glass is ticked, as its slab status",
      default["incoherentLayers"][0] is True
      and not any(default["incoherentLayers"][1:]),
      str(default["incoherentLayers"]))

mgf = next((m for m in win.db.names if m.lower().startswith("mgf")), None)
check("a glass inside the stack starts ticked, MgF2 does not",
      starts_incoherent(GLASS, ed.sources)
      and (mgf is None or not starts_incoherent(mgf, ed.sources))
      and not starts_incoherent(ITO, ed.sources),
      f"MgF2 dataset: {mgf}")

# A glass/glass laminate: an ITO-coated glass inside the stack, 1 mm of it.
# Saved without the key, the way a project written before 5.4.7 is.
laminate = dict(default)
laminate["layers"] = [GLASS, ITO, GLASS, ITO, SAM, ABSORBER, "Air"]
laminate["thicknesses"] = [0.0, 130.0, 1.0e6, 130.0, 3.0, 500.0, 0.0]
laminate["activeLayer"] = 5
laminate.pop("incoherentLayers", None)
ed.set_stack(laminate)
app.processEvents()
s = ed.get_stack()
check("an older project gets its interior glass ticked by material",
      s["incoherentLayers"] == [True, False, True, False, False, False, False],
      str(s["incoherentLayers"]))

absorber_box = ed._incoh_box(5)
check("the absorber's box is unticked and cannot be ticked",
      absorber_box is not None and not absorber_box.isChecked()
      and not absorber_box.isEnabled())
check("the thickness box takes a millimeter of interior glass in nm",
      abs(ed.table.cellWidget(2, 2).value() - 1.0e6) < 1e-6,
      f"{ed.table.cellWidget(2, 2).value():.0f} nm")

# A 100 nm MgF2 coat inside the stack. Each row is briefly the last while a
# stack loads, and a slab-shelf material there is the back slab in mm: until
# 5.4.7 the coat came back as 0 nm, and for a while ticked Incoh. with it.
if mgf is not None:
    coat = dict(default, layers=[GLASS, mgf, ITO, SAM, ABSORBER, "Air"],
                thicknesses=[0.0, 100.0, 130.0, 3.0, 500.0, 0.0], activeLayer=4)
    coat.pop("incoherentLayers", None)
    ed.set_stack(coat)
    app.processEvents()
    g = ed.get_stack()
    check("an MgF2 coat inside the stack loads at its thickness, coherent",
          abs(g["thicknesses"][1] - 100.0) < 1e-9 and g["incoherentLayers"][1] is False,
          f"{g['thicknesses'][1]:.0f} nm, incoherent {g['incoherentLayers'][1]}")
    ed.set_stack(laminate)
    app.processEvents()

print("\n=== 2. What the user changes ===")
emitted = []
ed.stackChanged.connect(lambda: emitted.append(1))
ed._incoh_box(2).setChecked(False)
app.processEvents()
check("unticking the interior glass makes it coherent, and says so",
      ed.get_stack()["incoherentLayers"][2] is False and emitted)
ed._incoh_box(2).setChecked(True)
app.processEvents()

combo = ed.table.cellWidget(2, COL_MATERIAL)
combo.setCurrentText(ITO)
app.processEvents()
ito_flag = ed.get_stack()["incoherentLayers"][2]
combo.setCurrentText(GLASS)
app.processEvents()
check("a new material resets the tick to what that material starts with",
      ito_flag is False and ed.get_stack()["incoherentLayers"][2] is True,
      f"ITO {ito_flag}, glass again {ed.get_stack()['incoherentLayers'][2]}")

ed._incoh_box(0).setChecked(False)
app.processEvents()
front_off = ed.is_front_glass()
ed._incoh_box(0).setChecked(True)
app.processEvents()
check("at the front the tick is the slab choice",
      front_off is False and ed.is_front_glass() is True)

# a user's own choice survives a save and a reload
ed._incoh_box(3).setChecked(True)
app.processEvents()
saved = ed.get_stack()
ed.set_stack(default)
app.processEvents()
ed.set_stack(saved)
app.processEvents()
check("an interior tick the material would not give survives a reload",
      ed.get_stack()["incoherentLayers"] == saved["incoherentLayers"],
      str(ed.get_stack()["incoherentLayers"]))
ed._incoh_box(3).setChecked(False)
app.processEvents()

before = ed.get_stack()["incoherentLayers"]
ed.reverse_check.setChecked(not ed.reverse_check.isChecked())
app.processEvents()
after = ed.get_stack()["incoherentLayers"]
check("reversing the stack reverses the flags",
      after[1:-1] == list(reversed(before))[1:-1], f"{before} -> {after}")
ed.set_stack(dict(laminate, incoherentLayers=[True, False, True, False, False, False, False]))
app.processEvents()

table = ed.stack_as_table().splitlines()
head = table[0].split("\t")
rows = [ln.split("\t") for ln in table[1:] if ln and ln[0].isdigit()]
c = head.index("Incoherent")
check("the copied table says which layers are incoherent",
      [r[c] == "yes" for r in rows] == [True, False, True, False, False, False, False])

print("\n=== 3. The calculation solves what the column says ===")
win.compute()
app.processEvents()
res = win.last_result
stack = win.last_stack
check("the main calculation runs with an interior glass",
      res is not None and stack.get("incoherentLayers", [])[2] is True)
energy = np.max(np.abs(res.R + res.T + res.A_total - 1.0)) if res is not None else np.inf
check("and conserves energy", energy < 1e-3, f"{energy:.1e}")

n, lam = win.last_n, win.last_lam
common = dict(n0=1.0, is_front_glass=True, d_front_nm=stack["dGlassmm"] * 1e6,
              compute_profile=False, step_nm=max(stack["lambdastep"], 1.0))
direct = run_tmm(n, stack["thicknesses"], lam, incoherent=stack["incoherentLayers"], **common)
coherent = run_tmm(n, stack["thicknesses"], lam, **common)
check("its R is the incoherent solve's",
      np.max(np.abs(direct.R - res.R)) < 1e-9, f"{np.max(np.abs(direct.R - res.R)):.1e}")
# 1 mm of coherent glass sampled every nm is aliased interference; the
# incoherent answer is smooth. Measured as the rms of the second difference.
rough_inc = np.sqrt(np.mean(np.diff(direct.R, 2) ** 2))
rough_coh = np.sqrt(np.mean(np.diff(coherent.R, 2) ** 2))
check("and it is smooth where the coherent solve of 1 mm rings",
      rough_inc < 0.05 * rough_coh, f"{rough_inc:.1e} against {rough_coh:.1e}")

print("\n=== 4. fC tab: Calculate with nothing loaded ===")
fc = win.fc_tab
seen = {}
orig_plot = fc.plot.plot


def spy(*a, **k):
    seen.update(k.get("eqe_curves") or {})
    return orig_plot(*a, **k)


fc.plot.plot = spy
check("no measurement is loaded", fc.ctx is None)
fc.calculate()
app.processEvents()
label = next(iter(seen), "")
curve = seen[label][1] if seen else np.array([])
check("Calculate draws the model's IQE all the same",
      bool(seen) and np.all(np.isfinite(curve)) and 0.0 < np.nanmax(curve) <= 1.0 + 1e-9,
      f"{label}, max {np.nanmax(curve) if curve.size else float('nan'):.3f}")
calc = fc._calc_ctx
dx = calc.d_cm * 1e7 / calc.x_cm.size
gap = np.max(np.abs(calc.G.sum(axis=1) * dx - calc.A_active)) if calc is not None else np.inf
check("behind 1 mm of interior glass the profile is the absorber's own",
      gap < 1e-3, f"integral against A_active: {gap:.1e}")
check("and the status line says where the profile came from",
      "No measurement loaded" in fc.status_label.text())
text = fc.clipboard_text()
check("the copy carries that IQE against wavelength",
      "Wavelength (nm)" in text and "(model)" in text)

print()
if _failures:
    print(f"{len(_failures)} FAILED: " + ", ".join(_failures))
    sys.exit(1)
print("ALL CHECKS PASSED")

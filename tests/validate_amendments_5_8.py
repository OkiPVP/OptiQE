"""
The amendments of 2026-10-15 (5.8): a pop-up while a session opens, the fit window's single layer ticked
by default and its "Try other materials", the IQE tab's wavelength range, the roughness inside the layers box,
and the fC tab's cost landscape in nm with engineering notation.

    python tests/validate_amendments_5_8.py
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
from PySide6.QtWidgets import QApplication, QFileDialog, QProgressDialog  # noqa: E402

_fail = []


def check(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name:<70s} {detail}")
    if not ok:
        _fail.append(name)


app = QApplication.instance() or QApplication(sys.argv)
from gui.main_window import MainWindow  # noqa: E402

w = MainWindow(screen_scale=0.85, screen_w=1700, screen_h=1000)

w.editor.load_reference_stack()  # new windows start with Air alone (2026-11-20)
w.show()
app.processEvents()
w.compute()
app.processEvents()

print("\n=== 1. A session opens behind a progress pop-up that closes by itself ===\n")
path = os.path.join(tempfile.gettempdir(), "optiqe_amend58.oqe")
QFileDialog.getSaveFileName = staticmethod(lambda *a, **k: (path, ""))
check("the session saves", w.save_project() and os.path.exists(path))
seen = []
orig = QProgressDialog.setValue


def spy(self, v):
    seen.append(v)
    orig(self, v)


QProgressDialog.setValue = spy
QFileDialog.getOpenFileName = staticmethod(lambda *a, **k: (path, ""))
w.open_project()
app.processEvents()
QProgressDialog.setValue = orig
check("the pop-up counts through the steps to the end", seen[:1] == [0] and seen[-1] == 7 and seen == sorted(seen), str(seen))
check("no progress pop-up is left open",
      not [x for x in app.topLevelWidgets() if isinstance(x, QProgressDialog) and x.isVisible()])

print("\n=== 2. The fit window: one fittable layer is ticked, and it can try other materials ===\n")
from gui.fit_dialog import FitDialog  # noqa: E402

lam = np.arange(400.0, 800.0, 50.0)
n = np.ones((lam.size, 3), complex)
one = FitDialog(["Glass", "ITO (Holman 2013)", "Air"], [1e6, 100.0, 0.0], n, lam, 1.0, True, 1e6, host=w)
check("a single fittable layer is ticked from the start", [r.checkbox.isChecked() for r in one.layer_rows] == [True])
n4 = np.ones((lam.size, 4), complex)
two = FitDialog(["Glass", "ITO (Holman 2013)", "SnO2", "Air"], [1e6, 100.0, 50.0, 0.0], n4, lam, 1.0, True, 1e6, host=w)
check("two fittable layers are left for the user to tick", not any(r.checkbox.isChecked() for r in two.layer_rows))
check("the fit window has a Try other materials button", two.screen_btn.text().startswith("Try other materials"))
Rexp = type("E", (), {})()
from tmm.fitting import ExperimentalData  # noqa: E402

two.Rexp = ExperimentalData(lam=lam, values=np.full(lam.size, 0.1))
two.Texp = ExperimentalData(lam=lam + 0.0, values=np.full(lam.size, 0.6))
devs = two._screen_devices(True, True)
check("R and T become one device with both spectra",
      len(devs) == 1 and devs[0]["r_meas"] is not None and devs[0]["t_meas"] is not None and len(devs[0]["wl"]) == lam.size)
devs_t = two._screen_devices(False, True)
check("T alone becomes a device with no R", len(devs_t) == 1 and devs_t[0]["r_meas"] is None)

print("\n=== 3. The IQE tab: wavelength range and roughness in the layers box ===\n")
tab = w.collection_tab
tab.refresh_stack()
stack = w.editor.get_stack()
check("the range fields follow the Stack tab until edited",
      (tab.lam_min_spin.value(), tab.lam_max_spin.value()) == (float(stack["lambdaMin"]), float(stack["lambdaMax"])),
      f"{tab.lam_min_spin.value()} to {tab.lam_max_spin.value()}")
check("an untouched range is not saved", tab.settings()["lambda_range"] is None)
tab.lam_min_spin.setValue(400.0)
tab.lam_max_spin.setValue(700.0)
ctx = tab._model_context()
check("the analysis grid uses the typed range", ctx is not None and ctx["lam"][0] == 400.0 and ctx["lam"][-1] == 700.0,
      "" if ctx is None else f"{ctx['lam'][0]} to {ctx['lam'][-1]}")
check("a typed range is saved", tab.settings()["lambda_range"] == [400.0, 700.0])
tab._lam_touched = False
tab.lam_min_spin.setValue(325.0)
tab._lam_touched = False
tab.apply_settings({"lambda_range": [450.0, 650.0]})
check("a saved range comes back", (tab.lam_min_spin.value(), tab.lam_max_spin.value(), tab._lam_touched) == (450.0, 650.0, True))
box = tab.layers_box
check("the roughness controls sit inside the layers box",
      all(box.isAncestorOf(x) for x in (tab.rough_check, tab.interface_combo, tab.sigma_spin, tab.lc_spin)))
check("a stack refresh keeps the roughness controls", (tab.refresh_stack() or True) and box.isAncestorOf(tab.sigma_spin))

print("\n=== 4. The fC tab's cost landscape: nm, and engineering notation ===\n")
from tmm.fc_models import MODELS  # noqa: E402
from gui.fc_tab import landscape_in_display_units  # noqa: E402
from gui.landscape_dialog import AxisBox  # noqa: E402

model = next(iter(MODELS.values())) if isinstance(MODELS, dict) else MODELS[0]
base = {p.key: float(np.sqrt(p.lo * p.hi)) if p.log else 0.5 * (p.lo + p.hi) for p in model.params}
scan, shown, to_model = landscape_in_display_units(model, base)
lengths = [p for p in model.params if p.unit == "cm"]
check("this model has a length to scan", len(lengths) > 0)
for p in lengths:
    sp = next(x for x in scan if x.key == p.key)
    check(f"{p.key} is scanned in nm", sp.unit == "nm" and abs(sp.value - base[p.key] * 1e7) < 1e-6 * max(sp.value, 1),
          f"{sp.value:g} {sp.unit}")
    check(f"{p.key} goes back to cm for the model", abs(to_model(shown)[p.key] - base[p.key]) < 1e-12 * max(base[p.key], 1e-30))
box_axis = AxisBox("x", scan, False)
box_axis.lo.lineEdit().setText("1.3e-1")
box_axis.lo.interpretText()
check("a bound typed as 1.3e-1 is read as 0.13", abs(box_axis.lo.value() - 0.13) < 1e-12, str(box_axis.lo.value()))

print()
if _fail:
    print(f"{len(_fail)} CHECK(S) FAILED: " + "; ".join(_fail))
    sys.exit(1)
print("ALL CHECKS PASSED")

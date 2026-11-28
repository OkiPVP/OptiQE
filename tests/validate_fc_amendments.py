"""
The fC tab amendments of 2026-10-22: fit against EQE / [(1-R-T) Tf], a parameter table that shows every row,
brackets that follow the absorber's material class, and a y range for the fC(x) panel.

    python tests/validate_fc_amendments.py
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


print("\n=== 1. The Tf level: denominator and the absorber's share ===\n")
from tmm.fc_fit import ProfileContext, absorber_share, level_denominator  # noqa: E402

lam = np.array([500.0, 600.0, 700.0])
ctx = ProfileContext(lam_nm=lam, x_cm=np.array([0.0]), G=np.ones((3, 1)),
                     A_active=np.array([0.6, 0.5, 0.3]), d_cm=5e-5,
                     A_device=np.array([0.8, 0.7, 0.5]), Tf=np.array([0.9, 0.8, 0.95]))
check("iqe_tf divides by (1-R-T) Tf", np.allclose(level_denominator(ctx, "iqe_tf"), [0.72, 0.56, 0.475]))
check("iqe_device divides by 1-R-T", np.allclose(level_denominator(ctx, "iqe_device"), [0.8, 0.7, 0.5]))
check("iqe divides by the absorber's own absorptance", np.allclose(level_denominator(ctx, "iqe"), [0.6, 0.5, 0.3]))
check("a model with fC = 1 gives EQE/denominator at the Tf level",
      np.allclose(absorber_share(ctx, "iqe_tf"), ctx.A_active / (ctx.A_device * ctx.Tf)))
no_tf = ProfileContext(lam_nm=lam, x_cm=np.array([0.0]), G=np.ones((3, 1)),
                       A_active=ctx.A_active, d_cm=5e-5, A_device=ctx.A_device)
try:
    level_denominator(no_tf, "iqe_tf")
    check("a context without Tf is refused at the Tf level", False)
except ValueError:
    check("a context without Tf is refused at the Tf level", True)

print("\n=== 2. Brackets by absorber class ===\n")
from tmm.fc_models import material_bracket, material_class  # noqa: E402

for name, want in (("MAPbI₃ [1.61] (Haddad 2020)", "perovskite"), ("Si crystalline (Green 2008)", "crystalline Si"),
                   ("Si amorphous (Palik 1985)", "thin-film Si"), ("μc-Si:H [κ 1.0] (Yuguchi 2012)", "thin-film Si"),
                   ("CdTe (Treharne 2011)", "chalcogenide"), ("PM6:Y6 NKF [1.42] (Kerremans 2020)", "organic"),
                   ("GaAs crystalline (Aspnes 1983)", "III-V"), ("ITO (Holman 2013)", None)):
    check(f"{name} is {want}", material_class(name) == want, str(material_class(name)))
check("a perovskite length bracket is 10 nm to 100 um", material_bracket("La", "perovskite") == (1e-6, 1e-2))
check("a velocity keeps the model's bracket", material_bracket("Sext", "perovskite") is None)

print("\n=== 3. The tab ===\n")
from PySide6.QtWidgets import QApplication  # noqa: E402

app = QApplication.instance() or QApplication(sys.argv)
from gui.main_window import MainWindow  # noqa: E402
from tmm.fc_models import cell_type_of  # noqa: E402

w = MainWindow(screen_scale=0.85, screen_w=1700, screen_h=1000)

w.editor.load_reference_stack()  # new windows start with Air alone (2026-11-20)
w.show()
app.processEvents()
w.compute()
app.processEvents()
t = w.fc_tab
w.tabs.setCurrentWidget(t)
app.processEvents()
check("Fit against offers the Tf level", "iqe_tf" in [t.level_combo.itemData(i) for i in range(t.level_combo.count())])
t.advanced_check.setChecked(True)       # 5.15: the velocity models are behind Advanced
t.cell_combo.setCurrentIndex(t.cell_combo.findData(cell_type_of("ambipolar_general")))
t.model_combo.setCurrentIndex(t.model_combo.findData("ambipolar_general"))
app.processEvents()
tb = t.param_table
rows = sum(tb.rowHeight(i) for i in range(tb.rowCount()))
check("the four-interface model shows all its rows without a scroll bar",
      tb.rowCount() == 7 and tb.minimumHeight() >= rows and not tb.verticalScrollBar().isVisible(),
      f"{tb.rowCount()} rows, {rows} px, table {tb.minimumHeight()} px")
check("a perovskite absorber gives perovskite brackets", "perovskite" in t.param_box.title(), t.param_box.title())
st = w.editor.get_stack()
st["layers"][st["activeLayer"]] = "Si crystalline (Green 2008)"
w.editor.set_stack(st)
w.compute()
app.processEvents()
t.sync_thickness(quiet=True)
r = t.rows["La"]
check("silicon moves the La bracket to 10 um to 1 mm", (round(r.lo.value()), round(r.hi.value())) == (10000, 1000000) and r.lo.value() <= r.value.value() <= r.hi.value(),
      f"{r.lo.value():g} to {r.hi.value():g} nm, value {r.value.value():g}")
r.lo.setValue(20000.0)
t.sync_thickness(quiet=True)
check("a bracket typed by hand survives a sync with the same material", r.lo.value() == 20000.0)
t.level_combo.setCurrentIndex(t.level_combo.findData("iqe_tf"))
t.calculate()
app.processEvents()
labels = [ln.get_label() for ln in t.plot.ax_eqe.get_lines()]
check("Calculate draws the model at the Tf level", any("Tf" in lb for lb in labels), str(labels))
check("the context carries Tf", t._calc_ctx is not None and t._calc_ctx.Tf is not None)
t.fc_ylim_combo.setCurrentIndex(t.fc_ylim_combo.findData("manual"))
t.fc_ylim_lo.setValue(0.8)
t.fc_ylim_hi.setValue(1.0)
check("the fC(x) axis can be set by hand", tuple(round(v, 6) for v in t.plot.ax_fc.get_ylim()) == (0.8, 1.0))
t.fc_ylim_combo.setCurrentIndex(t.fc_ylim_combo.findData("fit"))
lo, hi = t.plot.ax_fc.get_ylim()
fc = t.plot._fc_last
check("'Fit the curve' hugs the curve", lo > fc.min() - 0.1 * (fc.max() - fc.min() + 1e-3) - 1e-3 and hi < fc.max() + 0.1 * (fc.max() - fc.min() + 1e-3) + 1e-3,
      f"{lo:.3f} to {hi:.3f}, curve {fc.min():.3f} to {fc.max():.3f}")
check("only 'Set by hand' enables the fields", not t.fc_ylim_lo.isEnabled())
t.level_combo.setCurrentIndex(t.level_combo.findData("iqe_device"))
saved = t.settings()
t.level_combo.setCurrentIndex(t.level_combo.findData("iqe"))
t.apply_settings(saved)
check("a saved session keeps the Whole device level", saved.get("level") == "iqe_device" and t.level_combo.currentData() == "iqe_device",
      str(t.level_combo.currentData()))
saved.pop("level")
t.apply_settings(saved)
check("a session saved without a level keeps the current one", t.level_combo.currentData() == "iqe_device")

print()
if _fail:
    print(f"{len(_fail)} CHECK(S) FAILED: " + "; ".join(_fail))
    sys.exit(1)
print("ALL CHECKS PASSED")

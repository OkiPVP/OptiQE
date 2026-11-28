"""
Herman's amendments of 2026-11-12:
  2. IQE tab: the fitted R is drawn on the measurement plot (top right), the
     thickness-fit box and the "Recompute" button are gone, fC(0), <fC> and
     f_path are in the headline, the range boxes hide under Auto ranges;
  3. no input that holds nanometers shows decimals;
  5. Collection model tab: the canonical forms (draft 3.1, section 3.3.3) are
     the default, the velocity models sit behind "Advanced", fC(0) and fC'(0)
     come from the IQE tab and La is fitted.

    python tests/validate_amendments_2026_11_12.py
"""
import os
import sys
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


from tmm.fc_models import (CANONICAL_MODELS, MODELS, NM_PER_CM, drift_ab,  # noqa: E402
                           fc0_and_slope, fc_canonical_dd_mean, fc_canonical_dd_slope,
                           fc_canonical_mean, fc_canonical_min_mean,
                           fc_canonical_min_slope, fc_canonical_slope, get_model,
                           length_from_three, mean_from_origin, validity_warnings)


def layer_mean(xs, ys):
    return float(np.trapezoid(ys, xs) / (xs[-1] - xs[0]))

print("\n=== 5a. The canonical forms are the ambipolar models, rewritten ===\n")
d = 630 / NM_PER_CM
x = np.linspace(0.0, d, 4001)
cases = {
    "ambipolar_symmetric": dict(d=d, La=450 / NM_PER_CM, Da=0.5, Sext_eff=3e3),
    "ambipolar_back": dict(d=d, La=900 / NM_PER_CM, Da=0.5, Sext=1e5, Sb=50.0),
    "ambipolar_general": dict(d=d, La=600 / NM_PER_CM, Da=0.3, Sext_f=2e4,
                              Sext_b=5e3, Sf=30.0, Sb=400.0),
}
for key, values in cases.items():
    ref = MODELS[key].evaluate(x, values)
    fc0, slope = fc0_and_slope(key, values)
    by_slope = fc_canonical_slope(x, d, values["La"], fc0, slope)
    by_mean = fc_canonical_mean(x, d, values["La"], fc0, layer_mean(x, ref))
    # eq 25 is itself a first-order form (see fc_ambipolar_back), so it obeys
    # fC'' = fC/La^2 exactly but its closed-form pair is its own
    check(f"{key}: fC(0), fC'(0) and La give the same curve",
          np.max(np.abs(by_slope - ref)) < 1e-9, f"max diff {np.max(np.abs(by_slope - ref)):.1e}")
    check(f"{key}: fC(0), <fC> and La give the same curve",
          np.max(np.abs(by_mean - ref)) < 1e-6, f"max diff {np.max(np.abs(by_mean - ref)):.1e}")

values = cases["ambipolar_symmetric"]
fc0, slope = fc0_and_slope("ambipolar_symmetric", values)
La = values["La"]
printed = fc0 * np.cosh((d - x) / La) + slope * La * np.sinh(x / La)
check("the form as printed in draft 3.1, cosh((d-x)/La), does not return fC(0) at x = 0",
      abs(printed[0] - fc0) > 0.05, f"gives {printed[0]:.3f}, fC(0) is {fc0:.3f}")
check("no canonical form uses fC(d) or fC'(d)",
      not any(p.key in ("fcd", "fcd_prime") for m in CANONICAL_MODELS.values()
              for p in m.params) and len(CANONICAL_MODELS) == 6)

vmin = dict(d=d, L=400 / NM_PER_CM, D=0.5, S=300.0, Sext=5e3)
ref = MODELS["diffusion"].evaluate(x, vmin)
fc0, slope = fc0_and_slope("diffusion", vmin)
check("minority diffusion (eq 15): the origin form gives the same curve",
      np.max(np.abs(fc_canonical_min_slope(x, d, vmin["L"], fc0, slope) - ref)) < 1e-9)
check("minority diffusion (eq 15): the origin and mean form gives the same curve",
      np.max(np.abs(fc_canonical_min_mean(x, d, vmin["L"], fc0, layer_mean(x, ref)) - ref)) < 1e-6)
L3 = length_from_three(d, fc0, slope, layer_mean(x, ref))
check("fC(0), fC'(0) and <fC> give L with no fit",
      abs(L3 * NM_PER_CM - 400) < 0.5, f"{L3 * NM_PER_CM:.2f} nm for 400")
for E in (2e3, 2e4, 1e5):
    vdd = dict(vmin, field_V_per_cm=E)
    ref = MODELS["drift_diffusion"].evaluate(x, vdd)
    fc0, slope = fc0_and_slope("drift_diffusion", vdd)
    a, b = drift_ab(d, vdd["L"], E)
    err = np.max(np.abs(fc_canonical_dd_mean(x, d, vdd["L"], E, fc0, layer_mean(x, ref)) - ref))
    check(f"drift-diffusion (eq 17) at {E:.0e} V/cm: the origin and mean form",
          err < 1e-5, f"a = {a:.1f}, max diff {err:.1e}")
    if a < 12:
        err = np.max(np.abs(fc_canonical_dd_slope(x, d, vdd["L"], E, fc0, slope) - ref))
        check(f"drift-diffusion at {E:.0e} V/cm: the origin form", err < 1e-9, f"{err:.1e}")
        check("   and the mean it predicts",
              abs(mean_from_origin(d, a, b, fc0, slope) - layer_mean(x, ref)) < 1e-6)
    else:
        warns = validity_warnings("canonical_dd_slope",
                                  dict(d=d, L=vdd["L"], field_V_per_cm=E))
        check(f"drift-diffusion at {E:.0e} V/cm: the origin form is flagged as unusable",
              any("not usable" in s for s in warns))
check("get_model finds both families",
      get_model("canonical_slope") is CANONICAL_MODELS["canonical_slope"]
      and get_model("diffusion") is MODELS["diffusion"])

from PySide6.QtWidgets import QApplication, QDoubleSpinBox, QMessageBox  # noqa: E402

app = QApplication.instance() or QApplication(sys.argv)
for _name in ("information", "warning", "critical"):
    setattr(QMessageBox, _name, staticmethod(lambda *a, **k: None))
QMessageBox.question = staticmethod(lambda *a, **k: QMessageBox.StandardButton.No)

from gui.main_window import MainWindow  # noqa: E402
import gui.result_popup as rp  # noqa: E402

rp.report_window = lambda *a, **k: None

w = MainWindow()

w.editor.load_reference_stack()  # new windows start with Air alone (2026-11-20)
w.resize(1600, 900)
w.show()
w.open_example(); app.processEvents()
w.compute(); app.processEvents()
ct = w.collection_tab
w.tabs.setCurrentWidget(ct); app.processEvents()

print("\n=== 2. IQE tab ===\n")
check("no thickness-fit box and no recompute button",
      not hasattr(ct, "fit_plot") and not hasattr(ct, "update_gap_btn"))
check("the range boxes are hidden while Auto ranges is ticked",
      ct.auto_ranges_check.isChecked()
      and not any(wd.isVisible() for ws in ct.range_inputs.values() for wd in ws))
ct.run_analysis(); app.processEvents()
check("the analysis ran", bool(ct.results))
if ct.results:
    res = ct.results[0]
    # 2026-11-20: the Result box is gone; the three numbers are bold in the
    # results table and the fit windows sit where the box was.
    from gui.collection_tab import RESULT_COLUMNS, SUMMARY_COLUMNS
    bold = [ct.table.item(0, SUMMARY_COLUMNS.index(k)).font().bold() for k in RESULT_COLUMNS]
    check("fC(0), <fC> and f_path are bold in the results table", all(bold), str(bold))
    check("the Fit windows box holds Auto ranges, and no Result box remains",
          ct.fit_box.isAncestorOf(ct.auto_ranges_check) and not hasattr(ct, "result_box"))
    ct.auto_ranges_check.setChecked(False); app.processEvents()
    check("one window per device is available only with Auto ranges ticked",
          not ct.separate_windows_check.isEnabled())
    ct.auto_ranges_check.setChecked(True); app.processEvents()
    check("and comes back when it is ticked", ct.separate_windows_check.isEnabled())
    lines = ct.preview_plot.ax.lines
    wide = [ln for ln in lines if ln.get_linewidth() > 2.0]
    check("the fitted R is drawn on the measurement plot",
          len(wide) >= 1 and len(wide[0].get_xdata()) == len(res.wavelength_nm))
    legend = ct.preview_plot.ax.get_legend()
    labels = [t.get_text() for t in legend.get_texts()] if legend else []
    check("its RMSE is in the legend", any("R fit" in s and "pp" in s for s in labels),
          str(labels))
ct.auto_ranges_check.setChecked(False); app.processEvents()
check("unticking Auto ranges brings the boxes back",
      all(wd.isVisible() for ws in ct.range_inputs.values() for wd in ws))
ct.auto_ranges_check.setChecked(True); app.processEvents()

print("\n=== 3. No decimals on nm ===\n")
nm_boxes = {
    "IQE σ": ct.sigma_spin, "IQE Lc": ct.lc_spin,
    "IQE strong α⁻¹": ct.range_inputs["strong"][0],
    "IQE strong ⟨x⟩": ct.range_inputs["moment"][1],
    "fC fit range": w.fc_tab.lam_min,
}
for name, box in nm_boxes.items():
    check(f"{name}: whole numbers", box.decimals() == 0, f"decimals {box.decimals()}")
check("the Urbach range keeps its eV decimals", ct.range_inputs["urbach"][0].decimals() == 3)
offenders = []
for box in w.findChildren(QDoubleSpinBox):
    if box.suffix().strip() == "nm" and box.decimals() != 0:
        offenders.append(box.objectName() or box.parent().__class__.__name__)
check("no spin box with an nm suffix has decimals", not offenders, str(offenders[:6]))

print("\n=== 5b. Collection model tab ===\n")
fc = w.fc_tab
w.tabs.setCurrentWidget(fc); app.processEvents()
check("opens on the canonical form with fC(0) and fC'(0)",
      not fc.advanced_check.isChecked() and fc.model.key == "canonical_slope"
      and list(fc.rows) == ["d", "La", "fc0", "fc_prime"])
check("the velocity models are hidden", not fc.cell_combo.isVisible()
      and not fc.model_combo.isVisible() and not fc.constrain_check.isVisible())
check("La is the parameter ticked to fit", fc._free_keys() == ["La"], str(fc._free_keys()))
if ct.results:
    s = ct.results[0].strong_moment
    check("fC(0) is taken from the IQE tab",
          abs(fc.rows["fc0"].value_cgs() - s.fc0) < 1e-9,
          f"{fc.rows['fc0'].value_cgs():.4f} vs {s.fc0:.4f}")
    check("fC'(0) is taken from the IQE tab, whole",
          abs(fc.rows["fc_prime"].value_cgs() / NM_PER_CM - s.fc_prime)
          < 1e-9 * max(abs(s.fc_prime), 1e-12),
          f"{fc.rows['fc_prime'].value_cgs() / NM_PER_CM:.4e} vs {s.fc_prime:.4e} nm⁻¹")
    fc.rows["fc0"].value.setValue(0.5)
    fc.take_from_iqe(); app.processEvents()
    check("a typed value is not overwritten until the IQE result changes",
          abs(fc.rows["fc0"].value_cgs() - 0.5) < 1e-9)
    fc.seed_from_taretto(); app.processEvents()
    check("the button reads them again", abs(fc.rows["fc0"].value_cgs() - s.fc0) < 1e-9)
check("lengths are shown in whole nm", fc.rows["La"].value.decimals() == 0
      and "." not in fc.rows["d"].value.text(), fc.rows["d"].value.text())
fc.calculate(); app.processEvents()
check("Calculate draws fC(x) starting at fC(0)",
      fc.last_fc is not None
      and abs(fc.last_fc[1][0] - fc.rows["fc0"].value_cgs()) < 1e-9)
fc.load_devices(); app.processEvents()
if fc.devices:
    fc.run_fit(); app.processEvents()
    fit = fc.last_fit
    check("the fit runs with La alone", fit is not None and list(fit.free_keys) == ["La"]
          and np.isfinite(fit.values["La"]),
          "" if fit is None else f"La = {fit.values['La'] * NM_PER_CM:.0f} nm, RMSE {fit.rmse:.4f}")
else:
    check("the fC tab loaded the measurement", False)
saved = fc.settings()
check("the canonical model is saved", saved["model"] == "canonical_slope")
if ct.results:
    s = ct.results[0].strong_moment
    lo, hi = fc.rows["fc0"].bounds_cgs()
    check("the bracket of fC(0) is ±3σ of the IQE tab's error",
          abs(lo - (s.fc0 - 3 * s.fc0_total)) < 1e-6
          and abs(hi - min(s.fc0 + 3 * s.fc0_total, 1.2)) < 1e-6,
          f"{lo:.4f} to {hi:.4f}, σ = {s.fc0_total:.4f}")
    check("and the status line states it", "3σ" in fc._iqe_note, fc._iqe_note[:90])
fc.canonical_combo.setCurrentIndex(fc.canonical_combo.findData("canonical_dd_mean"))
app.processEvents()
check("the drift-diffusion form holds the field and fits L",
      list(fc.rows) == ["d", "L", "field_V_per_cm", "fc0", "fc_mean"]
      and fc._free_keys() == ["L"])
if ct.results:
    check("⟨fC⟩ is taken from the weak-absorption fit",
          abs(fc.rows["fc_mean"].value_cgs() - ct.results[0].weak.mean_fc) < 1e-9)
if fc.devices:
    fc.run_fit(); app.processEvents()
    check("it fits", fc.last_fit is not None and np.isfinite(fc.last_fit.values["L"]),
          f"L = {fc.last_fit.values['L'] * NM_PER_CM:.0f} nm, RMSE {fc.last_fit.rmse:.4f}")
fc.advanced_check.setChecked(True); app.processEvents()
check("Advanced brings the velocity models and the constraint back",
      fc.cell_combo.isVisible() and fc.constrain_check.isVisible()
      and not fc.canonical_combo.isVisible() and fc.model.key in MODELS)
fc.apply_settings(saved); app.processEvents()
check("a saved canonical project reopens on it",
      not fc.advanced_check.isChecked() and fc.model.key == "canonical_slope")
fc.apply_settings({"model": "ambipolar_back"}); app.processEvents()
check("a project saved with a velocity model opens in Advanced",
      fc.advanced_check.isChecked() and fc.model.key == "ambipolar_back")

print("\n=== 1. Roughness: the cap and the conformal tick ===\n")
from tmm.roughness import roughness_cap  # noqa: E402

stack_nm = [0, 115, 10, 40, 50, 80, 0]     # glass, ITO, HTL, perovskite, ETL, Ag, air
cap, why = roughness_cap(stack_nm, 1, False)
check("not conformal: σ at ITO-HTL is capped at the 10 nm HTL", cap == 10.0, why)
cap, why = roughness_cap(stack_nm, 1, True)
check("conformal HTL: the cap is the 40 nm layer beyond it", cap == 40.0, why)
check("a semi-infinite medium bounds nothing", roughness_cap(stack_nm, 0, False)[0] == 115.0)
check("no interface, no cap", roughness_cap(stack_nm, None)[0] == float("inf"))

w.tabs.setCurrentWidget(ct); app.processEvents()
thick = [float(v) for v in w.editor.get_stack()["thicknesses"]]
thick[0] = thick[-1] = 0.0
ct.rough_check.setChecked(True); app.processEvents()
k = ct.interface_combo.currentData()
expect, _ = roughness_cap(thick, k, False)
check("IQE tab: σ cannot be typed past the cap",
      abs(ct.sigma_spin.maximum() - min(expect, 1000.0)) < 1e-9,
      f"interface {k}, maximum {ct.sigma_spin.maximum():.0f} nm")
ct.sigma_spin.setValue(5000.0)
check("5000 nm is refused", ct.sigma_spin.value() <= min(expect, 1000.0))
ct.conformal_check.setChecked(True); app.processEvents()
expect_c, _ = roughness_cap(thick, k, True)
check("the tick moves the cap to the conformal rule",
      abs(ct.sigma_spin.maximum() - min(expect_c, 1000.0)) < 1e-9,
      f"maximum {ct.sigma_spin.maximum():.0f} nm")
check("the tick is saved with the tab", ct.settings()["roughness"]["conformal"] is True)
ct.conformal_check.setChecked(False); ct.sigma_spin.setValue(0.0)
ct.rough_check.setChecked(False); app.processEvents()
ed = w.editor
check("stack tab: the tick is hidden with no rough interface, and saved in the stack",
      ed.conformal_check.isHidden() and ed.get_stack()["roughConformal"] is False)
box = ed._rough_box(1)
box.setChecked(True); app.processEvents()
check("stack tab: the tick appears with a rough interface", not ed.conformal_check.isHidden())
box.setChecked(False); app.processEvents()

print(f"\n{'ALL PASSED' if not _fail else str(len(_fail)) + ' FAILED: ' + '; '.join(_fail)}")
sys.exit(1 if _fail else 0)

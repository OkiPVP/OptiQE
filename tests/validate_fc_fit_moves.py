"""
The collection-model tab's fit: does it move, and does it say so when it does not.

Reported as "the synthetic IQE is well calculated, the problem is the fit", with
a panel whose fitted curve lay exactly on the starting curve, ten points below
the measurement. The fit machinery was not broken: on a clean stack it recovers
La and Sext_eff exactly from a wrong start, which is the first section here.

What it did not do was tell anyone when it returned its own starting point.
Three ways that happens:

  1. a hard fC(0)/fC'(0) constraint already satisfied at the start, which in
     hard mode outweighs the spectrum by a thousand, so the starting point is a
     minimum whatever the IQE says
  2. a parameter the measurement cannot see anywhere in its bracket
  3. every free parameter starting on its own bracket

and two things that were reported wrongly while it happened: the plotted model
was not the one the fit minimized at the device level, and the panel named the
wrong denominator for the measured points.
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import numpy as np
import PySide6.QtWidgets  # noqa: F401  imported for its effect on the backend
from PySide6.QtWidgets import QApplication

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
app = QApplication.instance() or QApplication([])

from gui.main_window import MainWindow
from tmm.fc_fit import FCConstraint, fc0_and_slope, fit_fc, model_iqe
from tmm.fc_models import MODELS

PASS, FAIL = [], []


def check(name, ok, detail=""):
    (PASS if ok else FAIL).append(name)
    line = f"  {'PASS' if ok else 'FAIL'}  {name:<62}"
    print(line if not detail else line + "  " + detail)


ABSORBER = "FA₀.₈Cs₀.₂PbI₃ [1.58] (Subedi 2018)"
STACK = {
    "layers": ["Glass (Centurioni 2005)", "ITO rear (Manzoor 2018)", "Meo2PACZ",
               ABSORBER, "PCBM (Haddad 2020)", "BCP (Liu 2005)",
               "Ag (Ciesielski 2017)", "Air"],
    "thicknesses": [0.0, 121.0, 3.0, 710.0, 60.0, 5.0, 80.0, 0.0],
    "lambdaMin": 325.0, "lambdaMax": 850.0, "lambdastep": 1.0,
    "activeLayer": 3, "dGlassmm": 1.1,
    "roughInterface": None, "roughSigma": 0.0, "roughLc": 50.0,
}

from PySide6.QtWidgets import QMessageBox  # noqa: E402
# a modal box would block an offscreen run; the checks below catch the failure
QMessageBox.warning = staticmethod(lambda *a, **k: None)
win = MainWindow()

win.editor.load_reference_stack()  # new windows start with Air alone (2026-11-20)
app.processEvents()
tab = next(getattr(win, n) for n in dir(win)
           if getattr(win, n, None).__class__.__name__ == "CollectionTab")
fc_tab = next(getattr(win, n) for n in dir(win)
              if getattr(win, n, None).__class__.__name__ == "FCTab")
win.editor.set_stack(STACK)
app.processEvents()
# the IQE tab builds its layer rows when shown; a window opened on Air alone
# has none for this stack until they are rebuilt (2026-11-20)
tab.refresh_stack()
app.processEvents()
check("the stack resolved its absorber",
      win.editor.get_stack()["layers"][3] == ABSORBER,
      win.editor.get_stack()["layers"][3])

lam = np.arange(330.0, 845.0, 5.0)
tab.load_arrays("synthetic", lam, np.full_like(lam, 0.5),
                reflectance=np.full_like(lam, 0.1))
app.processEvents()
tab.run_analysis()
app.processEvents()
fc_tab.load_devices()
app.processEvents()
ctx = fc_tab.ctx
check("the optical context carries a real absorptance",
      float(np.nanmean(ctx.A_active)) > 0.3,
      f"mean A_active {float(np.nanmean(ctx.A_active)):.3f}")

model = MODELS["ambipolar_symmetric"]
truth = {p.key: p.default for p in model.params}
truth.update(d=ctx.d_cm, La=900 / 1e7, Da=0.5, Sext_eff=1e5)
share = np.where(ctx.A_device > 0, ctx.A_active / ctx.A_device, 0.0)
iqe_truth = model_iqe(model, truth, ctx) * share
eqe_syn = np.interp(lam, ctx.lam_nm, iqe_truth * ctx.A_device)

# --- 1. the fit recovers what made the data --------------------------------
WRONG = {"La": 300 / 1e7, "Sext_eff": 1e3}
for free in (["La"], ["Sext_eff"], ["La", "Sext_eff"]):
    # Only the fitted parameters start wrong. Perturbing one that is then held
    # fixed asks the fit to reach a point the model cannot reach, which is a
    # different question from whether the optimizer moves.
    start = dict(truth)
    start.update({k: WRONG[k] for k in free})
    r = fit_fc("ambipolar_symmetric", start, free, ctx, lam, eqe_syn,
               level="iqe_device")
    worst = max(abs(r.values[k] / truth[k] - 1.0) for k in free)
    check(f"recovers {'+'.join(free)} from a wrong start", worst < 1e-3,
          f"worst relative error {worst:.2e}, rmse {r.rmse:.2e}")
    check(f"   and reports no stall for {'+'.join(free)}", not r.stalled,
          repr(r.stalled[:40]))

# --- 2. the reported model is the one that was fitted ----------------------
start = dict(truth)
start.update(La=300 / 1e7, Sext_eff=1e3)
r = fit_fc("ambipolar_symmetric", start, ["La"], ctx, lam, eqe_syn,
           level="iqe_device")
plain = model_iqe(model, r.values, ctx)
scaled = plain * share
check("iqe_model carries the device-level share",
      np.allclose(r.iqe_model, scaled, atol=1e-12)
      and not np.allclose(r.iqe_model, plain, atol=1e-6),
      f"max gap to the unscaled curve {float(np.nanmax(abs(plain - scaled))):.3f}")
check("initial_iqe carries it too",
      np.allclose(r.initial_iqe, model_iqe(model, start, ctx) * share, atol=1e-12))
r_act = fit_fc("ambipolar_symmetric", start, ["La"], ctx, lam, eqe_syn, level="iqe")
check("the active-layer level is left alone",
      np.allclose(r_act.iqe_model, model_iqe(model, r_act.values, ctx), atol=1e-12))

# --- 3. a hard constraint already satisfied at the start -------------------
fc0_s, sl_s = fc0_and_slope("ambipolar_symmetric", start)
con_hard = FCConstraint(fc0=fc0_s, fc0_sigma=0.01, fc_prime_per_nm=sl_s / 1e7,
                        fc_prime_sigma=abs(sl_s / 1e7) * 0.1, mode="hard")
r = fit_fc("ambipolar_symmetric", start, ["La", "Sext_eff"], ctx, lam, eqe_syn,
           level="iqe_device", constraint=con_hard)
rel = abs(r.values["La"] / start["La"] - 1.0)
check("a satisfied hard constraint freezes the fit", rel < 1e-4,
      f"La moved by {rel:.2e} of itself")
check("and the freeze is reported", bool(r.stalled), r.stalled[:56])
check("the report names the constraint", "hard constraint" in r.stalled)
check("and quotes the RMSE the spectrum was left at",
      f"{r.rmse_start:.4f}" in r.stalled, f"rmse_start {r.rmse_start:.4f}")
check("rmse_start is the starting RMSE, not the fitted one",
      abs(r.rmse_start - r.rmse) < 1e-6 and r.rmse_start > 0.5,
      f"start {r.rmse_start:.6f}, end {r.rmse:.6f}")

con_soft = FCConstraint(fc0=fc0_s, fc0_sigma=0.01, fc_prime_per_nm=sl_s / 1e7,
                        fc_prime_sigma=abs(sl_s / 1e7) * 0.1, mode="weighted")
r_soft = fit_fc("ambipolar_symmetric", start, ["La", "Sext_eff"], ctx, lam, eqe_syn,
                level="iqe_device", constraint=con_soft)
check("weighted mode still moves", r_soft.values["La"] != start["La"],
      f"La {start['La']:.3g} -> {r_soft.values['La']:.3g}")

# --- 4. a parameter the data cannot see ------------------------------------
# Checked on the diagnosis directly. Every parameter of every shipped model
# does move its own output, which is the point of them, so a residual that
# genuinely ignores one has to be constructed rather than found.
from tmm.fc_fit import _diagnose_stall

specs = [("ghost", False, 0.0, 10.0)]
theta0 = [5.0]
target_flat = np.full(20, 0.5)
said = _diagnose_stall(specs, theta0,
                       predict=lambda v: np.full(20, 0.9),
                       target=target_flat, values={"ghost": 5.0},
                       unpack=lambda t: {"ghost": t[0]},
                       model_key="ambipolar_symmetric", constraint=None,
                       c_scale=None, rmse_start=0.4)
check("an unseeable parameter is named rather than called converged",
      "does not respond" in said and "ghost" in said, said[:62])

# and a live parameter is not accused of being dead
alive = _diagnose_stall(specs, theta0,
                        predict=lambda v: np.full(20, 0.5 + 0.01 * v["ghost"]),
                        target=target_flat, values={"ghost": 5.0},
                        unpack=lambda t: {"ghost": t[0]},
                        model_key="ambipolar_symmetric", constraint=None,
                        c_scale=None, rmse_start=0.05)
check("a live parameter is not called dead", "does not respond" not in alive,
      alive[:62])

# --- 5. the panel names the denominator it used ----------------------------
idx_device = fc_tab.level_combo.findData("iqe_device")
if idx_device >= 0:
    fc_tab.level_combo.setCurrentIndex(idx_device)
    check("device level asks for 1-R-T", fc_tab._denominator_label() == "1-R-T",
          fc_tab._denominator_label())
idx_active = fc_tab.level_combo.findData("iqe")
if idx_active >= 0:
    fc_tab.level_combo.setCurrentIndex(idx_active)
    check("active-layer level asks for 1-R-T-A_par",
          fc_tab._denominator_label() == "1-R-T-A_{par}",
          fc_tab._denominator_label())

print()
print(f"{len(PASS)} passed, {len(FAIL)} failed")
if FAIL:
    for name in FAIL:
        print("   failed:", name)
    sys.exit(1)
print()
print("all checks passed")

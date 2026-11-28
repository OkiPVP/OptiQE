"""
Measurement errors as weights, in the thickness fit and the collection-model fit.

The contract, in order of importance:

  1. errors left at zero change nothing, to the last bit, in either fit
  2. a floor-only error is a constant sigma and moves no minimum, only the scale
  3. with the stated errors matching the noise that is really in the data, the
     weighted fit recovers the truth and reports a reduced chi-square near 1
  4. a fit that cannot be weighted consistently says so and runs unweighted
  5. the interface puts the inputs beside the imports and the project keeps them

The formula under all of it is Kurt Taretto's:

    sigma_X   = sqrt((p X / 100)^2 + a^2)
    sigma_IQE = sqrt((sigma_EQE / D)^2 + (IQE sigma_D / D)^2),
    sigma_D   = sqrt(sigma_R^2 + sigma_T^2)
"""

import os
import sys
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np

from tmm.fitting import ExperimentalData, FitConfig, run_fit
from tmm.measurement_error import (MeasurementError, describe_reduced_chi2,
                                   iqe_sigma, reduced_chi2)
from tmm.stack import run_tmm

_failures = []


def check(label, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {label:60} {detail}")
    if not ok:
        _failures.append(label)


# --- 0. the arithmetic ------------------------------------------------------
print("the error model")
e = MeasurementError(percent=2.0, floor=0.005)
x = np.array([0.0, 0.1, 0.5, 1.0])
want = np.sqrt((0.02 * x) ** 2 + 0.005 ** 2)
check("sigma is sqrt((p X/100)^2 + a^2)", np.allclose(e.sigma(x), want),
      f"{e.sigma(x).round(5)}")
check("the floor holds a zero reading away from zero", e.sigma([0.0])[0] == 0.005)
check("both zero means not set", not MeasurementError().enabled)
check("either one set means set",
      MeasurementError(percent=1.0).enabled and MeasurementError(floor=0.01).enabled)
check("a relative error with no floor is flagged on near-zero readings",
      MeasurementError(percent=2.0).floor_limited([0.0, 0.5])
      and not MeasurementError(percent=2.0, floor=0.001).floor_limited([0.0]))
check("it describes itself the way the fields read", e.describe() == "2 % + 0.5 pp",
      e.describe())
check("and survives the project file",
      MeasurementError.from_dict(e.to_dict()) == e)

iqe, eqe_v, d = np.array([0.8]), np.array([0.6]), np.array([0.75])
eq_e, r_e, t_e = (MeasurementError(1.0, 0.002), MeasurementError(2.0, 0.005),
                  MeasurementError(0.0, 0.003))
r_v, t_v = np.array([0.2]), np.array([0.05])
s_eqe = np.sqrt((0.01 * 0.6) ** 2 + 0.002 ** 2)
s_d = np.sqrt((0.02 * 0.2) ** 2 + 0.005 ** 2 + 0.003 ** 2)
hand = np.sqrt((s_eqe / 0.75) ** 2 + (0.8 * s_d / 0.75) ** 2)
got = iqe_sigma(iqe, eqe_v, d, eq_e, r_v, r_e, t_v, t_e)
check("sigma_IQE matches the propagation by hand", np.allclose(got, hand),
      f"{float(got[0]):.6f} against {float(hand):.6f}")
check("reduced chi-square divides by the degrees of freedom",
      reduced_chi2(100.0, 52, 2) == 2.0)
check("and its verdict reads the number",
      "within the stated errors" in describe_reduced_chi2(1.05)
      and "does not describe" in describe_reduced_chi2(40.0))


# --- a stack to fit, as in validate_sigma_fit --------------------------------
LAM = np.linspace(400.0, 1000.0, 121)
TRUE_TH = np.array([0.0, 100.0, 480.0, 60.0, 0.0])
N = np.zeros((LAM.size, 5), dtype=complex)
N[:, 0] = 1.0
N[:, 1] = 1.9
N[:, 2] = 2.5 + 0.05j
N[:, 3] = 1.6
N[:, 4] = 1.5 + 3.0j
SOLVE = dict(n0=1.0, is_front_glass=False, d_front_nm=0.0)


def synth(th):
    return run_tmm(N, th, LAM, compute_profile=False, **SOLVE).reflectance(True)


def config(r_values, **kw):
    base = dict(fit_layer_indices=[2], bounds=[(430.0, 530.0)], use_R=True,
                Rexp=ExperimentalData(lam=LAM, values=r_values))
    base.update(kw)
    return FitConfig(**base)


start = TRUE_TH.copy()
start[2] = 470.0
R_clean = synth(TRUE_TH)

# --- 1. unset changes nothing ----------------------------------------------
print()
print("errors left at zero")
plain = run_fit(start, N, LAM, config(R_clean), **SOLVE)
zeroed = run_fit(start, N, LAM, config(R_clean, r_error=MeasurementError()), **SOLVE)
check("a zero error is the unweighted fit, thickness to the last bit",
      plain.fitted_thicknesses[2] == zeroed.fitted_thicknesses[2],
      f"{plain.fitted_thicknesses[2]!r}")
check("and cost to the last bit", plain.cost == zeroed.cost)
check("and it is not reported as weighted",
      not zeroed.weighted and not np.isfinite(zeroed.chi2_reduced))

# --- 2. a constant sigma moves no minimum ----------------------------------
print()
print("a floor-only error")
rng = np.random.default_rng(1)
R_noisy = R_clean + rng.normal(0.0, 0.004, R_clean.shape)
unw = run_fit(start, N, LAM, config(R_noisy), **SOLVE)
flat = run_fit(start, N, LAM, config(R_noisy, r_error=MeasurementError(floor=0.004)),
               **SOLVE)
check("the same thickness as the unweighted fit",
      abs(unw.fitted_thicknesses[2] - flat.fitted_thicknesses[2]) < 0.05,
      f"{unw.fitted_thicknesses[2]:.3f} and {flat.fitted_thicknesses[2]:.3f} nm")
check("with the cost rescaled by 1/sigma^2",
      abs(flat.cost - unw.cost / 0.004 ** 2) / flat.cost < 1e-3,
      f"{flat.cost:.2f} against {unw.cost / 0.004 ** 2:.2f}")
check("and a reduced chi-square near 1, since the floor is the real noise",
      0.6 < flat.chi2_reduced < 1.6, f"{flat.chi2_reduced:.2f}")

# --- 3. heteroscedastic noise, stated correctly ------------------------------
print()
print("noise that grows with R, stated as it is")
err = MeasurementError(percent=3.0, floor=0.002)
chis, hits = [], []
for seed in range(6):
    rng = np.random.default_rng(100 + seed)
    R_het = R_clean + rng.normal(0.0, 1.0, R_clean.shape) * err.sigma(R_clean)
    w = run_fit(start, N, LAM, config(R_het, r_error=err), **SOLVE)
    chis.append(w.chi2_reduced)
    hits.append(abs(w.fitted_thicknesses[2] - TRUE_TH[2]))
check("the weighted fit is reported as weighted", w.weighted)
check("the reduced chi-square averages near 1 over six noise draws",
      0.75 < float(np.mean(chis)) < 1.3, f"mean {np.mean(chis):.2f}")
check("and the thickness is recovered within a nanometer every time",
      max(hits) < 1.0, f"worst {max(hits):.3f} nm")

# stated ten times too small, the chi-square says so
tight = run_fit(start, N, LAM, config(R_het, r_error=MeasurementError(0.3, 0.0002)),
                **SOLVE)
check("errors stated ten times too small give a chi-square near 100",
      30.0 < tight.chi2_reduced < 300.0, f"{tight.chi2_reduced:.1f}")

# --- 4. inconsistent weighting is refused, and said -------------------------
print()
print("a fit that cannot be weighted consistently")
T_clean = run_tmm(N, TRUE_TH, LAM, compute_profile=False, **SOLVE).transmittance(True)
mixed = config(R_noisy, use_T=True, Texp=ExperimentalData(lam=LAM, values=T_clean),
               r_error=MeasurementError(2.0, 0.003))
res = run_fit(start, N, LAM, mixed, **SOLVE)
check("R weighted and T not: the fit runs unweighted", not res.weighted)
check("and names what is missing", "not for T" in res.weight_note, res.weight_note[:52])
both = replace(mixed, t_error=MeasurementError(0.0, 0.003))
check("with both set it weights", run_fit(start, N, LAM, both, **SOLVE).weighted)


# --- 5. the collection-model fit and the interface --------------------------
print()
print("the collection-model fit")
import PySide6.QtWidgets  # noqa: F401
from PySide6.QtWidgets import QApplication

app = QApplication.instance() or QApplication([])
from gui.main_window import MainWindow
from gui.error_input import ErrorInput
from tmm.fc_fit import fit_fc, model_iqe
from tmm.fc_models import MODELS

ABSORBER = "FA₀.₈Cs₀.₂PbI₃ [1.58] (Subedi 2018)"
STACK = {"layers": ["Glass (Centurioni 2005)", "ITO rear (Manzoor 2018)", "Meo2PACZ",
                    ABSORBER, "PCBM (Haddad 2020)", "BCP (Liu 2005)",
                    "Ag (Ciesielski 2017)", "Air"],
         "thicknesses": [0.0, 121.0, 3.0, 710.0, 60.0, 5.0, 80.0, 0.0],
         "lambdaMin": 325.0, "lambdaMax": 850.0, "lambdastep": 1.0,
         "activeLayer": 3, "dGlassmm": 1.1,
         "roughInterface": None, "roughSigma": 0.0, "roughLc": 50.0}
from PySide6.QtWidgets import QMessageBox  # noqa: E402
QMessageBox.warning = staticmethod(lambda *a, **k: None)  # never block an offscreen run
win = MainWindow()
win.editor.load_reference_stack()  # new windows start with Air alone (2026-11-20)
app.processEvents()
tab = win.collection_tab
fc_tab = next(getattr(win, n) for n in dir(win)
              if getattr(win, n, None).__class__.__name__ == "FCTab")
win.editor.set_stack(STACK)
app.processEvents()
tab.refresh_stack()  # rows were built for the Air-alone window (2026-11-20)
app.processEvents()
lam = np.arange(330.0, 845.0, 5.0)
tab.load_arrays("synthetic", lam, np.full_like(lam, 0.5),
                reflectance=np.full_like(lam, 0.1))
app.processEvents()
tab.run_analysis()
app.processEvents()
fc_tab.load_devices()
app.processEvents()
ctx = fc_tab.ctx
model = MODELS["ambipolar_symmetric"]
truth = {p.key: p.default for p in model.params}
truth.update(d=ctx.d_cm, La=900 / 1e7, Da=0.5, Sext_eff=1e5)
share = np.where(ctx.A_device > 0, ctx.A_active / ctx.A_device, 0.0)
eqe_true = np.interp(lam, ctx.lam_nm, model_iqe(model, truth, ctx) * share * ctx.A_device)
start_fc = dict(truth)
start_fc.update(La=300 / 1e7, Sext_eff=1e3)

base_fit = fit_fc("ambipolar_symmetric", start_fc, ["La", "Sext_eff"], ctx, lam,
                  eqe_true, level="iqe_device")
zero_fit = fit_fc("ambipolar_symmetric", start_fc, ["La", "Sext_eff"], ctx, lam,
                  eqe_true, level="iqe_device", eqe_error=MeasurementError())
check("no EQE error is the unweighted fit, to the last bit",
      base_fit.values["La"] == zero_fit.values["La"]
      and base_fit.rmse == zero_fit.rmse and not zero_fit.weighted)

eqe_err = MeasurementError(percent=1.0, floor=0.003)
rng = np.random.default_rng(7)
eqe_noisy = eqe_true + rng.normal(0.0, 1.0, eqe_true.shape) * eqe_err.sigma(eqe_true)
wfit = fit_fc("ambipolar_symmetric", start_fc, ["La", "Sext_eff"], ctx, lam,
              eqe_noisy, level="iqe_device", eqe_error=eqe_err)
check("with the EQE error stated it weights", wfit.weighted)
check("and carries a sigma for every fitted point",
      wfit.iqe_sigma is not None and wfit.iqe_sigma.size == wfit.lam_fit.size)
check("the reduced chi-square is near 1 when the error is the real noise",
      0.6 < wfit.chi2_reduced < 1.6, f"{wfit.chi2_reduced:.2f}")
# La is not recovered to a fixed percentage from one noise draw, and should
# not be expected to: it trades against Sext_eff, and on seed 7 the fit lands at
# 1085 +- 150 nm against a truth of 900, 1.2 of its own sigma away. The honest
# checks are that the truth sits inside the fit's own error bar, and that the
# weighted fit, given the right errors, is the more precise of the two.
se_la = wfit.stderr.get("La", np.nan)
check("the true La lies within 3 of the fit's own standard errors",
      np.isfinite(se_la) and abs(wfit.values["La"] - truth["La"]) < 3 * se_la,
      f"{wfit.values['La'] * 1e7:.0f} +- {se_la * 1e7:.0f} nm against 900")
w_se, u_se = [], []
for seed in range(7, 13):
    rng = np.random.default_rng(seed)
    y = eqe_true + rng.normal(0.0, 1.0, eqe_true.shape) * eqe_err.sigma(eqe_true)
    a = fit_fc("ambipolar_symmetric", start_fc, ["La", "Sext_eff"], ctx, lam, y,
               level="iqe_device", eqe_error=eqe_err)
    b = fit_fc("ambipolar_symmetric", start_fc, ["La", "Sext_eff"], ctx, lam, y,
               level="iqe_device")
    w_se.append(a.stderr.get("La", np.nan))
    u_se.append(b.stderr.get("La", np.nan))
check("weighting by the true errors tightens La over six draws",
      np.nanmean(w_se) < np.nanmean(u_se),
      f"mean sigma {np.nanmean(w_se) * 1e7:.0f} nm weighted, "
      f"{np.nanmean(u_se) * 1e7:.0f} unweighted")
check("the RMSE stays in IQE units, not in sigmas",
      wfit.rmse < 0.05, f"{wfit.rmse:.4f}")

r_only = fit_fc("ambipolar_symmetric", start_fc, ["La"], ctx, lam, eqe_true,
                level="iqe_device", r_error=MeasurementError(2.0, 0.005))
check("an R error without an EQE error is refused, and said",
      not r_only.weighted and "not for the EQE" in r_only.weight_note,
      r_only.weight_note[:48])

# --- 6. the stated errors reach the error of the result (5.4.1) --------------
# A tenfold error is a constant factor on every sigma: it moves no minimum, so
# the fitted values must not change, and it must make the statistical error of
# every fitted parameter ten times larger. Before 5.4.1 the fC fit multiplied
# its covariance by chi2/dof, which cancels the stated errors exactly, and the
# thickness fit reported no error at all.
print()
print("the stated errors reach the parameter errors")
x10 = MeasurementError(percent=10.0, floor=0.03)
w10 = fit_fc("ambipolar_symmetric", start_fc, ["La", "Sext_eff"], ctx, lam,
             eqe_noisy, level="iqe_device", eqe_error=x10)
check("fC fit: ten times the error leaves La where it was",
      abs(w10.values["La"] / wfit.values["La"] - 1) < 1e-3,
      f"{wfit.values['La'] * 1e7:.1f} and {w10.values['La'] * 1e7:.1f} nm")
# La is fitted in log10, and its error is reported as the multiplicative
# factor value * (10^sd - 1), which is not linear in sd. The log-space error is
# the one that scales with the stated errors.
def _log_sd(fit):
    return np.log10(1.0 + fit.stderr.get("La", np.nan) / fit.values["La"])


ratio = _log_sd(w10) / _log_sd(wfit)
check("and makes its statistical error ten times larger", 9.5 < ratio < 10.5,
      f"x{ratio:.2f} in log10(La)")
ratio_s = w10.stderr_scaled.get("La", np.nan) / wfit.stderr_scaled.get("La", np.nan)
check("while the error scaled by sqrt(chi2/dof) does not move", 0.95 < ratio_s < 1.05,
      f"x{ratio_s:.2f}")

R_het3 = R_clean * (1 + 0.03 * np.random.default_rng(3).normal(size=R_clean.shape))
t3 = run_fit(start, N, LAM, config(R_het3, r_error=MeasurementError(3.0, 0.0)), **SOLVE)
t30 = run_fit(start, N, LAM, config(R_het3, r_error=MeasurementError(30.0, 0.0)), **SOLVE)
check("thickness fit: 3 % and 30 % give the same thickness",
      abs(t3.fitted_thicknesses[2] - t30.fitted_thicknesses[2]) < 0.01,
      f"{t3.fitted_thicknesses[2]:.3f} and {t30.fitted_thicknesses[2]:.3f} nm")
ratio_t = t30.stat_errors.get(2, np.nan) / t3.stat_errors.get(2, np.nan)
check("and statistical errors ten times apart", 9.5 < ratio_t < 10.5,
      f"{t3.stat_errors.get(2, np.nan):.3f} and {t30.stat_errors.get(2, np.nan):.3f} nm")
check("with the truth inside a few of them when the error is the real noise",
      abs(t3.fitted_thicknesses[2] - 480.0) < 3 * t3.stat_errors.get(2, np.nan) + 1e-6,
      f"{t3.fitted_thicknesses[2]:.3f} ± {t3.stat_errors.get(2, np.nan):.3f} nm against 480")
check("an unweighted fit takes its error from the scatter",
      np.isfinite(unw.stat_errors.get(2, np.nan)) and "scatter" in unw.stat_basis,
      unw.stat_basis)
# chi-square is a million times the plain sum of squares here, and L-BFGS-B's
# first step scales with the gradient: before the cost was rescaled for the
# optimizer, a weighted fit could leave its own fringe order on the first step
# and stop at the end of the bracket.
far = run_fit(np.array([0.0, 100.0, 455.0, 60.0, 0.0]), N, LAM,
              config(R_het3, r_error=MeasurementError(3.0, 0.0)), **SOLVE)
check("a weighted fit descends in its own basin instead of jumping to the bracket",
      not far.at_bound and abs(far.fitted_thicknesses[2] - 480.0) < 2.0,
      f"{far.fitted_thicknesses[2]:.2f} nm from a start at 455")

print()
print("the interface")
inputs = [tab.eqe_error_input, tab.r_error_input, tab.t_error_input]
check("the IQE tab has an EQE, an R and a T error",
      all(isinstance(w, ErrorInput) for w in inputs))
# the buttons sit in a wrapping row since 2026-10-26, so the common ancestor
# is the group box rather than the buttons' own parent
from PySide6.QtWidgets import QGroupBox as _QGB
_box = tab.add_files_btn.parent()
while _box is not None and not isinstance(_box, _QGB):
    _box = _box.parent()
check("in the Measurements box, with the import buttons",
      _box is not None and all(_box.isAncestorOf(w) for w in inputs))
tab.eqe_error_input.set_error(MeasurementError(1.5, 0.002))
tab.r_error_input.set_error(MeasurementError(2.0, 0.005))
saved = tab.settings()
check("the project file records them", saved["measurement_errors"]["r"] ==
      {"percent": 2.0, "floor": 0.005}, str(saved["measurement_errors"]["r"]))
tab.eqe_error_input.set_error(MeasurementError())
tab.r_error_input.set_error(MeasurementError())
tab.apply_settings(saved)
check("and reopening restores them",
      tab.measurement_errors()["r"] == MeasurementError(2.0, 0.005)
      and tab.measurement_errors()["eqe"] == MeasurementError(1.5, 0.002))

from gui.fit_dialog import FitDialog

dlg = FitDialog(materials=STACK["layers"], thicknesses=STACK["thicknesses"],
                n=np.ones((5, len(STACK["layers"])), dtype=complex),
                lam=np.linspace(400, 800, 5), n0=1.0, is_front_glass=True,
                d_front_nm=1.1e6, parent=win)
grid = dlg.import_r_btn.parentWidget().layout()


def row_of(widget):
    idx = grid.indexOf(widget)
    return grid.getItemPosition(idx)[0] if idx >= 0 else None


check("the fit window has an R error in the R import's row",
      row_of(dlg.r_error_input) == row_of(dlg.import_r_btn) is not None)
check("and a T error in the T import's row",
      row_of(dlg.t_error_input) == row_of(dlg.import_t_btn) is not None)
check("seeded from the IQE tab",
      dlg.r_error_input.error() == MeasurementError(2.0, 0.005))

print()
if _failures:
    print(f"{len(_failures)} FAILED: " + ", ".join(_failures))
    sys.exit(1)
print("all checks passed")

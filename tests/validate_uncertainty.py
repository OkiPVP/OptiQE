"""
Validation of the optical-constant uncertainty propagation, and measurement of
how large that term actually is against the two already reported.

Three things are checked:

  Deming regression against a known answer. With error deliberately added to x,
  ordinary least squares must attenuate the slope and bias the intercept, and
  Deming with the correct variance ratio must recover both better. If it does
  not, the implementation is wrong.

  The Monte Carlo must widen with the stated uncertainty and collapse to the
  unperturbed answer when the uncertainty is set to zero.

  Then the real devices, to answer the question that motivated the work: is the
  optical-constant term larger than the window-choice term it is compared with.

Usage:
    python tests/validate_uncertainty.py [log_directory]
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np

from tmm.collection import analyze_measurement
from tmm.io_utils import import_iqe_log_columns
from tmm.materials import MaterialDatabase
from tmm.uncertainty import OpticalUncertainty, decompose, deming_fit, propagate

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DECOMPOSE_DRAWS = 50   # enough to see the terms, not enough to rank them; see below
# The measured devices are not distributed with the code. Point OPTIQE_DEVICE_DATA
# at the folder that holds kurt_fc/ and kurt_IQE/; without it the checks that
# need a measurement are skipped and say so.
DEVICE_DATA = Path(os.environ.get("OPTIQE_DEVICE_DATA", "")) if os.environ.get("OPTIQE_DEVICE_DATA") else None
DEFAULT_LOG_DIR = (DEVICE_DATA / "kurt_fc" / "iqe" / "new" if DEVICE_DATA
                   else Path(__file__).resolve().parent / "no_device_data")

MATERIALS = ["GlassSL10ppm", "ITOM", "Meo2PACZ", "FAPI_K", "PCBM (Gevaerts 2011)", "BCP (Liu 2005)", "AgC", "Air"]
THICKNESSES = np.array([0, 130, 3, 600, 20, 5, 80, 0], dtype=float)
ACTIVE_LAYER = 3
D_GLASS_MM = 1.1

_passes = 0
_failures = []


def check(label, ok, detail=""):
    global _passes
    if ok:
        _passes += 1
        print(f"  PASS  {label:<54s} {detail}")
    else:
        _failures.append(label)
        print(f"  FAIL  {label:<54s} {detail}")


def test_deming():
    print("\n=== 1. Deming regression recovers what OLS biases ===\n")
    rng = np.random.default_rng(3)
    true_slope, true_intercept = -2.5e-4, 0.95
    sigma_x, sigma_y = 12.0, 0.003          # nm on the x axis, IQE on the y axis
    delta = sigma_y ** 2 / sigma_x ** 2

    ols_a, dem_a, ols_b, dem_b = [], [], [], []
    for _ in range(400):
        x_true = np.linspace(126.0, 315.0, 30)
        y_true = true_intercept + true_slope * x_true
        x = x_true + rng.normal(0, sigma_x, x_true.size)
        y = y_true + rng.normal(0, sigma_y, x_true.size)
        b, a = np.polyfit(x, y, 1)
        ols_a.append(a); ols_b.append(b)
        bd, ad = deming_fit(x, y, delta)
        dem_a.append(ad); dem_b.append(bd)

    ols_a, dem_a = np.array(ols_a), np.array(dem_a)
    ols_b, dem_b = np.array(ols_b), np.array(dem_b)
    print(f"  true slope {true_slope:.3e}, true intercept {true_intercept}")
    print(f"  OLS    slope {ols_b.mean():.3e}  intercept {ols_a.mean():.5f}  "
          f"bias {ols_a.mean()-true_intercept:+.5f}")
    print(f"  Deming slope {dem_b.mean():.3e}  intercept {dem_a.mean():.5f}  "
          f"bias {dem_a.mean()-true_intercept:+.5f}")
    check("OLS attenuates the slope toward zero with error in x",
          abs(ols_b.mean()) < abs(true_slope) * 0.97,
          f"|slope| {abs(ols_b.mean()):.3e} vs true {abs(true_slope):.3e}")
    check("Deming recovers the slope better than OLS",
          abs(dem_b.mean() - true_slope) < abs(ols_b.mean() - true_slope))
    check("Deming recovers the intercept better than OLS",
          abs(dem_a.mean() - true_intercept) < abs(ols_a.mean() - true_intercept),
          f"{abs(dem_a.mean()-true_intercept):.5f} vs {abs(ols_a.mean()-true_intercept):.5f}")
    check("delta -> large reproduces ordinary least squares",
          np.isclose(deming_fit(np.arange(10.0), np.arange(10.0) * 2 + 1, 1e12)[0], 2.0,
                     rtol=1e-4))


def test_scale_invariance():
    """
    A multiplicative error in k cannot move fC(0), and lands one for one on
    fC'(0). This pins down both halves.

    alpha is proportional to k, so scaling k scales the x axis as
    alpha^-1 -> alpha^-1/(1+eps). For a straight line the intercept is read at
    x = 0, and rescaling x leaves that point untouched; the slope, being a ratio
    of a y span to an x span, picks up the factor exactly.

    This is why the calibration error of an nk table, which is the term one
    expects to dominate, turns out to be nearly harmless for fC(0) while being
    the leading term for fC'(0). It is worth a test because it is easy to assume
    a single uncertainty covers both numbers.
    """
    print("\n=== 1b. A multiplicative error in k: intercept vs slope ===\n")
    x = np.linspace(126.0, 315.0, 30)
    a_true, b_true = 0.95, -2.5e-4
    y = a_true + b_true * x
    for eps in (0.05, 0.20, -0.20):
        b, a = np.polyfit(x / (1 + eps), y, 1)
        check(f"k scaled by {1 + eps:.2f} leaves the intercept unchanged",
              np.isclose(a, a_true, atol=1e-12),
              f"intercept {a:.6f}")
        check(f"k scaled by {1 + eps:.2f} scales the slope by the same factor",
              np.isclose(b / b_true, 1 + eps, rtol=1e-10),
              f"slope ratio {b / b_true:.6f}, expected {1 + eps:.6f}")


def build_analyzer(db, lam, wl, eqe, rs):
    """One device, wrapped so the propagator can re-run it with perturbed n,k."""
    def analyze(stack_n, k_meas, d_offset):
        base = THICKNESSES.copy()
        base[ACTIVE_LAYER] = base[ACTIVE_LAYER] + d_offset
        return analyze_measurement(
            label="mc", wavelength_nm=wl, eqe=eqe, R_meas=rs,
            n=stack_n, lam=lam, base_thicknesses=base, active_layer=ACTIVE_LAYER,
            k_absorber=k_meas, n0=1.0, is_front_glass=True, d_front_nm=D_GLASS_MM * 1e6,
            fit_layer_indices=[ACTIVE_LAYER], fit_bounds=[(300.0, 900.0)],
            # As the GUI does it: the realizations are perturbations of an
            # answer already found, so each one descends locally rather than
            # searching the bracket again. See analyze_measurement.
            global_search=False,
            mode="rt_apar", diagnostics=False)
    return analyze


def main():
    log_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_LOG_DIR
    test_deming()
    test_scale_invariance()

    db = MaterialDatabase(str(DATA_DIR / "nk_optical_constants.xlsx"))
    lo, hi = db.range_nm()
    lam = np.arange(max(325.0, lo), min(850.0, hi) + 1.0, 1.0)
    n_stack = db.stack_nk(MATERIALS, lam)

    logs = sorted(log_dir.glob("*.log"))
    if not logs:
        print(f"\nskipped: needs the device logs (set OPTIQE_DEVICE_DATA); no .log files in {log_dir}")
        return 0 if not _failures else 1

    print("\n=== 2. Zero uncertainty must reproduce the unperturbed answer ===\n")
    path = logs[0]
    wl_all, cols = import_iqe_log_columns(str(path), ["EQE", "RS"])
    mask = (wl_all >= lam.min()) & (wl_all <= lam.max())
    wl, eqe, rs = wl_all[mask], cols["EQE"][mask], cols["RS"][mask]
    k_meas = np.imag(db.nk(MATERIALS[ACTIVE_LAYER], wl))
    analyze = build_analyzer(db, lam, wl, eqe, rs)

    baseline = analyze(n_stack, k_meas, 0.0)
    zero = propagate(analyze, lam, (wl, k_meas), n_stack, ACTIVE_LAYER,
                     OpticalUncertainty(0.0, 0.0, 0.0, 0.0, 0.0), n_draws=5, seed=1)
    check("zero uncertainty collapses onto the unperturbed fC(0)",
          np.allclose(zero.fc0, baseline.strong.fc0, atol=1e-9),
          f"spread {np.ptp(zero.fc0):.2e}")

    # Monotonicity is asked of the k scale term, not of the wavelength shift.
    # Scaling k scales the absorptance, so a larger stated error must spread
    # fC(0) further. A wavelength shift does not behave that way: it moves the
    # abscissa, the window search follows it, and the extrapolated intercept
    # lands in much the same place. Measured on DMF at 60 draws, the spread runs
    # 0.00194, 0.00184, 0.00183, 0.00229, 0.00168 and 0.00187 for shifts of 0.5,
    # 1, 2, 4, 6 and 10 nm, with no ordering at all, and 400 draws do not create
    # one. This check used to use the shift and passed on the luck of where the
    # old PCBM column put the fit; replacing that column in 4.74 exposed it.
    small = propagate(analyze, lam, (wl, k_meas), n_stack, ACTIVE_LAYER,
                      OpticalUncertainty(k_scale_sigma=0.01, shift_sigma_nm=0.0),
                      n_draws=60, seed=2)
    large = propagate(analyze, lam, (wl, k_meas), n_stack, ACTIVE_LAYER,
                      OpticalUncertainty(k_scale_sigma=0.10, shift_sigma_nm=0.0),
                      n_draws=60, seed=2)
    check("a larger stated k scale error gives a wider distribution",
          large.fc0_sigma > small.fc0_sigma,
          f"sigma {small.fc0_sigma:.4f} at 1% vs {large.fc0_sigma:.4f} at 10%")

    print("\n=== 3. The asymmetry survives the full chain, not just the algebra ===\n")
    # Only the k scale is switched on, so this isolates the term whose effect at
    # fixed window is known exactly: nothing on the intercept, one for one on the
    # slope. The full chain re-runs the window search, which can only add
    # variance, so one for one is a floor on the slope and not an equality. That
    # is the shape of the claim, so that is the shape of the test.
    k_sigma = 0.05
    k_only = propagate(analyze, lam, (wl, k_meas), n_stack, ACTIVE_LAYER,
                       OpticalUncertainty(k_scale_sigma=k_sigma, shift_sigma_nm=0.0),
                       n_draws=80, seed=4)
    rel_fc0 = k_only.fc0_sigma / abs(k_only.fc0_median)
    rel_slope = k_only.fc_prime_rel_sigma
    print(f"  with a {k_sigma * 100:g}% k scale error and nothing else:")
    print(f"    fC(0)  relative sigma {rel_fc0 * 100:6.2f}%")
    print(f"    fC'(0) relative sigma {rel_slope * 100:6.2f}%  "
          f"(resolved from zero: {k_only.fc_prime_resolved})")
    check("a k scale error moves the slope far more than the intercept",
          rel_slope > 3.0 * rel_fc0,
          f"{rel_slope / rel_fc0:.1f}x")
    check("the k scale error is a floor on the slope's relative spread",
          rel_slope >= 0.8 * k_sigma,
          f"{rel_slope * 100:.2f}% for {k_sigma * 100:g}% assumed; "
          f"the excess is the window search")

    print("\n=== 4. How large is the optical-constant term, really ===\n")
    unc = OpticalUncertainty(k_scale_sigma=0.05, shift_sigma_nm=3.0)
    print("  assumed: k scale 5%, wavelength shift 3 nm, thickness refitted each draw")
    slope_head = "fC'(0) rel"
    print(f"  {'device':7s} {'fC(0) base':>11s} {'window syst':>12s} "
          f"{'optical sigma':>14s} {'95% interval':>22s} {'ratio':>7s} "
          f"{slope_head:>11s}")
    ratios, slope_rels = [], []
    for path in logs:
        wl_all, cols = import_iqe_log_columns(str(path), ["EQE", "RS"])
        mask = (wl_all >= lam.min()) & (wl_all <= lam.max())
        wl_d, eqe_d, rs_d = wl_all[mask], cols["EQE"][mask], cols["RS"][mask]
        k_d = np.imag(db.nk(MATERIALS[ACTIVE_LAYER], wl_d))
        analyze_d = build_analyzer(db, lam, wl_d, eqe_d, rs_d)
        # the baseline now comes back inside the result, so there is no way to
        # compare against a differently configured run by accident
        out = propagate(analyze_d, lam, (wl_d, k_d), n_stack, ACTIVE_LAYER,
                        unc, n_draws=120, seed=7)
        lo95, hi95 = out.fc0_interval
        syst = out.baseline_window_syst
        ratio = out.fc0_sigma / syst if syst else np.nan
        ratios.append(ratio)
        # a percentage on an unresolved slope is not a measurement, so it is not
        # collected into the median below and it is not printed as one
        slope_txt = (f"{out.fc_prime_rel_sigma * 100:9.1f}%"
                     if out.fc_prime_resolved else "  unresolved")
        if out.fc_prime_resolved:
            slope_rels.append(out.fc_prime_rel_sigma)
        print(f"  {path.stem:7s} {out.baseline_fc0:11.4f} {syst:12.4f} "
              f"{out.fc0_sigma:14.4f} {f'{lo95:.4f} to {hi95:.4f}':>22s} {ratio:7.2f} "
              f"{slope_txt:>11s}")

    good = [r for r in ratios if np.isfinite(r)]
    if good:
        # Reported, not asserted. A threshold here would encode a prediction
        # rather than a property of the code, and the measurement is the point.
        # It came out at about a third of the window term, against an expectation
        # that it would dominate; see the scale-invariance test above for why.
        print(f"\n  optical-constant sigma / window-choice sigma: "
              f"median {np.median(good):.2f}, range {min(good):.2f} to {max(good):.2f}")
    slope_good = [r for r in slope_rels if np.isfinite(r)]
    if slope_good:
        print(f"  fC'(0) relative sigma on the {len(slope_good)} device(s) where the "
              f"slope is resolved: median {np.median(slope_good) * 100:.1f}%, range "
              f"{min(slope_good) * 100:.1f} to {max(slope_good) * 100:.1f}%, against 5% "
              f"assumed on the k scale.")
    if len(slope_good) < len(ratios):
        print(f"  on the other {len(ratios) - len(slope_good)} device(s) fC'(0) is not "
              f"resolved from zero: collection is flat over the fit window, so the "
              f"slope carries no usable information and its sign is not established.")

    print("\n=== 5. Which perturbation is responsible ===\n")
    full = OpticalUncertainty(k_scale_sigma=0.05, shift_sigma_nm=3.0,
                              k_jitter_sigma=0.03, n_scale_sigma=0.02)
    terms = decompose(analyze, lam, (wl, k_meas), n_stack, ACTIVE_LAYER,
                      full, n_draws=DECOMPOSE_DRAWS, seed=11)
    print(f"  {'term':18s} {'assumed':>10s} {'sigma fC(0)':>12s} {slope_head:>12s}")
    for t in terms:
        assumed = (f"{t['value'] * 100:g}%" if t["unit"] == "relative"
                   else f"{t['value']:g} nm")
        print(f"  {t['term']:18s} {assumed:>10s} {t['fc0_sigma']:12.4f} "
              f"{t['fc_prime_rel_sigma'] * 100:11.1f}%")

    # Reported, not asserted, and the reason is worth recording. The ranking was
    # measured across three seeds: at the 50 draws used here it permutes below the
    # leading term, at 200 and 400 it is identical every time. And "the total is
    # at least the largest single term" failed on one seed, so not even that is
    # safe. None of it is a property of the code, so none of it is a test. What is
    # asserted below is the function's contract, which does hold.
    print(f"\n  Ranking from {DECOMPOSE_DRAWS} draws, which is deliberately too few to")
    print("  rank by: the order below the leading term permutes across seeds at this")
    print("  count and settles only above about 200. Terms are also run")
    print("  independently and do not sum to the total.")

    check("decompose returns one row per non-zero term",
          len(terms) == 4, f"{len(terms)} rows for 4 active terms")
    check("decompose reports nothing when nothing is uncertain",
          decompose(analyze, lam, (wl, k_meas), n_stack, ACTIVE_LAYER,
                    OpticalUncertainty(0.0, 0.0, 0.0, 0.0, 0.0), n_draws=5) == [])
    check("every term produces a finite, non-negative spread",
          all(np.isfinite(t["fc0_sigma"]) and t["fc0_sigma"] >= 0 for t in terms))

    print()
    if _failures:
        print(f"{len(_failures)} CHECK(S) FAILED: " + ", ".join(_failures))
        return 1
    print(f"ALL {_passes} CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

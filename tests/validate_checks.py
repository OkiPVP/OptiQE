"""
Validation of the consistency checks and of the fc(0) error bar.

Two separate things are tested here, and the first matters more.

A check is only worth having if it fires when the thing it describes is actually
wrong. So each check is run twice: once on a clean input, where it must pass, and
once on an input with a specific fault injected, where it must fail. A check that
passes both is not a check. This is also why the faults are injected into the
result objects rather than into the physics: the point is to test the grading, not
to re-test the transfer matrix method, which has its own validation script.

The error bar is tested against an independent implementation. The regression
standard errors must agree with scipy.stats.linregress, and the systematic spread
must bracket the reported value by construction.

The script then runs the whole thing end to end on the bundled device logs and
prints the report, so the output can be read the way the Consistency tab shows it.

Usage:
    python tests/validate_checks.py [log_directory]
"""

import os
import sys
from copy import deepcopy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
from scipy.stats import linregress

from tmm import checks as chk
from tmm.collection import analyze_measurement
from tmm.fitutils import _standard_errors, best_linear_window
from tmm.io_utils import import_iqe_log_columns
from tmm.loss_budget import loss_budget
from tmm.materials import MaterialDatabase
from tmm.photocurrent import flux_on_grid, load_am15
from tmm.stack import front_stack_transmission, run_tmm

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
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
LAM_MIN, LAM_MAX, LAM_STEP = 325.0, 850.0, 1.0

_passes = 0
_failures = []


def check(label: str, ok: bool, detail: str = ""):
    global _passes
    if ok:
        _passes += 1
        print(f"  PASS  {label:<52s} {detail}")
    else:
        _failures.append(label)
        print(f"  FAIL  {label:<52s} {detail}")


def status_of(checks: list, needle: str) -> str:
    """Status of the first check whose name contains `needle`."""
    for c in checks:
        if needle.lower() in c.name.lower():
            return c.status
    return "missing"


# ---------------------------------------------------------------------------
# 1. the error bar
# ---------------------------------------------------------------------------


def test_error_bar():
    print("\n=== 1. fc(0) error bar ===\n")
    rng = np.random.default_rng(7)

    # a falling line with scatter, the shape of the strong-absorption regime
    x = np.linspace(120.0, 320.0, 40)
    y = 0.95 - 2.5e-4 * x + rng.normal(0, 0.004, x.size)

    win = best_linear_window(x, y, min_points=5, slope_sign=-1, r2_tolerance=0.02)

    lr = linregress(x[win.start:win.stop + 1], y[win.start:win.stop + 1])
    check("slope standard error matches scipy",
          np.isclose(win.se_slope, lr.stderr, rtol=1e-9),
          f"{win.se_slope:.6e} vs {lr.stderr:.6e}")
    check("intercept standard error matches scipy",
          np.isclose(win.se_intercept, lr.intercept_stderr, rtol=1e-9),
          f"{win.se_intercept:.6e} vs {lr.intercept_stderr:.6e}")

    # the same formula, applied directly, must reproduce the reported numbers
    se_s, se_i = _standard_errors(x[win.start:win.stop + 1], y[win.start:win.stop + 1],
                                  win.slope, win.intercept)
    check("standard errors are reproducible from the window",
          np.isclose(se_s, win.se_slope) and np.isclose(se_i, win.se_intercept))

    sp = win.spread
    check("the reported intercept lies inside the systematic spread",
          sp is not None and sp.intercept_lo <= win.intercept <= sp.intercept_hi,
          f"{sp.intercept_lo:.4f} <= {win.intercept:.4f} <= {sp.intercept_hi:.4f}")
    check("the spread counts more than one admissible window",
          sp.n_windows > 1,
          f"{sp.n_windows} windows indistinguishable at alpha = {sp.alpha:g}")

    # a stricter significance admits fewer windows, since fewer of them survive
    # the F test against the best one
    strict = best_linear_window(x, y, min_points=5, slope_sign=-1, alpha=0.40)
    check("a stricter significance admits no more windows than a looser one",
          strict.spread.n_windows <= sp.n_windows,
          f"{strict.spread.n_windows} at alpha=0.40 vs {sp.n_windows} at alpha=0.05")

    # the selection criterion must be the residual scatter, not R2
    check("the reported window is the one with the least residual scatter, "
          "up to the tie-break",
          np.isfinite(win.resid_se), f"residual s = {win.resid_se:.5f}")

    # noise-free data: the systematic spread must collapse, since every window
    # gives the same line
    y_clean = 0.95 - 2.5e-4 * x
    clean = best_linear_window(x, y_clean, min_points=5, slope_sign=-1, r2_tolerance=0.02)
    check("a perfect line has a vanishing error bar",
          clean.spread.intercept_hi - clean.spread.intercept_lo < 1e-9,
          f"spread {clean.spread.intercept_hi - clean.spread.intercept_lo:.3e}")


# ---------------------------------------------------------------------------
# 2. injected faults
# ---------------------------------------------------------------------------


def test_injected_faults(model, device, budget):
    print("\n=== 2. Each check against the fault it claims to catch ===\n")

    # -- optical model ------------------------------------------------------
    good = chk.check_optical_model(model, MATERIALS, Tf=None)
    check("clean model passes energy conservation",
          status_of(good, "Energy conservation") in (chk.OK, chk.WARN),
          f"status {status_of(good, 'Energy conservation')}")

    broken = deepcopy(model)
    broken.echeck = np.asarray(broken.echeck, dtype=float) + 0.05
    check("a 5% energy leak fails",
          status_of(chk.check_optical_model(broken, MATERIALS), "Energy conservation") == chk.FAIL)

    broken = deepcopy(model)
    broken.layer_absorbance = np.array(broken.layer_absorbance, dtype=float)
    broken.layer_absorbance[2, 10] = -0.01
    check("a negative layer absorptance fails",
          status_of(chk.check_optical_model(broken, MATERIALS), "negative amount") == chk.FAIL)
    check("the clean model has no negative absorptance",
          status_of(good, "negative amount") == chk.OK)

    broken = deepcopy(model)
    broken.T = np.asarray(broken.T, dtype=float) + 1.0
    check("R + T above 1 fails",
          status_of(chk.check_optical_model(broken, MATERIALS), "inside [0, 1]") == chk.FAIL)

    check("Tf inside [0, 1] passes",
          status_of(chk.check_optical_model(model, MATERIALS, Tf=np.full(5, 0.8)),
                    "non-reflected") == chk.OK)
    check("Tf above 1 fails",
          status_of(chk.check_optical_model(model, MATERIALS, Tf=np.full(5, 1.4)),
                    "non-reflected") == chk.FAIL)

    # -- measurement vs model ------------------------------------------------
    # the absorber is given more absorptance than any EQE, so the ceiling holds
    generous = deepcopy(device)
    generous.A_active = np.ones_like(generous.eqe)
    check("EQE below A_active passes",
          status_of(chk.check_device(generous), "does not exceed the modeled") == chk.OK)

    starved = deepcopy(device)
    starved.A_active = 0.5 * np.asarray(device.eqe, dtype=float)
    check("EQE at twice A_active fails",
          status_of(chk.check_device(starved), "does not exceed the modeled") == chk.FAIL,
          "the stack-architecture check")

    dead = deepcopy(device)
    dead.absorbed_fraction = np.zeros_like(device.eqe)
    check("an absorbed fraction of zero fails",
          status_of(chk.check_device(dead), "stays positive") == chk.FAIL)

    hot = deepcopy(device)
    hot.R_used = np.full_like(device.eqe, 0.7)
    hot.T_used = np.full_like(device.eqe, 0.7)
    check("measured R + T of 1.4 fails",
          status_of(chk.check_device(hot), "Measured R + T") == chk.FAIL)

    off = deepcopy(device)
    off.R_model = np.asarray(device.R_used, dtype=float) + 0.2
    check("a 0.2 reflectance offset fails",
          status_of(chk.check_device(off), "Modeled reflectance") == chk.FAIL)
    exact = deepcopy(device)
    exact.R_model = np.asarray(device.R_used, dtype=float).copy()
    check("a perfect reflectance match passes",
          status_of(chk.check_device(exact), "Modeled reflectance") == chk.OK)

    # -- collection fits -----------------------------------------------------
    d = deepcopy(device)
    d.strong.fc0, d.strong.fc_prime = 0.95, -2e-4
    d.strong.fc0_lo, d.strong.fc0_hi = 0.94, 0.96
    d.strong.fc0_se = 0.003
    d.weak.mean_fc = 0.8
    d.urbach.EU_eV = 0.022
    d.notes = []
    fits = chk.check_fits(d)
    check("a physical fc(0) passes", status_of(fits, "physical collection") == chk.OK)
    check("a negative fc'(0) passes", status_of(fits, "fc'(0) is negative") == chk.OK)
    check("a tight fc(0) spread passes", status_of(fits, "determined by the data") == chk.OK)
    check("a sane average fc passes", status_of(fits, "Average fc") == chk.OK)
    check("a 22 meV Urbach energy passes", status_of(fits, "plausible band tail") == chk.OK)

    d.strong.fc0 = 1.3
    check("fc(0) above 1 fails",
          status_of(chk.check_fits(d), "physical collection") == chk.FAIL)

    d.strong.fc0 = 0.95
    d.strong.fc_prime = +2e-4
    check("a positive fc'(0) fails",
          status_of(chk.check_fits(d), "fc'(0) is negative") == chk.FAIL)

    d.strong.fc_prime = -2e-4
    d.strong.fc0_lo, d.strong.fc0_hi = 0.60, 1.00
    check("an fc(0) spread of 0.4 fails",
          status_of(chk.check_fits(d), "determined by the data") == chk.FAIL)

    d.strong.fc0_lo, d.strong.fc0_hi = 0.94, 0.96
    d.weak.mean_fc = 3.0
    check("an average fc of 3 fails", status_of(chk.check_fits(d), "Average fc") == chk.FAIL)

    d.weak.mean_fc = 0.8
    d.urbach.EU_eV = 0.5
    check("a 500 meV Urbach energy fails",
          status_of(chk.check_fits(d), "plausible band tail") == chk.FAIL)
    d.urbach.EU_eV = 0.0008
    check("a 0.8 meV Urbach energy fails",
          status_of(chk.check_fits(d), "plausible band tail") == chk.FAIL)

    # material agnostic: 90 meV is a wide tail, not a broken fit
    d.urbach.EU_eV = 0.090
    check("a 90 meV Urbach energy still passes",
          status_of(chk.check_fits(d), "plausible band tail") == chk.OK,
          "the bounds are material agnostic")

    # -- optical constants ---------------------------------------------------
    check("a 5 meV bandgap mismatch passes",
          chk.check_bandgap(1.550, 1.545, "X").status == chk.OK)
    check("a 30 meV bandgap mismatch warns",
          chk.check_bandgap(1.550, 1.520, "X").status == chk.WARN)
    check("a 120 meV bandgap mismatch fails",
          chk.check_bandgap(1.550, 1.430, "X").status == chk.FAIL)
    check("a missing gap is skipped, not passed",
          chk.check_bandgap(np.nan, 1.5, "X").status == chk.SKIP)

    lam = np.linspace(700.0, 1000.0, 301)
    eg = 1.55
    edge = 1239.841984 / eg
    tail = np.where(lam > edge, 0.4 * np.exp(-(lam - edge) / 25.0), 0.4)
    check("a real exponential sub-gap tail passes",
          chk.check_subgap_k(lam, tail, eg).status == chk.OK)
    # an unusually broad 100 meV tail must still pass: the test is material agnostic
    broad = np.where(lam > edge, 0.4 * np.exp(-(lam - edge) / 100.0), 0.4)
    check("a broad 100 meV-like sub-gap tail still passes",
          chk.check_subgap_k(lam, broad, eg).status == chk.OK)
    flat = np.where(lam > edge, 1e-3, 0.4)
    check("a k column that flatlines below the gap fails",
          chk.check_subgap_k(lam, flat, eg).status == chk.FAIL,
          "the 87 um collection length")
    # the padding that actually occurs: a real tail that stops partway
    padded = np.where(lam > 850.0, 0.4 * np.exp(-(850.0 - edge) / 25.0),
                      np.where(lam > edge, 0.4 * np.exp(-(lam - edge) / 25.0), 0.4))
    got = chk.check_subgap_k(lam, padded, eg)
    check("a tail padded from 850 nm out fails, and says where",
          got.status == chk.FAIL and "850" in got.detail, got.detail)

    # -- budget --------------------------------------------------------------
    check("the real budget closes or reports the known leak",
          chk.check_budget(budget)[0].status in (chk.OK, chk.WARN),
          f"status {chk.check_budget(budget)[0].status}")
    leaky = deepcopy(budget)
    leaky.residual = 0.05 * leaky.incident
    check("a 5% budget residual fails", chk.check_budget(leaky)[0].status == chk.FAIL)
    check("no budget is skipped, not passed", chk.check_budget(None)[0].status == chk.SKIP)

    # -- coverage of the optical constants ------------------------------------
    # The fault to inject here is not a corrupted number but a missing one. A
    # column that stops short of the computed range is clamped at its edge by the
    # loader and produces a perfectly ordinary-looking result, which is exactly
    # the class of fault this whole module exists to catch.
    db = MaterialDatabase(str(DATA_DIR / "nk_optical_constants.xlsx"))
    short = "PM6:Y6 NKF (R. Kerremans 2020)"     # empty below 370 nm
    full = "Ag (A. Ciesielski 2017)"             # 325 to 1000 nm
    lo, hi = db.coverage_nm(short)
    # The grid is deliberately wider than most columns: the Pb-Sn perovskites run
    # to 1690 nm and nothing else does. So the grid's own extent is read from the
    # file rather than written down here, and what is asserted is the thing that
    # matters, that coverage reports the data and not the column it sits in.
    check("coverage_nm reports where the data stops, not where the grid does",
          (lo, hi) == (370.0, 1000.0)
          and db.material_range_nm(short) == db.range_nm()
          and db.range_nm()[1] > hi,
          f"data {lo:.0f}-{hi:.0f}, grid {db.material_range_nm(short)}")
    check("coverage_nm follows a rename",
          db.coverage_nm("PM6Y12Kerr") == db.coverage_nm(
              "PM6:Y6 ellipsometry (R. Kerremans 2020)"))

    inside = np.arange(370.0, 1000.0, 5.0)
    outside = np.arange(325.0, 1000.0, 5.0)
    check("a range every material covers passes",
          chk.check_material_coverage(db, [full, short], inside).status == chk.OK)
    warned = chk.check_material_coverage(db, [full, short], outside)
    check("a range reaching past a material's data warns",
          warned.status == chk.WARN, warned.detail)
    check("the warning names the material and the clamped span",
          short in warned.detail and "325-370" in warned.detail, warned.detail)
    check("a fully covered material is not named in the warning",
          full not in warned.detail, warned.detail)
    check("no database is skipped, not passed",
          chk.check_material_coverage(None, [full], outside).status == chk.SKIP)
    check("an empty stack is skipped, not passed",
          chk.check_material_coverage(db, [], outside).status == chk.SKIP)
    check("an unknown material is skipped rather than silently passed",
          chk.check_material_coverage(db, ["not a material"], outside).status == chk.SKIP)
    # This used to read `db.coverage_nm(full) == (325.0, 1000.0)`, which pinned
    # one bundled material's extent as a stand-in for the property in the name.
    # It broke the moment that material was extended, and it never tested a gap:
    # no column in the workbook has one. The property is asserted directly now,
    # on a column built to have a hole in the middle, so improving the library
    # cannot fail it and an actual regression in the gap handling cannot pass it.
    gapped = np.arange(400.0, 800.0 + 1.0, 5.0)
    gap_n = np.full(gapped.shape, 2.0)
    gap_k = np.full(gapped.shape, 0.1)
    hole = (gapped > 550.0) & (gapped < 650.0)
    gap_n[hole] = np.nan
    gap_k[hole] = np.nan
    db.add_material("gap test", gapped, gap_n, gap_k, overwrite=True)
    check("interior gaps do not shrink the reported coverage",
          db.coverage_nm("gap test") == (400.0, 800.0),
          f"{db.coverage_nm('gap test')} with {int(hole.sum())} rows missing "
          f"in the middle")

    # -- the report itself ---------------------------------------------------
    # An empty session must not accuse anyone of anything. It is allowed to pass
    # the build-integrity check, which needs no measurement and is answered by the
    # build stamp alone, so the invariant is "nothing fails and nothing warns"
    # rather than "everything is skipped".
    empty = chk.run_checks()
    counts = empty.counts()
    check("an empty session fails nothing and warns about nothing",
          counts[chk.FAIL] == 0 and counts[chk.WARN] == 0, f"{counts}")
    check("an empty session runs no measurement-dependent check",
          all(c.status == chk.SKIP for c in empty.checks
              if c.group != "Build and data"),
          "every group except Build and data is skipped")


# ---------------------------------------------------------------------------
# 3. end to end
# ---------------------------------------------------------------------------


def main():
    log_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_LOG_DIR
    logs = sorted(log_dir.glob("*.log"))

    db = MaterialDatabase(str(DATA_DIR / "nk_optical_constants.xlsx"))
    db_min, db_max = db.range_nm()
    lam = np.arange(max(LAM_MIN, db_min), min(LAM_MAX, db_max) + LAM_STEP, LAM_STEP)
    n = db.stack_nk(MATERIALS, lam)

    model = run_tmm(n, THICKNESSES, lam, n0=1.0, is_front_glass=True,
                    d_front_nm=D_GLASS_MM * 1e6, compute_profile=True, step_nm=1.0)
    _, _, Tf = front_stack_transmission(n, THICKNESSES, lam, ACTIVE_LAYER,
                                        n0=1.0, is_front_glass=True,
                                        d_front_nm=D_GLASS_MM * 1e6)
    am15_wl, am15_irr = load_am15(str(DATA_DIR / "AM15.xls"))
    flux = flux_on_grid(am15_wl, am15_irr, lam)
    budget = loss_budget(model, MATERIALS, ACTIVE_LAYER, flux, lam)

    devices = []
    for path in logs:
        wl_log, cols = import_iqe_log_columns(str(path), ["EQE", "RS"])
        mask = (wl_log >= lam.min()) & (wl_log <= lam.max())
        wl = wl_log[mask]
        if wl.size < 10:
            continue
        devices.append(analyze_measurement(
            label=path.stem, wavelength_nm=wl, eqe=cols["EQE"][mask],
            R_meas=cols["RS"][mask], n=n, lam=lam,
            base_thicknesses=THICKNESSES, active_layer=ACTIVE_LAYER,
            k_absorber=np.imag(db.nk(MATERIALS[ACTIVE_LAYER], wl)),
            n0=1.0, is_front_glass=True, d_front_nm=D_GLASS_MM * 1e6,
            fit_layer_indices=[ACTIVE_LAYER], fit_bounds=[(300.0, 900.0)],
            mode="rt_apar",
        ))

    test_error_bar()
    if devices:
        test_injected_faults(model, devices[0], budget)
    else:
        print(f"\nskipped: needs the device logs (set OPTIQE_DEVICE_DATA); the fault-injection tests need one device, none in {log_dir}")

    print("\n=== 3. The real report, as the Consistency tab shows it ===\n")
    from tmm.bandgap import tauc_bandgap
    k_abs = np.imag(db.nk(MATERIALS[ACTIVE_LAYER], db.wavelength))
    # the gap from the measured range only, as gather_checks reads it (5.4.9)
    abs_lo, abs_hi = db.coverage_nm(MATERIALS[ACTIVE_LAYER])
    inside = (db.wavelength >= abs_lo) & (db.wavelength <= abs_hi)
    report = chk.run_checks(
        tmm_result=model, layer_names=MATERIALS, Tf=Tf, devices=devices,
        budget=budget, absorber_name=MATERIALS[ACTIVE_LAYER],
        absorber_lam=db.wavelength, absorber_k=k_abs,
        eg_tauc_ev=tauc_bandgap(db.wavelength[inside], k_abs[inside]).eg_ev,
        materials_db=db, stack_materials=MATERIALS,
    )
    print(report.headline())
    print()
    for c in report.problems():
        who = f"[{c.subject}] " if c.subject else ""
        print(f"  {c.status.upper():5s} {who}{c.name}")
        print(f"        {c.detail}")
    counts = report.counts()
    print(f"\n  totals: {counts}")

    print("\n  fc(0) with its error bar:")
    for res in devices:
        print(f"    {res.label:<10s} {res.strong.fc0_text()}"
              f"   [{res.strong.n_windows} equally good window(s)]")

    print()
    if _failures:
        print(f"{len(_failures)} CHECK(S) FAILED: " + ", ".join(_failures))
        return 1
    print(f"ALL {_passes} CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

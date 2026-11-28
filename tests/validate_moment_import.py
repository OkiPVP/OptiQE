"""
Validation of the generation-depth moment and of the flexible spectrum import.

Two features, one script, because both are about the same thing: what the fit is
actually given.

**<x>, the first moment of the generation profile.** The strong-absorption fit
extrapolates IQE to zero on an axis of length. Which length is not arbitrary:
expanding fC about the front face gives IQE = fC(0) + fC'(0)*<x> to first order,
so <x> is the variable the expansion is linear in, and alpha^-1 is what <x>
reduces to for a semi-infinite slab with no interference. The checks below pin
that relationship down rather than assuming it, including the case where it
breaks.

**Reading a spectrum out of a file.** The general reader has to agree exactly
with the dedicated .log reader it replaces for the files it replaces it on, or
every number the tool has produced changes for no stated reason. That is the
first thing checked, and it is checked against the real device logs.

Usage:
    python tests/validate_moment_import.py [log_directory]
"""

import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np

from tmm.collection import (analyze_measurement, as_fraction)
from tmm.fitting import ExperimentalData, FitConfig, objective
from tmm.io_utils import (extract_spectrum, import_iqe_log_columns,
                          read_spectrum_file, to_nm)
from tmm.materials import MaterialDatabase
from tmm.moment import diffuse_generation, generation_moment

DATA_DIR = ROOT / "data"
# The measured devices are not distributed with the code. Point OPTIQE_DEVICE_DATA
# at the folder that holds kurt_fc/ and kurt_IQE/; without it the checks that
# need a measurement are skipped and say so.
DEVICE_DATA = Path(os.environ.get("OPTIQE_DEVICE_DATA", "")) if os.environ.get("OPTIQE_DEVICE_DATA") else None
DEFAULT_LOG_DIR = (DEVICE_DATA / "kurt_fc" / "iqe" / "new" if DEVICE_DATA
                   else Path(__file__).resolve().parent / "no_device_data")
MATERIALS = ["GlassSL10ppm", "ITOM", "Meo2PACZ", "FAPI_K", "PCBM (Gevaerts 2011)", "BCP (Liu 2005)", "AgC", "Air"]
THICKNESSES = np.array([0, 130, 3, 600, 20, 5, 80, 0], dtype=float)
ACTIVE_LAYER = 3

_passes = 0
_failures = []


def check(label, ok, detail=""):
    global _passes
    if ok:
        _passes += 1
        print(f"  PASS  {label:<58s} {detail}")
    else:
        _failures.append(label)
        print(f"  FAIL  {label:<58s} {detail}")


# ---------------------------------------------------------------------------
# 1. the moment, against the case where the answer is known
# ---------------------------------------------------------------------------


def test_moment_analytic():
    print("\n=== 1. <x> reduces to 1/alpha where it must, and not where it must not ===\n")

    # Semi-infinite Beer-Lambert: <x> = 1/alpha exactly. This is the identity that
    # makes alpha^-1 a legitimate abscissa in the first place, so if it fails the
    # two axes are not comparable and the overlay is meaningless.
    for a_cm in (1e4, 5e4, 1e5):
        a_nm = a_cm / 1e7
        d = 60.0 / a_nm                     # 60 attenuation lengths
        npts = 200000
        x = (np.arange(npts) + 0.5) * (d / npts)
        G = (a_nm * np.exp(-a_nm * x))[None, :]
        m = generation_moment(x, G)[0]
        check(f"semi-infinite slab at alpha = {a_cm:.0e} gives <x> = 1/alpha",
              np.isclose(m * a_nm, 1.0, rtol=1e-6), f"<x>*alpha = {m * a_nm:.8f}")

    # A finite layer truncates the exponential, so the mean depth must fall below
    # 1/alpha and stay bounded by the layer. This is the whole reason the two axes
    # separate in the weakly absorbed tail.
    d = 600.0
    npts = 6000
    x = (np.arange(npts) + 0.5) * (d / npts)
    for a_cm, expect_close in ((2e5, True), (1e3, False)):
        a_nm = a_cm / 1e7
        G = (a_nm * np.exp(-a_nm * x))[None, :]
        m = generation_moment(x, G)[0]
        ratio = m / (1.0 / a_nm)
        if expect_close:
            check("a strongly absorbed wavelength still matches 1/alpha",
                  np.isclose(ratio, 1.0, rtol=1e-3), f"ratio {ratio:.5f}")
        else:
            check("a weakly absorbed wavelength does not, and stays inside the layer",
                  ratio < 0.1 and m < d / 2, f"<x> = {m:.1f} nm, 1/alpha = {1 / a_nm:.0f} nm")

    # Uniform generation: the mean depth of a flat profile is the middle.
    G = np.ones((1, npts))
    check("uniform generation puts <x> at the middle of the layer",
          np.isclose(generation_moment(x, G)[0], d / 2, rtol=1e-6),
          f"{generation_moment(x, G)[0]:.4f} nm vs {d / 2}")

    # No generation at all must not report a depth of zero, which is exactly the
    # value the fit extrapolates to and would be read as a real measurement.
    check("a wavelength with no generation gives NaN, not zero",
          np.isnan(generation_moment(x, np.zeros((1, npts)))[0]))

    # How wrong the answer is on the grid the TMM actually uses. The midpoint rule
    # is second order, so halving the step should quarter the error. This is
    # checked because the error has the same sign everywhere and slightly exceeds
    # 1/alpha, which looks like a physical impossibility until it is measured.
    a_nm = 1.0 / 19.34
    d = 600.0
    errors = []
    for dx in (4.0, 2.0, 1.0, 0.5):
        npts_ = int(d / dx)
        xx = (np.arange(npts_) + 0.5) * dx
        G = (a_nm * np.exp(-a_nm * xx))[None, :]
        errors.append(abs(generation_moment(xx, G)[0] * a_nm - 1.0))
    ratios = [errors[i] / errors[i + 1] for i in range(len(errors) - 1)]
    check("the integration error falls as the square of the step",
          all(3.5 < r < 4.5 for r in ratios),
          "successive ratios " + ", ".join(f"{r:.2f}" for r in ratios))
    check("at the 1 nm grid the error is a few parts in 10000",
          errors[2] < 5e-4, f"{errors[2] * 100:.4f}%")


def test_diffuse():
    print("\n=== 2. The scattered light is placed in depth, not dropped ===\n")
    npts, d = 4000, 600.0
    dx = d / npts
    x = (np.arange(npts) + 0.5) * dx
    alpha = np.array([1e4, 5e4, 2e5])
    absorbed = np.array([0.03, 0.05, 0.02])
    path = np.array([1.35, 1.35, 1.35])

    G = diffuse_generation(x, dx, alpha, absorbed, path)
    check("the diffuse profile integrates to the absorptance it was given",
          np.allclose(dx * G.sum(axis=1), absorbed, rtol=1e-6),
          f"{dx * G.sum(axis=1)} vs {absorbed}")

    # The path factor is the only thing that distinguishes the diffuse channel
    # from the specular one, so it had better shorten the attenuation length.
    straight = diffuse_generation(x, dx, alpha, absorbed, np.ones_like(path))
    check("a longer path puts the scattered light shallower",
          np.all(generation_moment(x, G) < generation_moment(x, straight)),
          f"{np.round(generation_moment(x, G), 1)} vs "
          f"{np.round(generation_moment(x, straight), 1)}")

    check("zero absorbed flux contributes nothing",
          np.allclose(diffuse_generation(x, dx, alpha, np.zeros(3), path), 0.0))


# ---------------------------------------------------------------------------
# 3. the reader
# ---------------------------------------------------------------------------


def test_reader_matches_log(logs):
    print("\n=== 3. The general reader agrees with the dedicated .log reader ===\n")
    for path in logs:
        sf = read_spectrum_file(str(path))
        wl, cols = import_iqe_log_columns(str(path), ["EQE", "RS"])
        try:
            eqe_i = sf.columns.index("EQE")
            rs_i = sf.columns.index("RS")
        except ValueError:
            check(f"{path.stem}: found the named columns", False, f"{sf.columns}")
            continue
        eqe = extract_spectrum(sf, 0, eqe_i)
        rs = extract_spectrum(sf, 0, rs_i)
        ok = (eqe.x.size == wl.size
              and np.allclose(eqe.x, wl)
              and np.allclose(eqe.y, as_fraction(cols["EQE"]))
              and np.allclose(rs.y, as_fraction(cols["RS"])))
        check(f"{path.stem}: same wavelengths, same EQE, same RS", ok,
              f"{eqe.x.size} points")

    # The guess must not pick a raw detector channel over the calibrated column.
    sf = read_spectrum_file(str(logs[0]))
    check("the reflectance guess is RS, not the CH3-Reflectance channel",
          sf.columns[sf.guesses.get("reflectance", -1)] == "RS",
          sf.columns[sf.guesses.get("reflectance", -1)])
    check("the EQE guess is EQE, not IQE or SR",
          sf.columns[sf.guesses.get("eqe", -1)] == "EQE",
          sf.columns[sf.guesses.get("eqe", -1)])


def test_reader_formats():
    print("\n=== 4. Other formats, including the ones designed to trip it ===\n")
    tmp = Path(tempfile.mkdtemp(prefix="optiqe_import_"))

    cases = {
        # header, tab separated, EQE as a percentage
        "tabs.dat": ("# exported 2026\nWavelength (nm)\tEQE (%)\n"
                     "350\t62.4\n400\t78.1\n450\t83.5\n500\t85.0\n"),
        # comma separated with a third column
        "commas.csv": "lambda,EQE,R\n350,0.624,0.12\n400,0.781,0.10\n450,0.835,0.09\n",
        # no header at all, whitespace separated
        "bare.txt": "380 0.55\n420 0.71\n460 0.80\n500 0.83\n",
        # photon energy rather than wavelength
        "energy.dat": "energy\tqe\n1.60\t0.812\n1.80\t0.845\n2.20\t0.860\n3.10\t0.700\n",
        # a preamble containing numbers, which is what broke the first version
        "preamble.dat": ("Sample: A12\nZero offset:\t0.000003\t0.000006\n"
                         "Bias:\t0.5\nwavelength\tEQE\n"
                         "400\t0.70\n450\t0.78\n500\t0.81\n550\t0.83\n"),
    }
    for name, text in cases.items():
        (tmp / name).write_text(text, encoding="utf-8")

    sf = read_spectrum_file(str(tmp / "tabs.dat"))
    spec = extract_spectrum(sf, 0, sf.guesses["eqe"])
    check("a percentage column is detected and divided by 100",
          spec.y_was_percent and np.isclose(spec.y[0], 0.624), f"{spec.y[0]:.4f}")

    sf = read_spectrum_file(str(tmp / "commas.csv"))
    check("a comma-separated file finds all three columns",
          sf.guesses.get("eqe") == 1 and sf.guesses.get("reflectance") == 2,
          str(sf.guesses))
    check("a fraction column is left alone",
          not extract_spectrum(sf, 0, 1).y_was_percent)

    sf = read_spectrum_file(str(tmp / "bare.txt"))
    spec = extract_spectrum(sf, 0, 1)
    check("a headerless two-column file still reads",
          spec.x.size == 4 and np.isclose(spec.x[0], 380) and np.isclose(spec.y[0], 0.55))

    sf = read_spectrum_file(str(tmp / "energy.dat"))
    spec = extract_spectrum(sf, 0, sf.guesses.get("eqe", 1))
    check("an eV abscissa is converted to nm and sorted",
          spec.x_was_energy and np.all(np.diff(spec.x) > 0)
          and np.isclose(spec.x.min(), 1239.841984 / 3.10, rtol=1e-6),
          f"{spec.x.min():.2f} to {spec.x.max():.2f} nm")

    # The preamble case. A "Zero offset:" line carries two numbers, so a reader
    # that starts at the first numeric-looking line eats it as data and never
    # reaches the real header underneath.
    sf = read_spectrum_file(str(tmp / "preamble.dat"))
    check("a numeric preamble is not mistaken for the data block",
          sf.data.shape == (4, 2) and sf.columns == ["wavelength", "EQE"],
          f"{sf.data.shape}, {sf.columns}")

    check("eV to nm round-trips", np.allclose(to_nm(np.array([2.0]), True),
                                              1239.841984 / 2.0))


# ---------------------------------------------------------------------------
# 5. fitting to R, to T, or to both
# ---------------------------------------------------------------------------


def test_fit_weighting():
    print("\n=== 5. R and T carry equal weight when both are fitted ===\n")
    lam = np.linspace(400.0, 800.0, 401)
    n = np.full((lam.size, 3), 1.5 + 0.0j)
    n[:, 1] = 2.4 + 0.05j

    dense = np.linspace(400.0, 800.0, 400)     # 400 points of R
    sparse = np.linspace(400.0, 800.0, 20)     # 20 points of T

    def cost(use_R, use_T, r_offset=0.0, t_offset=0.0):
        cfg = FitConfig(
            fit_layer_indices=[1], bounds=[(50.0, 500.0)], use_R=use_R, use_T=use_T,
            Rexp=ExperimentalData(lam=dense, values=np.full(dense.size, r_offset)),
            Texp=ExperimentalData(lam=sparse, values=np.full(sparse.size, t_offset)),
        )
        return objective(np.array([200.0]), np.array([0.0, 200.0, 0.0]), [1], n, lam, cfg)

    # A single dataset must be the plain sum of squares it always was, or every
    # thickness the tool has already fitted moves.
    single = cost(True, False, r_offset=0.0)
    manual = None
    from tmm.stack import run_tmm
    res = run_tmm(n, np.array([0.0, 200.0, 0.0]), lam, compute_profile=False)
    manual = float(np.sum(np.interp(dense, lam, res.R) ** 2))
    check("an R-only fit is still the unweighted sum of squares",
          np.isclose(single, manual, rtol=1e-12), f"{single:.8f} vs {manual:.8f}")

    # With both on, a residual of the same size in each must contribute equally
    # despite the twentyfold difference in point count.
    both = cost(True, True, r_offset=0.0, t_offset=0.0)
    r_only = cost(True, False)
    t_only = cost(False, True)
    scaled_t = t_only * (dense.size / sparse.size)
    check("the sparse dataset is scaled up to match the dense one",
          np.isclose(both, r_only + scaled_t, rtol=1e-10),
          f"{both:.6f} vs {r_only + scaled_t:.6f}")
    check("neither dataset is ignored when both are requested",
          both > r_only and both > t_only)


# ---------------------------------------------------------------------------
# 6. end to end on the real devices
# ---------------------------------------------------------------------------


def test_devices(logs):
    print("\n=== 6. Both abscissae on the real devices ===\n")
    db = MaterialDatabase(str(DATA_DIR / "nk_optical_constants.xlsx"))
    lo, hi = db.range_nm()
    lam = np.arange(max(325.0, lo), min(850.0, hi) + 1.0, 1.0)
    n_stack = db.stack_nk(MATERIALS, lam)

    print(f"  {'device':7s} {'d (nm)':>8s} {'fC(0) a^-1':>11s} {'fC(0) <x>':>10s} "
          f"{'shift':>8s} {'<x> max':>9s} {'a^-1 max':>10s}")
    for path in logs:
        wl_all, cols = import_iqe_log_columns(str(path), ["EQE", "RS"])
        mask = (wl_all >= lam.min()) & (wl_all <= lam.max())
        wl, eqe, rs = wl_all[mask], cols["EQE"][mask], cols["RS"][mask]
        k = np.imag(db.nk(MATERIALS[ACTIVE_LAYER], wl))
        res = analyze_measurement(
            label=path.stem, wavelength_nm=wl, eqe=eqe, R_meas=rs, n=n_stack, lam=lam,
            base_thicknesses=THICKNESSES, active_layer=ACTIVE_LAYER, k_absorber=k,
            n0=1.0, is_front_glass=True, d_front_nm=1.1e6,
            fit_layer_indices=[ACTIVE_LAYER], fit_bounds=[(300.0, 900.0)], mode="rt_apar")

        check(f"{path.stem}: <x> was computed", res.mean_depth_nm is not None)
        if res.mean_depth_nm is None:
            continue
        depth = res.mean_depth_nm[np.isfinite(res.mean_depth_nm)]
        alpha_inv = 1e7 / res.alpha_cm1

        check(f"{path.stem}: <x> never leaves the absorber",
              depth.max() <= res.thickness_nm + 1e-6,
              f"max {depth.max():.1f} of {res.thickness_nm:.1f} nm")
        # Tolerance, not equality. The profile is integrated on the midpoint grid
        # the TMM builds, 1 nm by default, and the midpoint rule overestimates
        # this moment by O(dx^2): at 1 nm against a 19 nm attenuation length that
        # is 2 parts in 10^4, which is exactly the excess seen here. Asserting a
        # hard inequality would be asserting exact arithmetic.
        check(f"{path.stem}: <x> does not exceed alpha^-1 beyond grid error",
              np.all(res.mean_depth_nm <= alpha_inv * 1.001),
              f"worst ratio {np.nanmax(res.mean_depth_nm / alpha_inv):.5f}")

        # Where absorption is strong the two must agree, or the existing fit was
        # against the wrong variable all along.
        strong = alpha_inv < 0.1 * res.thickness_nm
        if strong.any():
            rel = np.abs(res.mean_depth_nm[strong] - alpha_inv[strong]) / alpha_inv[strong]
            check(f"{path.stem}: the two agree where absorption is strong",
                  np.nanmax(rel) < 0.02, f"worst {np.nanmax(rel) * 100:.2f}%")

        a, b = res.strong, res.strong_moment
        print(f"  {path.stem:7s} {res.thickness_nm:8.1f} {a.fc0:11.4f} {b.fc0:10.4f} "
              f"{b.fc0 - a.fc0:+8.4f} {depth.max():9.1f} {np.nanmax(alpha_inv):10.0f}")

    print("\n  The two abscissae are the same thing where the expansion is valid and")
    print("  part company in the tail, where alpha^-1 describes a slab of infinite")
    print("  thickness and <x> describes this device.")


def test_fit_targets():
    """
    Fit to R, to T, or to both, and recover a thickness that is known.

    The core has carried use_T since the beginning but nothing ever used it, and
    an unused branch is an untested one: the interpolation in it referred to the
    reflectance array until that was corrected. A round trip is the only honest
    check. Synthetic spectra are generated from the model at a known thickness,
    the thickness is then displaced and refitted, and all three targets must find
    their way back.
    """
    print("\n=== 7. Fitting to R, to T, or to both, recovers a known thickness ===\n")
    db = MaterialDatabase(str(DATA_DIR / "nk_optical_constants.xlsx"))
    lo, hi = db.range_nm()
    lam = np.arange(max(400.0, lo), min(800.0, hi) + 2.0, 2.0)

    # a semi-transparent stack, so T actually carries information about the
    # absorber. The opaque devices in the bundle transmit nothing and could not
    # test this at all.
    materials = ["GlassSL10ppm", "ITOM", "Meo2PACZ", "FAPI_K", "PCBM (Gevaerts 2011)", "Air"]
    thicknesses = np.array([0, 130, 3, 420, 20, 0], dtype=float)
    active = 3
    n_stack = db.stack_nk(materials, lam)

    from tmm.stack import run_tmm
    truth = run_tmm(n_stack, thicknesses, lam, n0=1.0, is_front_glass=True,
                    d_front_nm=1.1e6, compute_profile=False)
    k = np.imag(db.nk(materials[active], lam))
    eqe = 0.9 * (1.0 - truth.R - truth.T)      # plausible, and irrelevant to the fit

    def fit_from(start, target, needs_r, needs_t):
        displaced = thicknesses.copy()
        displaced[active] = start
        return analyze_measurement(
            label=f"synthetic-{target}", wavelength_nm=lam, eqe=eqe,
            R_meas=truth.R if needs_r else None, n=n_stack, lam=lam,
            base_thicknesses=displaced, active_layer=active, k_absorber=k,
            n0=1.0, is_front_glass=True, d_front_nm=1.1e6,
            fit_layer_indices=[active], fit_bounds=[(200.0, 700.0)],
            T_meas=truth.T if needs_t else None, mode="rt_apar",
            fit_target=target).thickness_nm

    # From a start 90 nm away. T and R+T get back; R alone does not, and that is
    # not a defect in the fit, it is what reflectance is like. See the landscape
    # check below.
    for target, needs_r, needs_t in (("T", False, True), ("RT", True, True)):
        recovered = fit_from(330.0, target, needs_r, needs_t)
        check(f"fitting to {target} recovers the true thickness from 90 nm away",
              abs(recovered - thicknesses[active]) < 2.0,
              f"{recovered:.2f} nm vs {thicknesses[active]:.0f}")

    # R alone still works when it starts in the right basin, which is the honest
    # statement of what an R fit can do.
    recovered = fit_from(400.0, "R", True, False)
    check("fitting to R recovers the true thickness from within its basin",
          abs(recovered - thicknesses[active]) < 2.0,
          f"{recovered:.2f} nm from a start of 400")

    # Why: the reflectance cost is multi-valued in thickness and the transmittance
    # cost is not. Both have their global minimum at the truth, so this is a
    # property of the landscape and of the local optimizer meeting it, not a bug.
    # It is the argument for offering T and R+T as fit targets at all, and for the
    # cost-landscape scan the tool already has.
    from tmm.stack import run_tmm as _run
    grid = np.arange(200.0, 701.0, 2.0)
    cost_r, cost_t = [], []
    for d in grid:
        th = thicknesses.copy()
        th[active] = d
        m = _run(n_stack, th, lam, n0=1.0, is_front_glass=True,
                 d_front_nm=1.1e6, compute_profile=False)
        cost_r.append(float(np.sum((m.R - truth.R) ** 2)))
        cost_t.append(float(np.sum((m.T - truth.T) ** 2)))
    cost_r, cost_t = np.array(cost_r), np.array(cost_t)

    def minima(c):
        return [grid[i] for i in range(1, len(c) - 1) if c[i] < c[i - 1] and c[i] < c[i + 1]]

    r_minima, t_minima = minima(cost_r), minima(cost_t)
    check("both costs have their global minimum at the true thickness",
          grid[cost_r.argmin()] == thicknesses[active]
          and grid[cost_t.argmin()] == thicknesses[active],
          f"R at {grid[cost_r.argmin()]:.0f}, T at {grid[cost_t.argmin()]:.0f} nm")
    check("the reflectance cost is multi-valued in thickness",
          len(r_minima) > 1, f"{len(r_minima)} local minima at "
                             + ", ".join(f"{d:.0f}" for d in r_minima))
    check("the transmittance cost is not",
          len(t_minima) == 1, f"{len(t_minima)} local minimum at "
                              + ", ".join(f"{d:.0f}" for d in t_minima))

    # Asking for a spectrum that was never supplied must be an error. Silently
    # falling back would run the fit against nothing, return the starting
    # thickness and report a cost of zero, which reads as a perfect fit.
    start = thicknesses.copy()
    start[active] = 330.0
    try:
        analyze_measurement(
            label="no-T", wavelength_nm=lam, eqe=eqe, R_meas=truth.R, n=n_stack,
            lam=lam, base_thicknesses=start, active_layer=active, k_absorber=k,
            n0=1.0, is_front_glass=True, d_front_nm=1.1e6,
            fit_layer_indices=[active], fit_bounds=[(200.0, 700.0)],
            mode="rt_apar", fit_target="RT")
        raised = False
    except ValueError:
        raised = True
    check("asking to fit T without a measured T is refused", raised)

    # A device with no measured reflectance must still produce an IQE, using the
    # modeled R, and must say so rather than behaving as if nothing reflected.
    res = analyze_measurement(
        label="T-only", wavelength_nm=lam, eqe=eqe, R_meas=None, n=n_stack, lam=lam,
        base_thicknesses=start, active_layer=active, k_absorber=k, n0=1.0,
        is_front_glass=True, d_front_nm=1.1e6, fit_layer_indices=[active],
        fit_bounds=[(200.0, 700.0)], T_meas=truth.T, mode="rt_apar", fit_target="T")
    check("a device with no measured R still yields an IQE",
          np.isfinite(res.iqe).sum() > 0.8 * lam.size,
          f"{int(np.isfinite(res.iqe).sum())} of {lam.size} points")
    check("and the substitution is recorded in the notes",
          any("modeled R" in note for note in res.notes),
          "; ".join(res.notes)[:60])


def main():
    log_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_LOG_DIR
    test_moment_analytic()
    test_diffuse()
    test_reader_formats()
    test_fit_weighting()
    test_fit_targets()

    logs = sorted(Path(log_dir).glob("*.log"))
    if logs:
        test_reader_matches_log(logs)
        test_devices(logs)
    else:
        print(f"\nskipped: needs the device logs (set OPTIQE_DEVICE_DATA); no .log files in {log_dir}")

    print()
    if _failures:
        print(f"{len(_failures)} CHECK(S) FAILED: " + ", ".join(_failures))
        return 1
    print(f"ALL {_passes} CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""
Evidence that the transfer-matrix core computes what it claims to.

Everything else in this suite checks the tool against itself: that a fit is
stable, that an error bar behaves, that a window search picks what it says it
picks. None of that would notice if the optics underneath were wrong, and the
optics are what every reported number rests on.

Three independent standards, in order of how little they assume:

  **Closed form.** A bare interface and a single absorbing film have analytic
  answers. If these fail nothing after them means anything.

  **A third-party implementation.** Steven Byrnes' `tmm` package, which is
  widely used, independently written, and follows the Born and Wolf convention.
  Agreement between two implementations that share no code is the strongest
  evidence available short of a measurement.

  **Conservation.** R + T + sum(A) = 1 is not a fit or a convention; it is
  arithmetic that any correct solver satisfies. It was previously asserted only
  for the incoherent back slab and merely printed for the coherent core.

Then a round trip through the whole chain: build an EQE from a collection
function that is known exactly, push it through the analysis, and see whether
fC(0) comes back.

**The name collision.** Byrnes' package is also called `tmm`. It is imported
first, while `src/` is not yet on the path, stashed under `byrnes_tmm` and
evicted from sys.modules before ours is imported. It is a test-only dependency
and is deliberately absent from the frozen build.

Usage:
    python tests/validate_reference.py
"""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# --- load the reference implementation before our own shadows the name -------
try:
    import tmm as _byrnes
    sys.modules["byrnes_tmm"] = _byrnes
    for _name in [n for n in list(sys.modules) if n == "tmm" or n.startswith("tmm.")]:
        del sys.modules[_name]
    HAVE_REFERENCE = True
except ImportError:
    HAVE_REFERENCE = False

sys.path.insert(0, str(ROOT / "src"))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np

from tmm.materials import MaterialDatabase
from tmm.stack import run_tmm

NEW_SI = "Si crystalline (Green 2008)"

if HAVE_REFERENCE:
    import byrnes_tmm

DATA_DIR = ROOT / "data"

_passes = 0
_failures = []


def check(label, ok, detail=""):
    global _passes
    if ok:
        _passes += 1
        print(f"  PASS  {label:<56s} {detail}")
    else:
        _failures.append(label)
        print(f"  FAIL  {label:<56s} {detail}")


def solve(n_layers, thicknesses, lam, profile=True, step_nm=0.5):
    """
    Our solver, arranged so its answer is the bare coherent stack.

    `n0` is set to the front layer's index, which makes the incident-interface
    Fresnel terms unity and the incoherent front wrapper collapse to a pass
    through. What comes back is then exactly what the coherent core computed,
    which is the thing being compared. The front layer is air in every stack
    below, so n0 = 1 does it.
    """
    n = np.array(n_layers, dtype=complex)
    return run_tmm(n, np.asarray(thicknesses, dtype=float), np.asarray(lam, dtype=float),
                   n0=1.0, is_front_glass=False, compute_profile=profile,
                   step_nm=step_nm)


# ---------------------------------------------------------------------------
# 1. closed form
# ---------------------------------------------------------------------------


def test_analytic():
    print("\n=== 1. Against closed-form answers ===\n")
    lam = np.array([500.0, 600.0, 700.0])

    # A single interface between two lossless media. R = ((n1-n2)/(n1+n2))^2 and
    # T = 1 - R, with no thickness anywhere to get wrong.
    for n2 in (1.5, 2.0, 3.5):
        n = np.column_stack([np.full(lam.size, 1.0 + 0j), np.full(lam.size, n2 + 0j)])
        res = solve(n, [0.0, 0.0], lam, profile=False)
        expected = ((1.0 - n2) / (1.0 + n2)) ** 2
        check(f"bare interface to n = {n2}: R = Fresnel",
              np.allclose(res.R, expected, atol=1e-12),
              f"{res.R[0]:.6f} vs {expected:.6f}")
        check(f"bare interface to n = {n2}: R + T = 1",
              np.allclose(res.R + res.T, 1.0, atol=1e-12))

    # A lossless film at exactly a half wave is invisible: it reproduces the
    # reflectance of the bare interface behind it.
    n_film, n_sub, wl = 2.0, 1.5, 600.0
    d_half = wl / (2 * n_film)
    n = np.column_stack([np.full(1, 1.0 + 0j), np.full(1, n_film + 0j),
                         np.full(1, n_sub + 0j)])
    res = solve(n, [0.0, d_half, 0.0], np.array([wl]), profile=False)
    bare = ((1.0 - n_sub) / (1.0 + n_sub)) ** 2
    check("half-wave film is optically absent",
          np.allclose(res.R, bare, atol=1e-10), f"{res.R[0]:.8f} vs {bare:.8f}")

    # A quarter-wave film gives the textbook R = ((n0*ns - nf^2)/(n0*ns + nf^2))^2
    d_quarter = wl / (4 * n_film)
    res = solve(n, [0.0, d_quarter, 0.0], np.array([wl]), profile=False)
    expected = ((1.0 * n_sub - n_film ** 2) / (1.0 * n_sub + n_film ** 2)) ** 2
    check("quarter-wave film matches the textbook formula",
          np.allclose(res.R, expected, atol=1e-10), f"{res.R[0]:.8f} vs {expected:.8f}")

    # Beer-Lambert inside a thick absorbing film.
    #
    # Comparing T against exp(-alpha*d) directly is wrong: a film whose index has
    # an imaginary part reflects at both faces even when the real parts match, so
    # T carries two interface transmittances as well as the attenuation. The ratio
    # of two thicknesses cancels those exactly.
    #
    # What it does not cancel is the multiply-reflected term. That one falls as
    # |r|^2 * exp(-alpha*d), not exp(-2*alpha*d) as it might appear: the round trip
    # picks up exp(2*i*beta) whose modulus is already exp(-alpha*d). At a few
    # thousand nanometers it is 1e-5 and swamps any sensible tolerance. These
    # thicknesses put it at 2e-10, which was checked against the prediction
    # 2*|r|^2*(exp(-alpha*d1) - exp(-alpha*d2)) across four decades of thickness.
    lam1 = np.array([600.0])
    k = 0.05
    alpha = 4 * np.pi * k / 600.0
    n = np.column_stack([np.full(1, 1.0 + 0j), np.full(1, 1.0 + 1j * k),
                         np.full(1, 1.0 + 0j)])
    d1, d2 = 15000.0, 20000.0
    t1 = solve(n, [0.0, d1, 0.0], lam1, profile=False).T[0]
    t2 = solve(n, [0.0, d2, 0.0], lam1, profile=False).T[0]
    check("attenuation inside a film follows Beer-Lambert",
          np.isclose(t1 / t2, np.exp(alpha * (d2 - d1)), rtol=1e-9),
          f"T({d1:.0f})/T({d2:.0f}) = {t1/t2:.6f} vs {np.exp(alpha*(d2-d1)):.6f}")


# ---------------------------------------------------------------------------
# 2. against Byrnes' tmm
# ---------------------------------------------------------------------------


def reference_solve(n_layers, thicknesses, wavelength):
    """R, T and per-layer absorptance from the reference implementation."""
    n_list = [complex(v) for v in n_layers]
    d_list = [np.inf] + [float(t) for t in thicknesses[1:-1]] + [np.inf]
    data = byrnes_tmm.coh_tmm("s", n_list, d_list, 0.0, float(wavelength))
    absorp = byrnes_tmm.absorp_in_each_layer(data)
    return data["R"], data["T"], np.asarray(absorp, dtype=float)


def test_reference():
    print("\n=== 2. Against Byrnes' tmm, an independent implementation ===\n")
    if not HAVE_REFERENCE:
        print("  reference package not installed; skipped")
        return

    db = MaterialDatabase(str(DATA_DIR / "nk_optical_constants.xlsx"))
    lam = np.arange(400.0, 801.0, 5.0)

    # A real device stack, air in front so the comparison is of the coherent core
    # alone, and a real absorber so the per-layer absorptance is worth comparing.
    materials = ["Air", "ITOM", "Meo2PACZ", "FAPI_K", "PCBM (Gevaerts 2011)", "AgC", "Air"]
    thicknesses = np.array([0, 130, 3, 420, 20, 80, 0], dtype=float)
    n_stack = db.stack_nk(materials, lam)

    ours = solve(n_stack, thicknesses, lam, profile=True, step_nm=0.25)

    dR, dT, dA = [], [], []
    for i, wl in enumerate(lam):
        rR, rT, rA = reference_solve(n_stack[i], thicknesses, wl)
        dR.append(abs(ours.R[i] - rR))
        dT.append(abs(ours.T[i] - rT))
        # the reference reports absorption per layer including the two
        # semi-infinite ones, in the same order
        for j in range(1, len(materials) - 1):
            dA.append(abs(ours.layer_absorbance[j][i] - rA[j]))
    dR, dT, dA = np.array(dR), np.array(dT), np.array(dA)

    check("reflectance agrees with the reference", dR.max() < 1e-9,
          f"worst |dR| = {dR.max():.2e} over {lam.size} wavelengths")
    check("transmittance agrees with the reference", dT.max() < 1e-9,
          f"worst |dT| = {dT.max():.2e}")
    # the profile is integrated on a finite grid, so this one is not exact
    check("per-layer absorptance agrees with the reference", dA.max() < 2e-3,
          f"worst |dA| = {dA.max():.2e} at a {0.25} nm profile step")

    # and the profile integration converges as the grid is refined, which is what
    # separates a discretization error from a formulation error
    errs = []
    for step in (2.0, 1.0, 0.5, 0.25):
        r = solve(n_stack, thicknesses, lam, profile=True, step_nm=step)
        worst = 0.0
        for i in range(0, lam.size, 20):
            _, _, rA = reference_solve(n_stack[i], thicknesses, lam[i])
            for j in range(1, len(materials) - 1):
                worst = max(worst, abs(r.layer_absorbance[j][i] - rA[j]))
        errs.append(worst)
    print("     absorptance error vs profile step: "
          + ", ".join(f"{s} nm -> {e:.2e}" for s, e in zip((2.0, 1.0, 0.5, 0.25), errs)))
    check("refining the profile grid converges on the reference",
          errs[-1] < errs[0] / 4, f"{errs[0]:.2e} at 2 nm down to {errs[-1]:.2e} at 0.25 nm")

    # The incoherent front slab, against inc_tmm. This is where the real bug was:
    # the glass was credited only with the light it absorbed on the way in, never
    # with what it absorbed on the way back out after the stack reflected it, so
    # the energy audit came up 1.58% short and the shortfall grew with the stack's
    # own reflectance. The coherent core above was innocent throughout.
    lam_g = np.arange(330.0, 851.0, 10.0)
    materials_g = ["GlassSL10ppm", "ITOM", "Meo2PACZ", "FAPI_K", "PCBM (Gevaerts 2011)", "BCP (Liu 2005)", "AgC", "Air"]
    th_g = np.array([0, 130, 3, 636, 20, 5, 80, 0], dtype=float)
    d_glass = 1.1e6
    n_g = db.stack_nk(materials_g, lam_g)
    ours_g = run_tmm(n_g, th_g, lam_g, n0=1.0, is_front_glass=True,
                     d_front_nm=d_glass, compute_profile=True, step_nm=0.5)

    gR, gT, gA = [], [], []
    for i, wl in enumerate(lam_g):
        n_list = [1.0 + 0j] + [complex(v) for v in n_g[i]]
        d_list = [np.inf, d_glass] + [float(t) for t in th_g[1:-1]] + [np.inf]
        c_list = ["i", "i"] + ["c"] * (len(th_g) - 2) + ["i"]
        out = byrnes_tmm.inc_tmm("s", n_list, d_list, c_list, 0.0, float(wl))
        absorp = byrnes_tmm.inc_absorp_in_each_layer(out)
        gR.append(abs(ours_g.R[i] - out["R"]))
        gT.append(abs(ours_g.T[i] - out["T"]))
        gA.append(abs(ours_g.layer_absorbance[0][i] - absorp[1]))

    check("incoherent glass: reflectance agrees with inc_tmm", max(gR) < 1e-10,
          f"worst |dR| = {max(gR):.2e}")
    check("incoherent glass: transmittance agrees with inc_tmm", max(gT) < 1e-10,
          f"worst |dT| = {max(gT):.2e}")
    check("incoherent glass: its absorptance agrees with inc_tmm", max(gA) < 1e-5,
          f"worst |dA| = {max(gA):.2e}, against 1.2e-2 before the correction")
    err_g = np.abs(ours_g.echeck - 1.0).max()
    check("incoherent glass: energy conserves", err_g < 1e-4,
          f"worst {err_g*100:.4f}%, against 1.5839% before the correction")


# ---------------------------------------------------------------------------
# 3. conservation
# ---------------------------------------------------------------------------


def test_conservation():
    print("\n=== 3. R + T + sum(A) = 1, asserted rather than printed ===\n")
    db = MaterialDatabase(str(DATA_DIR / "nk_optical_constants.xlsx"))
    lam = np.arange(325.0, 851.0, 1.0)

    cases = {
        "device stack, air in front": (
            ["Air", "ITOM", "Meo2PACZ", "FAPI_K", "PCBM (Gevaerts 2011)", "BCP (Liu 2005)", "AgC", "Air"],
            np.array([0, 130, 3, 600, 20, 5, 80, 0], dtype=float)),
        "semi-transparent, no metal": (
            ["Air", "ITOM", "Meo2PACZ", "FAPI_K", "PCBM (Gevaerts 2011)", "Air"],
            np.array([0, 130, 3, 420, 20, 0], dtype=float)),
        "single film": (
            ["Air", "FAPI_K", "Air"],
            np.array([0, 300, 0], dtype=float)),
    }
    for label, (materials, thicknesses) in cases.items():
        n_stack = db.stack_nk(materials, lam)
        for step in (1.0, 0.25):
            res = solve(n_stack, thicknesses, lam, profile=True, step_nm=step)
            err = np.abs(res.echeck - 1.0).max()
            if step == 1.0:
                worst_1nm = err
            else:
                check(f"{label}: conserves energy at a 0.25 nm profile step",
                      err < 1e-3, f"worst {err*100:.4f}%, versus "
                                  f"{worst_1nm*100:.4f}% at 1 nm")


# ---------------------------------------------------------------------------
# 4. round trip through the whole chain
# ---------------------------------------------------------------------------


def test_round_trip():
    print("\n=== 4. A known fC(x) survives the whole chain ===\n")
    from tmm.collection import analyze_measurement
    from tmm.fc_fit import build_profile_context, eqe_from_fc

    db = MaterialDatabase(str(DATA_DIR / "nk_optical_constants.xlsx"))
    lam = np.arange(400.0, 801.0, 2.0)
    materials = ["Air", "ITOM", "Meo2PACZ", "FAPI_K", "PCBM (Gevaerts 2011)", "AgC", "Air"]
    thicknesses = np.array([0, 130, 3, 500, 20, 80, 0], dtype=float)
    active = 3
    n_stack = db.stack_nk(materials, lam)

    truth = solve(n_stack, thicknesses, lam, profile=True, step_nm=1.0)
    ctx = build_profile_context(truth, thicknesses, active, step_nm=1.0)

    # a collection function that is linear in depth, which is exactly the form the
    # strong-absorption expansion assumes, so the intercept it recovers has a
    # value known in advance
    for fc0_true, slope_per_nm in ((0.95, -2.0e-4), (0.85, -5.0e-4), (1.00, -1.0e-4)):
        fc_x = fc0_true + slope_per_nm * (ctx.x_cm * 1e7)
        eqe = eqe_from_fc(fc_x, ctx)

        res = analyze_measurement(
            label="round-trip", wavelength_nm=lam, eqe=eqe, R_meas=truth.R,
            n=n_stack, lam=lam, base_thicknesses=thicknesses, active_layer=active,
            k_absorber=np.imag(db.nk(materials[active], lam)), n0=1.0,
            is_front_glass=False, fit_layer_indices=None, mode="rt_apar",
            T_meas=truth.T)

        got = res.strong.fc0
        got_slope = res.strong.fc_prime
        check(f"fC(0) = {fc0_true} recovered from a synthetic EQE",
              np.isfinite(got) and abs(got - fc0_true) < 0.02,
              f"got {got:.4f}, error {got - fc0_true:+.4f}")
        check(f"  and its slope {slope_per_nm:.1e} nm⁻¹",
              np.isfinite(got_slope) and abs(got_slope - slope_per_nm) < 0.5 * abs(slope_per_nm),
              f"got {got_slope:.3e}")


def test_scattering_split():
    """
    Specular and hemispherical are different quantities, and the tool must not
    mix them.

    The roughness model folds the diffusely reflected light back into the total
    reflectance. That total is what an integrating sphere measures; a detector at
    the mirror angle measures the specular part alone. Until these were separated
    the tool compared its total against whichever the user had, and with specular
    data that is a like-for-unlike comparison no warning covered. It biases sigma,
    because sigma is what controls how much light moves from one to the other.
    """
    print("\n=== 5. Specular and hemispherical reflectance are kept apart ===\n")
    db = MaterialDatabase(str(DATA_DIR / "nk_optical_constants.xlsx"))
    lam = np.arange(325.0, 851.0, 5.0)
    materials = ["GlassSL10ppm", "ITOM", "Meo2PACZ", "FAPI_K", "PCBM (Gevaerts 2011)", "BCP (Liu 2005)", "AgC", "Air"]
    th = np.array([0, 130, 3, 600, 20, 5, 80, 0], dtype=float)
    n_st = db.stack_nk(materials, lam)

    smooth = run_tmm(n_st, th, lam, n0=1.0, is_front_glass=True, d_front_nm=1.1e6,
                     compute_profile=True, step_nm=1.0)
    check("with no roughness the two are the same number",
          np.array_equal(smooth.R, smooth.R_specular)
          and np.array_equal(smooth.T, smooth.T_specular))
    check("and reflectance() returns it either way",
          np.array_equal(smooth.reflectance(True), smooth.reflectance(False)))

    rough = run_tmm(n_st, th, lam, n0=1.0, is_front_glass=True, d_front_nm=1.1e6,
                    sigma=25.0, k_interface=0, Lc=50.0,
                    compute_profile=True, step_nm=1.0)
    sc = rough.scatter
    check("a rough interface produces a diffuse component", sc is not None
          and np.nanmax(sc.R_diffuse) > 1e-4, f"max R_diffuse = {np.nanmax(sc.R_diffuse):.4f}")
    check("the specular part is below the total",
          np.all(rough.R_specular <= rough.R + 1e-12)
          and np.nanmax(rough.R - rough.R_specular) > 1e-4,
          f"they differ by up to {np.nanmax(rough.R - rough.R_specular):.4f}")
    check("total = specular + diffuse, exactly",
          np.allclose(rough.R, rough.R_specular + sc.R_diffuse, atol=1e-12))
    check("energy still conserves with the split in place",
          np.abs(rough.echeck - 1.0).max() < 1e-3,
          f"worst {np.abs(rough.echeck-1).max()*100:.4f}%")

    # scattering is a short-wavelength effect, which is what made it a candidate
    # for a discrepancy confined to the near ultraviolet
    lo = rough.R[lam < 400] - rough.R_specular[lam < 400]
    hi = rough.R[lam > 700] - rough.R_specular[lam > 700]
    check("the diffuse part is far larger in the ultraviolet than in the red",
          np.nanmean(lo) > 5 * np.nanmean(hi),
          f"mean {np.nanmean(lo):.4f} below 400 nm vs {np.nanmean(hi):.4f} above 700 nm")


def main():
    test_analytic()
    test_reference()
    test_conservation()
    test_scattering_split()
    test_round_trip()
    sources_sheet()

    print()
    if _failures:
        print(f"{len(_failures)} CHECK(S) FAILED: " + ", ".join(_failures))
        return 1
    print(f"ALL {_passes} CHECKS PASSED")
    return 0




# ---------------------------------------------------------------------------
# material provenance
# ---------------------------------------------------------------------------

def sources_sheet():
    """
    The Sources sheet: attribution for the optical constants.

    The load path has to survive a workbook without the sheet, because every
    workbook a user assembles themselves will lack it and the optics must not
    care. And a citation must never be produced for a material whose source was
    not verified, since an unverified guess in an export header is how a wrong
    reference reaches somebody's bibliography.
    """
    import numpy as np

    from tmm.materials import MaterialDatabase
    from tmm.sources import citations_for, load, summary

    print("\nmaterial sources")
    xlsx = str(DATA_DIR / "nk_optical_constants.xlsx")
    src = load(xlsx)
    check("the bundled workbook carries a Sources sheet", len(src) > 0,
          f"{len(src)} rows")

    db = MaterialDatabase(xlsx)
    missing = [m for m in db.names if m not in src]
    check("every material has a row", not missing,
          f"missing: {missing[:4]}" if missing else f"{len(db.names)} materials")

    # A band gap printed in a material's name is a claim about that column, and a
    # claim in a name is the kind that goes stale silently: the column gets
    # corrected, the label does not, and every later user reads the old number.
    # So it is recomputed here from the data it describes rather than trusted.
    import re as _re

    from tmm.bandgap import e04_bandgap

    labelled = [m for m in db.names if _re.search(r"\[\d\.\d\d\]", m)]
    check("the absorbers carry a gap in their name", len(labelled) >= 14,
          f"{len(labelled)} of {len(db.names)} materials")
    wrong, unresolved = [], []
    for m in labelled:
        claimed = float(_re.search(r"\[(\d\.\d\d)\]", m).group(1))
        lo, hi = db.coverage_nm(m)
        lam = db.wavelength[(db.wavelength >= lo) & (db.wavelength <= hi)]
        got = e04_bandgap(lam, db.nk(m, lam).imag)
        if not np.isfinite(got.eg_ev):
            unresolved.append(m)
        elif abs(got.eg_ev - claimed) > 0.005:
            wrong.append(f"{m} says {claimed:.2f}, k gives {got.eg_ev:.3f}")
    check("every gap in a name matches the column's own E04", not wrong,
          "; ".join(wrong[:3]) if wrong else f"{len(labelled)} checked to 0.005 eV")
    check("and every labeled material really has an edge in range",
          not unresolved, f"no edge: {unresolved[:3]}")
    check("nothing without an edge in range was given a gap",
          all(np.isfinite(e04_bandgap(
              db.wavelength[(db.wavelength >= db.coverage_nm(m)[0])
                            & (db.wavelength <= db.coverage_nm(m)[1])],
              db.nk(m, db.wavelength[(db.wavelength >= db.coverage_nm(m)[0])
                                     & (db.wavelength <= db.coverage_nm(m)[1])]).imag
          ).eg_ev) for m in labelled))

    # No column may claim less absorption than anyone can measure. A
    # Kramers-Kronig reconstruction does not stop at zero, and this workbook
    # carried k down to 1e-84 before 4.22: a number with no physical referent,
    # sitting in a column a reader is entitled to treat as data.
    from tmm.bandgap import (ABSORPTION_FLOOR_CM1, absorption_coefficient,
                             absorption_floor, floor_k)

    lam_t = np.array([325.0, 800.0, 1690.0])
    k_t = np.array([1e-6, 1e-6, 1e-6])
    floored, hit = floor_k(lam_t, k_t)
    check("floor_k cuts on absorption, not on k",
          hit == 1 and floored[2] == 0.0 and floored[0] == 1e-6,
          "k = 1e-6 is 0.39 cm-1 at 325 nm but 0.07 at 1690 nm")
    check("floor_k leaves an exact zero alone and never invents one",
          floor_k(lam_t, np.zeros(3))[1] == 0)
    check("floor_k does not touch anything measurable",
          floor_k(lam_t, np.full(3, 1e-3))[1] == 0)

    # Inside each column's own coverage, not across the whole grid. Past the
    # end of a column `nk` holds the last value, and alpha = 4*pi*k/lambda falls
    # as lambda grows, so a perfectly good final k can drift under the floor
    # hundreds of nanometers beyond where the data stops. That is a property of
    # the extrapolation, not of anything anyone tabulated, and the floor is a
    # rule about stored measurements.
    offenders = []
    lam_all = np.asarray(db.wavelength, float)
    for m in db.names:
        lo, hi = db.coverage_nm(m)
        inside = (lam_all >= lo) & (lam_all <= hi)
        if not inside.any():
            continue
        lam_m = lam_all[inside]
        kk = np.imag(db.nk(m, lam_m))
        a = absorption_coefficient(kk, lam_m)
        # a substrate is a millimeter thick and has a floor of its own
        rec = src.get(m)
        floor = absorption_floor(rec.category if rec else None)
        n_bad = int(np.sum(np.isfinite(a) & (a > 0) & (a < floor)))
        if n_bad:
            offenders.append(f"{m} ({n_bad})")
    check(f"no column absorbs less than {ABSORPTION_FLOOR_CM1} cm-1 without being zero",
          not offenders, "; ".join(offenders[:3]) if offenders
          else f"{len(db.names)} materials clean")

    verified = [s for s in src.values() if s.verified]
    check("some sources are verified", len(verified) >= 5,
          f"{len(verified)} verified")
    check("every verified source carries a reference",
          all(s.reference for s in verified))
    check("every verified source carries a DOI",
          all(s.doi for s in verified),
          f"{sum(1 for s in verified if not s.doi)} without")

    # the two that were established to floating-point equality
    for name, want in (("ITO (Minenkov 2024)", "Minenkov"),
                       ("Ag (Ciesielski 2017)", "Ciesielski")):
        s = src.get(name)
        ok = s is not None and s.status == "exact" and want.lower() in s.reference.lower()
        check(f"{name} is attributed to {want}, exactly", ok,
              s.status if s else "absent")

    # a row with no evidence at all must never be citable
    unver = [s for s in src.values() if s.status == "unverified"]
    check("unverified rows are never citable",
          all(not s.citable for s in unver),
          f"{len(unver)} unverified")

    # author-declared attributions are citable but must not claim verification
    dec = [s for s in src.values() if s.declared]
    check("author-declared rows are citable", all(s.citable for s in dec),
          f"{len(dec)} declared")
    check("but they do not count as verified",
          all(not s.verified for s in dec))
    check("and each carries a reference and a DOI",
          all(s.reference and s.doi for s in dec))

    # a stated assumption has nothing to cite, and must say so
    asm = [s for s in src.values() if s.assumed]
    check("assumed rows are not citable", all(not s.citable for s in asm),
          f"{len(asm)} assumed")
    # 2026-11-19: an assumed row may name the paper its constant is taken
    # from (Meo2PACZ, Phung 2022); the status still keeps it out of citations.
    check("and a reference on one does not make it citable",
          all(not s.citable for s in asm if s.reference))
    check("an unverified row still records what the name hints at",
          any(s.note for s in unver))

    # a placeholder must say so rather than looking like data
    meo = src.get("Meo2PACZ (Phung 2022)")
    check("the Meo2PACZ placeholder is labeled as one",
          meo is not None and meo.assumed,
          meo.status if meo else "absent")

    # The vendor BCP column that carried a contradicted claim was removed from
    # the workbook in 4.64, along with every other column that could not be
    # attributed. What is left under that name is the measured dataset it was
    # once wrongly assumed to be, which is citable and carries its DOI.
    check("the unattributable vendor BCP column is gone", src.get("BCP") is None)
    bcp = src.get("BCP (Liu 2005)")
    check("and the BCP that remains is the attributed one",
          bcp is not None and bcp.citable and bcp.doi,
          bcp.doi if bcp else "absent")

    sw = [s for s in src.values() if s.software]
    check("simulation-library rows are never citable",
          all(not s.citable for s in sw), f"{len(sw)} from a library")
    # A library row carries a DOI only if somebody checked the library's claim
    # against the source itself. That was never true until 2026-09-17, when the
    # PCBM column was traced against figure S1(b) of the paper SETFOS names, so
    # the rule sharpened rather than loosened: the DOI has to be earned.
    unchecked = [s for s in sw if s.doi and "traced" not in s.matched_against]
    check("a library row carries a DOI only where it was checked against the source",
          not unchecked,
          ", ".join(s.material for s in unchecked) or
          f"{sum(1 for s in sw if s.doi)} of {len(sw)} cite, each verified")
    check("and they do not count as verified, declared or assumed",
          all(not (s.verified or s.declared or s.assumed) for s in sw))

    # 4.31: a library row may now name a source, because several of the SETFOS
    # files say where their numbers came from. That is worth showing, since
    # "NiO (SETFOS)" cannot tell a reader whether nobody looked or whether there
    # is genuinely nothing to find. It is the vendor's word rather than a check
    # against the publication, so every place it is shown has to say so, and the
    # row stays out of every citation list. Both halves are checked here,
    # because a named source that stopped being labeled would be worse than no
    # name at all.
    # 2026-11-19 (Herman's amendments): no row may come from a simulation
    # package library any more. The rows that were verified against their
    # publication became "close"; the rest were replaced from the Palik
    # handbook (IMD 5.04 files) or removed.
    check("no simulation-library row is left", not sw,
          ", ".join(s.material for s in sw) or "none")
    vendor = [s.material for s in src.values()
              if re.search(r"setfos|sopra|fluxim", f"{s.matched_against} {s.note}", re.I)]
    check("no row names a simulation package or vendor database", not vendor,
          ", ".join(vendor[:5]) or "none")
    check("and the summary line has nothing to count for them",
          "simulation package library" not in summary(src), summary(src))

    # citations_for deduplicates and skips the unattributed
    # deliberately written with the OLD names, to exercise alias resolution
    stack = ["GlassSL10ppm", "GlassSL703ppm", "ITOM", "Meo2PACZ", "Air"]
    cites = citations_for(src, stack)
    dois = [c.doi for c in cites]
    check("citations_for deduplicates by DOI", len(dois) == len(set(dois)),
          f"{len(dois)} refs for {len(stack)} materials")
    check("citations_for skips materials with no verified source",
          all(c.material not in ("Meo2PACZ", "Air") for c in cites))

    # markdown from the catalog must not leak into a reference list
    for s in verified:
        if "[" in s.plain_reference() or "**" in s.plain_reference():
            check("catalog markdown is stripped", False, s.material)
            break
    else:
        check("catalog markdown is stripped", True)

    # a workbook with no Sources sheet loads as empty rather than raising
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        plain = Path(td) / "plain.xlsx"
        db.save_xlsx(str(plain))            # writes the data sheet only
        empty = load(str(plain))
        check("a workbook without the sheet loads as empty, not an error",
              empty == {}, f"{len(empty)} rows")

    check("summary reports a fraction", "of" in summary(src),
          summary(src))

    # --- 4.31: the Dasgupta rows carry the paper's own composition ----------
    #
    # "Br 25%" was a label for something the paper states outright, and x there
    # is the halide-site fraction of the film rather than a precursor setting,
    # so the label can be replaced by the formula it stood for. The names get
    # longer; a name that says what the material is earns the room.
    das = [m for m in db.names if "Dasgupta" in m]
    check("every Dasgupta row spells out its composition",
          len(das) == 11 and all("%" not in m for m in das), f"{len(das)} rows")
    check("the bromide series carries the A site the paper measured",
          sum(m.startswith("Cs₀.₁₃FA₀.₈₇Pb") for m in das) == 5)
    check("and the tin series carries its own",
          sum(m.startswith("Cs₀.₁FA₀.₆₁MA₀.₃Sn") for m in das) == 6)
    check("an old Dasgupta name still finds its material",
          db.resolve("FACsPbBrI3 Br 025% [1.66 eV] (A. Dasgupta 2026)") in db.names
          and db.resolve("MAFACsPbSnI₃ Sn 10% [1.39] (Dasgupta 2026)") in db.names)
    # Resolved rather than looked up directly: since 4.67 an alias may point at
    # another alias, because a material renamed twice keeps one line per rename
    # rather than one per pair of spellings. What has to hold is that following
    # the chain from any old name ends at a column the workbook has.
    # --- 5.4.17: the Holman ITO at five carrier densities --------------------
    #
    # ITO (Holman 2013) was the SETFOS file ITO4.nk, one column. The file Herman
    # supplied on 2026-10-08 carries five carrier densities and its lowest, 1.7e19
    # cm-3, is that column to 0.004 in n, so the five replace it and the old name
    # is an alias of the lowest.
    import numpy as _np
    from scipy.interpolate import PchipInterpolator as _Pchip

    holman = [m for m in db.names if m.startswith("ITO [") and m.endswith("(Holman 2013)")]
    check("the Holman ITO is five carrier densities",
          len(holman) == 5 and "ITO (Holman 2013)" not in db.names, f"{len(holman)} columns")
    check("and the old name finds the lowest density",
          db.resolve("ITO (Holman 2013)") == "ITO [1.7e19 cm⁻³] (Holman 2013)"
          and db.resolve("ITO (SETFOS, Holman)") == "ITO [1.7e19 cm⁻³] (Holman 2013)",
          db.resolve("ITO (SETFOS, Holman)"))
    # 2026-11-23: the five are read from the vector paths of Fig. 8 of the PDF (tools/vector_holman2013.py,
    # tools/import_holman2013_vector_2026_11_23.py), 1 nm grid, replacing the pixel trace of 2026-10-08.
    import csv as _csv

    _rows = list(_csv.reader((ROOT / "data" / "digitised" / "holman2013_fig8_vector.csv").open(encoding="utf-8")))
    _file = _np.array([[float(x) if x.strip() else _np.nan for x in r] for r in _rows[1:]])
    _worst = 0.0
    _stops = {}
    for _i, _conc in enumerate(["1.7e19", "4.9e19", "1.0e20", "2.4e20", "6.1e20"]):
        _name = f"ITO [{_conc} cm⁻³] (Holman 2013)"
        _lam, _n, _k = db.raw_columns(_name)
        _good = ~(_np.isnan(_n) | _np.isnan(_k))
        _f_n, _f_k = _file[:, 1 + 2 * _i], _file[:, 2 + 2 * _i]
        _ok = ~(_np.isnan(_f_n) | _np.isnan(_f_k))
        _pn, _pk = _Pchip(_file[_ok, 0], _f_n[_ok]), _Pchip(_file[_ok, 0], _f_k[_ok])
        _m = _good & (_lam >= _file[_ok, 0].min()) & (_lam <= _file[_ok, 0].max())
        _inside = _m & ((_pk(_np.where(_m, _lam, _file[_ok, 0].min())) > 1e-3))
        _worst = max(_worst, float(_np.abs(_pn(_lam[_inside]) - _n[_inside]).max()),
                     float(_np.abs(_pk(_lam[_inside]) - _k[_inside]).max()))
        _stops[_conc] = db.coverage_nm(_name)
    check("each set reproduces the vector reading of Fig. 8 at round-off where k is above 1e-3",
          _worst < 1e-5, f"max difference {_worst:.1e}")
    check("a set stops where both n and k exist (6.1e20: where k leaves the frame)",
          _stops["1.7e19"][1] == 1492.5 and _stops["2.4e20"][1] == 1497.5
          and _stops["6.1e20"][1] == 1410.0 and _stops["4.9e19"][1] == 1497.5,  # last 2.5 nm grid point
          str({k_: v_[1] for k_, v_ in _stops.items()}))
    check("every set is graded",
          all(src[f"ITO [{c_} cm⁻³] (Holman 2013)"].kk.startswith("Consistent")
              for c_ in _stops), "all five Consistent")

    unresolved = [old for old in db.LEGACY_NAMES if db.resolve(old) not in db.names]
    check("every alias, followed to its end, reaches a material that exists",
          not unresolved,
          f"{len(db.LEGACY_NAMES)} aliases, {len(unresolved)} dead: "
          + ", ".join(unresolved[:3]))

    # --- 4.33: four perovskites from refractiveindex.info -------------------
    #
    # Three MAPbI3 from three kinds of sample and three methods, and one CsPbI3.
    # The point of having them together is that they disagree, so each one has to
    # say what it is: a vapor film, a solution film, a single crystal, and a
    # nanocrystal ensemble.
    # MAPbI3 (Ball 2015) was the fourth, removed in 5.4.7 at the user's request:
    # its absorption never fell through the 1e4 /cm the E04 definition needs.
    NEW_RII = ["MAPbI₃ [1.59] (Phillips 2015)",
               "MAPbI₃ [1.62] (Leguy 2015)", "CsPbI₃ quantum-dots [1.87] (Aftenieva 2023)"]
    present = [m for m in NEW_RII if m in db.names]
    check("the three remaining catalog perovskites are in the workbook",
          len(present) == 3, f"{len(present)} of 3")
    check("all three are citable with a DOI",
          all(src[m].citable and src[m].doi for m in present),
          ", ".join(f"{src[m].status}" for m in present))
    check("and all three are shelved as perovskite absorbers",
          all(src[m].category == "Perovskite absorbers" for m in present))
    check("and the columns removed in 5.4.7 stay removed",
          not any(m in db.names for m in ("MAPbI₃ (Ball 2015)", "MAPbI₃ (Wang 2020)",
                                          "FTO (Zahran 2016)")))

    # each carries what kind of sample it is, because that is what separates them
    for name, word in (("MAPbI₃ [1.62] (Leguy 2015)", "SINGLE CRYSTAL"),
                       ("CsPbI₃ quantum-dots [1.87] (Aftenieva 2023)", "NANOCRYSTALS")):
        if name in src:
            check(f"the note says {word.lower()}", word in src[name].note)

    # the resampling error is stated, not assumed
    check("every one records what the regrid cost",
          all("resampling error" in src[m].note for m in present))

    # --- 4.31: the silicon that was passed over in the 4.27 import ----------
    #
    # Si_2.nk sat in the same library as the rest and names its source in its
    # header. Its n is identical to that paper's published tabulation at all 121
    # of its wavelengths, which is as strong as attribution here ever gets.
    green = src.get("Si crystalline (Green 2008)")
    check("the Green silicon is citable", green is not None and green.citable,
          green.status if green else "absent")
    check("with a DOI", green is not None and green.doi.startswith("10.1016/j.solmat"),
          green.doi if green else "")
    k1000 = float(db.nk(NEW_SI, np.array([1000.0])).imag[0])
    check("and its absorption at 1000 nm is silicon's, not six times it",
          4e-4 < k1000 < 6e-4, f"k = {k1000:.2e}")
    # the row it does not replace: same material, a citation that covers only
    # part of the range, and a tail that is wrong where a bottom cell lives
    jell = src.get("Si crystalline (100) (Jellison 1992)")
    check("the Jellison silicon is citable too", jell is not None and jell.citable,
          jell.status if jell else "absent")
    # This used to check that the note *warned* the column ran past its citation,
    # into a range where Green 2008 was the better choice. In 4.58 the 436 rows
    # above 840 nm were removed instead, because they came from a different
    # determination and no warning makes a wrongly attributed number right. The
    # check is now the stronger one: the column stops where the paper stops.
    jell_hi = db.coverage_nm("Si crystalline (100) (Jellison 1992)")[1]
    check("and it stops where its citation stops, rather than warning about it",
          abs(jell_hi - 840.0) < 1.0 and jell is not None and "840" in jell.note,
          f"covers to {jell_hi:.0f} nm")


if __name__ == "__main__":
    raise SystemExit(main())

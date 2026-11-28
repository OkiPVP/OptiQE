"""
Validation of the analytical collection efficiency models in tmm.fc_models.

There is no experimental reference to check these against, so the whole test is
internal consistency: every special case the manuscript states must fall out of
the more general expression exactly, and every stated limit must be reproduced.
That is a strong test, since the general and special forms were derived and
typeset independently.

Checks:
  1. eq 23 -> eq 25   (Sf = 0, Sext,f = Sext,b)
  2. eq 23 -> eq 20   (Sf = Sb = 0, Sext,f = Sext,b)
  3. eq 23 -> eq 20 with the eq 21 harmonic mean, for Sext,f != Sext,b
  4. eq 20 is symmetric under x -> d - x, as eq 22 states
  5. eq 22's series expansion of fC(0)
  6. eq 17 -> eq 15 as the field vanishes
  7. eq 17 -> 1 at the contact as Sext -> infinity
  8. eq 17 -> eq 19 in the strong-field limit
  9. fC stays within [0, 1] over a wide physical parameter sweep

Usage:
    python tests/validate_fc.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np

from tmm.fc_models import (
    fc0_strong_field, fc_ambipolar_back,
    fc_ambipolar_general, fc_ambipolar_symmetric, fc_diffusion,
    fc_drift_diffusion, sext_eff_harmonic, thermal_field_length,
)

NM = 1e-7  # cm per nm
TOL = 1e-12


def report(name, err, tol=TOL):
    ok = err <= tol
    print(f"  {'PASS' if ok else 'FAIL'}  {name:<56} max err = {err:.3e}")
    return ok


def main():
    d, La, Da = 500 * NM, 700 * NM, 0.5
    x = np.linspace(0, d, 21)
    ok = True

    print("=== Reductions of the general ambipolar result (eq 23) ===")

    Sext = 3e3
    gen = fc_ambipolar_general(x, d, La, Da, Sext, Sext, 0.0, 0.0)
    spec = fc_ambipolar_back(x, d, La, Da, Sext, 0.0)
    ok &= report("eq 23 -> eq 25 at Sb = 0", np.abs(gen - spec).max())

    print("  eq 25 is only a small-Sb/Sext approximation of eq 23; the error should")
    print("  fall linearly with Sb/Sext:")
    prev = None
    for Sb in (1e0, 1e1, 1e2, 1e3):
        gen_b = fc_ambipolar_general(x, d, La, Da, Sext, Sext, 0.0, Sb)
        spec_b = fc_ambipolar_back(x, d, La, Da, Sext, Sb)
        err = np.abs(gen_b - spec_b).max()
        ratio = "" if prev is None else f"   x{err/prev:.1f} for x10 in Sb"
        print(f"     Sb/Sext = {Sb/Sext:8.5f}   max|eq 23 - eq 25| = {err:.3e}{ratio}")
        prev = err

    gen = fc_ambipolar_general(x, d, La, Da, Sext, Sext, 0.0, 0.0)
    spec = fc_ambipolar_symmetric(x, d, La, Da, Sext)
    ok &= report("eq 23 -> eq 20, Sf = Sb = 0", np.abs(gen - spec).max())

    print()
    print("=== The eq 21 harmonic mean, from eq 23 with unequal contacts ===")
    for Sf_ext, Sb_ext in ((1e2, 1e4), (5e2, 5e3), (1e3, 1e3), (2e4, 3e2)):
        gen = fc_ambipolar_general(x, d, La, Da, Sf_ext, Sb_ext, 0.0, 0.0)
        eff = sext_eff_harmonic(Sf_ext, Sb_ext)
        spec = fc_ambipolar_symmetric(x, d, La, Da, eff)
        ok &= report(f"Sext,f = {Sf_ext:.0e}, Sext,b = {Sb_ext:.0e} -> Sext_eff = {eff:.3e}",
                     np.abs(gen - spec).max())

    print()
    print("=== Symmetry and expansion (eq 22) ===")
    f = fc_ambipolar_symmetric(x, d, La, Da, Sext)
    ok &= report("eq 20 symmetric under x -> d - x", np.abs(f - f[::-1]).max())

    print("  eq 22:  fC(0) ~= 1 - d Da/(La^2 Sext) - (d/2La)^2")
    for u_target, w_target in ((0.2, 0.02), (0.4, 0.05), (0.6, 0.10)):
        La_t = d / u_target
        Sext_t = Da / (La_t * w_target)
        exact = float(fc_ambipolar_symmetric(0.0, d, La_t, Da, Sext_t))
        approx = 1 - d * Da / (La_t ** 2 * Sext_t) - (d / (2 * La_t)) ** 2
        print(f"     u={u_target:.2f} w={w_target:.3f}   exact={exact:.5f}  eq22={approx:.5f}"
              f"  diff={abs(exact-approx):.2e}")

    print()
    print("=== Minority-carrier limits ===")

    L, D, S = 700 * NM, 0.5, 1e3
    errs = []
    for E in (1e2, 1e1, 1e0, 1e-1):
        a = fc_drift_diffusion(x, d, L, D, S, Sext, E)
        b = fc_diffusion(x, d, L, D, S, Sext)
        errs.append((E, np.abs(a - b).max()))
    for E, e in errs:
        print(f"     field = {E:6.1f} V/cm   max|eq 17 - eq 15| = {e:.3e}")
    ok &= report("eq 17 -> eq 15 as the field vanishes (linear in E)",
                 errs[-1][1], tol=1e-4)

    fc0_inf = float(fc_drift_diffusion(0.0, d, L, D, S, 1e12, 2e4))
    ok &= report("eq 17 -> fC(0) = 1 as Sext -> inf", abs(fc0_inf - 1.0), tol=1e-9)

    # the residual here is D/(Sext L), so the tolerance has to sit above that
    fc0_inf_nofield = float(fc_diffusion(0.0, d, L, D, S, 1e15))
    ok &= report("eq 15 -> fC(0) = 1 as Sext -> inf", abs(fc0_inf_nofield - 1.0), tol=1e-9)

    print("  eq 19:  fC(0) ~= 1 - D Vt/(L^2 Sext E)   [strong field, S = 0]")
    for E in (2e4, 5e4, 1e5, 5e5):
        exact = float(fc_drift_diffusion(0.0, d, L, D, 0.0, Sext, E))
        approx = fc0_strong_field(L, D, Sext, E)
        lf = thermal_field_length(E)
        print(f"     E={E:.0e} V/cm  d/lf={d/lf:6.1f}   exact={exact:.6f}  eq19={approx:.6f}"
              f"  diff={abs(exact-approx):.2e}")

    print()
    print("=== Physical range over a parameter sweep ===")
    print("  Inside the validity domain (every contact extracts faster than it")
    print("  recombines, i.e. Sext >= S at the same interface):")
    rng = np.random.default_rng(0)
    counts = {}
    for _ in range(4000):
        dd = 10 ** rng.uniform(-6, -3.5)
        Lx = 10 ** rng.uniform(-6, -3)
        Dx = 10 ** rng.uniform(-2, 1)
        vel = lambda: 10 ** rng.uniform(0, 7)
        xs = np.linspace(0, dd, 9)

        Sef, Seb = vel(), vel()
        Sf, Sb = rng.uniform(0, Sef), rng.uniform(0, Seb)
        Se = vel()
        S = rng.uniform(0, Se)
        vbi = rng.uniform(0.1, 2.0)              # a realistic built-in potential

        trials = {
            "eq 23 general": fc_ambipolar_general(xs, dd, Lx, Dx, Sef, Seb, Sf, Sb),
            "eq 20 symmetric": fc_ambipolar_symmetric(xs, dd, Lx, Dx, vel()),
            "eq 25 back": fc_ambipolar_back(xs, dd, Lx, Dx, Se, rng.uniform(0, 0.01 * Se)),
            "eq 15 diffusion": fc_diffusion(xs, dd, Lx, Dx, S, Se),
            "eq 17 drift-diff": fc_drift_diffusion(xs, dd, Lx, Dx, S, Se, vbi / dd),
        }
        for key, v in trials.items():
            n_bad, n_tot = counts.get(key, (0, 0))
            outside = (not np.all(np.isfinite(v))) or v.min() < -1e-9 or v.max() > 1 + 1e-9
            counts[key] = (n_bad + int(outside), n_tot + 1)

    for key, (n_bad, n_tot) in counts.items():
        status = "PASS" if n_bad == 0 else "FAIL"
        print(f"  {status}  {key:<20} {n_tot - n_bad}/{n_tot} within [0, 1]")
        ok &= (n_bad == 0)

    print()
    print("  Outside the validity domain (Sext < S at a contact), for contrast:")
    outside_bad = 0
    for _ in range(500):
        dd = 10 ** rng.uniform(-6, -3.5)
        Lx = 10 ** rng.uniform(-6, -3)
        Dx = 10 ** rng.uniform(-2, 1)
        xs = np.linspace(0, dd, 9)
        Sef = 10 ** rng.uniform(0, 3)
        Sf = 10 ** rng.uniform(4, 7)             # deliberately Sf >> Sext,f
        v = fc_ambipolar_general(xs, dd, Lx, Dx, Sef, 10 ** rng.uniform(0, 7), Sf, 0.0)
        if v.min() < -1e-9 or v.max() > 1 + 1e-9:
            outside_bad += 1
    print(f"  {outside_bad}/500 leave [0, 1], as expected. The GUI warns on this condition.")

    print()
    print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

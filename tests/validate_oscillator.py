"""
Validation of tmm.oscillator.

The load-bearing test is the third one. tauc_lorentz_eps1 is a long closed-form
expression transcribed from Jellison and Modine, and a single mistyped sign or
exponent would give a function that still looks smooth and plausible while being
the transform of nothing. So it is checked against a numerical Kramers-Kronig
transform of tauc_lorentz_eps2, which is short enough to trust by inspection.

The numerical transform used here is deliberately not tmm.kramers_kronig. That
module works on a measured window and carries the truncation error of one; here
the integrand is known analytically at every energy, so the grid can be extended
until truncation is negligible and the comparison tests the algebra alone.

Usage:
    python tests/validate_oscillator.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np

from tmm.oscillator import (
    drude_eps,
    ev_from_nm,
    ito_start,
    lorentz_eps,
    nk_from_eps,
    nm_from_ev,
    tauc_lorentz_eps1,
    tauc_lorentz_eps2,
)

PASS, FAIL = 0, 0


def check(name, ok, detail=""):
    global PASS, FAIL
    if ok:
        PASS += 1
        print(f"  PASS  {name}" + (f"   {detail}" if detail else ""))
    else:
        FAIL += 1
        print(f"  FAIL  {name}" + (f"   {detail}" if detail else ""))


def kk_eps1_numeric(E_out, E_grid, eps2_grid):
    """
    eps1(E) - 1 = (2/pi) PV Integral_0^inf  E' eps2(E') / (E'^2 - E^2) dE'

    Principal value by singularity subtraction, the same idea the project's KK
    module uses but on a grid we control:

        PV Int h(E')/(E'^2-E^2) dE'
            = Int [h(E') - h(E)]/(E'^2-E^2) dE'      regular, trapezoidal
            + h(E) * PV Int dE'/(E'^2-E^2)           closed form

    with h(E') = E' eps2(E'). Written for clarity, not speed: it runs once.
    """
    E_out = np.atleast_1d(np.asarray(E_out, dtype=float))
    h = E_grid * eps2_grid
    lo, hi = E_grid[0], E_grid[-1]
    out = np.empty_like(E_out)
    for i, E in enumerate(E_out):
        h_at = np.interp(E, E_grid, h)
        num = h - h_at
        den = E_grid ** 2 - E ** 2
        reg = np.where(np.abs(den) < 1e-14, 0.0, num / np.where(den == 0, 1.0, den))
        # fill the removable singularity with its limit, dh/dE / (2E)
        j = int(np.argmin(np.abs(E_grid - E)))
        if abs(E_grid[j] - E) < 1e-9:
            j0, j1 = max(0, j - 1), min(len(E_grid) - 1, j + 1)
            reg[j] = ((h[j1] - h[j0]) / (E_grid[j1] - E_grid[j0])) / (2.0 * E)
        integral = np.trapezoid(reg, E_grid) if hasattr(np, "trapezoid") \
            else np.trapz(reg, E_grid)
        closed = (1.0 / (2.0 * E)) * np.log(abs((hi - E) * (lo + E)
                                                / ((hi + E) * (lo - E))))
        out[i] = (2.0 / np.pi) * (integral + h_at * closed)
    return out


def lorentz_is_a_kk_pair():
    """The reference case: a Lorentz oscillator's own two parts must transform."""
    print("\nLorentz oscillator, closed form vs numerical transform")
    A, E0, g = 20.0, 4.0, 0.6
    E_grid = np.linspace(1e-3, 200.0, 400_000)
    eps = lorentz_eps(E_grid, A, E0, g)
    E_out = np.linspace(0.8, 6.0, 40)
    got = kk_eps1_numeric(E_out, E_grid, eps.imag)
    want = lorentz_eps(E_out, A, E0, g).real
    err = float(np.max(np.abs(got - want)))
    check("numerical PV reproduces Lorentz eps1", err < 5e-3, f"max err {err:.2e}")
    return err


def tauc_lorentz_closed_form():
    """The one that matters: is the transcribed eps1 the transform of eps2?"""
    print("\nTauc-Lorentz, closed-form eps1 vs numerical transform of eps2")
    E_grid = np.linspace(1e-3, 300.0, 600_000)
    worst = 0.0
    for A, E0, C, Eg in ((80.0, 4.6, 1.2, 3.6),      # the ITO-like starting case
                         (150.0, 3.4, 0.8, 2.9),     # narrower, lower gap
                         (40.0, 6.0, 2.5, 4.5),      # broad, high gap
                         (100.0, 4.0, 0.2, 3.9)):    # very sharp
            eps2 = tauc_lorentz_eps2(E_grid, A, E0, C, Eg)
            E_out = np.linspace(0.7, 5.5, 30)
            got = kk_eps1_numeric(E_out, E_grid, eps2)
            want = tauc_lorentz_eps1(E_out, A, E0, C, Eg)
            # the numerical transform returns eps1 - 1; the closed form has no
            # constant, so compare after removing the offset the convention adds
            err = float(np.max(np.abs((got + 1.0) - (want + 1.0))))
            worst = max(worst, err)
            print(f"    A={A:6.1f} E0={E0:.2f} C={C:.2f} Eg={Eg:.2f}"
                  f"   max |delta eps1| = {err:.3e}")
    check("closed-form eps1 is the KK transform of eps2", worst < 2e-2,
          f"worst {worst:.2e}")


def tauc_lorentz_shape():
    print("\nTauc-Lorentz shape")
    E = np.linspace(0.5, 8.0, 2000)
    e2 = tauc_lorentz_eps2(E, 80.0, 4.6, 1.2, 3.6)
    check("eps2 is exactly zero below the gap",
          bool(np.all(e2[E <= 3.6] == 0.0)))
    check("eps2 is positive above the gap", bool(np.all(e2[E > 3.7] > 0.0)))
    peak = E[int(np.argmax(e2))]
    check("eps2 peaks between the gap and the center", 3.6 < peak < 5.6,
          f"peak at {peak:.2f} eV")
    try:
        tauc_lorentz_eps1(E, 80.0, 2.0, 5.0, 1.0)
        check("overdamped C >= 2*E0 is rejected", False)
    except ValueError:
        check("overdamped C >= 2*E0 is rejected", True)


def drude_limits():
    print("\nDrude term")
    E = np.array([0.5, 1.0, 2.0, 4.0])
    eps = drude_eps(E, 1.8, 0.15)
    check("Drude eps1 is negative", bool(np.all(eps.real < 0)))
    check("Drude eps2 is positive", bool(np.all(eps.imag > 0)))
    # eps2 ~ Ep^2 gamma / E^3 at high E, so halving E multiplies eps2 by ~8
    hi = drude_eps(np.array([4.0, 2.0]), 1.8, 0.15).imag
    ratio = hi[1] / hi[0]
    check("Drude eps2 scales as 1/E^3 (lambda^2 absorption)",
          7.0 < ratio < 9.0, f"ratio {ratio:.2f} over one octave")


def model_and_roundtrip():
    print("\nmodel assembly")
    m = ito_start()
    lam = np.linspace(330.0, 1500.0, 500)
    N = m.nk_nm(lam)
    check("n is positive everywhere", bool(np.all(N.real > 0)))
    check("k is non-negative everywhere", bool(np.all(N.imag >= 0)))
    check("n falls toward the infrared (Drude)",
          N.real[-1] < N.real[int(len(lam) * 0.3)],
          f"n({lam[-1]:.0f}) = {N.real[-1]:.3f}")
    check("k rises toward the infrared (free carriers)",
          N.imag[-1] > N.imag[int(len(lam) * 0.3)],
          f"k({lam[-1]:.0f}) = {N.imag[-1]:.4f}")

    v = m.to_vector()
    m2 = m.with_vector(v)
    check("vector round trip is exact",
          bool(np.allclose(m2.to_vector(), v, rtol=0, atol=0)))
    check("parameter names match the vector length",
          len(m.parameter_names()) == len(v),
          f"{len(m.parameter_names())} names, {len(v)} values")
    lo, hi = m.bounds()
    check("bounds have the right length and bracket the start",
          len(lo) == len(v) and bool(np.all(lo <= v)) and bool(np.all(v <= hi)))

    check("eV and nm conversions round trip",
          bool(np.allclose(nm_from_ev(ev_from_nm(lam)), lam, rtol=1e-12)))
    eps = np.array([4.0 + 0j, 2.25 - 1e-18j])
    N2 = nk_from_eps(eps)
    check("negative round-off in eps2 does not make k negative",
          bool(np.all(N2.imag >= 0)) and abs(N2.real[0] - 2.0) < 1e-12)


def main():
    print("=" * 72)
    print("tmm.oscillator validation")
    print("=" * 72)
    lorentz_is_a_kk_pair()
    tauc_lorentz_closed_form()
    tauc_lorentz_shape()
    drude_limits()
    model_and_roundtrip()
    print("\n" + "=" * 72)
    print(f"{PASS} passed, {FAIL} failed")
    print("=" * 72)
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

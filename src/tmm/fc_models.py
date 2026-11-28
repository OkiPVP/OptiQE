"""
Analytical collection efficiency functions fC(x).

Implements the closed-form expressions for solar cells with imperfectly
extracting junctions (finite extraction velocity Sext), covering both the
minority-carrier and the fully ambipolar cases. Equation numbers refer to the
source manuscript ("fc paper 6"); the mapping is recorded here so the code can
be checked against the paper line by line.

  eq 15  fc_diffusion            minority carrier, diffusion only
  eq 17  fc_drift_diffusion      minority carrier, uniform field
  eq 18  characteristic_length   L* = L / sqrt(1 + (L/lf)^2)
  eq 19  strong-field limit of fC(0), see fc0_strong_field
  eq 20  fc_ambipolar_symmetric  ambipolar, no interface recombination
  eq 21  sext_eff_harmonic       Sext_eff = 2 Sf Sb / (Sf + Sb)
  eq 23  fc_ambipolar_general    ambipolar, four independent interface velocities
  eq 24  the sigma coefficients feeding eq 23
  eq 25  fc_ambipolar_back       ambipolar, back recombination only

NOTE on eq 20. As printed, the second numerator term is cosh(d/La). That is
inconsistent with eq 23, from which eq 20 must follow when Sf = Sb = 0 and
Sext,f = Sext,b, with eq 22's statement that fC(0) = fC(d), and with eq 22's
series expansion. All three are satisfied exactly by cosh(x/La), which is what
this module implements (confirmed with the author). See tests/validate_fc.py,
which reproduces the reduction to machine precision.

UNITS. Everything here is CGS, matching the manuscript: lengths in cm,
diffusion coefficients in cm² s⁻¹, velocities in cm s⁻¹, fields in V cm⁻¹. The GUI
layer converts from the nm used elsewhere in this project.

x is measured from the extracting (illuminated) face of the absorber, so x = 0
is the front contact and x = d the back one. Keep the generation profile
oriented the same way.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

VT_300K = 0.025852        # thermal voltage kT/q at 300 K, V
NM_PER_CM = 1e7

# cosh/sinh overflow near an argument of 710 in float64. Realistic stacks stay
# far below this (d/L* is about Vbi/(2*Vt), i.e. ~20 for a 1 V built-in
# potential), but a fit's multi-start search samples the whole parameter box,
# where d/L reaches 1e5.
#
# Until 5.4.16 the argument was clipped at 300, which keeps cosh finite and breaks
# the ratio: the numerator and denominator are clipped at different points, so for
# d/L above about 300 the result was 1 everywhere inside the film, or 1e130, and
# the least-squares step that followed worked from numbers that meant nothing. Since
# 5.5 every closed form below is written with each cosh and sinh divided by the
# largest exponential in its own denominator, so that every exponential in it has a
# non-positive argument: nothing overflows, no clip is needed, and the value is the
# formula's own to the last digit (tests/validate_fc_stability.py compares it with
# 60-digit arithmetic over the whole parameter box).
_MAX_ARG = 300.0


def _clip(z):
    return np.clip(z, -_MAX_ARG, _MAX_ARG)


def _scaled_cosh_sinh(t):
    """cosh(t) e^-t and sinh(t) e^-t for t >= 0, without overflow or cancellation.

    (1 + e^-2t)/2 and (1 - e^-2t)/2, the second through expm1 so that a thin film,
    where t is tiny, keeps its digits.
    """
    e2 = np.exp(-2.0 * t)
    return 0.5 * (1.0 + e2), -0.5 * np.expm1(-2.0 * t)


def thermal_field_length(field_V_per_cm: float, Vt: float = VT_300K) -> float:
    """lf = 2 Vt / E, the thermal field length. Infinite for a vanishing field."""
    if field_V_per_cm <= 0:
        return np.inf
    return 2.0 * Vt / field_V_per_cm


def characteristic_length(L: float, lf: float) -> float:
    """eq 18: L* = L / sqrt(1 + (L/lf)^2). Reduces to L for lf -> inf."""
    if not np.isfinite(lf) or lf <= 0:
        return L
    return L / np.sqrt(1.0 + (L / lf) ** 2)


def sext_eff_harmonic(Sext_f: float, Sext_b: float) -> float:
    """eq 21: the effective extraction velocity is the harmonic mean of the two."""
    total = Sext_f + Sext_b
    if total <= 0:
        return 0.0
    return 2.0 * Sext_f * Sext_b / total


# ---------------------------------------------------------------------------
# minority carrier
# ---------------------------------------------------------------------------


def fc_diffusion(x, d: float, L: float, D: float, S: float, Sext: float):
    """
    eq 15: minority-carrier collection with diffusion only.

    Collecting contact at x = 0 with extraction velocity Sext; opposite contact
    at x = d with recombination velocity S. Sext -> inf recovers the classical
    perfectly-collecting result.
    """
    x = np.asarray(x, dtype=float)
    t = (d - x) / L
    ch_t, sh_t = _scaled_cosh_sinh(t)
    ch_A, sh_A = _scaled_cosh_sinh(d / L)
    num = ch_t + (L * S / D) * sh_t
    den = (1.0 + S / Sext) * ch_A + (D / (Sext * L) + L * S / D) * sh_A
    return np.exp(-x / L) * num / den           # e^(t - A) = e^(-x/L)


def fc_drift_diffusion(x, d: float, L: float, D: float, S: float, Sext: float,
                       field_V_per_cm: float, Vt: float = VT_300K):
    """
    eq 17 with eq 18: minority-carrier collection under a uniform electric field.

    field_V_per_cm is the field magnitude across the absorber, pointing so that
    it drives collected carriers toward x = 0. For a built-in potential dropped
    uniformly over the absorber, field = Vbi / d. A zero field falls back to
    fc_diffusion.
    """
    if field_V_per_cm <= 0:
        return fc_diffusion(x, d, L, D, S, Sext)

    x = np.asarray(x, dtype=float)
    lf = thermal_field_length(field_V_per_cm, Vt)
    Ls = characteristic_length(L, lf)

    t = (d - x) / Ls
    g = 1.0 / lf + S / D
    ch_t, sh_t = _scaled_cosh_sinh(t)
    ch_A, sh_A = _scaled_cosh_sinh(d / Ls)

    num = ch_t + Ls * g * sh_t
    den = ch_A + (Ls / (Sext + S)) * (g * Sext - S / lf + D / L ** 2) * sh_A
    # e^(x/lf) e^(t - A) = e^(-x (1/Ls - 1/lf)), and 1/Ls - 1/lf is written as the
    # difference of two nearly equal large numbers' stable form
    decay = (1.0 / L ** 2) / (1.0 / Ls + 1.0 / lf)
    return (Sext / (Sext + S)) * np.exp(-x * decay) * num / den


def fc0_strong_field(L: float, D: float, Sext: float, field_V_per_cm: float,
                     Vt: float = VT_300K) -> float:
    """
    eq 19: strong-field limit of the collection efficiency at the contact,

        fC(0) ~= 1 - D Vt / (L^2 Sext E)

    Valid for d / lf >> 1. Inverting it gives Sext directly from a measured
    fC(0), with no fitting, which is the route the manuscript proposes for a
    bias series.
    """
    if field_V_per_cm <= 0:
        return np.nan
    return 1.0 - D * Vt / (L ** 2 * Sext * field_V_per_cm)


def sext_from_fc0_strong_field(fc0: float, L: float, D: float,
                               field_V_per_cm: float, Vt: float = VT_300K) -> float:
    """eq 19 solved for Sext. Returns inf for fc0 >= 1 (nothing to extract from)."""
    if fc0 >= 1.0:
        return np.inf
    return D * Vt / (L ** 2 * field_V_per_cm * (1.0 - fc0))


# ---------------------------------------------------------------------------
# pn junction: two minority-carrier regions back to back
# ---------------------------------------------------------------------------
#
# One absorber, three regions. A quasi-neutral region on each side of a
# junction, and the junction itself between them.
#
#     x = 0          w_front      w_front + w_junction        d
#     |  front QNR   |  junction  |        back QNR           |
#     ^ illuminated
#
# The two quasi-neutral regions are each an ordinary minority-carrier diffusion
# problem, and eq 15 already solves that. What makes them a pn cell rather than
# two unrelated cells is where each one collects: in a single-layer cell the
# extracting contact is the illuminated surface, here it is the junction, which
# is the far side for the front region and the near side for the back one.
# Both are eq 15 with its coordinate measured from the junction, so nothing new
# is derived here and the limits of eq 15 apply unchanged to each region.
#
# Every transport parameter is separate for the two regions, and that is
# physics rather than generality for its own sake: the minority carrier is the
# electron on one side and the hole on the other, so they have different
# diffusion lengths and different coefficients, and the two outer contacts are
# different materials. Twelve parameters in total, which is far more than one
# short-circuit spectrum can determine. That is the honest position and the
# reason the widths are declared rather than fitted: they are the ones a user
# actually knows, from the doping and the built-in voltage, and spending fit
# freedom on them would be spending it on the best-known quantities in the
# problem.
#
# Inside the junction the field is high and collection is taken as a constant.
# That is the standard depletion-approximation reading, fC = 1 there in the
# textbook version, and it is left as a fitted number between 0 and 1 because
# recombination in the space-charge region is exactly what a real cell loses
# there and what a measurement of this kind can see.


def fc_pn_junction(x, d: float, w_front: float, w_junction: float,
                   fc_junction: float,
                   L_front: float, D_front: float, S_front: float, Sext_front: float,
                   L_back: float, D_back: float, S_back: float, Sext_back: float):
    """
    Collection efficiency across a pn absorber, illuminated at x = 0.

    Widths are in cm and must satisfy w_front + w_junction <= d; the back
    region takes whatever is left. Outside [0, d] the result is clipped to the
    nearest region rather than extrapolated, because every closed form here
    leaves [0, 1] once it is evaluated past its own boundary.
    """
    x = np.asarray(x, dtype=float)
    w_back = d - w_front - w_junction
    if w_back <= 0:
        raise ValueError(
            f"the front region ({w_front * NM_PER_CM:.0f} nm) and the junction "
            f"({w_junction * NM_PER_CM:.0f} nm) already fill the absorber "
            f"({d * NM_PER_CM:.0f} nm), leaving nothing for the back region")

    out = np.empty_like(x, dtype=float)
    j0, j1 = w_front, w_front + w_junction

    # Front region: collected at the junction, so its own coordinate runs
    # backwards from there, and the recombining contact is the front surface.
    front = x < j0
    if np.any(front):
        out[front] = fc_diffusion(j0 - x[front], w_front, L_front, D_front,
                                  S_front, Sext_front)

    # The junction: one number, by assumption, and the assumption is the model.
    inside = (x >= j0) & (x <= j1)
    out[inside] = fc_junction

    # Back region: collected at the junction, recombining at the back contact.
    back = x > j1
    if np.any(back):
        out[back] = fc_diffusion(x[back] - j1, w_back, L_back, D_back,
                                 S_back, Sext_back)
    return out


# ---------------------------------------------------------------------------
# ambipolar
# ---------------------------------------------------------------------------


def ambipolar_diffusion_coefficient(Dn: float, Dp: float) -> float:
    """Da = 2 Dn Dp / (Dn + Dp), the intrinsic-absorber ambipolar coefficient."""
    total = Dn + Dp
    if total <= 0:
        return 0.0
    return 2.0 * Dn * Dp / total


def fc_ambipolar_symmetric(x, d: float, La: float, Da: float, Sext_eff: float):
    """
    eq 20: ambipolar collection with no interface recombination.

    Symmetric in x -> d - x, as eq 22 requires. Depends on only two dimensionless
    groups, u = d/La and w = Da/(La Sext_eff), so it is intrinsically a
    two-parameter model.
    """
    x = np.asarray(x, dtype=float)
    u = d / La
    w = Da / (La * Sext_eff)
    e_x, e_2dx = np.exp(-x / La), np.exp(-(2.0 * d - x) / La)
    e_dx, e_dpx = np.exp(-(d - x) / La), np.exp(-(d + x) / La)
    num = 0.5 * (e_x + e_2dx) + 0.5 * (e_dx + e_dpx)        # (cosh a + cosh b) e^-u
    ch_u, sh_u = _scaled_cosh_sinh(u)
    den = np.exp(-u) + ch_u + (2.0 * w + u / 2.0) * sh_u
    return num / den


#: The models whose interior obeys fC'' = fC / La^2, whatever the interfaces do.
AMBIPOLAR_MODELS = ("ambipolar_symmetric", "ambipolar_back", "ambipolar_general")


def fc_from_pair(x, La: float, fc0: float, slope_per_cm: float):
    """
    fC(x) = fC(0) cosh(x/La) + fC'(0) La sinh(x/La).

    The general ambipolar solution written through its two boundary values at the
    front face: the interface velocities of eq 20, 23 and 25 only decide what
    fC(0) and fC'(0) are, and once they are measured, La is all that is left.
    Written with exponentials and the argument held under 700, which is where
    float64 stops, so a fit that tries a very short La gets a huge finite fC
    (a bad fit) instead of an overflow.
    """
    a = np.clip(np.asarray(x, dtype=float) / La, -700.0, 700.0)
    p, m = 0.5 * (fc0 + slope_per_cm * La), 0.5 * (fc0 - slope_per_cm * La)
    return p * np.exp(a) + m * np.exp(-a)


def _phi(z):
    """Phi(z) = (e^z - 1)/z, the mean of e^(z x/d) over the layer; Phi(0) = 1."""
    z = np.asarray(z, dtype=float)
    small = np.abs(z) < 1e-8
    return np.where(small, 1.0 + 0.5 * z, np.expm1(z) / np.where(small, 1.0, z))


def drift_ab(d: float, L: float, field_V_per_cm: float = 0.0, Vt: float = VT_300K):
    """
    The two reduced rates of fC'' - (E/Vt) fC' - fC/L^2 = 0 on a layer d thick:

        a = d/l_g,  b = d/l_d,   a b = d^2/L^2,   a - b = E d / Vt.

    fC is A e^(a x/d) + B e^(-b x/d). With no field a = b = d/L, which is also
    the ambipolar case with La in place of L. A positive field is one that
    drives the minority carrier to the collecting contact at x = 0, the sign
    fc_drift_diffusion uses.
    """
    V = float(field_V_per_cm) * d / Vt
    root = np.sqrt(V * V + 4.0 * d * d / (L * L))
    return 0.5 * (root + V), 0.5 * (root - V)


def fc_origin(x, d: float, a: float, b: float, fc0: float, fc_prime: float):
    """
    Canonical form through the front value and the front slope:

        fC(x) = [(d fC'(0) + b fC(0)) e^(a x/d) + (a fC(0) - d fC'(0)) e^(-b x/d)] / (a + b)

    For a = b = d/L this is fC(0) cosh(x/L) + fC'(0) L sinh(x/L). Nothing about
    the back contact is used. `fc_prime` is per cm.

    The manuscript (draft 3.1, section 3.3.3, second form) prints the first
    term of the field-free case as cosh((d - x)/La). That cannot be what is
    meant: at x = 0 it gives fC(0) cosh(d/La), not fC(0). The form here returns
    both front values (tests/validate_amendments_2026_11_12.py checks it
    against eq 15, 17, 20, 23 and 25).
    """
    x = np.asarray(x, dtype=float)
    A = (d * fc_prime + b * fc0) / (a + b)
    B = (a * fc0 - d * fc_prime) / (a + b)
    return (A * np.exp(np.clip(a * x / d, -700.0, 700.0))
            + B * np.exp(np.clip(-b * x / d, -700.0, 700.0)))


def fc_origin_mean(x, d: float, a: float, b: float, fc0: float, fc_mean: float):
    """
    Canonical form through the front value and the mean over the layer:

        fC(x) = fC(0) K0(x) + <fC> K1(x)
        K0 = [Phi(a) e^(-b x/d) - Phi(-b) e^(a x/d)] / [Phi(a) - Phi(-b)]
        K1 = [e^(a x/d) - e^(-b x/d)] / [Phi(a) - Phi(-b)]

    K0(0) = 1 with zero mean, K1(0) = 0 with unit mean. The mean is the
    alpha -> 0 limit of the IQE, an integral where the slope is a derivative.
    Every term is divided through by e^a, so a strong field (a of 40 or more)
    does not overflow.
    """
    x = np.asarray(x, dtype=float)
    phi_a = -np.expm1(-a) / a                 # Phi(a) e^-a
    phi_b = float(_phi(-b))                   # Phi(-b)
    den = phi_a - phi_b * np.exp(-a)
    grow = np.exp(np.clip(a * (x / d - 1.0), -700.0, 0.0))        # e^(a x/d) e^-a
    decay = np.exp(-b * x / d)
    k0 = (phi_a * decay - phi_b * grow) / den
    k1 = (grow - decay * np.exp(-a)) / den
    return fc0 * k0 + fc_mean * k1


def mean_from_origin(d: float, a: float, b: float, fc0: float, fc_prime: float) -> float:
    """<fC> = A Phi(a) + B Phi(-b) for the origin form."""
    A = (d * fc_prime + b * fc0) / (a + b)
    B = (a * fc0 - d * fc_prime) / (a + b)
    return float(A * _phi(a) + B * _phi(-b))


def length_from_three(d: float, fc0: float, fc_prime: float, fc_mean: float) -> float:
    """
    The diffusion length that fC(0), fC'(0) and <fC> determine with no fit,
    for the field-free forms (ambipolar, or minority-carrier diffusion):

        <fC> = fC(0) sinh(u)/u + fC'(0) d (cosh(u) - 1)/u^2,   u = d/L.

    Three numbers and one unknown, so the model closes. nan when no length
    reproduces the three (the left side is searched for a sign change over L
    from d/50 to 1000 d).
    """
    from scipy.optimize import brentq

    def g(log_u):
        u = np.exp(log_u)
        return mean_from_origin(d, u, u, fc0, fc_prime) - fc_mean

    lo, hi = np.log(1e-3), np.log(50.0)
    grid = np.linspace(lo, hi, 400)
    vals = np.array([g(t) for t in grid])
    cross = np.where(np.isfinite(vals[:-1]) & np.isfinite(vals[1:])
                     & (np.sign(vals[:-1]) != np.sign(vals[1:])))[0]
    if cross.size == 0:
        return float("nan")
    i = cross[0]
    return float(d / np.exp(brentq(g, grid[i], grid[i + 1])))


def fc_canonical_slope(x, d: float, La: float, fc0: float, fc_prime: float):
    """Ambipolar diffusion from fC(0) and fC'(0)."""
    return fc_origin(x, d, d / La, d / La, fc0, fc_prime)


def fc_canonical_mean(x, d: float, La: float, fc0: float, fc_mean: float):
    """Ambipolar diffusion from fC(0) and <fC>."""
    return fc_origin_mean(x, d, d / La, d / La, fc0, fc_mean)


def fc_canonical_min_slope(x, d: float, L: float, fc0: float, fc_prime: float):
    """Minority-carrier diffusion from fC(0) and fC'(0)."""
    return fc_origin(x, d, d / L, d / L, fc0, fc_prime)


def fc_canonical_min_mean(x, d: float, L: float, fc0: float, fc_mean: float):
    """Minority-carrier diffusion from fC(0) and <fC>."""
    return fc_origin_mean(x, d, d / L, d / L, fc0, fc_mean)


def fc_canonical_dd_slope(x, d: float, L: float, field_V_per_cm: float,
                          fc0: float, fc_prime: float):
    """Minority-carrier drift-diffusion from fC(0) and fC'(0)."""
    a, b = drift_ab(d, L, field_V_per_cm)
    return fc_origin(x, d, a, b, fc0, fc_prime)


def fc_canonical_dd_mean(x, d: float, L: float, field_V_per_cm: float,
                         fc0: float, fc_mean: float):
    """Minority-carrier drift-diffusion from fC(0) and <fC>."""
    a, b = drift_ab(d, L, field_V_per_cm)
    return fc_origin_mean(x, d, a, b, fc0, fc_mean)


def fc_ambipolar_back(x, d: float, La: float, Da: float, Sext: float, Sb: float):
    """
    eq 25: ambipolar collection with recombination at the back interface only
    (Sf = 0, Sext,f = Sext,b = Sext).

    CAUTION: this is not an exact special case of eq 23. Reducing eq 23 under
    those same assumptions gives, per unit Da*Sext^2,

        numerator   (1 + Sb/Sext) cosh((d-x)/La) + 2(La Sb/Da) sinh((d-x)/La)
                    + (1 - Sb/Sext) cosh(x/La)

    whereas eq 25 carries coefficients 1, 2 La Sb/Da, 1. The two agree only to
    first order in Sb/Sext; the discrepancy is about 6e-4 at Sb/Sext = 3e-3 and
    grows to 0.04 at Sb/Sext = 0.3 (tests/validate_fc.py tracks this). Prefer
    fc_ambipolar_general unless Sb is known to be far below Sext.
    """
    x = np.asarray(x, dtype=float)
    u = d / La
    e_x, e_2dx = np.exp(-x / La), np.exp(-(2.0 * d - x) / La)
    e_dx, e_dpx = np.exp(-(d - x) / La), np.exp(-(d + x) / La)
    sh_a = -e_x * np.expm1(-2.0 * (d - x) / La)             # 2 sinh a e^-u
    num = (0.5 * (e_x + e_2dx)
           + (La * Sb / Da) * sh_a
           + 0.5 * (e_dx + e_dpx))
    ch_u, sh_u = _scaled_cosh_sinh(u)
    den = (np.exp(-u)
           + (d * Sb / Da + 1.0 + 2.0 * Sb / Sext) * ch_u
           + (2.0 * Da / (La * Sext) + La * Sb / Da + u / 2.0) * sh_u)
    return num / den


def sigma_coefficients(Sext_f: float, Sext_b: float, Sf: float, Sb: float) -> dict:
    """eq 24: the ten interface combinations appearing in eq 23."""
    s = {}
    s[1] = (Sext_b + Sb) * (Sext_f - Sf)
    s[2] = (Sext_b - Sb) * (Sext_f + Sf)
    s[3] = Sext_b * Sb * (Sext_f - Sf)
    s[4] = Sext_f * Sf * (Sext_b - Sb)
    s[5] = Sext_b * Sext_f * Sb * Sf
    s[6] = Sext_b + Sext_f + Sb + Sf
    s[7] = Sext_b * Sb * (Sext_f + Sf) + Sext_f * Sf * (Sext_b + Sb)
    s[8] = (Sext_b + Sb) * (Sext_f + Sf)
    s[9] = s[8] + 2.0 * Sext_b * Sb + 2.0 * Sext_f * Sf
    s[10] = (Sext_b - Sb) * (Sext_f - Sf)
    return s


def fc_ambipolar_general(x, d: float, La: float, Da: float,
                         Sext_f: float, Sext_b: float, Sf: float, Sb: float):
    """
    eq 23 with eq 24: the general ambipolar result, four independent interface
    velocities and no symmetry assumed.

    Reduces exactly to eq 25 for Sf = 0, Sext_f = Sext_b, and to eq 20 for
    Sf = Sb = 0, Sext_f = Sext_b (verified to machine precision in
    tests/validate_fc.py).
    """
    x = np.asarray(x, dtype=float)
    s = sigma_coefficients(Sext_f, Sext_b, Sf, Sb)
    u = d / La

    # every term below is the cosh or sinh of an argument divided by e^u
    e_x, e_2dx = np.exp(-x / La), np.exp(-(2.0 * d - x) / La)
    e_dx, e_dpx = np.exp(-(d - x) / La), np.exp(-(d + x) / La)
    ch_a = 0.5 * (e_x + e_2dx)
    sh_a = -0.5 * e_x * np.expm1(-2.0 * (d - x) / La)
    ch_b = 0.5 * (e_dx + e_dpx)
    sh_b = -0.5 * e_dx * np.expm1(-2.0 * x / La)
    ch_u, sh_u = _scaled_cosh_sinh(u)

    num = (Da * s[1] * ch_a + 2.0 * La * s[3] * sh_a
           + Da * s[2] * ch_b + 2.0 * La * s[4] * sh_b)
    den = (Da * s[10] * np.exp(-u)
           + (d * s[7] + Da * s[9]) * ch_u
           + (2.0 * d * La / Da * s[5]
              + Da ** 2 / La * s[6]
              + La * s[7]
              + d * Da / (2.0 * La) * s[8]) * sh_u)
    return num / den


# ---------------------------------------------------------------------------
# model registry, so the GUI can build itself from the physics
# ---------------------------------------------------------------------------
#
# Every extraction velocity starts at 1e6 cm/s. It used to be 1e3, which is a
# poorly extracting contact: fC(0) comes out well below 1 before anything has
# been fitted, so the calculator's first curve looks like a badly collecting
# device whatever stack it is pointed at, and a fit starting there has to climb
# three decades through a log-scaled parameter to reach an ordinary contact.
# 1e6 is the thermal-velocity scale and describes a contact that is not the
# limitation, which is the right thing to assume until the data says otherwise:
# it makes the starting curve flat at 1, so any departure from it in the fitted
# result is something the measurement put there.
#
# The recombination velocities S, Sf and Sb keep their own defaults. They are
# the opposite quantity and assuming those large would assume a bad device.


@dataclass
class Param:
    key: str
    symbol: str
    unit: str
    default: float
    lo: float
    hi: float
    log: bool = False          # sample/fit on a log scale
    note: str = ""
    #: Declared by the user and never floated. Used for the pn cell's region
    #: widths: they are geometry the user knows from the doping and the
    #: built-in voltage, they are constrained to sum to the absorber thickness,
    #: and a fit that spent its freedom on them would be spending it on the
    #: best-known quantities in the problem. The GUI offers no fit box for one.
    fixed: bool = False


#: Default brackets (cm, cm2/s) for the transport lengths and diffusion
#: coefficients, by absorber class (2026-10-22, Herman: "the min and max should
#: be reasonable for the active material"). Starting brackets for a fit, wide on
#: purpose and editable, not literature values to quote: a fit that stops on one
#: of them should be widened, not believed. Velocities keep the model's own.
MATERIAL_RANGES = {
    #                     length L, La (cm)   diffusion D, Da (cm2/s)
    "perovskite":        ((1e-6, 1e-2),      (1e-3, 2.0)),
    "crystalline Si":    ((1e-3, 1e-1),      (1.0, 40.0)),     # the models stop L at 1 mm
    "thin-film Si":      ((1e-6, 1e-4),      (1e-4, 1e-1)),     # a-Si:H, uc-Si:H
    "chalcogenide":      ((1e-6, 1e-3),      (1e-2, 5.0)),
    "III-V":             ((1e-5, 1e-2),      (1.0, 200.0)),
    "organic":           ((1e-7, 1e-5),      (1e-6, 1e-2)),
}


def material_class(name: str) -> str | None:
    """The absorber class of a library material name, or None when unknown."""
    s = (name or "").lower()
    if any(t in s for t in ("pbi", "pbbr", "pbcl", "sni", "perovskite", "mapb", "fapb",
                            "cspb", "triple-cation", "(pea)", "pbi₃", "pbbr₃")) or \
            any(t in name for t in ("PbI", "PbBr", "PbCl", "SnI", "Pb(", "Sn(")):
        return "perovskite"
    if "si" in s and any(t in s for t in ("amorph", "a-si", "μc-si", "uc-si", "microcryst")):
        return "thin-film Si"
    if s.startswith("si ") or s.startswith("si crystalline") or "c-si" in s or s.startswith("si["):
        return "crystalline Si"
    if any(t in s for t in ("cdte", "cuin", "cuga", "cigs", "czts", "cu₂znsn", "cu2znsn",
                            "sb₂s", "sb2s", "cdse")):
        return "chalcogenide"
    if any(s.startswith(t) for t in ("gaas", "inp", "ingap", "algaas", "gainp")):
        return "III-V"
    if any(t in s for t in ("pm6", "y6", "p3ht", "pcbm", "itic", "ptb7", "pce10", "d18", "l8-bo",
                            "btp")) or (":" in s and "si:" not in s):
        return "organic"
    return None


def material_bracket(key: str, cls: str | None):
    """(lo, hi) in the parameter's own units for a length or diffusion
    parameter of an absorber of class `cls`, or None to keep the model's."""
    if cls not in MATERIAL_RANGES:
        return None
    length, diffusion = MATERIAL_RANGES[cls]
    if key in ("L", "La", "L_front", "L_back"):
        return length
    if key in ("D", "Da", "D_front", "D_back"):
        return diffusion
    return None


@dataclass
class FCModel:
    key: str
    name: str
    equation: str
    func: object
    params: list
    description: str = ""
    extras: dict = field(default_factory=dict)

    def param(self, key: str) -> Param:
        for p in self.params:
            if p.key == key:
                return p
        raise KeyError(key)

    def evaluate(self, x, values: dict):
        return self.func(x, **{p.key: values[p.key] for p in self.params})


#: The largest surface velocity any of these models is offered.
#:
#: Every S in this file, recombination and extraction alike, is capped at the
#: same number, because the question a user asks is "how fast can a carrier
#: leave this interface" and the answer does not depend on what happens to it
#: afterwards. The bound had been 1e8 for the recombination velocities and 1e9
#: for the extraction ones, which are not physical limits but the ends of a
#: range wide enough that an optimizer could wander into them.
#:
#: A surface cannot take carriers faster than they arrive, and they arrive at
#: the thermal velocity, which for an electron of effective mass 0.2 m_e at
#: room temperature is about 2e7 cm/s. 1e6 is below that on purpose: it is the
#: value above which these expressions stop distinguishing anything, since S
#: enters only through D/(L S) and with D = 0.5 and L = 700 nm that group is
#: already 0.007 at 1e6. Fitting past it returns whatever the optimizer
#: started from.
MAX_VELOCITY = 1e6

_D = Param("D", "D", "cm² s⁻¹", 0.5, 1e-4, 1e2, log=True,
           note="minority-carrier diffusion coefficient")
_DA = Param("Da", "Da", "cm² s⁻¹", 0.5, 1e-4, 1e2, log=True,
            note="ambipolar diffusion coefficient, 2 Dn Dp / (Dn + Dp)")
_D_NM = Param("d", "d", "cm", 500 / NM_PER_CM, 1e-6, 1e-2, log=True,
              note="absorber thickness; taken from the reflectance fit when available")


MODELS = {
    "diffusion": FCModel(
        key="diffusion", name="Minority carrier, diffusion only", equation="eq 15",
        func=fc_diffusion,
        params=[_D_NM,
                Param("L", "L", "cm", 700 / NM_PER_CM, 1e-7, 1e-1, log=True,
                      note="minority-carrier diffusion length"),
                _D,
                Param("S", "S", "cm s⁻¹", 1e3, 0.0, MAX_VELOCITY, log=True,
                      note="recombination velocity at the non-extracting contact"),
                Param("Sext", "Sext", "cm s⁻¹", 1e6, 1e-2, MAX_VELOCITY, log=True,
                      note="extraction velocity at the collecting contact")],
        description="Field-free minority-carrier transport between an extracting "
                    "contact at x=0 and a recombination-active contact at x=d.",
    ),
    "drift_diffusion": FCModel(
        key="drift_diffusion", name="Minority carrier, uniform field", equation="eq 17 + 18",
        func=fc_drift_diffusion,
        params=[_D_NM,
                Param("L", "L", "cm", 700 / NM_PER_CM, 1e-7, 1e-1, log=True,
                      note="minority-carrier diffusion length"),
                _D,
                Param("S", "S", "cm s⁻¹", 1e3, 0.0, MAX_VELOCITY, log=True,
                      note="recombination velocity at the non-extracting contact"),
                Param("Sext", "Sext", "cm s⁻¹", 1e6, 1e-2, MAX_VELOCITY, log=True,
                      note="extraction velocity at the collecting contact"),
                Param("field_V_per_cm", "E", "V cm⁻¹", 2e4, 0.0, 1e7, log=False,
                      note="uniform field across the absorber; Vbi/d if the built-in "
                           "potential drops entirely over the absorber")],
        description="Adds a uniform drift field to the minority-carrier case. Use when "
                    "the field is NOT screened, e.g. a bias series on a cell without "
                    "significant mobile-ion screening.",
    ),
    "ambipolar_symmetric": FCModel(
        key="ambipolar_symmetric", name="Ambipolar, no interface recombination",
        equation="eq 20", func=fc_ambipolar_symmetric,
        params=[_D_NM,
                Param("La", "La", "cm", 700 / NM_PER_CM, 1e-7, 1e-1, log=True,
                      note="ambipolar diffusion length, sqrt(Da tau_a)"),
                _DA,
                Param("Sext_eff", "Sext_eff", "cm s⁻¹", 1e6, 1e-2, MAX_VELOCITY, log=True,
                      note="effective extraction velocity, harmonic mean of front and back")],
        description="Intrinsic absorber, ambipolar diffusion, both interfaces "
                    "recombination-free. Depends on only two dimensionless groups.",
    ),
    "ambipolar_back": FCModel(
        key="ambipolar_back", name="Ambipolar, back recombination", equation="eq 25",
        func=fc_ambipolar_back,
        params=[_D_NM,
                Param("La", "La", "cm", 700 / NM_PER_CM, 1e-7, 1e-1, log=True,
                      note="ambipolar diffusion length"),
                _DA,
                Param("Sext", "Sext", "cm s⁻¹", 1e6, 1e-2, MAX_VELOCITY, log=True,
                      note="extraction velocity, equal at both contacts"),
                Param("Sb", "Sb", "cm s⁻¹", 1e2, 0.0, MAX_VELOCITY, log=True,
                      note="back interface recombination velocity")],
        description="Exact special case of eq 23 with Sf = 0 and Sext,f = Sext,b.",
    ),
    "ambipolar_general": FCModel(
        key="ambipolar_general", name="Ambipolar, general (4 interface velocities)",
        equation="eq 23 + 24", func=fc_ambipolar_general,
        params=[_D_NM,
                Param("La", "La", "cm", 700 / NM_PER_CM, 1e-7, 1e-1, log=True,
                      note="ambipolar diffusion length"),
                _DA,
                Param("Sext_f", "Sext,f", "cm s⁻¹", 1e6, 1e-2, MAX_VELOCITY, log=True,
                      note="front extraction velocity (electrons at x=0)"),
                Param("Sext_b", "Sext,b", "cm s⁻¹", 1e6, 1e-2, MAX_VELOCITY, log=True,
                      note="back extraction velocity (holes at x=d)"),
                Param("Sf", "Sf", "cm s⁻¹", 1e2, 0.0, MAX_VELOCITY, log=True,
                      note="front interface recombination velocity"),
                Param("Sb", "Sb", "cm s⁻¹", 1e2, 0.0, MAX_VELOCITY, log=True,
                      note="back interface recombination velocity")],
        description="The general ambipolar result. Five independent dimensionless "
                    "groups, so a single short-circuit spectrum cannot determine all "
                    "of them: fix the ones you know and float at most two.",
    ),
    "pn_junction": FCModel(
        key="pn_junction", name="pn structure, three active regions",
        equation="eq 15 twice", func=fc_pn_junction,
        params=[_D_NM,
                Param("w_front", "w_front", "cm", 150 / NM_PER_CM,
                      1e-7, 1e-2, log=False, fixed=True,
                      note="width of the illuminated quasi-neutral region; "
                           "declared, not fitted"),
                Param("w_junction", "w_junction", "cm", 100 / NM_PER_CM,
                      1e-8, 1e-2, log=False, fixed=True,
                      note="width of the junction region; declared, not fitted. "
                           "The back region takes what is left of d"),
                Param("fc_junction", "fC,junction", "", 1.0, 0.0, 1.0, log=False,
                      note="collection efficiency inside the junction, taken as "
                           "constant across it. 1 is the textbook depletion "
                           "approximation; below 1 is space-charge recombination"),
                Param("L_front", "L_front", "cm", 400 / NM_PER_CM, 1e-7, 1e-1, log=True,
                      note="minority-carrier diffusion length, illuminated region"),
                Param("D_front", "D_front", "cm² s⁻¹", 0.5, 1e-4, 1e2, log=True,
                      note="minority-carrier diffusion coefficient, illuminated region"),
                Param("S_front", "S_front", "cm s⁻¹", 1e3, 0.0, MAX_VELOCITY, log=True,
                      note="recombination velocity at the illuminated surface"),
                Param("Sext_front", "Sext,front", "cm s⁻¹", 1e6, 1e-2, MAX_VELOCITY, log=True,
                      note="extraction velocity into the junction from the front"),
                Param("L_back", "L_back", "cm", 400 / NM_PER_CM, 1e-7, 1e-1, log=True,
                      note="minority-carrier diffusion length, back region"),
                Param("D_back", "D_back", "cm² s⁻¹", 0.5, 1e-4, 1e2, log=True,
                      note="minority-carrier diffusion coefficient, back region"),
                Param("S_back", "S_back", "cm s⁻¹", 1e3, 0.0, MAX_VELOCITY, log=True,
                      note="recombination velocity at the back contact"),
                Param("Sext_back", "Sext,back", "cm s⁻¹", 1e6, 1e-2, MAX_VELOCITY, log=True,
                      note="extraction velocity into the junction from the back")],
        description="Two minority-carrier regions collecting into a junction "
                    "between them, with collection taken as constant inside the "
                    "junction. The two regions carry separate transport "
                    "parameters because the minority carrier is the electron on "
                    "one side and the hole on the other. Twelve parameters, far "
                    "more than one spectrum determines, so the widths are "
                    "declared and almost everything else has to be pinned.",
    ),
}


#: The canonical forms (2026-11-12, Herman): fC(x) written through what the IQE
#: tab measures at the front, fC(0) with either fC'(0) or the mean <fC>, and
#: the transport lengths. No interface velocity, no diffusion coefficient, and
#: nothing measured at the back: the forms through fC(d) or fC'(d) are left out
#: on purpose, since an opaque cell does not measure them.
#:
#: Ambipolar and minority-carrier diffusion share one function, with La or L.
#: Sources: draft 3.1 section 3.3.3 for the ambipolar case; the drift-diffusion
#: note of 2026-11-12, eq 3.1 (origin) and 4.6 to 4.8 (origin and mean).
#:
#: Kept out of MODELS: everything that walks MODELS (the closed-form fC(0) and
#: fC'(0), the feasibility check, the tests) is about models with interface
#: parameters, and these have none.
_FC0 = Param("fc0", "fC(0)", "", 0.95, 0.0, 1.2, log=False,
             note="collection efficiency at the front of the absorber; the "
                  "intercept of the strong-absorption fit on the IQE tab")
_FCP = Param("fc_prime", "fC'(0)", "cm⁻¹", -4.5e3, -1e5, 1e5, log=False,
             note="slope of the collection efficiency at the front; the slope "
                  "of the strong-absorption fit against ⟨x⟩ on the IQE tab")
_FCM = Param("fc_mean", "⟨fC⟩", "", 0.90, 0.0, 1.2, log=False,
             note="mean collection efficiency over the absorber; from the "
                  "weak-absorption fit on the IQE tab")
_LA = Param("La", "La", "cm", 700 / NM_PER_CM, 1e-7, 1e-1, log=True,
            note="ambipolar diffusion length; the parameter to fit")
_LMIN = Param("L", "L", "cm", 700 / NM_PER_CM, 1e-7, 1e-1, log=True,
              note="minority-carrier diffusion length; the parameter to fit")
_FIELD = Param("field_V_per_cm", "E", "V cm⁻¹", 2e4, 0.0, 1e7, log=False,
               note="uniform field across the absorber, positive toward the "
                    "collecting contact; Vbi/d if the built-in potential drops "
                    "entirely over the absorber")

_ORIGIN_EQ = "fC(x) = fC(0) cosh(x/{L}) + fC'(0) {L} sinh(x/{L})"
_MEAN_EQ = ("fC(x) = fC(0) K0(x) + ⟨fC⟩ K1(x), K0 = sinh((d/2 - x)/{L}) / sinh(d/2{L}), "
            "K1 = (d/{L}) sinh(x/{L}) / (2 sinh²(d/2{L}))")
_DD_NOTE = (" Here a·b = d²/L² and a - b = E·d/Vt. fC(0), fC'(0) and ⟨fC⟩ fix one "
            "combination of L and E, not both: hold the one you know and fit "
            "the other.")

CANONICAL_MODELS = {
    "canonical_slope": FCModel(
        key="canonical_slope", name="Ambipolar diffusion: fC(0) and fC'(0)",
        equation=_ORIGIN_EQ.format(L="La"), func=fc_canonical_slope,
        params=[_D_NM, _LA, _FC0, _FCP],
        description="fC(0) and fC'(0) come from the strong-absorption fit on the "
                    "IQE tab, so La is the one parameter left to fit.",
    ),
    "canonical_mean": FCModel(
        key="canonical_mean", name="Ambipolar diffusion: fC(0) and ⟨fC⟩",
        equation=_MEAN_EQ.format(L="La"), func=fc_canonical_mean,
        params=[_D_NM, _LA, _FC0, _FCM],
        description="fC(0) from the strong-absorption fit and ⟨fC⟩ from the "
                    "weak-absorption fit on the IQE tab. The mean is an integral "
                    "where the slope is a derivative, so use this form when "
                    "fC'(0) is poorly resolved.",
    ),
    "canonical_min_slope": FCModel(
        key="canonical_min_slope", name="Minority-carrier diffusion: fC(0) and fC'(0)",
        equation=_ORIGIN_EQ.format(L="L"), func=fc_canonical_min_slope,
        params=[_D_NM, _LMIN, _FC0, _FCP],
        description="The same function as the ambipolar form, with the minority-"
                    "carrier diffusion length. The front pair also gives the "
                    "extraction velocity over the diffusion coefficient, "
                    "Sext/D = |fC'(0)| / (1 - fC(0)).",
    ),
    "canonical_min_mean": FCModel(
        key="canonical_min_mean", name="Minority-carrier diffusion: fC(0) and ⟨fC⟩",
        equation=_MEAN_EQ.format(L="L"), func=fc_canonical_min_mean,
        params=[_D_NM, _LMIN, _FC0, _FCM],
        description="Minority-carrier diffusion through the front value and the "
                    "mean, with no slope.",
    ),
    "canonical_dd_slope": FCModel(
        key="canonical_dd_slope",
        name="Minority-carrier drift-diffusion: fC(0) and fC'(0)",
        equation="fC(x) = [(d fC'(0) + b fC(0)) exp(a x/d) + (a fC(0) - d fC'(0)) "
                 "exp(-b x/d)] / (a + b)",
        func=fc_canonical_dd_slope,
        params=[_D_NM, _LMIN, _FIELD, _FC0, _FCP],
        description="Uniform field, unscreened." + _DD_NOTE,
    ),
    "canonical_dd_mean": FCModel(
        key="canonical_dd_mean",
        name="Minority-carrier drift-diffusion: fC(0) and ⟨fC⟩",
        equation="fC(x) = fC(0) K0(x) + ⟨fC⟩ K1(x), K0 = [Φ(a) exp(-b x/d) - Φ(-b) "
                 "exp(a x/d)] / [Φ(a) - Φ(-b)], K1 = [exp(a x/d) - exp(-b x/d)] / "
                 "[Φ(a) - Φ(-b)], Φ(z) = (exp(z) - 1)/z",
        func=fc_canonical_dd_mean,
        params=[_D_NM, _LMIN, _FIELD, _FC0, _FCM],
        description="Uniform field, unscreened, through the front value and the "
                    "mean." + _DD_NOTE,
    ),
}

#: How many standard deviations of the IQE tab's error a measured value may
#: move when it is ticked as a fit parameter.
DATA_BRACKET_SIGMAS = 3.0


def get_model(key: str) -> FCModel:
    """A model by key, from the velocity models or the canonical forms."""
    return CANONICAL_MODELS[key] if key in CANONICAL_MODELS else MODELS[key]


#: How the models are grouped in the interface. The user picks a cell first and
#: the models that describe it follow, rather than picking from a flat list of
#: six and working out which apply. The keys are the four structures a user of
#: this tool actually builds; the values are the models in the order they are
#: worth trying, so the first entry of each is a sensible default.
CELL_TYPES = {
    "single_drift": ("Single active layer, drift and diffusion",
                     ("drift_diffusion",)),
    "single_diffusion": ("Single active layer, minority-carrier diffusion only",
                         ("diffusion",)),
    "single_ambipolar": ("Single active layer, ambipolar diffusion",
                         ("ambipolar_symmetric", "ambipolar_back",
                          "ambipolar_general")),
    "pn": ("pn structure, three active regions", ("pn_junction",)),
}


def cell_type_of(model_key: str) -> str:
    """Which cell type a model belongs to. Used to open the tab consistently."""
    for cell, (_label, keys) in CELL_TYPES.items():
        if model_key in keys:
            return cell
    return next(iter(CELL_TYPES))


def model_keys() -> list:
    return list(MODELS.keys())


# ---------------------------------------------------------------------------
# fC(0) and fC'(0) in closed form
# ---------------------------------------------------------------------------
#
# These are what couples the fC(x) models to the strong-absorption analysis in
# tmm.collection, which measures exactly these two numbers:
#
#     IQE ~= fC(0) + fC'(0) <x>
#
# Every model here is fC(x) = N(x)/D with D independent of x, so fC(0) = N(0)/D
# and fC'(0) = N'(0)/D. Two consequences are worth keeping in view.
#
# The ratio fC'(0)/fC(0) = N'(0)/N(0) does not involve D at all. D is where the
# extraction velocities live, so the ratio isolates the transport lengths from
# the contact properties. For eq 20 it collapses to -tanh(d/2La)/La, which
# contains only La.
#
# And fC(x) is invariant under a common rescaling of the diffusion coefficient
# and EVERY velocity, exactly, for all five models (verified to 1e-17 in
# tests/validate_fc_constraint.py). Each enters only through dimensionless
# ratios of the form D/(L S). So D or Da is not an independent parameter of a
# collection spectrum: it is exactly degenerate with the velocities, not merely
# correlated with them, and fitting it alongside them returns whatever the
# optimizer's starting point favored.
#
# Derived with sympy and checked against numerical differentiation of the
# functions above; the test compares the two at a spread of parameter points.


# Each pair below is a ratio, so cosh and sinh are replaced by cosh e^-A and sinh e^-A
# throughout (a common factor of the numerator and the denominator): the same value,
# for any d/L, where the clipped form returned numbers that meant nothing past 300.


def _fc0_slope_diffusion(d, L, D, S, Sext):
    ch, sh = _scaled_cosh_sinh(d / L)
    sigma = L * S / D
    N0 = ch + sigma * sh
    N1 = -(sh + sigma * ch) / L
    den = ((1.0 + S / Sext) * ch
           + (D / (Sext * L) + sigma) * sh)
    return N0 / den, N1 / den


def _fc0_slope_drift_diffusion(d, L, D, S, Sext, field_V_per_cm, Vt=VT_300K):
    if field_V_per_cm <= 0:
        return _fc0_slope_diffusion(d, L, D, S, Sext)
    lf = thermal_field_length(field_V_per_cm, Vt)
    Ls = characteristic_length(L, lf)
    ch, sh = _scaled_cosh_sinh(d / Ls)
    g = 1.0 / lf + S / D
    pre = Sext / (Sext + S)
    den = (ch
           + (Ls / (Sext + S)) * (g * Sext - S / lf + D / L ** 2) * sh)
    N0 = ch + Ls * g * sh
    # d/dx of exp(x/lf) * N(x) at x = 0 is N0/lf - sinh/Ls - g cosh. Written out, with
    # g = 1/lf + S/D and 1/Ls^2 = 1/L^2 + 1/lf^2, the 1/lf terms cancel exactly:
    #     N1 = -(S/D) cosh + Ls (S/(D lf) - 1/L^2) sinh
    # and the three-term form lost digits where the field is strong (6e-6 relative).
    N1 = -(S / D) * ch + Ls * (S / (D * lf) - 1.0 / L ** 2) * sh
    return pre * N0 / den, pre * N1 / den


def _fc0_slope_ambipolar_symmetric(d, La, Da, Sext_eff):
    u = d / La
    ch, sh = _scaled_cosh_sinh(u)
    e = np.exp(-u)
    w = Da / (La * Sext_eff)
    den = e + ch + (2.0 * w + u / 2.0) * sh
    return (e + ch) / den, -sh / (La * den)


def _fc0_slope_ambipolar_back(d, La, Da, Sext, Sb):
    u = d / La
    ch, sh = _scaled_cosh_sinh(u)
    e = np.exp(-u)
    beta = La * Sb / Da
    N0 = ch + 2.0 * beta * sh + e
    N1 = -(sh + 2.0 * beta * ch) / La
    den = (e
           + (d * Sb / Da + 1.0 + 2.0 * Sb / Sext) * ch
           + (2.0 * Da / (La * Sext) + beta + u / 2.0) * sh)
    return N0 / den, N1 / den


def _fc0_slope_ambipolar_general(d, La, Da, Sext_f, Sext_b, Sf, Sb):
    s = sigma_coefficients(Sext_f, Sext_b, Sf, Sb)
    u = d / La
    ch, sh = _scaled_cosh_sinh(u)
    e = np.exp(-u)
    N0 = Da * s[1] * ch + 2.0 * La * s[3] * sh + Da * s[2] * e
    N1 = (-(Da * s[1] / La) * sh - 2.0 * s[3] * ch
          + 2.0 * s[4] * e)
    den = (Da * s[10] * e
           + (d * s[7] + Da * s[9]) * ch
           + (2.0 * d * La / Da * s[5]
              + Da ** 2 / La * s[6]
              + La * s[7]
              + d * Da / (2.0 * La) * s[8]) * sh)
    return N0 / den, N1 / den


_FC0_SLOPE = {
    "diffusion": _fc0_slope_diffusion,
    "drift_diffusion": _fc0_slope_drift_diffusion,
    "ambipolar_symmetric": _fc0_slope_ambipolar_symmetric,
    "ambipolar_back": _fc0_slope_ambipolar_back,
    "ambipolar_general": _fc0_slope_ambipolar_general,
}


def fc0_and_slope(model_key: str, values: dict) -> tuple[float, float]:
    """
    (fC(0), fC'(0)) for a model, in CGS: the slope is per cm.

    The GUI and the strong-absorption analysis work in nm, so divide the slope
    by NM_PER_CM to compare against a measured fC'(0).
    """
    model = MODELS[model_key]
    fn = _FC0_SLOPE[model_key]
    kwargs = {p.key: values[p.key] for p in model.params}
    fc0, slope = fn(**kwargs)
    return float(fc0), float(slope)


def eq20_invert(fc0: float, slope_per_cm: float, d: float) -> dict:
    """
    Solve eq 20 for La and w = Da/(La Sext_eff) from the measured pair.

    eq 20 depends on exactly two dimensionless groups, so two measured numbers
    determine it completely: with d known there is nothing left to fit and the
    model becomes a prediction rather than a fit.

    The inversion is in two steps.

        fC'(0)/fC(0) = -tanh(u/2)/La        with u = d/La

    contains only La, and the right-hand side is strictly monotonic in La, so
    the root is unique. Then fC(0) fixes the denominator, and w follows.

    Feasibility. Both fC(0) and fC'(0) carry the same denominator, so changing
    the extraction velocity slides the pair along a straight ray through the
    origin whose slope depends only on La. Perfect contacts, w = 0, reach the
    far end of that ray; nothing can go past it, because that needs w < 0, a
    negative extraction velocity, a contact that injects rather than collects.
    So w < 0 means the measured pair lies outside everything the model can
    produce, for ANY parameters. The returned 'feasible' flag says so, and
    'fc0_cap' is the largest fC(0) the model can reach at the La implied by the
    slope, which is set by bulk recombination alone.
    """
    from scipy.optimize import brentq

    out = {"La": np.nan, "w": np.nan, "u": np.nan, "fc0_cap": np.nan,
           "feasible": False, "reason": ""}
    if not (np.isfinite(fc0) and np.isfinite(slope_per_cm)) or fc0 <= 0:
        out["reason"] = "fC(0) and fC'(0) must both be finite, with fC(0) > 0"
        return out
    if fc0 > 1.0:
        out["reason"] = (f"fC(0) = {fc0:.4f} exceeds 1, which no transport model "
                         f"can produce. This is an optical problem upstream, not "
                         f"a transport one.")
        return out
    ratio = slope_per_cm / fc0
    if ratio >= 0:
        out["reason"] = ("fC'(0) is not negative, so collection would rise with "
                         "depth away from the extracting contact. No front-"
                         "collecting model can do this.")
        return out

    def g(La):
        return -np.tanh(d / (2.0 * La)) / La - ratio

    try:
        La = brentq(g, 1e-9, 1e2, xtol=1e-14)
    except ValueError:
        out["reason"] = "no La reproduces the measured fC'(0)/fC(0)"
        return out

    u = d / La
    ch, sh = _scaled_cosh_sinh(u)                 # cosh and sinh, each divided by e^u
    e = np.exp(-u)
    den_needed = (e + ch) / fc0
    den_min = e + ch + (u / 2.0) * sh
    w = (den_needed - den_min) / (2.0 * sh)
    out.update(La=float(La), w=float(w), u=float(u),
               fc0_cap=float((e + ch) / den_min))
    if w < 0:
        out["reason"] = (
            f"the pair needs w = {w:.4f}, i.e. a negative extraction velocity. "
            f"At the La the slope implies ({La * NM_PER_CM:.0f} nm), bulk "
            f"recombination alone caps fC(0) at {out['fc0_cap']:.4f} and the "
            f"measurement is {fc0:.4f}.")
    else:
        out["feasible"] = True
    return out


def validity_warnings(model_key: str, values: dict, depth_cm: float | None = None) -> list:
    """
    Conditions under which a model's closed form stops being physically
    meaningful. These are not numerical failures; the expressions still evaluate,
    they just stop describing a solar cell.

    The dominant one, established by sweeping the parameter space: whenever a
    contact recombines faster than it extracts (S > Sext at the same interface),
    the sigma coefficients of eq 23 change sign and fC can leave [0, 1]. Every
    out-of-range draw in a 6000-point random sweep of the general model violated
    exactly that condition, and none that satisfied it did.
    """
    warn = []
    v = values

    # Evaluated past its own d, every one of these closed forms is an
    # extrapolation and says so by leaving [0, 1]: the ambipolar family reaches
    # 1.05 at x = 1.5d and the drift-diffusion form, whose exp(x/lf) has nothing
    # left to cancel it, reaches -5.6e5. It is reachable: the generation profile
    # is computed for the stack's absorber, so freeing d below that thickness
    # asks the model for depths it does not describe.
    d = float(v.get("d", 0.0) or 0.0)
    if depth_cm is not None and d > 0 and depth_cm > d * (1.0 + 1e-9):
        warn.append(f"the profile runs to {depth_cm * NM_PER_CM:.0f} nm and d is "
                    f"{d * NM_PER_CM:.0f} nm, so the model is being evaluated "
                    f"{(depth_cm - d) * NM_PER_CM:.0f} nm past its own absorber, "
                    f"where it is an extrapolation and fC can leave [0, 1]. Set d "
                    f"to the absorber's thickness, or fit the thickness on the "
                    f"IQE tab first.")

    if model_key == "canonical_dd_slope":
        # Found on 2026-11-12 by evaluating it: the origin form carries the
        # growing mode as (d fC'(0) + b fC(0)) e^(a x/d), a small difference
        # times e^a. At 2e4 V/cm over 630 nm a is 49, and a slope right to 16
        # digits still returned fC of 1e4. The form with the mean has no such
        # term and stayed at 1e-6 up to 1e5 V/cm.
        L, E = float(v.get("L", 0.0) or 0.0), float(v.get("field_V_per_cm", 0.0) or 0.0)
        if d > 0 and L > 0:
            a, _b = drift_ab(d, L, E)
            if a > 12.0:
                warn.append(
                    f"E·d/Vt is about {a:.0f}, so this form multiplies any error "
                    f"in fC'(0) by exp({a:.0f}) across the absorber and the curve "
                    f"is not usable. Use the drift-diffusion form with fC(0) and "
                    f"⟨fC⟩, which has no such term, or a field under "
                    f"{12.0 * VT_300K / d:.0f} V cm⁻¹.")

    if model_key == "pn_junction":
        # The one constraint that is geometry rather than physics, and the one
        # a user will hit: the three regions have to add up to the absorber.
        wf = float(v.get("w_front", 0.0) or 0.0)
        wj = float(v.get("w_junction", 0.0) or 0.0)
        back = d - wf - wj
        if d > 0 and back <= 0:
            warn.append(
                f"the front region ({wf * NM_PER_CM:.0f} nm) and the junction "
                f"({wj * NM_PER_CM:.0f} nm) already fill the "
                f"{d * NM_PER_CM:.0f} nm absorber, leaving "
                f"{back * NM_PER_CM:.0f} nm for the back region. The three "
                f"widths must sum to d.")
        elif d > 0 and back < 0.02 * d:
            warn.append(
                f"the back region is only {back * NM_PER_CM:.0f} nm of a "
                f"{d * NM_PER_CM:.0f} nm absorber, so its transport parameters "
                f"barely affect the result and fitting them will not determine "
                f"them.")
        for side in ("front", "back"):
            S, Sext = v.get(f"S_{side}"), v.get(f"Sext_{side}")
            if S is not None and Sext is not None and S > Sext:
                warn.append(
                    f"the {side} contact recombines faster than it extracts "
                    f"(S_{side} > Sext,{side}), which is the condition under "
                    f"which these closed forms leave [0, 1].")

    if model_key == "ambipolar_general":
        if v.get("Sf", 0) > v.get("Sext_f", 0):
            warn.append("Sf > Sext,f: the front contact recombines faster than it extracts. "
                        "fC can leave [0, 1] and the result is not physically meaningful.")
        if v.get("Sb", 0) > v.get("Sext_b", 0):
            warn.append("Sb > Sext,b: the back contact recombines faster than it extracts. "
                        "fC can leave [0, 1] and the result is not physically meaningful.")

    if model_key == "ambipolar_back":
        Sext, Sb = v.get("Sext", 1.0), v.get("Sb", 0.0)
        if Sext > 0 and Sb / Sext > 0.01:
            warn.append(f"Sb/Sext = {Sb/Sext:.3g}: eq 25 is a small-Sb/Sext approximation of "
                        f"eq 23 and is off by roughly this ratio times 0.1. Use the general "
                        f"model instead.")

    if model_key in ("diffusion", "drift_diffusion"):
        if v.get("S", 0) > v.get("Sext", 0):
            warn.append("S > Sext: the opposite contact recombines faster than the collecting "
                        "contact extracts. Check that this is intended.")

    if model_key == "drift_diffusion":
        d, E = v.get("d", 0.0), v.get("field_V_per_cm", 0.0)
        if E > 0 and d > 0:
            vbi = E * d
            if vbi > 5.0:
                warn.append(f"The field corresponds to {vbi:.1f} V across the absorber, which is "
                            f"far above a realistic built-in potential.")
        lf = thermal_field_length(E)
        if np.isfinite(lf) and d > 0 and d / lf < 3:
            warn.append(f"d/lf = {d/lf:.2f}: the field is weak on the scale of the absorber, so "
                        f"eq 19's strong-field shortcut does not apply (eq 17 itself is fine).")

    for key in ("La", "L"):
        if key in v and v.get("d", 0) > 0 and v[key] > 0:
            u = v["d"] / v[key]
            if u > 20:
                warn.append(f"d/{key} = {u:.0f}: the absorber is many diffusion lengths thick, so "
                            f"fC is tiny and nearly insensitive to the interface parameters.")
            break

    return warn

"""
Thick incoherent slab on the exit side of the stack, e.g. a glass substrate in an
n-i-p device illuminated through the film, or any stack after "Reverse stack order".

The front superstrate has always been handled incoherently (see
physics.front_incoherent) for the obvious reason: a 1 mm slab is about 10^4
wavelengths thick, so its fringes are far finer than any measurement resolves and
computing them coherently produces structure that is an artifact. Exactly the same
argument applies to a slab at the back, and this module supplies that treatment.

The bookkeeping is a geometric series over round trips between the coherent film
stack and the slab's outer face. Writing F for the total forward-going flux
entering the slab, summed over all round trips,

    x  = R_b * R_ga * tau^2                  one full round trip
    F  = T_f / (1 - x)
    T_out       = F * tau * (1 - R_ga)                     out the back
    A_slab      = F * (1 - tau) * (1 + R_ga * tau)         both passes
    B           = F * tau^2 * R_ga                         returning to the stack
    R_total     = R_f + T_b * B                            back out the front
    A_coh_extra = (1 - R_b - T_b) * B                      second pass in the film

with tau the single-pass intensity transmittance of the slab, R_ga its outer-face
reflectance, and R_f / T_f / R_b / T_b the coherent stack's reflectance and
transmittance seen from the front and from the slab side. The two directions are
not the same, so the reversed quantities come from a second solve on the reversed
index and thickness arrays rather than from reciprocity shortcuts.

The returning beam is not just a correction to R and T: it is absorbed in the film
too, and ignoring that would break energy conservation and understate the
absorber. A_coh_extra is distributed over the coherent layers using the
back-illuminated field profile, normalized to the flux that actually enters the
stack from behind. That makes this a two-pass incoherent treatment, which is the
standard approach and is what the energy check in tests/validate_back_slab.py
verifies.
"""

from __future__ import annotations

import numpy as np

from .physics import coherent_stack, field_and_absorption_profile


def slab_transmittance(n_slab: np.ndarray, d_nm: float, lam: np.ndarray) -> np.ndarray:
    """Single-pass intensity transmittance of a slab, exp(-alpha d)."""
    alpha = 4 * np.pi * np.imag(n_slab) / lam          # 1/nm
    return np.exp(-np.maximum(alpha, 0.0) * d_nm)


def outer_face_reflectance(n_slab: np.ndarray, n_out: np.ndarray) -> np.ndarray:
    """Power reflectance of the slab's outer face, at normal incidence."""
    r = (n_slab - n_out) / (n_slab + n_out)
    return np.abs(r) ** 2


def reversed_stack_response(n: np.ndarray, thicknesses: np.ndarray, lam: np.ndarray):
    """
    R and T of the coherent stack seen from the exit side.

    Reflectance is direction dependent even when transmittance is not, so this
    solves the reversed problem outright instead of assuming reciprocity.
    Returns (R_b, T_b, S_rev, SPrime_rev, SDouble_rev) with the matrices kept so
    the back-illuminated field profile can reuse them.
    """
    n_rev = n[:, ::-1].copy()
    th_rev = thicknesses[::-1].copy()
    S_r, R_b, Tamp_r, SPrime_r, SDouble_r = coherent_stack(n_rev, th_rev, lam)
    T_b = np.abs(Tamp_r) ** 2 * (np.real(n_rev[:, -1]) / np.real(n_rev[:, 0]))
    return R_b, T_b, S_r, SPrime_r, SDouble_r, n_rev, th_rev


def apply_back_slab(
    R_f: np.ndarray,
    T_f: np.ndarray,
    layer_absorbance: np.ndarray,
    n: np.ndarray,
    thicknesses: np.ndarray,
    lam: np.ndarray,
    slab_index: int,
    d_slab_nm: float,
    n0_out: float = 1.0,
    compute_profile: bool = True,
    step_nm: float = 1.0,
):
    """
    Fold a thick incoherent exit slab into an existing coherent-stack solution.

    R_f, T_f            coherent stack's reflectance and transmittance, with the
                        slab material as the semi-infinite exit medium
    layer_absorbance    (L, nlambda), modified in place: the slab's own row is
                        filled and the second-pass absorption is added to the
                        coherent layers
    slab_index          index of the slab layer, normally L-1

    Returns (R_total, T_out) and leaves layer_absorbance consistent with them.
    """
    # R and T are powers. front_incoherent returns a complex-typed (zero-imaginary)
    # transmittance in its non-glass branch, which would otherwise poison the real
    # per-layer absorptance array on the first += below.
    R_f = np.real(R_f)
    T_f = np.real(T_f)

    nlambda, L = n.shape
    n_slab = n[:, slab_index]
    n_out_arr = np.full(nlambda, n0_out, dtype=complex)

    tau = slab_transmittance(n_slab, d_slab_nm, lam)
    R_ga = outer_face_reflectance(n_slab, n_out_arr)

    R_b, T_b, _, SPrime_r, SDouble_r, n_rev, th_rev = reversed_stack_response(
        n[:, : slab_index + 1], thicknesses[: slab_index + 1], lam)

    x = R_b * R_ga * tau ** 2
    denom = np.clip(1.0 - x, 1e-12, None)

    F = T_f / denom
    T_out = F * tau * (1.0 - R_ga)
    A_slab = F * (1.0 - tau) * (1.0 + R_ga * tau)
    B = F * tau ** 2 * R_ga
    R_total = R_f + T_b * B
    A_coh_extra = np.clip(1.0 - R_b - T_b, 0.0, None) * B

    layer_absorbance[slab_index] += A_slab

    # spread the second pass over the film using the back-illuminated profile
    if compute_profile and slab_index >= 2:
        # unit flux entering the reversed stack; the amplitude prefactor cancels
        # once the profile is renormalized to A_coh_extra below
        unit = np.ones(nlambda, dtype=complex)
        # Only the shape of the absorptance is wanted here, never the arrays
        # behind it, so the assembly of x and G is skipped: same numbers, one
        # fewer copy of an (nlambda, npos) array per solve.
        rev_abs, _ = field_and_absorption_profile(
            n_rev, th_rev, lam, unit, SPrime_r, SDouble_r, step_nm=step_nm,
            want_profile=False)
        shape = rev_abs.sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            weights = np.where(shape > 0, rev_abs / np.where(shape > 0, shape, 1.0), 0.0)
        # weights are indexed on the reversed stack, so flip back
        weights = weights[::-1]
        layer_absorbance[: slab_index + 1] += weights * A_coh_extra[np.newaxis, :]
    else:
        # no profile available: keep energy balanced by charging the second pass
        # to the slab rather than silently losing it
        layer_absorbance[slab_index] += A_coh_extra

    return R_total, T_out

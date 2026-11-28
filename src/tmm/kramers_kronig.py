"""
Kramers-Kronig transform between the optical constants n and k.

    n(w) - 1 = (2/pi) PV Integral_0^inf  w' k(w') / (w'^2 - w^2) dw'
    k(w)     = -(2w/pi) PV Integral_0^inf  (n(w') - 1) / (w'^2 - w^2) dw'

The principal value is evaluated by singularity subtraction:

    PV Int h(w')/(w'^2-w^2) dw'
        = Int [h(w') - h(w)]/(w'^2-w^2) dw'          (regular, trapezoidal)
        + h(w) * PV Int dw'/(w'^2-w^2)               (closed form, logarithmic)

with the removable singularity at w' = w filled by its limit h'(w)/(2w), and the
closed-form term evaluated over the measured range only.

That last point is the whole caveat of this module. The exact relations integrate
from zero to infinity; a measurement covers a finite window, so the result carries
a truncation error that grows near the window edges. The k -> n direction is far
better behaved than n -> k, because the w' k(w') weighting suppresses the missing
far-IR contribution while the (n-1) integrand does not. Validated against a
Lorentz oscillator with closed-form n and k (tests/validate_kk.py): over the same
window, mean error is ~5e-4 for k -> n and ~3e-2 for n -> k, roughly two orders of
magnitude apart. Use n -> k for a sanity check, not to generate database values.

Ported from the standalone Kramers-Kronig Optics Tool. The numerics are unchanged
and reproduce that tool's self-test; the file IO and Tk interface were dropped in
favor of this project's io_utils and PySide6 layers.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

C_LIGHT = 2.99792458e8      # m/s, exact SI
HC_EV_NM = 1239.84193       # eV*nm, CODATA-derived

# _kk_core allocates several (N, N) float64 arrays. 4000 points is about 128 MB
# each; beyond that, resample first (the transform is smooth, so a resampled grid
# loses very little).
MAX_POINTS = 4000


def wavelength_nm_to_omega(lambda_nm):
    lambda_nm = np.asarray(lambda_nm, dtype=float)
    return 2 * np.pi * C_LIGHT / (lambda_nm * 1e-9)


def omega_to_wavelength_nm(omega):
    omega = np.asarray(omega, dtype=float)
    return 2 * np.pi * C_LIGHT * 1e9 / omega


def wavelength_nm_to_energy_ev(lambda_nm):
    return HC_EV_NM / np.asarray(lambda_nm, dtype=float)


def absorption_coeff_per_cm(k, lambda_nm):
    """alpha [1/cm] = 4*pi*k / lambda[cm], with lambda[cm] = lambda[nm]*1e-7."""
    k = np.asarray(k, dtype=float)
    lambda_nm = np.asarray(lambda_nm, dtype=float)
    return 4 * np.pi * k * 1e7 / lambda_nm


def resample(lambda_nm, values, n_points):
    """Uniform-in-wavelength resampling, for inputs too dense for the N^2 kernel."""
    lambda_nm = np.asarray(lambda_nm, dtype=float)
    values = np.asarray(values, dtype=float)
    order = np.argsort(lambda_nm)
    lam_sorted, val_sorted = lambda_nm[order], values[order]
    lam_new = np.linspace(lam_sorted[0], lam_sorted[-1], int(n_points))
    return lam_new, np.interp(lam_new, lam_sorted, val_sorted)


def _kk_core(omega, h):
    """
    PV Integral_{omega_lo}^{omega_hi} h(w')/(w'^2 - w^2) dw' at every point of
    `omega`, which must be sorted ascending.
    """
    omega = np.asarray(omega, dtype=float)
    h = np.asarray(h, dtype=float)
    n = len(omega)

    w_col = omega[:, None]
    wp_row = omega[None, :]
    h_col = h[:, None]
    h_row = h[None, :]

    numer = h_row - h_col
    denom = wp_row ** 2 - w_col ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        integrand = numer / denom

    idx = np.arange(n)
    dh = np.gradient(h, omega)
    integrand[idx, idx] = dh / (2 * omega)   # removable singularity at w' = w

    trapz_fn = getattr(np, "trapezoid", None) or np.trapz
    integral = trapz_fn(integrand, omega, axis=1)

    wlo, whi = omega[0], omega[-1]
    # log_corr diverges at the two endpoints, where (whi - omega) or
    # (wlo - omega) is zero. Those points are what trim_edge_points discards.
    with np.errstate(divide="ignore", invalid="ignore"):
        log_corr = (np.log(np.abs((whi - omega) / (whi + omega)))
                    - np.log(np.abs((wlo - omega) / (wlo + omega))))
        correction = (h / (2 * omega)) * log_corr
    return integral + correction


def _prep(lambda_nm, values, trim_edge_points):
    lambda_nm = np.asarray(lambda_nm, dtype=float)
    values = np.asarray(values, dtype=float)
    order = np.argsort(lambda_nm)
    lambda_nm, values = lambda_nm[order], values[order]
    _, unique_idx = np.unique(lambda_nm, return_index=True)
    lambda_nm, values = lambda_nm[unique_idx], values[unique_idx]

    if len(lambda_nm) > MAX_POINTS:
        raise ValueError(
            f"{len(lambda_nm)} points exceeds the {MAX_POINTS}-point limit of the "
            f"N^2 Kramers-Kronig kernel. Resample first, e.g. "
            f"kramers_kronig.resample(lambda_nm, values, {MAX_POINTS})."
        )

    omega = wavelength_nm_to_omega(lambda_nm)[::-1]   # ascending in omega
    values = values[::-1]
    n_pts = len(omega)
    trim = min(trim_edge_points, (n_pts - 1) // 2)
    return omega, values, trim, n_pts


def n_from_k(lambda_nm, k, trim_edge_points=2,
             anchor_lambda_nm=None, anchor_n=None):
    """
    n(lambda) from k(lambda). The well-conditioned direction.

    Returns (lambda_nm, n), sorted ascending in wavelength, with
    trim_edge_points dropped from each end where truncation error is worst.

    Without an anchor this evaluates the plain relation over the measured window
    only, so it silently omits every absorption feature outside it. For a 325 to
    1000 nm dataset that missing weight is most of the integral, and the result
    comes out near n = 1 for materials whose real index is 1.5 to 2.5. The plain
    transform is only usable when the window really does cover the material's
    absorption.

    Supplying anchor_lambda_nm and anchor_n switches to the singly-subtractive
    (anchored) form,

        n(w) - n(w1) = (2/pi)(w^2 - w1^2) PV Int w' k(w') dw'
                                          / [(w'^2 - w^2)(w'^2 - w1^2)]

    which by partial fractions is exactly the plain result rigidly shifted to
    pass through the known value n(w1). The constant offset produced by the
    missing out-of-window weight cancels, leaving the dispersion shape, which is
    the part a finite measurement can actually determine. One independently known
    index, typically from an ellipsometry fit or a handbook value at a
    transparent wavelength, is enough.
    """
    if len(lambda_nm) < 5:
        raise ValueError("Need at least 5 (lambda, k) points.")
    omega, kvals, trim, n_pts = _prep(lambda_nm, k, trim_edge_points)
    n_vals = 1 + (2 / np.pi) * _kk_core(omega, omega * kvals)
    lam_out = omega_to_wavelength_nm(omega)

    if (anchor_lambda_nm is None) != (anchor_n is None):
        raise ValueError("anchor_lambda_nm and anchor_n must be given together.")
    if anchor_lambda_nm is not None:
        order_full = np.argsort(lam_out)
        n_at_anchor = float(np.interp(float(anchor_lambda_nm),
                                      lam_out[order_full], n_vals[order_full]))
        if not np.isfinite(n_at_anchor):
            raise ValueError(
                f"The unanchored transform is not finite at {anchor_lambda_nm} nm "
                f"(too close to the window edge). Pick an anchor further inside the range."
            )
        n_vals = n_vals + (float(anchor_n) - n_at_anchor)

    sl = slice(trim, n_pts - trim) if trim > 0 else slice(None)
    order = np.argsort(lam_out[sl])
    return lam_out[sl][order], n_vals[sl][order]


def k_from_n(lambda_nm, n, trim_edge_points=2):
    """
    k(lambda) from n(lambda). Substantially more sensitive to a truncated
    spectral window than n_from_k; see the module docstring.

    Returns (lambda_nm, k), sorted ascending in wavelength.
    """
    if len(lambda_nm) < 5:
        raise ValueError("Need at least 5 (lambda, n) points.")
    omega, nvals, trim, n_pts = _prep(lambda_nm, n, trim_edge_points)
    k_vals = -(2 * omega / np.pi) * _kk_core(omega, nvals - 1)
    lam_out = omega_to_wavelength_nm(omega)
    sl = slice(trim, n_pts - trim) if trim > 0 else slice(None)
    order = np.argsort(lam_out[sl])
    return lam_out[sl][order], k_vals[sl][order]


@dataclass
class KKResult:
    """A transform plus, when the input already had both constants, the residual."""
    lambda_nm: np.ndarray
    n: np.ndarray
    k: np.ndarray
    direction: str                      # "k->n" or "n->k"
    reference: np.ndarray | None = None  # tabulated value of the computed constant
    rmse: float = np.nan
    rmse_central: float = np.nan   # same, over the central 80% of the window
    max_abs_error: float = np.nan
    worst_lambda_nm: float = np.nan
    n_input_points: int = 0
    anchor_lambda_nm: float | None = None
    anchor_value: float | None = None

    @property
    def computed(self) -> np.ndarray:
        return self.n if self.direction == "k->n" else self.k

    @property
    def alpha_per_cm(self) -> np.ndarray:
        return absorption_coeff_per_cm(self.k, self.lambda_nm)


def transform(lambda_nm, values, direction: str, trim_edge_points: int = 2,
              reference=None, anchor_lambda_nm=None, anchor_n=None) -> KKResult:
    """
    One call for either direction, resampling the known constant onto the
    trimmed output grid so both curves can be plotted and exported together.

    reference: the tabulated values of the constant being computed, on the input
    wavelength grid. When given, the result carries the RMSE against it. With an
    anchor supplied, that residual is the meaningful Kramers-Kronig consistency
    check on an n,k pair: it measures whether the *dispersion* of the tabulated n
    matches what the tabulated k implies. Without an anchor the residual is
    dominated by the out-of-window truncation offset and says little about the
    data (see n_from_k).

    anchor_lambda_nm, anchor_n: k -> n only. See n_from_k.
    """
    lambda_nm = np.asarray(lambda_nm, dtype=float)
    values = np.asarray(values, dtype=float)
    order = np.argsort(lambda_nm)
    lam_sorted, val_sorted = lambda_nm[order], values[order]

    if direction == "k->n":
        lam_out, computed = n_from_k(lambda_nm, values, trim_edge_points,
                                     anchor_lambda_nm=anchor_lambda_nm, anchor_n=anchor_n)
        known = np.interp(lam_out, lam_sorted, val_sorted)
        n_out, k_out = computed, known
    elif direction == "n->k":
        if anchor_lambda_nm is not None:
            raise ValueError("The anchored form is defined here for k -> n only.")
        lam_out, computed = k_from_n(lambda_nm, values, trim_edge_points)
        known = np.interp(lam_out, lam_sorted, val_sorted)
        n_out, k_out = known, computed
    else:
        raise ValueError(f"direction must be 'k->n' or 'n->k', got {direction!r}")

    result = KKResult(
        lambda_nm=lam_out, n=n_out, k=k_out, direction=direction,
        n_input_points=len(lam_sorted),
        anchor_lambda_nm=None if anchor_lambda_nm is None else float(anchor_lambda_nm),
        anchor_value=None if anchor_n is None else float(anchor_n),
    )

    if reference is not None:
        ref = np.asarray(reference, dtype=float)[order]
        ref_out = np.interp(lam_out, lam_sorted, ref)
        result.reference = ref_out
        residual = computed - ref_out
        result.rmse = float(np.sqrt(np.mean(residual ** 2)))
        result.max_abs_error = float(np.max(np.abs(residual)))
        result.worst_lambda_nm = float(lam_out[np.argmax(np.abs(residual))])

        # Truncation error is largest at the window edges, so a residual confined
        # there is the method's limitation, while one spread across the middle
        # points at the data. Reporting both separates the two.
        span = np.ptp(lam_out)
        central = ((lam_out > lam_out.min() + 0.1 * span)
                   & (lam_out < lam_out.max() - 0.1 * span))
        if central.any():
            result.rmse_central = float(np.sqrt(np.mean(residual[central] ** 2)))

    return result

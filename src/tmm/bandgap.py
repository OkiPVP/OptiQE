"""
Bandgap extraction, and aligning an n,k dataset to a measured photovoltaic gap.

Two independent gaps are involved, and they are not the same quantity:

  Eg,PV     from the measured EQE edge. Taken as the photon energy at the maximum
            of dEQE/dE, the standard derivative definition. It is a property of
            the device that was measured.

  Eg,Tauc   from the tabulated k of the absorber, via a Tauc plot. With
            alpha = 4*pi*k/lambda, a direct allowed transition gives
            (alpha*E)^2 proportional to (E - Eg), so the linear part of
            (alpha*E)^2 versus E extrapolates to Eg on the energy axis. It is a
            property of the optical constants file.

They disagree whenever the tabulated optical constants come from a different
composition, a different processing route, or simply a different sample than the
device being analyzed. That disagreement is not cosmetic: every quantity the TMM
produces near the absorption edge, and therefore Tf, the generation profile, and
the collection analysis that rests on them, inherits it.

The fix implemented here is a rigid shift of the wavelength axis of the
absorber's n and k, which is the convention the bundled database already uses
(see the "18nmshift" and "32nmshift" entries). The shift needed to move Eg,Tauc
onto Eg,PV is

    delta_lambda = hc/Eg,PV - hc/Eg,Tauc

A rigid wavelength shift is not a rigid energy shift, so the gap lands exactly
where intended while features far from the edge move by slightly different
amounts in energy. That is the accepted trade-off of this convention; the
alternative, a rigid energy shift, is provided too so the choice is explicit.

Shifting is an assumption, not a measurement. It says the absorber is the same
material with a displaced gap, which is reasonable for a composition tweak and
wrong for a genuinely different absorber. The GUI asks before applying it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .fitutils import best_linear_window

HC_EV_NM = 1239.84193       # eV*nm

# A crossing of the E04 threshold only counts as the edge if alpha goes on to
# reach this multiple of the threshold before it falls back below it. A band
# edge climbs by an order of magnitude or more within tens of nm; a sub-gap
# plateau that happens to sit at the threshold does not climb at all.
E04_EDGE_RISE = 3.0


def energy_ev(wavelength_nm) -> np.ndarray:
    return HC_EV_NM / np.asarray(wavelength_nm, dtype=float)


def wavelength_nm(energy_ev_value) -> np.ndarray:
    return HC_EV_NM / np.asarray(energy_ev_value, dtype=float)


def absorption_coefficient(k, wavelength_nm_arr) -> np.ndarray:
    """alpha in cm^-1 from k and wavelength in nm."""
    return 4 * np.pi * np.asarray(k, dtype=float) * 1e7 / np.asarray(wavelength_nm_arr, dtype=float)


def _moving_average(y, window: int):
    """Odd-length box smoother that preserves length and endpoints."""
    window = max(int(window), 1)
    if window <= 1 or y.size < window:
        return np.asarray(y, dtype=float)
    if window % 2 == 0:
        window += 1
    pad = window // 2
    padded = np.pad(np.asarray(y, dtype=float), pad, mode="edge")
    kernel = np.ones(window) / window
    return np.convolve(padded, kernel, mode="valid")


def _parabolic_peak(x, y, i: int) -> float:
    """Sub-sample peak position from a 3-point parabola around index i."""
    if i <= 0 or i >= len(x) - 1:
        return float(x[i])
    x0, x1, x2 = x[i - 1], x[i], x[i + 1]
    y0, y1, y2 = y[i - 1], y[i], y[i + 1]
    denom = (y0 - 2 * y1 + y2)
    if denom == 0:
        return float(x1)
    delta = 0.5 * (y0 - y2) / denom
    if abs(delta) > 1:
        return float(x1)
    return float(x1 + delta * (x2 - x0) / 2.0)


@dataclass
class EgPVResult:
    eg_ev: float = np.nan
    lambda_nm: float = np.nan
    energy: np.ndarray | None = None      # energy axis of the derivative, eV
    derivative: np.ndarray | None = None  # dEQE/dE, smoothed
    fwhm_ev: float = np.nan
    message: str = ""


def eg_pv_from_eqe(wavelength_nm_arr, eqe, smooth_points: int = 5,
                   search_range_ev: tuple | None = None) -> EgPVResult:
    """
    Photovoltaic bandgap from the EQE edge: the photon energy where dEQE/dE peaks.

    smooth_points sets a box smoother applied to EQE before differentiating;
    the derivative of a noisy EQE is otherwise dominated by noise. The peak is
    refined to sub-grid resolution with a local parabola.

    search_range_ev optionally restricts where the peak is looked for, which
    matters when a spectrum has structure away from the band edge.
    """
    lam = np.asarray(wavelength_nm_arr, dtype=float)
    y = np.asarray(eqe, dtype=float)
    good = np.isfinite(lam) & np.isfinite(y) & (lam > 0)
    lam, y = lam[good], y[good]
    if lam.size < 7:
        return EgPVResult(message=f"only {lam.size} usable EQE points")

    if np.nanmax(y) > 1.5:      # percent rather than fraction
        y = y / 100.0

    E = energy_ev(lam)
    order = np.argsort(E)
    E, y = E[order], y[order]

    y_s = _moving_average(y, smooth_points)
    dydE = np.gradient(y_s, E)

    mask = np.ones_like(E, dtype=bool)
    if search_range_ev is not None:
        mask &= (E >= search_range_ev[0]) & (E <= search_range_ev[1])
    # the band edge is a rise of EQE with energy, so look for a positive peak
    if not mask.any():
        return EgPVResult(message="search range excludes all data")

    idx_local = int(np.argmax(np.where(mask, dydE, -np.inf)))
    peak = dydE[idx_local]
    if not np.isfinite(peak) or peak <= 0:
        return EgPVResult(energy=E, derivative=dydE,
                          message="no positive dEQE/dE peak; check the EQE edge")

    eg = _parabolic_peak(E, dydE, idx_local)

    half = peak / 2.0
    above = np.where(dydE >= half)[0]
    fwhm = float(E[above[-1]] - E[above[0]]) if above.size >= 2 else np.nan

    return EgPVResult(eg_ev=float(eg), lambda_nm=float(HC_EV_NM / eg),
                      energy=E, derivative=dydE, fwhm_ev=fwhm)


@dataclass
class TaucResult:
    eg_ev: float = np.nan
    exponent: float = 2.0                 # 2 for direct allowed, 0.5 for indirect
    energy: np.ndarray | None = None
    tauc_y: np.ndarray | None = None
    fit_slope: float = np.nan
    fit_intercept: float = np.nan
    fit_window_ev: tuple | None = None
    r2: float = np.nan
    n_points: int = 0
    n_windows: int = 0                    # windows inside the R2 tolerance
    onset_ev: float = np.nan              # where the search was anchored
    warning: str = ""                     # set when the fit is suspect, see below
    message: str = ""


# Where the Tauc-linear region is declared to begin, in cm^-1. This is the E04
# threshold, and it is an absolute level rather than a fraction of the dataset's
# own peak for a specific reason: a dataset with a sub-gap floor never gets low
# enough for a fraction to mean anything, so a relative onset lands inside the
# floor. Anchoring here moved the MAPbI3 (Phillips 2015) fit off its own tail.
TAUC_ONSET_CM1 = 1.0e4


def tauc_bandgap(wavelength_nm_arr, k, exponent: float = 2.0,
                 onset_alpha_cm1: float = TAUC_ONSET_CM1,
                 start_span_ev: float = 0.05,
                 max_span_ev: float = 0.35, min_points: int = 5,
                 r2_tolerance: float = 1e-3) -> TaucResult:
    """
    Bandgap from a Tauc plot of the tabulated k.

    exponent = 2   direct allowed transition, plots (alpha*E)^2 versus E
    exponent = 0.5 indirect allowed transition, plots (alpha*E)^(1/2) versus E

    Eg is the x-intercept of the fitted line, -b/m. Never the point where the
    data itself leaves the axis.

    How the window is chosen
    ------------------------
    The linear range is searched, not assumed. Every contiguous window of at
    least min_points that *begins* within start_span_ev of the absorption onset
    is fitted, and among those whose R2 falls within r2_tolerance of the best,
    the longest wins.

    Three things about that are deliberate.

    R2 rather than the residual standard error, which is what fitutils uses by
    default and argues for at length. That argument does not transfer here. The
    residual standard error is in the units of y, and (alpha*E)^2 crosses four or
    five decades across an absorption edge, so a flat piece of sub-gap tail always
    scores better than the edge itself. It is how this function used to return
    0.680 eV for a 1.59 eV MAPbI3, fitting 0.90 to 0.92 eV at a perfect R2. R2 is
    scale free and does not have that failure mode.

    The longest window inside a tolerance, rather than the best R2 outright. On a
    smooth curve sampled every 0.002 eV any five consecutive points fit a line to
    R2 = 1.0000, so maximizing R2 alone selects min_points everywhere and the
    answer is decided by whichever five points happen to sit at the onset.

    The onset anchored on an absolute absorption coefficient, and the window
    required to start close to it. This is what makes it the first linear range
    near the edge rather than the straightest stretch anywhere: a real absorber's
    Tauc curve is far straighter well above its gap than at its own band edge, so
    a search free to start higher walks off into the UV.

    No edge, no gap
    ---------------
    Refused, with the reason in message, when there is no absorption edge
    inside the data, for the same two reasons e04_bandgap refuses:

      alpha is still at or above the onset at the longest wavelength, so the
      edge lies beyond the data
      alpha never reaches the onset, so there is no edge to anchor on

    Both used to return a number with a warning. 93 of the workbook's 304
    columns fall in one case or the other, and none of the numbers returned for
    them was a gap: 0.28 to 0.88 eV for the metals, negative for 26 of the
    commercial TCO glasses (Palm 2022), and 1.14 eV for CsPbI3 alpha-phase on Si
    (Yuan 2020), whose film off Si the library labels 1.65. The second case
    used to fall back to an onset at 0.3% of the dataset's own peak. A weak
    absorber whose edge really lies below 1e4 /cm is fitted by lowering
    onset_alpha_cm1, which the bandgap dialog offers, not by guessing a level.

    A k of zero counts as data here. It is the absorption floor working below
    a gap, so a column that ends in zeros has its edge inside it.

    The warning field
    -----------------
    A Tauc extrapolation fails quietly, so the result names what is suspect
    rather than carrying only a number:

      no point with k > 0 lies below the onset, leaving nothing to anchor on
      the fitted line is poor
      Eg sits far below the window it was extrapolated from
      Eg disagrees with the E04 gap of the same data by more than 0.15 eV

    Across this workbook's labeled absorbers the two now agree closely, E04 minus
    Tauc running -0.02 to +0.08 eV with a median of +0.004, so a disagreement above
    0.15 eV means one of them is wrong.
    """
    lam = np.asarray(wavelength_nm_arr, dtype=float)
    kk = np.asarray(k, dtype=float)
    measured = np.isfinite(lam) & np.isfinite(kk) & (lam > 0)
    # the longest wavelength with a number, zeros included (see above)
    red = None
    if measured.any():
        i_red = int(np.argmax(np.where(measured, lam, -np.inf)))
        red = (float(lam[i_red]), float(absorption_coefficient(kk[i_red], lam[i_red])))
    good = measured & (kk > 0)
    lam, kk = lam[good], kk[good]
    if lam.size < min_points + 2:
        return TaucResult(exponent=exponent,
                          message=f"fewer than {min_points+2} points with k > 0")

    E = energy_ev(lam)
    alpha = absorption_coefficient(kk, lam)
    order = np.argsort(E)
    E, alpha = E[order], alpha[order]
    y = (alpha * E) ** exponent

    a_max = float(np.nanmax(alpha))
    if not np.isfinite(a_max) or a_max <= 0:
        return TaucResult(exponent=exponent, energy=E, tauc_y=y,
                          message="no positive absorption")

    if red is not None and red[1] >= onset_alpha_cm1:
        return TaucResult(exponent=exponent, energy=E, tauc_y=y,
                          message=f"alpha is still {red[1]:.2g} /cm at {red[0]:.0f} nm, "
                                  f"the longest wavelength in the data, against an onset "
                                  f"of {onset_alpha_cm1:.0e} /cm, so the absorption edge "
                                  f"lies beyond the data")
    above = np.where(alpha >= onset_alpha_cm1)[0]
    if above.size == 0:
        return TaucResult(exponent=exponent, energy=E, tauc_y=y,
                          message=f"alpha never reaches the {onset_alpha_cm1:.0e} /cm "
                                  f"onset inside the data (at most {a_max:.2g} /cm), so "
                                  f"there is no absorption edge to fit")

    warnings = []
    onset = int(above[0])
    if onset == 0:
        warnings.append("no point with k > 0 lies below the absorption onset, so there "
                        "is nothing below the edge to anchor the fit")

    last_start = int(np.searchsorted(E, E[onset] + start_span_ev, side="right"))
    last_start = min(max(last_start, onset + 1), len(E))

    # the energy cap becomes a point count through the local spacing
    spacing = (float(np.median(np.diff(E[onset:min(onset + 50, len(E))])))
               if len(E) > onset + 2 else None)
    max_points = None
    if spacing and spacing > 0:
        max_points = max(int(round(max_span_ev / spacing)), min_points)

    win = best_linear_window(E, y, min_points=min_points, max_points=max_points,
                             require_positive_slope=True,
                             search=slice(onset, last_start),
                             select="r2_longest", r2_tolerance=r2_tolerance)
    if not np.isfinite(win.slope):
        return TaucResult(exponent=exponent, energy=E, tauc_y=y,
                          onset_ev=float(E[onset]),
                          message=win.message or "no linear window found")

    eg = float(win.x_intercept)
    if not np.isfinite(win.r2) or win.r2 < 0.98:
        warnings.append(f"the fitted line is poor, R2 = {win.r2:.4f}")
    if np.isfinite(eg) and win.x_range and win.x_range[0] - eg > 0.30:
        warnings.append(f"Eg sits {win.x_range[0] - eg:.2f} eV below the window it was "
                        f"extrapolated from ({win.x_range[0]:.3f} to "
                        f"{win.x_range[1]:.3f} eV)")
    e04 = e04_bandgap(lam, kk)
    if np.isfinite(e04.eg_ev) and np.isfinite(eg) and abs(e04.eg_ev - eg) > 0.15:
        warnings.append(f"Eg disagrees with the E04 gap of the same data "
                        f"({e04.eg_ev:.3f} eV) by {abs(e04.eg_ev - eg):.2f} eV")

    return TaucResult(eg_ev=eg, exponent=exponent,
                      energy=E, tauc_y=y, fit_slope=win.slope,
                      fit_intercept=win.intercept, fit_window_ev=win.x_range,
                      r2=win.r2, n_points=win.n_points,
                      n_windows=win.spread.n_windows if win.spread else 0,
                      onset_ev=float(E[onset]),
                      warning="; ".join(warnings))


# Below this absorption coefficient a tabulated k is not a measurement of anything.
# The most sensitive sub-band-gap techniques in use, photothermal deflection and
# Fourier-transform photocurrent spectroscopy, bottom out around 1 cm^-1; this is
# an order of magnitude below that. In optical terms a 1 um film at 0.1 cm^-1
# absorbs one part in 100,000, which no transfer-matrix result can express and no
# measurement could confirm.
#
# It matters because Kramers-Kronig reconstructions do not stop at zero. They
# return whatever the arithmetic gives, and the workbook has carried values down
# to 1e-84, a number with no physical referent that invites being read as data.
ABSORPTION_FLOOR_CM1 = 0.1

# The same rule for a window or substrate, which is a millimeter thick rather
# than a micrometer. At 0.1 cm^-1 a 1.1 mm glass absorbs about 1 %, which is
# exactly the iron absorption the Vogt 2016 soda-lime glasses were measured to
# resolve: their k falls to 2.4e-8 at 500 nm, alpha = 6e-3 cm^-1, and the thin
# film floor set everything from 350 to 615 nm to zero, which erased the
# difference between 10 and 703 ppm of iron that is the point of the dataset.
# 1e-4 cm^-1 is 1e-5 absorbed through 1.1 mm, below what a spectrophotometer
# resolves and well below any of the substrate measurements in the workbook.
SLAB_ABSORPTION_FLOOR_CM1 = 1e-4


def absorption_floor(category: str | None) -> float:
    """The floor that applies to a material on this shelf."""
    from .sources import SLAB_CATEGORY
    return SLAB_ABSORPTION_FLOOR_CM1 if category == SLAB_CATEGORY else ABSORPTION_FLOOR_CM1


def floor_k(wavelength_nm_arr, k, alpha_min_cm1: float = ABSORPTION_FLOOR_CM1):
    """
    Set k to exactly zero wherever it describes less absorption than anyone can
    measure. Returns the floored k and the number of values changed.

    The cut is on alpha rather than on k because alpha is the physical quantity
    and the one instrument sensitivities are quoted in. A fixed k threshold would
    be a different physical cut at every wavelength: k = 1e-6 is alpha = 0.39
    cm^-1 at 325 nm but 0.07 cm^-1 at 1690 nm.

    Zero, not empty. The material genuinely does not absorb there, which is
    information; blanking the cells would instead claim there is no data, and the
    loader would then clamp to the edge value and the coverage check would report
    a material that is in fact perfectly well characterized.
    """
    lam = np.asarray(wavelength_nm_arr, dtype=float)
    kk = np.array(k, dtype=float)
    alpha = absorption_coefficient(kk, lam)
    hit = np.isfinite(alpha) & (alpha > 0) & (alpha < alpha_min_cm1)
    kk[hit] = 0.0
    return kk, int(hit.sum())


@dataclass
class E04Result:
    """The E04 optical gap: the photon energy at which alpha reaches 1e4 cm^-1."""
    eg_ev: float = np.nan
    lambda_nm: float = np.nan
    alpha_threshold: float = 1e4
    message: str = ""


def e04_bandgap(wavelength_nm_arr, k, alpha_threshold: float = 1e4) -> E04Result:
    """
    The optical gap by the threshold convention, E04.

    Why this as well as Tauc. A Tauc plot assumes a particular band-edge shape and
    extrapolates a straight line back to zero absorption, which makes it sensitive to
    whatever lies below the edge. Every disordered absorber has something there, and
    several columns in this workbook have a weak sub-gap tail that is real.

    That sensitivity used to be fatal here. Before 4.39 tauc_bandgap returned 0.93 eV
    for PCBM2 and 1.63 for C60, both far below their true edge, with R2 of 1.0000,
    because a straight piece of tail fits a line perfectly. Anchoring the window on
    this threshold rather than on a fraction of the peak fixed that, and the two now
    agree: 2.10 against 2.17 for PCBM2 and 1.81 against 2.00 for C60.

    E04 is still worth having beside it, because it asks a blunter question with no
    model in it and cannot be dragged by a tail at all. Where the two disagree by
    more than 0.15 eV, tauc_bandgap says so in its warning field.

    E04 asks a blunter question with no model in it: where does alpha reach 1e4
    per cm. That is roughly where a 100 nm film starts absorbing appreciably, it is
    the convention the organic photovoltaic literature uses for exactly the reason
    above, and it cannot be dragged around by a tail because a tail never reaches
    the threshold. Across this workbook's labeled absorbers it now agrees with the
    Tauc gap to within -0.02 to +0.08 eV, median +0.006, on every absorber the Tauc
    extraction does not warn about. Before the 4.39 window fix the two disagreed by
    up to 0.9 eV.

    The search runs from the long-wavelength end so it finds the first edge, not a
    higher-lying transition. If alpha is still above the threshold at the reddest
    point there is no edge inside the data, and that is reported rather than
    guessed: an ITO film absorbing by free carriers at 1000 nm has no optical gap
    to quote here.

    A crossing is only taken as the edge if alpha then climbs to E04_EDGE_RISE
    times the threshold before dropping back under it. The Leguy 2016 MAPbBr3 and
    MAPbCl3 crystals need this: their ellipsometry model leaves a flat sub-gap k
    of 0.05 to 0.08 across the red, alpha of 1.0e4 to 1.1e4 per cm, which grazes
    the threshold for 200 nm and then falls away before the real edge. The first
    crossing from the red put MAPbBr3 at 1.62 eV and MAPbCl3 at 1.34 eV; the
    real edges are 2.31 and 3.06. Across the other 200 columns the rule changes
    nothing, because every one of their first crossings is a real edge.
    """
    lam = np.asarray(wavelength_nm_arr, dtype=float)
    kk = np.asarray(k, dtype=float)
    good = np.isfinite(lam) & np.isfinite(kk) & (lam > 0)
    lam, kk = lam[good], kk[good]
    if lam.size < 3:
        return E04Result(alpha_threshold=alpha_threshold, message="fewer than 3 usable points")

    order = np.argsort(lam)
    lam, kk = lam[order], kk[order]
    alpha = absorption_coefficient(kk, lam)

    if alpha[-1] >= alpha_threshold:
        return E04Result(alpha_threshold=alpha_threshold,
                         message="still absorbing above the threshold at the longest "
                                 "wavelength, so the edge is outside the data")
    above = alpha >= alpha_threshold
    if not above.any():
        return E04Result(alpha_threshold=alpha_threshold,
                         message="alpha never reaches the threshold inside the data")
    # Crossings from the red: point i above the threshold, i + 1 below it. The
    # first one whose run above the threshold climbs like an edge is the edge.
    i = None
    for c in range(lam.size - 2, -1, -1):
        if not (above[c] and not above[c + 1]):
            continue
        start = c
        while start > 0 and above[start - 1]:
            start -= 1
        if start == 0 or alpha[start:c + 1].max() >= E04_EDGE_RISE * alpha_threshold:
            i = c
            break
    if i is None:
        return E04Result(alpha_threshold=alpha_threshold,
                         message="alpha touches the threshold but never climbs past "
                                 "it like an edge")

    lam_edge = float(np.interp(alpha_threshold, [alpha[i + 1], alpha[i]],
                               [lam[i + 1], lam[i]]))
    return E04Result(eg_ev=HC_EV_NM / lam_edge, lambda_nm=lam_edge,
                     alpha_threshold=alpha_threshold)


def wavelength_shift_for_gap(eg_from_ev: float, eg_to_ev: float) -> float:
    """
    First guess at the rigid wavelength offset that moves a gap from eg_from to
    eg_to, from the edge positions alone:

        delta = hc/eg_to - hc/eg_from

    Positive means the dataset moves to longer wavelengths, i.e. the gap shrinks.
    This is only an estimate: shifting lambda also rescales alpha = 4*pi*k/lambda
    and reweights the (alpha*E)^p axis, so the Tauc gap does not move by exactly
    this amount. Use solve_shift_for_gap() for the value that actually lands on
    the target.
    """
    if not (np.isfinite(eg_from_ev) and np.isfinite(eg_to_ev)) or eg_from_ev <= 0 or eg_to_ev <= 0:
        return np.nan
    return float(HC_EV_NM / eg_to_ev - HC_EV_NM / eg_from_ev)


def solve_shift_for_gap(wavelength_nm_arr, k, eg_target_ev: float,
                        exponent: float = 2.0, search_nm: float = 400.0,
                        tol_ev: float = 1e-4, **tauc_kwargs):
    """
    Wavelength offset that makes the Tauc gap of the shifted data equal
    eg_target_ev, found numerically.

    The analytic estimate is wrong by tens of meV because a rigid lambda shift is
    not a rigid Tauc shift, so this brackets around that estimate and bisects on
    the actual re-extracted gap. Returns (delta_nm, achieved_eg_ev, message).
    """
    lam = np.asarray(wavelength_nm_arr, dtype=float)
    kk = np.asarray(k, dtype=float)

    def gap_at(delta):
        r = tauc_bandgap(lam + delta, kk, exponent=exponent, **tauc_kwargs)
        return r.eg_ev

    eg0 = gap_at(0.0)
    if not np.isfinite(eg0):
        return np.nan, np.nan, "could not extract a Tauc gap from the unshifted data"

    guess = wavelength_shift_for_gap(eg0, eg_target_ev)
    if not np.isfinite(guess):
        return np.nan, np.nan, "invalid target gap"

    def f(delta):
        g = gap_at(delta)
        return np.nan if not np.isfinite(g) else g - eg_target_ev

    lo, hi = guess - search_nm, guess + search_nm
    grid = np.linspace(lo, hi, 161)
    vals = np.array([f(d) for d in grid])
    finite = np.isfinite(vals)
    if finite.sum() < 2:
        return np.nan, np.nan, "the Tauc extraction failed across the search range"

    sign_change = None
    idx = np.where(finite)[0]
    for a, b in zip(idx[:-1], idx[1:]):
        if vals[a] == 0:
            sign_change = (grid[a], grid[a])
            break
        if vals[a] * vals[b] < 0:
            sign_change = (grid[a], grid[b])
            break
    if sign_change is None:
        best = int(idx[np.argmin(np.abs(vals[idx]))])
        return float(grid[best]), float(gap_at(grid[best])), (
            "no exact solution in the search range; returning the closest shift")

    a, b = sign_change
    for _ in range(60):
        m = 0.5 * (a + b)
        fm = f(m)
        if not np.isfinite(fm):
            break
        if abs(fm) < tol_ev:
            return float(m), float(gap_at(m)), ""
        if f(a) * fm <= 0:
            b = m
        else:
            a = m
    m = 0.5 * (a + b)
    return float(m), float(gap_at(m)), ""


def solve_shift_on_model(edge_fn, eg_target_ev: float, guess_nm: float = 0.0,
                         tol_ev: float = 1e-4, max_nm: float = 150.0, max_evals: int = 40):
    """
    Wavelength offset that puts edge_fn(delta), the E_g,PV of the modeled
    absorber absorptance with the absorber's n,k shifted by delta, on
    eg_target_ev. Returns (delta_nm, achieved_eg_ev, message).

    Solved on the quantity that is compared, not through the Tauc gap. Until
    2026-10-22 the dialog converted the distance between the two E_g,PV into a
    Tauc target and assumed that a rigid shift of n,k moves the modeled edge by
    the same number of nanometers. In a 480 nm film it does not: on the worked
    example a 7.7 nm shift moved the modeled edge by 2.7 nm, so the alignment
    needed several presses. Brackets from 0 and the guess outwards, then bisects.
    """
    evals = 0

    def g(d):
        nonlocal evals
        evals += 1
        e = edge_fn(d)
        return np.nan if not np.isfinite(e) else e - eg_target_ev

    g0 = g(0.0)
    if not np.isfinite(g0):
        return np.nan, np.nan, "no E_g,PV in the modeled absorptance of the unshifted data"
    if abs(g0) < tol_ev:
        return 0.0, g0 + eg_target_ev, ""
    # A longer wavelength lowers the gap, so the sign of g0 says which way to go.
    step = abs(guess_nm) if np.isfinite(guess_nm) and abs(guess_nm) > 0.5 else 5.0
    direction = 1.0 if g0 > 0 else -1.0
    a, ga = 0.0, g0
    b = direction * step
    gb = g(b)
    while np.isfinite(gb) and ga * gb > 0 and abs(b) < max_nm and evals < max_evals:
        a, ga = b, gb
        b = b + direction * step
        step *= 1.6
        gb = g(b)
    if not np.isfinite(gb) or ga * gb > 0:
        return np.nan, np.nan, (f"no shift within {max_nm:.0f} nm puts the modeled edge on "
                                f"the target")
    while evals < max_evals:
        m = 0.5 * (a + b)
        gm = g(m)
        if not np.isfinite(gm):
            break
        if abs(gm) < tol_ev or abs(b - a) < 0.01:
            return float(m), float(gm + eg_target_ev), ""
        if ga * gm <= 0:
            b, gb = m, gm
        else:
            a, ga = m, gm
    m = 0.5 * (a + b)
    gm = g(m)
    return float(m), float(gm + eg_target_ev) if np.isfinite(gm) else np.nan, ""


def shift_nk_wavelength(wavelength_nm_arr, n, k, delta_nm: float):
    """Rigid shift of the wavelength axis. Returns (lambda + delta, n, k)."""
    lam = np.asarray(wavelength_nm_arr, dtype=float) + float(delta_nm)
    return lam, np.asarray(n, dtype=float), np.asarray(k, dtype=float)


def shift_nk_energy(wavelength_nm_arr, n, k, delta_ev: float):
    """
    Rigid shift of the energy axis instead, E -> E + delta_ev.

    Preserves the shape of the spectrum in energy, which is the more defensible
    choice when the change is a genuine gap shift rather than a calibration
    offset, but it stretches the wavelength axis non-uniformly.
    """
    E = energy_ev(wavelength_nm_arr) + float(delta_ev)
    lam = HC_EV_NM / E
    return lam, np.asarray(n, dtype=float), np.asarray(k, dtype=float)


def resample_to_grid(lam_src, n_src, k_src, lam_target):
    """
    Put shifted n,k back on a target wavelength grid.

    Outside the shifted data's own range this clamps to the edge values, exactly
    as MaterialDatabase.nk does, so a shift never invents structure. The caller
    should keep the computation range inside the overlap.
    """
    lam_src = np.asarray(lam_src, dtype=float)
    order = np.argsort(lam_src)
    lam_src = lam_src[order]
    return (np.interp(lam_target, lam_src, np.asarray(n_src, dtype=float)[order]),
            np.interp(lam_target, lam_src, np.asarray(k_src, dtype=float)[order]))

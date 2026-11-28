"""
Roughness scan: sweep the interface roughness sigma and report, at each value,
how well the model reproduces the measured reflectance and what that choice
does to Tf and to the extracted collection efficiency.

Why a scan rather than a fitted parameter: sigma is degenerate with layer
thickness against specular reflectance alone. An optimizer handed both will
happily trade one against the other and return a single number that looks
authoritative while hiding the tradeoff. Two different physical causes also
produce the same signature here, interface roughness and inaccurate n,k, and no
amount of fitting can separate them. Scanning shows the whole cost landscape, so
a choice of sigma can be justified rather than asserted.

The scan reuses collection.analyze_measurement, so every point on the curve is
computed by exactly the same code path as a normal single-device analysis.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .collection import DeviceResult, analyze_measurement


@dataclass
class SigmaScanPoint:
    sigma: float
    rmse: float                 # against the measured reflectance
    cost: float                 # raw sum of squared residuals from the fit
    absorber_thickness_nm: float
    fitted_thicknesses: dict[int, float] = field(default_factory=dict)
    Tf_mean: float = np.nan
    fc0: float = np.nan
    fc_prime: float = np.nan
    r2_strong: float = np.nan
    EU_meV: float = np.nan
    fit_success: bool = False
    result: DeviceResult | None = None


def reflectance_rmse(
    R_model_on_lam: np.ndarray,
    lam: np.ndarray,
    wavelength_nm: np.ndarray,
    R_meas: np.ndarray,
) -> float:
    """RMSE between model and measured reflectance on the measurement's grid."""
    R_interp = np.interp(wavelength_nm, lam, R_model_on_lam)
    return float(np.sqrt(np.mean((R_interp - R_meas) ** 2)))


def scan_sigma(
    label: str,
    wavelength_nm: np.ndarray,
    eqe: np.ndarray,
    R_meas: np.ndarray,
    sigma_values: np.ndarray,
    *,
    n: np.ndarray,
    lam: np.ndarray,
    base_thicknesses: np.ndarray,
    active_layer: int,
    k_absorber: np.ndarray,
    k_interface: int,
    Lc: float = 50.0,
    n0: float = 1.0,
    is_front_glass: bool = True,
    d_front_nm: float = 0.0,
    fit_layer_indices: list[int] | None = None,
    fit_bounds: list[tuple[float, float]] | None = None,
    T_meas: np.ndarray | None = None,
    mode: str = "rt_tf",
    progress_callback=None,
    r_error=None,
    t_error=None,
    incoherent=None,
) -> list[SigmaScanPoint]:
    """
    One analysis per sigma value, all other settings held fixed.

    With fit_layer_indices set, the thicknesses are refitted at every sigma, which
    is what exposes the sigma/thickness degeneracy directly: watch the absorber
    thickness column move while the RMSE barely does. With fit_layer_indices=None
    the thicknesses stay at base_thicknesses and the scan isolates the effect of
    sigma alone, which is the right mode when the thicknesses are known.
    """
    from .stack import run_tmm  # local import: only needed for the RMSE reference

    points: list[SigmaScanPoint] = []
    total = len(sigma_values)

    for i, sigma in enumerate(np.asarray(sigma_values, dtype=float)):
        # Local, not searched. The scan walks sigma and asks what the
        # thickness does; a bracket search inside each step would let
        # neighboring sigmas land in different fringe orders and draw the
        # discontinuity as if sigma had caused it.
        result = analyze_measurement(
            global_search=False,
            label=f"{label} (sigma={sigma:g} nm)",
            wavelength_nm=wavelength_nm,
            eqe=eqe,
            R_meas=R_meas,
            n=n,
            lam=lam,
            base_thicknesses=base_thicknesses,
            active_layer=active_layer,
            k_absorber=k_absorber,
            n0=n0,
            is_front_glass=is_front_glass,
            d_front_nm=d_front_nm,
            fit_layer_indices=fit_layer_indices,
            fit_bounds=fit_bounds,
            sigma=float(sigma),
            k_interface=k_interface,
            Lc=Lc,
            T_meas=T_meas,
            incoherent=incoherent,
            mode=mode,
            # the same weighting the tab's own fit uses, so the scan's cost at
            # each sigma is the quantity that fit would minimize there
            r_error=r_error,
            t_error=t_error,
            # the scan does not display them and the extra full-stack solve at
            # every sigma would roughly double its cost
            diagnostics=False,
        )

        thicknesses = np.asarray(base_thicknesses, dtype=float).copy()
        for idx, val in result.fitted_thicknesses.items():
            thicknesses[idx] = val

        # full-device R at this sigma, so the RMSE is comparable across the scan
        # even when no fit ran (in which case FitResult.cost would be undefined)
        full = run_tmm(
            n, thicknesses, lam,
            n0=n0, is_front_glass=is_front_glass, d_front_nm=d_front_nm,
            sigma=float(sigma), k_interface=k_interface, Lc=Lc,
            compute_profile=False, incoherent=incoherent,
        )
        rmse = reflectance_rmse(full.R, lam, wavelength_nm, R_meas)

        points.append(SigmaScanPoint(
            sigma=float(sigma),
            rmse=rmse,
            cost=float(result.fit_cost),
            absorber_thickness_nm=float(thicknesses[active_layer]),
            fitted_thicknesses=dict(result.fitted_thicknesses),
            Tf_mean=float(np.mean(result.Tf)),
            fc0=float(result.strong.fc0),
            fc_prime=float(result.strong.fc_prime),
            r2_strong=float(result.strong.r2),
            EU_meV=float(result.urbach.EU_eV * 1000),
            fit_success=result.fit_success,
            result=result,
        ))

        if progress_callback is not None:
            progress_callback(i + 1, total)

    return points


def best_sigma(points: list[SigmaScanPoint]) -> SigmaScanPoint | None:
    """The scan point with the lowest reflectance RMSE, or None if the scan is empty."""
    valid = [p for p in points if np.isfinite(p.rmse)]
    return min(valid, key=lambda p: p.rmse) if valid else None


def degeneracy_span(points: list[SigmaScanPoint], rmse_tolerance: float = 0.05):
    """
    Range of sigma and absorber thickness that fit the reflectance essentially as
    well as the best point, within a relative RMSE tolerance (default 5%).

    A wide span is the honest answer to "what is the roughness": the measurement
    does not distinguish those values. Returns (sigma_lo, sigma_hi, d_lo, d_hi)
    or None for an empty scan.
    """
    best = best_sigma(points)
    if best is None:
        return None
    threshold = best.rmse * (1 + rmse_tolerance)
    within = [p for p in points if np.isfinite(p.rmse) and p.rmse <= threshold]
    if not within:
        return None
    sigmas = [p.sigma for p in within]
    thicknesses = [p.absorber_thickness_nm for p in within]
    return min(sigmas), max(sigmas), min(thicknesses), max(thicknesses)


# ---------------------------------------------------------------------------
# How large sigma is allowed to be
# ---------------------------------------------------------------------------
#
# The correction in physics.apply_roughness is the scalar (Kirchhoff) result,
#
#     roughAtt = (2 pi sigma / lam)^2 / (1 + (2 pi Lc / lam)^2)
#     fR = exp(-4 n_inc^2 roughAtt),   fT = exp(-(n_trans - n_inc)^2 roughAtt)
#
# an exponential damping of the specular beam with the light taken out of it
# moved into a diffuse channel. That form is an approximation with a stated
# domain, and until now nothing in this program said where the domain ends: the
# spin box accepted 0 to 1000 nm, and 1000 nm of RMS roughness on a 500 nm film
# is not a rough film, it is not a film. Three separate things bound sigma, they
# bind at very different values, and which one bites depends on the stack.
#
# **The surface has to be optically smooth.** The exponential above is the first
# term of an expansion in the phase excursion the surface imposes, 4 pi n sigma
# cos(theta) / lam at normal incidence. Once that reaches about one radian the
# expansion is no longer the thing being expanded, and the single-scattering
# result over-predicts how much leaves the specular beam. Writing the condition
# as one radian gives sigma <= lam / (4 pi n). At 300 nm into a perovskite of
# n = 2.5 that is 9.5 nm, which is less roughness than many real perovskite
# films have: the honest reading is not that the film is wrong but that this
# correction describes it only in the red, and the wavelength where it starts
# to is worth reporting on its own. That is `valid_above_nm`.
#
# **The facets have to be shallow.** The Kirchhoff approximation replaces the
# surface at each point by its tangent plane, which needs the surface to turn
# slowly on the scale of a wavelength. For a Gaussian autocorrelation of height
# sigma and correlation length Lc the RMS slope is sqrt(2) sigma / Lc, and the
# tangent-plane treatment is usually taken to hold to an RMS slope of about 0.2,
# an 11 degree facet. So sigma <= 0.2 Lc / sqrt(2) = 0.14 Lc. With the default
# Lc of 50 nm that is 7 nm, and it is very often the binding one. It is also the
# limit a user is least likely to think of, because Lc sits in a different field
# from sigma and looks like a detail of the correlation model rather than a
# constraint on the height.
#
# **And the roughness has to fit inside the film.** A boundary with RMS height
# sigma excursions of +-3 sigma into a layer of thickness d needs 3 sigma < d or
# the layer has holes in it. Where the same layer also carries a thickness
# spread, that spread has already taken 3 sigma_d of the same budget, and the
# two have to share: 3 (sigma_r + sigma_d) <= d. They are different physics,
# roughness scatters and a spread averages, but they are cut out of one
# thickness.
#
# Nothing here is a hard refusal. A user exploring a landscape has every reason
# to run sigma past these, and the scan in this module exists to be run over a
# range. What they are is the default bracket for a fit and the number a warning
# quotes, which is the difference between a bound and a wall.

#: RMS slope at which the tangent-plane approximation is taken to stop. 0.2 is
#: an 11 degree facet. Quoted between 0.2 and 0.3 in the scattering literature;
#: the lower end is used here because this correction is single-scatter and has
#: no shadowing term at all.
MAX_RMS_SLOPE = 0.20

#: Phase excursion, in radians, at which the smooth-surface expansion is taken
#: to stop. One radian is the usual informal statement of the Rayleigh criterion.
MAX_PHASE_RAD = 1.0

#: How many standard deviations of a height distribution have to fit inside the
#: film. Matches the truncation used by ThicknessSpread.
SIGMA_CLEARANCE = 3.0


@dataclass
class SigmaLimit:
    """The largest roughness sigma the scalar correction can describe here."""
    smoothness_nm: float        # lam_min / (4 pi n)
    slope_nm: float             # MAX_RMS_SLOPE * Lc / sqrt(2)
    geometry_nm: float          # what is left of the film after the spread
    limit_nm: float             # the smallest of the three
    binding: str                # "smoothness" | "slope" | "geometry"
    valid_above_nm: float       # where the smoothness condition starts to hold
                                # for the sigma actually set, nan if none set

    @property
    def reason(self) -> str:
        return {
            "smoothness": (f"the surface stops being optically smooth above "
                           f"{self.smoothness_nm:.1f} nm at the blue end of the "
                           f"fit window"),
            "slope": (f"the facets get too steep for the tangent-plane "
                      f"treatment above {self.slope_nm:.1f} nm at this "
                      f"correlation length"),
            "geometry": (f"the roughness stops fitting inside the film above "
                         f"{self.geometry_nm:.1f} nm"),
        }[self.binding]


def sigma_limit(
    lam_min_nm: float,
    n_at_interface: float,
    Lc_nm: float,
    layer_thickness_nm: float,
    spread_sigma_nm: float = 0.0,
    sigma_nm: float = float("nan"),
) -> SigmaLimit:
    """
    The three bounds on an interface roughness, and which of them bites.

    `n_at_interface` is the larger of the two refractive indices at the boundary,
    since it is the one that sets the phase excursion. `layer_thickness_nm` is
    the thinner of the two layers the interface separates. `spread_sigma_nm` is
    a thickness spread already applied to that layer, which eats into the same
    thickness budget. `sigma_nm`, when given, is the value actually set, and is
    used only to report the wavelength above which it is describable.
    """
    n = max(float(n_at_interface), 1.0)
    smoothness = MAX_PHASE_RAD * float(lam_min_nm) / (4.0 * np.pi * n)
    slope = MAX_RMS_SLOPE * float(Lc_nm) / np.sqrt(2.0)
    room = float(layer_thickness_nm) / SIGMA_CLEARANCE - float(spread_sigma_nm)
    geometry = max(room, 0.0)

    options = {"smoothness": smoothness, "slope": slope, "geometry": geometry}
    binding = min(options, key=options.get)
    valid_above = (4.0 * np.pi * n * float(sigma_nm) / MAX_PHASE_RAD
                   if np.isfinite(sigma_nm) and sigma_nm > 0 else float("nan"))
    return SigmaLimit(smoothness_nm=smoothness, slope_nm=slope,
                      geometry_nm=geometry, limit_nm=options[binding],
                      binding=binding, valid_above_nm=valid_above)


# ---------------------------------------------------------------------------
# What the neighboring layers allow, and what "conformal" changes
# ---------------------------------------------------------------------------
#
# 2026-11-12, Herman: "we set the rugosity of 50 nm to ITO, and the HTL and
# perovskite layers on top have thickness of 10 and 40 nm each ... I could set a
# rugosity of 5000 nm and it will still calculate."
#
# What the optical model does is unchanged and worth stating where the cap is
# computed: ONE interface is rough, every other interface is flat, and every
# layer keeps the thickness typed for it. The roughness is not carried to the
# interfaces above or below. So the model as it stands describes a layer that
# PLANARISES the rough surface under it, and that is only possible while the
# layer is thicker than the roughness it buries. Hence the cap, a hard one:
#
#   not conformal  sigma <= the thinner of the two layers at the interface.
#   conformal      the thinner of the two is a coating that follows the surface
#                  (a self-assembled monolayer on rough ITO), so its own
#                  thickness does not bound sigma. The roughness then arrives
#                  at the coating's far side, where the next layer has to bury
#                  it, so sigma <= the thinner of the coated layer and the
#                  layer beyond the coating.
#
# The tick changes this cap and nothing else. The scattering factors are still
# those of the one interface with its own two refractive indices; carrying the
# roughness optically through a conformal coating is not implemented.


def roughness_cap(thicknesses, k_interface, conformal: bool = False):
    """
    (cap in nm, the sentence that explains it) for the RMS roughness of the
    interface between layers k_interface and k_interface + 1.

    A thickness of zero or less is a semi-infinite medium (the ambient, the
    exit medium) and bounds nothing. inf when nothing bounds sigma.
    """
    d = [float(v) for v in thicknesses]
    n = len(d)
    if k_interface is None or not (0 <= k_interface < n - 1):
        return float("inf"), ""

    def film(i):
        return d[i] if 0 <= i < n and d[i] > 0 else float("inf")

    lower, upper = k_interface, k_interface + 1
    if not conformal:
        cap = min(film(lower), film(upper))
        if not np.isfinite(cap):
            return cap, ""
        which = lower if film(lower) <= film(upper) else upper
        return cap, (f"σ cannot exceed {cap:.0f} nm, the thickness of layer "
                     f"[{which}]: a layer that is not conformal has to bury the "
                     f"roughness, so it cannot be thinner than it.")
    coat, base, beyond = ((upper, lower, upper + 1) if film(upper) <= film(lower)
                          else (lower, upper, lower - 1))
    cap = min(film(base), film(beyond))
    if not np.isfinite(cap):
        return cap, (f"Layer [{coat}] is taken as conformal and nothing else "
                     f"bounds σ here.")
    which = base if film(base) <= film(beyond) else beyond
    return cap, (f"Layer [{coat}] is taken as conformal, so it does not bound σ. "
                 f"The roughness reaches its far side, and σ cannot exceed "
                 f"{cap:.0f} nm, the thickness of layer [{which}].")


CONFORMAL_TIP = (
    "Tick when the thinner layer at the rough interface follows the surface "
    "under it, as a self-assembled monolayer (MeO-2PACz) does on rough ITO. "
    "Leave unticked for a layer that levels it, as PTAA does: its top is close "
    "to flat, so it must be thicker than the roughness and σ is capped at its "
    "thickness.\n\n"
    "The optical model has one rough interface. Every other interface is flat "
    "and each layer keeps its thickness, so the roughness is not carried to the "
    "layers above. This tick changes the largest σ that can be entered, not the "
    "scattering calculation.")

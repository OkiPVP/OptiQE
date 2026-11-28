"""
Fit routine: adjusts up to MAX_FIT_LAYERS layer thicknesses to minimize
sum-of-squared residuals against imported experimental R and/or T data.

Port of objective[]/ExecuteFit[] (notebook lines 4523-4687), using
scipy.optimize.minimize (L-BFGS-B, bounds-constrained) in place of Mathematica's
FindMinimum.

Fixes a bug present in the source: the original objective's errT term evaluates
interpR[TexpLambda] instead of interpT[TexpLambda] (line 4595), so any fit that
used transmittance data was corrupted. This port uses interpT.

Two things about the starting point are worth stating, because they decide whether
repeating a fit gives the same answer.

The source starts from the midpoint of each bound interval, and this port did too.
That makes the answer depend on how wide the bracket is rather than only on where
the optimum is, which is surprising, and it means the current thickness, the one
number the user has actually chosen, is ignored. The default is now the current
thickness, clipped into the bracket, so the bracket says where to search and the
thickness says where to start. Pass start_from_current=False to reproduce a result
from an earlier version.

A fit that stops on a bound is reported rather than returned silently. It means
the bracket, not the data, set the answer, and it is the condition under which
re-running a fit used to walk: see the note on the fit dialog's bracket handling.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
from .measurement_error import SIGMA_MIN, reduced_chi2
from scipy.optimize import minimize

from .stack import run_tmm

# How many thicknesses may be fitted at once.
#
# The source tool's FitDialog allowed two, and this port kept that number for
# years without ever writing down why. There is no numerical reason for it: the
# objective takes any number of free thicknesses and L-BFGS-B does not care. The
# reason is physical, and it is a warning rather than a wall. R and T are two
# smooth curves; every extra thickness buys another way to reproduce them, and
# past two or three the answer stops being determined by the data and starts
# being determined by the starting point. Three is the cap because a device with
# a window, an absorber and a back contact of unknown thickness is a real case,
# and four is where the fits stopped being reproducible on the bundled devices.
#
# Use the cost landscape before believing a three-layer fit.
MAX_FIT_LAYERS = 3


@dataclass
class ExperimentalData:
    lam: np.ndarray
    values: np.ndarray
    #: standard deviation between repeat measurements at each wavelength, when
    #: more than one file was averaged into `values`. Empty for a single file.
    #: Carried rather than used by the fit: it is what the residual should be
    #: read against, and the caller reports it.
    spread: np.ndarray | None = None
    #: how many files were averaged
    repeats: int = 1


@dataclass
class FitConfig:
    fit_layer_indices: list[int]        # 0-indexed positions into `thicknesses`
    bounds: list[tuple[float, float]]   # (min, max) nm, one per fit_layer_indices entry
    use_R: bool = True
    use_T: bool = False
    Rexp: ExperimentalData | None = None
    Texp: ExperimentalData | None = None
    roughness_mode: bool = False
    sigma: float = 0.0
    k_interface: int | None = None
    Lc: float = 50.0
    # Which quantity the measured spectra actually are. An integrating sphere
    # collects the hemispherical total; a detector at the mirror angle collects
    # the specular part alone. With a rough interface the model's total and its
    # specular part differ, and fitting one against the other is a like-for-unlike
    # comparison that silently biases sigma. Both default to True because that is
    # what the model returned before the distinction existed, and because with no
    # roughness the two are identical anyway.
    r_hemispherical: bool = True
    t_hemispherical: bool = True
    # A thickness spread on one layer. Held fixed through the fit unless
    # fit_spread is set, exactly as the roughness above it is.
    spread: object | None = None
    # Per-layer incoherent flags (5.4.7): an interior layer flagged True is
    # solved incoherently at every trial, like the thickness it sits at.
    incoherent: list | None = None

    # Search the whole bracket before descending into it.
    #
    # This is a correctness setting, not a refinement. A reflectance is
    # periodic in layer thickness: the fringes repeat every lambda/2n, so the
    # cost surface has one minimum per fringe order and a local optimizer
    # returns whichever order it was started nearest. Measured on the bundled
    # perovskite stack over a 350 to 1000 nm bracket, the absorber has five
    # minima, at 361, 515, 659, 824 and 978 nm, with costs 1.73, 2.95, 3.72,
    # 4.20 and 4.57. Starting at the nominal 710 nm, the shipping fit returned
    # 358 nm from one starting point and 663 nm from another, both converged,
    # both reported without qualification.
    #
    # Differential evolution over the bracket finds the lowest of them in about
    # three seconds and the local fit then polishes it, so the answer stops
    # depending on what was in the thickness box. Seeded, so two runs of the
    # same fit agree.
    #
    # Off by default, deliberately. Turning it on changes fitted thicknesses
    # that earlier versions reported, and a tool whose numbers move under the
    # user when it updates is worse than one that needs a box ticked. The
    # thickness in the box is also information: a film whose nominal thickness
    # is known to a fringe order does not need the bracket searched, and
    # searching it anyway spends three seconds to rediscover what the user
    # already typed. Tick "Search the whole bracket" when the starting
    # thickness is a guess rather than a measurement.
    global_search: bool = False
    global_seed: int = 20260922

    # Measurement errors, as tmm.measurement_error.MeasurementError. With both
    # unset the fit is exactly what it always was. With every dataset in use
    # carrying one, each residual is divided by its own sigma and the cost is
    # chi-square. A dataset in use without one turns weighting off for the
    # whole fit: an unweighted residual has units and a weighted one does not,
    # and adding the two would let whichever happened to be larger decide.
    r_error: object | None = None
    t_error: object | None = None

    # An absorbance spectrum as a third dataset (2026-10-26). `a_kind` says what
    # the file holds: "absorptance" is A = 1 - R - T, the fraction absorbed, as
    # an integrating sphere gives it; "od" is the optical density -log10 T of a
    # plain UV-vis spectrometer; "od_corrected" is -log10[T / (1 - R)], an
    # optical density corrected for the reflection loss. The model is put in the
    # same form before it is compared, so an OD is never read as a fraction.
    use_A: bool = False
    Aexp: ExperimentalData | None = None
    a_kind: str = "absorptance"
    a_error: object | None = None

    def _in_use(self):
        """(name, data, error) for every dataset this fit reads."""
        out = []
        if self.use_R and self.Rexp is not None:
            out.append(("R", self.Rexp, self.r_error))
        if self.use_T and self.Texp is not None:
            out.append(("T", self.Texp, self.t_error))
        if self.use_A and self.Aexp is not None:
            out.append(("A", self.Aexp, self.a_error))
        return out

    @property
    def weighted(self) -> bool:
        used = self._in_use()
        return bool(used) and all(
            err is not None and getattr(err, "enabled", False)
            for _, _, err in used)

    def chi2_scale(self) -> float:
        """
        The constant the weighted cost is multiplied by while it is minimized.

        Chi-square divides every squared residual by sigma squared, so a 3 %
        error on a reflectance of 0.05 makes it about a million times larger
        than the plain sum of squares on the same data. The minimum is in the
        same place, but L-BFGS-B's first step is not: with no curvature known
        yet it moves by the size of the gradient, and a gradient a million
        times larger sent the fit straight to the end of the thickness bracket.
        On a CsPbI3 stack started at 290 nm it stopped at 449 nm with a 3 %
        error and at 324 nm without one, true 320 nm.

        Multiplying by 1 / mean(1 / sigma^2) puts the weights at an average of
        one, so the weighted cost is on the same scale as the unweighted one,
        and a constant sigma gives back the unweighted cost exactly. A constant
        moves no minimum; chi-square itself is still what is reported.
        """
        inv = [1.0 / np.maximum(err.sigma(data.values), SIGMA_MIN) ** 2
               for _, data, err in self._in_use()]
        if not inv:
            return 1.0
        mean_inv = float(np.mean(np.concatenate(inv)))
        return 1.0 / mean_inv if mean_inv > 0 else 1.0

    def weight_note(self) -> str:
        """Why a fit with errors entered still ran unweighted, if it did."""
        used = self._in_use()
        have = [name for name, _, err in used
                if err is not None and getattr(err, "enabled", False)]
        missing = [name for name, _, err in used
                   if not (err is not None and getattr(err, "enabled", False))]
        if have and missing:
            return (f"an error is set for {', '.join(have)} but not for "
                    f"{', '.join(missing)}, so the fit ran unweighted: weighted "
                    f"and unweighted residuals cannot be added")
        return ""

    # --- sigma and the spread as fitted parameters -------------------------
    #
    # Off by default, and the default is the recommendation. sigma_d, the
    # roughness and the layer thicknesses all trade against one another in a
    # specular reflectance: they are not merely correlated, they move the
    # fringes in similar ways, so an optimizer handed all three finds a valley
    # rather than a point and reports one arbitrary spot in it as an answer.
    # That is why this module shipped with both held fixed and why scan_sigma
    # in tmm.roughness exists.
    #
    # They are offered anyway because holding a parameter fixed is not free
    # either: a sigma set by hand is an assertion, and a fit that has to absorb
    # a wrong one puts the error into the thickness. The guard is not to refuse
    # the fit but to make the valley visible, so the caller is expected to
    # report the correlation alongside the answer and the GUI caps how many of
    # the three can float at once.
    #
    # The extra parameters are appended after the layer thicknesses, so with
    # both flags off the parameter vector, the starting point and the bounds
    # are exactly what they were and the fit returns the same numbers.
    fit_sigma: bool = False
    sigma_bounds: tuple = (0.0, 50.0)
    fit_spread: bool = False
    spread_bounds: tuple = (0.0, 50.0)

    @property
    def n_extra(self) -> int:
        return int(self.fit_sigma) + int(self.fit_spread)

    @property
    def extra_keys(self) -> list:
        """Names of the appended parameters, in the order they are packed."""
        keys = []
        if self.fit_sigma:
            keys.append("sigma")
        if self.fit_spread:
            keys.append("spread")
        return keys

    @property
    def extra_bounds(self) -> list:
        bounds = []
        if self.fit_sigma:
            bounds.append(tuple(self.sigma_bounds))
        if self.fit_spread:
            bounds.append(tuple(self.spread_bounds))
        return bounds


@dataclass
class FitResult:
    fitted_thicknesses: dict[int, float]  # layer index -> fitted value, nm
    cost: float
    success: bool
    message: str
    R_at_fit: np.ndarray
    T_at_fit: np.ndarray
    lam: np.ndarray
    at_bound: dict = field(default_factory=dict)   # layer index -> "min" | "max"
    x0: dict = field(default_factory=dict)         # layer index -> starting value, nm
    #: Set only when the roughness or the thickness spread was floated. None
    #: means the parameter was held at whatever the caller set, which is the
    #: default and stays the recommendation.
    fitted_sigma: float | None = None
    fitted_spread_nm: float | None = None
    #: "sigma" | "spread" -> "min" | "max", the same bracket flag as at_bound.
    #: Kept in its own dict because at_bound is indexed by layer number and
    #: bound_warning looks names up by it.
    extra_at_bound: dict = field(default_factory=dict)
    #: The other fringe orders the global search found and rejected, as
    #: (thicknesses tuple, cost), lowest cost first, excluding the winner.
    #: A reflectance is periodic in thickness, so these are the answers the
    #: same measurement also admits, and the ratio of their costs to the best
    #: is how strongly the data prefers the one reported.
    alternatives: list = field(default_factory=list)
    #: True when the reported answer came from a search of the whole bracket
    #: rather than a descent from the starting value.
    searched_globally: bool = False
    #: Set when the fit was weighted by measurement errors: cost is then
    #: chi-square and this is chi-square per degree of freedom, about 1 when
    #: the model fits within the stated errors.
    weighted: bool = False
    chi2_reduced: float = float("nan")
    #: Why errors were entered and the fit still ran unweighted, if it did.
    weight_note: str = ""
    #: One-sigma statistical error of each fitted parameter, keyed like the
    #: parameters (layer index, "sigma", "spread"). With errors entered it is
    #: the error they imply; stat_errors_scaled multiplies it by
    #: sqrt(chi2/dof) for a model that does not fit within them. Without
    #: errors both come from the scatter of the residuals. See
    #: statistical_errors.
    stat_errors: dict = field(default_factory=dict)
    stat_errors_scaled: dict = field(default_factory=dict)
    stat_basis: str = ""
    #: The model in the form of the absorbance file (see FitConfig.a_kind),
    #: when one was fitted.
    A_at_fit: np.ndarray | None = None

    @property
    def bound_limited(self) -> bool:
        """Whether any fitted layer stopped on its bracket instead of on a minimum."""
        return bool(self.at_bound)

    def bound_warning(self, names: list | None = None) -> str:
        """One sentence naming the layers whose answer came from the bracket."""
        if not self.at_bound:
            return ""
        parts = []
        for idx, side in sorted(self.at_bound.items()):
            label = f"[{idx}] {names[idx]}" if names and idx < len(names) else f"layer [{idx}]"
            parts.append(f"{label} at its {side}imum")
        return (f"Stopped on a bracket: {', '.join(parts)}. The bracket set that "
                f"value, not the data, so widen it if the thickness is plausible or "
                f"treat the layer as undetermined by this measurement if it is not.")


def _trim(lam: np.ndarray, values: np.ndarray, lam_min: float, lam_max: float):
    mask = (lam >= lam_min) & (lam <= lam_max)
    return lam[mask], values[mask]


def unpack(trial_values: np.ndarray, fit_layer_indices: list[int], cfg: FitConfig):
    """Split the parameter vector into thicknesses and the appended extras.

    Returns (layer_values, {"sigma": v, "spread": v}). The extras dict carries
    only the keys actually being fitted, so a caller can fall back to the fixed
    value with a plain `.get(key, fixed)`.
    """
    n_layers = len(fit_layer_indices)
    layer_values = np.asarray(trial_values[:n_layers], dtype=float)
    extras = {key: float(v) for key, v in
              zip(cfg.extra_keys, np.asarray(trial_values[n_layers:], dtype=float))}
    return layer_values, extras


def solve_trial(
    trial_values: np.ndarray,
    base_thicknesses: np.ndarray,
    fit_layer_indices: list[int],
    n: np.ndarray,
    lam: np.ndarray,
    cfg: FitConfig,
    n0: float = 1.0,
    is_front_glass: bool = True,
    d_front_nm: float = 0.0,
):
    """Run the stack once at one point of the parameter vector.

    Factored out of `objective` so that the final solve in `run_fit` is produced
    by the same code as every trial solve. When they were written twice the two
    drifted apart: a curve plotted from a solve that did not carry the spread
    shows sharper fringes than the fit was ever comparing against, and the fit
    looks worse than it is.
    """
    layer_values, extras = unpack(trial_values, fit_layer_indices, cfg)
    ths = base_thicknesses.copy()
    for idx, val in zip(fit_layer_indices, layer_values):
        ths[idx] = val

    sigma = extras.get("sigma", cfg.sigma)
    solve = dict(
        n0=n0,
        is_front_glass=is_front_glass,
        d_front_nm=d_front_nm,
        sigma=sigma if cfg.roughness_mode else 0.0,
        k_interface=cfg.k_interface if cfg.roughness_mode else None,
        Lc=cfg.Lc,
        compute_profile=False,
        incoherent=cfg.incoherent,
    )

    spread = cfg.spread
    if spread is not None and "spread" in extras:
        # A new object per trial rather than mutating the caller's: the dialog
        # keeps the one it was handed and reads it back after the fit, and a
        # spread quietly left at the last trial value is a wrong number
        # reported as the setting that produced the answer.
        spread = replace(spread, sigma_nm=extras["spread"])

    if spread is not None and getattr(spread, "active", False):
        # Averaged over the spread at every trial thickness. The mean of the
        # distribution is whatever the optimizer is currently trying, which is
        # what makes this a fit of the mean thickness of an uneven film rather
        # than of a single-valued one.
        from .thickness_average import run_tmm_thickness_averaged
        return run_tmm_thickness_averaged(n, ths, lam, spread, **solve).result
    return run_tmm(n, ths, lam, **solve)


A_KINDS = {
    "absorptance": "A = 1 - R - T",
    "od": "OD = -log10 T",
    "od_corrected": "OD = -log10[T / (1 - R)]",
}


def absorbance_model(result, kind: str, r_hemispherical=True, t_hemispherical=True):
    """The solved stack in the form an absorbance file of `kind` holds."""
    R = result.reflectance(r_hemispherical)
    T = result.transmittance(t_hemispherical)
    if kind == "absorptance":
        return 1.0 - result.R - result.T
    if kind == "od":
        return -np.log10(np.maximum(T, 1e-12))
    if kind == "od_corrected":
        return -np.log10(np.maximum(T, 1e-12) / np.maximum(1.0 - R, 1e-12))
    raise ValueError(f"unknown absorbance kind {kind!r}")


def _models(result, cfg):
    """(name, data, error, model on lam) for every dataset in use, R then T then A."""
    out = []
    for name, data, err in cfg._in_use():
        if name == "R":
            model = result.reflectance(cfg.r_hemispherical)
        elif name == "T":
            model = result.transmittance(cfg.t_hemispherical)
        else:
            model = absorbance_model(result, cfg.a_kind, cfg.r_hemispherical,
                                     cfg.t_hemispherical)
        out.append((name, data, err, model))
    return out


def objective(
    trial_values: np.ndarray,
    base_thicknesses: np.ndarray,
    fit_layer_indices: list[int],
    n: np.ndarray,
    lam: np.ndarray,
    cfg: FitConfig,
    n0: float = 1.0,
    is_front_glass: bool = True,
    d_front_nm: float = 0.0,
) -> float:
    result = solve_trial(trial_values, base_thicknesses, fit_layer_indices,
                         n, lam, cfg, n0, is_front_glass, d_front_nm)

    # Weighted: chi-square, each residual in units of its own measurement
    # error. The per-dataset count normalization below is not applied here,
    # because the sigmas already say how much each point is worth and a
    # sparsely sampled T with small errors should count for what it is.
    models = _models(result, cfg)
    if cfg.weighted:
        chi2 = 0.0
        for _, data, err, model in models:
            sigma = err.sigma(data.values)
            chi2 += float((((np.interp(data.lam, lam, model) - data.values) / sigma) ** 2).sum())
        # scaled to the unweighted size for the optimizer; see chi2_scale
        return chi2 * cfg.chi2_scale()

    terms = [((np.interp(data.lam, lam, model) - data.values) ** 2, data.lam.size)
             for _, data, _, model in models]
    if not terms:
        return 0.0

    # One dataset: a plain sum of squares, exactly as before. Rescaling it would
    # be harmless in principle, since the minimum of S and of S/N sit in the same
    # place, but L-BFGS-B stops on absolute changes in the objective, so dividing
    # by a hundred-odd points would move where it decides it has converged and
    # quietly change fitted thicknesses that are already reported.
    if len(terms) == 1:
        return float(terms[0][0].sum())

    # Both: each dataset carries the same total weight regardless of how densely
    # it was sampled. Without this a 120-point R and a 20-point T would be
    # combined six to one, and the fit would be an R fit with a rumor of T in it.
    # The reference count is the first dataset's, so an R-and-T fit stays on the
    # same numerical scale as the R-only fit it is compared against.
    reference = terms[0][1]
    return float(sum(sq.sum() * (reference / max(n_points, 1)) for sq, n_points in terms))


def residual_vector(trial_values, base_thicknesses, fit_layer_indices, n, lam,
                    cfg: FitConfig, n0=1.0, is_front_glass=True, d_front_nm=0.0):
    """
    The residuals whose sum of squares the fit minimizes, one per point.

    Weighted, each is (model - measured) / sigma and the sum of squares is the
    chi-square. Unweighted, the plain difference, with an R and T fit giving
    each dataset the same total weight exactly as objective() does. Used for the
    statistical errors of the fitted parameters, which need the individual
    residuals and not only their sum.
    """
    result = solve_trial(trial_values, base_thicknesses, fit_layer_indices,
                         n, lam, cfg, n0, is_front_glass, d_front_nm)
    parts = []
    used = _models(result, cfg)
    reference = used[0][1].lam.size if used else 1
    for _, data, err, model in used:
        diff = np.interp(data.lam, lam, model) - data.values
        if cfg.weighted:
            parts.append(diff / np.maximum(err.sigma(data.values), SIGMA_MIN))
        elif len(used) == 1:
            parts.append(diff)
        else:
            parts.append(diff * np.sqrt(reference / max(data.lam.size, 1)))
    return np.concatenate(parts) if parts else np.zeros(0)


def statistical_errors(x, base_thicknesses, cfg: FitConfig, n, lam, n0=1.0,
                       is_front_glass=True, d_front_nm=0.0):
    """
    One-sigma statistical error of every fitted parameter, from the curvature
    of the cost at the answer.

    J is the derivative of the residuals with respect to the parameters, by
    central differences, and the covariance is (J^T J)^-1:

      weighted     the residuals are already in units of the stated errors,
                   so this is the error those measurement errors imply, and
                   it grows tenfold when the errors do. Returned also scaled
                   by sqrt(chi2/dof), the version to quote when the model does
                   not fit within the stated errors.
      unweighted   multiplied by s^2 = sum(r^2) / (N - p), the scatter of the
                   residuals standing in for the errors nobody entered.

    Only the statistical part: nothing here knows about an error in the
    optical constants, which tmm.uncertainty propagates separately.

    Returns (errors, scaled, basis): dicts keyed like the fitted parameters
    (layer index, "sigma", "spread"), and a few words saying what the errors
    rest on.
    """
    x = np.asarray(x, dtype=float)
    args = (base_thicknesses, cfg.fit_layer_indices, n, lam, cfg, n0,
            is_front_glass, d_front_nm)
    r0 = residual_vector(x, *args)
    keys = list(cfg.fit_layer_indices) + list(cfg.extra_keys)
    if r0.size <= x.size:
        return {}, {}, "too few points"
    J = np.empty((r0.size, x.size))
    for j in range(x.size):
        h = max(1e-4 * abs(x[j]), 1e-3)
        up, dn = x.copy(), x.copy()
        up[j] += h
        dn[j] -= h
        J[:, j] = (residual_vector(up, *args) - residual_vector(dn, *args)) / (2 * h)
    try:
        _, sv, VT = np.linalg.svd(J, full_matrices=False)
    except np.linalg.LinAlgError:
        return {}, {}, "undetermined"
    keep = sv > 1e-10 * sv[0] if sv.size and sv[0] > 0 else np.zeros_like(sv, dtype=bool)
    if not keep.any():
        return {}, {}, "undetermined"
    cov = (VT[keep].T / sv[keep] ** 2) @ VT[keep]
    dof = max(r0.size - x.size, 1)
    ss = float(np.sum(r0 ** 2))
    if cfg.weighted:
        sd = np.sqrt(np.diag(cov))
        scaled = sd * np.sqrt(ss / dof)
        basis = "from the stated measurement errors"
    else:
        sd = np.sqrt(np.diag(cov) * ss / dof)
        scaled = sd
        basis = "from the scatter of the residuals (no errors entered)"
    # a direction the data does not constrain has no error to quote
    sd = np.where(np.isfinite(sd), sd, np.inf)
    scaled = np.where(np.isfinite(scaled), scaled, np.inf)
    return (dict(zip(keys, map(float, sd))), dict(zip(keys, map(float, scaled))), basis)


#: Cost ratio under which a second fringe order is worth naming. A surface
#: with a clear winner has its next best an order of magnitude worse; one
#: where the second order costs 1.7 times the first is a measurement that
#: does not determine the thickness, and saying so is the point of keeping
#: them.
ALTERNATIVE_RATIO = 10.0

#: Within this factor of the best cost, a point is the same minimum rather
#: than a rival to it. See _distinct_basins.
SAME_BASIN_RATIO = 1.10


def _search_orders(objective_fn, *, args, bounds, seed):
    """Best point in the whole bracket, and the other basins found on the way.

    Returns (x0, alternatives) or None if the search failed. `alternatives`
    holds (thicknesses, cost) for every other local minimum within
    ALTERNATIVE_RATIO of the best, worst last, which is what turns "the
    thickness is 358 nm" into "the thickness is 358 nm, and 515 nm fits
    1.7 times worse".

    Differential evolution rather than a grid, because the cost of a grid
    fine enough to resolve a fringe grows as the power of the number of
    layers fitted. Seeded and with polish off: the local fit that follows is
    the polish, and it knows about the staged sigma and spread handling that
    scipy does not.
    """
    from scipy.optimize import differential_evolution

    seen = []

    def cost(x):
        value = float(objective_fn(np.asarray(x, dtype=float), *args))
        seen.append((tuple(float(v) for v in x), value))
        return value

    try:
        sol = differential_evolution(
            cost, bounds, seed=seed, tol=1e-8, polish=False,
            maxiter=200, popsize=15, init="sobol")
    except Exception:
        return None
    if not np.all(np.isfinite(sol.x)):
        return None

    best_cost = float(sol.fun)
    alternatives = _distinct_basins(objective_fn, args, seen, sol.x, best_cost,
                                    bounds)
    return np.asarray(sol.x, dtype=float), alternatives


def _distinct_basins(objective_fn, args, seen, winner, best_cost, bounds,
                     max_kept: int = 4):
    """The other minima the surface has, not the other points the search saw.

    The distinction matters and cost an attempt to get right. Differential
    evolution samples the surface; its cheap points after the winner are
    mostly the winning basin seen sideways or a little way up its wall, and
    clustering them by position reports the same minimum four times. So the
    candidates are spread out geometrically, each is polished down to the
    minimum it belongs to, and only then are they compared. What comes back
    is a list of genuine local minima, which on a reflectance means the
    other fringe orders: the thicknesses the same measurement also admits,
    with how much worse each one fits.
    """
    from scipy.optimize import minimize

    if not seen or not np.isfinite(best_cost):
        return []
    spans = np.array([max(hi - lo, 1e-9) for lo, hi in bounds], dtype=float)
    winner = np.asarray(winner, dtype=float)

    # seeds: the cheapest samples, thinned so no two start in the same place
    seeds = []
    for point, value in sorted(seen, key=lambda pair: pair[1]):
        if not np.isfinite(value):
            continue
        x = np.asarray(point, dtype=float)
        if any(np.all(np.abs(x - other) / spans < 0.12)
               for other in seeds + [winner]):
            continue
        seeds.append(x)
        if len(seeds) >= 12:
            break

    ceiling = best_cost * ALTERNATIVE_RATIO if best_cost > 0 else float("inf")
    minima = [winner]
    out = []
    for seed in seeds:
        try:
            sol = minimize(objective_fn, seed, args=args, method="L-BFGS-B",
                           bounds=bounds)
        except Exception:
            continue
        x, value = np.asarray(sol.x, dtype=float), float(sol.fun)
        if not np.isfinite(value) or value > ceiling:
            continue
        if any(np.all(np.abs(x - other) / spans < 0.03) for other in minima):
            continue
        minima.append(x)
        out.append((tuple(round(float(v)) for v in x), value))
    out.sort(key=lambda pair: pair[1])
    return out[:max_kept]


def run_fit(
    base_thicknesses: np.ndarray,
    n: np.ndarray,
    lam: np.ndarray,
    cfg: FitConfig,
    *,
    n0: float = 1.0,
    is_front_glass: bool = True,
    d_front_nm: float = 0.0,
    start_from_current: bool = True,
    bound_tol: float = 1e-6,
) -> FitResult:
    if not (1 <= len(cfg.fit_layer_indices) <= MAX_FIT_LAYERS):
        raise ValueError(
            f"Fit supports 1 to {MAX_FIT_LAYERS} layers, got "
            f"{len(cfg.fit_layer_indices)}. See MAX_FIT_LAYERS for why the cap "
            f"is where it is.")

    if start_from_current:
        x0 = np.array([
            float(np.clip(base_thicknesses[idx], lo, hi))
            for idx, (lo, hi) in zip(cfg.fit_layer_indices, cfg.bounds)
        ])
    else:
        x0 = np.array([(lo + hi) / 2 for lo, hi in cfg.bounds])

    # What the user set, kept for the report. The staging below moves where the
    # optimizer starts, which is an internal detail; "started from" in the
    # result should still name the thickness that was in the box.
    x0_reported = x0.copy()

    # Find the right fringe order before descending into it.
    #
    # Differential evolution over the thickness brackets, then everything below
    # runs exactly as it did, starting from what it found. The local fit is
    # still what produces the reported numbers; this only decides which basin
    # it lands in, which is the one thing a local method cannot decide for
    # itself on a periodic surface.
    alternatives = []
    searched_globally = False
    if cfg.global_search and len(cfg.fit_layer_indices) >= 1:
        found = _search_orders(objective, args=(base_thicknesses,
                                                cfg.fit_layer_indices, n, lam, cfg,
                                                n0, is_front_glass, d_front_nm),
                               bounds=list(cfg.bounds), seed=cfg.global_seed)
        if found is not None:
            x0, alternatives = found
            searched_globally = True

    # With an extra parameter free, the thicknesses are fitted on their own
    # first and the full fit starts from that answer.
    #
    # This is not a refinement, it is what makes the feature usable. The cost
    # surface in (thickness, sigma) has one minimum per fringe order, and
    # releasing sigma opens a path between them: on the synthetic stack in
    # tests/validate_sigma_fit.py, a fit started 50 nm below a 480 nm layer
    # finds 480.000 nm with sigma held and walks to 588 nm with sigma free,
    # landing in the next order at eight times the cost of the true minimum,
    # with sigma driven to zero to pay for it. The thickness-only fit is
    # better conditioned because it cannot make that trade, and its answer is
    # close enough to the joint minimum to start from.
    #
    # Deterministic, and deliberately so rather than a multi-start: the same
    # inputs have to give the same answer twice, which is the same reason the
    # brackets are not recentred after a fit.
    if cfg.n_extra:
        stage_cfg = replace(cfg, fit_sigma=False, fit_spread=False)
        stage = minimize(
            objective, x0,
            args=(base_thicknesses, cfg.fit_layer_indices, n, lam, stage_cfg,
                  n0, is_front_glass, d_front_nm),
            method="L-BFGS-B", bounds=list(cfg.bounds),
        )
        if stage.success or np.all(np.isfinite(stage.x)):
            x0 = np.asarray(stage.x, dtype=float)

    # The extras start from the values already set rather than from the middle
    # of their bracket, for the same reason the thicknesses do: the number in
    # the box is the user's estimate, and starting from it is what makes a
    # second run of the same fit return the same answer instead of walking.
    extra_start = []
    if cfg.fit_sigma:
        extra_start.append(float(np.clip(cfg.sigma, *cfg.sigma_bounds)))
    if cfg.fit_spread:
        current = float(getattr(cfg.spread, "sigma_nm", 0.0) or 0.0)
        extra_start.append(float(np.clip(current, *cfg.spread_bounds)))
    if extra_start:
        x0 = np.concatenate([x0, np.array(extra_start, dtype=float)])

    all_bounds = list(cfg.bounds) + cfg.extra_bounds

    res = minimize(
        objective,
        x0,
        args=(base_thicknesses, cfg.fit_layer_indices, n, lam, cfg, n0, is_front_glass, d_front_nm),
        method="L-BFGS-B",
        bounds=all_bounds,
    )

    layer_x, extras = unpack(res.x, cfg.fit_layer_indices, cfg)
    fitted = base_thicknesses.copy()
    for idx, val in zip(cfg.fit_layer_indices, layer_x):
        fitted[idx] = val

    # The curves the caller plots have to be the ones the objective was
    # minimizing, spread included, or the overlay shows sharper fringes than the
    # fit was ever comparing against and the fit looks worse than it is. Same
    # function as every trial solve, so the two cannot drift apart.
    final = solve_trial(res.x, base_thicknesses, cfg.fit_layer_indices,
                        n, lam, cfg, n0, is_front_glass, d_front_nm)

    # a value sitting on its bracket is not a minimum of anything; flag it so the
    # caller can say the bracket produced the number
    def _on_bound(val, lo, hi):
        span = max(hi - lo, 1e-12)
        if abs(val - lo) <= bound_tol * span + bound_tol:
            return "min"
        if abs(val - hi) <= bound_tol * span + bound_tol:
            return "max"
        return None

    try:
        stat = statistical_errors(res.x, base_thicknesses, cfg, n, lam, n0,
                                  is_front_glass, d_front_nm)
    except Exception:            # an error bar must never cost the fit itself
        stat = ({}, {}, "")

    at_bound = {}
    for idx, val, (lo, hi) in zip(cfg.fit_layer_indices, layer_x, cfg.bounds):
        side = _on_bound(val, lo, hi)
        if side:
            at_bound[idx] = side

    extra_at_bound = {}
    for key, (lo, hi) in zip(cfg.extra_keys, cfg.extra_bounds):
        side = _on_bound(extras[key], lo, hi)
        if side:
            extra_at_bound[key] = side

    return FitResult(
        fitted_thicknesses={idx: val for idx, val in zip(cfg.fit_layer_indices, layer_x)},
        # chi-square itself when weighted, as documented; the optimizer saw it
        # multiplied by chi2_scale
        cost=(float(res.fun) / cfg.chi2_scale() if cfg.weighted else res.fun),
        success=res.success,
        message=res.message,
        R_at_fit=final.R,
        T_at_fit=final.T,
        lam=lam,
        at_bound=at_bound,
        x0={idx: float(v) for idx, v in zip(cfg.fit_layer_indices, x0_reported)},
        fitted_sigma=extras.get("sigma"),
        fitted_spread_nm=extras.get("spread"),
        extra_at_bound=extra_at_bound,
        alternatives=([(p, c / cfg.chi2_scale()) for p, c in alternatives]
                      if cfg.weighted else alternatives),
        searched_globally=searched_globally,
        weighted=cfg.weighted,
        chi2_reduced=(reduced_chi2(float(res.fun) / cfg.chi2_scale(),
                                   sum(d.lam.size for _, d, _ in cfg._in_use()),
                                   len(res.x))
                      if cfg.weighted else float("nan")),
        weight_note=cfg.weight_note(),
        stat_errors=stat[0],
        stat_errors_scaled=stat[1],
        stat_basis=stat[2],
        A_at_fit=(absorbance_model(final, cfg.a_kind, cfg.r_hemispherical,
                                   cfg.t_hemispherical)
                  if cfg.use_A and cfg.Aexp is not None else None),
    )

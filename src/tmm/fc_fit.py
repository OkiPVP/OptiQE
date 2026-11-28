"""
Couples the analytical collection efficiency fC(x) to measured EQE, and fits it.

The link is the generation profile the TMM already computes:

    EQE(lambda) = integral over the absorber of  fC(x) * G(x, lambda) dx

so the model is compared against EQE directly. Two consequences worth stating.

First, no separate absorbed-fraction normalization is needed. Reflection, parasitic absorption in the
contacts, and interference are all carried explicitly by G, so the question of
whether to divide by (1-R-T), by Tf, or by both simply does not arise here. That
normalization belongs to the Taretto linear-limit analysis in tmm.collection,
which stays useful as a model-free starting guess.

Second, the Beer-Lambert assumption is gone. The fC(x) derivations care only
about where carriers are generated, not how, so feeding them the real
interference profile of a stack with a back reflector is strictly better than
alpha*exp(-alpha*x).

The integral is written as

    EQE(lambda) = A_active(lambda) * <fC>_G(lambda)

with <fC>_G the G-weighted mean of fC over the absorber. Written this way it is
independent of the integration step and is guaranteed to reproduce the tool's own
absorptance when fC == 1, which is the sanity check any coupling like this needs.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
from scipy.optimize import least_squares

from .fc_models import (AMBIPOLAR_MODELS, MODELS, NM_PER_CM, FCModel, eq20_invert,
                        fc0_and_slope, fc_from_pair, get_model)
from .measurement_error import iqe_sigma, reduced_chi2

MAX_FREE_PARAMS = 3

#: The pn model has three regions and carries twice as many parameters as the
#: single-layer ones, so the same cap would leave it under-determined by
#: construction. Raised for that model alone rather than for all of them,
#: because every extra free parameter in a two-group model buys degeneracy
#: rather than information.
MAX_FREE_PARAMS_PN = 4


def max_free_params(model_key: str) -> int:
    """How many parameters of this model may be fitted at once."""
    return MAX_FREE_PARAMS_PN if model_key == "pn_junction" else MAX_FREE_PARAMS


@dataclass
class FCConstraint:
    """
    fC(0) and fC'(0) from the strong-absorption analysis, used to constrain the
    fC(x) fit.

    The two numbers are exactly the intercept and slope of

        IQE ~= fC(0) + fC'(0) <x>

    and they are properties of the same fC(x) the model describes, so requiring
    the model to reproduce them enforces consistency between the transport
    model, the TMM generation profile and the linear-limit analysis. That is the
    point of the option.

    ABSCISSA. fc_prime_per_nm must come from the fit against <x>, the first
    moment of the generation profile, not against alpha^-1. The expansion above
    is exact to first order in <x>; alpha^-1 is the semi-infinite Beer-Lambert
    special case where <x> happens to equal 1/alpha, which a real stack with a
    back reflector does not satisfy.

    MODE.
      "weighted"  adds two residuals, each divided by its own measured sigma.
                  Statistically this is just two extra data points. It enforces
                  the constraint where the measurement is informative and
                  degrades gracefully where it is not, which matters because
                  fC'(0) is frequently unresolved: on the five bundled devices
                  its error bar exceeds its value for three of them.
      "hard"      solves for the parameters that reproduce the pair exactly.
                  Use when the pair is well resolved and the point is to reduce
                  the parameter count rather than to weigh evidence.

    A WARNING that belongs with the numbers rather than in a footnote. fC'(0) is
    the quantity that absorbs optical-constant calibration error: scaling the
    absorber k rescales the <x> axis, leaving the intercept alone and
    multiplying the slope by the same factor. A systematic error in the absorber
    k therefore propagates almost entirely into fC'(0), and from there into
    whatever the constraint determines.
    """
    fc0: float
    fc0_sigma: float
    fc_prime_per_nm: float
    fc_prime_sigma: float
    mode: str = "weighted"          # "weighted" | "hard"
    resolved: bool = True           # |fc'| > 2 sigma, from the IQE tab

    def slope_per_cm(self) -> float:
        return self.fc_prime_per_nm * NM_PER_CM

    def slope_sigma_per_cm(self) -> float:
        return self.fc_prime_sigma * NM_PER_CM

    def validate(self) -> None:
        if self.mode not in ("weighted", "hard"):
            raise ValueError(f"mode must be weighted or hard, got {self.mode!r}")
        if not np.isfinite(self.fc0):
            raise ValueError("fC(0) is not finite")


@dataclass
class FeasibilityReport:
    """Whether the model can reproduce the measured pair at all."""
    feasible: bool
    reason: str = ""
    detail: dict = field(default_factory=dict)

    def __bool__(self) -> bool:
        return self.feasible


def check_feasibility(model_key: str, values: dict, free_keys: list | None,
                      constraint: FCConstraint, n_starts: int = 40,
                      n_sigma: float = 3.0) -> FeasibilityReport:
    """
    Can any admissible parameter set reproduce (fC(0), fC'(0))?

    free_keys=None asks the question about the MODEL: every parameter except d
    is allowed to move, d being known from the reflectance fit. That is the
    scientifically meaningful version and the one a verdict should rest on.
    Passing an explicit list asks the narrower question about the current fit
    configuration, which is a useful diagnostic but must not be reported as the
    model being wrong: a pair unreachable with (La, Sb) free can be perfectly
    reachable with (La, Sext) free.

    THE VERDICT IS MEASURED IN SIGMA, NOT EXACTLY. An earlier version of this
    inverted eq 20 at the central values, found the required w negative, and
    declared the model refuted. That is the wrong test and it produced a wrong
    answer on real data. fC(0) and fC'(0) are measurements with error bars, the
    feasible region has a curved boundary, and checking the corners of a
    one-sigma box misses that a point just outside can be reached by moving both
    quantities a little over one sigma along the right direction. Two of the
    five bundled devices were called refuted that way and are in fact consistent
    at about 1.4 sigma.

    So: minimize the sigma-normalized mismatch from a spread of starts, and call
    it infeasible only when the best achievable mismatch still exceeds n_sigma.
    For eq 20 the exact inversion is still reported in `detail`, because w < 0
    with its bulk-recombination cap is the clearest statement of WHY a pair sits
    outside, even when the excursion is not significant.
    """
    from scipy.optimize import least_squares

    model = MODELS[model_key]
    c0, c1 = constraint.fc0, constraint.slope_per_cm()
    s0 = constraint.fc0_sigma if constraint.fc0_sigma > 0 else 0.01
    s1 = constraint.slope_sigma_per_cm()
    if not np.isfinite(s1) or s1 <= 0:
        s1 = max(abs(c1) * 0.5, 1e-6)

    extra = {}
    if model_key == "ambipolar_symmetric":
        extra = eq20_invert(c0, c1, values["d"])
        if not np.isfinite(extra.get("La", np.nan)) and extra.get("reason"):
            # fC(0) > 1 or a non-negative slope: no model can help
            return FeasibilityReport(False, extra["reason"], extra)

    if free_keys is None:
        free_keys = [p.key for p in model.params if p.key != "d"]

    if not free_keys:
        fc0_m, sl_m = fc0_and_slope(model_key, values)
        ok = abs(fc0_m - c0) <= n_sigma * s0 and abs(sl_m - c1) <= n_sigma * s1
        return FeasibilityReport(ok, "" if ok else
                                 "the fixed parameters do not reproduce the "
                                 "measured pair and nothing is free to adjust",
                                 {"fc0_model": fc0_m, "slope_model": sl_m, **extra})

    specs = []
    for key in free_keys:
        p = model.param(key)
        specs.append((key, p.log, np.log10(max(p.lo, 1e-30)) if p.log else p.lo,
                      np.log10(p.hi) if p.log else p.hi))

    def unpack(theta):
        out = dict(values)
        for (key, is_log, _, _), t in zip(specs, theta):
            out[key] = 10.0 ** t if is_log else t
        return out

    def resid(theta):
        try:
            fc0_m, sl_m = fc0_and_slope(model_key, unpack(theta))
        except (ZeroDivisionError, FloatingPointError, ValueError):
            return np.array([1e6, 1e6])
        r = np.array([(fc0_m - c0) / s0, (sl_m - c1) / s1])
        return np.nan_to_num(r, nan=1e6, posinf=1e6, neginf=1e6)

    rng = np.random.default_rng(20260827)
    best = None
    lo = np.array([s[2] for s in specs])
    hi = np.array([s[3] for s in specs])
    for i in range(n_starts):
        t0 = lo + rng.random(len(specs)) * (hi - lo) if i else np.clip(
            [np.log10(values[k]) if lg else values[k] for k, lg, _, _ in specs],
            lo, hi)
        try:
            sol = least_squares(resid, t0, bounds=(lo, hi), method="trf",
                                xtol=1e-12, ftol=1e-12, max_nfev=600)
        except Exception:
            continue
        if best is None or sol.cost < best.cost:
            best = sol
    if best is None:
        return FeasibilityReport(False, "the feasibility search did not converge",
                                 extra)

    r = resid(best.x)
    worst = float(np.max(np.abs(r)))
    ok = worst <= n_sigma
    fc0_m, sl_m = fc0_and_slope(model_key, unpack(best.x))
    detail = {"fc0_model": fc0_m, "slope_model": sl_m,
              "values": unpack(best.x),
              "sigma_fc0": float(abs(r[0])),
              "sigma_slope": float(abs(r[1])),
              "worst_sigma": worst, "free_keys": list(free_keys), **extra}
    if ok:
        reason = ""
        if worst > 1.0:
            reason = (f"reachable, but only by moving the measured pair "
                      f"{worst:.1f} sigma. Worth noting rather than ignoring.")
    else:
        reason = (
            f"the closest this model gets, over the whole admissible range of "
            f"{', '.join(free_keys)}, is fC(0) = {fc0_m:.4f} against {c0:.4f} "
            f"({abs(r[0]):.1f} sigma) and fC'(0) = {sl_m/NM_PER_CM:.3e} against "
            f"{constraint.fc_prime_per_nm:.3e} /nm ({abs(r[1]):.1f} sigma).")
    return FeasibilityReport(ok, reason, detail)


def absorber_slice(thicknesses, active_layer: int, step_nm: float):
    """
    Index range of the absorber inside the profile returned by
    field_and_absorption_profile, which concatenates layers 1..L-2.

    Mirrors that function's segmentation exactly: each layer contributes
    max(min(round(d/step_nm), MAX_PROFILE_POINTS), 1) points at the midpoints
    of equal cells. The cap was missing until 5.4.7, which was harmless while
    no layer in front of an absorber was thicker than 5 um; a millimeter of
    glass solved incoherently inside the stack is, and without the cap the
    absorber's slice fell off the end of the profile.
    """
    from .physics import MAX_PROFILE_POINTS
    start = 0
    for mat in range(1, len(thicknesses) - 1):
        npts = max(min(int(round(thicknesses[mat] / step_nm)), MAX_PROFILE_POINTS), 1)
        if mat == active_layer:
            return slice(start, start + npts), npts
        start += npts
    raise ValueError(f"active layer {active_layer} is not inside the coherent stack")


@dataclass
class ProfileContext:
    """Everything the fit needs from the optical side, on the model grid."""
    lam_nm: np.ndarray          # (nlambda,)
    x_cm: np.ndarray            # (npos,) position inside the absorber, 0 at the front
    G: np.ndarray               # (nlambda, npos) absorption rate profile
    A_active: np.ndarray        # (nlambda,) absorber absorptance, 1-R-T-A_par
    d_cm: float
    # (nlambda,) the whole device's absorptance, 1-R-T. Everything the stack
    # took, the absorber and the parasitic layers together. Carried so the fit
    # can be run against the device IQE as well as the active-layer one; the
    # two differ by exactly A_par.
    A_device: np.ndarray = None
    # (nlambda,) Tf = T/(1-R) of the front stack up to the absorber, the
    # absorber semi-infinite (stack.front_stack_transmission). Carried so the
    # fit can be run against EQE / [(1-R-T) Tf], the IQE tab's default level.
    Tf: np.ndarray = None

    @property
    def weights(self) -> np.ndarray:
        """G normalized to unit integral per wavelength, so <fC> is a clean average."""
        total = self.G.sum(axis=1, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            w = np.where(total > 0, self.G / np.where(total > 0, total, 1.0), 0.0)
        return w


def level_denominator(ctx, level: str) -> np.ndarray:
    """What the measured EQE is divided by at each IQE level, on ctx.lam_nm."""
    if level == "iqe_device":
        if ctx.A_device is None:
            raise ValueError("this context carries no 1-R-T; rebuild it")
        return ctx.A_device
    if level == "iqe_tf":
        if ctx.A_device is None or ctx.Tf is None:
            raise ValueError("this context carries no Tf; rebuild it")
        return ctx.A_device * ctx.Tf
    return ctx.A_active


def absorber_share(ctx, level: str) -> np.ndarray:
    """A_active over the level's denominator: what turns the absorber's own
    collection efficiency into the quantity measured at that level."""
    den = level_denominator(ctx, level)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, ctx.A_active / np.where(den > 0, den, 1.0), 0.0)


def build_profile_context(result, thicknesses, active_layer: int, step_nm: float,
                          Tf=None) -> ProfileContext:
    """Slice a TMMResult's profile down to the absorber and convert to CGS."""
    if result.profile is None or result.profile["x"].size == 0:
        raise ValueError("The TMM result carries no profile; run with compute_profile=True.")
    sl, npts = absorber_slice(thicknesses, active_layer, step_nm)
    d_nm = float(thicknesses[active_layer])
    # must match field_and_absorption_profile's midpoint grid exactly
    x_nm = (np.arange(npts) + 0.5) * (d_nm / npts)
    return ProfileContext(
        lam_nm=result.lam,
        x_cm=x_nm / NM_PER_CM,
        G=result.profile["G"][:, sl],
        A_active=result.layer_absorbance[active_layer],
        d_cm=d_nm / NM_PER_CM,
        A_device=np.clip(1.0 - np.asarray(result.R, float)
                         - np.asarray(result.T, float), 0.0, 1.0),
        Tf=None if Tf is None else np.asarray(Tf, float),
    )


def eqe_from_fc(fc_x: np.ndarray, ctx: ProfileContext) -> np.ndarray:
    """EQE(lambda) = A_active(lambda) * <fC>_G(lambda). fc_x has shape (npos,)."""
    return ctx.A_active * (ctx.weights @ np.asarray(fc_x, dtype=float))


def iqe_from_fc(fc_x: np.ndarray, ctx: ProfileContext) -> np.ndarray:
    """
    IQE(lambda) = integral of fC(x) G(x,lambda) dx with G normalized to one.

    This is the quantity the integral in the textbook expression actually
    defines. Writing the same integral and calling it EQE is only true if G
    carries the absorptance, and then the equation is describing two things at
    once: how many photons the absorber took, which is optics, and what fraction
    of them the contacts collected, which is transport. Separating them is the
    whole point of the tab, so the model's output is the transport half alone.

    Measured, the same quantity is EQE / (1 - R - T - A_par), and 1 - R - T -
    A_par is exactly `ctx.A_active`.
    """
    return ctx.weights @ np.asarray(fc_x, dtype=float)


def model_eqe(model: FCModel, values: dict, ctx: ProfileContext) -> np.ndarray:
    """Evaluate a model on the absorber grid and integrate against the profile."""
    fc = model.evaluate(ctx.x_cm, values)
    return eqe_from_fc(fc, ctx)


def model_iqe(model: FCModel, values: dict, ctx: ProfileContext) -> np.ndarray:
    """The same, at the IQE level: the absorptance is divided out."""
    fc = model.evaluate(ctx.x_cm, values)
    return iqe_from_fc(fc, ctx)


# Below this absorptance the measured IQE is a small EQE divided by a small
# modeled number, so it is mostly the optical model's error, and 1/A_active is
# the weight an IQE-level residual carries.
#
# The number is set by what happens past the absorption edge rather than by
# taste. On the bundled devices the absorber's modeled absorptance falls from
# 0.75 at 750 nm to 0.03 at 800 nm and to 1.4e-5 at 850 nm, while the measured
# EQE has a tail that does not fall as fast, because the tabulated k stops
# falling below the gap and the model therefore stops absorbing before the
# device does. EQE/A_active reaches 13 at 780 nm and 193 at 850 nm. No
# collection efficiency can exceed 1, so those are not measurements of transport
# at all; left in the residual they would set the answer on their own.
#
# 0.05 keeps every wavelength at which the absorber takes at least a twentieth
# of the incident light and cuts the band past its own edge. It is a default,
# not a judgement about a particular device: the fit wavelength range on the tab
# is the deliberate control, and the number of points this drops is reported so
# it is never silent.
MIN_A_ACTIVE_FOR_IQE = 0.05


@dataclass
class FCFitResult:
    values: dict                       # all parameters, fitted ones updated
    free_keys: list
    success: bool
    message: str
    cost: float
    rmse: float
    eqe_model: np.ndarray
    fc_x: np.ndarray
    initial_eqe: np.ndarray
    # The same two curves at the IQE level, which is what the fit minimized and
    # what the right-hand panel plots. Kept beside the EQE forms rather than
    # replacing them, because the EQE is still the measured quantity and an
    # export that cannot show it is harder to check against an instrument file.
    iqe_model: np.ndarray | None = None
    initial_iqe: np.ndarray | None = None
    iqe_measured: np.ndarray | None = None
    lam_fit: np.ndarray | None = None
    level: str = "iqe"
    # Points inside the requested wavelength range that were dropped because
    # the absorber is too nearly transparent there for EQE/A_active to mean
    # anything, and the band they occupied. Reported rather than silent: a fit
    # over half the range it was asked for is a different fit.
    n_dropped_opaque: int = 0
    dropped_band_nm: tuple | None = None
    stderr: dict = field(default_factory=dict)
    #: The same errors multiplied by sqrt(chi2/dof). Equal to stderr for an
    #: unweighted fit, whose errors already come from the scatter; for a
    #: weighted one, the error to quote when the model does not fit within the
    #: stated errors.
    stderr_scaled: dict = field(default_factory=dict)
    stderr_basis: str = ""
    at_bound: list = field(default_factory=list)
    max_fc_required: float = np.nan
    median_fc_required: float = np.nan
    # constrained fits only
    fc0_model: float = np.nan          # what the fitted model gives at x = 0
    fc_prime_model_per_nm: float = np.nan
    fc0_pull: float = np.nan           # (model - measured) / sigma
    fc_prime_pull: float = np.nan
    constraint_mode: str = ""
    # The data RMSE before the optimizer ran, and a sentence naming why the fit
    # returned its own starting point when it did. A stalled fit is invisible in
    # every other field: success is True, the message says converged, and the
    # plotted model lies exactly on the plotted start. See _diagnose_stall.
    rmse_start: float = np.nan
    stalled: str = ""
    # Weighted by measurement errors: the per-point sigma on the fitted IQE,
    # on lam_fit, and chi-square per degree of freedom. The RMSE above stays in
    # IQE units either way.
    weighted: bool = False
    chi2_reduced: float = np.nan
    iqe_sigma: np.ndarray | None = None
    weight_note: str = ""


def _diagnose_stall(specs, theta0, predict, target, values, unpack,
                    model_key, constraint, c_scale, rmse_start) -> str:
    """
    Why a fit returned its starting point, in a sentence a user can act on.

    Called only when no free parameter moved. Three causes are testable here and
    they are checked in the order that makes the answer unambiguous.

    A hard constraint already satisfied at the start is the one that prompted
    this. In hard mode the two constraint residuals are weighted a thousand
    times above the spectrum, so a starting guess that already reproduces the
    measured fC(0) and fC'(0) is a minimum whatever the IQE says: the optimizer
    is correct to stay, the fit is worthless as a fit to the spectrum, and
    nothing in the old report distinguished that from a converged one. The
    measured RMSE was 0.74 on the run that showed it.

    Insensitivity is the other real one: a parameter the model ignores over its
    whole bracket leaves the residual flat, so the Jacobian is zero and trf
    stops at once. That is a statement about this data and this bracket, and
    saying it is more useful than reporting convergence.
    """
    at_bound_all = all(
        t - lo < 1e-9 * max(hi - lo, 1e-30) or hi - t < 1e-9 * max(hi - lo, 1e-30)
        for (key, is_log, lo, hi), t in zip(specs, theta0))

    if constraint is not None and c_scale is not None and constraint.mode == "hard":
        fc0_m, sl_m = fc0_and_slope(model_key, values)
        n0 = abs(fc0_m - constraint.fc0) / max(constraint.fc0_sigma, 1e-30)
        s1 = constraint.slope_sigma_per_cm()
        if not np.isfinite(s1) or s1 <= 0:
            s1 = max(abs(constraint.slope_per_cm()) * 0.5, 1e-6)
        n1 = abs(sl_m - constraint.slope_per_cm()) / s1
        if n0 < 1.0 and n1 < 1.0:
            return (f"the fit did not move: the hard constraint is already "
                    f"satisfied at the starting values, to {n0:.2f} and {n1:.2f} "
                    f"of its own error bars, and hard mode weights it a thousand "
                    f"times above the spectrum. The starting point is therefore "
                    f"a minimum whatever the IQE says, and the RMSE of "
                    f"{rmse_start:.4f} against the measurement had no influence "
                    f"on it. Switch the constraint to weighted, or turn it off, "
                    f"to fit the spectrum.")

    dead = []
    for i, (key, is_log, lo, hi) in enumerate(specs):
        span = hi - lo
        best = 0.0
        for frac in (0.1, -0.1, 0.4, -0.4):
            probe = list(theta0)
            probe[i] = float(np.clip(theta0[i] + frac * span, lo, hi))
            if probe[i] == theta0[i]:
                continue
            try:
                r = predict(unpack(probe)) - target
            except Exception:
                continue
            best = max(best, abs(float(np.sqrt(np.mean(r ** 2))) - rmse_start))
        if best < 1e-9:
            dead.append(key)
    if dead:
        names = ", ".join(dead)
        return (f"the fit did not move: the measured spectrum does not respond "
                f"to {names} anywhere in the bracket, so there is no slope for "
                f"the optimizer to follow. Widen the bracket, or fit a parameter "
                f"the data can see.")

    if at_bound_all:
        return ("the fit did not move: every fitted parameter started on the "
                "edge of its own bracket and the data pushes further out. "
                "Widen the brackets.")

    return (f"the fit did not move from its starting values, and the RMSE of "
            f"{rmse_start:.4f} is what the starting values give. Try a different "
            f"starting point, or a wider bracket.")


def fit_fc(model_key: str, values: dict, free_keys: list, ctx: ProfileContext,
           lam_meas_nm: np.ndarray, eqe_meas: np.ndarray,
           bounds: dict | None = None, lam_range: tuple | None = None,
           constraint: FCConstraint | None = None,
           level: str = "iqe",
           eqe_error=None, r_error=None, t_error=None,
           r_meas: np.ndarray | None = None,
           t_meas: np.ndarray | None = None,
           pair: FCConstraint | None = None) -> FCFitResult:
    """
    Fit at most MAX_FREE_PARAMS parameters of `model_key` to a measured spectrum.

    pair: fC(0) and fC'(0) taken as exact, for the ambipolar models only. Then
            fC(x) = fC(0) cosh(x/La) + fC'(0) La sinh(x/La) whatever the
            interface velocities are, so La is the only free parameter
            (free_keys must be ["La"]) and the other parameters play no part.
            Not a residual added to the fit, as `constraint` is: the model is
            replaced by the one through the pair.

    level: "iqe" (default) compares the model against IQE = EQE / A_active,
            where A_active = 1 - R - T - A_par is the absorber's own
            absorptance from the optical model. This is the level the collection
            models are written at: fC(x) says what fraction of the carriers
            generated at x reach a contact, and dividing the measurement by the
            absorptance is what removes the optics from the comparison. It is
            the only level the GUI offers.

            "eqe" compares against the measured EQE directly, which is what
            versions up to 4.44 did. Reachable from here so the test suite and
            anyone reproducing an earlier number can still get it, and because
            the difference between the two is worth being able to measure.

    The two are not a rescaling of each other. Residuals at the IQE level carry
    a 1/A_active weight, so the band edge, where the absorptance is small and
    the optical model is least certain, counts for far more than it does at the
    EQE level. That is the correct weighting if the question is about transport,
    and it is why MIN_A_ACTIVE_FOR_IQE exists to stop it running away.

    values: every parameter of the model, in the units declared by its Param entries.
            Entries not in free_keys are held fixed.
    bounds: optional {key: (lo, hi)} overriding the Param defaults.
    lam_range: optional (min, max) nm restricting the fitted wavelengths, which is
            how to keep the band-edge tail (poor signal to noise, and where the
            nk data is least reliable) out of the residual.

    Parameters flagged log=True are fitted in log10 space, since extraction
    velocities and diffusion coefficients span decades.

    constraint: optional FCConstraint carrying fC(0) and fC'(0) from the
            strong-absorption analysis. Its residuals are appended to the EQE
            ones, each divided by its own measured sigma, so the constraint
            weighs exactly as much as its own error bar says it should. Call
            check_feasibility first: a pair the model cannot reach at all makes
            the fit meaningless rather than merely worse, and the caller should
            report the model as excluded instead of showing a best effort.
    """
    model = get_model(model_key)
    cap = max_free_params(model_key)
    if not 1 <= len(free_keys) <= cap:
        raise ValueError(f"Select 1 to {cap} parameters to fit, got {len(free_keys)}.")
    if constraint is not None:
        constraint.validate()
    if pair is not None:
        pair.validate()
        if model_key not in AMBIPOLAR_MODELS or list(free_keys) != ["La"]:
            raise ValueError("a fit through the measured fC(0) and fC'(0) is defined "
                             "for the ambipolar models, with La as the only free parameter")
        if constraint is not None:
            raise ValueError("give the pair as `pair` or as `constraint`, not both")
        model = replace(model, func=lambda x, **kw: fc_from_pair(
            x, kw["La"], pair.fc0, pair.slope_per_cm()))

    lam_meas_nm = np.asarray(lam_meas_nm, dtype=float)
    eqe_meas = np.asarray(eqe_meas, dtype=float)
    mask = np.isfinite(lam_meas_nm) & np.isfinite(eqe_meas)
    if lam_range is not None:
        mask &= (lam_meas_nm >= lam_range[0]) & (lam_meas_nm <= lam_range[1])
    mask &= (lam_meas_nm >= ctx.lam_nm.min()) & (lam_meas_nm <= ctx.lam_nm.max())

    level = str(level).lower()
    if level not in ("iqe", "iqe_device", "iqe_tf", "eqe"):
        raise ValueError(
            f"level must be 'iqe', 'iqe_device', 'iqe_tf' or 'eqe', got {level!r}")
    # Which absorptance the measurement is divided by, and the model output
    # with it, so the two sides of the residual can never disagree about it.
    #
    #   iqe         A_active = 1-R-T-A_par, the absorber's own. The level the
    #               collection models are written at.
    #   iqe_device  A_device = 1-R-T, everything the stack absorbed. The whole
    #               device IQE, which is what is usually quoted, and which
    #               charges the absorber with the parasitic losses as well.
    #   iqe_tf      (1-R-T) Tf, the IQE tab's default: the device absorptance
    #               times the share of the non-reflected light that crosses the
    #               front stack. It removes the front layers' losses once, for
    #               one pass, and not the layers behind the absorber.
    denominator = level_denominator(ctx, level)
    dropped_opaque = 0
    dropped_band = None
    if level.startswith("iqe"):
        A_on_all = np.interp(lam_meas_nm, ctx.lam_nm, denominator)
        usable = A_on_all >= MIN_A_ACTIVE_FOR_IQE
        cut = mask & ~usable
        dropped_opaque = int(cut.sum())
        if dropped_opaque:
            dropped_band = (float(lam_meas_nm[cut].min()),
                            float(lam_meas_nm[cut].max()))
        mask &= usable

    lam_fit, eqe_fit = lam_meas_nm[mask], eqe_meas[mask]
    if lam_fit.size < 5:
        extra = ("" if not dropped_opaque else
                 f" {dropped_opaque} more were dropped because the absorber's "
                 f"modeled absorptance there is below {MIN_A_ACTIVE_FOR_IQE:g}, "
                 f"which makes the measured IQE mostly optical-model error.")
        raise ValueError(
            f"Only {lam_fit.size} points left after trimming to the model "
            f"range.{extra}")

    # The measured spectrum at the level being fitted. A_fit is also what the
    # model output is divided by, so a single definition serves both sides and
    # they cannot drift apart.
    A_fit = np.interp(lam_fit, ctx.lam_nm, denominator)
    if level.startswith("iqe"):
        target = eqe_fit / A_fit
    else:
        target = eqe_fit

    # Measurement errors as weights. Each IQE point gets
    #   sigma^2 = (sigma_EQE / D)^2 + (IQE sigma_D / D)^2,  sigma_D^2 = sigma_R^2 + sigma_T^2
    # with the three treated as independent, which is the scheme in
    # tmm.measurement_error. D here is the modeled absorptance the fit divides
    # by, and sigma_R is still the right term for it: that model was fitted to
    # the measured reflectance, so it is known no better than that reflectance.
    # sigma_R and sigma_T are evaluated at the measured spectra and enter only
    # where a measured spectrum exists; a quantity that was modeled rather
    # than measured carries no measurement error. The EQE error is the one
    # every point has, so it is what switches weighting on.
    weighted = bool(eqe_error is not None and getattr(eqe_error, "enabled", False))
    weight_note = ""
    sigma_fit = None
    if weighted:
        def on_fit(values):
            if values is None:
                return None
            values = np.asarray(values, dtype=float)
            if values.shape != lam_meas_nm.shape:
                return None
            return values[mask]
        r_on = on_fit(r_meas)
        t_on = on_fit(t_meas)
        if level.startswith("iqe"):
            sigma_fit = iqe_sigma(target, eqe_fit, A_fit, eqe_error,
                                  r_on, r_error, t_on, t_error)
        else:
            sigma_fit = eqe_error.sigma(eqe_fit)
        missing = []
        if r_error is not None and getattr(r_error, "enabled", False) and r_on is None:
            missing.append("R")
        if t_error is not None and getattr(t_error, "enabled", False) and t_on is None:
            missing.append("T")
        if missing:
            weight_note = (f"an error was set for {' and '.join(missing)} but "
                           f"this device has no measured {' or '.join(missing)}, "
                           f"so only the terms that were measured were used")
    elif ((r_error is not None and getattr(r_error, "enabled", False))
          or (t_error is not None and getattr(t_error, "enabled", False))):
        weight_note = ("errors are set for R or T but not for the EQE, which "
                       "every IQE point depends on, so the fit ran unweighted")

    bounds = bounds or {}
    specs = []
    for key in free_keys:
        p = model.param(key)
        lo, hi = bounds.get(key, (p.lo, p.hi))
        if p.log:
            lo = max(lo, 1e-30)
            specs.append((key, True, np.log10(lo), np.log10(hi)))
        else:
            specs.append((key, False, lo, hi))

    def unpack(theta):
        out = dict(values)
        for (key, is_log, _, _), t in zip(specs, theta):
            out[key] = 10.0 ** t if is_log else t
        return out

    def on_grid(v):
        # The model predicts an absorbed-photon-weighted collection efficiency.
        # Against the device IQE the comparable quantity is that efficiency
        # scaled by the absorber's share of what the stack absorbed, since the
        # measurement's denominator counts the parasitic absorption too.
        #
        # Everything that reports or plots the model goes through here, not
        # just the residual. It used to be the residual alone: the result
        # carried iqe_model = model_iqe(...) with no share, so at the device
        # level the panel drew a curve that was not the one the fit minimized,
        # against measured points that were. The two differ by A_active/A_device,
        # which on a stack with real parasitic absorption is tens of percent.
        if level == "iqe":
            return model_iqe(model, v, ctx)
        if level in ("iqe_device", "iqe_tf"):
            return model_iqe(model, v, ctx) * absorber_share(ctx, level)
        return model_eqe(model, v, ctx)

    def predict(v):
        return np.interp(lam_fit, ctx.lam_nm, on_grid(v))

    # The constraint contributes two residuals, each scaled by its own sigma.
    # The EQE residuals are left unscaled, as before, so an unconstrained fit is
    # bit-identical to what earlier versions produced. That means the relative
    # weight of the constraint is set by sigma_fC and the EQE noise implicitly;
    # a device whose fC'(0) is barely resolved gets a large sigma and the
    # constraint quietly stops mattering, which is the intended behavior.
    if constraint is None:
        c_scale = None
    else:
        s0 = constraint.fc0_sigma if constraint.fc0_sigma > 0 else 0.01
        s1 = constraint.slope_sigma_per_cm()
        if not np.isfinite(s1) or s1 <= 0:
            s1 = max(abs(constraint.slope_per_cm()) * 0.5, 1e-6)
        # In hard mode the two constraints are driven to zero by weighting them
        # far above the data, which is numerically kinder than eliminating
        # parameters analytically and works for every model without per-model
        # algebra. The factor is large enough to dominate and small enough to
        # keep the Jacobian conditioned.
        boost = 1e3 if constraint.mode == "hard" else 1.0
        c_scale = (s0 / boost, s1 / boost)

    def residual(theta):
        v = unpack(theta)
        r = predict(v) - target
        if sigma_fit is not None:
            r = r / sigma_fit
        if c_scale is None:
            return r
        fc0_m, sl_m = fc0_and_slope(model_key, v)
        extra = np.array([(fc0_m - constraint.fc0) / c_scale[0],
                          (sl_m - constraint.slope_per_cm()) / c_scale[1]])
        return np.concatenate([r, np.nan_to_num(extra, nan=1e6,
                                                posinf=1e6, neginf=1e6)])

    theta0 = []
    for key, is_log, lo, hi in specs:
        start = values[key]
        t = np.log10(max(start, 10.0 ** lo)) if is_log else start
        theta0.append(float(np.clip(t, lo, hi)))

    initial_eqe = model_eqe(model, values, ctx)
    initial_iqe = on_grid(values) if level.startswith("iqe") else model_iqe(model, values, ctx)
    rmse_start = float(np.sqrt(np.mean((predict(values) - target) ** 2)))

    res = least_squares(
        residual, theta0,
        bounds=([s[2] for s in specs], [s[3] for s in specs]),
        method="trf", x_scale="jac",
    )

    fitted = unpack(res.x)

    # Did the optimizer move at all, and if not, why not. Everything needed to
    # answer that is in scope here and nowhere else.
    moved = [abs(t - t0) / max(abs(hi - lo), 1e-30)
             for (key, is_log, lo, hi), t0, t in zip(specs, theta0, res.x)]
    stalled = ""
    if max(moved, default=1.0) < 1e-6:
        stalled = _diagnose_stall(specs, theta0, predict, target, values, unpack,
                                  model_key, constraint, c_scale, rmse_start)

    resid = res.fun
    # the RMSE must describe the fit to the DATA, so drop the constraint rows;
    # leaving them in would make a well-constrained fit look worse than an
    # unconstrained one for reasons that have nothing to do with the spectrum
    resid_data = resid[:-2] if c_scale is not None else resid
    # In IQE units whichever way the fit was weighted, so the number means the
    # same thing it always did. With weights the residuals the optimizer saw are
    # in units of sigma, and their sum of squares is the chi-square.
    rmse = float(np.sqrt(np.mean((predict(fitted) - target) ** 2)))
    chi2_red = (reduced_chi2(float(np.sum(resid_data ** 2)), resid_data.size,
                             len(res.x)) if sigma_fit is not None else np.nan)

    # One-sigma errors of the fitted parameters, from the covariance
    # (J^T J)^-1 of the residuals the optimizer saw.
    #
    # Weighted, those residuals are in units of the stated errors, so the
    # covariance is already the answer: the error the entered EQE, R and T
    # errors imply, which grows tenfold when they do. It used to be multiplied
    # by chi2/dof regardless, which is right for an unweighted fit and cancels
    # the stated errors exactly in a weighted one: a 3 % and a 30 % error gave
    # the same parameter errors, so what was entered never reached the result.
    # The scaled version is kept beside it, because when chi2/dof is well
    # above 1 the model does not fit within the stated errors and the scatter
    # is the better guide.
    stderr, stderr_scaled = {}, {}
    dof = max(len(resid) - len(res.x), 1)
    weighted_fit = sigma_fit is not None
    stderr_basis = ("from the stated measurement errors" if weighted_fit
                    else "from the scatter of the residuals (no errors entered)")

    def _to_value(sd_theta, is_log, key):
        # a log-space sigma is a multiplicative factor; report it as such.
        # An unconstrained direction gives a huge sd, which would overflow
        # the exponent, so cap it and report the parameter as undetermined.
        if is_log:
            return np.inf if sd_theta > 12 else fitted[key] * (10.0 ** sd_theta - 1.0)
        return float(sd_theta)

    try:
        _, s, VT = np.linalg.svd(res.jac, full_matrices=False)
        keep = s > 1e-12 * s[0] if s.size and s[0] > 0 else np.zeros_like(s, dtype=bool)
        if keep.any():
            cov = (VT[keep].T / s[keep] ** 2) @ VT[keep]
            scale = 2 * res.cost / dof
            plain = np.sqrt(np.diag(cov) * (1.0 if weighted_fit else scale))
            scaled = np.sqrt(np.diag(cov) * scale)
            for (key, is_log, _, _), sd, sc in zip(specs, plain, scaled):
                stderr[key] = _to_value(sd, is_log, key)
                stderr_scaled[key] = _to_value(sc, is_log, key)
    except np.linalg.LinAlgError:
        pass

    # A parameter resting on its bound means the data wanted to go further; the
    # value is a limit, not a measurement.
    at_bound = []
    for (key, is_log, lo, hi), t in zip(specs, res.x):
        span = hi - lo
        if span > 0 and (t - lo < 1e-6 * span or hi - t < 1e-6 * span):
            at_bound.append(key)

    # How large fC would have to be for the optics alone to explain the data. If
    # this exceeds 1 the stack is wrong, and no transport model can fix it.
    with np.errstate(invalid="ignore", divide="ignore"):
        demanded = np.where(A_fit > 1e-6, eqe_fit / np.where(A_fit > 1e-6, A_fit, 1), np.nan)

    fc_x = model.evaluate(ctx.x_cm, fitted)

    fc0_m = fcp_m = pull0 = pull1 = np.nan
    if constraint is not None:
        fc0_m, sl_m = fc0_and_slope(model_key, fitted)
        fcp_m = sl_m / NM_PER_CM
        s0 = constraint.fc0_sigma if constraint.fc0_sigma > 0 else np.nan
        s1 = constraint.fc_prime_sigma if constraint.fc_prime_sigma > 0 else np.nan
        pull0 = (fc0_m - constraint.fc0) / s0 if np.isfinite(s0) else np.nan
        pull1 = ((fcp_m - constraint.fc_prime_per_nm) / s1
                 if np.isfinite(s1) else np.nan)
    if pair is not None:
        # exact by construction, so there is nothing to pull against
        fc0_m, fcp_m, pull0, pull1 = pair.fc0, pair.fc_prime_per_nm, 0.0, 0.0

    return FCFitResult(
        fc0_model=fc0_m, fc_prime_model_per_nm=fcp_m,
        fc0_pull=pull0, fc_prime_pull=pull1,
        constraint_mode=("pair" if pair is not None
                         else "" if constraint is None else constraint.mode),
        at_bound=at_bound,
        max_fc_required=float(np.nanmax(demanded)),
        median_fc_required=float(np.nanmedian(demanded)),
        values=fitted,
        free_keys=list(free_keys),
        success=bool(res.success),
        message=str(res.message),
        cost=float(res.cost),
        rmse=rmse,
        eqe_model=model_eqe(model, fitted, ctx),
        fc_x=fc_x,
        initial_eqe=initial_eqe,
        iqe_model=(on_grid(fitted) if level.startswith("iqe")
                   else model_iqe(model, fitted, ctx)),
        rmse_start=rmse_start,
        stalled=stalled,
        weighted=sigma_fit is not None,
        chi2_reduced=chi2_red,
        iqe_sigma=sigma_fit,
        weight_note=weight_note,
        initial_iqe=initial_iqe,
        iqe_measured=eqe_fit / A_fit,
        lam_fit=lam_fit,
        level=level,
        n_dropped_opaque=dropped_opaque,
        dropped_band_nm=dropped_band,
        stderr=stderr,
        stderr_scaled=stderr_scaled,
        stderr_basis=stderr_basis,
    )

"""
Optical constants of a single film on a substrate, from its measured
reflectance and transmittance.

What this is for
----------------
Every layer in a device model needs an n and a k. Those normally come from a
published table measured on somebody else's film, and the mismatch is invisible
until it is not: in this project a commercial ITO electrode turned out to be
described by no published dataset at all between 330 and 400 nm, and that band
held every one of the device's physically impossible EQE points. The fix is to
measure the electrode and fit its own constants.

The measurement
---------------
A bare film on a transparent substrate, R and T from an integrating sphere. Three
details of how the instrument was operated change the model and none of them can
be guessed, so they are configuration rather than assumption:

  r_geometry     whether the reflectance collected the substrate's rear-surface
                 reflection ("total") or only the front stack ("front"). This is
                 testable: total reflectance of a film with n above the substrate
                 cannot fall below the bare-substrate value, so a curve that does
                 is a front-surface measurement whatever the instrument called it.

  t_reference    whether the transmittance is absolute or was baselined against a
                 bare substrate slide.

  illumination   which face met the beam. T is the same either way; R is not,
                 once the film absorbs.

Why a model fit and not a pointwise inversion is argued in tmm.oscillator.

What comes out
--------------
n and k on the measured grid, the fitted thickness, the oscillator parameters,
and per-band residuals. The residuals are the part to read first: a fit that is
good everywhere except one band is telling you something specific, and a fit that
is uniformly mediocre means the model is too small or the sample is not a single
uniform film.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares

from .oscillator import DrudeTerm, OscillatorModel, TaucLorentzTerm
from .stack import run_tmm

DEFAULT_BANDS = ((330.0, 400.0), (400.0, 500.0), (500.0, 700.0),
                 (700.0, 850.0), (850.0, 1000.0))


@dataclass
class ExtractionConfig:
    """How the sample was built and how it was measured."""
    substrate: str = "Glass [soda-lime, 10 ppm Fe] (Vogt 2016)"
    substrate_thickness_nm: float = 1.1e6
    thickness_nm: float = 130.0
    thickness_bounds: tuple[float, float] | None = (90.0, 160.0)
    r_geometry: str = "front"            # "front" | "total"
    t_reference: str = "absolute"        # "absolute" | "substrate"
    illumination: str = "film"           # "film" | "substrate"
    fit_range_nm: tuple[float, float] = (330.0, 1000.0)
    weight_r: float = 1.0
    weight_t: float = 1.0
    n_draws: int = 0                     # 0 disables the n,k error bars

    # Diagnostic only, off by default. Lets the fit rescale the measured
    # reflectance by a constant, R_used = r_scale * R_measured.
    #
    # This exists because a reflectance that reads uniformly low, from a sample
    # not seated flush against the port or a mis-set reference standard, is
    # indistinguishable from a film with a lower refractive index. The fit will
    # happily lower n and raise the thickness to compensate, and the result
    # looks excellent while being wrong in both.
    #
    # Turning this on and seeing the scale come back near 1.0 is evidence the
    # reflectance is sound. Seeing it come back at 1.2 with a much better fit
    # says the instrument, not the film, is what disagrees. It is NOT a
    # correction to apply and then forget: a free multiplier on one of two
    # measurements can absorb real signal, so a scale far from 1.0 is a reason
    # to re-measure, not a reason to keep the number.
    fit_r_scale: bool = False
    r_scale_bounds: tuple[float, float] = (0.5, 2.0)

    # A Gaussian thickness distribution across the illuminated spot, held fixed
    # through the fit rather than optimized. Zero disables it.
    #
    # A real film is not one thickness under the beam, and the difference shows
    # up as interference fringes that are shallower in the measurement than in
    # any single-thickness model. Fitting without a spread the film has forces
    # the optimizer to flatten the fringes some other way, and the ways
    # available to it are a lower n or a wrong thickness.
    #
    # Not a fitted parameter, deliberately. The spread and the oscillator widths
    # both broaden the same features, so freeing both invites the fit to trade
    # one against the other and report a film roughness as an electronic width.
    # Set it from what is known about the sample.
    #
    # thickness_nm is then the MEAN of the distribution.
    thickness_spread_nm: float = 0.0
    spread_samples: int = 11

    # The coherence length of the measuring light, in nm. Zero means fully
    # coherent, the monochromatic model every other part of OptiQE uses.
    #
    # A spectrophotometer reports each wavelength averaged over its bandwidth
    # (the slit), and a band of width dlam has a coherence length
    # Lc = lam^2 / dlam. Averaging R and T over that band is the same thing as
    # solving the film with partially coherent light: fringes whose spacing is
    # comparable to the band wash out. They start to go once the round trip in
    # the film, 2 n d, is a fair fraction of Lc, so for a film under a
    # micrometer and a slit of a few nm (Lc of 100 um and more) it changes
    # nothing, and for a film of tens of micrometers it matters. Set, not
    # fitted, like the spread: it is a property of the instrument.
    coherence_length_nm: float = 0.0
    coherence_samples: int = 7           # the fewest; more as the fringes crowd

    def validate(self) -> None:
        if self.r_geometry not in ("front", "total"):
            raise ValueError(f"r_geometry must be front or total, got {self.r_geometry!r}")
        if self.t_reference not in ("absolute", "substrate"):
            raise ValueError(f"t_reference must be absolute or substrate, "
                             f"got {self.t_reference!r}")
        if self.illumination not in ("film", "substrate"):
            raise ValueError(f"illumination must be film or substrate, "
                             f"got {self.illumination!r}")


@dataclass
class ExtractionResult:
    lam_nm: np.ndarray
    n: np.ndarray
    k: np.ndarray
    model: OscillatorModel
    thickness_nm: float
    R_meas: np.ndarray
    T_meas: np.ndarray
    R_model: np.ndarray
    T_model: np.ndarray
    r_rmse: float = np.nan
    t_rmse: float = np.nan
    bands: list = field(default_factory=list)     # (lo, hi, r_rmse, r_bias, t_rmse, t_bias)
    parameter_names: list = field(default_factory=list)
    parameters: np.ndarray | None = None
    parameter_sigma: np.ndarray | None = None
    n_sigma: np.ndarray | None = None
    k_sigma: np.ndarray | None = None
    thickness_sigma: float = np.nan
    r_scale: float = 1.0
    success: bool = False
    message: str = ""
    n_starts: int = 0

    def summary(self) -> str:
        lines = [f"thickness {self.thickness_nm:.1f} nm"
                 + (f" +/- {self.thickness_sigma:.1f}"
                    if np.isfinite(self.thickness_sigma) else ""),
                 f"R RMSE {100*self.r_rmse:.2f} pp, T RMSE {100*self.t_rmse:.2f} pp"]
        for lo, hi, rr, rb, tr, tb in self.bands:
            lines.append(f"  {lo:4.0f}-{hi:4.0f} nm   R {100*rr:5.2f} ({100*rb:+5.2f})"
                         f"   T {100*tr:5.2f} ({100*tb:+5.2f})")
        return "\n".join(lines)


def _substrate_nk(db, cfg, lam):
    return np.asarray(db.nk(cfg.substrate, lam), dtype=complex)


def _bare_substrate_T(db, cfg, lam):
    """Transmittance of the substrate on its own, for the referenced-T case."""
    n_stack = np.empty((lam.size, 3), dtype=complex)
    n_stack[:, 0] = 1.0
    n_stack[:, 1] = 1.0                      # zero-thickness spacer, a no-op
    n_stack[:, 2] = _substrate_nk(db, cfg, lam)
    res = run_tmm(n_stack, np.array([0.0, 0.0, 0.0]), lam, n0=1.0,
                  is_front_glass=False, is_back_incoherent=True,
                  d_back_nm=cfg.substrate_thickness_nm, compute_profile=False)
    return res.R, res.T


def _spread_weights(cfg, thickness_nm):
    """Quadrature points and weights for the thickness distribution, or None.

    Truncated at two standard deviations. The cap on the spread keeps the
    sampled thickness positive, so nothing here has to guard against it.
    """
    sigma = float(getattr(cfg, "thickness_spread_nm", 0.0) or 0.0)
    if sigma <= 0:
        return None
    n = max(int(getattr(cfg, "spread_samples", 11) or 11), 3)
    offsets = np.linspace(-2.0, 2.0, n)
    w = np.exp(-0.5 * offsets ** 2)
    return thickness_nm + offsets * sigma, w / w.sum()


#: Fringe phase across the band (4 pi n d / Lc, radians) past which the film is
#: solved incoherently: about ten fringes inside the band's half width, where
#: what survives of them is far below any measurement's noise.
INCOHERENT_PHASE = 60.0


def _band_phase(model, thickness_nm, cfg, lam):
    """The film's fringe phase across the band, 4 pi n d / Lc, in radians."""
    lc = float(getattr(cfg, "coherence_length_nm", 0.0) or 0.0)
    if lc <= 0:
        return 0.0
    n_eff = float(np.nanmax(np.real(model.nk_nm(np.asarray(lam, float)))))
    d = float(thickness_nm) + 2.0 * float(getattr(cfg, "thickness_spread_nm", 0.0) or 0.0)
    return 4.0 * np.pi * n_eff * d / lc


def _band_offsets(cfg, lam, phase=0.0):
    """Wavelength sets and weights for the instrument's band, or None.

    A Gaussian band of FWHM lam^2 / Lc about each wavelength, out to two
    standard deviations, sampled finely enough to follow the fringes inside it:
    across the four standard deviations the fringe phase runs through about
    1.7 * `phase`, and the samples are spaced at most a quarter fringe apart.
    Fewer would alias the fringes rather than average them.
    """
    lc = float(getattr(cfg, "coherence_length_nm", 0.0) or 0.0)
    if lc <= 0:
        return None
    lam = np.asarray(lam, float)
    sigma = lam ** 2 / lc / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    n = max(int(getattr(cfg, "coherence_samples", 7) or 7), 3)
    n = min(max(n, int(np.ceil(1.1 * phase)) + 7), 81)
    offsets = np.linspace(-2.0, 2.0, n)
    w = np.exp(-0.5 * offsets ** 2)
    w = w / w.sum()
    return [(lam + t * sigma, wt) for t, wt in zip(offsets, w)]


def forward(model: OscillatorModel, thickness_nm, db, cfg, lam, T_bare=None):
    """
    Modeled (R, T) in the convention the instrument reported them.

    compute_profile is left off: only R and T are read here, and the per-layer
    absorptance that the profile carries is not used. Anything that does want
    layer_absorbance must turn it back on, because with it off that array comes
    back all zeros rather than raising.
    """
    # Averaged over the instrument's band when a coherence length is set: each
    # reported wavelength is really a band, and R and T are what it integrates.
    phase = _band_phase(model, thickness_nm, cfg, lam)
    if phase > INCOHERENT_PHASE:
        # the band holds so many fringes that the film is incoherent to within
        # any measurement's noise, and that limit is exact rather than sampled
        return _forward_spread(model, thickness_nm, db, cfg, lam, T_bare,
                               incoherent_film=True)
    band = _band_offsets(cfg, lam, phase)
    if band is None:
        return _forward_spread(model, thickness_nm, db, cfg, lam, T_bare)
    R_sum = T_sum = 0.0
    for lam_j, w in band:
        # the bare-substrate reference is recomputed on each shifted grid
        R_j, T_j = _forward_spread(model, thickness_nm, db, cfg, lam_j, None)
        R_sum = R_sum + w * R_j
        T_sum = T_sum + w * T_j
    return R_sum, T_sum


def _forward_spread(model: OscillatorModel, thickness_nm, db, cfg, lam, T_bare=None,
                    incoherent_film=False):
    """Modeled (R, T), averaged over the thickness distribution if any."""
    # Averaged over the thickness distribution when there is one. R and T are
    # what an instrument integrates over the spot, so the average is taken on
    # them rather than on any quantity derived from them.
    spread = _spread_weights(cfg, float(thickness_nm))
    if spread is not None:
        thicknesses, weights = spread
        R_sum = T_sum = 0.0
        for d, w in zip(thicknesses, weights):
            R_d, T_d = _forward_single(model, d, db, cfg, lam, T_bare, incoherent_film)
            R_sum = R_sum + w * R_d
            T_sum = T_sum + w * T_d
        return R_sum, T_sum
    return _forward_single(model, thickness_nm, db, cfg, lam, T_bare, incoherent_film)


def _forward_single(model: OscillatorModel, thickness_nm, db, cfg, lam, T_bare=None,
                    incoherent_film=False):
    """Modeled (R, T) at one exact thickness; the film incoherent if asked."""
    inc = [False, True, False] if incoherent_film else None
    N_film = model.nk_nm(lam)
    n_sub = _substrate_nk(db, cfg, lam)
    n_stack = np.empty((lam.size, 3), dtype=complex)
    th = np.array([0.0, float(thickness_nm), 0.0])

    if cfg.illumination == "film":
        n_stack[:, 0] = 1.0
        n_stack[:, 1] = N_film
        n_stack[:, 2] = n_sub
        full = run_tmm(n_stack, th, lam, n0=1.0, is_front_glass=False,
                       is_back_incoherent=True,
                       d_back_nm=cfg.substrate_thickness_nm,
                       compute_profile=False, incoherent=inc)
        if cfg.r_geometry == "front":
            front = run_tmm(n_stack, th, lam, n0=1.0, is_front_glass=False,
                            is_back_incoherent=False, compute_profile=False,
                            incoherent=inc)
            R = front.R
        else:
            R = full.R
        T = full.T
    else:
        # light enters through the substrate, which is then the incoherent front
        n_stack[:, 0] = n_sub
        n_stack[:, 1] = N_film
        n_stack[:, 2] = 1.0
        # Entering through the substrate, the first surface the beam meets is the
        # substrate's own front face, and the incoherent front-slab treatment
        # already carries it. There is no separable "film front surface" to
        # report on this side, so r_geometry does not apply and the total is the
        # only meaningful reflectance.
        full = run_tmm(n_stack, th, lam, n0=1.0, is_front_glass=True,
                       d_front_nm=cfg.substrate_thickness_nm,
                       compute_profile=False, incoherent=inc)
        R, T = full.R, full.T

    if cfg.t_reference == "substrate":
        if T_bare is None:
            _, T_bare = _bare_substrate_T(db, cfg, lam)
        T = T / np.where(T_bare > 1e-6, T_bare, np.nan)
    return R, T


def _pack(model, thickness, fit_thickness, fit_r_scale):
    v = list(model.to_vector())
    if fit_thickness:
        v.append(float(thickness))
    if fit_r_scale:
        v.append(1.0)
    return np.asarray(v, dtype=float)


def _unpack(v, model, fit_thickness, fixed_thickness, fit_r_scale=False):
    """Returns (model, thickness, r_scale). The tail parameters peel off in the
    same order _pack appended them."""
    i = len(v)
    scale = 1.0
    if fit_r_scale:
        i -= 1
        scale = float(v[i])
    thickness = float(fixed_thickness)
    if fit_thickness:
        i -= 1
        thickness = float(v[i])
    return model.with_vector(v[:i]), thickness, scale


def _band_table(lam, R_meas, T_meas, R_model, T_model, bands=DEFAULT_BANDS):
    out = []
    for lo, hi in bands:
        m = (lam >= lo) & (lam < hi)
        if not np.any(m):
            continue
        dr, dt = R_model[m] - R_meas[m], T_model[m] - T_meas[m]
        out.append((lo, hi, float(np.sqrt(np.nanmean(dr ** 2))), float(np.nanmean(dr)),
                    float(np.sqrt(np.nanmean(dt ** 2))), float(np.nanmean(dt))))
    return out


def starting_models() -> list[OscillatorModel]:
    """
    A small spread of starting points for a degenerate conducting oxide.

    A single start is not safe here. The interband term and eps_inf trade off
    against each other, and the Drude term and the thickness both shift the
    interference pattern, so the objective has more than one local minimum. Four
    starts spanning plausible index and carrier density cost a few seconds and
    remove most of that risk. The best one by final cost is returned.
    """
    out = []
    for eps_inf in (2.5, 3.4):
        for Ep, gam in ((1.4, 0.12), (1.9, 0.20)):
            out.append(OscillatorModel(
                eps_inf=eps_inf,
                tauc_lorentz=[TaucLorentzTerm(amplitude=90.0, center_ev=4.8,
                                              gamma_ev=1.1, gap_ev=3.6)],
                drude=DrudeTerm(amplitude_ev=Ep, gamma_ev=gam)))
    return out


def extract_nk(lam_nm, R_meas, T_meas, db, cfg: ExtractionConfig | None = None,
               starts: list[OscillatorModel] | None = None,
               progress=None) -> ExtractionResult:
    """
    Fit a Kramers-Kronig consistent model to measured R and T.

    lam_nm, R_meas, T_meas are the measurement, R and T as fractions not percent.
    db is a MaterialDatabase supplying the substrate. Returns the best of several
    starts; see starting_models for why more than one is used.
    """
    cfg = cfg or ExtractionConfig()
    cfg.validate()
    lam_all = np.asarray(lam_nm, dtype=float)
    R_all = np.asarray(R_meas, dtype=float)
    T_all = np.asarray(T_meas, dtype=float)

    lo, hi = cfg.fit_range_nm
    m = (lam_all >= lo) & (lam_all <= hi) & np.isfinite(R_all) & np.isfinite(T_all)
    lam, R_obs, T_obs = lam_all[m], R_all[m], T_all[m]
    if lam.size < 20:
        raise ValueError(f"only {lam.size} usable points in {lo:.0f}-{hi:.0f} nm")

    _, T_bare = _bare_substrate_T(db, cfg, lam)
    fit_thickness = cfg.thickness_bounds is not None

    def residual(v, base):
        model, d, scale = _unpack(v, base, fit_thickness, cfg.thickness_nm,
                                  cfg.fit_r_scale)
        try:
            Rm, Tm = forward(model, d, db, cfg, lam, T_bare)
        except (ValueError, FloatingPointError):
            return np.full(2 * lam.size, 1e3)
        r = np.concatenate([cfg.weight_r * (Rm - scale * R_obs),
                            cfg.weight_t * (Tm - T_obs)])
        return np.nan_to_num(r, nan=1e3, posinf=1e3, neginf=1e3)

    best = None
    for base in (starts or starting_models()):
        v0 = _pack(base, cfg.thickness_nm, fit_thickness, cfg.fit_r_scale)
        blo, bhi = base.bounds()
        if fit_thickness:
            blo = np.append(blo, cfg.thickness_bounds[0])
            bhi = np.append(bhi, cfg.thickness_bounds[1])
        if cfg.fit_r_scale:
            blo = np.append(blo, cfg.r_scale_bounds[0])
            bhi = np.append(bhi, cfg.r_scale_bounds[1])
        v0 = np.clip(v0, blo + 1e-9, bhi - 1e-9)
        try:
            sol = least_squares(residual, v0, args=(base,), bounds=(blo, bhi),
                                method="trf", xtol=1e-12, ftol=1e-12, max_nfev=4000)
        except Exception as exc:
            if progress:
                progress(f"a start failed: {exc}")
            continue
        if best is None or sol.cost < best[0].cost:
            best = (sol, base)
        if progress:
            progress(f"start finished, cost {sol.cost:.6g}")

    if best is None:
        return ExtractionResult(lam, np.array([]), np.array([]),
                                OscillatorModel(), np.nan, R_obs, T_obs,
                                np.array([]), np.array([]),
                                success=False, message="every start failed")

    sol, base = best
    model, d, scale = _unpack(sol.x, base, fit_thickness, cfg.thickness_nm,
                              cfg.fit_r_scale)
    Rm, Tm = forward(model, d, db, cfg, lam, T_bare)
    N = model.nk_nm(lam)
    # residuals are reported against the reflectance the fit actually used, so
    # they are comparable between a scaled and an unscaled run
    R_used = scale * R_obs

    names = list(base.parameter_names())
    if fit_thickness:
        names.append("thickness_nm")
    if cfg.fit_r_scale:
        names.append("r_scale")

    res = ExtractionResult(
        lam_nm=lam, n=N.real, k=N.imag, model=model, thickness_nm=d,
        R_meas=R_used, T_meas=T_obs, R_model=Rm, T_model=Tm,
        r_rmse=float(np.sqrt(np.nanmean((Rm - R_used) ** 2))),
        t_rmse=float(np.sqrt(np.nanmean((Tm - T_obs) ** 2))),
        bands=_band_table(lam, R_used, T_obs, Rm, Tm),
        parameter_names=names, r_scale=scale,
        parameters=sol.x.copy(), success=bool(sol.success),
        message=str(sol.message), n_starts=len(starts or starting_models()))

    _add_uncertainty(res, sol, base, cfg, db, lam, T_bare, fit_thickness, progress)
    return res


def _add_uncertainty(res, sol, base, cfg, db, lam, T_bare, fit_thickness, progress):
    """
    Parameter standard errors from the Jacobian, and n,k bands by sampling them.

    The covariance is (J^T J)^-1 scaled by the residual variance, which assumes
    the residuals are independent noise. They are not: a model that misses a band
    misses it smoothly, so these are a lower bound on the real uncertainty and
    should be read next to the per-band residuals, never instead of them.
    """
    try:
        J = sol.jac
        dof = max(1, J.shape[0] - J.shape[1])
        s2 = 2.0 * sol.cost / dof
        cov = np.linalg.pinv(J.T @ J) * s2
        sigma = np.sqrt(np.clip(np.diag(cov), 0.0, np.inf))
    except Exception:
        return
    res.parameter_sigma = sigma
    if fit_thickness:
        # the thickness is the last entry unless an r_scale was appended after it
        res.thickness_sigma = float(sigma[-2] if cfg.fit_r_scale else sigma[-1])

    if cfg.n_draws and cfg.n_draws > 1:
        rng = np.random.default_rng(20260820)
        try:
            L = np.linalg.cholesky(cov + 1e-18 * np.eye(cov.shape[0]))
        except np.linalg.LinAlgError:
            L = np.diag(sigma)
        ns, ks = [], []
        for i in range(int(cfg.n_draws)):
            v = sol.x + L @ rng.standard_normal(sol.x.size)
            try:
                mdl, _, _ = _unpack(v, base, fit_thickness, cfg.thickness_nm,
                                    cfg.fit_r_scale)
                N = mdl.nk_nm(lam)
            except Exception:
                continue
            ns.append(N.real)
            ks.append(N.imag)
            if progress and i % 50 == 0:
                progress(f"uncertainty draw {i}/{cfg.n_draws}")
        if len(ns) > 10:
            res.n_sigma = np.std(np.asarray(ns), axis=0)
            res.k_sigma = np.std(np.asarray(ks), axis=0)

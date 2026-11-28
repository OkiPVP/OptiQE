"""
First moment of the generation profile, and why it is the right abscissa.

The strong-absorption analysis reads fC(0) from a straight line through IQE
against α⁻¹. That choice is an approximation, and it is worth being explicit
about what it approximates.

What the IQE actually is, for a collection function fC(x) varying with depth, is
the generation-weighted average of fC over the absorber:

    IQE(λ) = ∫ fC(x) G(x,λ) dx / ∫ G(x,λ) dx

Expand fC about the front face, fC(x) ≈ fC(0) + fC'(0)·x, and the integral
collapses onto a single number:

    IQE(λ) ≈ fC(0) + fC'(0)·⟨x⟩(λ),     ⟨x⟩ = ∫ x G dx / ∫ G dx

So the variable the IQE is genuinely linear in, to first order, is the **first
moment of the generation profile**. Nothing about that derivation mentions α.

α⁻¹ enters only as a special case. For a semi-infinite absorber with no
interference and no back reflector, G ∝ α·exp(-αx), and

    ⟨x⟩ = ∫ x α e^{-αx} dx / ∫ α e^{-αx} dx = 1/α

exactly. So plotting against α⁻¹ is plotting against ⟨x⟩ for a slab that does not
resemble a thin-film solar cell: no interference, no rear mirror, infinitely
thick. In a real device the two part company, and they part company in a way that
is easy to state:

  ⟨x⟩ is bounded by the absorber. It cannot exceed d, and with a back reflector
  it tends towards roughly d/2 in the weakly absorbed tail, because generation
  spreads out over the whole layer and the mean depth stops moving.

  α⁻¹ is unbounded. In the same tail it runs off to many times d, which is a
  statement about a slab of infinite thickness and not about this device.

Both still extrapolate to the same place, ⟨x⟩ → 0 and α⁻¹ → 0 as α → ∞, which is
why the intercept is fC(0) on either axis. They differ in what happens between
there and the fit window, and therefore in the slope, and therefore in how far
the extrapolation has to reach.

This module computes ⟨x⟩. It does not change how fC(0) is fitted: that still
happens against α⁻¹, so nothing already reported moves. The two are drawn on one
length axis so the size of the approximation is visible rather than argued about.

**The diffuse channel.** When a rough interface is enabled, `apply_roughness`
scatters some flux and folds what it absorbs into per-layer totals. Those totals
carry no depth information, so the scattered light would be missing from ⟨x⟩
entirely, biasing it towards the specular profile. It is put back here under the
same assumption the scattering model itself makes: one effective propagation
angle, giving an attenuation length shorter by the model's own path factor. The
result is an approximation layered on an approximation and is documented as such,
but it is a great deal better than pretending the scattered light was never
absorbed.
"""

from __future__ import annotations

import numpy as np

NM_PER_CM = 1e7


def generation_moment(x, G):
    """
    ⟨x⟩ per wavelength for a generation profile G of shape (nlambda, npos).

    `x` is the depth grid, in whatever unit the answer should come back in, and
    it must be measured from the front face of the absorber rather than from the
    front of the stack: fC(0) is the collection efficiency at the absorber's
    front, so that is where the origin has to be.

    Wavelengths whose profile carries no generation at all return NaN. Returning
    zero there would be wrong in the worst way, since zero is a physically
    meaningful value of the mean depth and would sit at the exact point the fit
    extrapolates to.

    Accuracy. The profile arrives on the midpoint grid the TMM builds, so this is
    a midpoint-rule integral and its error falls as the square of the step. It is
    also one-signed, which makes it look alarming before it is measured: on the
    default 1 nm grid the result exceeds the exact 1/alpha of a Beer-Lambert slab
    by 2 parts in 10^4 at the strongly absorbed end, where the attenuation length
    is around 19 nm. Measured against the analytic answer: 0.36% at a 4 nm step,
    0.089% at 2 nm, 0.022% at 1 nm, 0.006% at 0.5 nm. Nothing here needs four
    figures, so the default is left alone, but a <x> very slightly above alpha^-1
    is arithmetic and not physics.
    """
    x = np.asarray(x, dtype=float)
    G = np.asarray(G, dtype=float)
    if G.ndim != 2 or G.shape[1] != x.size:
        raise ValueError(f"G has shape {G.shape}, incompatible with {x.size} depth points")

    total = G.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        moment = np.where(total > 0, (G * x[None, :]).sum(axis=1) / np.where(total > 0, total, 1.0),
                          np.nan)
    return moment


def diffuse_generation(x_nm, dx_nm, alpha_cm1, absorbed, path_factor):
    """
    Depth profile of the light the scattering model absorbed in one layer.

    The scattering correction knows how much diffuse flux each layer absorbed but
    not where, because it works with layer totals. The diffuse beam is treated
    the way that model already treats it, as a single effective direction, so
    inside the layer it follows Beer-Lambert with the path length stretched by
    `path_factor` = mean 1/cos(theta):

        g(x) ∝ exp(-alpha * path_factor * x)

    The shape is then scaled so that its integral over the layer equals
    `absorbed`, the absorptance the scattering model actually assigned. That way
    the total is exactly what the energy accounting already used and only the
    distribution in depth is new.

    Returns (nlambda, npos) as a **density**, matching the coherent profile: that
    one satisfies `A_layer = dx * sum(G)`, so this one is scaled to satisfy
    `absorbed = dx * sum(G_diffuse)` and the two can be added. Normalizing by a
    bare sum instead would misweight the diffuse channel by a factor of dx, which
    happens to be invisible at a 1 nm grid and wrong everywhere else.

    The approximation to keep in mind: a real diffuse field is a distribution
    over angles, not one angle, and light entering from the rear interface is
    treated the same as light entering from the front. Where the scattered
    fraction is small this hardly matters; where it is large, ⟨x⟩ inherits the
    crudeness of the scattering model itself.
    """
    x_nm = np.asarray(x_nm, dtype=float)
    alpha_cm1 = np.asarray(alpha_cm1, dtype=float)
    absorbed = np.asarray(absorbed, dtype=float)
    path_factor = np.asarray(path_factor, dtype=float)

    # alpha in nm^-1, so it multiplies the depth grid directly
    alpha_nm = np.clip(alpha_cm1, 0.0, None) / NM_PER_CM
    mu = (alpha_nm * path_factor)[:, None]           # (nlambda, 1)
    shape = np.exp(-mu * x_nm[None, :])

    # sum * dx = 1, so the result is a density on the same footing as the
    # coherent profile rather than a set of per-cell fractions
    norm = shape.sum(axis=1, keepdims=True) * float(dx_nm)
    with np.errstate(invalid="ignore", divide="ignore"):
        unit = np.where(norm > 0, shape / np.where(norm > 0, norm, 1.0), 0.0)
    return unit * np.clip(absorbed, 0.0, None)[:, None]


def mean_generation_depth_nm(result, thicknesses, active_layer, step_nm,
                             alpha_cm1=None, include_scattered=True):
    """
    ⟨x⟩ in nm inside the absorber, from a TMMResult that carries a profile.

    `result` must come from run_tmm(..., compute_profile=True) with the same
    `step_nm`, because the depth grid is rebuilt here on the midpoint convention
    that `field_and_absorption_profile` uses and the two have to agree.

    When the result carries a Scatter and `include_scattered` is on, the diffuse
    contribution to the absorber is given a depth profile and added before the
    moment is taken. `alpha_cm1` is then required, on the model wavelength grid.

    Returns (moment_nm, scattered_fraction) where the second value is how much of
    the absorber's total generation came from the diffuse channel, per
    wavelength, so a caller can say how much of ⟨x⟩ rests on that approximation.
    Both are NaN where there is no generation to take a moment of.
    """
    from .fc_fit import absorber_slice

    if result.profile is None or result.profile["x"].size == 0:
        raise ValueError("The TMM result carries no profile; run with compute_profile=True.")

    sl, npts = absorber_slice(thicknesses, active_layer, step_nm)
    d_nm = float(thicknesses[active_layer])
    # the same midpoint grid field_and_absorption_profile built, measured from the
    # front face of the absorber rather than the front of the stack
    dx_nm = d_nm / npts
    x_nm = (np.arange(npts) + 0.5) * dx_nm
    G = np.asarray(result.profile["G"][:, sl], dtype=float)

    scatter = getattr(result, "scatter", None)
    scattered_frac = np.zeros(G.shape[0])
    if include_scattered and scatter is not None:
        if alpha_cm1 is None:
            raise ValueError("alpha_cm1 is required to place the scattered light in depth")
        absorbed = np.asarray(scatter.redistribution[active_layer], dtype=float)
        G_diffuse = diffuse_generation(x_nm, dx_nm, alpha_cm1, absorbed, scatter.path_factor)
        coherent_total = G.sum(axis=1)
        diffuse_total = G_diffuse.sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            denom = coherent_total + diffuse_total
            scattered_frac = np.where(denom > 0, diffuse_total / np.where(denom > 0, denom, 1.0),
                                      np.nan)
        G = G + G_diffuse

    return generation_moment(x_nm, G), scattered_frac

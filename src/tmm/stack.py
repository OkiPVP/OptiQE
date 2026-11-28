"""
Top-level TMM orchestration: combines the incoherent front slab, coherent film
stack, optional single-interface roughness correction, and per-layer
absorptance/field profile into one calculation across a wavelength grid.

Mirrors the notebook's TMMcalc4[ts_, sigma_, fitMode_, kInterface_, Lc_] (with
sigma=0 reducing to the notebook's plain TMMcalc[ts_] behavior, which is exactly
what happens in the source when the sigma>0 guard is skipped).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .back_slab import apply_back_slab
from .incoherent import any_interior, solve_incoherent
from .physics import (
    coherent_stack,
    front_incoherent,
    apply_roughness,
    field_and_absorption_profile,
)


@dataclass
class TMMResult:
    lam: np.ndarray
    R: np.ndarray
    T: np.ndarray
    A_total: np.ndarray
    layer_absorbance: np.ndarray  # (L, nlambda)
    echeck: np.ndarray            # R+T+sum(A), should be ~1 everywhere
    profile: dict | None = None   # {'x': (npos,), 'G': (nlambda, npos)} if requested
    scatter: object | None = None # physics.Scatter when a rough interface was applied,
                                  # so the diffuse flux can be given a depth profile

    # R and T above are the hemispherical totals: everything leaving the front,
    # and everything leaving the back, whatever direction it went. These give the
    # specular part alone, which is what a detector at the mirror angle measures.
    # They differ from the totals only when a rough interface scatters something.
    @property
    def R_specular(self) -> np.ndarray:
        s = getattr(self, "scatter", None)
        return self.R if s is None or s.R_specular is None else s.R_specular

    @property
    def T_specular(self) -> np.ndarray:
        s = getattr(self, "scatter", None)
        return self.T if s is None or s.T_specular is None else s.T_specular

    def reflectance(self, hemispherical: bool = True) -> np.ndarray:
        """Whichever reflectance the measuring instrument would have collected."""
        return self.R if hemispherical else self.R_specular

    def transmittance(self, hemispherical: bool = True) -> np.ndarray:
        return self.T if hemispherical else self.T_specular


def run_tmm(
    n: np.ndarray,
    thicknesses: np.ndarray,
    lam: np.ndarray,
    *,
    n0: float = 1.0,
    is_front_glass: bool = True,
    d_front_nm: float = 0.0,
    is_back_incoherent: bool = False,
    d_back_nm: float = 0.0,
    sigma: float = 0.0,
    k_interface: int | None = None,
    Lc: float = 50.0,
    compute_profile: bool = True,
    keep_profile: bool = True,
    step_nm: float = 1.0,
    incoherent=None,
) -> TMMResult:
    """
    n: (nlambda, L) complex refractive index per layer, already interpolated onto lam.
    thicknesses: (L,) nm. thicknesses[0] and thicknesses[-1] are ignored for phase
        (semi-infinite front/exit convention); thicknesses[-1]==0 additionally
        selects "last layer is a real semi-infinite substrate" vs. plain air exit.
    d_front_nm: physical thickness of the front (glass) slab in nm, used only
        when is_front_glass is True.
    is_back_incoherent, d_back_nm: treat the LAST layer as a thick incoherent slab
        (a glass substrate, typically) of thickness d_back_nm rather than as a
        semi-infinite exit medium. The coherent solve then ends at that layer,
        which becomes its exit medium, and back_slab.apply_back_slab folds in the
        round trips between the film and the slab's outer face. Without this a
        millimeter-scale exit layer is computed coherently and shows fringes that
        no measurement would resolve.
    sigma, k_interface, Lc: single rough-interface scattering parameters.
        k_interface is 0-indexed: the interface between layer k_interface and
        k_interface + 1. sigma <= 0 disables the correction entirely.
    incoherent: one flag per layer; an interior layer flagged True is solved
        incoherently (incoherent.solve_incoherent). The two ends ignore it and
        follow is_front_glass / is_back_incoherent as before. With no interior
        layer flagged the solve below is the one it has always been, to the bit.
    """
    nlambda, L = n.shape
    if any_interior(incoherent, L):
        return _run_with_incoherent_layers(
            n, thicknesses, lam, incoherent, n0=n0, is_front_glass=is_front_glass,
            d_front_nm=d_front_nm, is_back_incoherent=is_back_incoherent,
            d_back_nm=d_back_nm, sigma=sigma, k_interface=k_interface, Lc=Lc,
            compute_profile=compute_profile, keep_profile=keep_profile,
            step_nm=step_nm)
    n0_arr = np.full(nlambda, n0, dtype=complex)

    RGlass, tGlass, tGlassInterface, TGlass, T_if, tau = front_incoherent(
        n0_arr, n[:, 0], d_front_nm, lam, is_front_glass
    )

    S, R, Tamp, SPrimeList, SDoubleList = coherent_stack(n, thicknesses, lam)

    nEntry = n[:, 0]
    if is_back_incoherent:
        # the coherent solve stops at the slab, which acts as its exit medium; the
        # slab's own thickness is handled incoherently afterwards
        nExit = n[:, -1]
    else:
        nExit = n[:, -1] if thicknesses[-1] == 0 else np.full(nlambda, 1.0, dtype=complex)
    Tstack = np.abs(Tamp) ** 2 * (np.real(nExit) / np.real(nEntry))

    # The incoherent front slab, summed over its multiple reflections.
    #
    # Light entering the glass reaches the stack, is partly reflected, and comes
    # back out through the glass; some of that is turned round again at the inner
    # face and makes another pass. Every pass is attenuated by `tau`, so the
    # series ratio is RGlass * R * tau**2.
    #
    # correction: the ratio used to be written RGlass * R, with the two passes
    # through the bulk left out, and the slab's absorptance was taken as
    # 1 - RGlass - TGlass, which is the forward pass alone. The light absorbed on
    # the way back out was never credited to the glass, so R + T + sum(A) came up
    # short by exactly that amount: 1.06% at 330 nm and 0.3% at 850 nm on the
    # bundled device, growing with the stack's own reflectance because that is
    # what sends light back through the glass. Checked against tmm.inc_tmm.
    denom = 1.0 - RGlass * R * tau ** 2
    Transmission = TGlass * Tstack / denom
    Reflection = RGlass + TGlass ** 2 * R / denom
    TincAmp = tGlass * tGlassInterface / np.sqrt(denom)

    layer_absorbance = np.zeros((L, nlambda))
    # forward pass, plus the return pass weighted by what the stack sent back
    layer_absorbance[0] = T_if * (1.0 - tau) * (1.0 + tau * R) / denom

    profile = None
    if compute_profile:
        # keep_profile=False computes every absorptance and throws away the
        # position-resolved arrays, for a caller that wants Jsc and not a plot.
        # The absorptances are identical either way; see the note there.
        interior_absorbance, profile = field_and_absorption_profile(
            n, thicknesses, lam, TincAmp, SPrimeList, SDoubleList, step_nm=step_nm,
            want_profile=keep_profile,
        )
        layer_absorbance += interior_absorbance

    if is_back_incoherent and L >= 2:
        Reflection, Transmission = apply_back_slab(
            Reflection, Transmission, layer_absorbance, n, thicknesses, lam,
            slab_index=L - 1, d_slab_nm=d_back_nm, n0_out=n0,
            compute_profile=compute_profile, step_nm=step_nm,
        )

    scatter = None
    if sigma > 0 and k_interface is not None:
        scatter = apply_roughness(Reflection, Transmission, layer_absorbance, n,
                                  thicknesses, lam, sigma, k_interface, Lc)

    # powers, not amplitudes: front_incoherent's non-glass branch returns a
    # complex-typed (zero-imaginary) transmittance, which would otherwise leak
    # a complex dtype into every consumer of R and T
    Reflection = np.real(Reflection)
    Transmission = np.real(Transmission)

    A_total = layer_absorbance.sum(axis=0)
    echeck = Reflection + Transmission + A_total

    return TMMResult(
        lam=lam,
        R=Reflection,
        T=Transmission,
        A_total=A_total,
        layer_absorbance=layer_absorbance,
        echeck=echeck,
        profile=profile,
        scatter=scatter,
    )


def _run_with_incoherent_layers(n, thicknesses, lam, incoherent, *, n0, is_front_glass,
                                d_front_nm, is_back_incoherent, d_back_nm, sigma,
                                k_interface, Lc, compute_profile, keep_profile,
                                step_nm) -> TMMResult:
    """run_tmm for a stack with incoherent layers inside it.

    The per-layer absorbances do not depend on compute_profile here: every
    coherent block's absorbance comes from its field integral either way, and
    only the position-resolved arrays are skipped when no profile is wanted.
    """
    Reflection, Transmission, layer_absorbance, profile = solve_incoherent(
        n, thicknesses, lam, incoherent, n0=n0, is_front_glass=is_front_glass,
        d_front_nm=d_front_nm, is_back_incoherent=is_back_incoherent,
        d_back_nm=d_back_nm, compute_profile=compute_profile,
        keep_profile=keep_profile, step_nm=step_nm)

    scatter = None
    if sigma > 0 and k_interface is not None:
        scatter = apply_roughness(Reflection, Transmission, layer_absorbance, n,
                                  thicknesses, lam, sigma, k_interface, Lc)
    Reflection = np.real(Reflection)
    Transmission = np.real(Transmission)
    A_total = layer_absorbance.sum(axis=0)
    return TMMResult(lam=lam, R=Reflection, T=Transmission, A_total=A_total,
                     layer_absorbance=layer_absorbance,
                     echeck=Reflection + Transmission + A_total,
                     profile=profile if compute_profile else None, scatter=scatter)


def front_stack_transmission(
    n: np.ndarray,
    thicknesses: np.ndarray,
    lam: np.ndarray,
    active_layer_index: int,
    *,
    n0: float = 1.0,
    is_front_glass: bool = True,
    d_front_nm: float = 0.0,
    sigma: float = 0.0,
    k_interface: int | None = None,
    Lc: float = 50.0,
    incoherent=None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    T and Tf = T/(1-R) for light reaching the active (e.g. perovskite) layer,
    computed the way the notebook itself does it: truncate the stack to just
    the front layers up through the active layer, and treat the active layer
    as a semi-infinite exit medium (thickness 0), exactly the same
    "thickness == 0 means semi-infinite" convention used for a real device's
    last layer elsewhere in this module.

    This is deliberately NOT derived from a full-cell calculation: including
    the layers behind the active layer (electrode, etc.) would fold their
    back-reflections into R and T via multi-layer interference, contaminating
    the "how much light reaches the active layer" question with information
    about what happens after it, which is a different question.

    n, thicknesses: the FULL stack's arrays (same convention as run_tmm).
    active_layer_index: 0-indexed position of the active layer in that stack;
    it becomes the truncated stack's last (semi-infinite) layer.

    sigma, k_interface, Lc: the same single rough-interface correction run_tmm
    takes. Pass the values that were used to make the model reproduce the
    measured reflectance, otherwise Tf describes a smooth stack that does not
    match the measurement it is supposed to correct. Because the absorber is the
    semi-infinite exit medium here, its per-layer absorption term is zero, so
    forward-scattered light is accounted entirely in T (and therefore in Tf),
    which is what "light reaching the absorber" means.

    Only interfaces in front of the absorber survive the truncation. A
    k_interface at or behind active_layer_index does not exist in the truncated
    stack and is ignored (see `roughness_applies_to_front_stack`).

    incoherent: the full stack's per-layer flags; the ones in front of the
    absorber stay incoherent in the truncated stack, and the absorber becomes
    its exit medium, where a flag means nothing.

    Returns (R_front, T_front, Tf).
    """
    if active_layer_index < 1:
        raise ValueError("active_layer_index must be >= 1 (need at least a front layer above it)")

    n_trunc = n[:, : active_layer_index + 1]
    thicknesses_trunc = np.concatenate([thicknesses[:active_layer_index], [0.0]])

    applies = roughness_applies_to_front_stack(sigma, k_interface, active_layer_index)

    result = run_tmm(
        n_trunc, thicknesses_trunc, lam,
        n0=n0, is_front_glass=is_front_glass, d_front_nm=d_front_nm,
        sigma=sigma if applies else 0.0,
        k_interface=k_interface if applies else None,
        Lc=Lc,
        compute_profile=False,
        incoherent=None if incoherent is None else list(incoherent)[: active_layer_index + 1],
    )
    with np.errstate(invalid="ignore", divide="ignore"):
        Tf = np.where(result.R < 1.0, result.T / (1.0 - result.R), 0.0)
    return result.R, result.T, Tf


def roughness_applies_to_front_stack(
    sigma: float, k_interface: int | None, active_layer_index: int
) -> bool:
    """
    Whether a rough interface survives truncation at the absorber.

    k_interface is the boundary between layers k_interface and k_interface+1, so
    the truncated stack (layers 0..active_layer_index) contains interfaces
    0..active_layer_index-1. The absorber/back-contact interface and everything
    behind it is not part of "how much light reaches the absorber" and is
    dropped, which is a real physical difference from the full-device fit: a
    rough back interface changes the measured R but not Tf.
    """
    return sigma > 0 and k_interface is not None and k_interface < active_layer_index

"""
Core transfer matrix method (TMM) physics.

Faithful port of the Mathematica notebook
"TMM R-T - 2 var fit - option of incoherent superstrate + 1 rough interface.nb",
itself an adaptation of the Burkhard/Hoke (McGehee group) MATLAB TMM code
extended with an incoherent glass superstrate and single rough-interface
scattering correction.

Indexing convention: layers are stored 0-indexed as n[:, 0..L-1], lambda-major
(shape (nlambda, L)). Layer 0 is the front layer (glass/superstrate, handled
incoherently by front_incoherent()). Layer L-1 is the semi-infinite exit medium.
Layers 1..L-2 are the coherent film stack. thicknesses[0] and thicknesses[-1]
are not used in any phase calculation (semi-infinite convention), matching the
Mathematica source where thicknesses[[1]]==0 and thicknesses[[-1]]==0 are the
"semi-infinite" sentinels.

All formulas below were verified line-by-line against the notebook source
(not reconstructed from memory), see conversation record for line numbers.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Scatter:
    """
    What the rough-interface correction did with the light it scattered.

    `apply_roughness` folds the diffuse flux into per-layer absorptance totals,
    which is correct for energy accounting and loses the one thing a depth-
    resolved quantity needs: where in the layer that flux was absorbed. These two
    arrays are enough to rebuild it. The diffuse beam travels at the model's
    single effective angle, so inside a layer it attenuates as
    exp(-alpha * path_factor * x) and its total is fixed by `redistribution`.

    redistribution   (L, nlambda) absorptance added to each layer by the diffuse
                     channel, already included in the layer totals
    path_factor      (nlambda,) mean 1/cos(theta) of the flux crossing the layers,
                     a weighted mix of the specular and diffuse directions
    scatter_fraction (nlambda,) fraction of R+T that was scattered at all
    """
    redistribution: np.ndarray
    path_factor: np.ndarray
    k_interface: int
    scatter_fraction: np.ndarray
    # The reflectance and transmittance split by direction, so a measurement can
    # be compared against the quantity its instrument actually collects.
    # R_specular + R_diffuse is the hemispherical total an integrating sphere
    # sees; R_specular alone is what a detector at the mirror angle sees.
    R_specular: np.ndarray | None = None
    R_diffuse: np.ndarray | None = None
    T_specular: np.ndarray | None = None
    T_diffuse: np.ndarray | None = None


def interface_matrix(n1: np.ndarray, n2: np.ndarray) -> np.ndarray:
    """Fresnel interface characteristic matrix (IMat). n1, n2: complex, shape (nlambda,)."""
    r = (n1 - n2) / (n1 + n2)
    t = 2 * n1 / (n1 + n2)
    M = np.empty(n1.shape + (2, 2), dtype=complex)
    M[..., 0, 0] = 1 / t
    M[..., 0, 1] = r / t
    M[..., 1, 0] = r / t
    M[..., 1, 1] = 1 / t
    return M


def layer_matrix(n: np.ndarray, d: float, lam: np.ndarray) -> np.ndarray:
    """Propagation characteristic matrix (LMat). n, lam: shape (nlambda,); d: layer thickness, nm."""
    xi = 2 * np.pi * n / lam
    phase = xi * d
    M = np.zeros(n.shape + (2, 2), dtype=complex)
    M[..., 0, 0] = np.exp(-1j * phase)
    M[..., 1, 1] = np.exp(1j * phase)
    return M


class _ScaledList(list):
    """A list of S-matrix partial products with the log of the factor taken out of each (log_scale)."""

    log_scale: list


def _layer_loss(n: np.ndarray, d: float, lam: np.ndarray) -> np.ndarray:
    """g = max(Im(phase), 0): the single-pass amplitude loss of a layer, as an exponent (nlambda,)."""
    return np.maximum(np.imag(2 * np.pi * n / lam * d), 0.0)


def _layer_matrix_scaled(n: np.ndarray, d: float, lam: np.ndarray) -> np.ndarray:
    """layer_matrix divided by exp(g): exponents never positive, so no overflow (lossless: identical)."""
    phase = 2 * np.pi * n / lam * d
    g = _layer_loss(n, d, lam)
    M = np.zeros(n.shape + (2, 2), dtype=complex)
    M[..., 0, 0] = np.exp(-1j * phase - g)
    M[..., 1, 1] = np.exp(1j * phase - g)
    return M


def coherent_stack(n: np.ndarray, thicknesses: np.ndarray, lam: np.ndarray):
    """
    Coherent multilayer S-matrix, R, T (entry medium = n[:, 0], exit medium = n[:, -1]).

    Returns S (nlambda,2,2), R (nlambda,), Tamp (nlambda,), SPrimeList, SDoubleList
    (each a list of length L of (nlambda,2,2) arrays, used for the field/absorption profile).

    Overflow-free (audit 2026-11-26): each layer matrix is divided by exp(g), g = max(Im(phase), 0),
    and the factors are carried as logarithms. Before, exp(-i*phase) overflowed once a coherent layer
    had 4*pi*k*d/lambda > 1418 (10 um of c-Si at 300 nm, 50 um at any wavelength): R came out NaN.
    R = |S10/S00|^2 does not see the factor; Tamp = exp(-sum g)/S00. S is returned scaled (no caller
    reads it), SPrimeList carries its log factor in .log_scale for field_and_absorption_profile, and
    SDoubleList needs none (its factor cancels in the field). Lossless layers give the same bits as
    before; absorbing ones agree with a 60-digit mpmath characteristic-matrix solve to 6e-12.
    """
    nlambda, L = n.shape
    S = interface_matrix(n[:, 0], n[:, 1])

    SPrimeList = _ScaledList(np.tile(np.eye(2, dtype=complex), (nlambda, 1, 1)) for _ in range(L))
    SPrimeList.log_scale = [np.zeros(nlambda) for _ in range(L)]
    log_S = np.zeros(nlambda)
    if L >= 3:
        SPrimeList[1] = interface_matrix(n[:, 0], n[:, 1])

    SDoubleList = [np.tile(np.eye(2, dtype=complex), (nlambda, 1, 1)) for _ in range(L)]
    if L >= 2:
        SDoubleList[L - 2] = interface_matrix(n[:, L - 2], n[:, L - 1])

    for j in range(1, L - 1):
        S = S @ _layer_matrix_scaled(n[:, j], thicknesses[j], lam) @ interface_matrix(n[:, j], n[:, j + 1])
        log_S = log_S + _layer_loss(n[:, j], thicknesses[j], lam)

    for j in range(2, L - 1):
        SPrimeList[j] = (
            SPrimeList[j - 1]
            @ _layer_matrix_scaled(n[:, j - 1], thicknesses[j - 1], lam)
            @ interface_matrix(n[:, j - 1], n[:, j])
        )
        SPrimeList.log_scale[j] = SPrimeList.log_scale[j - 1] + _layer_loss(n[:, j - 1], thicknesses[j - 1], lam)

    for j in range(L - 3, 0, -1):
        SDoubleList[j] = (
            interface_matrix(n[:, j], n[:, j + 1])
            @ _layer_matrix_scaled(n[:, j + 1], thicknesses[j + 1], lam)
            @ SDoubleList[j + 1]
        )

    R = np.abs(S[:, 1, 0] / S[:, 0, 0]) ** 2
    Tamp = np.exp(-log_S) / S[:, 0, 0]
    return S, R, Tamp, SPrimeList, SDoubleList


def front_incoherent(n0: float, n_front: np.ndarray, d_front_nm: float, lam: np.ndarray, is_glass: bool):
    """
    Incoherent front-slab treatment (e.g. thick glass superstrate).

    is_glass selects between the incoherent-slab branch (glass/SiO2 detected in the
    layer stack) and the plain-coherent-interface fallback, matching the notebook's
    AnyTrue[layers, StringContainsQ[..., "glass"|"SiO2"]] gate.

    Returns RGlass, tGlass, tGlassInterface, TGlass, T_interface, tau.

    `T_interface` is the power transmittance of the air/glass interface alone and
    `tau` the single-pass intensity transmission of the bulk, so TGlass =
    T_interface * tau. Both are needed by the caller: the absorption in this slab
    cannot be worked out here, because it depends on how much light the stack
    behind it reflects back through the glass, and that is not known until the
    coherent solve has run. The slab's absorptance is therefore assembled in
    run_tmm rather than returned from here.
    """
    rGlass = (n0 - n_front) / (n0 + n_front)
    RGlass = np.abs(rGlass) ** 2
    tGlassInterface = (2 * n0) / (n0 + n_front)
    T_interface = np.abs(tGlassInterface) ** 2 * (np.real(n_front) / np.real(n0))

    if is_glass:
        lam_inv = 1.0 / lam
        tGlass = np.exp(-(2.0 * np.pi * np.imag(n_front) * lam_inv) * d_front_nm)
    else:
        tGlass = np.ones_like(lam, dtype=complex)

    tau = np.real(tGlass) ** 2 if np.iscomplexobj(tGlass) else tGlass ** 2
    TGlass = T_interface * tau
    return RGlass, tGlass, tGlassInterface, TGlass, T_interface, tau


def apply_roughness(
    Reflection: np.ndarray,
    Transmission: np.ndarray,
    LayerAbsorbance: np.ndarray,
    n: np.ndarray,
    thicknesses: np.ndarray,
    lam: np.ndarray,
    sigma: float,
    k_interface: int,
    Lc: float = 50.0,
):
    """
    Single rough-interface scattering correction, applied in place to Reflection,
    Transmission, LayerAbsorbance (shape (L, nlambda)) at every wavelength.

    k_interface: 0-indexed boundary between layer k_interface and k_interface+1
    (Mathematica's 1-indexed kInterface maps to this same interface: kInterface_math
    = k_interface + 1, since n[[kInterface]] there is n[:, k_interface] here).

    Returns a Scatter describing what the diffuse channel did, or None when sigma
    is zero. The in-place edits are unchanged; the return value exists because the
    scattered light is folded into per-layer totals here and nothing downstream
    could otherwise tell how deep in a layer it was absorbed. The generation-depth
    moment needs exactly that, so the two numbers that fix the diffuse depth
    profile, how much was redistributed and along what path length, are handed
    back rather than discarded.

    No-op if sigma <= 0.
    """
    if sigma <= 0:
        return None

    nlambda, L = n.shape
    lam_inv = 1.0 / lam

    nInc = np.real(n[:, k_interface])
    nTrans = np.real(n[:, k_interface + 1])

    roughAtt = (2 * np.pi * lam_inv * sigma) ** 2 / (1 + (2 * np.pi * lam_inv * Lc) ** 2)
    fR = np.exp(-4 * nInc ** 2 * roughAtt)
    fT = np.exp(-((nTrans - nInc) ** 2) * roughAtt)

    R0 = Reflection.copy()
    T0 = Transmission.copy()
    Reflection *= fR
    Transmission *= fT

    Rscat = (1 - fR) * R0
    Tscat = (1 - fT) * T0
    scatterFrac = (Rscat + Tscat) / (R0 + T0)

    etaSpec = 4 * nInc * nTrans / (nInc + nTrans) ** 2

    sinTheta = cosTheta = 1.0 / np.sqrt(2.0)
    sinThetaT = (nInc / nTrans) * sinTheta
    cosThetaT = np.where(sinThetaT < 1, np.sqrt(np.clip(1 - sinThetaT ** 2, 0, None)), 0.0)

    valid = cosThetaT > 0
    Ts = np.where(valid, (4 * nInc * nTrans * cosTheta * cosThetaT) / (nInc * cosTheta + nTrans * cosThetaT) ** 2, 0.0)
    Tp = np.where(valid, (4 * nInc * nTrans * cosTheta * cosThetaT) / (nTrans * cosTheta + nInc * cosThetaT) ** 2, 0.0)
    etaDiff = (Ts + Tp) / 2

    etaC = np.clip((1 - scatterFrac) * etaSpec + scatterFrac * etaDiff, 0, 1)

    # absorbers[j] for j = 0..L-1 (layers strictly below the rough interface only)
    absorbers = np.zeros((L, nlambda))
    for j in range(L):
        if j > k_interface:
            absorbers[j] = 4 * np.pi * np.maximum(0, np.imag(n[:, j])) * lam_inv * thicknesses[j]

    pathFdiff = np.where(valid, 1.0 / np.where(valid, cosThetaT, 1.0), 1.0)
    pathF = (1 - scatterFrac) + scatterFrac * pathFdiff
    absWeights = pathF[np.newaxis, :] * absorbers
    absTotal = absWeights.sum(axis=0)
    aMod = 1 - np.exp(-absTotal)

    Scoupled = Tscat + etaC * Rscat
    Sabsorbed = Scoupled * aMod

    with np.errstate(invalid="ignore", divide="ignore"):
        redistribution = np.where(absTotal > 0, Sabsorbed * absWeights / np.where(absTotal > 0, absTotal, 1), 0.0)
    LayerAbsorbance += redistribution

    Rdiffuse = (1 - etaC) * Rscat
    Tdiffuse = Scoupled * (1 - aMod)

    # The specular parts, recorded before the diffuse ones are folded in.
    #
    # A reflectance measurement is one or the other, never their sum by accident.
    # An integrating sphere collects everything and measures R_specular +
    # R_diffuse; a detector at the mirror angle collects only R_specular. Adding
    # the two here and returning a single number meant the tool compared a
    # hemispherical model against whichever the user happened to have, and with
    # the bundled specular data that is a like-for-unlike comparison that no
    # warning covered. Both are kept so the caller can pick the one that matches
    # the instrument.
    R_specular = Reflection.copy()
    T_specular = Transmission.copy()

    Reflection += Rdiffuse
    Transmission += Tdiffuse

    return Scatter(redistribution=redistribution, path_factor=pathF,
                   k_interface=k_interface, scatter_fraction=scatterFrac,
                   R_specular=R_specular, R_diffuse=Rdiffuse,
                   T_specular=T_specular, T_diffuse=Tdiffuse)


#: Most points any one layer's field profile is sampled at. See the note where
#: it is used: this is a guard against an out-of-memory death, not a modeling
#: choice, and no layer thinner than five micrometers reaches it at the default
#: one-nanometer step.
MAX_PROFILE_POINTS = 5000


def field_and_absorption_profile(
    n: np.ndarray,
    thicknesses: np.ndarray,
    lam: np.ndarray,
    TincAmp: np.ndarray,
    SPrimeList,
    SDoubleList,
    step_nm: float = 1.0,
    want_profile: bool = True,
):
    """
    Position-resolved |E-field|^2 and absorption-rate profile inside the coherent
    film stack (layers 1..L-2), and the resulting per-layer absorptance.

    Returns:
      layer_absorbance: (L, nlambda) array, zero for layers 0 (front, set by
        front_incoherent) and L-1 (exit medium).
      profile: dict with 'x' (cumulative position, nm) and 'G' (nlambda, npos)
        absorption-rate array (Re(n)*alpha*|E|^2), one row per wavelength, for
        plotting field/generation profiles. x is the same for every wavelength.
        None when want_profile is False.

    want_profile=False keeps every absorptance and skips only the assembly of x
    and G, which on the bundled stack is an 8 MB allocation and a copy that the
    thickness sweep, which wants one number per solve, was paying for on every
    grid point. The arithmetic above it is untouched, so the absorptances are
    the same to the last bit.
    """
    nlambda, L = n.shape
    layer_absorbance = np.zeros((L, nlambda))

    x_chunks = []
    G_chunks = []
    cum_thickness = 0.0

    for mat in range(1, L - 1):
        d = thicknesses[mat]
        n_layer = n[:, mat]
        # Capped. The sampler asks for one point per step_nm, which is one per
        # nanometer by default, and the field array is (nlambda, npts) complex.
        # A layer left at a millimeter, which happens when a window is put
        # somewhere the incoherent branch cannot reach it, is 1.1 million
        # points over 526 wavelengths: nine gigabytes, and the process dies
        # rather than returning a bad answer.
        #
        # The cap keeps the midpoint rule intact, only with wider cells, so a
        # normal layer is untouched: an absorber is 500 nm and asks for 500
        # points. A layer that hits the cap is being modeled coherently at a
        # thickness where coherence is not physical, its interference is
        # unresolvable at any step, and the energy check is what says so. The
        # job here is to let it say so instead of crashing first.
        npts = max(min(int(round(d / step_nm)), MAX_PROFILE_POINTS), 1)
        # Midpoint sampling, x = (i + 1/2)*dx. Sampling the left edge of each cell
        # (linspace with endpoint=False) makes the layer integral a left Riemann
        # sum, whose error is first order in dx: the R+T+A energy check then fell
        # only linearly with step_nm instead of converging. Midpoint is second
        # order for the same number of samples.
        dx = d / npts
        x_local = (np.arange(npts) + 0.5) * dx

        xi = 2 * np.pi * n_layer / lam  # (nlambda,)
        SPrime = SPrimeList[mat]
        SDouble = SDoubleList[mat]

        # numerator and denominator divided by exp(g), and SPrime's own factor put back as
        # exp(-log_scale): every exponent is <= 0 (coherent_stack docstring); lossless layers unchanged
        g = _layer_loss(n_layer, d, lam)
        log_scale = getattr(SPrimeList, "log_scale", None)
        log_a = log_scale[mat] if log_scale is not None else np.zeros(nlambda)
        den = (
            SPrime[:, 0, 0] * SDouble[:, 0, 0] * np.exp(-1j * xi * d - g)
            + SPrime[:, 0, 1] * SDouble[:, 1, 0] * np.exp(1j * xi * d - g)
        )  # (nlambda,)

        # broadcast over (nlambda, npts)
        xi_b = xi[:, None]
        x_b = x_local[None, :]
        expM = np.exp(-1j * xi_b * (d - x_b) - g[:, None])
        expP = np.exp(1j * xi_b * (d - x_b) - g[:, None])

        Efield = ((TincAmp * np.exp(-log_a))[:, None]
                  * (SDouble[:, 0, 0, None] * expM + SDouble[:, 1, 0, None] * expP)) / den[:, None]

        alpha = 4 * np.pi * np.imag(n_layer) / lam  # (nlambda,)
        AbsRate = np.real(n_layer)[:, None] * alpha[:, None] * np.abs(Efield) ** 2  # (nlambda, npts)

        # the grid's actual spacing, not the requested step: npts = round(d/step_nm),
        # so the two differ whenever d is not a multiple of step_nm
        layer_absorbance[mat] = dx * AbsRate.sum(axis=1)

        if want_profile:
            x_chunks.append(cum_thickness + x_local)
            G_chunks.append(AbsRate)
        cum_thickness += d

    if not want_profile:
        return layer_absorbance, None

    x = np.concatenate(x_chunks) if x_chunks else np.array([])
    G = np.concatenate(G_chunks, axis=1) if G_chunks else np.zeros((nlambda, 0))

    return layer_absorbance, {"x": x, "G": G}

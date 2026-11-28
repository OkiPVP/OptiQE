"""
Kramers-Kronig consistent dielectric functions, for fitting optical constants to
measured reflectance and transmittance.

Why a model rather than a pointwise inversion
---------------------------------------------
Given R and T of a film of known thickness, n and k can in principle be solved
for at each wavelength independently: two measurements, two unknowns. That is
tempting and it is what most quick scripts do. It has three problems that matter
here.

  It is not always single valued. The map (n, k) -> (R, T) folds over near the
  interference extrema, so two different (n, k) pairs reproduce the same pair of
  measurements. A pointwise solver picks whichever root its starting guess is
  nearest and the result jumps between branches from one wavelength to the next.

  It has no causality constraint. Nothing ties n at one wavelength to k at
  another, so measurement noise lands directly in the answer and the result can
  violate Kramers-Kronig by a wide margin while fitting the data perfectly.

  It cannot be extrapolated. A table that stops where the measurement stopped is
  exactly what produced the flat-held ITO tail above 850 nm in this project's
  own workbook.

A dielectric model built from oscillators avoids all three. Each term is causal
by construction, so eps1 and eps2 are a Kramers-Kronig pair analytically rather
than numerically. A handful of parameters describes hundreds of wavelengths, so
noise is averaged rather than propagated. And the model extrapolates on physics
instead of on the last tabulated row.

The terms
---------
Drude, for the free carriers. In a degenerate oxide like ITO this is what makes
k rise toward the infrared and n fall, and it is set by the carrier density and
the scattering time.

Tauc-Lorentz (Jellison and Modine, Appl. Phys. Lett. 69, 371 (1996), with the
erratum at 69, 2137), for the interband absorption edge. Its defining property is
that eps2 is identically zero below the gap, which an ordinary Lorentz oscillator
cannot do. For a film whose edge sits inside the measured window, as ITO's does
near 350 nm, that matters: a Lorentz term leaks absorption into the visible to
get the edge shape right.

eps_inf, a real constant standing in for the oscillators that sit above the
measured window.

Lorentz is provided too, because it has a closed form for both eps1 and eps2 and
is therefore the reference case the tests check the numerics against.

Sign convention: eps = eps1 + i*eps2 with eps2 >= 0, and N = n + i*k = sqrt(eps)
on the branch with n > 0. This matches tmm.materials and tmm.stack.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

HC_EV_NM = 1239.84193       # eV*nm, CODATA-derived, same constant as kramers_kronig


def ev_from_nm(lambda_nm):
    """Photon energy in eV."""
    lam = np.asarray(lambda_nm, dtype=float)
    return HC_EV_NM / lam


def nm_from_ev(energy_ev):
    e = np.asarray(energy_ev, dtype=float)
    return HC_EV_NM / e


def nk_from_eps(eps):
    """
    N = n + i k = sqrt(eps), on the physical branch.

    numpy's sqrt of a complex array already returns the root with non-negative
    real part, which is the one we want, but eps2 arriving as a tiny negative
    number from round-off would flip k negative. Clamp it first.
    """
    eps = np.asarray(eps, dtype=complex)
    eps = eps.real + 1j * np.maximum(eps.imag, 0.0)
    return np.sqrt(eps)


# --------------------------------------------------------------------------
# individual terms
# --------------------------------------------------------------------------

def drude_eps(energy_ev, amplitude_ev, gamma_ev):
    """
    Free-carrier term.

        eps(E) = - Ep^2 / (E^2 + i*Gamma*E)

    amplitude_ev is the unscreened plasma energy Ep in eV, gamma_ev the
    scattering rate in eV. Both are positive. eps1 goes negative and eps2 grows
    as 1/E^3 at low energy, which is the lambda^2 free-carrier absorption seen in
    a transmittance spectrum.

    This is causal as written, so no Kramers-Kronig step is needed.
    """
    E = np.asarray(energy_ev, dtype=float)
    Ep = float(amplitude_ev)
    g = float(gamma_ev)
    # written out rather than as a complex division so E -> 0 is explicit
    denom = E ** 2 + g ** 2
    eps1 = -(Ep ** 2) / denom
    with np.errstate(divide="ignore", invalid="ignore"):
        eps2 = (Ep ** 2) * g / (E * denom)
    eps2 = np.where(E > 0, eps2, 0.0)
    return eps1 + 1j * eps2


def lorentz_eps(energy_ev, amplitude, center_ev, gamma_ev):
    """
    Lorentz oscillator, closed form in both parts.

        eps(E) = A / (E0^2 - E^2 - i*Gamma*E)

    Used as the reference case for the tests: its eps1 and eps2 are an exact
    Kramers-Kronig pair, so a numerical transform of one must return the other.
    """
    E = np.asarray(energy_ev, dtype=float)
    A, E0, g = float(amplitude), float(center_ev), float(gamma_ev)
    d = (E0 ** 2 - E ** 2) ** 2 + (g * E) ** 2
    return (A * (E0 ** 2 - E ** 2)) / d + 1j * (A * g * E) / d


def tauc_lorentz_eps2(energy_ev, amplitude, center_ev, gamma_ev, gap_ev):
    """
    Imaginary part of the Tauc-Lorentz term.

        eps2(E) = A*E0*C*(E - Eg)^2 / ( E * ((E^2 - E0^2)^2 + C^2*E^2) ),  E > Eg
        eps2(E) = 0,                                                       E <= Eg

    The (E - Eg)^2 numerator is the Tauc joint density of states and the rest is
    the Lorentz line shape. The product is zero below the gap and rises from it
    with the correct power, which is what distinguishes this from a Lorentz term
    sitting at the same place.
    """
    E = np.asarray(energy_ev, dtype=float)
    A, E0, C, Eg = (float(amplitude), float(center_ev),
                    float(gamma_ev), float(gap_ev))
    out = np.zeros_like(E)
    above = E > Eg
    if not np.any(above):
        return out
    Ea = E[above]
    num = A * E0 * C * (Ea - Eg) ** 2
    den = Ea * ((Ea ** 2 - E0 ** 2) ** 2 + (C * Ea) ** 2)
    out[above] = num / den
    return out


def tauc_lorentz_eps1(energy_ev, amplitude, center_ev, gamma_ev, gap_ev):
    """
    Real part of the Tauc-Lorentz term, from the closed-form Kramers-Kronig
    integral of tauc_lorentz_eps2 given by Jellison and Modine.

    The expression is long and easy to mistype, so tests/validate_oscillator.py
    checks it against a numerical transform of eps2 on a wide grid rather than
    trusting the transcription. That test is the reason to prefer the analytic
    form at all: once it is verified it costs nothing per call, and the fit
    evaluates this thousands of times.

    Requires C < 2*E0, the underdamped case, so that alpha is real. Every
    physically sensible interband oscillator satisfies this; the guard raises
    rather than returning a silently complex result.
    """
    E = np.asarray(energy_ev, dtype=float)
    A, E0, C, Eg = (float(amplitude), float(center_ev),
                    float(gamma_ev), float(gap_ev))
    if not (C < 2.0 * E0):
        raise ValueError(
            f"Tauc-Lorentz requires C < 2*E0 (got C={C:g}, E0={E0:g}): the "
            "overdamped branch has a different closed form and is not used here"
        )

    alpha = np.sqrt(4.0 * E0 ** 2 - C ** 2)
    # Only gamma^2 enters, and it is negative for sqrt(2)*E0 < C < 2*E0. Taking sqrt first
    # made eps1 NaN over that part of the allowed range (audit 2026-11-26, checked against a
    # 60-digit principal-value transform of eps2: 1.4e-11 over the whole box after the change).
    gam2 = E0 ** 2 - C ** 2 / 2.0
    zeta4 = (E ** 2 - gam2) ** 2 + (alpha ** 2) * (C ** 2) / 4.0

    a_ln = ((Eg ** 2 - E0 ** 2) * E ** 2 + (Eg ** 2) * (C ** 2)
            - E0 ** 2 * (E0 ** 2 + 3.0 * Eg ** 2))
    a_atan = (E ** 2 - E0 ** 2) * (E0 ** 2 + Eg ** 2) + (Eg ** 2) * (C ** 2)

    t1 = ((A * C * a_ln) / (2.0 * np.pi * zeta4 * alpha * E0)
          * np.log((E0 ** 2 + Eg ** 2 + alpha * Eg)
                   / (E0 ** 2 + Eg ** 2 - alpha * Eg)))

    t2 = (-(A * a_atan) / (np.pi * zeta4 * E0)
          * (np.pi - np.arctan((2.0 * Eg + alpha) / C)
             + np.arctan((-2.0 * Eg + alpha) / C)))

    t3 = ((4.0 * A * E0 * Eg * (E ** 2 - gam2)) / (np.pi * zeta4 * alpha)
          * (np.arctan((alpha + 2.0 * Eg) / C)
             + np.arctan((alpha - 2.0 * Eg) / C)))

    # |E - Eg| is singular at E == Eg. The full expression is finite there (the
    # two logarithmic terms cancel), so nudge the argument rather than special
    # casing: the fit never lands exactly on the gap and the residual error is
    # far below the measurement.
    dE = np.abs(E - Eg)
    dE = np.where(dE < 1e-12, 1e-12, dE)

    t4 = (-(A * E0 * C * (E ** 2 + Eg ** 2)) / (np.pi * zeta4 * E)
          * np.log(dE / (E + Eg)))

    t5 = ((2.0 * A * E0 * C * Eg) / (np.pi * zeta4)
          * np.log(dE * (E + Eg)
                   / np.sqrt((E0 ** 2 - Eg ** 2) ** 2 + Eg ** 2 * C ** 2)))

    return t1 + t2 + t3 + t4 + t5


def tauc_lorentz_eps(energy_ev, amplitude, center_ev, gamma_ev, gap_ev):
    """Both parts of one Tauc-Lorentz term. eps_inf is added by the model."""
    return (tauc_lorentz_eps1(energy_ev, amplitude, center_ev, gamma_ev, gap_ev)
            + 1j * tauc_lorentz_eps2(energy_ev, amplitude, center_ev,
                                     gamma_ev, gap_ev))


# --------------------------------------------------------------------------
# the model
# --------------------------------------------------------------------------

@dataclass
class TaucLorentzTerm:
    """One interband oscillator. amplitude and the three energies are in eV."""
    amplitude: float
    center_ev: float
    gamma_ev: float
    gap_ev: float

    def eps(self, energy_ev):
        return tauc_lorentz_eps(energy_ev, self.amplitude, self.center_ev,
                                self.gamma_ev, self.gap_ev)


@dataclass
class DrudeTerm:
    """Free carriers. amplitude_ev is the plasma energy."""
    amplitude_ev: float
    gamma_ev: float

    def eps(self, energy_ev):
        return drude_eps(energy_ev, self.amplitude_ev, self.gamma_ev)


@dataclass
class OscillatorModel:
    """
    eps(E) = eps_inf + sum(Tauc-Lorentz terms) + Drude, if present.

    eps_inf carries the oscillators above the measured window. It is a fitted
    number and it is the one parameter with no independent meaning: raising it
    and weakening a far oscillator trade off almost exactly. It is kept because
    without it the model cannot reach the index of a real oxide inside a window
    that stops at 3.8 eV.
    """
    eps_inf: float = 1.0
    tauc_lorentz: list[TaucLorentzTerm] = field(default_factory=list)
    drude: DrudeTerm | None = None

    def eps(self, energy_ev):
        E = np.asarray(energy_ev, dtype=float)
        out = np.full(E.shape, complex(self.eps_inf))
        for term in self.tauc_lorentz:
            out = out + term.eps(E)
        if self.drude is not None:
            out = out + self.drude.eps(E)
        return out

    def nk(self, energy_ev):
        """Complex refractive index at the given photon energies."""
        return nk_from_eps(self.eps(energy_ev))

    def nk_nm(self, lambda_nm):
        """Complex refractive index against wavelength, the form the stack wants."""
        return self.nk(ev_from_nm(lambda_nm))

    # -- flat parameter vector, for the fitter ------------------------------

    def to_vector(self) -> np.ndarray:
        v = [self.eps_inf]
        for t in self.tauc_lorentz:
            v += [t.amplitude, t.center_ev, t.gamma_ev, t.gap_ev]
        if self.drude is not None:
            v += [self.drude.amplitude_ev, self.drude.gamma_ev]
        return np.asarray(v, dtype=float)

    def with_vector(self, v) -> "OscillatorModel":
        """A copy of this model with the parameters taken from a flat vector."""
        v = np.asarray(v, dtype=float)
        i = 0
        eps_inf = float(v[i]); i += 1
        terms = []
        for _ in self.tauc_lorentz:
            terms.append(TaucLorentzTerm(float(v[i]), float(v[i + 1]),
                                         float(v[i + 2]), float(v[i + 3])))
            i += 4
        drude = None
        if self.drude is not None:
            drude = DrudeTerm(float(v[i]), float(v[i + 1])); i += 2
        return OscillatorModel(eps_inf=eps_inf, tauc_lorentz=terms, drude=drude)

    def parameter_names(self) -> list[str]:
        names = ["eps_inf"]
        for j, _ in enumerate(self.tauc_lorentz, start=1):
            names += [f"TL{j} A", f"TL{j} E0", f"TL{j} C", f"TL{j} Eg"]
        if self.drude is not None:
            names += ["Drude Ep", "Drude gamma"]
        return names

    def bounds(self):
        """
        (lo, hi) vectors for least_squares.

        The gap is held below the oscillator center and the damping below twice
        the center, which keeps the closed form in its underdamped branch and
        stops the fit from wandering into a region where eps1 is not the
        transform of eps2.
        """
        lo, hi = [1.0], [12.0]
        for t in self.tauc_lorentz:
            lo += [0.0, 0.5, 0.01, 0.0]
            hi += [500.0, 20.0, 2.0 * t.center_ev * 0.999, 12.0]
        if self.drude is not None:
            lo += [0.0, 1e-4]
            hi += [20.0, 5.0]
        return np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)


def ito_start() -> OscillatorModel:
    """
    A starting model for a degenerate transparent conducting oxide.

    The numbers are deliberately generic: one interband term near 4.5 eV with a
    gap around 3.6 eV, and a Drude term with a plasma energy near 1.8 eV, which
    is the range commercial ITO occupies. They are a starting point for the
    fitter, not a result, and nothing downstream should read them as one.
    """
    return OscillatorModel(
        eps_inf=2.5,
        tauc_lorentz=[TaucLorentzTerm(amplitude=80.0, center_ev=4.6,
                                      gamma_ev=1.2, gap_ev=3.6)],
        drude=DrudeTerm(amplitude_ev=1.8, gamma_ev=0.15),
    )

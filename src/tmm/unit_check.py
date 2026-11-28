"""
Tell an extinction coefficient from an absorption coefficient.

Both are called "the absorption" in conversation and both arrive as a second
column beside a wavelength, so the two get swapped, and nothing downstream can
tell: the Kramers-Kronig transform of an absorption coefficient is a perfectly
well formed number with no physical meaning at all. That happened here with a
file whose header said k and whose values were alpha in m-1, and the transform
returned an n of 10^7 with the anchor sitting invisibly at 1.9 on an axis two
tenths of a billion tall.

The test is arithmetic rather than a guess at what the file meant. k is bounded,
and the bound is taken from the library rather than from memory: aluminum
reaches 25.0 at the infrared end of Rakic's data, silver 17.2, gold 14.1, and
nothing that is not a metal exceeds 9. A column reaching 10^7 is not an
extinction coefficient of anything. What it usually is, for a thin film, is
alpha, and alpha converts back with

    k = alpha * lambda / (4 pi)

in consistent units. Offering both readings and what each implies, rather than
picking one, is the point: only the person who measured it knows which, and the
implied band gap usually settles it for them in one glance.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

#: Above this a column cannot be an extinction coefficient. Taken from the
#: library rather than from memory: aluminum reaches 25.0 at the infrared end
#: of Rakic's data, silver 17.2 and gold 14.1, and those three are the ceiling.
#: Fifty leaves a metal nobody has added yet room to be a metal, and still
#: refuses the column that prompted this, whose absorption coefficient read as
#: cm^-1 gives a k of 44 and a band gap 0.12 eV below what the same numbers
#: give read as m^-1.
MAX_PLAUSIBLE_K = 50.0

#: And the ceiling for anything that is not a metal, used to choose which
#: reading to offer first. Both readings of the column that prompted this are
#: under the refusal threshold, 44 and 0.44, and only one of them is a number a
#: semiconductor can have.
TYPICAL_MAX_K = 10.0

#: Photon energy of a 1 nm wavelength, in eV nm, so E = HC_EV_NM / lambda.
HC_EV_NM = 1239.841984


@dataclass
class Reading:
    """One way of reading a column, and what it would mean."""
    unit: str                       # "k", "cm^-1" or "m^-1"
    k: np.ndarray = field(repr=False, default=None)
    k_max: float = float("nan")
    e04_ev: float = float("nan")    # where alpha crosses 1e4 /cm, from the red
    plausible: bool = False         # could be k at all
    typical: bool = False           # could be k for something that is not a metal

    def describe(self) -> str:
        gap = ("no crossing of 1e4 /cm" if not np.isfinite(self.e04_ev)
               else f"E04 gap {self.e04_ev:.3f} eV")
        return f"k up to {self.k_max:.3g}, {gap}"


@dataclass
class UnitVerdict:
    """Whether a column can be k, and what else it might be."""
    looks_wrong: bool = False
    given: Reading = None
    alternatives: tuple = ()

    def best_alternative(self):
        """The one reading a material that is not a metal could have, if unique."""
        good = [r for r in self.alternatives if r.typical]
        return good[0] if len(good) == 1 else None

    def message(self) -> str:
        if not self.looks_wrong:
            return ""
        lines = [f"These values reach {self.given.k_max:.4g}. An extinction "
                 f"coefficient does not: the largest in this library is "
                 f"aluminum's at 25, and nothing that is not a metal "
                 f"exceeds 9.",
                 "",
                 "Read as an absorption coefficient instead, the same numbers give:"]
        for r in self.alternatives:
            mark = ("  possible:              " if r.typical else
                    "  only for a metal:      " if r.plausible else
                    "  impossible:            ")
            lines.append(f"{mark}{r.unit:>6} -> {r.describe()}")
        return "\n".join(lines)


def k_from_alpha(lambda_nm, alpha, per_cm: bool = True) -> np.ndarray:
    """k = alpha lambda / 4 pi, with alpha in cm^-1 (or m^-1 when per_cm=False)."""
    lam = np.asarray(lambda_nm, dtype=float)
    a_cm = np.asarray(alpha, dtype=float) * (1.0 if per_cm else 1e-2)
    return a_cm * (lam * 1e-7) / (4.0 * np.pi)


def _e04(lambda_nm, k) -> float:
    """The photon energy where alpha reaches 1e4 /cm, coming from the red."""
    lam = np.asarray(lambda_nm, dtype=float)
    k = np.asarray(k, dtype=float)
    good = np.isfinite(lam) & np.isfinite(k)
    lam, k = lam[good], k[good]
    if lam.size < 3:
        return float("nan")
    order = np.argsort(lam)
    lam, k = lam[order], k[order]
    alpha = 4.0 * np.pi * k / (lam * 1e-7)
    above = np.nonzero(alpha >= 1e4)[0]
    return float("nan") if above.size == 0 else HC_EV_NM / float(lam[above[-1]])


def check_k_column(lambda_nm, values) -> UnitVerdict:
    """
    Decide whether `values` can be an extinction coefficient, and if not, say
    what they would mean read as an absorption coefficient in either unit.

    Nothing is converted here and nothing is assumed: the caller shows the
    verdict and the person who measured the film chooses.
    """
    lam = np.asarray(lambda_nm, dtype=float)
    v = np.asarray(values, dtype=float)
    finite = np.isfinite(v)
    if not finite.any():
        return UnitVerdict()

    as_k = Reading(unit="k", k=v, k_max=float(np.nanmax(np.abs(v))),
                   e04_ev=_e04(lam, v))
    as_k.plausible = as_k.k_max <= MAX_PLAUSIBLE_K
    as_k.typical = as_k.k_max <= TYPICAL_MAX_K
    if as_k.plausible:
        return UnitVerdict(looks_wrong=False, given=as_k)

    alternatives = []
    for unit, per_cm in (("cm^-1", True), ("m^-1", False)):
        k = k_from_alpha(lam, v, per_cm=per_cm)
        r = Reading(unit=unit, k=k, k_max=float(np.nanmax(np.abs(k))),
                    e04_ev=_e04(lam, k))
        r.plausible = r.k_max <= MAX_PLAUSIBLE_K
        r.typical = r.k_max <= TYPICAL_MAX_K
        alternatives.append(r)
    return UnitVerdict(looks_wrong=True, given=as_k,
                       alternatives=tuple(alternatives))

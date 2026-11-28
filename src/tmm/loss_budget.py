"""
Optical loss budget: where the photocurrent goes, in mA/cm^2.

Every term is a current, obtained by weighting an optical fraction with the AM1.5G
photon flux and integrating,

    J_x = q * integral( x(lambda) * Phi(lambda) ) dlambda

so the terms add up exactly to the current the incident spectrum carries over the
modeled wavelength range. That total is the ceiling: no stack can beat it, and
every loss is a slice taken out of it.

    J_incident        all photons in the range
      - J_reflected   R
      - J_parasitic   sum of A over every layer except the absorber, itemized
      - J_transmitted T
      = J_absorber    A of the active layer

The point of itemizing rather than lumping "parasitic losses" into one number is
that the itemized version tells you which layer to change. It is also the figure
that goes in a paper, and it makes the A_par used by the IQE tab visible instead
of implicit: the sum of the parasitic rows here is exactly the A_par that divides
EQE there.

Note the ceiling is the current over the *modeled range*, not the full solar
spectrum. Photons outside the wavelength grid are not counted at all, so widen the
range before reading the total as a device-level number.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .photocurrent import jsc_mA_cm2


@dataclass
class LossTerm:
    name: str
    current: float          # mA/cm^2
    kind: str               # "incident", "loss" or "output"
    detail: str = ""

    @property
    def is_loss(self) -> bool:
        return self.kind == "loss"


@dataclass
class LossBudget:
    terms: list = field(default_factory=list)
    lam_nm: np.ndarray | None = None
    incident: float = 0.0
    absorber: float = 0.0
    residual: float = 0.0       # closure error, should be ~0

    def losses(self) -> list:
        return [t for t in self.terms if t.is_loss]

    def as_rows(self) -> list:
        """(name, current, percent of incident) for a table."""
        rows = []
        for t in self.terms:
            pct = 100.0 * t.current / self.incident if self.incident > 0 else float("nan")
            rows.append((t.name, t.current, pct, t.detail))
        return rows

    def waterfall(self):
        """
        Bar positions for a waterfall chart: (label, bottom, height, kind).

        The first bar rises from zero to the incident current, each loss steps down
        from the running level, and the last bar shows what reaches the absorber.
        """
        bars = []
        level = 0.0
        for t in self.terms:
            if t.kind == "incident":
                bars.append((t.name, 0.0, t.current, t.kind))
                level = t.current
            elif t.kind == "loss":
                level -= t.current
                bars.append((t.name, level, t.current, t.kind))
            else:
                bars.append((t.name, 0.0, t.current, t.kind))
        return bars


def loss_budget(result, layer_names: list, active_layer: int, flux: np.ndarray,
                lam_nm: np.ndarray, min_share: float = 0.001) -> LossBudget:
    """
    Break a TMMResult into a photocurrent budget.

    result       a TMMResult carrying R, T and layer_absorbance
    flux         AM1.5G photon flux on the same wavelength grid
    min_share    parasitic layers contributing less than this fraction of the
                 incident current are merged into one "other layers" row, so the
                 chart is not dominated by rows worth 0.01 mA/cm^2
    """
    incident = jsc_mA_cm2(np.ones_like(lam_nm), flux, lam_nm)
    terms = [LossTerm("Incident (over the modeled range)", incident, "incident")]

    reflected = jsc_mA_cm2(result.R, flux, lam_nm)
    terms.append(LossTerm("Reflection", reflected, "loss"))

    small = 0.0
    small_names = []
    for i, name in enumerate(layer_names):
        if i == active_layer:
            continue
        j = jsc_mA_cm2(result.layer_absorbance[i], flux, lam_nm)
        if incident > 0 and j / incident < min_share:
            small += j
            if j > 0:
                small_names.append(name)
            continue
        terms.append(LossTerm(f"Absorbed in {name}", j, "loss", detail=f"layer {i}"))
    if small > 0:
        terms.append(LossTerm("Absorbed in other layers", small, "loss",
                              detail=", ".join(small_names)))

    transmitted = jsc_mA_cm2(result.T, flux, lam_nm)
    terms.append(LossTerm("Transmission", transmitted, "loss"))

    absorber = jsc_mA_cm2(result.layer_absorbance[active_layer], flux, lam_nm)
    terms.append(LossTerm(f"Absorbed in {layer_names[active_layer]} (usable)",
                          absorber, "output", detail=f"layer {active_layer}"))

    residual = incident - sum(t.current for t in terms if t.is_loss) - absorber
    return LossBudget(terms=terms, lam_nm=lam_nm, incident=incident,
                      absorber=absorber, residual=residual)


def parasitic_current(result, active_layer: int, flux: np.ndarray,
                      lam_nm: np.ndarray) -> float:
    """
    The same A_par the IQE tab divides by, expressed as a current.

    Provided so the two views can be checked against each other: this must equal
    the sum of the parasitic rows in the budget above.
    """
    parasitic = np.delete(result.layer_absorbance, active_layer, axis=0).sum(axis=0)
    return jsc_mA_cm2(parasitic, flux, lam_nm)

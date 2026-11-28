"""
Measurement uncertainty as the user states it, and what it does to the fits.

Every fit in this tool used to weigh every measured point equally. That is right
only when every point is equally well known, and a reflectance is not: a
spectrophotometer's error is partly a fraction of the reading and partly a fixed
floor, so a point at R = 0.95 behind a silver mirror and a point at R = 0.07 in an
antireflection dip carry different information, and an unweighted fit lets the
large values set the answer because their residuals are large in absolute terms.

The model is the one Kurt Taretto's Mathematica code uses, and it is simple on
purpose:

    sigma_X = sqrt((p X / 100)^2 + a^2)

with p a relative error in percent of the reading and a an absolute floor, both
entered per quantity. The floor is what stops a near-zero reading from being
claimed as exactly known: without it a transmittance of 1e-4 through a metal
back contact would weigh a million times more than a visible-range point.

For the IQE, which is a ratio, the three sources are propagated to first order
and treated as independent:

    IQE = EQE / D,   D = 1 - R - T - A_par

    sigma_IQE^2 = (sigma_EQE / D)^2 + (IQE sigma_D / D)^2,
    sigma_D^2   = sigma_R^2 + sigma_T^2

Two approximations are stated here rather than hidden. EQE and R are not truly
independent on an instrument that normalizes both through one monitor channel,
and first-order propagation understates the high side of the error where D is
small. Both are accepted for now; the second is contained by the tool's existing
rule of dropping points where the absorber takes less than a twentieth of the
light.

With all errors at zero nothing here is used and every fit is exactly what it was.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

#: No sigma is allowed below this. A relative error with a zero floor makes a
#: zero reading exact, and a division by it would hand one point the whole fit.
#: The fit reports when the floor is what is doing the work.
SIGMA_MIN = 1e-9


@dataclass(frozen=True)
class MeasurementError:
    """sigma = sqrt((percent X / 100)^2 + floor^2), X as a fraction.

    `floor` is absolute, in the same units as the quantity: 0.005 for a
    reflectance means half a percentage point.
    """
    percent: float = 0.0
    floor: float = 0.0

    @property
    def enabled(self) -> bool:
        return self.percent > 0.0 or self.floor > 0.0

    def sigma(self, values) -> np.ndarray:
        values = np.asarray(values, dtype=float)
        s = np.sqrt((self.percent * values / 100.0) ** 2 + self.floor ** 2)
        return np.maximum(s, SIGMA_MIN)

    def floor_limited(self, values) -> bool:
        """Whether some reading is small enough that the floor, and not the
        relative error, sets its sigma. Worth saying when the floor is zero."""
        if not self.enabled or self.floor > 0.0:
            return False
        values = np.asarray(values, dtype=float)
        return bool(np.any(np.abs(values) * self.percent / 100.0 < 1e-4))

    def describe(self) -> str:
        """As the interface shows it: '2 % + 0.5 pp'."""
        if not self.enabled:
            return "not set"
        parts = []
        if self.percent > 0:
            parts.append(f"{self.percent:g} %")
        if self.floor > 0:
            parts.append(f"{100.0 * self.floor:g} pp")
        return " + ".join(parts)

    def to_dict(self) -> dict:
        return {"percent": float(self.percent), "floor": float(self.floor)}

    @classmethod
    def from_dict(cls, data) -> "MeasurementError":
        if not data:
            return cls()
        return cls(percent=float(data.get("percent", 0.0) or 0.0),
                   floor=float(data.get("floor", 0.0) or 0.0))


def iqe_sigma(iqe, eqe, denominator, eqe_error: MeasurementError,
              r_values=None, r_error: MeasurementError | None = None,
              t_values=None, t_error: MeasurementError | None = None) -> np.ndarray:
    """First-order uncertainty of IQE = EQE / D, the three sources independent.

    r_values and t_values are the readings the sigmas are evaluated at, which is
    the measured spectrum where there is one. A quantity without a stated error
    contributes nothing, which is the honest reading of "not set", not a claim
    that it is exact: the caller refuses a weighted fit when the EQE error is not
    set, since that is the one term every IQE point has.
    """
    iqe = np.asarray(iqe, dtype=float)
    eqe = np.asarray(eqe, dtype=float)
    d = np.asarray(denominator, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        s_eqe = eqe_error.sigma(eqe) if eqe_error and eqe_error.enabled else 0.0
        s_d2 = np.zeros_like(d)
        if r_error is not None and r_error.enabled and r_values is not None:
            s_d2 = s_d2 + r_error.sigma(r_values) ** 2
        if t_error is not None and t_error.enabled and t_values is not None:
            s_d2 = s_d2 + t_error.sigma(t_values) ** 2
        out = np.sqrt((s_eqe / d) ** 2 + (iqe * np.sqrt(s_d2) / d) ** 2)
    out = np.where(np.isfinite(out), out, np.nan)
    return np.maximum(out, SIGMA_MIN)


def reduced_chi2(chi2: float, n_points: int, n_params: int) -> float:
    """chi2 / (N - p): about 1 when the model fits within the stated errors."""
    dof = int(n_points) - int(n_params)
    if dof <= 0 or not np.isfinite(chi2):
        return float("nan")
    return float(chi2) / dof


def describe_reduced_chi2(value: float) -> str:
    """One sentence saying what a reduced chi-square means for this fit."""
    if not np.isfinite(value):
        return ""
    if value < 0.5:
        verdict = ("well below 1: the model fits better than the stated errors "
                   "allow, so those errors are probably too large")
    elif value <= 2.0:
        verdict = "close to 1: the model fits within the stated errors"
    elif value <= 10.0:
        verdict = ("above 1: the residuals are larger than the stated errors, so "
                   "either the errors are too small or the model misses something")
    else:
        verdict = ("far above 1: the model does not describe this measurement "
                   "within its stated errors, and the fitted values should be "
                   "read as the best the model can do rather than as measurements")
    return f"reduced χ² = {value:.2f}, {verdict}."

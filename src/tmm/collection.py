"""
Charge-collection analysis from IQE, following

  Taretto, K.; Heffner, H.; Bautista-Quijano, J. R.; Córdoba, M.; Olguín, E.;
  Bou, A.; Du, Y.; Rivkin, B.; Vaynzof, Y. Simple Detection of Imperfect Charge
  Extraction at Contacts – Application to Perovskite Solar Cells.
  Adv. Energy Mater. 2025, 15 (48), e04734.
  https://doi.org/10.1002/aenm.202504734

The method reads a collection efficiency from the shape of IQE(alpha):

  strong absorption (alpha^-1 << d):  IQE ~ fc(0) + fc'(0) * alpha^-1
  weak absorption   (alpha*d << 1):   EQE ~ f_path * (average fc) * alpha * d

so the intercept of IQE vs alpha^-1 gives the collection efficiency of carriers
generated right at the front of the absorber, and its slope gives how fast
collection degrades with generation depth.

The weak-absorption slope is two things multiplied together, and since 5.6 they are
read separately. The absorber takes f_path * alpha * d of the incident light, f_path
being the light-path enhancement of the stack, so 1 - R - T = A_par + f_path * alpha * d
against alpha is a line whose slope gives f_path and whose intercept gives the
parasitic absorptance. The EQE is that absorbed light times the average collection,
so EQE against alpha is a line through the origin and its slope divided by the first
slope is <fc>. Reading the EQE slope as <fc> * d, as 5.5 and earlier did, put f_path
(1.6 to 2.1 on the bundled device) into <fc>.

The important physical point about this port: what EQE is divided by.

The original standalone script used

    IQE = EQE / (1 - R - T)

which attributes every non-reflected, non-transmitted photon to the absorber,
so parasitic absorption in the electrodes and transport layers is folded into
the denominator and IQE comes out too low, wavelength-dependently.

Here that absorbed fraction gains a second factor:

    IQE = EQE / [ (1 - R - T) * Tf ]

Tf(lambda) is the transmittance of the front stack up to the absorber, computed
by TMM (see stack.front_stack_transmission) with the absorber treated as a
semi-infinite exit medium and normalized as T/(1-R), so it is the fraction of
the *non-reflected* light that actually reaches the absorber. The two factors
compose cleanly: (1-R-T) takes EQE from "per incident photon" to "per photon
absorbed in the device", and Tf takes it from there to "per photon absorbed in
the absorber", which is the quantity Taretto's slab derivation needs. Because Tf
is normalized rather than absolute, no reflection correction is applied twice.

Tf is only meaningful once the stack thicknesses have been fitted to measured
reflectance, which is why this module is fed from the TMM fit. Note that Tf
depends only on the layers in front of the absorber: the absorber is
semi-infinite in that calculation, so its own thickness cannot change Tf, and a
per-device Tf requires fitting a front-stack layer.

Nothing in here imports Qt or matplotlib, so the same code path serves the GUI
tab and headless batch processing.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from .measurement_error import describe_reduced_chi2

from .bandgap import HC_EV_NM, eg_pv_from_eqe
from .fitutils import _fit, best_linear_window
from .fitting import ExperimentalData, FitConfig, run_fit
from .moment import mean_generation_depth_nm
from .stack import front_stack_transmission, run_tmm


# ---------------------------------------------------------------------------
# optics helpers
# ---------------------------------------------------------------------------


def alpha_from_k(k: np.ndarray, wavelength_nm: np.ndarray) -> np.ndarray:
    """Absorption coefficient in cm^-1 from the extinction coefficient k."""
    wavelength_cm = wavelength_nm * 1e-7
    return 4 * np.pi * k / wavelength_cm


#: How much of a column has to exceed 1 before it is read as a percentage.
#:
#: The rule was `max > 1`, and one point decided it. A measured reflectance in
#: fractions lives in [0, 1] and steps outside only where the instrument runs
#: out of signal: on the file that brought this to light, 115 of 116 points sit
#: between 0.067 and 0.36, and one point at 825 nm reads 1.047 because the lamp
#: and the detector have both collapsed there. That single point divided the
#: whole column by a hundred, so a reflectance of 0.21 was modeled as 0.0021
#: and drew as a flat line on zero, with the residual panel reporting the
#: model's own 80 percentage points as the disagreement.
#:
#: A real percentage column is not like that. Every point of it is above 1
#: except where the quantity itself is near zero, so the two cases are far
#: apart and any threshold in between separates them. A tenth is used because
#: it tolerates a scale where a genuine tail sits under 1 while still refusing
#: to be decided by noise.
PERCENT_FRACTION_ABOVE_ONE = 0.10


def looks_like_percent(values: np.ndarray) -> bool:
    """Whether a measured R or T column is on a 0 to 100 scale."""
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return False
    return float((finite > 1.0).mean()) > PERCENT_FRACTION_ABOVE_ONE


def as_fraction(values: np.ndarray) -> np.ndarray:
    """Percent-or-fraction autodetection, robust to a few out-of-range points."""
    values = np.asarray(values, dtype=float)
    return values / 100.0 if looks_like_percent(values) else values


ABSORBED_FRACTION_MODES = ("rt_apar", "rt_tf", "rt", "tf")


def absorbed_fraction(
    Tf: np.ndarray,
    R_meas: np.ndarray | None = None,
    T_meas: np.ndarray | None = None,
    mode: str = "rt_tf",
    A_par: np.ndarray | None = None,
) -> np.ndarray:
    """
    Fraction of the incident photons that end up absorbed in the absorber, on the
    EQE wavelength grid. This is what EQE is divided by to give IQE.

    mode="rt_tf" (default):
        (1 - R - T) * Tf
        The first factor is the conventional reflection/transmission correction
        using the device's own measured R and T, giving electrons per photon
        absorbed anywhere in the device. Multiplying by Tf, the fraction of the
        non-reflected light that reaches the absorber, converts that to
        electrons per photon absorbed in the absorber. The two factors compose
        because Tf is normalized as T/(1-R), not absolute.

    mode="rt_apar":
        (1 - R - T) - A_par
        The parasitic absorptance A_par is what every layer other than the
        absorber takes, summed, straight from the TMM. Subtracting it from the
        measured (1 - R - T) leaves the photons absorbed in the absorber itself,
        which is the most direct construction of the three: it needs no
        semi-infinite approximation, and unlike Tf it also accounts for the layers
        BEHIND the absorber, which for a metal-backed cell is where much of the
        parasitic loss sits.

        A_par carries any scattered component automatically. With a rough
        interface enabled, apply_roughness has already redistributed the
        non-specular flux into the per-layer absorptances before they are summed
        here, so diffusely coupled light is counted where it is absorbed rather
        than being lost.

    mode="rt":
        (1 - R - T) alone, the whole device rather than the absorber. This is
        the ordinary internal quantum efficiency: electrons out per photon
        absorbed anywhere in the stack.

        It needs no model at all, which is its point. The other two active-layer
        modes each require the transfer-matrix solve to be right about something
        the measurement does not contain, Tf in one case and the parasitic
        absorptance in the other, so a wrong optical constant moves the answer.
        This one is measured end to end.

        What it costs is that every parasitically absorbed photon is counted as
        if it had reached the absorber, so the IQE it reports is a lower bound on
        the absorber's own and the gap between them is exactly A_par. Use it when
        the parasitic layers are thin or well known to be weakly absorbing, and
        when the question is what the device does rather than what the absorber
        does.

    mode="tf":
        Tf alone. Leaves the reflection loss in the numerator; kept only so old
        results can be reproduced.
    """
    if mode not in ABSORBED_FRACTION_MODES:
        raise ValueError(f"mode must be one of {ABSORBED_FRACTION_MODES}, got {mode!r}")

    Tf = np.asarray(Tf, dtype=float)
    if mode == "tf":
        return Tf

    R = np.zeros_like(Tf) if R_meas is None else as_fraction(R_meas)
    T = np.zeros_like(Tf) if T_meas is None else as_fraction(T_meas)
    if mode == "rt_apar":
        if A_par is None:
            raise ValueError("mode 'rt_apar' needs the parasitic absorptance A_par")
        return np.clip(1.0 - R - T - np.asarray(A_par, dtype=float), 0.0, None)
    if mode == "rt":
        return np.clip(1.0 - R - T, 0.0, None)
    return (1.0 - R - T) * Tf


def compute_iqe(
    eqe: np.ndarray,
    Tf: np.ndarray,
    R_meas: np.ndarray | None = None,
    T_meas: np.ndarray | None = None,
    mode: str = "rt_tf",
    clip_max: float = 1.2,
    floor: float = 1e-6,
    A_par: np.ndarray | None = None,
) -> np.ndarray:
    """
    IQE = EQE / absorbed fraction, with EQE, R and T autodetected as percent or
    fraction.

    Points where the absorbed fraction falls to or below `floor` are returned as NaN
    rather than inf, so a wavelength range where no light reaches the absorber
    cannot silently poison a downstream fit.
    """
    eqe = as_fraction(eqe)
    frac = absorbed_fraction(Tf, R_meas, T_meas, mode=mode, A_par=A_par)
    with np.errstate(invalid="ignore", divide="ignore"):
        iqe = np.where(frac > floor, eqe / np.where(frac > floor, frac, 1.0), np.nan)
    return np.clip(iqe, 0.0, clip_max)


# ---------------------------------------------------------------------------
# fit results
# ---------------------------------------------------------------------------


@dataclass
class StrongFit:
    """
    IQE vs alpha^-1 near the origin: intercept is fc(0), slope is fc'(0).

    fc(0) carries two separate error bars and they answer different questions.

    fc0_se is the regression standard error of the intercept inside the window
    that was used. It is a statistical quantity: how much the scatter of the
    points allows the extrapolated intercept to move. It grows with the distance
    from the window to the origin, which is correct, because the window sits
    between 0.2d and 0.5d and fc(0) is read at alpha^-1 = 0.

    fc0_lo/fc0_hi come from every window whose residual standard error is not
    significantly worse than the best one, by an F test on the variance ratio.
    Those windows are indistinguishable by the criterion used to pick between
    them, so their spread is the part of fc(0) that the data does not determine.
    It is usually the larger of the two and it is the one to quote in a paper.

    Neither of these covers the x axis. alpha^-1 is derived from a tabulated k
    and the fit treats it as exact; tmm.uncertainty propagates that error, and
    because it re-runs the window search inside every realization the interval it
    reports already contains fc0_syst. The two must not be added.

    The slope does not carry the same error as the intercept. Scaling k rescales
    the alpha^-1 axis, which leaves the value at alpha^-1 = 0 alone and multiplies
    the slope by the same factor, so a calibration error on the nk table lands
    almost entirely on fc'(0). See tmm.uncertainty for the propagation.
    """
    fc0: float = np.nan
    fc_prime: float = np.nan
    r2: float = np.nan
    window_nm: tuple[float, float] | None = None
    n_points: int = 0
    fc0_se: float = np.nan          # statistical, within the chosen window
    fc_prime_se: float = np.nan
    resid_se: float = np.nan        # scatter about the fitted line, the selection
                                    # criterion; R2 is reported but never compared
    fc0_lo: float = np.nan          # systematic, across the near-best windows
    fc0_hi: float = np.nan
    fc_prime_lo: float = np.nan
    fc_prime_hi: float = np.nan
    n_windows: int = 0
    message: str = ""
    # Set when the extrapolation is not supported by the data it was taken
    # from: the window is far from the origin compared with its own width, the
    # measurement never generates near the illuminated face, or the intercept
    # had to be reported outside [0, 1]. The number is still here, because it
    # is the best the data allows and the message says so, but everything that
    # draws or tabulates it should mark it rather than presenting it like a
    # measured quantity.
    unsupported: str = ""
    # A long extrapolation that the tied windows agree on (FC0_SPREAD_LIMIT):
    # said where fC(0) is drawn, with their range, but not marked as unsupported.
    caution: str = ""

    @property
    def fc0_syst(self) -> float:
        """Half the spread over the admissible windows."""
        if not (np.isfinite(self.fc0_lo) and np.isfinite(self.fc0_hi)):
            return np.nan
        return 0.5 * (self.fc0_hi - self.fc0_lo)

    @property
    def fc0_total(self) -> float:
        """Statistical and systematic added in quadrature, for a single number."""
        parts = [v for v in (self.fc0_se, self.fc0_syst) if np.isfinite(v)]
        return float(np.sqrt(sum(v ** 2 for v in parts))) if parts else np.nan

    def fc0_text(self) -> str:
        """fc(0) with both error bars, in the form used in the table and exports."""
        if not np.isfinite(self.fc0):
            return "-"
        if not np.isfinite(self.fc0_total):
            return f"{self.fc0:.4f}"
        return (f"{self.fc0:.4f} +/- {self.fc0_total:.4f} "
                f"(stat {self.fc0_se:.4f}, syst {self.fc0_syst:.4f})")


@dataclass
class WeakFit:
    """
    The weakly absorbed tail, read in two steps over one window of alpha.

    1 - R - T against alpha, a line with an intercept:  A_par + f_path * alpha * d.
    EQE against alpha, a line through the origin:  f_path * <fc> * alpha * d.
    """
    #: slope of the EQE line through the origin, f_path * <fc> * d, in nm
    slope_nm: float = np.nan
    #: 0 when there is a fit: the line goes through the origin
    intercept: float = np.nan
    r2: float = np.nan           # of the EQE line
    window_cm1: tuple[float, float] | None = None
    x_fit: np.ndarray | None = None
    n_points: int = 0
    mean_fc: float = np.nan      # <fc>, the ratio of the two slopes
    mean_fc_lo: float = np.nan   # across the near-best windows
    mean_fc_hi: float = np.nan
    n_windows: int = 0
    message: str = ""
    #: light-path enhancement, slope of 1 - R - T against alpha divided by d
    f_path: float = np.nan
    #: intercept of that line: the mean parasitic absorptance at weak absorption
    a_par: float = np.nan
    abs_slope_nm: float = np.nan  # f_path * d, in nm
    abs_r2: float = np.nan        # of the 1 - R - T line
    #: what the two lines say is wrong, one short clause each; WEAK_REMEDY follows
    warnings: list = field(default_factory=list)


@dataclass
class UrbachFit:
    EU_eV: float = np.nan
    slope: float = np.nan
    intercept: float = np.nan
    r2: float = np.nan
    n_points: int = 0
    window_ev: tuple | None = None
    EU_lo_eV: float = np.nan     # across the near-best windows
    EU_hi_eV: float = np.nan
    n_windows: int = 0
    message: str = ""


@dataclass
class DeviceResult:
    label: str
    wavelength_nm: np.ndarray
    eqe: np.ndarray
    Tf: np.ndarray
    iqe: np.ndarray
    alpha_cm1: np.ndarray
    thickness_nm: float
    absorbed_fraction: np.ndarray | None = None
    iqe_overall: np.ndarray | None = None   # EQE/(1-R-T), whole device
    A_par: np.ndarray | None = None         # parasitic absorptance, modeled
    mode: str = "rt_tf"
    # diagnostics: everything the consistency checks need, on the measurement grid
    R_used: np.ndarray | None = None        # measured R, as a fraction
    T_used: np.ndarray | None = None        # the T that entered the (1-R-T) factor
    A_active: np.ndarray | None = None      # modeled absorptance of the absorber
    R_model: np.ndarray | None = None       # modeled reflectance of the full stack
    T_model: np.ndarray | None = None       # modeled transmittance of the full stack
    #: which spectra the thickness fit matched, "R", "T" or "RT"; empty when no
    #: thickness was fitted
    fit_target: str = ""
    #: True when no T was measured and the modeled one stood in for it
    t_was_modelled: bool = False
    echeck_max: float = np.nan              # worst |R+T+sum(A)-1| of that solve
    # <x>, first moment of the generation profile in the absorber, on the
    # measurement grid. The variable IQE is linear in to first order; alpha^-1 is
    # its semi-infinite approximation. Diagnostic only: the fits use alpha^-1.
    mean_depth_nm: np.ndarray | None = None
    scattered_fraction: np.ndarray | None = None   # share of <x> owed to the diffuse channel
    # the same strong-absorption fit run against <x> instead of alpha^-1, for
    # comparison. `strong` remains the reported one.
    strong_moment: "StrongFit | None" = None
    min_points: int = 0                     # shortest fc window, set by the grid step
    strong_min_points: int = 0              # shortest strong window (STRONG_MIN_SPAN_NM)
    #: True where A_par / A_act is within the limit, so the point may enter the
    #: automatic strong-absorption search; None when no limit applies.
    strong_keep: "np.ndarray | None" = None
    apar_ratio_limit: "float | None" = None
    eg_pv_ev: float = np.nan          # from the EQE edge, dEQE/dE peak
    eg_pv_fwhm_ev: float = np.nan
    strong: StrongFit = field(default_factory=StrongFit)
    weak: WeakFit = field(default_factory=WeakFit)
    urbach: UrbachFit = field(default_factory=UrbachFit)
    fitted_thicknesses: dict[int, float] = field(default_factory=dict)
    fit_at_bound: dict = field(default_factory=dict)   # layer -> "min" | "max"
    fit_cost: float = np.nan
    fit_success: bool = False
    #: chi-square per degree of freedom of the thickness fit, when it was
    #: weighted by measurement errors; nan otherwise.
    fit_chi2_reduced: float = np.nan
    #: One-sigma statistical error of each fitted thickness, layer -> nm, and
    #: the same multiplied by sqrt(chi2/dof); see tmm.fitting.statistical_errors.
    fit_stat_errors: dict = field(default_factory=dict)
    fit_stat_errors_scaled: dict = field(default_factory=dict)
    fit_stat_basis: str = ""
    #: The stated error of each measured R point, for error bars; None when no
    #: R error was entered.
    R_sigma: np.ndarray | None = None
    T_sigma: np.ndarray | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def traffic_light(self) -> str:
        return traffic_light(self.strong.fc0, self.strong.fc_prime, self.urbach.EU_eV)

    def summary_row(self) -> dict:
        # Both abscissae, side by side. The alpha^-1 fit is the reported one and
        # the <x> fit is the same window search run against the first moment of
        # the generation profile; alpha^-1 is what <x> reduces to for a
        # semi-infinite slab, so the pair of columns is the size of that
        # approximation for this device. See tmm.moment.
        moment = self.strong_moment
        nan = float("nan")
        return {
            "Device": self.label,
            "Thickness (nm)": self.thickness_nm,
            # Every layer the reflectance fit moved, not only the absorber,
            # because with two or three layers free the absorber alone does
            # not say whether the fit was sensible. Formatted here rather
            # than in the table so the exported file carries it too.
            "Fitted thicknesses (nm)": ", ".join(
                f"[{i}] {v:.0f}" + (
                    f" ± {'<1' if self.fit_stat_errors[i] < 0.5 else f'{self.fit_stat_errors[i]:.0f}'}"
                    if np.isfinite(self.fit_stat_errors.get(i, np.nan)) else "")
                for i, v in sorted(self.fitted_thicknesses.items())
            ) if self.fitted_thicknesses else "",
            "fC(0) vs α⁻¹": self.strong.fc0,
            "fC(0) vs ⟨x⟩": moment.fc0 if moment else nan,
            "fC(0) stat": self.strong.fc0_se,
            "fC(0) syst": self.strong.fc0_syst,
            "fC(0) syst vs ⟨x⟩": moment.fc0_syst if moment else nan,
            "fC'(0) vs α⁻¹ (nm⁻¹)": self.strong.fc_prime,
            "fC'(0) vs ⟨x⟩ (nm⁻¹)": moment.fc_prime if moment else nan,
            "R² strong": self.strong.r2,
            # <fC>, not the slope. The slope is a length, <fC> times the
            # absorber thickness, and it was being reported under a header
            # that has always read <fC> and a tooltip that has always said
            # the division had been done. WeakFit.mean_fc is that division,
            # computed since 4.x and until now used only by the consistency
            # checks, which is why the two disagreed without either looking
            # wrong on its own.
            "Average fC": self.weak.mean_fc,
            "Weak-fit slope (nm)": self.weak.slope_nm,
            "R² weak": self.weak.r2,
            "f_path": self.weak.f_path,
            "A_par low α": self.weak.a_par,
            "Eg,PV (eV)": self.eg_pv_ev,
            "mean A_par": (float(np.nanmean(self.A_par))
                           if self.A_par is not None else float("nan")),
            "Urbach (meV)": self.urbach.EU_eV * 1000,
            "R² Urbach": self.urbach.r2,
            "R fit cost": self.fit_cost,
            "Performance": self.traffic_light,
        }


# ---------------------------------------------------------------------------
# how short a fit window may be
# ---------------------------------------------------------------------------

MIN_FIT_SPAN_NM = 50.0

#: Shortest strong-absorption window, as a span of wavelength (2026-11-19).
#: Herman found the automatic window too narrow: ten points at a 5 nm step,
#: 100-140 nm of alpha^-1 on the example. 75 nm of spectrum is 15 points at
#: 5 nm; on the example the tied windows then spread fC(0) over 0.912-0.955
#: instead of 0.891-0.962, at the same best window.
STRONG_MIN_SPAN_NM = 75.0

#: Default limit on A_par / A_act for the points the strong-absorption window
#: may use (2026-11-19, Herman). Where the layers outside the absorber take
#: more than a tenth of what the absorber takes, the IQE is a measured EQE
#: divided by an absorptance the optical model had to apportion, and the
#: points near alpha^-1 = 0 are where that happens (front contact and
#: transport layer absorb in the blue). This limit replaces the fixed lower
#: bound of 0.2 d: the window may start wherever the parasitic absorption
#: allows, and on the example it now starts at 65 nm instead of 100 nm. The
#: IQE tab sets it with the same control that shades those wavelengths red.
PARASITIC_RATIO_LIMIT = 0.10


def parasitic_ratio(A_par, A_act) -> np.ndarray:
    """A_par / A_act per wavelength; infinite where the absorber takes nothing."""
    A_par = np.asarray(A_par, dtype=float)
    A_act = np.asarray(A_act, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(A_act > 0, A_par / np.where(A_act > 0, A_act, 1.0), np.inf)
    return out

# How far the strong-absorption intercept may be carried beyond the data that
# supports it. The fit reports fC at x = 0, but the window sits at some distance
# from the origin, and the ratio of that distance to the window's own width is
# the lever arm on the extrapolation. On one measured cell the search returned a
# window 5 nm wide whose near edge was 81 nm from the origin: a lever arm of 15,
# from which an intercept of -0.80 came out looking like a result. Above this
# ratio the number is still reported, because the window may be the best the
# data allows, but the message says what it rests on.
LEVER_ARM_RATIO = 3.0

# When a window sits past LEVER_ARM_RATIO, how much the windows the search could
# not tell apart disagree on fC(0) decides what the long extrapolation costs.
# The window search puts its center at d/4 with a floor at 0.2d and a 50 nm
# minimum, so on a perovskite almost every device sits about three widths out;
# the flag then fired on nearly all of them and said "unsupported" about numbers
# whose tied windows agreed within 0.04. Since 5.4.16 it quotes that range, and
# calls fC(0) unsupported only when the range's half-width exceeds this.
FC0_SPREAD_LIMIT = 0.05

# The strong-absorption expansion is anchored at the illuminated face, so the
# measurement has to put the generation there for at least some wavelengths.
# When the shortest absorption length in the whole scan is a large fraction of
# the absorber thickness, the light is never absorbed near the front, every
# window sits in the middle of the film and fC(0) is an extrapolation into a
# region the experiment never sampled. Perovskite on a 5 nm wavelength grid hits
# this easily: alpha peaks near 2e5 cm^-1, so 1/alpha bottoms out around 50 nm
# and a 250 nm absorber never sees the front.
FRONT_REACH_FRAC = 0.15

#: How a fit says its window was supplied rather than searched for.
#:
#: These messages travel in the same list as the genuine warnings, and the GUI
#: was showing the whole list under the heading "Fit warnings". A confirmation
#: that an override took effect, filed as a warning among real ones, is how a
#: working feature came to be reported as doing nothing. The marker lets the
#: interface separate the two without matching on prose.
HAND_SET_PREFIX = "window set by hand"


def min_points_for_grid(wavelength_nm, span_nm: float = MIN_FIT_SPAN_NM,
                        floor: int = 5) -> int:
    """
    Shortest fit window, in points, that still covers `span_nm` of spectrum.

    A five-point window means something different on every measurement grid. At a
    10 nm step it spans 40 nm and is a real spectral feature. At a 5 nm step it
    spans 20 nm, and at 1 nm it spans 4 nm, which is narrower than any structure
    an EQE curve contains and is fitted with R above 0.99 by noise alone. Since
    the window search keeps whichever window fits best, the shortest allowed
    window is where a spurious answer enters, and leaving it at a fixed count
    makes the tool progressively less trustworthy as the measurement gets finer.

    Tying the minimum to the grid holds the window at a fixed piece of spectrum:

        step 10 nm  ->   5 points        step 2 nm  ->  25 points
        step  5 nm  ->  10 points        step 1 nm  ->  50 points

    The step is measured from the data with a median, so an instrument grid that
    drifts slightly (these logs vary between 4.92 and 5.08 nm) reads as 5 nm.

    The floor of five points is kept for coarse grids: below that the regression
    has too few degrees of freedom for its R to mean anything, whatever the span.
    """
    lam = np.asarray(wavelength_nm, dtype=float)
    lam = np.sort(lam[np.isfinite(lam)])
    if lam.size < 2:
        return floor
    step = float(np.median(np.diff(lam)))
    if not np.isfinite(step) or step <= 0:
        return floor
    return max(floor, int(np.ceil(span_nm / step)))


def _relax_min_points(requested: int, available: int, floor: int = 5):
    """
    Never demand more points than the window actually holds.

    The search needs a couple of points of freedom beyond the shortest window, so
    a band holding exactly `requested` points would otherwise return nothing at
    all. Relaxing and saying so is better than failing silently, and better than
    ignoring the grid rule, which is why the relaxation is reported rather than
    applied quietly. It is still stricter than the old fixed five.
    """
    if available >= requested + 2:
        return requested, ""
    usable = max(floor, available - 2)
    if usable >= requested:
        return requested, ""
    return usable, (f"the band holds only {available} points, so the {requested}-point "
                    f"minimum set by the measurement step was relaxed to {usable}")


# ---------------------------------------------------------------------------
# fits (algorithms preserved from the standalone script so old numbers stay
# reproducible; only the failure-path return arity and NaN handling changed)
# ---------------------------------------------------------------------------


#: Largest Urbach energy that can still be a band tail, in eV. Chosen an order
#: of magnitude above anything real: measured tails run from about 15 meV in a
#: good film to 100 meV in a poor one, so half an electronvolt cannot be one.
MAX_URBACH_EV = 0.5

#: What an explicit window means, everywhere one is accepted.
#:
#: Passing a window replaces the search, it does not bias it. The automatic
#: window logic picks a sub-range by residual standard error inside physical
#: bounds; a user who supplies a range is saying "fit exactly these points", and
#: anything else would leave them unable to reproduce a number they can see on
#: the plot. So the range is masked and then fitted whole, with min_points and
#: max_points both set to the number of points inside it, which is the one
#: window the search can return.
#:
#: The physical bounds are not re-imposed on top. They exist to stop an
#: automatic search wandering somewhere the expansion does not hold, and a
#: person overriding the window has taken that responsibility on. Where the
#: range they ask for is outside those bounds the fit still runs and the
#: returned window says where it actually sat.


def _lever_grade(x_range, fc0_lo: float, fc0_hi: float, n_windows: int):
    """
    The lever-arm flag of a window, as (text, unsupported): ("", False) when the
    window is close enough to the origin.

    The text quotes the fC(0) range over the tied windows when there are any,
    and the extrapolation counts as unsupported only when that range is wider
    than FC0_SPREAD_LIMIT either side, or when there is no range to judge by (a
    window typed by hand is one window).
    """
    x_lo, x_hi = (float(x_range[0]), float(x_range[1])) if x_range else (np.nan, np.nan)
    span = x_hi - x_lo
    if not (np.isfinite(span) and span > 0 and x_lo > LEVER_ARM_RATIO * span):
        return "", False
    text = f"extrapolated {x_lo / span:.0f}x past a {span:.0f} nm window"
    if n_windows >= 2 and np.isfinite(fc0_lo) and np.isfinite(fc0_hi):
        text += f"; the {n_windows} tied windows give fC(0) {fc0_lo:.3f} to {fc0_hi:.3f}"
        return text, 0.5 * (fc0_hi - fc0_lo) > FC0_SPREAD_LIMIT
    return text, True


def _extrapolation_notes(x_range, closest: float, thickness_nm: float,
                         note: str, unsupported: str = "", spread=None):
    """
    What the reported intercept rests on, as a sentence, a short flag and a
    caution: (note, unsupported, caution).

    Both facts are properties of the data rather than of the fit, and neither
    changes the number: they change how much of it to believe, which is what a
    message is for. Applied to a hand-set window as well as to a searched one,
    because typing a range in by hand does not move it closer to the origin.
    A long lever arm whose tied windows agree on fC(0) is a caution, said with
    the range, rather than a flag (see FC0_SPREAD_LIMIT).
    """
    x_lo, x_hi = (float(x_range[0]), float(x_range[1])) if x_range else (np.nan, np.nan)
    span = x_hi - x_lo
    caution = ""
    lo, hi, n = ((spread.intercept_lo, spread.intercept_hi, spread.n_windows)
                 if spread is not None else (np.nan, np.nan, 0))
    lever, lever_unsupported = _lever_grade(x_range, lo, hi, n)
    if lever:
        if lever_unsupported:
            unsupported = unsupported or lever
        else:
            caution = lever
        arm = (f"the fitted window spans {span:.0f} nm and its near edge sits "
               f"{x_lo:.0f} nm from x = 0, so fC(0) is carried "
               f"{x_lo / span:.0f} times the length of the data behind it")
        note = f"{note}; {arm}" if note else arm
    if thickness_nm and thickness_nm > 0 and closest > FRONT_REACH_FRAC * thickness_nm:
        unsupported = unsupported or (f"nothing generated within {closest:.0f} nm "
                                      f"of the front")
        reach = (f"generation never gets closer than {closest:.0f} nm to the "
                 f"illuminated face of a {thickness_nm:.0f} nm absorber, so no "
                 f"wavelength in this scan probes the front and fC(0) is an "
                 f"extrapolation into a region the measurement did not sample")
        note = f"{note}; {reach}" if note else reach
    return note, unsupported, caution


def strong_fit(alpha: np.ndarray, iqe: np.ndarray, thickness_nm: float,
               lo_frac: float = 0.0, hi_frac: float = 0.50,
               target_frac: float = 0.25, r2_tolerance: float = 0.02,
               max_fc0: float = 1.0, min_fc0: float = 0.0, min_points: int = 5,
               window: tuple[float, float] | None = None,
               keep: np.ndarray | None = None) -> StrongFit:
    """
    IQE against alpha^-1 near the origin, where the Taretto expansion

        IQE ~= fc(0) + fc'(0) * alpha^-1        with fc'(0) < 0

    holds. The intercept is the collection efficiency at the illuminated face and
    the slope says how fast it decays with generation depth.

    The window is searched by residual standard error, the same way the Tauc and
    Urbach fits do it, rather than scored by the old heuristic
    `r2 / (1 + 50*curvature + 0.03*mean(x))`. That heuristic was the least
    principled window logic left in the tool and it sat under the number most
    likely to be published: across the bundled devices it returned R values of
    0.99, 0.81, 0.92, 0.50 and 0.84, and reported an fc(0) from the 0.50 fit with
    nothing marking it as unusable.

    Where the window sits is physics, not statistics, so it is constrained rather
    than left to R alone:

      hi_frac      hard upper bound, alpha^-1 < d/2. Past that the first-order
                   expansion has expired and the curve bends.
      lo_frac      hard lower bound as a fraction of d, 0 since 2026-11-19.
                   It was 0.2*d. Near the origin the expansion is best, but the
                   IQE there is least reliable, because the front layers absorb
                   in the blue and the optical model has to apportion the light.
                   That is now handled by `keep`: points where A_par / A_act
                   exceeds PARASITIC_RATIO_LIMIT are left out of the search,
                   wherever they fall, so the window starts where the parasitic
                   absorption allows rather than at a fixed fraction of d.
      keep         boolean mask on the input points, True where a point may
                   enter the automatic search (the parasitic-ratio test). A
                   window set by hand ignores it.
      min_fc0      hard lower bound on the reported intercept, 0 by default.
                   A collection efficiency cannot be negative, so a window
                   extrapolating below zero is rejected the same way one
                   extrapolating above one is.
      target_frac  preferred center, alpha^-1 ~ d/4. Among windows fitting within
                   r2_tolerance of the best, the one centered nearest here wins.
      r2_tolerance accepted and ignored, kept so an older call still runs. Window
                   comparison no longer uses R at all: see fitutils for why it
                   cannot be compared across windows of different span, and for
                   the measured size of the bias it caused.

    Choosing the window this way also makes fc'(0) consistent between devices.
    With the old heuristic it scattered from -1.1e-4 to -9.5e-4 across a solvent
    series that differs only in processing; it now spans -1.1e-4 to -2.9e-4.

    The line is not required to fall. Until 4.78 it was, on the reasoning that a
    rising line would mean collection improving with depth; but that is a
    statement about the device rather than about the expansion, which is a first
    order Taylor series and carries no sign. The constraint was also deciding
    answers: on the IAAc cell of the case study a rising window fits better, and
    requiring a fall moved fC(0) from 0.954 to 0.985, five times that device's
    own systematic uncertainty. A rising window is reported in the fit message,
    since collection improving with depth is worth knowing about: it is what a
    recombining front interface looks like.
    """
    alpha = np.asarray(alpha, dtype=float)
    iqe = np.asarray(iqe, dtype=float)

    good = np.isfinite(alpha) & np.isfinite(iqe) & (alpha > 0)
    if keep is not None:
        keep = np.asarray(keep, dtype=bool)[good]
    alpha, iqe = alpha[good], iqe[good]
    if alpha.size == 0:
        return StrongFit(message="no finite points")

    return strong_fit_on_depth(1e7 / alpha, iqe, thickness_nm, lo_frac=lo_frac,
                               hi_frac=hi_frac, target_frac=target_frac,
                               r2_tolerance=r2_tolerance, max_fc0=max_fc0,
                               min_fc0=min_fc0, min_points=min_points,
                               window=window, keep=keep)


def strong_fit_on_depth(depth_nm: np.ndarray, iqe: np.ndarray, thickness_nm: float,
                        lo_frac: float = 0.0, hi_frac: float = 0.50,
                        target_frac: float = 0.25, r2_tolerance: float = 0.02,
                        max_fc0: float = 1.0, min_fc0: float = 0.0,
                        min_points: int = 5,
                        window: tuple[float, float] | None = None,
                        keep: np.ndarray | None = None) -> StrongFit:
    """
    The same fit as `strong_fit`, against a depth supplied directly.

    `strong_fit` passes alpha^-1. The other caller passes <x>, the first moment of
    the generation profile, which is the variable the expansion is actually linear
    in; alpha^-1 is its semi-infinite Beer-Lambert approximation. See tmm.moment.

    Everything else is identical on purpose, window bounds and search included, so
    a difference between the two answers is a difference of abscissa and not of
    method.
    """
    depth_nm = np.asarray(depth_nm, dtype=float)
    iqe = np.asarray(iqe, dtype=float)

    good = np.isfinite(depth_nm) & np.isfinite(iqe) & (depth_nm > 0)
    if keep is not None and window is None:
        keep = np.asarray(keep, dtype=bool)
        if keep.shape == good.shape:
            dropped = int((good & ~keep).sum())
            good = good & keep
        else:
            dropped = 0
    else:
        dropped = 0
    depth_nm, iqe = depth_nm[good], iqe[good]
    if depth_nm.size == 0:
        return StrongFit(message="no point passes the parasitic-absorption limit"
                         if dropped else "no finite points")

    # the closest the measurement ever brings generation to the illuminated
    # face, kept before the window mask throws the rest away
    closest = float(np.min(depth_nm))

    order = np.argsort(depth_nm)
    alpha_inv, iqe = depth_nm[order], iqe[order]

    if window is not None:
        lo, hi = float(min(window)), float(max(window))
    else:
        lo, hi = thickness_nm * lo_frac, thickness_nm * hi_frac
    mask = (alpha_inv >= lo) & (alpha_inv <= hi)
    alpha_inv, iqe = alpha_inv[mask], iqe[mask]

    if window is not None:
        # See OVERRIDE: exactly these points, fitted whole.
        if alpha_inv.size < 3:
            plural = "" if alpha_inv.size == 1 else "s"
            return StrongFit(message=f"only {alpha_inv.size} point{plural} in the "
                                     f"{lo:.0f}-{hi:.0f} nm window you asked for")
        # Every sign filter off. require_positive_slope defaults to True, so
        # leaving it alone refused every hand-set window on this fit, whose
        # slope is negative by construction. A user who asks for a range gets
        # the line through it, and the sign is theirs to judge.
        win = best_linear_window(alpha_inv, iqe, min_points=alpha_inv.size,
                                 max_points=alpha_inv.size, slope_sign=None,
                                 require_positive_slope=False,
                                 min_x_ratio=None, max_intercept=None)
        if not np.isfinite(win.slope):
            return StrongFit(message=win.message
                             or f"no line could be fitted over {lo:.0f}-{hi:.0f} nm")
        hand_note, hand_flag, hand_caution = _extrapolation_notes(
            win.x_range, closest, thickness_nm,
            f"window set by hand, {lo:.0f}-{hi:.0f} nm")
        spread = win.spread
        return StrongFit(fc0=float(win.intercept), fc_prime=float(win.slope),
                         r2=win.r2, window_nm=win.x_range, n_points=win.n_points,
                         fc0_se=win.se_intercept, fc_prime_se=win.se_slope,
                         resid_se=win.resid_se,
                         fc0_lo=spread.intercept_lo if spread else np.nan,
                         fc0_hi=spread.intercept_hi if spread else np.nan,
                         fc_prime_lo=spread.slope_lo if spread else np.nan,
                         fc_prime_hi=spread.slope_hi if spread else np.nan,
                         n_windows=spread.n_windows if spread else 0,
                         message=hand_note, unsupported=hand_flag,
                         caution=hand_caution)

    min_points, relax_note = _relax_min_points(min_points, alpha_inv.size)
    if alpha_inv.size < min_points + 2:
        return StrongFit(message=f"only {alpha_inv.size} points in the "
                                 f"{lo:.0f}-{hi:.0f} nm window")

    # Both filters off, not just the sign: best_linear_window reads
    # slope_sign=None as "fall back to require_positive_slope", whose default
    # is True, so passing the sign alone asked for a rising line rather than
    # for either. Two of the five devices then found no window at all.
    kwargs = dict(min_points=min_points, slope_sign=None,
                  require_positive_slope=False,
                  prefer_x=target_frac * thickness_nm, r2_tolerance=r2_tolerance)
    win = best_linear_window(alpha_inv, iqe, max_intercept=max_fc0,
                             min_intercept=min_fc0, **kwargs)
    note = relax_note
    unsupported = ""
    if not np.isfinite(win.slope):
        # Nothing in range keeps fc(0) inside [0, 1]; report the best there is,
        # flagged. The lower bound was added after a measured cell returned
        # fc(0) = -0.80 with an eighteen-sigma rising slope and a message that
        # discussed the rise at length without ever saying that a collection
        # efficiency cannot be negative.
        win = best_linear_window(alpha_inv, iqe, **kwargs)
        if not np.isfinite(win.slope):
            return StrongFit(message=win.message or "no linear window found")
        if win.intercept < min_fc0:
            limit = f"fc(0) >= {min_fc0:g}"
        else:
            limit = f"fc(0) <= {max_fc0:g}"
        note = (f"no window in {lo:.0f}-{hi:.0f} nm gives {limit}; "
                f"the best available extrapolates to {win.intercept:.4f}, which is "
                f"unphysical and points at the optical model rather than the fit")
        unsupported = f"fC(0) = {win.intercept:.2f} is outside [0, 1]"


    if np.isfinite(win.slope) and win.slope > 0:
        # Say whether the rise is resolved before calling it one. A window can
        # win with a slope of a tenth of its own standard error, and reporting
        # that as "collection improves with depth" would claim a finding the
        # data does not carry. A rise that IS resolved is worth naming: it is
        # what a front interface recombining faster than diffusion delivers
        # carriers to it looks like, which is the effect the method of [1] was
        # written to detect.
        se = float(getattr(win, "se_slope", float("nan")))
        sigma = abs(win.slope / se) if np.isfinite(se) and se > 0 else float("nan")
        if np.isfinite(sigma) and sigma < 2.0:
            rising = (f"the best window rises, but by {sigma:.1f} of its own "
                      f"standard error, so the slope is not resolved from zero "
                      f"and the sign carries no meaning")
        else:
            rising = (f"the best window rises, by {sigma:.1f} standard errors: "
                      f"collection improves with depth here, which is what a "
                      f"front interface that recombines faster than diffusion "
                      f"supplies it looks like")
        note = f"{note}; {rising}" if note else rising

    note, unsupported, caution = _extrapolation_notes(win.x_range, closest, thickness_nm,
                                                      note, unsupported, spread=win.spread)

    spread = win.spread
    return StrongFit(fc0=float(win.intercept), fc_prime=float(win.slope),
                     r2=win.r2, window_nm=win.x_range, n_points=win.n_points,
                     fc0_se=win.se_intercept, fc_prime_se=win.se_slope,
                     resid_se=win.resid_se,
                     fc0_lo=spread.intercept_lo if spread else np.nan,
                     fc0_hi=spread.intercept_hi if spread else np.nan,
                     fc_prime_lo=spread.slope_lo if spread else np.nan,
                     fc_prime_hi=spread.slope_hi if spread else np.nan,
                     n_windows=spread.n_windows if spread else 0,
                     message=note, unsupported=unsupported, caution=caution)


#: What to do about any of the weak-fit warnings, said once. The fit has no other
#: way out: the window is the only thing a user can change, and when no window gives
#: positive slopes and a positive A_par, the model of the sample is what is wrong.
WEAK_REMEDY = ("Change the fit window by hand; if no window helps, the optical "
               "constants or the model do not apply to the sample under study.")


def _through_origin(x: np.ndarray, y: np.ndarray):
    """Slope of y = s*x by least squares, and the R2 of that line about the mean of y."""
    sxx = float(x @ x)
    if x.size < 3 or sxx <= 0:
        return np.nan, np.nan
    slope = float(x @ y) / sxx
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - float(((y - slope * x) ** 2).sum()) / ss_tot if ss_tot > 0 else np.nan
    return slope, r2


def weak_fit(alpha: np.ndarray, eqe: np.ndarray, absorptance: np.ndarray,
             thickness_nm: float | None = None,
             max_alpha_d: float = 0.3, eqe_floor: float = 1e-4,
             min_alpha_ratio: float = 2.0, min_points: int = 5,
             window: tuple[float, float] | None = None) -> WeakFit:
    """
    The weakly absorbed tail, where alpha*d << 1, read in two steps over one window.

        1 - R - T = A_par + f_path * alpha * d      (a line with an intercept)
        EQE       =         f_path * <fc> * alpha * d   (a line through the origin)

    `absorptance` is 1 - R - T on the same grid as alpha and eqe, as fractions. The
    first line gives f_path = slope/d, and its intercept is the mean parasitic
    absorptance A_par, which cannot be negative. The second gives <fc> =
    slope / (f_path * d), which is the ratio of the two slopes. Both slopes have to be
    positive and A_par has to be too; when one is not, the fit says so in `warnings`
    and the window has to be changed by hand, or the optical constants or the model
    do not describe this sample.

    It is the EQE, not an IQE, that goes in the second line. Every IQE divides the EQE
    by an absorptance that itself rises with alpha, so IQE against alpha is not a line
    through the origin: with EQE/(1 - R - T - A_par) it is flat at <fc>, and with
    EQE/(1 - R - T) the slope is divided by that denominator, which put <fc> at 5.5 to
    5.8 on the bundled device where this reading gives 0.9 to 1.0.

    The window is searched on the EQE line for the smallest residual scatter, as the
    previous version searched the IQE, and then both lines are fitted over it.
    The previous version tried (3, 3000), then (2, 5000), then (1, 10000) cm^-1 and
    returned the first with at least six points, without ever looking at R: a
    window could be badly curved and still be reported.

    The upper limit is set by the physics instead of a constant: the weak
    limit is alpha*d << 1, so the search stops at alpha = max_alpha_d/d. Expressed
    that way it follows the absorber thickness automatically. Without a thickness
    the old 3000 cm^-1 ceiling is used as a fallback.

    Two guards matter here in a way they do not for the other fits. Points below
    eqe_floor are dropped: deep below the gap the EQE is a small number and five noise
    points can produce a high R over a narrow alpha range. And <fc> cannot exceed 1,
    so a fit implying it does is flagged in the result's message.

    min_alpha_ratio is the one that actually rescues this fit. Below the gap the
    tabulated k flatlines, so alpha stops changing while the EQE keeps falling:
    on one device, alpha moved only from 62.7 to 64.2 cm^-1 across five points
    over which the signal changed tenfold, giving R = 0.994 and an implied 87 um
    collection length in a 630 nm film. Requiring the window to span a factor of
    two in alpha removes that whole class of answer.
    """
    alpha = np.asarray(alpha, dtype=float)
    eqe = np.asarray(eqe, dtype=float)
    absn = np.asarray(absorptance, dtype=float)
    finite = np.isfinite(alpha) & np.isfinite(eqe) & np.isfinite(absn)
    # Where the points went, for the message when too few are left: an absorber
    # whose tabulated k is zero below its edge gives alpha = 0 there, which is
    # not a weak-absorption point at all; a Tauc-Lorentz table, zero below its
    # gap, leaves the weak regime almost empty this way.
    n_zero = int((finite & (alpha <= 0)).sum())
    n_noise = int((finite & (alpha > 0) & (eqe <= eqe_floor)).sum())
    lost = "".join([f"; {n_zero} have alpha = 0, where the absorber's k is zero" if n_zero else "",
                    f"; {n_noise} have an EQE under {eqe_floor:g}" if n_noise else ""])
    good = finite & (alpha > 0) & (eqe > eqe_floor)
    alpha, eqe, absn = alpha[good], eqe[good], absn[good]
    # The search needs min_points and some room; a range typed by hand needs
    # three points and has its own check below. Until 5.4.16 this check ran
    # first for both, so a typed range was refused on exactly the devices that
    # need one, those with few weak points, whatever range was typed.
    if window is None and alpha.size < min_points + 2:
        return WeakFit(message=f"only {alpha.size} points above the EQE noise floor{lost}. "
                               f"A range typed by hand, 0 included, is fitted with as "
                               f"few as 3 points")

    order = np.argsort(alpha)
    alpha, eqe, absn = alpha[order], eqe[order], absn[order]

    if window is not None:
        # See OVERRIDE above strong_fit: exactly this range in cm^-1, fitted
        # whole, with the physical alpha*d << 1 ceiling left to the caller.
        alpha_lo, alpha_max = float(min(window)), float(max(window))
        keep = (alpha >= alpha_lo) & (alpha <= alpha_max)
        alpha, eqe, absn = alpha[keep], eqe[keep], absn[keep]
        if alpha.size < 3:
            plural = "" if alpha.size == 1 else "s"
            return WeakFit(message=f"only {alpha.size} point{plural} in the "
                                   f"{alpha_lo:.0f}-{alpha_max:.0f} cm⁻¹ window "
                                   f"you asked for")
        win = best_linear_window(alpha, eqe, min_points=alpha.size,
                                 max_points=alpha.size, slope_sign=None,
                                 require_positive_slope=False,
                                 min_x_ratio=None, max_intercept=None)
        relax_note = (f"window set by hand, {alpha_lo:.0f}-{alpha_max:.0f} cm⁻¹")
    else:
        if thickness_nm and thickness_nm > 0:
            d_cm = thickness_nm * 1e-7
            alpha_max = max_alpha_d / d_cm
        else:
            alpha_max = 3000.0

        keep = alpha <= alpha_max
        alpha, eqe, absn = alpha[keep], eqe[keep], absn[keep]
        min_points, relax_note = _relax_min_points(min_points, alpha.size)
        if alpha.size < min_points + 1:
            return WeakFit(message=f"only {alpha.size} points below alpha = "
                                   f"{alpha_max:.0f} cm⁻¹, where alpha·d = {max_alpha_d:g}"
                                   f"{lost}. A range typed by hand, 0 included, "
                                   f"is fitted with as few as 3 points")

        win = best_linear_window(alpha, eqe, min_points=min_points, slope_sign=+1,
                                 min_x_ratio=min_alpha_ratio)
    if not np.isfinite(win.slope):
        # Say which of the two it is. The window search reports that nothing
        # met its requirements, which is true and tells the user nothing they
        # can act on. When the EQE in the weak tail is above the light the
        # whole device takes, 1 - R - T, that is the whole story and it is a
        # result rather than a failure: more electrons came out than there
        # were photons absorbed anywhere in the device, so the reflectance,
        # the transmittance or the EQE scale is wrong, and no transport fit on
        # top of it would mean anything.
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = eqe[absn > 0] / absn[absn > 0]
        if ratio.size and float(np.median(ratio)) > 1.0:
            return WeakFit(message=(
                f"the EQE in the weak tail is above 1 - R - T, median ratio "
                f"{float(np.median(ratio)):.2f} over {ratio.size} points: the "
                f"measurement returns more electrons than there were photons "
                f"absorbed anywhere in the device, so there is nothing for a "
                f"collection fit to measure. Check R, T and the EQE scale first."))
        return WeakFit(message=win.message or "no rising linear window found")

    def slopes(i: int, j: int):
        """EQE slope through the origin, and 1 - R - T slope, over one window."""
        x = alpha[i:j + 1]
        return _through_origin(x, eqe[i:j + 1])[0], _fit(x, absn[i:j + 1])[0]

    sl = slice(win.start, win.stop + 1)
    x_win = alpha[sl]
    s_eqe, r2_eqe = _through_origin(x_win, eqe[sl])
    s_abs, a_par, r2_abs, _ = _fit(x_win, absn[sl])
    result = WeakFit(slope_nm=float(s_eqe * 1e7), intercept=0.0, r2=float(r2_eqe),
                     window_cm1=win.x_range, x_fit=x_win, n_points=win.n_points,
                     n_windows=win.spread.n_windows if win.spread else 0,
                     message=relax_note, a_par=float(a_par),
                     abs_slope_nm=float(s_abs * 1e7), abs_r2=float(r2_abs))
    warn = result.warnings
    if thickness_nm and thickness_nm > 0:
        result.f_path = result.abs_slope_nm / thickness_nm
    if not s_abs > 0:
        warn.append(f"the slope of 1 - R - T against α is {result.abs_slope_nm:.3g} nm, "
                    f"not positive, so f_path and ⟨fC⟩ cannot be read")
    elif not s_eqe > 0:
        warn.append(f"the slope of the EQE against α is {result.slope_nm:.3g} nm, "
                    f"not positive, so ⟨fC⟩ cannot be read")
    else:
        result.mean_fc = float(s_eqe / s_abs)
        ratios = []
        for i, j in win.tied:
            e, a = slopes(i, j)
            if e > 0 and a > 0:
                ratios.append(e / a)
        if ratios:
            result.mean_fc_lo, result.mean_fc_hi = float(min(ratios)), float(max(ratios))
        if result.mean_fc > 1.05:
            unphysical = (f"implies <fc> = {result.mean_fc:.1f}, which exceeds 1: "
                          f"the weak-absorption window is not resolved in this data")
            result.message = (f"{result.message}; {unphysical}" if result.message
                              else unphysical)
    if not a_par > 0:
        warn.append(f"the intercept of 1 - R - T against α, the mean parasitic "
                    f"absorptance A_par, is {a_par:.3g} and has to be positive")
    return result


def weak_notes(fit: WeakFit | None) -> list:
    """The weak fit's warnings as the notes a result carries, remedy included."""
    return [f"Weak absorption: {w}. {WEAK_REMEDY}" for w in getattr(fit, "warnings", ())]


def urbach_fit(wavelength_nm: np.ndarray, iqe: np.ndarray,
               eg_pv_ev: float | None = None, gap_offset_ev: float = 0.03,
               iqe_floor: float = 1e-5, min_points: int = 5,
               window_nm: tuple[float, float] | None = None) -> UrbachFit:
    """
    Urbach energy from the slope of ln(IQE) against photon energy in the sub-gap tail.

    The window is searched, not assumed. Every contiguous run of at least
    min_points below the gap is fitted and the one whose R is closest to 1 wins.

    gap_offset_ev keeps the search away from the absorption edge itself. The tail
    is exponential only well below the gap; the rounded shoulder immediately below
    it is not Urbach-linear, and including it is what biases the extracted energy
    high. Passing eg_pv_ev (the measured EQE edge) puts that exclusion where the
    device's own gap is rather than at a fixed wavelength.

    Returns EU = 1/slope in eV.
    """
    wavelength_nm = np.asarray(wavelength_nm, dtype=float)
    iqe = np.asarray(iqe, dtype=float)
    energy = HC_EV_NM / wavelength_nm

    good = np.isfinite(energy) & np.isfinite(iqe) & (iqe > iqe_floor)
    if good.sum() < min_points:
        return UrbachFit(message=f"only {int(good.sum())} points above the noise floor")

    E, y = energy[good], np.log(iqe[good])
    order = np.argsort(E)
    E, y = E[order], y[order]

    if eg_pv_ev is not None and np.isfinite(eg_pv_ev):
        cutoff = eg_pv_ev - gap_offset_ev
    else:
        # no measured gap: fall back to the region where IQE has dropped well
        # below its plateau, which is the sub-gap tail by construction
        plateau = np.nanmax(iqe[good])
        below = E[np.log(iqe[good][order]) < np.log(0.1 * plateau)]
        cutoff = float(below.max()) if below.size else float(E.max())

    note = ""
    if window_nm is not None:
        # Given in nanometers, because that is what the plot's own axis and the
        # measurement file are in; converted here, where the fit works in eV.
        # The gap-offset cutoff is not applied on top: see OVERRIDE above.
        lo_nm, hi_nm = float(min(window_nm)), float(max(window_nm))
        keep = (E >= HC_EV_NM / hi_nm) & (E <= HC_EV_NM / lo_nm)
        E, y = E[keep], y[keep]
        if E.size < 3:
            plural = "" if E.size == 1 else "s"
            # Said in eV, because eV is what the box takes and what the panel
            # is drawn on. The window arrives here in nm because that is what
            # the analysis works in.
            return UrbachFit(message=f"only {E.size} point{plural} in the "
                                     f"{HC_EV_NM / hi_nm:.3f}-{HC_EV_NM / lo_nm:.3f} eV "
                                     f"window you asked for")
        win = best_linear_window(E, y, min_points=E.size, max_points=E.size,
                                 require_positive_slope=False, slope_sign=None,
                                 min_x_ratio=None)
        note = (f"window set by hand, {HC_EV_NM / hi_nm:.3f}-"
                f"{HC_EV_NM / lo_nm:.3f} eV")
    else:
        stop = int(np.searchsorted(E, cutoff, side="right"))
        if stop < min_points:
            return UrbachFit(message=f"only {stop} points below {cutoff:.3f} eV; "
                                     f"the sub-gap tail is not resolved")

        win = best_linear_window(E[:stop], y[:stop], min_points=min_points,
                                 require_positive_slope=True)
    if not np.isfinite(win.slope) or win.slope <= 0:
        if window_nm is not None:
            return UrbachFit(message=(
                f"the {min(window_nm):.0f}-{max(window_nm):.0f} nm window you "
                f"asked for gives a falling ln(IQE) against photon energy, so "
                f"it has no Urbach energy: that range is above the absorption "
                f"edge, not in the sub-gap tail"))
        return UrbachFit(message=win.message or "no rising sub-gap window found")

    result = UrbachFit(EU_eV=float(1.0 / win.slope), slope=win.slope,
                       intercept=win.intercept, r2=win.r2, n_points=win.n_points,
                       window_ev=win.x_range,
                       message=note,
                       n_windows=win.spread.n_windows if win.spread else 0)
    # EU = 1/slope, so the ends swap: the steepest admissible line gives the
    # smallest Urbach energy
    if win.spread is not None and np.isfinite(win.spread.slope_lo) and win.spread.slope_lo > 0:
        result.EU_lo_eV = float(1.0 / win.spread.slope_hi)
        result.EU_hi_eV = float(1.0 / win.spread.slope_lo)

    # An Urbach energy is the width of a band tail. Above MAX_URBACH_EV it is
    # not a tail at all: the fitted line is flat, which is what a window placed
    # above the absorption edge gives, and 1/slope then runs away to hundreds of
    # electronvolts. The automatic search cannot reach here, because it is held
    # below the gap; a hand-set window can. The number is still returned, with
    # the problem named, which is how weak_fit handles its own unphysical case.
    if np.isfinite(result.EU_eV) and result.EU_eV > MAX_URBACH_EV:
        unphysical = (f"EU = {result.EU_eV:.1f} eV, which is not a band tail: "
                      f"ln(IQE) is essentially flat over this window, so the "
                      f"range sits above the absorption edge rather than in the "
                      f"sub-gap tail")
        result.message = (f"{result.message}; {unphysical}" if result.message
                          else unphysical)
    return result

def traffic_light(fc0: float, fc_prime: float, EU_eV: float) -> str:
    """Three-point sanity score: physical fc(0), negative fc'(0), sane Urbach tail."""
    score = 0
    if np.isfinite(fc0) and 0 <= fc0 <= 1:
        score += 1
    if np.isfinite(fc_prime) and fc_prime < 0:
        score += 1
    if np.isfinite(EU_eV) and 0.01 < EU_eV < 0.04:
        score += 1
    return {3: "GREEN", 2: "YELLOW"}.get(score, "RED")


# ---------------------------------------------------------------------------
# orchestration
# ---------------------------------------------------------------------------


def analyze_device(
    label: str,
    wavelength_nm: np.ndarray,
    eqe: np.ndarray,
    Tf: np.ndarray,
    k_absorber: np.ndarray,
    thickness_nm: float,
    R_meas: np.ndarray | None = None,
    T_meas: np.ndarray | None = None,
    A_par: np.ndarray | None = None,
    mode: str = "rt_tf",
    clip_max: float = 1.2,
    #: Hand-set fit windows, by analysis. See OVERRIDE above strong_fit.
    windows: dict | None = None,
    #: Points with A_par / A_act above this stay out of the automatic
    #: strong-absorption search. None: no limit.
    apar_ratio_limit: float | None = PARASITIC_RATIO_LIMIT,
) -> DeviceResult:
    """
    One device, from measured EQE plus a TMM-computed Tf on the same grid.

    wavelength_nm, eqe, Tf, k_absorber and (if given) R_meas/T_meas must already
    share one grid; the caller is responsible for interpolating the TMM output
    onto the EQE wavelengths and for restricting to the range both cover.

    R_meas is the device's measured reflectance (the "RS" column of the log for
    specular-only measurements). T_meas is the measured transmittance, which is
    zero for an opaque device and must be supplied for a semi-transparent one.
    """
    alpha = alpha_from_k(k_absorber, wavelength_nm)
    iqe = compute_iqe(eqe, Tf, R_meas, T_meas, mode=mode, clip_max=clip_max, A_par=A_par)
    # the whole-device IQE, reported alongside: electrons per photon absorbed
    # anywhere, which is the quantity that needs no optical model at all
    iqe_overall = compute_iqe(eqe, np.ones_like(Tf), R_meas, T_meas,
                              mode="rt_tf", clip_max=clip_max)

    result = DeviceResult(
        label=label,
        wavelength_nm=wavelength_nm,
        eqe=as_fraction(eqe),
        Tf=Tf,
        iqe=iqe,
        alpha_cm1=alpha,
        thickness_nm=thickness_nm,
        absorbed_fraction=absorbed_fraction(Tf, R_meas, T_meas, mode=mode, A_par=A_par),
        iqe_overall=iqe_overall,
        A_par=A_par,
        mode=mode,
        R_used=np.zeros_like(Tf) if R_meas is None else as_fraction(R_meas),
        T_used=np.zeros_like(Tf) if T_meas is None else as_fraction(T_meas),
    )
    eg = eg_pv_from_eqe(wavelength_nm, eqe)
    result.eg_pv_ev = eg.eg_ev
    result.eg_pv_fwhm_ev = eg.fwhm_ev

    # Both fc quantities take their shortest window from the measurement grid, so
    # a fit window is a fixed piece of spectrum rather than a fixed point count.
    min_pts = min_points_for_grid(wavelength_nm)
    result.min_points = min_pts
    # windows is the set of hand-set ranges, keyed by which analysis they
    # belong to. Absent or None means that analysis searches for its own window
    # as it always has, so a caller that knows nothing about this behaves
    # exactly as before.
    windows = windows or {}
    strong_pts = max(min_pts, min_points_for_grid(wavelength_nm, STRONG_MIN_SPAN_NM))
    result.strong_min_points = strong_pts
    keep = None
    if apar_ratio_limit is not None and A_par is not None:
        keep = parasitic_ratio(A_par, result.absorbed_fraction) <= float(apar_ratio_limit)
    result.strong_keep = keep
    result.apar_ratio_limit = apar_ratio_limit
    result.strong = strong_fit(alpha, iqe, thickness_nm, min_points=strong_pts,
                               window=windows.get("strong"), keep=keep)
    result.weak = weak_fit(alpha, result.eqe, 1.0 - result.R_used - result.T_used,
                           thickness_nm, min_points=min_pts, window=windows.get("weak"))
    result.urbach = urbach_fit(wavelength_nm, iqe, eg_pv_ev=result.eg_pv_ev,
                               window_nm=windows.get("urbach"))

    for fit in (result.strong, result.weak, result.urbach):
        if fit.message:
            result.notes.append(fit.message)
    result.notes.extend(weak_notes(result.weak))
    return result


def analyze_measurement(
    label: str,
    wavelength_nm: np.ndarray,
    eqe: np.ndarray,
    R_meas: np.ndarray,
    *,
    n: np.ndarray,
    lam: np.ndarray,
    base_thicknesses: np.ndarray,
    active_layer: int,
    k_absorber: np.ndarray,
    n0: float = 1.0,
    is_front_glass: bool = True,
    d_front_nm: float = 0.0,
    fit_layer_indices: list[int] | None = None,
    fit_bounds: list[tuple[float, float]] | None = None,
    sigma: float = 0.0,
    k_interface: int | None = None,
    Lc: float = 50.0,
    is_back_incoherent: bool = False,
    d_back_nm: float = 0.0,
    incoherent=None,
    T_meas: np.ndarray | None = None,
    use_modeled_T: bool = False,
    # Search the thickness bracket whole before descending into it, rather
    # than descending from the thickness supplied. A reflectance has one
    # minimum per fringe order and a local fit returns the one it started in,
    # so this is what makes the answer independent of the starting value.
    #
    # Off by default, matching FitConfig: it changes numbers earlier versions
    # reported, it costs a few seconds, and the callers that re-run this in a
    # loop around an answer already found must not have it, because letting a
    # realization jump fringe order would report the search as if it were
    # measurement noise.
    global_search: bool = False,
    # Measurement errors on R and T, as tmm.measurement_error.MeasurementError.
    # They weight the thickness fit against the measured spectra; unset, the
    # fit is exactly the unweighted one it always was.
    r_error=None,
    t_error=None,
    mode: str = "rt_tf",
    #: Hand-set fit windows, by analysis. Keys "strong" and "moment" take a
    #: range in nm of alpha^-1 and of mean generation depth, "weak" a range in
    #: cm^-1 of alpha, "urbach" a range in nm of wavelength. Anything missing or
    #: None searches for its own window, which is what every existing caller
    #: gets. See OVERRIDE above strong_fit for why a supplied range replaces the
    #: search outright rather than seeding it.
    windows: dict | None = None,
    apar_ratio_limit: float | None = PARASITIC_RATIO_LIMIT,
    fit_target: str = "R",
    r_hemispherical: bool = True,
    t_hemispherical: bool = True,
    diagnostics: bool = True,
) -> DeviceResult:
    """
    The whole per-device chain in one call:

        measured R --> TMM thickness fit --> Tf(lambda)
        measured EQE ---------------------> IQE = EQE / [(1-R-T)*Tf]
                                                --> strong / weak / Urbach fits

    wavelength_nm, eqe, R_meas, k_absorber and (if given) T_meas share the
    measurement's own grid; n and lam are the model grid, and Tf is interpolated
    across. The same sigma/k_interface/Lc go to both the fit and Tf, so Tf always
    describes the stack that reproduces this device's measured reflectance.

    Pass fit_layer_indices=None to skip fitting and use base_thicknesses as-is,
    which is the right choice when the thicknesses are independently known and
    roughness is being used to reconcile the model with the measurement.

    T_meas / use_modeled_T set the transmittance entering the (1-R-T) factor:
      T_meas given    the measured spectrum, on the measurement's own grid
      use_modeled_T   the full-stack T the TMM predicts for this device's own
                      fitted thicknesses, which is the honest substitute when T
                      was not measured but the device is not opaque either
      neither         T = 0, an opaque device

    diagnostics keeps the modeled R, the absorber's own absorptance and the
    energy-closure error on the result, which is what the consistency checks read.
    It forces one extra full-stack solve when the chosen IQE method would not
    otherwise need one, so the roughness scan turns it off: there it would double
    the cost of every point for numbers the scan does not display.
    """
    thicknesses = np.asarray(base_thicknesses, dtype=float).copy()
    fitted_thicknesses: dict[int, float] = {}
    cost, success = np.nan, False
    fit_at_bound: dict = {}
    bound_note = ""
    fit_chi2 = np.nan
    weight_note = ""
    stat_errors, stat_scaled, stat_basis = {}, {}, ""

    if fit_layer_indices:
        if fit_bounds is None or len(fit_bounds) != len(fit_layer_indices):
            raise ValueError("fit_bounds must have one (min, max) entry per fitted layer")

        # Which measured spectra the thicknesses are fitted against. Whatever is
        # not fitted is still modeled, so a device measured only in transmission
        # is fitted on T and its R comes from the TMM. Asking for a spectrum that
        # was never supplied is an error rather than a silent fallback: the fit
        # would otherwise run against nothing and return the starting thickness
        # with a cost of zero, which looks like a perfect fit.
        want_R = "R" in fit_target.upper()
        want_T = "T" in fit_target.upper()
        if want_R and R_meas is None:
            raise ValueError("the fit was asked to use reflectance, but none was supplied")
        if want_T and T_meas is None:
            raise ValueError("the fit was asked to use transmittance, but none was supplied")
        if not (want_R or want_T):
            raise ValueError(f"fit_target {fit_target!r} names neither R nor T")

        cfg = FitConfig(
            fit_layer_indices=list(fit_layer_indices),
            bounds=list(fit_bounds),
            use_R=want_R,
            use_T=want_T,
            Rexp=ExperimentalData(lam=wavelength_nm, values=R_meas) if want_R else None,
            Texp=ExperimentalData(lam=wavelength_nm, values=T_meas) if want_T else None,
            roughness_mode=sigma > 0,
            sigma=sigma,
            k_interface=k_interface,
            Lc=Lc,
            r_hemispherical=r_hemispherical,
            t_hemispherical=t_hemispherical,
            incoherent=incoherent,
            global_search=global_search,
            r_error=r_error,
            t_error=t_error,
        )
        fit = run_fit(thicknesses, n, lam, cfg,
                      n0=n0, is_front_glass=is_front_glass, d_front_nm=d_front_nm)
        for idx, val in fit.fitted_thicknesses.items():
            thicknesses[idx] = val
        fitted_thicknesses, cost, success = fit.fitted_thicknesses, fit.cost, fit.success
        fit_at_bound = dict(fit.at_bound)
        if fit_at_bound:
            bound_note = f"{label}: {fit.bound_warning()}"
        fit_chi2 = float(getattr(fit, "chi2_reduced", np.nan))
        stat_errors = dict(getattr(fit, "stat_errors", {}) or {})
        stat_scaled = dict(getattr(fit, "stat_errors_scaled", {}) or {})
        stat_basis = getattr(fit, "stat_basis", "")
        weight_note = (f"{label}: {fit.weight_note}"
                       if getattr(fit, "weight_note", "") else "")

    _, _, Tf_model = front_stack_transmission(
        n, thicknesses, lam, active_layer,
        n0=n0, is_front_glass=is_front_glass, d_front_nm=d_front_nm,
        sigma=sigma, k_interface=k_interface, Lc=Lc, incoherent=incoherent,
    )
    Tf = np.interp(wavelength_nm, lam, Tf_model)

    # One full-stack solve serves both the modeled T and the parasitic
    # absorptance, on the same fitted thicknesses and roughness as Tf above.
    # Always, now that A_par is reported for every mode. It is one extra solve
    # on a stack that has already been solved once for Tf, and it is what lets
    # the parasitic-absorptance warning survive a change of IQE method.
    full = run_tmm(n, thicknesses, lam, n0=n0, is_front_glass=is_front_glass,
                   d_front_nm=d_front_nm, is_back_incoherent=is_back_incoherent,
                   d_back_nm=d_back_nm, sigma=sigma, k_interface=k_interface,
                   Lc=Lc, compute_profile=True, incoherent=incoherent,
                   step_nm=max(float(lam[1] - lam[0]), 1.0))

    t_was_modelled = False
    if use_modeled_T and T_meas is None:
        T_meas = np.interp(wavelength_nm, lam, full.T)
        t_was_modelled = True

    # The same courtesy for R. A device measured only in transmission is fitted
    # on T and has no reflectance at all, and the IQE denominator needs one:
    # without this the whole analysis would proceed as though nothing were
    # reflected, which for a glass-side-illuminated cell is a 10% error before
    # anything else happens. Modeled at the fitted thicknesses, so it is the same
    # R the fit is consistent with.
    r_was_modelled = False
    if R_meas is None and full is not None:
        R_meas = np.interp(wavelength_nm, lam, full.R)
        r_was_modelled = True

    # What leaves the device is the hemispherical total, and that is what
    # "1 - R - T" has to subtract. A detector at the mirror angle does not measure
    # it: any diffusely scattered light is missing from the number, so the
    # denominator comes out too large and the IQE too small. With no rough
    # interface the two are the same and nothing happens here.
    #
    # Both sides get the same treatment. R had it from the start and T did not,
    # which meant a semi-transparent device measured specularly in transmission
    # was corrected at the front and left uncorrected at the back, and the error
    # went the same way twice: too much subtracted, too little IQE. The
    # asymmetry was invisible because `t_hemispherical` reached this function
    # and was then used only by the thickness fit.
    diffuse_notes = []
    scatter = getattr(full, "scatter", None) if full is not None else None

    def _add_diffuse(measured, modelled_diffuse, name, symbol):
        """Return the hemispherical total implied by a specular measurement."""
        if measured is None or modelled_diffuse is None:
            return measured
        diffuse = np.interp(wavelength_nm, lam, modelled_diffuse)
        if not np.isfinite(diffuse).any() or np.nanmax(diffuse) <= 1e-6:
            return measured
        diffuse_notes.append(
            f"{label}: the measured {name} is specular, so the modeled diffuse "
            f"component (up to {np.nanmax(diffuse):.3f}) was added to it to get "
            f"the hemispherical {symbol} the IQE denominator needs. That part "
            f"rests on the roughness model rather than on the measurement.")
        return as_fraction(measured) + diffuse

    # A modeled R or T is already the hemispherical total, so it is left alone.
    # Adding the diffuse part to it would count that light twice, which is what
    # the R branch did before this guard existed for any device that had no
    # measured reflectance and a specular setting left over from another one.
    if scatter is not None:
        if not r_hemispherical and not r_was_modelled:
            R_meas = _add_diffuse(R_meas, scatter.R_diffuse, "reflectance", "R")
        if not t_hemispherical and not t_was_modelled:
            T_meas = _add_diffuse(T_meas, scatter.T_diffuse, "transmittance", "T")

    # <x>, the first moment of the generation profile inside the absorber. This
    # is the variable IQE is linear in to first order; alpha^-1 is its
    # semi-infinite Beer-Lambert approximation. Reported alongside, not fitted
    # against, so nothing already published moves. See tmm.moment.
    mean_depth_nm = None
    scattered_frac = None
    if full is not None and full.profile is not None:
        try:
            moment_model, frac_model = mean_generation_depth_nm(
                full, thicknesses, active_layer,
                step_nm=max(float(lam[1] - lam[0]), 1.0),
                alpha_cm1=alpha_from_k(np.imag(n[:, active_layer]), lam),
            )
            mean_depth_nm = np.interp(wavelength_nm, lam, moment_model)
            scattered_frac = np.interp(wavelength_nm, lam, frac_model)
        except Exception:
            # a missing profile or a degenerate absorber must not take the whole
            # analysis down: <x> is a diagnostic, the fits do not depend on it
            mean_depth_nm = None

    # Every layer except the absorber. apply_roughness has already folded any
    # scattered flux into these per-layer values, so a diffuse component is
    # counted where it is absorbed rather than dropped.
    #
    # Computed for every mode, not only for the one that divides by it. The
    # parasitic absorptance is a property of the stack and of the wavelength,
    # not of how the user chose to normalize the EQE, and gating it on the mode
    # meant the red "A_par is high here" shading vanished from every panel the
    # moment the IQE method was changed. The warning is most useful exactly
    # then: a wavelength where the contacts take a third of the light is worth
    # marking whichever denominator is in use.
    try:
        parasitic = np.delete(full.layer_absorbance, active_layer, axis=0).sum(axis=0)
        A_par = np.interp(wavelength_nm, lam, parasitic)
    except Exception:
        A_par = None

    result = analyze_device(
        label=label,
        wavelength_nm=wavelength_nm,
        eqe=eqe,
        Tf=Tf,
        k_absorber=k_absorber,
        thickness_nm=float(thicknesses[active_layer]),
        R_meas=R_meas,
        T_meas=T_meas,
        A_par=A_par,
        mode=mode,
        windows=windows,
        apar_ratio_limit=apar_ratio_limit,
    )
    result.fitted_thicknesses = fitted_thicknesses
    result.fit_cost = cost
    result.fit_success = success
    result.fit_at_bound = fit_at_bound
    result.fit_chi2_reduced = fit_chi2
    result.fit_stat_errors = stat_errors
    result.fit_stat_errors_scaled = stat_scaled
    result.fit_stat_basis = stat_basis
    if (r_error is not None and getattr(r_error, "enabled", False)
            and result.R_used is not None):
        result.R_sigma = np.asarray(r_error.sigma(result.R_used), dtype=float)
    result.t_was_modelled = t_was_modelled
    result.fit_target = fit_target.upper() if fit_layer_indices else ""
    if (t_error is not None and getattr(t_error, "enabled", False)
            and result.T_used is not None and not t_was_modelled):
        result.T_sigma = np.asarray(t_error.sigma(result.T_used), dtype=float)
    if stat_errors:
        def _pm(i, v):
            sd = stat_errors.get(i, np.nan)
            txt = (f"[{i}] {v:.0f} ± {'<1' if sd < 0.5 else f'{sd:.0f}'} nm"
                   if np.isfinite(sd) else f"[{i}] {v:.0f} nm (error not determined)")
            sc = stat_scaled.get(i, np.nan)
            if (np.isfinite(fit_chi2) and fit_chi2 > 1.0 and np.isfinite(sc)
                    and round(sc) != round(sd)):
                txt += f" (± {'<1' if sc < 0.5 else f'{sc:.0f}'} nm scaled by √(χ²/dof))"
            return txt
        result.notes.append(
            f"{label}: fitted thickness, one-sigma statistical error "
            f"{stat_basis}: "
            + ", ".join(_pm(i, v) for i, v in sorted(fitted_thicknesses.items())))
    if bound_note:
        result.notes.append(bound_note)
    if weight_note:
        result.notes.append(weight_note)
    if np.isfinite(fit_chi2):
        result.notes.append(f"{label}: thickness fit weighted by the stated "
                            f"R/T errors, {describe_reduced_chi2(fit_chi2)}")
    if full is not None:
        result.A_active = np.interp(wavelength_nm, lam, full.layer_absorbance[active_layer])
        result.R_model = np.interp(wavelength_nm, lam,
                                   full.reflectance(r_hemispherical))
        result.T_model = np.interp(wavelength_nm, lam,
                                   full.transmittance(t_hemispherical))
        result.echeck_max = float(np.max(np.abs(full.echeck - 1.0)))
    result.mean_depth_nm = mean_depth_nm
    result.scattered_fraction = scattered_frac
    result.notes.extend(diffuse_notes)
    if r_was_modelled:
        result.notes.append(
            f"{label}: no measured reflectance, so the modeled R was used in the "
            f"IQE denominator. The IQE is then only as good as the optical model.")
    if t_was_modelled:
        # Said for the same reason R says it. A measured T always wins over a
        # modeled one, so reaching this line means none was supplied, and the
        # user cannot tell that from the IQE curve alone.
        result.notes.append(
            f"{label}: no measured transmittance, so the modeled T was used in "
            f"the IQE denominator. The IQE is then only as good as the optical "
            f"model.")
    if mean_depth_nm is not None:
        # the same window search on the other abscissa. Reported for comparison
        # only: `result.strong` stays the fit against alpha^-1, so the summary
        # table, the error bars and every consistency check are unchanged.
        result.strong_moment = strong_fit_on_depth(
            mean_depth_nm, result.iqe, float(thicknesses[active_layer]),
            min_points=result.strong_min_points or result.min_points or 5,
            window=(windows or {}).get("moment"), keep=result.strong_keep)
    if fit_layer_indices and not success:
        result.notes.append(f"{label}: reflectance fit did not converge")
    return result


# --- one window for every device (5.4.7) -------------------------------------
#
# Each analysis searches its own window per device, which is right for one
# device and wrong for a comparison between several: two cells whose fC(0) come
# from different stretches of alpha^-1 differ by the window as well as by the
# device, and the reader cannot tell how much of which. With several devices
# loaded the interface now uses one window per analysis for all of them, and a
# checkbox lets the user go back to a window per device.
#
# Which window: the ones the devices chose for themselves are the candidates,
# and the one that fits all of them best wins, scored by each device's scatter
# in it relative to the scatter in its own window (residual standard error for
# the two strong fits, 1 - R^2 for the weak and Urbach fits, whose results do
# not carry the former). A candidate that leaves any device without a fit is
# not eligible. The window fits are refitted on arrays each result already
# carries, so no optics is recomputed and nothing but the four fits changes.

#: How a fit says its window was shared by every device, beside HAND_SET_PREFIX.
COMMON_PREFIX = "common window"

WINDOW_KEYS = ("strong", "moment", "weak", "urbach")


def _own_window(result: DeviceResult, key: str):
    """The window this device's own fit used, in the units `windows` takes."""
    if key == "strong":
        return result.strong.window_nm
    if key == "moment":
        fit = result.strong_moment
        return None if fit is None else fit.window_nm
    if key == "weak":
        return result.weak.window_cm1
    ev = result.urbach.window_ev
    if not ev:
        return None
    # the analysis takes the Urbach window in wavelength, the fit reports eV
    return (HC_EV_NM / max(ev), HC_EV_NM / min(ev))


def _refit(result: DeviceResult, key: str, window):
    """One of the four window fits again, on the arrays the result carries."""
    pts = result.min_points or 5
    spts = result.strong_min_points or pts
    if key == "strong":
        return strong_fit(result.alpha_cm1, result.iqe, result.thickness_nm,
                          min_points=spts, window=window, keep=result.strong_keep)
    if key == "moment":
        if result.mean_depth_nm is None:
            return None
        return strong_fit_on_depth(result.mean_depth_nm, result.iqe, result.thickness_nm,
                                   min_points=spts, window=window, keep=result.strong_keep)
    if key == "weak":
        return weak_fit(result.alpha_cm1, result.eqe, 1.0 - result.R_used - result.T_used,
                        result.thickness_nm, min_points=pts, window=window)
    return urbach_fit(result.wavelength_nm, result.iqe, eg_pv_ev=result.eg_pv_ev,
                      window_nm=window)


def _fit_of(result: DeviceResult, key: str):
    return {"strong": result.strong, "moment": result.strong_moment,
            "weak": result.weak, "urbach": result.urbach}[key]


def _usable(fit, key: str) -> bool:
    """A fit that stands, inside the bounds the automatic search enforces.

    A window passed explicitly bypasses them (a person typing one has taken
    that on), but a shared window is chosen here, not typed, so it has to meet
    them for every device: fC(0) inside [0, 1], a positive Urbach energy.
    """
    if fit is None:
        return False
    value = {"strong": "fc0", "moment": "fc0", "weak": "mean_fc", "urbach": "EU_eV"}[key]
    v = getattr(fit, value, np.nan)
    if not np.isfinite(v):
        return False
    if key in ("strong", "moment"):
        return 0.0 <= v <= 1.0
    if key == "urbach":
        return v > 0.0
    return True


def _scatter(fit, key: str) -> float:
    if key in ("strong", "moment"):
        return float(getattr(fit, "resid_se", np.nan))
    return float(1.0 - getattr(fit, "r2", np.nan))


def window_candidates(results: list, key: str) -> list:
    """The windows the devices chose for themselves, each once.

    A reported window is the span of the points its fit used, so its ends sit
    exactly on data points. Each is widened by a relative 1e-9 so those end
    points are inside it whatever the rounding, since dropping one moves a
    short window's intercept by more than its own error bar.
    """
    seen, out = set(), []
    for r in results:
        w = _own_window(r, key)
        if w and all(np.isfinite(w)):
            lo, hi = float(min(w)), float(max(w))
            tag = (round(lo, 9), round(hi, 9))
            if tag not in seen:
                seen.add(tag)
                out.append((lo * (1 - 1e-9), hi * (1 + 1e-9)))
    return out


def common_windows(results: list) -> dict:
    """One window per analysis for all of `results`, or {} for fewer than two.

    An analysis for which no candidate fits every device within those bounds
    is left out, and keeps a window per device; the caller says so.
    """
    if len(results) < 2:
        return {}
    out = {}
    for key in WINDOW_KEYS:
        candidates = window_candidates(results, key)
        if not candidates:
            continue
        own = [_scatter(_fit_of(r, key), key) if _usable(_fit_of(r, key), key) else np.nan
               for r in results]
        best = None
        for w in candidates:
            score = 0.0
            for r, o in zip(results, own):
                fit = _refit(r, key, w)
                if not _usable(fit, key):
                    score = np.inf
                    break
                s = _scatter(fit, key)
                score += s / o if np.isfinite(o) and o > 0 and np.isfinite(s) else (
                    s if np.isfinite(s) else 0.0)
            if np.isfinite(score) and (best is None or score < best[0]):
                best = (score, w)
        if best is not None:
            out[key] = best[1]
    return out


#: The systematic (window-choice) spread each fit carries: (value, lo, hi).
_SPREAD_FIELDS = {
    "strong": (("fc0", "fc0_lo", "fc0_hi"), ("fc_prime", "fc_prime_lo", "fc_prime_hi")),
    "moment": (("fc0", "fc0_lo", "fc0_hi"), ("fc_prime", "fc_prime_lo", "fc_prime_hi")),
    "weak": (("mean_fc", "mean_fc_lo", "mean_fc_hi"),),
    "urbach": (("EU_eV", "EU_lo_eV", "EU_hi_eV"),),
}


def _carry_spread(old, new, key: str) -> None:
    """Give a shared-window fit the window-choice spread of the device's own.

    A fit over one given window has no near-best windows to spread across, so
    its systematic error comes out as zero, which is not a smaller error but a
    missing one. The spread the device's own search found measures how much its
    answer depends on where the window sits, and a window shared with other
    devices is no less a choice. Its half-width is kept, centered on the new
    value.
    """
    if old is None or new is None:
        return
    for value, lo, hi in _SPREAD_FIELDS[key]:
        o_lo, o_hi = getattr(old, lo, np.nan), getattr(old, hi, np.nan)
        v = getattr(new, value, np.nan)
        if not (np.isfinite(o_lo) and np.isfinite(o_hi) and np.isfinite(v)):
            continue
        half = 0.5 * (o_hi - o_lo)
        setattr(new, lo, v - half)
        setattr(new, hi, v + half)
    if getattr(old, "n_windows", 0) > getattr(new, "n_windows", 0):
        new.n_windows = old.n_windows


def apply_common_windows(results: list, windows: dict) -> None:
    """Refit every result's window fits on the shared windows, in place.

    The fits' own messages are replaced along with them, and a shared window
    says so as COMMON_PREFIX rather than as a window set by hand. Each keeps
    the systematic spread its device's own window search found.
    """
    n = len(results)
    attr = {"strong": "strong", "moment": "strong_moment", "weak": "weak",
            "urbach": "urbach"}
    for r in results:
        for key, w in windows.items():
            old = _fit_of(r, key)
            new = _refit(r, key, w)
            if new is None:
                continue
            _carry_spread(old, new, key)
            if key in ("strong", "moment") and new.unsupported.startswith("extrapolated"):
                # The refit over one given window had no tied windows, so its
                # lever-arm flag had no range to judge by; it has one now.
                text, flagged = _lever_grade(new.window_nm, new.fc0_lo, new.fc0_hi,
                                             new.n_windows)
                new.unsupported, new.caution = (text, "") if flagged else ("", text)
            if old is not None and old.message and old.message in r.notes:
                r.notes.remove(old.message)
            if key == "weak":
                # the warnings belong to the window, so they change with it
                for note in weak_notes(old):
                    if note in r.notes:
                        r.notes.remove(note)
                r.notes.extend(weak_notes(new))
            if new.message:
                new.message = new.message.replace(
                    HAND_SET_PREFIX, f"{COMMON_PREFIX}, shared by all {n} devices")
                if key != "moment":
                    r.notes.append(new.message)
            setattr(r, attr[key], new)

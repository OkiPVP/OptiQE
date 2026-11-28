"""
How well an n,k pair obeys Kramers-Kronig, graded.

Why
---
Every column in this workbook is somebody's measurement, and n and k are not
independent: one determines the other. A dataset whose n does not follow from its
own k has something wrong with it, and until now nothing in the application said
so. A user picking between three ITOs or two MAPbI3s had the provenance to go on
and nothing about the numbers themselves.

What is measured
----------------
The k -> n direction only. It is the well-conditioned one: the w' k(w') weighting
suppresses the far-infrared weight a finite window is missing, while the n -> k
integrand does not, and over the same window the two differ by about two orders of
magnitude in accuracy (see kramers_kronig, validated against a Lorentz oscillator
with closed-form n and k). Grading a dataset with n -> k would mostly grade the
window.

The truncation background is removed before grading
---------------------------------------------------
The exact relation integrates from zero to infinity. A measurement covers 325 to
1690 nm at best, so the transform is missing the weight of every absorption
feature outside that window, and for a material with n = 2 the raw result can come
out near 1. None of that is a property of the data and no finite measurement can
determine it.

Expanding the missing part of the integral for w' far from w gives its leading
terms. Weight above the window (w' >> w) contributes a constant plus a term in
w^2; weight below it (w' << w), which is free-carrier absorption, contributes a
term in 1/w^2. So the three functions a truncated window genuinely cannot pin down
are 1, lambda^2 and 1/lambda^2, and the best fit of those three is subtracted
before the residual is measured. The constant term alone is the singly-subtractive
(anchored) transform, with the anchor chosen to minimize the residual rather than
picked by hand; the other two matter, and measurably: crystalline silicon has its
E2 peak at 288 nm, just outside the blue end, and removing only a constant scores
Green's reference dataset at 13.8% while removing all three scores it at 4.8%.

This is deliberately the most favorable reading of each dataset. Three free
parameters over several hundred points cannot absorb the structure near an
absorption edge, which is what the check is really looking at, but they do absorb
everything the window is blind to. A column that still scores badly afterwards
disagrees with itself in a way no anchoring can repair.

The number
----------
    error % = 100 * rms(n_kk - n_tab - mean(n_kk - n_tab)) / mean(|n_tab|)

Normalised by the mean of |n| over the window rather than pointwise, because
pointwise relative error is meaningless for a metal: silver passes through
n = 0.05 near 400 nm and a 0.01 absolute discrepancy there would read as 20%
while being physically negligible.

The verdict since 5.4.11: local, and two levels
-----------------------------------------------
Up to 5.4.10 the rms above was cut into five bands, Excellent under 1% through
Bad over 10%. Negative controls showed the bands carried no evidence. Faults put
into the 49 exactly causal Palm columns (an offset or a tilt in n, a 5% scaling
of n, a baseline in k, a bump in n, a shift of k against n) were detected at the
rate the unperturbed columns already exceed their own 95th percentile, about 5%:
an rms over the whole window dilutes a local error, and a smooth one is absorbed
by the three-term background. So the verdict now reads a local number, the
largest rms of the residual in any 0.3 eV window of the central 80% of the
window's photon-energy span (the edges carry the truncation error even of exact
data), and says only Consistent or Inconsistent, against the 95th percentile of
that number over the exact Palm set, 4.7%. On the controls it detects a 0.2 bump
in n on 92% of the exact columns and 73% of the measured Excellent ones, and a
0.08 eV shift of k on a third of the measured ones; offsets, scalings, tilts and
baselines stay invisible, and must: they are the shapes the background absorbs.
The global rms is still computed and reported beside it.

The background since 5.4.12: two poles
--------------------------------------
The three-term series above is the leading order of a pole above the window and
a pole below it, and a feature just outside the window bends the residual more
than the leading order can follow. Since 5.4.12 the background is a constant and
the two poles themselves, 1/(E_uv^2 - E^2) and 1/(E_ir^2 - E^2), with E_uv and
E_ir fitted on a grid and kept outside the window by 5% of its photon-energy
span (KK_POLE_MARGIN); E_ir = 0 is the free-carrier term of the series and a
distant E_uv is its other two terms, so the series is a special case. On the
exact Palm columns the local residual falls from a median of 3.0% to 0.9% and its
95th percentile from 4.67% to 1.93%, so the limit is 2.0%. A 0.05 bump in n is
then detected on 82% of the exact columns (4% before) and a 0.08 eV shift of k
on 70% of the measured ones (33%); offsets, scalings, tilts and baselines stay at
the chance rate. Two of the three crystalline silicon tabulations, which failed
the series limit, pass; Green 2008 still fails at 291 nm, where its window starts
at 250 nm with k still 3.7. The two Palm columns far above the limit (25% and
66%) are untouched: each holds a Tauc-Lorentz line 0.0001 to 0.0003 eV wide
inside the window, narrower than one grid step.

Since 5.4.13 those two are left out of the calibration (KK_CALIBRATION_EXCLUDED).
A line a tenth of a meV wide in a room-temperature oxide film is an artifact of
the source's fit, and no 1 nm grid resolves it, so the columns are causal on paper
but not as tabulated. Over the other 47 the 95th percentile of the local residual
is 1.45%, so the limit is 1.5%.

Since 5.16 the second of the two, FTO [Techinstro, 7 Ohm/sq] (Palm 2022), is no
longer in the library (removed 2026-11-17). Its name stays in
KK_CALIBRATION_EXCLUDED so that the Solar RRL figures, built on the 5.8 survey
book, are reproduced unchanged; in the live library the entry matches nothing.
The descriptor mode of tools/survey_stats.py calibrates on all Palm columns.

What is not graded, and why saying so matters
---------------------------------------------
Two kinds of column cannot be graded this way, and both are reported as not
applicable with the reason rather than given a number that would be read as a
verdict.

A column with k = 0 everywhere transforms to a constant, so after the background
is removed the residual is exactly zero and it would score a perfect Excellent. It
is not excellent, it is untested: there is nothing for the relation to constrain.

A metal is worse than untested, it is misleading. Its optical response is
dominated by free carriers whose oscillator strength sits in the far infrared,
decades below 1690 nm, so a visible-to-NIR k contains almost none of the integral
that produces n. Silver graded this way scores 2332% against a constant background
and still 534% against all three, and it is one of the most carefully measured
datasets in the workbook. The screen is physical rather than a list of names:
epsilon_1 = n^2 - k^2 is negative wherever the response is metallic, and the four
metals here are negative across 99.9% or more of their window while the next
material down is at 26%, so a half-window threshold separates them with room to
spare.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import kramers_kronig as kk
from .bandgap import ABSORPTION_FLOOR_CM1

# The bands, in percent. Ordered, and read as "up to this value".
#: The limit on the local residual (see the module docstring, 5.4.13): the 95th
#: percentile of the local number over the 47 Palm columns that the grid can
#: represent, with the two-pole background, 1.45%, rounded up. It was 2.0% over
#: all 49 in 5.4.12 and 4.7% with the series background of 5.4.11.
#: The limit was calibrated on transparent conductors, then tested on a perovskite
#: control (tools/make_perovskite_control.py, 2026-10-12): synthetic films with a
#: band edge and an exciton, causal by construction, 60 draws per cell over four
#: windows, grids of 1 to 10 nm and exciton widths of 0.005 to 0.05 eV. Where the
#: narrowest feature spans three grid steps or more the 95th percentile is 1.11%
#: and 2.6% of draws exceed 1.5% (0.86% and 1.5% for widths of 0.02 eV or more on
#: grids of 5 nm or finer), so the limit holds and is kept. Where a feature is
#: narrower the transform cannot see it and exact data fail (95th percentile
#: 2.94%, 22.3% of draws; 21% at widths of 0.005 and 0.01 eV, 30% on a 10 nm
#: grid; 1,037 of the 1,165 draws above the limit fail the condition): the verdict is only valid
#: with MIN_FEATURE_STEPS or more steps across the narrowest feature, which
#: narrowest_feature_steps() reports. The ranges of the control are generic, not
#: fitted to a paper.
KK_LOCAL_LIMIT_PCT = 1.5
#: A graded dataset should have at least this many grid steps across its narrowest
#: peak (full width at half maximum of k).
MIN_FEATURE_STEPS = 3.0
#: Palm columns left out of that calibration: each holds a Tauc-Lorentz line
#: 0.0001 to 0.0003 eV wide inside the window, narrower than one grid step.
KK_CALIBRATION_EXCLUDED = ("FTO [Ossila, 12–14 Ω/sq] (Palm 2022)",
                           "FTO [Techinstro, 7 Ω/sq] (Palm 2022)")
#: Width of the window the local residual is taken over, and the share of the
#: photon-energy span at each end left out because truncation error sits there.
KK_LOCAL_WINDOW_EV = 0.3
KK_LOCAL_EDGE_SHARE = 0.1

GRADES = (
    ("Consistent", KK_LOCAL_LIMIT_PCT),
    ("Inconsistent", float("inf")),
)

#: The five bands up to 5.4.10. Kept only so a label stored by an older version,
#: in a workbook someone carries around, still ranks: see SEVERITY.
LEGACY_GRADES = ("Excellent", "Very good", "Good", "Fair", "Bad")

GRADE_NAMES = tuple(name for name, _ in GRADES)

# Below this the transform has nothing to work with and the answer would be
# noise dressed as a verdict.
MIN_POINTS = 20
MIN_SPAN_NM = 50.0

#: How negative k may be before a column is refused rather than graded. Not
#: zero: a tabulated fit can land a hair below it at one point, and refusing a
#: whole column for -1e-18 would be refusing arithmetic rather than data.
K_TOLERANCE = 1e-12

# k has to be doing something. The floor applied to this workbook in 4.22 is
# 0.1 cm-1 of absorption; a window whose largest k is under this is transparent
# for the purpose of the transform, and grading it would grade nothing.
MIN_K = 1e-6

# Fraction of the window over which eps_1 = n^2 - k^2 may be negative before the
# material is called metallic and left ungraded. The four metals in this workbook
# sit at 0.999 and above; the next material down is at 0.265.
#: Whether a column whose free-carrier crossover sits inside its own window is
#: graded over the part below the crossover, or refused a grade altogether.
#:
#: On since 4.75, and on is the default. The diagnosis behind refusing was that
#: the window is wrong past the crossover, not that the data is, and the remedy
#: that follows from that diagnosis is to stop the window there and grade what
#: is left. A transparent conductor is a dielectric in the visible and a metal
#: in the infrared, and the dielectric part is the part the relation can speak
#: about. Refusing throws that part away and tells the reader nothing about a
#: column they may be about to put in a stack.
#:
#: What comes back is an upper bound rather than a best estimate, because the
#: transform is already being stretched as the window approaches the crossover,
#: and the verdict says so: the label carries "graded to N nm" and the tooltip
#: explains it. Four columns in the bundled library are affected and none of
#: them fails; the survey goes from 169 gradeable to 173 with the same four
#: failures, so the companion paper's finding, that grading across a crossover
#: is wrong, is untouched. It is that finding which makes truncation the right
#: answer rather than a softer one.
#:
#: Off restores the published refusal rule for anyone repeating the survey
#: exactly as the paper's earlier drafts reported it.
GRADE_THROUGH_CROSSOVER = True


def set_crossover_grading(enabled: bool) -> bool:
    """Turn crossover grading on or off. Returns what it was."""
    global GRADE_THROUGH_CROSSOVER
    was = GRADE_THROUGH_CROSSOVER
    GRADE_THROUGH_CROSSOVER = bool(enabled)
    return was


METALLIC_FRACTION = 0.5

# The same physics at the other end of the severity scale, and it had to be added
# once the workbook's grid reached 2500 nm.
#
# A transparent conductor is a dielectric in the visible and a metal in the
# infrared, and where the crossover sits depends on its carrier density. A
# tabulation that stops at 1000 nm never reaches it and grades as the dielectric
# it is there; the same file tabulated to 1700 nm crosses over inside its own
# window, and the transform is then asked to reproduce n from a k whose weight
# lies decades further into the infrared. It cannot, and the residual that comes
# back describes the window rather than the data. The Minenkov ITO scored 1.2%
# over 325 to 1000 nm and 19.0% over 210 to 1688 nm with identical values in the
# overlap (0.3% and 12.2% with the two-pole background of 5.4.12), which is the
# measurement that forced this.
#
# METALLIC_FRACTION alone does not catch it: these sit at 0.107 to 0.193, far
# below half. What identifies them is not how much of the window is metallic but
# WHERE. Free carriers live at low frequency, so a free-carrier crossover is
# always a run of negative eps_1 that reaches the red end of the window and would
# continue past it. An interband eps_1 < 0, which is what crystalline silicon and
# a-Si:H have near their E2 critical point, sits at the blue end instead and is
# bounded on both sides by data. Across this workbook the rule below selects the
# three transparent conductors that cross over and nothing else, out of 178
# gradeable columns; every other one has eps_1 >= 0 at its reddest point.
#
# The run is required to be sustained rather than to touch the last point, so a
# single noisy value at the end of a tabulation cannot refuse a whole dataset.
# The three real cases run for 400 nm or more.
RED_EDGE_FRACTION = 0.02

# The kernel is O(N^2). The transform is smooth, so a resampled grid loses very
# little and 800 points keeps a hundred materials to a few seconds in total.
GRADE_POINTS = 800


def narrowest_feature_steps(lambda_nm, k) -> float:
    """
    Grid steps across the narrowest peak of k, at its full width at half maximum.

    The condition under which the Kramers-Kronig verdict is valid, MIN_FEATURE_STEPS,
    is measured on the grid the grader uses: a column of more than GRADE_POINTS rows is
    resampled, so its step is the span over GRADE_POINTS. Peaks with a prominence under
    5% of the maximum k are ignored. Returns inf where k has no such peak. A band edge
    with no peak is not covered. It does not change a verdict.
    """
    from scipy.signal import find_peaks, peak_widths

    lam = np.asarray(lambda_nm, dtype=float)
    kk_ = np.asarray(k, dtype=float)
    ok = np.isfinite(lam) & np.isfinite(kk_)
    lam, kk_ = lam[ok], kk_[ok]
    order = np.argsort(lam)
    lam, kk_ = lam[order], kk_[order]
    if lam.size < 5 or float(np.nanmax(kk_)) <= 0:
        return float("inf")
    if lam.size > GRADE_POINTS:
        lam, kk_ = kk.resample(lam, kk_, GRADE_POINTS)
    peaks, _ = find_peaks(kk_, prominence=0.05 * float(kk_.max()))
    if not peaks.size:
        return float("inf")
    width = peak_widths(kk_, peaks, rel_height=0.5)[0]
    return float(np.min(width))


def grade_for(error_pct: float) -> str:
    """The band an error falls in."""
    for name, ceiling in GRADES:
        if error_pct <= ceiling:
            return name
    return GRADES[-1][0]


@dataclass
class KKQuality:
    """One material's Kramers-Kronig verdict."""
    grade: str = ""                 # "" when it could not be graded
    error_pct: float = float("nan")  # rms over the whole window
    local_pct: float = float("nan")  # largest rms in a 0.3 eV window: the verdict
    local_at_nm: float = float("nan")  # center of that window
    n_points: int = 0
    span_nm: tuple[float, float] = (float("nan"), float("nan"))
    note: str = ""                  # why, when there is no grade
    #: Where the graded window had to stop, and where the data goes on to. Set
    #: only for a column whose free-carrier crossover sits inside its own range:
    #: the grade then describes the dielectric part and says so rather than
    #: being refused outright. See kk_consistency.
    truncated_at_nm: float = float("nan")
    full_span_nm: tuple[float, float] = (float("nan"), float("nan"))

    @property
    def graded(self) -> bool:
        return bool(self.grade)

    @property
    def truncated(self) -> bool:
        """Whether the graded window is shorter than the data."""
        import math

        return bool(self.grade) and math.isfinite(self.truncated_at_nm)

    def label(self) -> str:
        """One cell's worth: the verdict and the number behind it."""
        if not self.graded:
            return "not applicable"
        if self.truncated:
            return (f"{self.grade} ({self.local_pct:.2f}%, "
                    f"graded to {self.truncated_at_nm:.0f} nm)")
        return f"{self.grade} ({self.local_pct:.2f}%)"

    def detail(self) -> str:
        """A tooltip's worth."""
        if not self.graded:
            return f"Kramers-Kronig check not applicable: {self.note}"
        body = (f"Kramers-Kronig k -> n over {self.span_nm[0]:.0f}-{self.span_nm[1]:.0f} nm "
                f"and {self.n_points} points, after removing what a finite window "
                f"cannot determine (a constant and a pole above and below the "
                f"window): the tabulated n "
                f"departs from what this column's own k implies by {self.local_pct:.2f}% "
                f"at worst over any 0.3 eV of the window's central 80%, and by "
                f"{self.error_pct:.2f}% rms over all of it. {self.grade}: the limit is "
                f"{KK_LOCAL_LIMIT_PCT:.1f}%, which 95% of exactly causal model data stay "
                f"under. A pass is weak evidence: an offset, a tilt or a scaling of n, "
                f"or a baseline in k, passes whatever its size, because the "
                f"background removed absorbs exactly those shapes.")
        if self.truncated:
            body += ("\n\n" + f"The grade stops at {self.truncated_at_nm:.0f} nm, short of "
                     f"the {self.full_span_nm[1]:.0f} nm this column reaches. Past "
                     f"that point the material is metallic, eps_1 = n^2 - k^2 is "
                     f"negative and stays negative to the red end, which is a "
                     f"free-carrier crossover: the absorption that produces n there "
                     f"lies decades further into the infrared, outside any window "
                     f"this data covers. Grading through it would measure the "
                     f"window rather than the data. What is graded here is the "
                     f"dielectric part, which is the part the relation can speak "
                     f"about, and the data beyond {self.truncated_at_nm:.0f} nm is "
                     f"neither graded nor faulted."
                     + "\n\n" +
                     "Read this grade as an upper bound on the residual rather "
                     "than as a best estimate. The transform is already being "
                     "stretched as the window approaches the crossover, so a "
                     "window stopping short of it scores better: this column "
                     "would grade better still over the visible alone. The "
                     "material is at least this self-consistent.")
        return body


def kk_consistency(lambda_nm, n, k) -> KKQuality:
    """
    Grade one n,k pair against the Kramers-Kronig relation.

    Anything that cannot be graded comes back with an empty grade and a note
    saying why, rather than with a number that would be read as a verdict.
    """
    lam = np.asarray(lambda_nm, dtype=float)
    n_tab = np.asarray(n, dtype=float)
    k_tab = np.asarray(k, dtype=float)

    good = np.isfinite(lam) & np.isfinite(n_tab) & np.isfinite(k_tab)
    lam, n_tab, k_tab = lam[good], n_tab[good], k_tab[good]
    order = np.argsort(lam)
    lam, n_tab, k_tab = lam[order], n_tab[order], k_tab[order]

    if lam.size < MIN_POINTS:
        return KKQuality(note=f"only {lam.size} usable points, {MIN_POINTS} needed")

    # A negative extinction coefficient is gain. The transform does not object to
    # one, because it integrates k and a constant offset of either sign is
    # absorbed into the background the finite window leaves undetermined: a
    # column of k = -0.01 came back Excellent. Nothing in this library has one,
    # the 4.22 floor rule clips at zero, but a column arriving from elsewhere
    # can, and a grade of Excellent on it would be the worst kind of wrong.
    below = k_tab < -K_TOLERANCE
    if np.any(below):
        return KKQuality(span_nm=(float(lam[0]), float(lam[-1])),
                         n_points=int(lam.size),
                         note=f"k is negative at {int(below.sum())} of "
                              f"{k_tab.size} points, reaching "
                              f"{float(k_tab.min()):.3g}: that is gain rather "
                              f"than absorption, and nothing here can grade it")
    span = (float(lam[0]), float(lam[-1]))
    if span[1] - span[0] < MIN_SPAN_NM:
        return KKQuality(span_nm=span, n_points=int(lam.size),
                         note=f"covers only {span[1] - span[0]:.0f} nm")
    if float(np.nanmax(np.abs(k_tab))) < MIN_K:
        return KKQuality(span_nm=span, n_points=int(lam.size),
                         note="k is zero across the window, so the relation "
                              "constrains nothing")

    eps1 = n_tab ** 2 - k_tab ** 2
    metallic = float(np.mean(eps1 < 0.0))
    if metallic > METALLIC_FRACTION:
        return KKQuality(span_nm=span, n_points=int(lam.size),
                         note=f"metallic across {100 * metallic:.0f}% of the "
                              f"window: the free-carrier absorption that "
                              f"produces n lies decades below it, where this k "
                              f"cannot see it")

    # A free-carrier crossover inside the window, caught by where it sits rather
    # than by how much of the window it covers. See RED_EDGE_FRACTION.
    #
    # Until 4.69 this was a refusal. Refusing threw away a real verdict: the
    # diagnosis is that the *window* is wrong past the crossover, not that the
    # data is, so the remedy that follows from it is to stop the window there
    # and grade what is left. A transparent conductor is a dielectric in the
    # visible and a metal in the infrared, and the dielectric part is exactly
    # what the transform can speak about. The Minenkov indium tin oxide scores
    # 0.3% over 325-1000 nm and 12.2% over its full range with identical
    # values (1.2% and 19.0% before 5.4.12); the first number describes the data
    # and the second describes the window.
    #
    # The grade then covers less than the column does, so it says so: the
    # verdict carries where it stopped, the label prints it and the tooltip
    # explains why. A truncated grade that did not announce itself would be
    # worse than the refusal it replaces.
    full_span = span
    truncated_at = float("nan")
    negative = eps1 < 0.0
    tail = max(int(round(RED_EDGE_FRACTION * eps1.size)), 3)
    if negative.size and negative[-tail:].all():
        # Where the trailing run of negatives begins, which is the crossover.
        positive = np.where(~negative)[0]
        if not positive.size:
            return KKQuality(span_nm=span, n_points=int(lam.size),
                             note="metallic from the first point of the window: "
                                  "the free-carrier absorption that produces n "
                                  "lies decades below it, where this k cannot "
                                  "see it")
        stop = int(positive[-1]) + 1
        # Two wavelengths, one step apart, and they mean different things. The
        # onset is the first metallic point, which is what "crosses over at" has
        # always meant here and what the companion paper quotes. The truncation
        # is the last point that could still be graded, one step below it.
        onset = float(lam[stop])
        truncated_at = float(lam[stop - 1])
        if not GRADE_THROUGH_CROSSOVER:
            return KKQuality(span_nm=span, n_points=int(lam.size),
                             note=f"crosses into its free-carrier region at about "
                                  f"{onset:.0f} nm and is still metallic at "
                                  f"the red end of the window: the transform would "
                                  f"be graded on a region whose weight lies outside "
                                  f"the data. Switch on crossover grading in the "
                                  f"Sources window to grade the part below it")
        lam, n_tab, k_tab = lam[:stop], n_tab[:stop], k_tab[:stop]
        span = (float(lam[0]), float(lam[-1]))
        # What is left has to stand on its own as a gradeable window.
        if lam.size < MIN_POINTS or span[1] - span[0] < MIN_SPAN_NM:
            return KKQuality(span_nm=full_span, n_points=int(negative.size),
                             note=f"crosses into its free-carrier region at about "
                                  f"{onset:.0f} nm, and the dielectric part "
                                  f"below that is only {span[1] - span[0]:.0f} nm "
                                  f"of {lam.size} points, too little to grade")
        if float(np.nanmax(np.abs(k_tab))) < MIN_K:
            return KKQuality(span_nm=full_span, n_points=int(negative.size),
                             note=f"k is zero below its free-carrier crossover at "
                                  f"{onset:.0f} nm, so the relation "
                                  f"constrains nothing over the part that could "
                                  f"be graded")

    if lam.size > GRADE_POINTS:
        lam_r, n_tab = kk.resample(lam, n_tab, GRADE_POINTS)
        _, k_tab = kk.resample(lam, k_tab, GRADE_POINTS)
        lam = lam_r

    try:
        lam_out, n_kk = kk.n_from_k(lam, k_tab, trim_edge_points=2)
    except Exception as exc:
        return KKQuality(span_nm=span, n_points=int(lam.size),
                         note=f"the transform failed: {exc}")

    reference = np.interp(lam_out, lam, n_tab)
    residual = n_kk - reference
    finite = np.isfinite(residual)
    if finite.sum() < MIN_POINTS:
        return KKQuality(span_nm=span, n_points=int(lam.size),
                         note="the transform returned too few finite points")
    lam_out, residual, reference = lam_out[finite], residual[finite], reference[finite]

    residual = _remove_background(lam_out, residual)

    scale = float(np.mean(np.abs(reference)))
    if not np.isfinite(scale) or scale <= 0:
        return KKQuality(span_nm=span, n_points=int(lam.size),
                         note="the tabulated n is zero across the window")

    error = 100.0 * float(np.sqrt(np.mean(residual ** 2))) / scale
    local, local_at = _local_residual(lam_out, residual, scale)
    return KKQuality(grade=grade_for(local), error_pct=error, local_pct=local,
                     local_at_nm=local_at,
                     n_points=int(residual.size),
                     span_nm=(float(lam_out[0]), float(lam_out[-1])),
                     truncated_at_nm=truncated_at, full_span_nm=full_span)


#: What the finite window leaves undetermined. "series" removes 1, lambda^2 and
#: lambda^-2, the leading terms of a pole above the window and a pole below it.
#: "poles" removes a constant and the two poles themselves, at positions fitted
#: on a grid and kept outside the window by KK_POLE_MARGIN of its photon-energy
#: span, so curvature from a feature just outside the window is absorbed while
#: a baseline stays as invisible as before.
KK_BACKGROUND = "poles"
KK_POLE_MARGIN = 0.05


def _remove_background(lam_nm, residual):
    """The residual with the background of KK_BACKGROUND removed."""
    lam_nm = np.asarray(lam_nm, float)
    if KK_BACKGROUND != "poles":
        # The three functions a truncated window cannot determine, in units
        # that keep the design matrix well conditioned.
        micron = lam_nm / 1000.0
        basis = np.column_stack([np.ones_like(micron), micron ** 2, micron ** -2])
        coefficients, *_ = np.linalg.lstsq(basis, residual, rcond=None)
        return residual - basis @ coefficients
    from .bandgap import HC_EV_NM

    energy = HC_EV_NM / lam_nm
    lo, hi = float(energy.min()), float(energy.max())
    pad = KK_POLE_MARGIN * (hi - lo)
    # The pole above runs from just outside the window to far enough that it
    # has become the series; the pole below from just outside down to zero,
    # which is the free-carrier term -1/E^2 of the series.
    uv = hi + pad + (40.0 - hi - pad) * np.linspace(0.0, 1.0, 41) ** 2
    ir = np.linspace(0.0, max(lo - pad, 0.0), 21)
    best, best_fit = np.inf, None
    for e_uv in uv:
        col_uv = 1.0 / (e_uv ** 2 - energy ** 2)
        col_uv = col_uv / np.max(np.abs(col_uv))
        for e_ir in ir:
            col_ir = 1.0 / (e_ir ** 2 - energy ** 2)
            col_ir = col_ir / np.max(np.abs(col_ir))
            basis = np.column_stack([np.ones_like(energy), col_uv, col_ir])
            coefficients, *_ = np.linalg.lstsq(basis, residual, rcond=None)
            fit = basis @ coefficients
            sse = float(np.sum((residual - fit) ** 2))
            if sse < best:
                best, best_fit = sse, fit
    return residual - best_fit


def _local_residual(lam_nm, residual, scale):
    """(largest local rms in %, center of that window in nm)."""
    from .bandgap import HC_EV_NM

    energy = HC_EV_NM / np.asarray(lam_nm, float)
    lo, hi = float(energy.min()), float(energy.max())
    pad = KK_LOCAL_EDGE_SHARE * (hi - lo)
    lo, hi = lo + pad, hi - pad
    half = 0.5 * KK_LOCAL_WINDOW_EV
    worst, at = np.nan, np.nan
    for centre in np.arange(lo + half, hi - half + 1e-9, 0.05):
        sel = np.abs(energy - centre) <= half
        if sel.sum() >= 5:
            value = 100.0 * float(np.sqrt(np.mean(residual[sel] ** 2))) / scale
            if not np.isfinite(worst) or value > worst:
                worst, at = value, HC_EV_NM / centre
    if not np.isfinite(worst):
        worst = 100.0 * float(np.sqrt(np.mean(residual ** 2))) / scale
    return worst, at


def _local_residual_pct(lam_nm, residual, scale) -> float:
    """
    The largest rms of the residual over any KK_LOCAL_WINDOW_EV of photon energy
    in the central part of the window, as a percentage of the mean |n|.

    A window too narrow to hold one such stretch falls back to the global rms.
    """
    from .bandgap import HC_EV_NM

    energy = HC_EV_NM / np.asarray(lam_nm, float)
    lo, hi = float(energy.min()), float(energy.max())
    pad = KK_LOCAL_EDGE_SHARE * (hi - lo)
    lo, hi = lo + pad, hi - pad
    half = 0.5 * KK_LOCAL_WINDOW_EV
    worst = np.nan
    for centre in np.arange(lo + half, hi - half + 1e-9, 0.05):
        sel = np.abs(energy - centre) <= half
        if sel.sum() >= 5:
            value = 100.0 * float(np.sqrt(np.mean(residual[sel] ** 2))) / scale
            worst = value if not np.isfinite(worst) else max(worst, value)
    if not np.isfinite(worst):
        worst = 100.0 * float(np.sqrt(np.mean(residual ** 2))) / scale
    return worst


# --- the second axis: what k does below the absorption edge ------------------
#
# Kramers-Kronig says whether n and k agree with each other. It is close to blind
# to a slowly varying baseline added to k, because such a baseline barely
# perturbs the dispersion of n, so a dataset can be perfectly self-consistent and
# still claim absorption a hundred nanometers below its own edge. MAPbI3 (Ball
# 2015) is the case that prompted this: Very good on Kramers-Kronig, and its
# absorption never falls below 1.8e4 /cm anywhere in its range.
#
# The measure is dynamic range. Below the edge a real absorber's alpha falls by
# orders of magnitude; a fitted or scattering-limited dataset stops falling and
# plateaus. Decades between the absorption peak and the floor reached in the tail
# is the number, and it is independent of the material's own strength.

# Bands, in decades of fall from the peak.
FLOOR_GRADES = (
    ("Clean", 4.5),      # four and a half orders or better below the peak
    ("Slight", 3.0),
    ("Floor", 2.0),
    ("Severe", 0.0),     # under two orders: the tail is a baseline
)

# The tail has to be long enough to judge. Firdaus's ITIC blends stop 31 nm past
# their edge, which says nothing about a floor either way.
MIN_TAIL_NM = 100.0

# There has to be a real absorption feature for the tail to fall away from.
# Soda-lime glass peaks at 0.8 /cm across the whole window: it is transparent,
# not a material with a floor, and the first version of this graded it Severe
# because 0.8 is only one decade above the workbook's own zero floor. The
# threshold is the one E04 already uses to define an edge.
MIN_PEAK_CM1 = 1.0e4

# And the tail has to be falling. A transparent conductor's absorption turns
# back up towards the infrared as free carriers take over, which is real
# absorption rather than a floor and is not what this measures: IZO rises by a
# factor of 18 from its minimum to the red end of its data. Anything that climbs
# more than this on the way out is refused.
MAX_RED_RISE = 2.0

# Where the absorption edge is taken to end: the reddest point where alpha is
# still at the E04 threshold, 1e4 per cm, or within a decade of the peak if that
# is lower. Up to 5.4.10 it was the decade below the peak alone, which for a
# strong absorber (peak 5e5 per cm) sits far above the gap: 656 nm on a FA-Cs
# PbI3 film whose E04 falls at 797 nm, so "100 nm past the edge" admitted data
# that stopped before the gap.
EDGE_FRACTION = 0.1
E04_ALPHA_CM1 = 1.0e4
#: A tail shorter than MIN_TAIL_NM is still graded once it has fallen this far
#: below the edge (three decades).
SHORT_TAIL_DEPTH = 1.0e-3


def floor_grade_for(decades: float) -> str:
    for name, threshold in FLOOR_GRADES:
        if decades >= threshold:
            return name
    return FLOOR_GRADES[-1][0]


@dataclass
class SubGapQuality:
    """How far a material's absorption falls below its own edge."""
    grade: str = ""
    decades: float = float("nan")
    floor_cm1: float = float("nan")
    peak_cm1: float = float("nan")
    tail_nm: float = float("nan")
    # where the absorption edge is taken to end, so a caller can
    # integrate the photocurrent collected beyond it
    edge_nm: float = float("nan")
    note: str = ""
    # since 5.4.11: whether the tail ends in exact zeros, and the last
    # wavelength it resolves, where the grade is taken
    ends_in_zeros: bool = False
    resolved_to_nm: float = float("nan")

    @property
    def graded(self) -> bool:
        return bool(self.grade)

    def label(self) -> str:
        if not self.graded:
            return "not applicable"
        return f"{self.grade} ({self.decades:.1f} decades)"

    def detail(self) -> str:
        if not self.graded:
            return f"Sub-gap check not applicable: {self.note}"
        return (f"Sub-gap floor: absorption falls {self.decades:.1f} decades from "
                f"its peak of {self.peak_cm1:.1e} /cm to {self.floor_cm1:.1e} /cm "
                f"over the {self.tail_nm:.0f} nm past its edge. {self.grade}.")


def sub_gap_floor(lambda_nm, k, modelled=()) -> SubGapQuality:
    """
    Grade the tail of one material's absorption, on the source's own values.

    `modelled` is the column's (from_nm, to_nm) stretches that a tool wrote
    rather than a source measured (the workbook's "Modelled k" sheet, 5.4.7).
    The column is cut at the first one wide enough to count as a hole: a tail
    continued to the floor, or a zero band bridged, says nothing about how far
    the measurement reached, and grading it would certify the continuation.
    The 4.82 rule below refused a tail clipped at zero for the same reason;
    filling that tail in does not make it measured.
    """
    # TODO(5.4.13): an interior modeled stretch stops the grade even where read
    # values resume after it, which grades four CdSeTe (Oliveira 2025) columns
    # on the hidden foot of their edge; decide whether to skip it instead.
    cut = min((lo for lo, hi in (modelled or ()) if hi - lo >= MIN_HOLE_NM), default=None)
    if cut is None:
        return _sub_gap_floor(lambda_nm, k)
    lam = np.asarray(lambda_nm, dtype=float)
    keep = ~(lam >= cut)
    quality = _sub_gap_floor(lam[keep], np.asarray(k, dtype=float)[keep])
    quality.note = ((quality.note.rstrip(".") + ". ") if quality.note else "") + (
        f"Graded on the source's own values to {cut:.0f} nm; past that k is "
        f"modeled, not measured (see the column's note)")
    return quality


def _sub_gap_floor(lambda_nm, k) -> SubGapQuality:
    """
    Grade the tail of one material's absorption.

    Reported against the workbook's own zero floor rather than against zero: k
    below 0.1 cm-1 of absorption was set to exactly zero in 4.22, so a dataset
    that reaches it cannot be distinguished from one that goes further, and
    claiming infinite dynamic range for it would be claiming more than is known.
    """
    lam = np.asarray(lambda_nm, dtype=float)
    kk_ = np.asarray(k, dtype=float)
    good = np.isfinite(lam) & np.isfinite(kk_)
    lam, kk_ = lam[good], kk_[good]
    order = np.argsort(lam)
    lam, kk_ = lam[order], kk_[order]
    if lam.size < MIN_POINTS:
        return SubGapQuality(note=f"only {lam.size} usable points")

    alpha = 4.0 * np.pi * kk_ / (lam * 1e-7)
    peak = float(np.max(alpha))
    if peak <= 0:
        return SubGapQuality(note="no absorption anywhere in the window")

    if peak < MIN_PEAK_CM1:
        return SubGapQuality(peak_cm1=peak,
                             note=f"no absorption feature in the window, peaking "
                                  f"at {peak:.1e} /cm: this is a transparent "
                                  f"material and there is no edge to fall from")

    within = np.nonzero(alpha >= min(E04_ALPHA_CM1, peak * EDGE_FRACTION))[0]
    # A tail that never falls below the E04 threshold has no E04 edge in the
    # data; it is then graded from the decade below its peak, as before 5.4.11,
    # so that a column stuck at 1.6e4 per cm reads Severe rather than refused.
    if within.size and within[-1] == lam.size - 1:
        within = np.nonzero(alpha >= peak * EDGE_FRACTION)[0]
    edge_nm = float(lam[within[-1]]) if within.size else float(lam[0])
    tail = lam > edge_nm
    tail_nm = float(lam[-1] - edge_nm)
    # A tail shorter than MIN_TAIL_NM cannot tell a floor from a short range,
    # unless it has already fallen far: a steep tail measured by photothermal
    # deflection reaches its noise floor within 30 to 50 nm of E04, and refusing
    # it for being short would refuse the best-measured tails (5.4.11).
    edge_alpha = min(E04_ALPHA_CM1, peak * EDGE_FRACTION)
    short_but_deep = False
    if tail.sum() >= 5 and tail_nm < MIN_TAIL_NM:
        resolved = alpha[tail][alpha[tail] > 0]
        short_but_deep = bool(resolved.size and resolved.min() <= edge_alpha * SHORT_TAIL_DEPTH)
    if tail.sum() < 5 or (tail_nm < MIN_TAIL_NM and not short_but_deep):
        return SubGapQuality(tail_nm=tail_nm, peak_cm1=peak,
                             note=f"only {tail_nm:.0f} nm of data past the "
                                  f"absorption edge, {MIN_TAIL_NM:.0f} needed to "
                                  f"tell a floor from a short range, or a fall of "
                                  f"three decades below the edge")

    lowest = float(np.min(alpha[tail]))
    if lowest > 0 and float(alpha[-1]) > MAX_RED_RISE * lowest:
        return SubGapQuality(tail_nm=tail_nm, peak_cm1=peak,
                             note=f"absorption turns back up towards the red, "
                                  f"{float(alpha[-1]) / lowest:.0f}x its minimum "
                                  f"by the end of the data: free carriers, not a "
                                  f"floor")

    # A tail that crosses zero and comes back is noise about zero, not a floor.
    # Added in 4.82 on a plot of four methylammonium lead iodide columns, one of
    # which reported Clean at 6.7 decades while its sub-gap k was a run of zeros,
    # a bump at 5e-3 between 1000 and 1310 nm, and speckle past 1450 nm: the
    # tabulated dielectric function's own noise, clipped at zero because a
    # negative k cannot be stored. The dynamic range was then being measured from
    # the peak down to the clipping, which is a property of the clipping.
    #
    # A single zero run at the red end is not this. That is a tail reaching the
    # workbook's own floor and staying there, which is what a transparent
    # sub-gap region looks like and what the grade is for. The difference is
    # whether absorption returns, which is exactly what unresolved_k asks.
    holes = [band for band in unresolved_k(lam, kk_).bands if band[0] > edge_nm]
    if holes:
        a, b, _ = holes[0]
        return SubGapQuality(tail_nm=tail_nm, peak_cm1=peak,
                             note=f"the tail crosses zero and comes back: k is "
                                  f"exactly zero over {a:.0f}-{b:.0f} nm"
                                  + (f" and {len(holes) - 1} further band(s)"
                                     if len(holes) > 1 else "")
                                  + ", with absorption on both sides. The floor "
                                    "such a tail reaches is where the numbers "
                                    "were clipped, not where absorption stopped")

    # Graded where the tail is last resolved (5.4.11). A tail that ends in exact
    # zeros used to be measured down to the library's 0.1 per cm floor, which
    # graded 94 of 100 Clean tails on zeros: a traced curve below one pixel, a
    # clipped fit, a model with nothing below its gap. The zeros say only that
    # the source did not resolve absorption there, so the depth it resolves is
    # the one down to its last nonzero value, and that is what is graded.
    tail_alpha = alpha[tail]
    nonzero = tail_alpha > 0
    ends_in_zeros = bool(tail_alpha.size and tail_alpha[-1] <= 0)
    if nonzero.any():
        lowest = float(np.min(tail_alpha[nonzero]))
        resolved_to = float(lam[tail][nonzero][-1])
    else:
        lowest = float(alpha[within[-1]])
        resolved_to = edge_nm
    floor = max(lowest, ABSORPTION_FLOOR_CM1)
    decades = float(np.log10(peak / floor))
    note = ""
    if ends_in_zeros:
        note = (f"the tail ends in zeros past {resolved_to:.0f} nm; graded at its last "
                f"nonzero value, {floor:.2g} /cm, since the zeros resolve nothing")
    return SubGapQuality(grade=floor_grade_for(decades), decades=decades,
                         floor_cm1=floor, peak_cm1=peak, tail_nm=tail_nm,
                         edge_nm=edge_nm, note=note, ends_in_zeros=ends_in_zeros,
                         resolved_to_nm=resolved_to)


# --- k that is zero because nothing could resolve it -------------------------
#
# A run of exact zeros in the middle of a column, with real absorption on both
# sides of it, is not a measurement of transparency. Something failed to resolve
# k there and wrote zero, and on a logarithmic axis the column drops to the
# floor and climbs back out, which is what put this check in the tool: two
# indium tin oxides plotted together both fell off the bottom of the plot across
# the visible and returned in the infrared.
#
# Where the zeros come from varies and the check does not have to know. In the
# two ITO columns the source is a published figure whose k axis is linear from
# 0 to 3, so one pixel is 0.004 and any k below that lies on the axis line; the
# tracer read the axis. In the columns taken from a tabulated dielectric
# function it is the fit's own sub-gap noise, clipped at zero because a negative
# k is not storable. Both mean the same thing for anyone about to run a stack
# with the column: over that band the data says "nothing I could see", and a
# solver reading it as zero will report a parasitic absorption that is a lower
# bound rather than an estimate.
#
# Not flagged: a zero tail at either end of the range, which is the range
# ending, and a hole whose own neighbors sit within a decade of the workbook's
# absorption floor, which is the 4.22 floor rule doing exactly its job. Clear
# glass and an optical silicone have holes of that second kind, 200 nm and
# 600 nm wide, and calling them unresolved would be calling the rule a fault.

#: A hole has to be wider than this before it is worth a word. Below it the
#: column is dotted with single zeros from noise crossing the axis, which a plot
#: shows as speckle and which no stack result can feel.
MIN_HOLE_NM = 20.0

#: And wider than this before the column is called unresolved rather than
#: patchy. Half of a 100 nm hole is inside any window a photovoltaic stack is
#: run over; a 20 nm one is an artifact in a corner of it.
BAD_HOLE_NM = 100.0

#: How far above the absorption floor a hole's own neighbors have to sit before
#: the hole counts as missing information rather than as the floor rule.
FLOOR_MARGIN = 10.0


@dataclass
class UnresolvedK:
    """Where a column's k is zero with absorption on both sides of it."""
    #: (start_nm, end_nm, points) for each hole, widest first
    bands: tuple = ()
    widest_nm: float = 0.0
    total_nm: float = 0.0
    points: int = 0

    @property
    def clean(self) -> bool:
        return not self.bands

    @property
    def grade(self) -> str:
        if self.clean:
            return "Clean"
        return "Unresolved" if self.widest_nm >= BAD_HOLE_NM else "Patchy"

    def label(self) -> str:
        if self.clean:
            return ""
        a, b, _ = self.bands[0]
        span = f"{a:.0f}-{b:.0f} nm"
        if len(self.bands) > 1:
            span += f" and {len(self.bands) - 1} more"
        return f"k unresolved {span}"

    def detail(self) -> str:
        if self.clean:
            return ("k is never zero between two absorbing points, so nothing "
                    "in this column is a hole standing in for data.")
        holes = "; ".join(f"{a:.0f}-{b:.0f} nm ({n} points)"
                          for a, b, n in self.bands[:4])
        more = "" if len(self.bands) <= 4 else f"; and {len(self.bands) - 4} more"
        return (f"k is exactly zero over {self.total_nm:.0f} nm in "
                f"{len(self.bands)} band(s) with absorption on both sides: "
                f"{holes}{more}. Zero there means the source could not resolve k, "
                f"not that the material is transparent, so any absorption this "
                f"column produces over those bands is a lower bound. Check the "
                f"Matched against note for how the column was read.")


def unresolved_k(lambda_nm, k) -> UnresolvedK:
    """
    Find the runs of exact zero that sit between two absorbing points.

    Interior only, and only where the absorption on both sides is well clear of
    the workbook's own floor; see the note above for what each exclusion is
    protecting.
    """
    lam = np.asarray(lambda_nm, dtype=float)
    kk_ = np.asarray(k, dtype=float)
    good = np.isfinite(lam) & np.isfinite(kk_)
    lam, kk_ = lam[good], kk_[good]
    order = np.argsort(lam)
    lam, kk_ = lam[order], kk_[order]
    if lam.size < 3:
        return UnresolvedK()

    zero = kk_ <= 0.0
    edges = np.diff(np.concatenate(([0], zero.view(np.int8), [0])))
    starts, ends = np.where(edges == 1)[0], np.where(edges == -1)[0]

    bands = []
    for a, b in zip(starts, ends):
        if a == 0 or b == lam.size:          # the range ending, not a hole
            continue
        width = float(lam[b - 1] - lam[a])
        if width < MIN_HOLE_NM:
            continue
        alpha_edges = [4.0 * np.pi * kk_[i] / (lam[i] * 1e-7) for i in (a - 1, b)]
        if max(alpha_edges) < FLOOR_MARGIN * ABSORPTION_FLOOR_CM1:
            continue                          # the 4.22 floor rule, not a hole
        bands.append((float(lam[a]), float(lam[b - 1]), int(b - a)))

    bands.sort(key=lambda band: band[0] - band[1])    # widest first
    return UnresolvedK(bands=tuple(bands),
                       widest_nm=max((b - a for a, b, _ in bands), default=0.0),
                       total_nm=float(sum(b - a for a, b, _ in bands)),
                       points=int(sum(n for _, _, n in bands)))


# How bad each verdict is, so the two axes can be compared and the worse shown
# where there is only room for one. Kept explicit rather than derived from the
# band order, because the two scales are not the same length and lining them up
# is a judgement: a severe floor is as disqualifying as a failed KK check.
SEVERITY = {"Consistent": 0, "Inconsistent": 4,
            "Clean": 0, "Slight": 1, "Floor": 3, "Severe": 4,
            # labels an older version stored in a workbook
            "Excellent": 0, "Very good": 1, "Good": 2, "Fair": 3, "Bad": 4}


def worst_of(*verdicts):
    """
    The verdict a reader should see when only one fits.

    Returns the graded one with the highest severity, or the first ungraded one
    if none could be graded, so a cell never shows a pass that another check
    contradicts.
    """
    graded = [v for v in verdicts if v is not None and v.graded]
    if not graded:
        return next((v for v in verdicts if v is not None), None)
    return max(graded, key=lambda v: SEVERITY.get(v.grade, 0))


def grade_database(db, names=None, progress=None) -> dict:
    """
    Grade every material in a MaterialDatabase.

    `progress`, when given, is called with (index, total, name) before each one,
    since a hundred O(N^2) transforms is a few seconds and a caller with a
    window open will want to say so.
    """
    out = {}
    todo = list(names if names is not None else db.names)
    for i, name in enumerate(todo):
        if progress is not None:
            progress(i, len(todo), name)
        try:
            out[name] = kk_consistency(*db.raw_columns(name))
        except Exception as exc:
            out[name] = KKQuality(note=f"could not be read: {exc}")
    return out

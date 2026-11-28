"""
Consistency checks: every self-test the tool can run, in one place.

The tool already computed most of these numbers. The energy-closure error sits on
the Stack definition tab, the fit R values sit in the IQE table, the Kramers-Kronig
residual sits on its own tab, the loss budget closes or it does not. Each one is
visible only if you happen to be looking at the tab that owns it, and each one on
its own is easy to dismiss. Collected and graded together they answer a different
and more useful question: is anything about this analysis inconsistent, and what
should be fixed first.

That question is the one that matters here, because almost every wrong number this
tool has produced came from a wrong input rather than a wrong fit. A layer missing
from the stack, optical constants describing a different bandgap, a corrupt column
in the materials workbook: none of those make a fit fail. They make it succeed and
return something plausible. The checks below are chosen to be the ones that catch
that class of problem.

Two kinds of check appear here and they are worth telling apart.

  Hard checks     violate a conservation law or a definition, so a failure means
                  something is definitely wrong: absorptance outside [0, 1], EQE
                  larger than the light the model says the absorber absorbs, a
                  collection efficiency above 1, energy not conserved.

  Soft checks     compare a number against a threshold that is a judgement, not a
                  law: a fit R below 0.95, a 30 meV bandgap mismatch. A warning
                  there means look, not that the result is void.

Every check states its threshold in `detail` and what to do about it in `meaning`,
so the panel does not need a legend and an exported report stands on its own.

Nothing here imports Qt, so the same checks run in the GUI panel and in a script.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

OK, WARN, FAIL, SKIP = "ok", "warn", "fail", "skip"

_RANK = {OK: 0, SKIP: 0, WARN: 1, FAIL: 2}

# Groups, in the order they are reported. Optical model first because everything
# downstream is conditional on it.
GROUPS = (
    "Optical model",
    "Measurement vs model",
    "Collection fits",
    "Optical constants",
    "Photocurrent budget",
    "Build and data",
)


@dataclass
class Check:
    """One test, its result, and what to do about it."""
    name: str
    status: str
    group: str
    value: float = np.nan
    detail: str = ""        # the number that was measured, against its threshold
    meaning: str = ""       # what a failure means and what to change
    subject: str = ""       # device label, or empty for a model-wide check

    @property
    def is_problem(self) -> bool:
        return self.status in (WARN, FAIL)


@dataclass
class CheckReport:
    checks: list = field(default_factory=list)
    context: list = field(default_factory=list)   # what was available to check

    def counts(self) -> dict:
        out = {OK: 0, WARN: 0, FAIL: 0, SKIP: 0}
        for c in self.checks:
            out[c.status] = out.get(c.status, 0) + 1
        return out

    def worst(self) -> str:
        return max((c.status for c in self.checks), key=lambda s: _RANK.get(s, 0),
                   default=SKIP)

    def problems(self) -> list:
        """Failures first, then warnings, in the order the groups are defined."""
        order = {g: i for i, g in enumerate(GROUPS)}
        bad = [c for c in self.checks if c.is_problem]
        return sorted(bad, key=lambda c: (-_RANK.get(c.status, 0),
                                          order.get(c.group, 99), c.name))

    def headline(self) -> str:
        n = self.counts()
        worst = self.worst()
        if worst == FAIL:
            return (f"{n[FAIL]} check(s) failed and {n[WARN]} raised a warning. "
                    f"A failed check means a result it lists can be wrong; each one "
                    f"below says what it found and what to change.")
        if worst == WARN:
            return (f"No failures, {n[WARN]} warning(s). The results are usable but "
                    f"the warnings below say what is least well determined.")
        if n[OK] == 0:
            return "Nothing to check yet. Compute a stack and run an IQE analysis."
        return f"All {n[OK]} applicable check(s) passed."

    def as_rows(self) -> list:
        return [(c.group, c.subject, c.name, c.status, c.detail, c.meaning)
                for c in self.checks]

    def as_text(self) -> str:
        """Plain-text report, for export and for pasting into a lab notebook."""
        lines = ["CONSISTENCY REPORT", "=" * 70, self.headline(), ""]
        if self.context:
            lines.append("What was checked:")
            lines += [f"  {c}" for c in self.context]
            lines.append("")
        for group in GROUPS:
            in_group = [c for c in self.checks if c.group == group]
            if not in_group:
                continue
            lines.append(group)
            lines.append("-" * len(group))
            for c in in_group:
                who = f"[{c.subject}] " if c.subject else ""
                lines.append(f"  {c.status.upper():5s} {who}{c.name}")
                if c.detail:
                    lines.append(f"        {c.detail}")
                if c.is_problem and c.meaning:
                    lines.append(f"        -> {c.meaning}")
            lines.append("")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# grading helper
# ---------------------------------------------------------------------------


def _grade(value: float, warn: float, fail: float) -> str:
    """Status for a quantity where larger is worse. NaN means the test could not run."""
    if not np.isfinite(value):
        return SKIP
    if value > fail:
        return FAIL
    if value > warn:
        return WARN
    return OK


def _fraction_above(values, threshold, mask=None) -> float:
    """Fraction of the (masked) points exceeding a threshold, NaN if none are usable."""
    v = np.asarray(values, dtype=float)
    good = np.isfinite(v)
    if mask is not None:
        good &= np.asarray(mask, dtype=bool)
    if not good.any():
        return np.nan
    return float(np.mean(v[good] > threshold))


# ---------------------------------------------------------------------------
# the optical model on its own
# ---------------------------------------------------------------------------


def check_optical_model(result, layer_names: list, Tf=None) -> list:
    """
    Conservation laws on a single TMM solve. These are hard checks: the transfer
    matrix method cannot produce a stack that absorbs negative light or emits more
    than it receives, so a failure is a bug in the model setup, not a property of
    the device.
    """
    g = "Optical model"
    checks = []

    err = np.abs(np.asarray(result.echeck, dtype=float) - 1.0)
    worst = float(np.nanmax(err))
    checks.append(Check(
        name="Energy conservation, R + T + sum(A) = 1",
        status=_grade(worst, warn=0.005, fail=0.02), group=g, value=worst,
        detail=f"worst {worst*100:.3f}%, mean {float(np.nanmean(err))*100:.3f}%  "
               f"(warn above 0.5%, fail above 2%)",
        meaning="Light is being created or destroyed somewhere in the solve. The "
                "known cause is the incoherent front glass, whose round trips are "
                "summed to first order; a large error can also come from a layer "
                "whose n,k are extrapolated outside their tabulated range.",
    ))

    A = np.asarray(result.layer_absorbance, dtype=float)
    most_negative = float(np.nanmin(A))
    checks.append(Check(
        name="No layer absorbs a negative amount of light",
        status=OK if most_negative > -1e-6 else FAIL, group=g, value=most_negative,
        detail=f"most negative per-layer absorptance {most_negative:.3e}",
        meaning="A negative absorptance is unphysical. With roughness enabled it "
                "means the scattered flux redistribution took more from a layer "
                "than that layer had, so sigma is beyond the range the scalar "
                "model can describe. Reduce sigma.",
    ))

    R = np.asarray(result.R, dtype=float)
    T = np.asarray(result.T, dtype=float)
    over = float(np.nanmax(R + T))
    checks.append(Check(
        name="Reflectance and transmittance stay inside [0, 1]",
        status=OK if (np.nanmin(R) >= -1e-9 and np.nanmin(T) >= -1e-9
                      and over <= 1.0 + 1e-6) else FAIL,
        group=g, value=over,
        detail=f"min R {np.nanmin(R):.4f}, min T {np.nanmin(T):.4f}, max R+T {over:.4f}",
        meaning="R + T above 1 means the stack returns more light than it receives. "
                "Check the semi-infinite exit convention and the refractive index "
                "of the exit medium.",
    ))

    if Tf is not None:
        tf = np.asarray(Tf, dtype=float)
        lo, hi = float(np.nanmin(tf)), float(np.nanmax(tf))
        checks.append(Check(
            name="Tf is a fraction of the non-reflected light",
            status=OK if (lo >= -1e-9 and hi <= 1.0 + 1e-6) else FAIL,
            group=g, value=hi,
            detail=f"Tf spans {lo:.4f} to {hi:.4f}",
            meaning="Tf is normalized as T/(1-R) on the truncated stack, so it "
                    "cannot leave [0, 1]. A value outside means the truncation "
                    "produced a reflectance at or above 1.",
        ))

    return checks


# ---------------------------------------------------------------------------
# a measured device against the model
# ---------------------------------------------------------------------------


EQE_FLOOR = 0.05    # below this the device is past its absorption edge and the
                    # ratios below are noise divided by noise


def check_device(res, eqe_floor: float = EQE_FLOOR) -> list:
    """
    A DeviceResult against the model that produced it.

    The first check here is the important one in the whole module. A device cannot
    collect more electrons than the absorber absorbed photons, so measured EQE
    above the modeled absorptance of the active layer is proof that the optical
    model is wrong, independently of every fit downstream. It is the only check
    that tests the stack architecture itself, and it is the one that fires when a
    layer is missing, mislabelled or given the wrong optical constants.
    """
    g = "Measurement vs model"
    who = res.label
    checks = []

    eqe = np.asarray(res.eqe, dtype=float)
    bright = np.isfinite(eqe) & (eqe > eqe_floor)

    if res.A_active is not None:
        with np.errstate(invalid="ignore", divide="ignore"):
            ratio = eqe / np.asarray(res.A_active, dtype=float)
        frac = _fraction_above(ratio, 1.0, bright)
        worst = float(np.nanmax(np.where(bright, ratio, np.nan))) if bright.any() else np.nan
        checks.append(Check(
            name="EQE does not exceed the modeled absorptance of the absorber",
            status=_grade(frac, warn=0.0, fail=0.02), group=g, subject=who, value=frac,
            detail=f"{frac*100:.1f}% of the points above EQE {eqe_floor:g} violate it, "
                   f"worst ratio {worst:.3f}  (warn above 0%, fail above 2%)",
            meaning="This is the check that tests the stack itself. EQE above "
                    "A_active means the model says less light reached the absorber "
                    "than the device turned into current, which no internal "
                    "quantum efficiency can explain. The layer list, a layer "
                    "thickness or a set of optical constants is wrong. Fix this "
                    "before quoting fC(0), A_par or the loss budget, since all "
                    "three are computed from the same solve.",
        ))
    else:
        checks.append(Check(
            name="EQE does not exceed the modeled absorptance of the absorber",
            status=SKIP, group=g, subject=who,
            detail="the full-stack solve was not kept for this device",
        ))

    frac_af = res.absorbed_fraction
    if frac_af is not None:
        af = np.asarray(frac_af, dtype=float)
        dead = _fraction_above(-af, -1e-6, bright)
        checks.append(Check(
            name="The absorbed fraction stays positive where the device responds",
            status=_grade(dead, warn=0.0, fail=0.02), group=g, subject=who, value=dead,
            detail=f"{dead*100:.1f}% of the points above EQE {eqe_floor:g} have an "
                   f"absorbed fraction at or below zero",
            meaning="IQE is EQE divided by this, so those points are undefined and "
                    "are returned as NaN. In the A_par method it means the modeled "
                    "parasitic absorptance exceeded the measured 1-R-T, which again "
                    "points at the stack rather than at the measurement.",
        ))

    if res.R_used is not None:
        rt = np.asarray(res.R_used, dtype=float) + np.asarray(res.T_used, dtype=float)
        bad = _fraction_above(rt, 1.0, bright)
        checks.append(Check(
            name="Measured R + T does not exceed 1",
            status=_grade(bad, warn=0.0, fail=0.01), group=g, subject=who, value=bad,
            detail=f"{bad*100:.1f}% of the points above EQE {eqe_floor:g} exceed it, "
                   f"max R+T {float(np.nanmax(rt)):.4f}",
            meaning="The measurement itself is inconsistent. Check the reference "
                    "calibration of the reflectance channel, and whether a "
                    "specular-only R is being used for a device that scatters.",
        ))

    # the raw ratio, before compute_iqe clips it, so the ceiling is visible
    if frac_af is not None:
        af = np.asarray(frac_af, dtype=float)
        with np.errstate(invalid="ignore", divide="ignore"):
            raw = np.where(af > 1e-6, eqe / np.where(af > 1e-6, af, 1.0), np.nan)
        frac = _fraction_above(raw, 1.0, bright)
        worst = float(np.nanmax(np.where(bright, raw, np.nan))) if bright.any() else np.nan
        checks.append(Check(
            name="IQE does not exceed 1",
            status=_grade(frac, warn=0.0, fail=0.05), group=g, subject=who, value=frac,
            detail=f"{frac*100:.1f}% of the points above EQE {eqe_floor:g} exceed 1, "
                   f"worst {worst:.3f}  (the table shows these clipped at 1.2)",
            meaning="An IQE above 1 is the same violation as the first check, seen "
                    "after the division. Because the reported IQE is clipped, this "
                    "is how much of the curve feeding the strong and weak fits is "
                    "an artifact rather than data.",
        ))

    if res.R_model is not None and res.R_used is not None:
        resid = np.asarray(res.R_model, dtype=float) - np.asarray(res.R_used, dtype=float)
        rmse = float(np.sqrt(np.nanmean(resid ** 2)))
        checks.append(Check(
            name="Modeled reflectance matches the measured one",
            status=_grade(rmse, warn=0.02, fail=0.05), group=g, subject=who, value=rmse,
            detail=f"RMSE {rmse:.4f} in absolute reflectance  "
                   f"(warn above 0.02, fail above 0.05)",
            meaning="Tf is only meaningful once the model reproduces this device's "
                    "own reflectance. A large residual means the thicknesses, the "
                    "roughness or the optical constants do not describe the sample, "
                    "so the front-stack transmittance correcting its EQE is wrong.",
        ))

    if res.fitted_thicknesses:
        pinned = getattr(res, "fit_at_bound", {}) or {}
        checks.append(Check(
            name="Thickness fit stopped on a minimum, not on a bracket",
            status=OK if not pinned else WARN, group=g, subject=who,
            value=float(len(pinned)),
            detail=("every fitted layer landed inside its bracket"
                    if not pinned else
                    "pinned: " + ", ".join(f"layer [{i}] at its {s}imum"
                                           for i, s in sorted(pinned.items()))),
            meaning="A thickness sitting on its bracket was set by the bracket, not "
                    "by the reflectance. Widen it if the value is plausible, or treat "
                    "the layer as undetermined by this measurement if it is not. Note "
                    "that Tf and A_par were computed at that pinned thickness.",
        ))

    if np.isfinite(res.echeck_max):
        checks.append(Check(
            name="Energy conservation of this device's own solve",
            status=_grade(res.echeck_max, warn=0.005, fail=0.02), group=g,
            subject=who, value=res.echeck_max,
            detail=f"worst {res.echeck_max*100:.3f}%",
            meaning="Same conservation law as on the model tab, evaluated at this "
                    "device's fitted thicknesses.",
        ))

    return checks


# ---------------------------------------------------------------------------
# the collection fits
# ---------------------------------------------------------------------------


def check_fits(res, fc0_syst_warn: float = 0.05,
               urbach_lo_meV: float = 5.0, urbach_hi_meV: float = 200.0) -> list:
    """
    The three Taretto fits, graded on physics first and statistics second.

    The Urbach bounds here are deliberately wide. The traffic light elsewhere in
    the tool uses a 10 to 40 meV window, which is a perovskite expectation and does
    not belong in a check that is meant to be material agnostic. Outside 5 to
    200 meV, though, no semiconductor tail is being measured and the fit has
    latched onto something else, which is a statement about the fit rather than
    about the material.
    """
    g = "Collection fits"
    who = res.label
    checks = []
    s, w, u = res.strong, res.weak, res.urbach

    fc0 = s.fc0
    if np.isfinite(fc0):
        over = fc0 - 1.0
        checks.append(Check(
            name="fC(0) is a physical collection efficiency",
            status=OK if 0.0 <= fc0 <= 1.0 else FAIL, group=g, subject=who, value=fc0,
            detail=f"fC(0) = {fc0:.4f}" + (f", which is {over:+.4f} outside [0, 1]"
                                           if not 0.0 <= fc0 <= 1.0 else ""),
            meaning="fC(0) is the fraction of carriers generated at the front face "
                    "that are collected, so it cannot exceed 1. The window search "
                    "already refuses windows that extrapolate above 1, so reaching "
                    "here means no admissible window satisfies it, which points at "
                    "the optical model rather than at the fit.",
        ))

        syst = s.fc0_syst
        checks.append(Check(
            name="fC(0) is determined by the data, not by the window choice",
            status=_grade(syst, warn=fc0_syst_warn, fail=0.15), group=g,
            subject=who, value=syst,
            detail=f"{s.n_windows} window(s) fit equally well; fC(0) ranges over "
                   f"{s.fc0_lo:.4f} to {s.fc0_hi:.4f} across them (systematic "
                   f"{syst:.4f}), regression error {s.fc0_se:.4f}"
                   + f"  (warn above {fc0_syst_warn:g})",
            meaning="Windows inside the R tolerance are indistinguishable to the "
                    "search, so this spread is the part of fC(0) the measurement "
                    "does not fix. When it is this large, quote the range rather "
                    "than the single value, and check whether the absorber "
                    "thickness is well enough known to place the window at d/4.",
        ))

        if np.isfinite(s.fc0_total) and fc0 + s.fc0_total > 1.0 and fc0 <= 1.0:
            checks.append(Check(
                name="fC(0) stays below 1 within its error bar",
                status=WARN, group=g, subject=who, value=fc0 + s.fc0_total,
                detail=f"fC(0) + total error = {fc0 + s.fc0_total:.4f}",
                meaning="The central value is physical but the upper end of the "
                        "error bar is not, so the fit is sitting against the "
                        "ceiling rather than measuring a value below it.",
            ))

    checks.append(Check(
        name="fC'(0) is negative",
        status=SKIP if not np.isfinite(s.fc_prime) else (OK if s.fc_prime < 0 else FAIL),
        group=g, subject=who, value=s.fc_prime,
        detail=f"fC'(0) = {s.fc_prime:.3e} nm⁻¹",
        meaning="Collection must get worse with generation depth in this expansion. "
                "A positive slope means the fitted region is not the linear "
                "strong-absorption regime.",
    ))

    checks.append(Check(
        name="Strong-absorption fit quality",
        status=_grade(1.0 - s.r2, warn=0.05, fail=0.15), group=g, subject=who, value=s.r2,
        detail=f"R² = {s.r2:.4f} over {s.n_points} points"
               + (f", window {s.window_nm[0]:.0f} to {s.window_nm[1]:.0f} nm"
                  if s.window_nm else "")
               + "  (warn below 0.95, fail below 0.85)",
        meaning="fC(0) is an extrapolation to α⁻¹ = 0 from this window, so "
                "curvature inside it is amplified in the intercept.",
    ))

    if np.isfinite(w.mean_fc):
        checks.append(Check(
            name="Average fC from the weak-absorption fit is at most 1",
            status=OK if w.mean_fc <= 1.05 else FAIL, group=g, subject=who, value=w.mean_fc,
            detail=f"<fC> = {w.mean_fc:.3f}"
                   + (f", ranging {w.mean_fc_lo:.3f} to {w.mean_fc_hi:.3f} across "
                      f"{w.n_windows} equally good window(s)"
                      if np.isfinite(w.mean_fc_lo) else ""),
            meaning="The weak-absorption slope is <fc> times the thickness, so a "
                    "value above 1 means the window is not in the weak regime. The "
                    "usual cause is tabulated k flatlining below the gap, which "
                    "makes alpha stop changing while the IQE keeps falling.",
        ))

    if np.isfinite(u.EU_eV):
        eu_meV = u.EU_eV * 1000
        status = OK if urbach_lo_meV <= eu_meV <= urbach_hi_meV else FAIL
        checks.append(Check(
            name="Urbach energy is a plausible band tail",
            status=status, group=g, subject=who, value=eu_meV,
            detail=f"EU = {eu_meV:.1f} meV"
                   + (f", ranging {u.EU_lo_eV*1000:.1f} to {u.EU_hi_eV*1000:.1f} meV "
                      f"across {u.n_windows} equally good window(s)"
                      if np.isfinite(u.EU_lo_eV) else "")
                   + f"  (bounds {urbach_lo_meV:g} to {urbach_hi_meV:g} meV)",
            meaning="Outside these bounds the sub-gap slope is not a band tail. "
                    "Below the lower bound the window is too short to be resolved; "
                    "above the upper bound it has caught the measurement noise floor "
                    "rather than the tail.",
        ))

    for note in res.notes:
        checks.append(Check(
            name="Fit reported a problem", status=WARN, group=g, subject=who,
            detail=note,
            meaning="Raised by the fit itself while it ran.",
        ))

    return checks


# ---------------------------------------------------------------------------
# optical constants
# ---------------------------------------------------------------------------


def check_bandgap(eg_pv_ev: float, eg_tauc_ev: float, material: str) -> Check:
    """
    The measured absorption edge against the one the tabulated k implies.

    A mismatch here is not a small correction. Everything computed near the edge,
    Tf and the generation profile included, is being evaluated for a material with
    a different gap than the device, and the strong-absorption window is defined by
    alpha, so it moves too.
    """
    g = "Optical constants"
    if not (np.isfinite(eg_pv_ev) and np.isfinite(eg_tauc_ev)):
        return Check(name="Measured bandgap matches the tabulated optical constants",
                     status=SKIP, group=g,
                     detail="one of the two gaps could not be extracted")
    diff_meV = (eg_pv_ev - eg_tauc_ev) * 1000
    return Check(
        name="Measured bandgap matches the tabulated optical constants",
        status=_grade(abs(diff_meV), warn=20.0, fail=50.0), group=g, value=diff_meV,
        detail=f"Eg,PV {eg_pv_ev:.4f} eV from the EQE edge against Eg,Tauc "
               f"{eg_tauc_ev:.4f} eV for {material}, mismatch {diff_meV:+.0f} meV  "
               f"(warn above 20 meV, fail above 50 meV)",
        meaning="The optical constants describe a different material than the "
                "device. Use the bandgap alignment on the IQE tab to shift the "
                "wavelength axis of the absorber's n,k, then refit.",
    )


def check_subgap_k(wavelength_nm, k, eg_pv_ev: float,
                   flat_per_nm: float = 1e-3, max_flat_nm: float = 20.0,
                   material: str = "") -> Check:
    """
    Whether the tabulated k actually falls below the gap, or simply stops.

    This is the failure that produced an 87 um collection length in a 630 nm film.
    Below the gap the extinction coefficient of a real absorber keeps dropping, so
    alpha keeps changing; a column that has been padded to fill out a wavelength
    range instead holds one value, and any fit taken against alpha there is fitting
    a constant while the EQE around it still falls.

    Rather than comparing k across a fixed window, this looks for the flat run
    itself, which is what a padded column actually looks like and what tells the
    user where to trim. A fixed window is easy to fool: on the bundled absorber the
    padding starts at 850 nm, so a window from the gap edge to 100 nm past it
    straddles the transition, sees a factor of 97 and passes while the region the
    weak fit reads is entirely constant.

    The threshold is set by the physics of a band tail. With k proportional to
    exp(-(Eg - E)/EU), the relative change of k per nanometer is |dE/dlambda| / EU,
    which near 850 nm is about 7% per nm for a 25 meV tail and still 1.7% per nm
    for an unusually broad 100 meV one. Anything below 0.1% per nm is therefore not
    a tail of any width, which keeps the test material agnostic.
    """
    g = "Optical constants"
    name = "Tabulated k keeps falling below the bandgap"
    if not np.isfinite(eg_pv_ev):
        return Check(name=name, status=SKIP, group=g,
                     detail="no measured gap to place the sub-gap window")

    lam = np.asarray(wavelength_nm, dtype=float)
    kk = np.asarray(k, dtype=float)
    order = np.argsort(lam)
    lam, kk = lam[order], kk[order]
    edge_nm = 1239.841984 / eg_pv_ev
    band = (lam > edge_nm) & np.isfinite(kk) & (kk > 0)
    if band.sum() < 5:
        return Check(name=name, status=SKIP, group=g,
                     detail=f"only {int(band.sum())} usable tabulated points below "
                            f"the gap ({edge_nm:.0f} nm)")

    lam_b, k_b = lam[band], kk[band]
    dlam = np.diff(lam_b)
    with np.errstate(invalid="ignore", divide="ignore"):
        rate = np.abs(np.diff(k_b)) / (k_b[:-1] * np.where(dlam > 0, dlam, np.nan))
    flat = np.isfinite(rate) & (rate < flat_per_nm)

    # longest contiguous flat run, and where it starts
    best_len, best_start = 0.0, np.nan
    run_start = None
    for i, is_flat in enumerate(flat):
        if is_flat and run_start is None:
            run_start = i
        if (not is_flat or i == len(flat) - 1) and run_start is not None:
            end = i if not is_flat else i + 1
            span = float(lam_b[end] - lam_b[run_start])
            if span > best_len:
                best_len, best_start = span, float(lam_b[run_start])
            run_start = None

    # Kurt, 2026-11-01: say whose k, and what the limit in brackets is.
    whose = f"k of {material}" if material else "the absorber's k"
    limit = (f"a constant stretch longer than {max_flat_nm:g} nm fails, since a real "
             f"band tail changes k by at least 1.7% per nm")
    if best_len <= max_flat_nm:
        return Check(
            name=name, status=OK, group=g, value=best_len,
            detail=f"{whose} keeps changing past the {edge_nm:.0f} nm gap edge; its "
                   f"longest constant stretch is {best_len:.0f} nm ({limit})",
        )
    return Check(
        name=name, status=FAIL, group=g, value=best_len,
        detail=f"{whose} is constant over {best_len:.0f} nm from {best_start:.0f} nm, "
               f"past the {edge_nm:.0f} nm gap edge ({limit})",
        meaning=f"Past {best_start:.0f} nm the tabulated k stops changing (padded data), "
                f"so the absorption coefficient there is not a measurement while the "
                f"EQE keeps falling. The weak-absorption and Urbach fits on the IQE tab "
                f"read that band and would return numbers from it. End the IQE "
                f"analysis range at {best_start:.0f} nm, or choose another n,k dataset "
                f"for the absorber on the Stack definition tab.",
    )


def check_material_coverage(db, materials, lam) -> Check:
    """
    Whether every material in the stack has real numbers over the whole computed
    range.

    The loader clamps outside a column's data rather than refusing, so asking for
    350 nm from a column that starts at 370 returns the 370 nm value without
    saying so. That is the same straight-line extrapolation this project removed
    from a workbook column, only moved into the code where nothing can see it.
    This check makes it visible.

    It warns rather than fails. A clamped edge does not invalidate the solve, and
    for a window layer far from the absorption edge it can be harmless. Whether it
    matters depends on how much light lands in the clamped band, which is why the
    detail line reports the span and the share of wavelength points affected
    instead of grading it.
    """
    g = "Optical constants"
    name = "Optical constants cover the computed range"
    names = list(dict.fromkeys(materials or []))
    if db is None or not names or lam is None or len(np.atleast_1d(lam)) == 0:
        return Check(name=name, status=SKIP, group=g,
                     detail="compute a stack to check its materials")

    lam = np.asarray(lam, dtype=float)
    lo_want, hi_want = float(np.nanmin(lam)), float(np.nanmax(lam))
    clamped = []
    seen = 0
    for m in names:
        try:
            lo, hi = db.coverage_nm(m)
        except Exception:
            continue
        if not (np.isfinite(lo) and np.isfinite(hi)):
            continue
        seen += 1
        below = max(0.0, lo - lo_want)
        above = max(0.0, hi_want - hi)
        if below <= 0.0 and above <= 0.0:
            continue
        share = float(np.mean((lam < lo) | (lam > hi)))
        where = []
        if below > 0:
            where.append(f"{lo_want:.0f}-{lo:.0f} nm")
        if above > 0:
            where.append(f"{hi:.0f}-{hi_want:.0f} nm")
        clamped.append((max(below, above), m, " and ".join(where), share))

    if seen == 0:
        return Check(name=name, status=SKIP, group=g,
                     detail="none of the stack's materials were found in the database")
    if not clamped:
        return Check(
            name=name, status=OK, group=g, value=0.0,
            detail=f"all {seen} material(s) have data over the whole "
                   f"{lo_want:.0f}-{hi_want:.0f} nm range",
            meaning="")

    clamped.sort(reverse=True)
    worst = clamped[0][0]
    detail = "; ".join(f"{m} clamped over {w} ({100*s:.0f}% of points)"
                       for _, m, w, s in clamped[:4])
    if len(clamped) > 4:
        detail += f"; and {len(clamped) - 4} more"
    return Check(
        name=name, status=WARN, group=g, value=worst, detail=detail,
        meaning="Outside its tabulated range a material is held at its edge value, "
                "so n and k stop changing while the real ones do not. Nothing in "
                "the solve marks those wavelengths, and every downstream number "
                "reads them as data: absorptance, the loss budget, and any fit "
                "whose window reaches into the clamped band. Either narrow the "
                "analysis range to where every material has data, or replace the "
                "column with one that covers it. Check the material's row in "
                "Sources for where its numbers actually stop.",
    )


def check_spectrum_coverage(spectrum_span, lam, name="") -> Check:
    """
    Whether the chosen light covers the wavelengths being computed.

    A lamp measured over 380-780 nm against an analysis running to 850 nm has
    70 nm of the range lit by nothing, and the photocurrent is right only if
    the lamp really emits nothing there. For an LED that is true. For a
    spectrum that was merely truncated it is not, and the difference is
    invisible in the answer, which is why it is stated here.
    """
    g = "Optical constants"
    name_ = "The spectrum covers the computed range"
    if spectrum_span is None or lam is None or len(np.atleast_1d(lam)) == 0:
        return Check(name=name_, status=SKIP, group=g,
                     detail="compute a stack to check its illuminant")
    lam = np.asarray(lam, dtype=float)
    lo_s, hi_s = float(spectrum_span[0]), float(spectrum_span[1])
    outside = (lam < lo_s) | (lam > hi_s)
    share = float(np.mean(outside))
    if not outside.any():
        return Check(name=name_, status=OK, group=g, value=0.0,
                     detail=f"{name or 'the spectrum'} covers "
                            f"{lam.min():.0f}-{lam.max():.0f} nm", meaning="")
    where = []
    if (lam < lo_s).any():
        where.append(f"{lam.min():.0f}-{lo_s:.0f} nm")
    if (lam > hi_s).any():
        where.append(f"{hi_s:.0f}-{lam.max():.0f} nm")
    return Check(
        name=name_, status=WARN, group=g, value=share,
        detail=f"{name or 'the spectrum'} stops at {lo_s:.0f}-{hi_s:.0f} nm; "
               f"{' and '.join(where)} is outside it "
               f"({100 * share:.0f}% of the points)",
        meaning="Those wavelengths are treated as receiving no light at all, "
                "which is correct for a lamp that genuinely emits nothing "
                "there and wrong for a spectrum that was simply cut short. A "
                "white LED measured over 380-780 nm against an analysis "
                "running to 850 nm is the normal case and needs no action; the "
                "photocurrent already excludes a band the lamp does not "
                "illuminate. If the spectrum was truncated rather than "
                "finished, either narrow the wavelength range to where it has "
                "data or load one that covers the whole range.",
    )


def check_data_quality(db, materials, active_name="", tmm_result=None,
                       active_index=None, flux=None) -> Check:
    """
    Whether any material in the stack has a sub-gap absorption floor, and what it
    costs.

    Kramers-Kronig consistency is close to blind to this. A slowly varying
    baseline added to k barely perturbs the dispersion of n, so a dataset can be
    perfectly self-consistent and still claim absorption a hundred nanometers
    below its own edge. MAPbI3 (Ball 2015) is Consistent on Kramers-Kronig and
    never falls below 1.8e4 /cm anywhere in its range.

    The grade alone would be easy to skim past, so where the flooring layer is
    the absorber and a computed result is to hand, this reports the photocurrent
    the model collects redward of that layer's own absorption edge. Some of it is
    a real Urbach tail; on a floored dataset most of it is not, and either way it
    is the number that decides whether the defect matters for this stack.
    """
    g = "Optical constants"
    name = "Sub-gap absorption is not a floor"
    names = list(dict.fromkeys(materials or []))
    if db is None or not names:
        return Check(name=name, status=SKIP, group=g,
                     detail="compute a stack to check its materials")

    flagged = []
    for m in names:
        try:
            quality = db.sub_gap_quality(m)
        except Exception:
            continue
        if quality.graded and quality.grade in ("Floor", "Severe"):
            flagged.append((quality.grade == "Severe", quality.decades, m, quality))
    if not flagged:
        return Check(name=name, status=OK, group=g, value=0.0,
                     detail=f"no floor found in {len(names)} material(s)",
                     meaning="")

    flagged.sort(key=lambda r: (not r[0], r[1]))
    parts = [f"{m} falls only {q.decades:.1f} decades from its peak, to "
             f"{q.floor_cm1:.1e} /cm ({q.grade})" for _, _, m, q in flagged[:3]]
    if len(flagged) > 3:
        parts.append(f"and {len(flagged) - 3} more")
    detail = "; ".join(parts)

    # what it costs, when the flooring layer is the one collecting current
    cost = ""
    active_flagged = next((q for _, _, m, q in flagged if m == active_name), None)
    if (active_flagged is not None and tmm_result is not None
            and active_index is not None and flux is not None):
        try:
            from .photocurrent import jsc_mA_cm2

            lam = np.asarray(tmm_result.lam, dtype=float)
            absorbed = np.asarray(tmm_result.layer_absorbance[active_index], dtype=float)
            edge = float(active_flagged.edge_nm)
            below = lam > edge
            if below.any():
                total = jsc_mA_cm2(absorbed, flux, lam)
                tail = jsc_mA_cm2(np.where(below, absorbed, 0.0), flux, lam)
                if np.isfinite(total) and total > 0:
                    cost = (f". The absorber collects {tail:.2f} mA/cm2 beyond "
                            f"{edge:.0f} nm, {100 * tail / total:.0f}% of its "
                            f"{total:.2f} mA/cm2, from a tail this dataset does "
                            f"not resolve")
        except Exception:
            cost = ""

    severe = any(is_severe for is_severe, _, _, _ in flagged)
    return Check(
        name=name, status=WARN, group=g, value=flagged[0][1],
        detail=detail + cost,
        meaning="Below its absorption edge a real material's absorption falls by "
                "orders of magnitude. A dataset whose alpha stops falling and "
                "plateaus is reporting a baseline, from scattering or from the "
                "limits of the fit, as though it were absorption. Kramers-Kronig "
                "does not catch this: a smooth baseline added to k barely changes "
                "the dispersion of n, so such a column can be entirely "
                "self-consistent and still be wrong here. If the flooring layer "
                "is the absorber, the model will collect photocurrent the real "
                "film does not, and the further into the near infrared the "
                "analysis integrates the worse it gets. If it is a window or "
                "transport layer, it will show as parasitic absorption that is "
                "not really there. Check the material's row in Sources, and "
                "prefer a dataset whose sub-gap k was measured rather than "
                "fitted."
                + (" One of these is Severe, under two decades, which means its "
                   "tail is not usable at all." if severe else ""),
    )


def check_kk(kk_result, material: str = "") -> Check:
    """Kramers-Kronig self-consistency of one n,k pair, if the transform was run."""
    g = "Optical constants"
    if kk_result is None or not np.isfinite(getattr(kk_result, "rmse_central", np.nan)):
        return Check(name="Kramers-Kronig consistency of the optical constants",
                     status=SKIP, group=g,
                     detail="run a transform with a reference on the Kramers-Kronig tab")
    central = float(kk_result.rmse_central)
    return Check(
        name="Kramers-Kronig consistency of the optical constants",
        status=_grade(central, warn=0.05, fail=0.25), group=g, value=central,
        detail=f"central-window RMSE {central:.4f} for {material or 'the transformed pair'}"
               f"  (warn above 0.05, fail above 0.25)",
        meaning="n and k of one material are not independent. A large residual in "
                "the central part of the window, away from the truncation error at "
                "the edges, means the tabulated pair is not self-consistent and at "
                "least one of the two is unreliable.",
    )


# ---------------------------------------------------------------------------
# photocurrent budget
# ---------------------------------------------------------------------------


def check_budget(budget) -> list:
    """The loss budget must close, and its parasitic rows must be the IQE tab's A_par."""
    g = "Photocurrent budget"
    if budget is None or budget.incident <= 0:
        return [Check(name="Photocurrent budget closes", status=SKIP, group=g,
                      detail="no budget available; compute a stack first")]
    rel = abs(budget.residual) / budget.incident
    return [Check(
        name="Photocurrent budget closes",
        status=_grade(rel, warn=0.002, fail=0.01), group=g, value=rel,
        detail=f"residual {budget.residual:+.4f} mA/cm² on {budget.incident:.3f} "
               f"incident, {rel*100:.3f}%  (warn above 0.2%, fail above 1%)",
        meaning="Every photon is either reflected, absorbed somewhere or "
                "transmitted, so the terms must sum to the incident current. A "
                "residual is the same energy leak the conservation check reports, "
                "weighted by the solar spectrum.",
    )]


# ---------------------------------------------------------------------------
# assembly
# ---------------------------------------------------------------------------


def run_checks(*, tmm_result=None, layer_names=None, Tf=None, devices=None,
               budget=None, kk_result=None, kk_material="",
               eg_tauc_ev=np.nan, absorber_name="",
               absorber_lam=None, absorber_k=None,
               materials_db=None, stack_materials=None,
               active_index=None, flux=None,
               spectrum_span=None, spectrum_name="") -> CheckReport:
    """
    Everything that can be checked from whatever the session currently holds.

    Each argument is optional and a missing one produces skipped checks rather
    than an error, so the panel is useful after computing a stack and gets more
    useful after running an IQE analysis. Nothing here recomputes physics: it
    reads results that already exist, which is what keeps the panel honest, since
    it cannot pass by re-deriving a number differently from the tab that reported
    it.
    """
    report = CheckReport()

    if tmm_result is not None:
        report.context.append(
            f"Optical model: {len(layer_names or [])} layers, "
            f"{len(tmm_result.lam)} wavelength points.")
        report.checks += check_optical_model(tmm_result, layer_names or [], Tf=Tf)
    else:
        report.checks.append(Check(name="Optical model computed", status=SKIP,
                                   group="Optical model",
                                   detail="click Compute on the Stack definition tab"))

    devices = list(devices or [])
    if devices:
        report.context.append(f"IQE analysis: {len(devices)} device(s).")
        for res in devices:
            report.checks += check_device(res)
        for res in devices:
            report.checks += check_fits(res)
    else:
        report.checks.append(Check(name="IQE analysis available", status=SKIP,
                                   group="Measurement vs model",
                                   detail="run the analysis on the IQE tab"))

    eg_pv = np.nan
    if devices:
        gaps = [r.eg_pv_ev for r in devices if np.isfinite(r.eg_pv_ev)]
        if gaps:
            eg_pv = float(np.mean(gaps))
    report.checks.append(check_bandgap(eg_pv, eg_tauc_ev, absorber_name))

    if absorber_lam is not None and absorber_k is not None:
        report.checks.append(check_subgap_k(absorber_lam, absorber_k, eg_pv,
                                            material=absorber_name))

    report.checks.append(check_material_coverage(
        materials_db, stack_materials if stack_materials is not None else layer_names,
        tmm_result.lam if tmm_result is not None else None))
    report.checks.append(check_spectrum_coverage(
        spectrum_span, tmm_result.lam if tmm_result is not None else None,
        spectrum_name))
    report.checks.append(check_data_quality(
        materials_db, stack_materials if stack_materials is not None else layer_names,
        active_name=absorber_name, tmm_result=tmm_result,
        active_index=active_index, flux=flux))
    report.checks.append(check_kk(kk_result, kk_material))
    report.checks += check_budget(budget)
    report.checks.append(check_build_integrity())

    return report


def check_build_integrity() -> Check:
    """
    Whether the bundled data still matches what this build shipped with.

    This is a scientific check before it is a licensing one. The optical constants
    workbook sets every number the tool produces, and a silently swapped or edited
    copy is exactly the class of fault that took months to notice the last time it
    happened. Comparing against the hashes recorded when the executable was built
    turns that from an invisible change into a reported one.
    """
    from .provenance import BUILD_ID, integrity_summary

    status, sentence = integrity_summary()
    return Check(
        name="Bundled data matches this build",
        status={"ok": OK, "fail": FAIL}.get(status, SKIP),
        group="Build and data",
        detail=sentence,
        meaning="A bundled data file differs from the copy this executable was "
                "built with. Either it was replaced deliberately, in which case "
                "record that alongside any result, or the executable is damaged. "
                f"Quote build {BUILD_ID} when reporting this.",
    )

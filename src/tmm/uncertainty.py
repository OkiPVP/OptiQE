"""
Propagation of optical-constant and thickness uncertainty into fC(0) and fC'(0).

The strong-absorption fit reads fC(0) from the intercept of IQE against α⁻¹ and
fC'(0) from the slope. Both axes carry error, and the tool previously propagated
neither of the two that matter:

  x = α⁻¹ is derived from the tabulated extinction coefficient. An error in k
  moves points horizontally. Ordinary least squares assumes x is exact, so error
  in x attenuates the slope toward zero and biases the intercept, in this case
  upward, because the line is falling.

  the whole chain depends on k as well. The absorber's k sets α on the x axis,
  but it also enters the transfer matrix solve, so it changes Tf, A_par, the
  reflectance fit and therefore the fitted thickness. Perturbing k and looking
  only at the x axis would miss most of the effect.

**The intercept and the slope do not inherit the same error, and the difference
is not a detail.** α is proportional to k, so scaling k by (1+ε) compresses the x
axis, α⁻¹ → α⁻¹/(1+ε). Fitting y = a + b·x to the same y values then leaves a
untouched and returns b(1+ε). At a fixed window, therefore:

    fC(0)  is invariant under a multiplicative error in k
    fC'(0) inherits it exactly one for one, in relative terms

That is algebra, not a claim about this code, and it is checked as such. What the
code adds is the window search, which re-runs on the perturbed data, and the
slope turns out to be much the more window-sensitive of the two. Measured on five
devices with a 5% scale error and nothing else, fC(0) moved by 0.2% while fC'(0)
moved by 9% to 18% on the three devices where the slope is resolved at all. So
one for one is a floor on the slope, not the whole of it.

The practical consequences are worth stating plainly, because they are the reason
to look at this module at all:

  the calibration of the nk table is nearly harmless for fC(0), which is the
  number most papers quote, and it is the floor on the error of fC'(0)

  fC'(0) is never better known than the nk table it was derived from, and is
  usually worse

  when |fC'(0)| is comparable to its own spread the slope is not resolved from
  zero, which happens here on two of the five devices. A relative uncertainty is
  meaningless in that regime; `fc_prime_resolved` flags it and the absolute
  sigma is the thing to quote.

What reaches fC(0) does so only through the paths that are not a pure rescaling:
the wavelength shift, which changes the shape of α(λ) rather than its scale, and
the refitted thickness, which moves the 0.2d to 0.5d window bounds. Both are
propagated below; neither is analytic.

Two more things follow, and the second is the reason this module exists rather
than a closed-form correction.

**The chain has to be re-run.** Each realization perturbs the optical constants,
refits the thickness against the measured reflectance, recomputes the absorbed
fraction, forms the IQE and runs the window search again. Anything less
propagates part of the dependence and silently drops the rest.

**The window term must not be added separately.** The systematic uncertainty
already reported by `StrongFit` comes from the ambiguity in which window to fit.
That ambiguity is itself a function of k: perturbing the optical constants moves
the points, which changes which windows are statistically indistinguishable.
Because the window search is re-run inside every realization, the spread reported
here already contains the window term. Adding the two in quadrature would double
count, and would assume an independence that does not hold.

What is perturbed, and why those three:

  scale       a multiplicative factor on k, the calibration error of the
              measurement that produced the table. This is usually the largest
              term and it is close to fully correlated across wavelength, which
              is why it is applied as one number per realization rather than as
              per-point noise.
  shift       a rigid shift of the wavelength axis, which is how a tabulated
              material differs from the actual film when their band gaps differ.
              The tool already measures this mismatch on the IQE tab; this makes
              it an uncertainty rather than a warning.
  jitter      independent per-point noise, the reading error of the table. It is
              the least important of the three, because it partly averages out
              along a fitted window.

The refractive index is left alone by default, and that is an approximation worth
stating: n and k are linked by Kramers-Kronig, so a k that is 5% low implies an n
that is wrong too. Perturbing k alone therefore understates the total. Set
`n_scale_sigma` to include a crude independent n term, but note that an
independent n and k perturbation is not Kramers-Kronig consistent either. The
honest statement is that this module gives a lower bound on the optical-constant
contribution.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


# ---------------------------------------------------------------------------
# regression that admits error in x
# ---------------------------------------------------------------------------


def deming_fit(x, y, delta: float = 1.0):
    """
    Deming regression: least squares when both axes carry error.

    `delta` is the ratio of the error variances, sigma_y**2 / sigma_x**2, in the
    units of the two axes. delta -> infinity recovers ordinary least squares,
    which is the assumption that x is exact.

    Returns (slope, intercept). The intercept is what fC(0) reads.

    This is offered for the case where the x uncertainty is known and constant.
    When it is not, the Monte Carlo below is the more honest instrument, because
    the error in alpha^-1 is neither constant nor independent between points: it
    is dominated by a single scale factor common to the whole curve.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    good = np.isfinite(x) & np.isfinite(y)
    x, y = x[good], y[good]
    if x.size < 3:
        return np.nan, np.nan

    x_mean, y_mean = x.mean(), y.mean()
    sxx = float(((x - x_mean) ** 2).sum())
    syy = float(((y - y_mean) ** 2).sum())
    sxy = float(((x - x_mean) * (y - y_mean)).sum())
    if sxy == 0:
        return np.nan, np.nan

    term = syy - delta * sxx
    slope = (term + np.sqrt(term ** 2 + 4.0 * delta * sxy ** 2)) / (2.0 * sxy)
    intercept = y_mean - slope * x_mean
    return float(slope), float(intercept)


# ---------------------------------------------------------------------------
# perturbing a tabulated optical constant
# ---------------------------------------------------------------------------


@dataclass
class OpticalUncertainty:
    """
    How well the tabulated optical constants are believed to be known.

    The defaults are deliberately modest and are not measurements: 5% on the
    scale of k and 3 nm on the wavelength axis. Replace them with the numbers
    your own ellipsometry or the source publication supports, and say in the
    paper which you used.
    """
    k_scale_sigma: float = 0.05      # relative, one factor per realization
    shift_sigma_nm: float = 3.0      # rigid shift of the wavelength axis
    k_jitter_sigma: float = 0.0      # relative, independent per point
    n_scale_sigma: float = 0.0       # see the module docstring before using
    thickness_sigma_nm: float = 0.0  # only used when the thickness is not fitted

    def is_trivial(self) -> bool:
        return not any((self.k_scale_sigma, self.shift_sigma_nm,
                        self.k_jitter_sigma, self.n_scale_sigma,
                        self.thickness_sigma_nm))


def perturb_k(lam_nm, k, scale: float, shift_nm: float, jitter: np.ndarray | None = None):
    """
    One realization of a tabulated k.

    The shift is applied by resampling k at wavelengths displaced by `shift_nm`,
    which moves the absorption edge without changing its shape. Values outside
    the tabulated range are held at the edge, which is the same convention the
    materials database uses; over a shift of a few nanometers it affects only the
    extreme points.
    """
    lam_nm = np.asarray(lam_nm, dtype=float)
    k = np.asarray(k, dtype=float)
    shifted = np.interp(lam_nm - shift_nm, lam_nm, k) if shift_nm else k
    out = shifted * scale
    if jitter is not None:
        out = out * (1.0 + jitter)
    return np.clip(out, 0.0, None)


@dataclass
class Propagated:
    """Distribution of the fitted quantities over the realizations."""
    fc0: np.ndarray = field(default_factory=lambda: np.array([]))
    fc_prime: np.ndarray = field(default_factory=lambda: np.array([]))
    thickness_nm: np.ndarray = field(default_factory=lambda: np.array([]))
    eu_meV: np.ndarray = field(default_factory=lambda: np.array([]))
    n_requested: int = 0
    n_attempted: int = 0     # differs from n_requested only if the run was stopped
    stopped: bool = False
    n_failed: int = 0
    baseline_fc0: float = np.nan
    baseline_fc_prime: float = np.nan
    baseline_window_syst: float = np.nan
    uncertainty: "OpticalUncertainty | None" = None

    # -- distribution helpers ------------------------------------------------

    def _q(self, values, lo=2.5, hi=97.5):
        v = np.asarray(values, dtype=float)
        v = v[np.isfinite(v)]
        if v.size < 2:
            return (np.nan, np.nan, np.nan)
        return (float(np.median(v)), float(np.percentile(v, lo)), float(np.percentile(v, hi)))

    @staticmethod
    def _sigma(values) -> float:
        v = np.asarray(values, dtype=float)
        v = v[np.isfinite(v)]
        return float(v.std(ddof=1)) if v.size > 1 else np.nan

    @property
    def n_usable(self) -> int:
        return int(np.isfinite(self.fc0).sum())

    @property
    def fc0_median(self) -> float:
        return self._q(self.fc0)[0]

    @property
    def fc0_interval(self) -> tuple:
        """Central 95% interval of fC(0) over the realizations."""
        _, lo, hi = self._q(self.fc0)
        return (lo, hi)

    @property
    def fc0_sigma(self) -> float:
        return self._sigma(self.fc0)

    @property
    def fc_prime_median(self) -> float:
        return self._q(self.fc_prime)[0]

    @property
    def fc_prime_interval(self) -> tuple:
        """Central 95% interval of fC'(0), in nm^-1."""
        _, lo, hi = self._q(self.fc_prime)
        return (lo, hi)

    @property
    def fc_prime_sigma(self) -> float:
        return self._sigma(self.fc_prime)

    @property
    def fc_prime_rel_sigma(self) -> float:
        """
        Relative spread of fC'(0).

        Compare it against the stated k_scale_sigma, which it should exceed: the
        multiplicative error transfers to the slope one for one at fixed window,
        and the window search can only add to that. A value below k_scale_sigma
        means the propagation is not doing what it claims to.

        Meaningless when the slope is not resolved from zero, because the ratio
        then diverges on a median that is itself noise. Check `fc_prime_resolved`
        before quoting this, and quote `fc_prime_sigma` instead when it is False.
        """
        med = self.fc_prime_median
        sig = self.fc_prime_sigma
        if not (np.isfinite(med) and np.isfinite(sig)) or med == 0:
            return np.nan
        return abs(sig / med)

    @property
    def fc_prime_resolved(self) -> bool:
        """
        Whether fC'(0) is distinguishable from zero across the realizations.

        False means the collection is flat enough over the fit window that the
        optical constants alone cannot establish the sign of the slope, let alone
        its size. Reporting a relative uncertainty in that case is misleading, and
        so is reading anything into the sign.
        """
        med, sig = self.fc_prime_median, self.fc_prime_sigma
        if not (np.isfinite(med) and np.isfinite(sig)):
            return False
        return abs(med) > 2.0 * sig

    @property
    def thickness_interval(self) -> tuple:
        _, lo, hi = self._q(self.thickness_nm)
        return (lo, hi)

    # -- readable output -----------------------------------------------------

    def rows(self) -> list[dict]:
        """One row per propagated quantity, for a table or a CSV."""
        out = []
        for name, values, base, unit, fmt in (
            ("fC(0)", self.fc0, self.baseline_fc0, "", "{:.4f}"),
            ("fC'(0)", self.fc_prime, self.baseline_fc_prime, "nm⁻¹", "{:.3e}"),
            ("Absorber thickness", self.thickness_nm, np.nan, "nm", "{:.1f}"),
            ("Urbach energy", self.eu_meV, np.nan, "meV", "{:.1f}"),
        ):
            median, lo, hi = self._q(values)
            sigma = self._sigma(values)
            rel = abs(sigma / median) if np.isfinite(sigma) and median else np.nan
            # a percentage on a quantity that is not resolved from zero is not a
            # small number badly formatted, it is meaningless
            if name == "fC'(0)" and not self.fc_prime_resolved:
                rel = np.nan
            out.append({
                "quantity": name, "unit": unit, "baseline": base, "median": median,
                "lo": lo, "hi": hi, "sigma": sigma, "rel_sigma": rel, "format": fmt,
            })
        return out

    def summary(self) -> str:
        n_ok = self.n_usable
        total = self.n_attempted or self.n_requested
        if n_ok < 2:
            return (f"Propagation failed: only {n_ok} of {total} "
                    f"realizations produced a usable fit.")

        lo, hi = self.fc0_interval
        lines = [
            f"fC(0) = {self.fc0_median:.4f}, central 95% interval "
            f"{lo:.4f} to {hi:.4f}, sigma {self.fc0_sigma:.4f}",
        ]
        p_lo, p_hi = self.fc_prime_interval
        rel = self.fc_prime_rel_sigma
        resolved = self.fc_prime_resolved
        lines.append(
            f"fC'(0) = {self.fc_prime_median:.3e} nm⁻¹, central 95% interval "
            f"{p_lo:.3e} to {p_hi:.3e}, sigma {self.fc_prime_sigma:.2e}"
            + (f" ({rel * 100:.1f}% relative)" if resolved and np.isfinite(rel) else ""))
        lines.append(
            f"  from {n_ok} of {total} realizations"
            + (f", {self.n_failed} failed" if self.n_failed else "")
            + (f"; stopped early, {self.n_requested} were requested"
               if self.stopped else ""))

        # the asymmetry between the two, stated where the numbers are read
        k_sigma = self.uncertainty.k_scale_sigma if self.uncertainty else np.nan
        if np.isfinite(k_sigma) and k_sigma > 0 and resolved and np.isfinite(rel):
            lines.append(
                f"  the slope carries the k calibration and the intercept does not: "
                f"{k_sigma * 100:.0f}% assumed on k gave {rel * 100:.1f}% on fC'(0). "
                f"Scaling k rescales the α⁻¹ axis, which multiplies the slope by the "
                f"same factor and leaves the value at α⁻¹ = 0 where it was; the excess "
                f"over {k_sigma * 100:.0f}% is the window search moving. fC'(0) is never "
                f"better known than the nk table it came from.")
        if not resolved:
            lines.append(
                "  fC'(0) is NOT resolved from zero: its spread is comparable to its "
                "own value, so neither its size nor its sign is established by this "
                "data. Quote the sigma, not a percentage. Collection is flat enough "
                "over the fit window that the slope carries little information.")

        if np.isfinite(self.baseline_window_syst):
            lines.append(
                f"  the window-choice term alone was {self.baseline_window_syst:.4f}; "
                f"this interval already contains it, because the window search is "
                f"re-run inside every realization. Do not add them.")
        d_lo, d_hi = self.thickness_interval
        if np.isfinite(d_lo):
            lines.append(f"  refitted absorber thickness, central 95%: {d_lo:.1f} to "
                         f"{d_hi:.1f} nm")
        return "\n".join(lines)


def propagate(analyze, lam_nm, k_absorber_nm, n_stack, active_layer,
              uncertainty: OpticalUncertainty, n_draws: int = 200,
              seed: int = 0, progress=None) -> Propagated:
    """
    Re-run the whole analysis chain over perturbed optical constants.

    `analyze(n_stack, k_absorber, thickness_offset_nm) -> DeviceResult` is
    supplied by the caller, so this module needs to know nothing about the GUI or
    about how the device was loaded. It must perform the same steps a normal
    analysis does, including the reflectance fit, because the fitted thickness is
    one of the things that moves.

    lam_nm       the model wavelength grid, matching n_stack's first axis
    k_absorber_nm  (wavelengths, k) of the absorber on the measurement grid

    `progress(done, total)` is called after every realization, failed ones
    included, so a progress bar cannot stall on a device where many draws fail.
    Returning False from it stops the run and returns what has been collected so
    far, which is the honest thing to hand back: the distribution is simply
    thinner than requested and `n_requested` records that.

    The unperturbed analysis is run once at the start, so the returned object
    carries the baseline it should be compared against and the caller does not
    have to run it separately and risk comparing against a different setup.
    """
    rng = np.random.default_rng(seed)
    lam_nm = np.asarray(lam_nm, dtype=float)
    meas_lam, meas_k = k_absorber_nm

    base_fc0 = base_fcp = base_syst = np.nan
    try:
        baseline = analyze(np.array(n_stack, dtype=complex, copy=True),
                           np.asarray(meas_k, dtype=float), 0.0)
    except Exception:
        baseline = None
    if baseline is not None:
        base_fc0 = baseline.strong.fc0
        base_fcp = baseline.strong.fc_prime
        base_syst = baseline.strong.fc0_syst

    fc0, fcp, thick, eu = [], [], [], []
    failed = 0
    stopped = False
    attempted = 0
    for draw in range(n_draws):
        attempted = draw + 1
        scale = 1.0 + rng.normal(0.0, uncertainty.k_scale_sigma) \
            if uncertainty.k_scale_sigma else 1.0
        shift = rng.normal(0.0, uncertainty.shift_sigma_nm) \
            if uncertainty.shift_sigma_nm else 0.0
        n_scale = 1.0 + rng.normal(0.0, uncertainty.n_scale_sigma) \
            if uncertainty.n_scale_sigma else 1.0
        d_offset = rng.normal(0.0, uncertainty.thickness_sigma_nm) \
            if uncertainty.thickness_sigma_nm else 0.0

        jit_model = (rng.normal(0.0, uncertainty.k_jitter_sigma, lam_nm.size)
                     if uncertainty.k_jitter_sigma else None)
        jit_meas = (rng.normal(0.0, uncertainty.k_jitter_sigma, meas_lam.size)
                    if uncertainty.k_jitter_sigma else None)

        # the same perturbation applied on both grids, so the alpha used for the
        # x axis and the k used inside the transfer matrix stay consistent
        stack = np.array(n_stack, dtype=complex, copy=True)
        k_model = perturb_k(lam_nm, stack[:, active_layer].imag, scale, shift, jit_model)
        stack[:, active_layer] = stack[:, active_layer].real * n_scale + 1j * k_model
        k_meas = perturb_k(meas_lam, meas_k, scale, shift, jit_meas)

        try:
            result = analyze(stack, k_meas, d_offset)
        except Exception:
            result = None
        if result is None:
            failed += 1
        else:
            fc0.append(result.strong.fc0)
            fcp.append(result.strong.fc_prime)
            thick.append(result.thickness_nm)
            eu.append(result.urbach.EU_eV * 1000.0)

        if progress is not None and progress(draw + 1, n_draws) is False:
            stopped = True
            break

    return Propagated(
        fc0=np.array(fc0, dtype=float),
        fc_prime=np.array(fcp, dtype=float),
        thickness_nm=np.array(thick, dtype=float),
        eu_meV=np.array(eu, dtype=float),
        n_requested=n_draws,
        n_attempted=attempted,
        stopped=stopped,
        n_failed=failed,
        baseline_fc0=base_fc0,
        baseline_fc_prime=base_fcp,
        baseline_window_syst=base_syst,
        uncertainty=uncertainty,
    )


# ---------------------------------------------------------------------------
# which of the perturbations is actually responsible
# ---------------------------------------------------------------------------

TERMS = (
    ("k scale", "k_scale_sigma", "relative"),
    ("wavelength shift", "shift_sigma_nm", "nm"),
    ("k jitter", "k_jitter_sigma", "relative"),
    ("n scale", "n_scale_sigma", "relative"),
    ("thickness", "thickness_sigma_nm", "nm"),
)


def decompose(analyze, lam_nm, k_absorber_nm, n_stack, active_layer,
              uncertainty: OpticalUncertainty, n_draws: int = 200,
              seed: int = 0, progress=None) -> list[dict]:
    """
    Repeat the propagation with one perturbation switched on at a time.

    A total on its own does not tell you what to go and measure better. This
    reports what each term contributes to fC(0) and to fC'(0) separately, so the
    question "which measurement would have to improve" has an answer.

    Two warnings, both established by measurement rather than assumed:

    The terms do NOT add up to the total from `propagate`, and must not be added
    in quadrature. They are not independent: every one of them acts through the
    same refitted thickness and the same re-run window search. Checked on real
    devices, the total came out both above and below the largest single term
    depending on the seed, so not even that ordering can be relied on.

    The ranking needs draws to mean anything. Measured on a real device across
    three seeds: at 50 draws the second, third and fourth places permuted freely;
    at 200 and at 400 the order was identical every time. Hence the default of
    200. Terms whose sigmas are within roughly 20% of each other stayed tied even
    at 400, so read a close pair as a tie rather than an order.

    No ranking is claimed here in advance. Which term leads depends on the
    magnitudes assumed, and those are the user's to supply.

    Returns one dict per non-zero term, largest fC(0) contribution first.
    """
    active = [(name, attr, unit) for name, attr, unit in TERMS
              if getattr(uncertainty, attr)]
    out = []
    for i, (name, attr, unit) in enumerate(active):
        one = OpticalUncertainty(0.0, 0.0, 0.0, 0.0, 0.0)
        setattr(one, attr, getattr(uncertainty, attr))

        def step(done, total, i=i):
            if progress is None:
                return True
            return progress(i * n_draws + done, len(active) * n_draws)

        p = propagate(analyze, lam_nm, k_absorber_nm, n_stack, active_layer,
                      one, n_draws=n_draws, seed=seed, progress=step)
        out.append({
            "term": name,
            "value": getattr(uncertainty, attr),
            "unit": unit,
            "fc0_sigma": p.fc0_sigma,
            "fc_prime_sigma": p.fc_prime_sigma,
            "fc_prime_rel_sigma": p.fc_prime_rel_sigma,
        })
        if p.stopped:      # the caller canceled; do not start the next term
            break
    out.sort(key=lambda r: (-r["fc0_sigma"]) if np.isfinite(r["fc0_sigma"]) else 0.0)
    return out

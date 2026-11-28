"""
Shared helper for picking a linear range out of a curve that is only piecewise
linear, used by the strong- and weak-absorption fits, the Tauc extraction and the
Urbach fit.

All four problems have the same shape. A physical model predicts a straight line
over some window, the data is straight only there, and picking the window by hand
or by a fixed threshold gives the wrong answer as soon as the material changes.

**The comparator is the residual standard error, not R².** R² is not comparable
across windows of different span, because SS_tot grows with the spread of x, so a
wider window scores higher at identical scatter. Maximizing it therefore means
"take the widest window allowed" without saying so, which on a curve that bends,
as the first-order Taretto expansion does, extrapolates to the wrong intercept.
`best_linear_window` documents the measured size of that error.

Windows whose residual scatter cannot be distinguished from the best one, by an F
test on the variance ratio, form the reported set. That set is where the error bar
comes from: the search cannot say which of them is right, so the spread of the
fitted slope and intercept across them is the part of the answer the data does not
determine. It is returned as `LinearWindow.spread`, and is separate from, and
usually larger than, the regression standard errors `se_slope` and `se_intercept`,
which describe only the scatter inside the one window that was picked.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np


@dataclass
class WindowSpread:
    """
    How much the answer depends on which of the near-best windows was chosen.

    Built from every window whose residual scatter is statistically
    indistinguishable from the best one, by an F test at significance `alpha`.
    Those windows fit the data equally well by the only criterion available, so
    the range below is not a statistical error: it is the part of the answer that
    the data does not determine, and it is what should be quoted alongside the
    fitted value.
    """
    n_windows: int = 0
    alpha: float = np.nan          # significance of the F test defining the set
    slope_lo: float = np.nan
    slope_hi: float = np.nan
    slope_std: float = np.nan
    intercept_lo: float = np.nan
    intercept_hi: float = np.nan
    intercept_std: float = np.nan

    @property
    def intercept_halfwidth(self) -> float:
        """Half the full range, the number to write after a plus-minus sign."""
        if not np.isfinite(self.intercept_lo) or not np.isfinite(self.intercept_hi):
            return np.nan
        return 0.5 * (self.intercept_hi - self.intercept_lo)

    @property
    def slope_halfwidth(self) -> float:
        if not np.isfinite(self.slope_lo) or not np.isfinite(self.slope_hi):
            return np.nan
        return 0.5 * (self.slope_hi - self.slope_lo)


@dataclass
class LinearWindow:
    slope: float = np.nan
    intercept: float = np.nan
    r2: float = np.nan
    start: int = -1
    stop: int = -1              # inclusive
    n_points: int = 0
    x_range: tuple | None = None
    resid_se: float = np.nan        # residual standard error, the selection criterion
    se_slope: float = np.nan        # regression standard errors, inside this window
    se_intercept: float = np.nan
    spread: WindowSpread | None = None   # across the near-best windows
    message: str = ""
    #: (start, stop) of every window the search could not tell from the best, the
    #: reported one included, so a caller can refit all of them
    tied: tuple = ()

    @property
    def x_intercept(self) -> float:
        """Where the fitted line crosses y = 0, which is what a Tauc plot wants."""
        if not np.isfinite(self.slope) or self.slope == 0:
            return np.nan
        return -self.intercept / self.slope


def _fit(x, y):
    """
    Least-squares line, its R², and its residual standard error.

    Both goodness measures are returned because they answer different questions
    and only one of them may be used to compare windows. See `best_linear_window`.
    """
    n = len(x)
    sx, sy = x.sum(), y.sum()
    sxx = (x * x).sum()
    sxy = (x * y).sum()
    denom = n * sxx - sx * sx
    if denom == 0 or n < 3:
        return np.nan, np.nan, np.nan, np.nan
    slope = (n * sxy - sx * sy) / denom
    intercept = (sy - slope * sx) / n
    pred = slope * x + intercept
    ss_res = ((y - pred) ** 2).sum()
    ss_tot = ((y - y.mean()) ** 2).sum()
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
    # residual standard error: the scatter about the line, in the units of y, and
    # independent of how wide the window is
    s = np.sqrt(ss_res / (n - 2))
    return slope, intercept, r2, s


def _indistinguishable(s_a, n_a, s_b, n_b, alpha: float = 0.05) -> bool:
    """
    Whether two windows' residual scatters are statistically distinguishable.

    An F test on the ratio of residual variances, which is the right comparison
    because it accounts for both sample sizes. It replaces the previous fixed
    tolerance on R², which had no distributional meaning and treated a five-point
    window and a fifty-point window as if their scatters were equally certain.
    """
    if not (np.isfinite(s_a) and np.isfinite(s_b)) or s_b <= 0:
        return False
    df_a, df_b = max(int(n_a) - 2, 1), max(int(n_b) - 2, 1)
    ratio = (s_a / s_b) ** 2
    return ratio <= _f_critical(float(alpha), df_a, df_b)


@lru_cache(maxsize=65536)
def _f_critical(alpha: float, df_a: int, df_b: int) -> float:
    """
    The F distribution's critical value, remembered (5.5).

    It depends on three numbers only and the window search asks for it once per
    candidate window, 546,000 times in one Monte-Carlo uncertainty run, where the
    scipy call took 47 of 176 seconds. The answer is the same call's answer, so no
    number moves; a window search over a few hundred points has a few hundred
    distinct degrees of freedom.
    """
    from scipy.stats import f as f_dist

    return float(f_dist.ppf(1.0 - alpha, df_a, df_b))


def _standard_errors(x, y, slope, intercept):
    """
    Standard errors of the ordinary least-squares slope and intercept.

    Computed only for the window that is actually reported, since the search
    itself needs only the residual scatter. The intercept error is the one that matters for
    fc(0): the strong-absorption window sits between 0.2d and 0.5d and the
    intercept is read at x = 0, so it is an extrapolation and its error grows
    with the distance from the window to the origin. That is the honest behavior
    and the reason the number is worth reporting.
    """
    n = len(x)
    if n < 3:
        return np.nan, np.nan
    pred = slope * x + intercept
    ss_res = float(((y - pred) ** 2).sum())
    x_mean = float(x.mean())
    sxx = float(((x - x_mean) ** 2).sum())
    if sxx <= 0:
        return np.nan, np.nan
    s2 = ss_res / (n - 2)
    se_slope = float(np.sqrt(s2 / sxx))
    se_intercept = float(np.sqrt(s2 * (1.0 / n + x_mean ** 2 / sxx)))
    return se_slope, se_intercept


def _all_windows(x, y, good, lo_bound, hi_bound, min_points, max_points,
                 want_sign, min_x_ratio, max_intercept, min_intercept=None):
    """
    Every admissible window's fit, computed with prefix sums instead of one
    least-squares call per window.

    Same arithmetic as `_fit`, in the algebraically equivalent form that the
    running sums give, and it returns the same tuples the loop below builds. It
    exists because widening the Tauc search from the eight points it was
    accidentally clamped to made the honest search cost 63 ms per call, and
    solve_shift_for_gap runs it 160 times on a grid: the shift dialog took 18 s
    to answer a spin box.

    Only the R2 selection uses this. The collection fits keep the explicit loop,
    so their numbers cannot move by a floating-point hair in a summation order.
    """
    xf = np.where(good, x, 0.0)
    yf = np.where(good, y, 0.0)
    zero = np.zeros(1)
    cg = np.concatenate([np.zeros(1, dtype=np.int64), np.cumsum(good.astype(np.int64))])
    cx = np.concatenate([zero, np.cumsum(xf)])
    cy = np.concatenate([zero, np.cumsum(yf)])
    cxx = np.concatenate([zero, np.cumsum(xf * xf)])
    cyy = np.concatenate([zero, np.cumsum(yf * yf)])
    cxy = np.concatenate([zero, np.cumsum(xf * yf)])

    out = []
    for i in range(lo_bound, hi_bound - min_points + 1):
        top = len(x) if max_points is None else min(len(x), i + max_points)
        if top - i < min_points:
            continue
        j = np.arange(i + min_points - 1, top)
        n = (j - i + 1).astype(float)
        Sx = cx[j + 1] - cx[i]
        Sy = cy[j + 1] - cy[i]
        Sxx = cxx[j + 1] - cxx[i]
        Syy = cyy[j + 1] - cyy[i]
        Sxy = cxy[j + 1] - cxy[i]

        keep = (cg[j + 1] - cg[i]) == (j - i + 1)
        denom = n * Sxx - Sx * Sx
        with np.errstate(divide="ignore", invalid="ignore"):
            slope = (n * Sxy - Sx * Sy) / denom
            intercept = (Sy - slope * Sx) / n
            ss_res = np.maximum(Syy - intercept * Sy - slope * Sxy, 0.0)
            ss_tot = np.maximum(Syy - Sy * Sy / n, 0.0)
            r2 = np.where(ss_tot > 0, 1.0 - ss_res / ss_tot, 0.0)
            resid_se = np.sqrt(ss_res / (n - 2.0))

        keep &= (denom > 0) & np.isfinite(resid_se) & np.isfinite(slope)
        if want_sign is not None:
            keep &= np.sign(slope) == np.sign(want_sign)
        if min_x_ratio is not None and x[i] > 0:
            keep &= (x[j] / x[i]) >= min_x_ratio
        if max_intercept is not None:
            keep &= intercept <= max_intercept
        if min_intercept is not None:
            keep &= intercept >= min_intercept
        for idx in np.nonzero(keep)[0]:
            jj = int(j[idx])
            out.append((float(resid_se[idx]), jj - i + 1, i, jj,
                        float(slope[idx]), float(intercept[idx]), float(r2[idx])))
    return out


def best_linear_window(x, y, min_points: int = 5, max_points: int | None = None,
                       require_positive_slope: bool = True,
                       slope_sign: int | None = None,
                       min_x_ratio: float | None = None,
                       prefer_x: float | None = None,
                       max_intercept: float | None = None,
                       min_intercept: float | None = None,
                       alpha: float = 0.05,
                       r2_tolerance: float | None = None,
                       spread_band: float | None = None,
                       search: slice | None = None,
                       select: str = "rse") -> LinearWindow:
    """
    Best straight-line window of `y` against `x`, both sorted ascending in x.

    **The window is chosen by residual standard error, not by R².** This is the
    correction of a real statistical error. R² is 1 − SS_res/SS_tot, and SS_tot
    grows with the spread of x, so at identical residual scatter a wider window
    scores a higher R². It is therefore not comparable across windows of
    different span, and maximizing it silently means "prefer the widest window
    allowed".

    Measured on a straight line with fixed noise, R² rises from 0.74 to 0.93 as
    the span goes from 20 to 190 nm, and picking the maximum selected the widest
    window 517 times out of 600. On truly linear data that happens to be
    harmless, since the widest window also has the smallest intercept error. It
    is not harmless here. The Taretto expansion is first order, so the real
    IQE(α⁻¹) curve bends, and a straight line fitted across a wide curved window
    extrapolates to the wrong intercept. On a simulation with realistic
    curvature, maximizing R² biased fC(0) by +0.052 while minimizing the residual
    standard error biased it by +0.027, cutting the RMSE from 0.052 to 0.033.

    The residual standard error s = sqrt(SS_res/(n−2)) is in the units of y and
    does not depend on the span, so it compares windows fairly.

    Note that AIC and BIC are *not* the right substitutes here despite being the
    usual answer for model selection: they compare models fitted to the same
    data, whereas different windows are different subsets, so their likelihoods
    are not on a common scale.

    min_points        shortest window considered
    max_points        longest window considered, None for no limit
    require_positive_slope
                      legacy spelling of slope_sign=+1, kept so existing callers
                      read unchanged
    slope_sign        +1 to require a rising line, -1 a falling one, None to
                      accept either. The strong-absorption fit needs -1: its
                      line is IQE = fc(0) + fc'(0)/alpha with fc'(0) < 0
    max_intercept, min_intercept
                      reject windows whose extrapolated intercept falls outside
                      these bounds. Both exist for the same reason: the quantity
                      being extrapolated to is a collection efficiency, so a
                      window implying fC(0) above 1 or below 0 describes nothing
                      physical, however well it fits. The caller decides what to
                      do when every window is rejected; the strong-absorption fit
                      re-runs without the bounds and says the answer is unphysical
                      rather than silently reporting it.
    alpha             significance for the F test that decides which windows are
                      statistically indistinguishable from the best, and so which
                      ones the reported systematic uncertainty spans
    r2_tolerance      only read when select="r2_longest", where it is how far
                      below the best R² a window may score and still be
                      considered. Ignored by the default selection, which does
                      not use R² at all.
    search            restrict where the window may *start*, e.g. to the region
                      just above an absorption onset. The window may extend past
                      the end of the slice; its length is bounded by max_points.
                      Until 4.39 the slice end truncated the window as well,
                      which silently capped every Tauc fit at the width of the
                      onset band, 0.01 eV on the bundled grid.
    select            "rse", the default described above, or "r2_longest":
                      take the longest window whose R² is within r2_tolerance of
                      the best R² found. The scale-free criterion is the right
                      one when y spans orders of magnitude, which is the case for
                      a Tauc plot: (alpha*E)^2 crosses four or five decades over
                      an absorption edge, so the residual standard error, being
                      in the units of y, always prefers a flat piece of sub-gap
                      tail over the edge itself. R² alone is not enough either,
                      because on a smooth, densely sampled curve any window of
                      min_points scores 1.0000, so the longest window inside the
                      tolerance is what makes it determinate.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    good = np.isfinite(x) & np.isfinite(y)
    if good.sum() < min_points:
        return LinearWindow(message=f"only {int(good.sum())} finite points, need {min_points}")

    lo_bound, hi_bound = 0, len(x)
    if search is not None:
        lo_bound, hi_bound, _ = search.indices(len(x))

    want_sign = slope_sign if slope_sign is not None else (1 if require_positive_slope else None)

    best_s = np.inf
    best_n = 0
    candidates = []

    # The R2 selection gets every window's fit from running sums instead of one
    # least-squares call each, which is the same arithmetic and about sixty times
    # faster; the default keeps the explicit loop so its numbers cannot move.
    if select == "r2_longest":
        candidates = _all_windows(x, y, good, lo_bound, hi_bound, min_points,
                                  max_points, want_sign, min_x_ratio,
                                  max_intercept, min_intercept)
        for c in candidates:
            if c[0] < best_s:
                best_s, best_n = c[0], c[1]
        starts = ()
    else:
        starts = range(lo_bound, hi_bound - min_points + 1)

    for i in starts:
        # bounded by the data and by max_points, not by hi_bound: the slice
        # says where a window may begin, not where it must end
        top = len(x) if max_points is None else min(len(x), i + max_points)
        for j in range(i + min_points - 1, top):
            sel = good[i:j + 1]
            if not sel.all():
                continue
            xs, ys = x[i:j + 1], y[i:j + 1]
            slope, intercept, r2, s = _fit(xs, ys)
            if not np.isfinite(s):
                continue
            if want_sign is not None and np.sign(slope) != np.sign(want_sign):
                continue
            if min_x_ratio is not None and xs[0] > 0 and xs[-1] / xs[0] < min_x_ratio:
                continue
            if max_intercept is not None and intercept > max_intercept:
                continue
            if min_intercept is not None and intercept < min_intercept:
                continue
            npts = j - i + 1
            candidates.append((s, npts, i, j, slope, intercept, r2))
            if s < best_s:
                best_s, best_n = s, npts

    if not candidates:
        return LinearWindow(
            message="no window met the slope-sign and span requirements")

    # Windows whose residual scatter is not distinguishable from the best, by an
    # F test on the variance ratio. This set is both what the secondary criterion
    # chooses within and what the reported systematic uncertainty spans, so the
    # error bar covers exactly the windows the search could not tell apart.
    if select == "r2_longest":
        tol = 1e-3 if r2_tolerance is None else float(r2_tolerance)
        best_r2 = max(c[6] for c in candidates)
        near = [c for c in candidates if c[6] >= best_r2 - tol]
    else:
        near = [c for c in candidates
                if _indistinguishable(c[0], c[1], best_s, best_n, alpha)]
    if not near:
        near = [min(candidates, key=lambda c: c[0])]

    if prefer_x is not None:
        near.sort(key=lambda c: (-abs(0.5 * (x[c[2]] + x[c[3]]) - prefer_x), c[1]))
    else:
        near.sort(key=lambda c: (c[1], -c[0]))
    s, npts, i, j, slope, intercept, r2 = near[-1]

    xs, ys = x[i:j + 1], y[i:j + 1]
    se_slope, se_intercept = _standard_errors(xs, ys, slope, intercept)

    return LinearWindow(slope=float(slope), intercept=float(intercept), r2=float(r2),
                        start=int(i), stop=int(j), n_points=int(npts),
                        resid_se=float(s),
                        x_range=(float(x[i]), float(x[j])),
                        se_slope=se_slope, se_intercept=se_intercept,
                        spread=_spread(near, alpha),
                        tied=tuple((int(c[2]), int(c[3])) for c in near))


def _spread(candidates, alpha: float) -> WindowSpread:
    """Range of slope and intercept over the indistinguishable window set."""
    if not candidates:
        return WindowSpread(alpha=float(alpha))
    slopes = np.array([c[4] for c in candidates], dtype=float)
    intercepts = np.array([c[5] for c in candidates], dtype=float)
    return WindowSpread(
        n_windows=len(candidates),
        alpha=float(alpha),
        slope_lo=float(slopes.min()), slope_hi=float(slopes.max()),
        slope_std=float(slopes.std(ddof=0)),
        intercept_lo=float(intercepts.min()), intercept_hi=float(intercepts.max()),
        intercept_std=float(intercepts.std(ddof=0)),
    )

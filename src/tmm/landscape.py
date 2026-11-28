"""
Cost-landscape scanning: look at the surface a fit is minimizing instead of
trusting the point it lands on.

Every fitting problem in this tool has turned out to be under-determined in some
region of its parameter space. Roughness trades against layer thickness against
specular reflectance alone. The ambipolar collection model's two dimensionless
groups trade against each other, and an optimizer handed both will happily pin one
at a bound and report the other with an uncertainty larger than its value. A single
optimum plus a standard error says none of that; a picture of the cost surface says
all of it at a glance.

This module is deliberately generic. It knows nothing about optics or transport:
it takes a callable that maps a parameter dict to a scalar cost, a description of
which parameters to walk, and an optional second callable reporting whatever
derived quantities are worth watching alongside the cost (a fitted thickness, Tf,
fc(0)). One or two axes are supported, which covers "is this parameter
determined?" and "do these two trade against each other?".

The useful output is not the minimum. It is `degenerate_region`: the set of
parameter values whose cost is within a tolerance of the best. A wide region is
the honest answer to "what is this parameter", and the spread of the reported
quantities across it is the systematic uncertainty to quote.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Axis:
    """One parameter to walk, and the values to walk it over."""
    key: str
    values: np.ndarray
    label: str = ""
    log: bool = False

    def __post_init__(self):
        self.values = np.asarray(self.values, dtype=float)
        if not self.label:
            self.label = self.key

    @staticmethod
    def linear(key: str, lo: float, hi: float, n: int, label: str = "") -> "Axis":
        return Axis(key, np.linspace(lo, hi, int(n)), label)

    @staticmethod
    def logarithmic(key: str, lo: float, hi: float, n: int, label: str = "") -> "Axis":
        lo = max(lo, 1e-30)
        return Axis(key, np.logspace(np.log10(lo), np.log10(hi), int(n)), label, log=True)


@dataclass
class LandscapeResult:
    axes: list
    cost: np.ndarray                      # (n0,) or (n0, n1)
    extras: dict = field(default_factory=dict)   # name -> array shaped like cost
    base_params: dict = field(default_factory=dict)
    failures: int = 0

    @property
    def ndim(self) -> int:
        return len(self.axes)

    def best_index(self):
        finite = np.isfinite(self.cost)
        if not finite.any():
            return None
        flat = np.where(finite, self.cost, np.inf)
        return np.unravel_index(int(np.argmin(flat)), self.cost.shape)

    def best(self) -> dict:
        """Parameter values, cost and extras at the minimum of the scan."""
        idx = self.best_index()
        if idx is None:
            return {}
        out = dict(self.base_params)
        for ax, i in zip(self.axes, idx):
            out[ax.key] = float(ax.values[i])
        out["cost"] = float(self.cost[idx])
        for name, arr in self.extras.items():
            out[name] = float(arr[idx])
        return out

    def degenerate_region(self, tolerance: float = 0.05):
        """
        Where the cost is within `tolerance` (relative) of the best.

        Returns a dict with the boolean mask, the per-axis span of parameter
        values inside it, and the span of every reported extra. That last part is
        the point: it converts "the fit is degenerate" into a number you can quote
        as a systematic uncertainty.
        """
        idx = self.best_index()
        if idx is None:
            return None
        best_cost = float(self.cost[idx])
        # relative for a positive cost, absolute fallback if it is ~0
        threshold = best_cost * (1 + tolerance) if best_cost > 0 else tolerance
        mask = np.isfinite(self.cost) & (self.cost <= threshold)
        if not mask.any():
            return None

        spans = {}
        where = np.where(mask)
        for dim, ax in enumerate(self.axes):
            vals = ax.values[where[dim]]
            spans[ax.key] = (float(vals.min()), float(vals.max()))

        extra_spans = {}
        for name, arr in self.extras.items():
            inside = arr[mask]
            inside = inside[np.isfinite(inside)]
            if inside.size:
                extra_spans[name] = (float(inside.min()), float(inside.max()))

        return {
            "mask": mask,
            "threshold": threshold,
            "best_cost": best_cost,
            "spans": spans,
            "extra_spans": extra_spans,
            "n_points": int(mask.sum()),
            "n_total": int(mask.size),
        }

    def is_determined(self, key: str, tolerance: float = 0.05,
                      fraction: float = 0.5) -> bool:
        """
        Whether the scan actually pins `key` down.

        False when the indistinguishable region covers more than `fraction` of the
        axis: at that point the scan range itself is what is setting the answer,
        not the data.
        """
        region = self.degenerate_region(tolerance)
        if region is None or key not in region["spans"]:
            return False
        ax = next(a for a in self.axes if a.key == key)
        lo, hi = region["spans"][key]
        full = float(ax.values.max() - ax.values.min())
        return full > 0 and (hi - lo) <= fraction * full


def scan_landscape(objective, axes: list, base_params: dict | None = None,
                   extras_fn=None, progress_callback=None) -> LandscapeResult:
    """
    Evaluate `objective` over a grid of one or two parameters.

    objective(params: dict) -> float
        the quantity being minimized; return NaN or raise to mark a point as failed
    axes
        one or two Axis entries; their keys are overwritten in the params dict
    extras_fn(params: dict) -> dict[str, float]
        optional, evaluated at every grid point, for quantities worth watching
        alongside the cost. Keys must be stable across the grid.
    """
    if not 1 <= len(axes) <= 2:
        raise ValueError(f"scan_landscape supports 1 or 2 axes, got {len(axes)}")

    base_params = dict(base_params or {})
    shape = tuple(len(ax.values) for ax in axes)
    cost = np.full(shape, np.nan)
    extras: dict = {}
    failures = 0

    total = int(np.prod(shape))
    done = 0

    it = np.ndindex(*shape)
    for idx in it:
        params = dict(base_params)
        for ax, i in zip(axes, idx):
            params[ax.key] = float(ax.values[i])
        try:
            value = float(objective(params))
        except Exception:
            value = np.nan
        if not np.isfinite(value):
            failures += 1
        cost[idx] = value

        if extras_fn is not None:
            try:
                got = extras_fn(params) or {}
            except Exception:
                got = {}
            for name, val in got.items():
                if name not in extras:
                    extras[name] = np.full(shape, np.nan)
                extras[name][idx] = float(val)

        done += 1
        if progress_callback is not None:
            progress_callback(done, total)

    return LandscapeResult(axes=list(axes), cost=cost, extras=extras,
                           base_params=base_params, failures=failures)


def _fmt_axis(axis, value) -> str:
    """One axis value, in nanometers without decimals.

    A thickness was printed as 232.708 nm. No film is made to a thousandth of a
    nanometer and no axis here can be read at that precision, so the digits were
    noise in a line meant to be read at a glance. The house rule is whole
    nanometers wherever nanometers are shown; an axis in anything else keeps
    four significant figures.
    """
    try:
        v = float(value)
    except (TypeError, ValueError):
        return str(value)
    label = str(getattr(axis, "label", ""))
    return f"{v:.0f}" if label.rstrip().endswith("(nm)") else f"{v:.4g}"


def summarize(result: LandscapeResult, tolerance: float = 0.05) -> list:
    """Human-readable lines describing what the scan established, and what it did not."""
    lines = []
    best = result.best()
    if not best:
        return ["The scan produced no finite cost anywhere."]

    axis_txt = ", ".join(f"{ax.label} = {_fmt_axis(ax, best[ax.key])}"
                         for ax in result.axes)
    lines.append(f"Lowest cost {best['cost']:.4g} at {axis_txt}.")

    region = result.degenerate_region(tolerance)
    if region is None:
        return lines

    pct = 100.0 * region["n_points"] / region["n_total"]
    lines.append(f"Within {tolerance*100:.0f}% of that cost: {region['n_points']} of "
                 f"{region['n_total']} grid points ({pct:.0f}%).")

    for ax in result.axes:
        lo, hi = region["spans"][ax.key]
        determined = result.is_determined(ax.key, tolerance)
        lines.append(f"   {ax.label}: {_fmt_axis(ax, lo)} to {_fmt_axis(ax, hi)}"
                     + ("" if determined else "   <- not determined by this data"))

    for name, (lo, hi) in region["extra_spans"].items():
        lines.append(f"   {name} ranges over {lo:.4g} to {hi:.4g} across that region")

    if any(not result.is_determined(ax.key, tolerance) for ax in result.axes):
        lines.append("Quote the spread above as a systematic uncertainty rather than "
                     "the single best-fit value.")
    return lines

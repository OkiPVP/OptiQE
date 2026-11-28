"""
Average the optical solve over a distribution of one layer's thickness.

A real film is not one thickness across the illuminated spot. Where it varies,
the interference fringes a single-thickness transfer matrix predicts are washed
out, and a model that keeps them sharp cannot reproduce a measured reflectance
whatever single thickness is fitted for it. That is a different statement from
the scalar rough-interface correction in `physics.apply_roughness`: that one
takes light out of the specular direction at a boundary, this one keeps every
ray specular and varies the optical path it travels. Both can be on at once,
because a film can be both uneven and rough, and the result records which
contributed what.

Three things decide whether this is right, and all three are easy to get wrong.

**Intensities are averaged, never amplitudes.** Every sample is solved in full
and R, T, the per-layer absorptance and the generation profile are averaged
afterwards. Averaging amplitude coefficients, or the characteristic matrices, is
coherent averaging: it describes one film somehow in a superposition of
thicknesses, and it preserves the very fringes the averaging exists to remove.

**The generation profile of the varying layer is averaged on normalized depth.**
Each sample's profile lives on its own interval, so the profiles cannot be added
point by point in absolute depth: that truncates every sample longer than the
shortest and breaks the identity that the profile integrates to the absorptance.
The averaging happens on xi = x/d and the result is reported on x = xi * d_mean.

**And it is g = G * d that is averaged there, not G.** With that factor each
sample's integral over xi equals its own absorptance, so the weighted mean
integrates to the mean absorptance and dividing by d_mean on the way back to x
preserves it exactly. Averaging G itself on xi gives d_mean * <A/d> instead,
which is low by about 1% at a 10% spread, the same size as the effects this tool
is used to argue about. `tests/validate_thickness_average.py` asserts the exact
form reproduces <A_active> to machine precision and that the naive one does not.

Layers that are not varying are averaged in their own local coordinates. Their
grids do not change between samples even though their fields do, so a direct
weighted mean is correct for them and no rescaling applies.

Cost: N samples cost N solves. On the bundled eight-layer stack that is 0.58 s
at N = 15 with the profile on and 0.03 s without, which is comfortable behind a
Compute button. Only the varying layer's propagation matrix changes between
samples, so the partial products above and below it could be computed once per
wavelength and reused, taking N = 15 from fifteen times the cost to roughly 1.2
times. That is worth doing when a fit or a landscape with averaging switched on
becomes annoying; it is not worth doing before, and `paper/
thickness_averaging_design.md` records the reasoning.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .stack import TMMResult, run_tmm

#: Below this the spread is not a distribution, it is a rounding error, and the
#: single-thickness solve is returned unchanged rather than sampled fifteen times
#: to reproduce itself.
MIN_SIGMA_NM = 1e-6

#: A sampled thickness is never allowed to reach zero, whatever the spread: a
#: layer of no thickness is a different stack, not a thin one.
MIN_THICKNESS_NM = 1e-3


@dataclass
class ThicknessSpread:
    """
    One layer's thickness distribution: Gaussian, truncated, sampled.

    layer       index into the stack's thickness array
    sigma_nm    standard deviation of the thickness, in nm
    n_samples   how many quadrature points. Fifteen is the default because it
                integrates this weight function far past the precision of any
                measurement it will be compared against; raise it only if a
                fringe survives that should not.
    truncate    where the tails are cut, in standard deviations. Three keeps
                99.7% of the weight and keeps the sampled thickness positive
                for any spread narrower than a third of the layer.
    """
    layer: int
    sigma_nm: float
    n_samples: int = 15
    truncate: float = 3.0

    @property
    def active(self) -> bool:
        return self.sigma_nm > MIN_SIGMA_NM and self.n_samples > 1


def nodes_and_weights(spread: ThicknessSpread) -> tuple[np.ndarray, np.ndarray]:
    """
    Thickness offsets in nm and their weights, summing to one.

    Gauss-Legendre nodes on [-truncate, +truncate] standard deviations, weighted
    by the Gaussian and renormalised.

    Not Gauss-Hermite. Hermite quadrature is the natural rule for a Gaussian
    weight over the whole line, but its nodes run out to six standard deviations
    at fifteen points, which for any realistic spread puts samples at
    thicknesses the film cannot have. Dropping the outer nodes and renormalising
    looks like a fix and is not: the weights of a Gauss rule are only correct
    for its whole node set, and a truncated Hermite rule of fifteen points keeps
    seven of them and recovers a standard deviation 1.7% below the one asked
    for.

    Gauss-Legendre on the truncated interval, against the Gaussian as an
    explicit weight, is exact for the truncated distribution and uses every
    node. Fifteen points reproduce its mean and variance to better than one part
    in a million, which is checked in the test suite.
    """
    x, w = np.polynomial.legendre.leggauss(int(spread.n_samples))
    x = x * spread.truncate
    w = w * np.exp(-0.5 * x ** 2)
    return x * spread.sigma_nm, w / w.sum()


@dataclass
class AveragedResult:
    """A TMMResult averaged over the spread, plus what the averaging did."""
    result: TMMResult
    spread: ThicknessSpread
    thicknesses_nm: np.ndarray = field(default_factory=lambda: np.array([]))
    weights: np.ndarray = field(default_factory=lambda: np.array([]))
    clipped: int = 0

    @property
    def mean_thickness_nm(self) -> float:
        return float(np.sum(self.weights * self.thicknesses_nm))

    def note(self) -> str:
        """One sentence for the status line and the export header."""
        lo, hi = self.thicknesses_nm.min(), self.thicknesses_nm.max()
        text = (f"Layer {self.spread.layer} averaged over a Gaussian thickness "
                f"spread of sigma {self.spread.sigma_nm:.2f} nm, "
                f"{len(self.weights)} samples over {lo:.1f}-{hi:.1f} nm, "
                f"intensities averaged and the generation profile averaged on "
                f"normalized depth.")
        if self.clipped:
            text += (f" {self.clipped} sample(s) were clipped to "
                     f"{MIN_THICKNESS_NM} nm, so the spread is wider than the "
                     f"layer and the distribution is no longer Gaussian.")
        return text


def _layer_bounds(thicknesses, step_nm) -> list[tuple[int, int]]:
    """
    Where each coherent layer's samples sit in the concatenated profile.

    Mirrors `physics.field_and_absorption_profile` exactly: layers 1..L-2, each
    contributing max(min(round(d/step), MAX_PROFILE_POINTS), 1) points. Kept as
    its own function because two modules now depend on that segmentation
    matching, and a difference of one point between them would misalign every
    layer after the first. The cap came in 5.4.7 with incoherent layers inside
    the stack, the first layers thick enough to reach it.
    """
    from .physics import MAX_PROFILE_POINTS
    out, start = [], 0
    for mat in range(1, len(thicknesses) - 1):
        npts = max(min(int(round(thicknesses[mat] / step_nm)), MAX_PROFILE_POINTS), 1)
        out.append((start, start + npts))
        start += npts
    return out


def run_tmm_thickness_averaged(
    n: np.ndarray,
    thicknesses: np.ndarray,
    lam: np.ndarray,
    spread: ThicknessSpread | None = None,
    *,
    compute_profile: bool = True,
    step_nm: float = 1.0,
    **kwargs,
) -> AveragedResult:
    """
    `run_tmm`, averaged over `spread`. Every other argument is passed straight
    through, so the averaged solve and the single one differ in nothing else.

    With no spread, or one too narrow to matter, the single-thickness result is
    returned unchanged rather than sampled to reproduce itself.
    """
    thicknesses = np.asarray(thicknesses, dtype=float)

    if spread is None or not spread.active:
        single = run_tmm(n, thicknesses, lam, compute_profile=compute_profile,
                         step_nm=step_nm, **kwargs)
        empty = ThicknessSpread(layer=-1, sigma_nm=0.0)
        return AveragedResult(result=single, spread=spread or empty,
                              thicknesses_nm=np.array([thicknesses[spread.layer]])
                              if spread else np.array([]),
                              weights=np.array([1.0]))

    if not 0 <= spread.layer < len(thicknesses):
        raise ValueError(f"layer {spread.layer} is not in a stack of "
                         f"{len(thicknesses)} layers")

    offsets, weights = nodes_and_weights(spread)
    base = thicknesses[spread.layer]
    sampled = base + offsets
    clipped = int((sampled < MIN_THICKNESS_NM).sum())
    sampled = np.maximum(sampled, MIN_THICKNESS_NM)

    mean_d = float(np.sum(weights * sampled))
    varying = spread.layer

    acc = None
    xi_grid = None
    seg_acc: list | None = None

    for th_i, w_i in zip(sampled, weights):
        ths = thicknesses.copy()
        ths[varying] = th_i
        res = run_tmm(n, ths, lam, compute_profile=compute_profile,
                      step_nm=step_nm, **kwargs)

        if acc is None:
            acc = {
                "R": w_i * res.R, "T": w_i * res.T,
                "A_total": w_i * res.A_total,
                "layer_absorbance": w_i * np.asarray(res.layer_absorbance, float),
                "echeck": w_i * res.echeck,
            }
        else:
            acc["R"] += w_i * res.R
            acc["T"] += w_i * res.T
            acc["A_total"] += w_i * res.A_total
            acc["layer_absorbance"] += w_i * np.asarray(res.layer_absorbance, float)
            acc["echeck"] += w_i * res.echeck

        if not compute_profile or res.profile is None:
            continue

        G = res.profile["G"]
        bounds = _layer_bounds(ths, step_nm)
        if seg_acc is None:
            # the reporting grid is built from the MEAN thicknesses, so every
            # layer's segment length is fixed once and every sample is mapped
            # onto it rather than the grid moving with the sample
            mean_ths = thicknesses.copy()
            mean_ths[varying] = mean_d
            mean_bounds = _layer_bounds(mean_ths, step_nm)
            seg_acc = [np.zeros((G.shape[0], hi - lo)) for lo, hi in mean_bounds]
            xi_grid = {}
            for idx, (lo, hi) in enumerate(mean_bounds):
                npts = hi - lo
                xi_grid[idx] = (np.arange(npts) + 0.5) / npts

        for idx, (lo, hi) in enumerate(bounds):
            mat = idx + 1                     # bounds cover layers 1..L-2
            seg = G[:, lo:hi]
            if mat != varying:
                # same grid for every sample, so a direct weighted mean is the
                # whole of it
                seg_acc[idx] += w_i * seg
                continue
            # g(xi) = G(xi*d) * d, resampled onto the fixed xi grid. The factor
            # of d is what makes the mean integrate to the mean absorptance.
            npts_i = hi - lo
            xi_i = (np.arange(npts_i) + 0.5) / npts_i
            target = xi_grid[idx]
            resampled = np.empty((seg.shape[0], target.size))
            for row in range(seg.shape[0]):
                resampled[row] = np.interp(target, xi_i, seg[row])
            seg_acc[idx] += w_i * resampled * th_i

    profile = None
    if seg_acc is not None:
        mean_ths = thicknesses.copy()
        mean_ths[varying] = mean_d
        # the varying layer's accumulator holds g; divide by the mean thickness
        # to return it to a generation rate per unit length on the reported grid
        seg_acc[varying - 1] /= mean_d
        x_chunks, cum = [], 0.0
        for idx, seg in enumerate(seg_acc):
            mat = idx + 1
            d = mean_ths[mat]
            npts = seg.shape[1]
            x_chunks.append(cum + (np.arange(npts) + 0.5) * (d / npts))
            cum += d
        profile = {"x": np.concatenate(x_chunks),
                   "G": np.concatenate(seg_acc, axis=1)}

    averaged = TMMResult(
        lam=lam, R=acc["R"], T=acc["T"], A_total=acc["A_total"],
        layer_absorbance=acc["layer_absorbance"], echeck=acc["echeck"],
        profile=profile, scatter=None,
    )
    return AveragedResult(result=averaged, spread=spread,
                          thicknesses_nm=sampled, weights=weights,
                          clipped=clipped)

"""
Validation for averaging the optical solve over a distribution of one layer's
thickness.

Three claims are checked, one per constraint the feature was specified against.

  Intensities are averaged, not amplitudes. Checked by consequence rather than
  by inspection: a coherent average preserves the fringes, an incoherent one
  removes them, so the test measures how much fringe survives.

  The generation profile of the varying layer integrates to that layer's
  averaged absorptance. This is the one that decides whether the g = G*d factor
  is there, so the naive form is computed alongside and asserted to be worse.

  The quadrature reproduces the truncated Gaussian it claims to sample.

Run: python tests/validate_thickness_average.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from tmm.materials import MaterialDatabase
from tmm.stack import run_tmm
from tmm.thickness_average import (
    ThicknessSpread, _layer_bounds, nodes_and_weights,
    run_tmm_thickness_averaged)

PASS = FAIL = 0
_failures: list[str] = []


def check(name, ok, detail=""):
    global PASS, FAIL
    if ok:
        PASS += 1
        print(f"  PASS  {name:58s} {detail}")
    else:
        FAIL += 1
        _failures.append(name)
        print(f"  FAIL  {name:58s} {detail}")


LAYERS = ["Glass [soda-lime, 10 ppm Fe] (Vogt 2016)", "ITO (Minenkov 2024)", "Meo2PACZ",
          "FAPbI₃ [1.50] (Ndione 2016)", "PCBM (Gevaerts 2011)", "BCP (Liu 2005)",
          "Ag (Ciesielski 2017)", "Air"]
THICK = np.array([0., 130., 3., 600., 20., 5., 80., 0.])
ACTIVE = 3
KW = dict(n0=1.0, is_front_glass=True, d_front_nm=1.1e6)


def quadrature():
    print("\n=== 1. The quadrature samples the distribution it claims ===\n")
    from math import erf, exp, pi, sqrt
    a = 3.0
    phi = exp(-0.5 * a * a) / sqrt(2 * pi)
    Z = erf(a / sqrt(2))
    sigma_true = sqrt(1 - 2 * a * phi / Z)          # of a Gaussian cut at +-3 sd

    for n_s in (15, 31):
        sp = ThicknessSpread(layer=ACTIVE, sigma_nm=30.0, n_samples=n_s)
        off, w = nodes_and_weights(sp)
        check(f"N={n_s}: every node is used, none dropped",
              len(off) == n_s, f"{len(off)} nodes")
        check(f"N={n_s}: the weights are a distribution",
              abs(w.sum() - 1.0) < 1e-12, f"sum {w.sum():.12f}")
        check(f"N={n_s}: the mean offset is zero",
              abs(np.sum(w * off)) < 1e-9, f"{np.sum(w * off):+.2e} nm")
        got = np.sqrt(np.sum(w * off ** 2)) / 30.0
        check(f"N={n_s}: it reproduces the truncated Gaussian's own sigma",
              abs(got - sigma_true) < 1e-6,
              f"{got:.8f} against {sigma_true:.8f}")

    sp = ThicknessSpread(layer=ACTIVE, sigma_nm=0.0)
    check("a zero spread is not a distribution and is switched off",
          not sp.active)


def build():
    db = MaterialDatabase(str(ROOT / "data" / "nk_optical_constants.xlsx"))
    lam = np.arange(325.0, 850.0 + 1e-9, 1.0)
    return db.stack_nk(LAYERS, lam), lam


def identity(n, lam):
    print("\n=== 2. The averaged profile integrates to the averaged absorptance ===\n")
    sp = ThicknessSpread(layer=ACTIVE, sigma_nm=60.0, n_samples=15)   # 10% spread
    av = run_tmm_thickness_averaged(n, THICK, lam, sp, compute_profile=True,
                                    step_nm=1.0, **KW)
    r = av.result
    mean_th = THICK.copy()
    mean_th[ACTIVE] = av.mean_thickness_nm
    lo, hi = _layer_bounds(mean_th, 1.0)[ACTIVE - 1]
    seg = r.profile["G"][:, lo:hi]
    dx = av.mean_thickness_nm / (hi - lo)
    # midpoint rule, the same one the solver uses to form the layer absorptance
    exact = np.abs(seg.sum(axis=1) * dx - r.layer_absorbance[ACTIVE]).max()
    check("the exact form reproduces the averaged absorptance",
          exact < 1e-3, f"worst absolute error {exact:.2e}")

    # The naive form: average G on xi without the factor of d. Rebuilt here from
    # the same samples so the only difference is the factor under test.
    offsets, weights = nodes_and_weights(sp)
    target = (np.arange(hi - lo) + 0.5) / (hi - lo)
    naive = np.zeros_like(seg)
    for off, w in zip(offsets, weights):
        ths = THICK.copy()
        ths[ACTIVE] = THICK[ACTIVE] + off
        res = run_tmm(n, ths, lam, compute_profile=True, step_nm=1.0, **KW)
        a, b = _layer_bounds(ths, 1.0)[ACTIVE - 1]
        s = res.profile["G"][:, a:b]
        xi = (np.arange(b - a) + 0.5) / (b - a)
        for row in range(s.shape[0]):
            naive[row] += w * np.interp(target, xi, s[row])
    naive_err = np.abs(naive.sum(axis=1) * dx - r.layer_absorbance[ACTIVE]).max()
    check("and the form without the factor of d does not",
          naive_err > 20 * max(exact, 1e-12),
          f"worst error {naive_err:.2e}, {naive_err / max(exact, 1e-12):.0f}x worse")

    # what the factor is worth, as a fraction of the absorptance
    A = r.layer_absorbance[ACTIVE]
    rel = np.abs(naive.sum(axis=1) * dx - A) / np.maximum(A, 1e-9)
    check("the difference is the size the design note predicted",
          0.002 < np.median(rel) < 0.05,
          f"median {np.median(rel) * 100:.2f}% of the absorptance at a 10% spread")


def incoherent(n, lam):
    print("\n=== 3. Intensities are averaged, not amplitudes ===\n")
    sp = ThicknessSpread(layer=ACTIVE, sigma_nm=40.0, n_samples=15)
    av = run_tmm_thickness_averaged(n, THICK, lam, sp, compute_profile=True,
                                    step_nm=1.0, **KW)

    # The claim, stated as arithmetic rather than as a heuristic. "Average
    # intensities" means exactly this: the averaged reflectance is the weighted
    # mean of the samples' reflectances. Averaging amplitudes, or the transfer
    # matrices, would not reproduce it, and no fringe-shape metric is needed to
    # tell the two apart.
    offsets, weights = nodes_and_weights(sp)
    ref = {"R": 0.0, "T": 0.0, "A": 0.0}
    for off, w in zip(offsets, weights):
        ths = THICK.copy()
        ths[ACTIVE] = THICK[ACTIVE] + off
        res = run_tmm(n, ths, lam, compute_profile=True, step_nm=1.0, **KW)
        ref["R"] = ref["R"] + w * res.R
        ref["T"] = ref["T"] + w * res.T
        ref["A"] = ref["A"] + w * np.asarray(res.layer_absorbance, float)
    check("R is the weighted mean of the samples' R, to machine precision",
          np.abs(av.result.R - ref["R"]).max() < 1e-14,
          f"worst {np.abs(av.result.R - ref['R']).max():.2e}")
    check("and T is",
          np.abs(av.result.T - ref["T"]).max() < 1e-14,
          f"worst {np.abs(av.result.T - ref['T']).max():.2e}")
    check("and every layer's absorptance is",
          np.abs(av.result.layer_absorbance - ref["A"]).max() < 1e-14,
          f"worst {np.abs(av.result.layer_absorbance - ref['A']).max():.2e}")

    check("the averaged reflectance is still a reflectance",
          bool((av.result.R >= 0).all() and (av.result.R <= 1).all()))
    check("energy is still conserved after averaging",
          np.abs(av.result.echeck - 1).max() < 2e-4,
          f"worst |R+T+A-1| {np.abs(av.result.echeck - 1).max() * 100:.4f}%")

    means = [run_tmm(n, np.where(np.arange(len(THICK)) == ACTIVE,
                                 THICK[ACTIVE] + o, THICK),
                     lam, compute_profile=False, **KW).R.mean()
             for o in offsets]
    check("the mean reflectance lies between its samples' means",
          min(means) - 1e-12 <= av.result.R.mean() <= max(means) + 1e-12,
          f"{min(means):.5f} <= {av.result.R.mean():.5f} <= {max(means):.5f}")


def fringes():
    print("\n=== 3b. And that is what removes the fringes ===\n")
    #
    # Demonstrated on a stack that has fringes to remove. The device stack above
    # does not, inside 325 to 850 nm: its absorber only becomes transparent at
    # the very end of the range, so its reflectance there is a monotonic climb
    # onto the silver mirror rather than an interference pattern, and a metric
    # looking for ripple in it finds the electrode's instead.
    #
    # A thick transparent film on glass, exiting into air, is the clean case.
    # Not a film on a mirror: silver pins the reflectance near 0.95 and leaves
    # almost nothing for the interference to modulate. With air behind it the
    # index contrast at both faces is large and the fringes are the whole
    # signal. At 2000 nm and n about 2.2 the period is roughly 40 nm at
    # midrange, so a 60 nm spread moves the optical path by six periods.
    db = MaterialDatabase(str(ROOT / "data" / "nk_optical_constants.xlsx"))
    layers = ["Glass [soda-lime, 10 ppm Fe] (Vogt 2016)", "TiO₂ (Sarkar 2019)", "Air"]
    thick = np.array([0.0, 2000.0, 0.0])
    lam = np.arange(400.0, 850.0 + 1e-9, 1.0)
    n = db.stack_nk(layers, lam)

    single = run_tmm(n, thick, lam, compute_profile=False, **KW)
    sp = ThicknessSpread(layer=1, sigma_nm=60.0, n_samples=15)
    av = run_tmm_thickness_averaged(n, thick, lam, sp, compute_profile=False,
                                    **KW)

    def ripple(R):
        k = 81                              # wider than one fringe period
        pad = np.pad(R, k // 2, mode="edge")
        smooth = np.convolve(pad, np.ones(k) / k, mode="valid")
        return float(np.std(R - smooth))

    before, after = ripple(single.R), ripple(av.result.R)
    check("a single thickness gives a fringed reflectance",
          before > 0.02, f"ripple {before:.4f}")
    check("and averaging over the spread removes most of it",
          after < 0.2 * before,
          f"{before:.4f} -> {after:.4f}, {after / before * 100:.0f}% left")
    check("without changing the mean reflectance much",
          abs(av.result.R.mean() - single.R.mean()) < 0.05,
          f"{single.R.mean():.4f} -> {av.result.R.mean():.4f}")


def passthrough(n, lam):
    print("\n=== 4. No spread means no change ===\n")
    single = run_tmm(n, THICK, lam, compute_profile=True, step_nm=1.0, **KW)
    for sp in (None, ThicknessSpread(layer=ACTIVE, sigma_nm=0.0)):
        av = run_tmm_thickness_averaged(n, THICK, lam, sp, compute_profile=True,
                                        step_nm=1.0, **KW)
        label = "None" if sp is None else "sigma = 0"
        check(f"{label}: R is bit-identical to the single solve",
              np.array_equal(av.result.R, single.R))
        check(f"{label}: the profile is bit-identical too",
              av.result.profile is not None
              and np.array_equal(av.result.profile["G"], single.profile["G"]))

    # A layer that is not the absorber may vary too.
    sp = ThicknessSpread(layer=1, sigma_nm=10.0, n_samples=9)
    av = run_tmm_thickness_averaged(n, THICK, lam, sp, compute_profile=True,
                                    step_nm=1.0, **KW)
    check("a non-absorber layer can carry the spread",
          np.abs(av.result.echeck - 1).max() < 2e-4
          and av.result.profile["G"].shape[1] == single.profile["G"].shape[1],
          f"electrode spread, worst |R+T+A-1| "
          f"{np.abs(av.result.echeck - 1).max() * 100:.4f}%")
    check("and the absorber's profile is untouched in shape by it",
          av.result.profile["x"].size == single.profile["x"].size)


def fitting(n, lam):
    """A thickness fit that knows about the spread, against one that does not.

    This is what makes the spread worth having in a fit at all. Averaging over a
    distribution removes the interference fringes, and the fringes are precisely
    what a thickness fit reads, so a film that really is uneven and is fitted as
    though it were not pushes the missing broadening into the thickness instead.
    The test builds a reflectance from a known thickness and a known spread,
    then fits it both ways from the same starting guess and the same bracket.

    Both fits are started close to the answer on purpose. Thickness fitting
    against fringes has a local minimum every half wavelength of optical path,
    and a start two hundred nanometers away lands in the wrong one whatever the
    model; that is a property of the problem and not of this feature.
    """
    from tmm.fitting import ExperimentalData, FitConfig, run_fit

    active = ACTIVE
    true_d, true_sigma = float(THICK[active]), 45.0
    th = THICK.copy()
    kw = dict(KW)
    spread = lambda: ThicknessSpread(layer=active, sigma_nm=true_sigma,
                                     n_samples=21)
    truth = run_tmm_thickness_averaged(n, th, lam, spread(),
                                       compute_profile=False, **kw).result
    exp = ExperimentalData(lam=lam, values=truth.R)
    start = th.copy()
    start[active] = true_d - 8.0

    got = {}
    for label, sp in (("blind", None), ("aware", spread())):
        cfg = FitConfig(fit_layer_indices=[active],
                        bounds=[(true_d - 100.0, true_d + 100.0)],
                        use_R=True, Rexp=exp, spread=sp)
        res = run_fit(start, n, lam, cfg, **kw)
        got[label] = (res.fitted_thicknesses[active],
                      float(np.sqrt(np.mean((res.R_at_fit - truth.R) ** 2))))

    d_aware, rms_aware = got["aware"]
    d_blind, rms_blind = got["blind"]
    check("a fit that carries the spread recovers the thickness it was built from",
          abs(d_aware - true_d) < 0.5,
          f"{d_aware:.2f} nm against {true_d:.0f}, off by {d_aware - true_d:+.2f}")
    check("and one that ignores it does not",
          abs(d_blind - true_d) > 2.0,
          f"{d_blind:.2f} nm, off by {d_blind - true_d:+.2f}")
    check("the spread-aware fit also matches the measurement far better",
          rms_aware < rms_blind / 10.0,
          f"R rms {rms_aware:.2e} against {rms_blind:.2e}, "
          f"{rms_blind / max(rms_aware, 1e-30):.0f} times better")


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print("=" * 72)
    print("thickness-distribution averaging")
    print("=" * 72)
    quadrature()
    n, lam = build()
    identity(n, lam)
    incoherent(n, lam)
    fringes()
    passthrough(n, lam)
    fitting(n, lam)
    print()
    if _failures:
        print(f"{len(_failures)} CHECK(S) FAILED: " + ", ".join(_failures))
        return 1
    print(f"ALL {PASS} CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

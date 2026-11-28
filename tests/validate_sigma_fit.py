"""
Roughness and thickness spread as fitted parameters.

Two things have to be true for this to be worth having. The first is that
switching the feature off leaves the old fit exactly as it was: the parameters
are appended after the thicknesses, so with both flags clear the vector, the
starting point and the bounds have to be the ones the previous version built,
and the answer has to be identical to the last bit rather than merely close.
The second is that switching it on recovers a roughness and a spread that were
put into synthetic data on purpose.

The third section is the one that matters for how the feature should be used.
sigma, the spread and the layer thickness trade against one another against a
reflectance, and this measures how much: it walks the cost surface and reports
the width of the valley. That number is the reason the GUI caps how many of
them can float at once, and it belongs in a test rather than in a claim.

Usage:
    python tests/validate_sigma_fit.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
from scipy.optimize import minimize

from tmm.fitting import (
    ExperimentalData, FitConfig, objective, run_fit, solve_trial, unpack,
)
from tmm.roughness import MAX_RMS_SLOPE, sigma_limit
from tmm.stack import run_tmm
from tmm.thickness_average import ThicknessSpread, run_tmm_thickness_averaged

_failures = []


def check(label, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {label:56} {detail}")
    if not ok:
        _failures.append(label)


# --- a stack to fit ---------------------------------------------------------
#
# Dispersionless and absorbing in one layer, so the fringes are clean and the
# test does not depend on the workbook being present or on any one material.

LAM = np.linspace(400.0, 1000.0, 121)
MATERIALS = ["air", "window", "absorber", "spacer", "back"]
TRUE_TH = np.array([0.0, 100.0, 480.0, 60.0, 0.0])
K_INTERFACE = 2          # absorber | spacer


def refractive_index():
    n = np.zeros((LAM.size, len(MATERIALS)), dtype=complex)
    n[:, 0] = 1.0
    n[:, 1] = 1.9
    n[:, 2] = 2.5 + 0.05j
    n[:, 3] = 1.6
    n[:, 4] = 1.5 + 3.0j
    return n


N = refractive_index()
SOLVE = dict(n0=1.0, is_front_glass=False, d_front_nm=0.0, compute_profile=False)


def synthesise(thicknesses, sigma=0.0, spread_nm=0.0, spread_layer=2):
    """R on the measurement grid, from a stack with known roughness and spread."""
    solve = dict(SOLVE, sigma=sigma, k_interface=K_INTERFACE if sigma > 0 else None,
                 Lc=50.0)
    if spread_nm > 0:
        spread = ThicknessSpread(layer=spread_layer, sigma_nm=spread_nm)
        result = run_tmm_thickness_averaged(N, thicknesses, LAM, spread, **solve).result
    else:
        result = run_tmm(N, thicknesses, LAM, **solve)
    return result.reflectance(True)


def config(**kw):
    base = dict(
        fit_layer_indices=[2],
        bounds=[(300.0, 700.0)],
        use_R=True,
        Rexp=ExperimentalData(lam=LAM, values=synthesise(TRUE_TH)),
        roughness_mode=False,
        k_interface=K_INTERFACE,
        Lc=50.0,
        # The comparison below is against the pure local path, which is what
        # run_fit did before 5.3.1 added a search of the bracket in front of
        # it. The guarantee being checked is that appending sigma and the
        # spread to the parameter vector left that path untouched, so the
        # search has to be off for the two to be the same code.
        global_search=False,
    )
    base.update(kw)
    return FitConfig(**base)


# --- 1. the old path is untouched ------------------------------------------
print("\n1. With both flags off, the fit is the one that was there before")


def old_run_fit(base_thicknesses, n, lam, cfg, bound_tol=1e-6):
    """run_fit as it was written before the extras existed.

    Reproduced here rather than imported, so the comparison is against the
    previous behavior and not against the new code describing itself.
    """
    x0 = np.array([
        float(np.clip(base_thicknesses[idx], lo, hi))
        for idx, (lo, hi) in zip(cfg.fit_layer_indices, cfg.bounds)
    ])

    def old_objective(trial):
        ths = base_thicknesses.copy()
        for idx, val in zip(cfg.fit_layer_indices, trial):
            ths[idx] = val
        solve = dict(
            SOLVE,
            sigma=cfg.sigma if cfg.roughness_mode else 0.0,
            k_interface=cfg.k_interface if cfg.roughness_mode else None,
            Lc=cfg.Lc,
        )
        if cfg.spread is not None and getattr(cfg.spread, "active", False):
            result = run_tmm_thickness_averaged(n, ths, lam, cfg.spread, **solve).result
        else:
            result = run_tmm(n, ths, lam, **solve)
        R = np.interp(cfg.Rexp.lam, lam, result.reflectance(cfg.r_hemispherical))
        return float(((R - cfg.Rexp.values) ** 2).sum())

    res = minimize(old_objective, x0, method="L-BFGS-B", bounds=list(cfg.bounds))
    return res


start = np.array(TRUE_TH, dtype=float)
start[2] = 430.0                       # start away from the answer

for label, cfg_kw in (
    ("plain", {}),
    ("with a fixed roughness", dict(roughness_mode=True, sigma=6.0)),
    ("with a fixed spread", dict(spread=ThicknessSpread(layer=2, sigma_nm=15.0))),
):
    cfg = config(**cfg_kw)
    new = run_fit(start, N, LAM, cfg, n0=1.0, is_front_glass=False, d_front_nm=0.0)
    old = old_run_fit(start, N, LAM, cfg)
    same_value = new.fitted_thicknesses[2] == old.x[0]
    same_cost = new.cost == old.fun
    check(f"{label}: thickness identical to the last bit", same_value,
          f"{new.fitted_thicknesses[2]!r}")
    check(f"{label}: cost identical to the last bit", same_cost)
    check(f"{label}: no extras reported", new.fitted_sigma is None
          and new.fitted_spread_nm is None)

# and the packing itself
cfg = config(fit_sigma=True, sigma_bounds=(0.0, 20.0),
             fit_spread=True, spread_bounds=(0.0, 40.0))
layers, extras = unpack(np.array([500.0, 7.0, 12.0]), [2], cfg)
check("unpack splits the vector in the documented order",
      layers.tolist() == [500.0] and extras == {"sigma": 7.0, "spread": 12.0})
check("with the flags off nothing is appended",
      config().n_extra == 0 and config().extra_bounds == [])


# --- 2. it recovers what was put in ----------------------------------------
print("\n2. Floating them recovers a roughness and a spread put in on purpose")

TRUE_SIGMA = 7.5
TRUE_SPREAD = 18.0

R_rough = synthesise(TRUE_TH, sigma=TRUE_SIGMA)
cfg = config(
    Rexp=ExperimentalData(lam=LAM, values=R_rough),
    roughness_mode=True, sigma=3.0,
    fit_sigma=True, sigma_bounds=(0.0, 25.0),
)
res = run_fit(start, N, LAM, cfg, n0=1.0, is_front_glass=False, d_front_nm=0.0)
check("roughness recovered", abs(res.fitted_sigma - TRUE_SIGMA) < 0.25,
      f"{res.fitted_sigma:.3f} nm vs {TRUE_SIGMA}")
check("thickness still recovered alongside it",
      abs(res.fitted_thicknesses[2] - TRUE_TH[2]) < 2.0,
      f"{res.fitted_thicknesses[2]:.2f} nm vs {TRUE_TH[2]}")

R_spread = synthesise(TRUE_TH, spread_nm=TRUE_SPREAD)
cfg = config(
    Rexp=ExperimentalData(lam=LAM, values=R_spread),
    spread=ThicknessSpread(layer=2, sigma_nm=5.0),
    fit_spread=True, spread_bounds=(0.0, 60.0),
)
res = run_fit(start, N, LAM, cfg, n0=1.0, is_front_glass=False, d_front_nm=0.0)
check("spread recovered", abs(res.fitted_spread_nm - TRUE_SPREAD) < 2.0,
      f"{res.fitted_spread_nm:.2f} nm vs {TRUE_SPREAD}")

# the caller's own spread object must come back unchanged, or the dialog
# reports the last trial value as the setting that produced the answer
held = ThicknessSpread(layer=2, sigma_nm=5.0)
cfg = config(Rexp=ExperimentalData(lam=LAM, values=R_spread), spread=held,
             fit_spread=True, spread_bounds=(0.0, 60.0))
run_fit(start, N, LAM, cfg, n0=1.0, is_front_glass=False, d_front_nm=0.0)
check("the caller's spread object is not mutated", held.sigma_nm == 5.0,
      f"{held.sigma_nm}")

# a bracket that cannot reach the answer has to be reported as a bracket
cfg = config(Rexp=ExperimentalData(lam=LAM, values=R_rough),
             roughness_mode=True, sigma=1.0,
             fit_sigma=True, sigma_bounds=(0.0, 4.0))
res = run_fit(start, N, LAM, cfg, n0=1.0, is_front_glass=False, d_front_nm=0.0)
check("a roughness stopped on its bracket says so",
      res.extra_at_bound.get("sigma") == "max", str(res.extra_at_bound))


# --- 3. what the degeneracy actually looks like ----------------------------
print("\n3. The hazard, measured rather than asserted")

# The warning in tmm.roughness says sigma and thickness are degenerate against
# a specular reflectance. On clean synthetic data that is not what happens: the
# global minimum sits exactly on the truth at zero cost and the surface is
# steep in both directions. The real hazard is the other one, and it is worse,
# because it produces a confident wrong answer instead of a wide one. The cost
# surface has a minimum per fringe order, and releasing sigma opens a path
# between them that a thickness-only fit cannot take.
cost_at = lambda d, s: objective(
    np.array([d, s]), np.array(TRUE_TH, dtype=float), [2], N, LAM,
    config(Rexp=ExperimentalData(lam=LAM, values=R_rough), roughness_mode=True,
           sigma=3.0, fit_sigma=True, sigma_bounds=(0.0, 25.0)),
    1.0, False, 0.0)

ds = np.linspace(400.0, 640.0, 49)
ss = np.linspace(0.0, 20.0, 41)
grid = np.array([[cost_at(d, s) for s in ss] for d in ds])
i, j = np.unravel_index(np.argmin(grid), grid.shape)
check("the global minimum is the truth", abs(ds[i] - TRUE_TH[2]) < 3.0
      and abs(ss[j] - TRUE_SIGMA) < 0.6, f"d={ds[i]:.1f} sigma={ss[j]:.2f}")

# count the local minima along d at the true sigma: each one is a trap
row = grid[:, int(np.argmin(np.abs(ss - TRUE_SIGMA)))]
traps = sum(1 for m in range(1, row.size - 1)
            if row[m] < row[m - 1] and row[m] < row[m + 1])
print(f"    {traps} local minima in thickness alone over {ds[0]:.0f}-{ds[-1]:.0f} nm")
check("there is more than one minimum to fall into", traps >= 2, f"{traps}")

# and the staging is what keeps the fit out of them
decoy = np.array(TRUE_TH, dtype=float)
decoy[2] = 430.0
cfg = config(Rexp=ExperimentalData(lam=LAM, values=R_rough),
             roughness_mode=True, sigma=3.0,
             fit_sigma=True, sigma_bounds=(0.0, 25.0))
staged = run_fit(decoy, N, LAM, cfg, n0=1.0, is_front_glass=False, d_front_nm=0.0)
check("staged start lands in the right order from 50 nm away",
      abs(staged.fitted_thicknesses[2] - TRUE_TH[2]) < 2.0,
      f"{staged.fitted_thicknesses[2]:.2f} nm")
check("and the cost is the global one, not a neighboring order",
      staged.cost < 1e-3, f"{staged.cost:.3g}")

# Measurement noise is not what limits sigma, and it is worth knowing that
# before blaming a noisy spectrum for a sigma that looks wrong.
print("    measurement noise:")
noise_shift = {}
for eps in (0.002, 0.01, 0.02):
    rng = np.random.default_rng(11)
    cfg = config(Rexp=ExperimentalData(lam=LAM,
                                       values=R_rough + rng.normal(0.0, eps, R_rough.size)),
                 roughness_mode=True, sigma=3.0,
                 fit_sigma=True, sigma_bounds=(0.0, 25.0))
    r = run_fit(np.array(TRUE_TH, dtype=float), N, LAM, cfg,
                n0=1.0, is_front_glass=False, d_front_nm=0.0)
    noise_shift[eps] = abs(r.fitted_sigma - TRUE_SIGMA)
    print(f"      {100*eps:4.1f}% on R -> sigma {r.fitted_sigma:.3f} nm, "
          f"d {r.fitted_thicknesses[2]:.2f} nm")
check("2% noise on R moves sigma by less than 0.2 nm",
      noise_shift[0.02] < 0.2, f"{noise_shift[0.02]:.3f} nm")

# What does limit it is the optical constants. This is the degeneracy the
# docstring in tmm.roughness warns about, in the form it actually takes: not a
# flat valley, but sigma absorbing a mismatch in n and reporting it as surface.
print("    error in n:")
nk_shift = {}
for dn in (0.02, 0.05):
    wrong = N.copy()
    wrong[:, 2] = (2.5 + dn) + 0.05j
    cfg = config(Rexp=ExperimentalData(lam=LAM, values=R_rough),
                 roughness_mode=True, sigma=3.0,
                 fit_sigma=True, sigma_bounds=(0.0, 25.0))
    r = run_fit(np.array(TRUE_TH, dtype=float), wrong, LAM, cfg,
                n0=1.0, is_front_glass=False, d_front_nm=0.0)
    nk_shift[dn] = abs(r.fitted_sigma - TRUE_SIGMA)
    print(f"      n+{dn:.2f} ({100*dn/2.5:.0f}%) -> sigma {r.fitted_sigma:.3f} nm, "
          f"d {r.fitted_thicknesses[2]:.2f} nm")
check("a 2% error in n moves sigma further than 2% noise does",
      nk_shift[0.05] > noise_shift[0.02],
      f"{nk_shift[0.05]:.3f} nm vs {noise_shift[0.02]:.3f} nm")
print(f"    so the fitted sigma is {nk_shift[0.05] / max(noise_shift[0.02], 1e-9):.0f}x "
      f"more sensitive to the optical constants than to the measurement")


# --- 4. the bounds ----------------------------------------------------------
print("\n4. The limits on sigma")

lim = sigma_limit(lam_min_nm=400.0, n_at_interface=2.5, Lc_nm=50.0,
                  layer_thickness_nm=480.0)
check("slope binds at the default correlation length", lim.binding == "slope",
      f"{lim.limit_nm:.2f} nm")
check("slope limit is MAX_RMS_SLOPE * Lc / sqrt(2)",
      abs(lim.slope_nm - MAX_RMS_SLOPE * 50.0 / np.sqrt(2.0)) < 1e-12)

lim = sigma_limit(400.0, 2.5, 400.0, 480.0)
check("smoothness binds once the surface is gently sloped",
      lim.binding == "smoothness", f"{lim.limit_nm:.2f} nm")

lim = sigma_limit(400.0, 2.5, 400.0, 30.0)
check("geometry binds on a thin layer", lim.binding == "geometry",
      f"{lim.limit_nm:.2f} nm")

no_spread = sigma_limit(400.0, 2.5, 400.0, 45.0)
with_spread = sigma_limit(400.0, 2.5, 400.0, 45.0, spread_sigma_nm=8.0)
check("a spread eats into the same thickness budget",
      with_spread.geometry_nm == no_spread.geometry_nm - 8.0
      and with_spread.binding == "geometry",
      f"{no_spread.geometry_nm:.2f} -> {with_spread.geometry_nm:.2f} nm")

lim = sigma_limit(400.0, 2.5, 50.0, 480.0, sigma_nm=20.0)
check("a sigma past the limit reports where it starts to be describable",
      abs(lim.valid_above_nm - 4 * np.pi * 2.5 * 20.0) < 1e-9,
      f"above {lim.valid_above_nm:.0f} nm")

# the limit has to actually be the smallest of the three, always
rng = np.random.default_rng(3)
worst = 0.0
for _ in range(400):
    lim = sigma_limit(float(rng.uniform(250, 1200)), float(rng.uniform(1, 4)),
                      float(rng.uniform(5, 2000)), float(rng.uniform(20, 3000)),
                      float(rng.uniform(0, 100)))
    triple = (lim.smoothness_nm, lim.slope_nm, lim.geometry_nm)
    worst = max(worst, abs(lim.limit_nm - min(triple)))
check("limit_nm is the smallest of the three, over 400 random stacks",
      worst == 0.0, f"worst mismatch {worst:g}")


print()
# --- the search of the bracket ---------------------------------------------
#
# The property that motivated it: a reflectance is periodic in thickness, so a
# local fit returns the fringe order it started in. The synthetic stack here
# has its answer at TRUE_TH[2]; started far from it, the local path lands
# elsewhere and the search does not.
print()
far = np.array(TRUE_TH, dtype=float)
far[2] = 660.0                          # two fringe orders away from the truth

local = run_fit(far, N, LAM, config(), n0=1.0, is_front_glass=False,
                d_front_nm=0.0)
searched = run_fit(far, N, LAM, config(global_search=True), n0=1.0,
                   is_front_glass=False, d_front_nm=0.0)
truth = float(TRUE_TH[2])
check("the search finds the true thickness from a start two orders away",
      abs(searched.fitted_thicknesses[2] - truth) < 1.0,
      f"{searched.fitted_thicknesses[2]:.1f} nm against {truth:.1f}")
check("and its cost is no worse than the local fit's",
      searched.cost <= local.cost + 1e-12,
      f"{searched.cost:.4e} against {local.cost:.4e}")
check("it says it searched", searched.searched_globally)
check("the local path says it did not", not local.searched_globally)

# and it is deterministic, which is the whole reason the seed is fixed
again = run_fit(far, N, LAM, config(global_search=True), n0=1.0,
                is_front_glass=False, d_front_nm=0.0)
check("two runs of the search agree to the last bit",
      again.fitted_thicknesses[2] == searched.fitted_thicknesses[2]
      and again.cost == searched.cost,
      f"{again.fitted_thicknesses[2]!r} vs {searched.fitted_thicknesses[2]!r}")
check("a start already at the answer is not moved by it",
      abs(run_fit(np.array(TRUE_TH, dtype=float), N, LAM,
                  config(global_search=True), n0=1.0, is_front_glass=False,
                  d_front_nm=0.0).fitted_thicknesses[2] - truth) < 1.0)

if _failures:
    print(f"{len(_failures)} FAILED: " + ", ".join(_failures))
    sys.exit(1)
print("all checks passed")

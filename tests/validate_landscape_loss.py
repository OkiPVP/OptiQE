"""
Validation of the cost-landscape scanner and the optical loss budget.

Landscape checks use analytic surfaces whose degeneracy is known in advance, so a
wrong answer is unambiguous:

  1. A sharp 1D parabola must be reported as determined, with the minimum in the
     right place.
  2. A perfectly flat direction must be reported as NOT determined, and the
     degenerate region must cover the whole axis.
  3. A 2D valley along a ridge (the classic trade-off, and the shape both the
     roughness/thickness and the u/w problems take) must be reported as
     degenerate, with the extras spanning a wide range across the valley.

Loss-budget checks use a real stack:

  4. The terms must close: incident minus every loss equals the absorber current.
  5. The itemized parasitic rows must sum to the same A_par the IQE tab divides
     by, which is what keeps the two views consistent.

Usage:
    python tests/validate_landscape_loss.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np

from tmm.landscape import Axis, scan_landscape, summarize
from tmm.loss_budget import loss_budget, parasitic_current
from tmm.materials import MaterialDatabase
from tmm.photocurrent import flux_on_grid, load_am15
from tmm.stack import run_tmm

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def report(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name:<50} {detail}")
    return ok


def main():
    ok = True

    print("=== 1. A determined parameter ===")
    res = scan_landscape(lambda p: (p["a"] - 2.5) ** 2 + 0.1,
                         [Axis.linear("a", 0.0, 5.0, 101)])
    best = res.best()
    ok &= report("minimum in the right place", abs(best["a"] - 2.5) < 0.03,
                 f"a = {best['a']:.4f}")
    ok &= report("reported as determined", res.is_determined("a"))

    print()
    print("=== 2. A flat, undetermined direction ===")
    res = scan_landscape(lambda p: 1.0, [Axis.linear("a", 0.0, 5.0, 51)])
    region = res.degenerate_region()
    ok &= report("reported as NOT determined", not res.is_determined("a"))
    ok &= report("degenerate region covers the whole axis",
                 region["n_points"] == region["n_total"],
                 f"{region['n_points']}/{region['n_total']} points")

    print()
    print("=== 3. A 2D trade-off valley ===")
    # cost depends only on (a + b): a ridge of equally good solutions, which is
    # exactly the shape sigma-vs-thickness and u-vs-w take
    def valley(p):
        return (p["a"] + p["b"] - 4.0) ** 2 + 0.01

    def extras(p):
        return {"a_over_b": p["a"] / max(p["b"], 1e-9)}

    res = scan_landscape(valley, [Axis.linear("a", 0.0, 4.0, 41),
                                  Axis.linear("b", 0.0, 4.0, 41)],
                         extras_fn=extras)
    region = res.degenerate_region(tolerance=0.5)
    ok &= report("neither axis determined",
                 not res.is_determined("a", 0.5) and not res.is_determined("b", 0.5))
    span = region["extra_spans"].get("a_over_b", (0, 0))
    ok &= report("the reported quantity spans a wide range",
                 span[1] / max(span[0], 1e-9) > 10,
                 f"a/b from {span[0]:.3g} to {span[1]:.3g}")
    print("  summary the GUI would show:")
    for line in summarize(res, tolerance=0.5):
        print("     " + line)

    print()
    print("=== 4-5. Optical loss budget on a real stack ===")
    db = MaterialDatabase(str(DATA_DIR / "nk_optical_constants.xlsx"))
    lam = np.arange(330.0, 1001.0, 2.0)
    mats = ["GlassSL10ppm", "ITOM", "Meo2PACZ", "FAPI_K", "PCBM (Gevaerts 2011)", "BCP (Liu 2005)", "AgC", "Air"]
    th = np.array([0, 130, 3, 600, 20, 5, 80, 0], dtype=float)
    active = 3
    n = db.stack_nk(mats, lam)
    result = run_tmm(n, th, lam, n0=1.0, is_front_glass=True, d_front_nm=1.1e6,
                     compute_profile=True, step_nm=2.0)

    am15_wl, am15_irr = load_am15(str(DATA_DIR / "AM15.xls"))
    flux = flux_on_grid(am15_wl, am15_irr, lam)
    budget = loss_budget(result, mats, active, flux, lam)

    print(f"  {'term':<42} {'mA/cm2':>9} {'%':>7}")
    for name, current, pct, _ in budget.as_rows():
        print(f"  {name:<42} {current:9.3f} {pct:7.1f}")
    print(f"  {'closure residual':<42} {budget.residual:9.3e}")

    # The budget is exact arithmetic on the TMM output, so any residual is the
    # model's own energy leak, weighted by the photon flux. Prove both halves.
    from tmm.photocurrent import jsc_mA_cm2
    leak_current = jsc_mA_cm2(1.0 - result.echeck, flux, lam)
    ok &= report("residual is exactly the energy leak",
                 abs(budget.residual - leak_current) < 1e-9,
                 f"{budget.residual:.4e} vs {leak_current:.4e} mA/cm2")

    itemised = sum(t.current for t in budget.losses()
                   if t.name.startswith("Absorbed in") and "usable" not in t.name)
    a_par = parasitic_current(result, active, flux, lam)
    ok &= report("parasitic rows match the IQE tab's A_par",
                 abs(itemised - a_par) < 1e-6,
                 f"{itemised:.4f} vs {a_par:.4f} mA/cm2")

    print()
    print("  Same stack without the front glass, where the model conserves energy:")
    n2 = db.stack_nk(["Air"] + mats[1:], lam)
    r2 = run_tmm(n2, th, lam, n0=1.0, is_front_glass=False,
                 compute_profile=True, step_nm=2.0)
    b2 = loss_budget(r2, ["Air"] + mats[1:], active, flux, lam)
    print(f"     incident {b2.incident:.3f}, absorber {b2.absorber:.3f}, "
          f"residual {b2.residual:.3e} mA/cm2")
    ok &= report("closes to well under 0.01 mA/cm2", abs(b2.residual) < 0.01,
                 f"residual = {b2.residual:.3e}")
    print()
    print(f"  With the front glass the residual is {budget.residual:.4f} mA/cm2 "
          f"({100*budget.residual/budget.incident:.2f}% of incident), which is the")
    print("  documented single-pass front-slab leak, not an error in the budget.")

    print()
    print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

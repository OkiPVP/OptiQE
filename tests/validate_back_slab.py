"""
Validation of the incoherent back slab (tmm.back_slab).

There is no measured reference, so the checks are the ones that would catch a
wrong derivation:

  1. Energy conservation. R + T + sum(A) must be 1 at every wavelength. This is
     the check that matters most: the round-trip series, the slab absorption and
     the second pass through the film all have to balance, and getting any of the
     three terms wrong shows up here immediately.

  2. Index-matched, transparent slab. With the slab's outer face reflectance
     driven to zero and no absorption in it, nothing comes back and the result
     must equal the plain coherent stack with that material as the exit medium.

  3. Monotonic behavior in slab absorption. Thicker or more absorbing slab means
     less transmitted, more absorbed in the slab, and less light returned to the
     film.

  4. Fringe suppression. The whole point of the incoherent treatment: a
     millimeter slab must not add fine interference structure to R and T, while a
     coherent solve of the same stack does.

Usage:
    python tests/validate_back_slab.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np

from tmm.materials import MaterialDatabase
from tmm.stack import run_tmm

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# n-i-p style: illuminated through the film, glass substrate at the back
MATERIALS = ["Air", "AgC", "BCP (Liu 2005)", "PCBM (Gevaerts 2011)", "FAPI_K", "Meo2PACZ", "ITOM", "GlassSL10ppm"]
THICKNESSES = np.array([0, 80, 5, 20, 600, 3, 130, 0], dtype=float)
D_BACK_NM = 1.1e6      # 1.1 mm substrate


def report(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name:<52} {detail}")
    return ok


def main():
    db = MaterialDatabase(str(DATA_DIR / "nk_optical_constants.xlsx"))
    lam = np.arange(330.0, 1001.0, 2.0)
    n = db.stack_nk(MATERIALS, lam)
    ok = True

    print("=== 1. Energy conservation with a 1.1 mm incoherent back slab ===")
    res = run_tmm(n, THICKNESSES, lam, n0=1.0, is_front_glass=False,
                  is_back_incoherent=True, d_back_nm=D_BACK_NM,
                  compute_profile=True, step_nm=2.0)
    err = np.abs(res.echeck - 1.0)
    ok &= report("R + T + sum(A) == 1", err.max() < 5e-4,
                 f"max |error| = {err.max():.3e}")
    ok &= report("R, T, A all within [0, 1]",
                 bool(res.R.min() >= -1e-12 and res.T.min() >= -1e-12
                      and res.R.max() <= 1 + 1e-12 and res.T.max() <= 1 + 1e-12
                      and res.layer_absorbance.min() >= -1e-12),
                 f"R {res.R.min():.4f}-{res.R.max():.4f}, T {res.T.min():.4f}-{res.T.max():.4f}")

    print()
    print("=== 2. Transparent, index-matched slab reduces to the coherent stack ===")
    # a slab whose index equals the outside medium and which does not absorb
    n_match = n.copy()
    n_match[:, -1] = 1.0 + 0j
    a = run_tmm(n_match, THICKNESSES, lam, n0=1.0, is_front_glass=False,
                is_back_incoherent=True, d_back_nm=D_BACK_NM, compute_profile=False)
    b = run_tmm(n_match, THICKNESSES, lam, n0=1.0, is_front_glass=False,
                is_back_incoherent=False, compute_profile=False)
    dR, dT = np.abs(a.R - b.R).max(), np.abs(a.T - b.T).max()
    ok &= report("matches the coherent solve", max(dR, dT) < 1e-12,
                 f"max |dR| = {dR:.2e}, max |dT| = {dT:.2e}")

    print()
    print("=== 3. Monotonic in slab absorption ===")
    rows = []
    for d_mm in (0.1, 0.5, 1.1, 3.0):
        r = run_tmm(n, THICKNESSES, lam, n0=1.0, is_front_glass=False,
                    is_back_incoherent=True, d_back_nm=d_mm * 1e6, compute_profile=False)
        rows.append((d_mm, r.T.mean(), r.layer_absorbance[-1].mean(), r.R.mean()))
        print(f"     {d_mm:4.1f} mm   mean T = {rows[-1][1]:.5f}   "
              f"mean A_slab = {rows[-1][2]:.5f}   mean R = {rows[-1][3]:.5f}")
    ok &= report("T falls as the slab thickens",
                 all(rows[i][1] >= rows[i + 1][1] - 1e-12 for i in range(len(rows) - 1)))
    ok &= report("A_slab rises as the slab thickens",
                 all(rows[i][2] <= rows[i + 1][2] + 1e-12 for i in range(len(rows) - 1)))

    print()
    print("=== 4. Fringe suppression ===")
    # At 1.1 mm the coherent fringes are ~0.1 nm apart, far below any sane
    # wavelength grid, so a coherent solve there is aliased rather than wrong-
    # looking. Compare at a thickness whose fringes the grid actually resolves:
    # 20 um gives ~6 nm spacing at 600 nm, three points per fringe on this grid.
    # and use a stack that actually transmits: the device above is silver-backed,
    # so barely any light reaches the slab and there is nothing to alias
    d_test = 20e3
    clear_mats = ["Air", "ITOM", "GlassSL10ppm"]
    clear_th = np.array([0, 130, 0], dtype=float)
    n_clear = db.stack_nk(clear_mats, lam)
    inc = run_tmm(n_clear, clear_th, lam, n0=1.0, is_front_glass=False,
                  is_back_incoherent=True, d_back_nm=d_test, compute_profile=False)
    # to solve the same slab coherently it has to be an interior layer, since the
    # last layer's thickness is ignored under the semi-infinite convention
    n_coh = np.concatenate([n_clear, np.ones((len(lam), 1), dtype=complex)], axis=1)
    th_coh = np.array([0, 130, d_test, 0], dtype=float)
    coh = run_tmm(n_coh, th_coh, lam, n0=1.0, is_front_glass=False,
                  is_back_incoherent=False, compute_profile=False)
    rough_inc = float(np.abs(np.diff(inc.R, 2)).mean())
    rough_coh = float(np.abs(np.diff(coh.R, 2)).mean())
    ok &= report("incoherent R carries no fine fringes",
                 rough_inc < 0.2 * rough_coh,
                 f"curvature {rough_inc:.3e} vs {rough_coh:.3e} "
                 f"({rough_coh/max(rough_inc,1e-15):.0f}x)")
    ok &= report("but the mean level agrees",
                 abs(inc.R.mean() - coh.R.mean()) < 0.02,
                 f"mean R {inc.R.mean():.4f} vs {coh.R.mean():.4f}")

    print()
    print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""
Validation script for the fit routine: fits the FAPbI3 (index 3) and PCBM
(index 4) thicknesses of the device stack against the real measured RS
(specular reflectance) data, using R-only fitting (transmittance is zero for
this sample, per the user).
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np

from tmm.materials import MaterialDatabase
from tmm.io_utils import import_iqe_log, trim_dataset
from tmm.fitting import FitConfig, ExperimentalData, run_fit
from tmm.stack import run_tmm

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
# The measured devices are not distributed with the code. Point OPTIQE_DEVICE_DATA
# at the folder that holds kurt_fc/ and kurt_IQE/; without it the checks that
# need a measurement are skipped and say so.
DEVICE_DATA = Path(os.environ.get("OPTIQE_DEVICE_DATA", "")) if os.environ.get("OPTIQE_DEVICE_DATA") else None
LOG_PATH = (DEVICE_DATA / "kurt_IQE" / "IAAc_day9_d1_p6.log" if DEVICE_DATA
            else Path(__file__).resolve().parent / "no_device_data" / "IAAc_day9_d1_p6.log")


def main():
    if not LOG_PATH.exists():
        print(f"skipped: needs the device logs (set OPTIQE_DEVICE_DATA); {LOG_PATH} not found")
        return 0
    db = MaterialDatabase(str(DATA_DIR / "nk_optical_constants.xlsx"))
    lam_min, lam_max = db.range_nm()
    lam = np.arange(max(lam_min, 325), min(lam_max, 850) + 1, 1.0)

    materials = ["GlassSL10ppm", "ITOM", "Meo2PACZ", "FAPI_K", "PCBM (Gevaerts 2011)", "BCP (Liu 2005)", "AgC", "Air"]
    base_thicknesses = np.array([0, 130, 3, 600, 20, 5, 80, 0], dtype=float)
    d_front_nm = 1.1 * 1e6
    n = db.stack_nk(materials, lam)

    wl_log, rs_log = import_iqe_log(str(LOG_PATH), column="RS")
    wl_trim, rs_trim = trim_dataset(wl_log, rs_log, lam.min(), lam.max())

    cfg = FitConfig(
        fit_layer_indices=[3, 4],  # FAPI_K, PCBM2
        bounds=[(400.0, 800.0), (5.0, 40.0)],
        use_R=True,
        use_T=False,
        Rexp=ExperimentalData(lam=wl_trim, values=rs_trim),
    )

    print("Running fit (this may take a bit, each iteration runs the full TMM stack)...")
    result = run_fit(base_thicknesses, n, lam, cfg, n0=1.0, is_front_glass=True, d_front_nm=d_front_nm)

    print(f"success={result.success} message={result.message!r} cost={result.cost:.6f}")
    for idx, val in result.fitted_thicknesses.items():
        side = result.at_bound.get(idx)
        print(f"  layer[{idx}] ({materials[idx]}): fitted thickness = {val:.2f} nm "
              f"(started from {result.x0[idx]:.2f} nm)"
              + (f"   <- on its {side}imum" if side else ""))
    if result.bound_limited:
        print(f"  {result.bound_warning(materials)}")

    before = run_tmm(n, base_thicknesses, lam, n0=1.0, is_front_glass=True, d_front_nm=d_front_nm, compute_profile=False)
    rmse_before = np.sqrt(np.mean((np.interp(wl_trim, lam, before.R) - rs_trim) ** 2))
    rmse_after = np.sqrt(np.mean((np.interp(wl_trim, lam, result.R_at_fit) - rs_trim) ** 2))
    print(f"\nRMSE vs measured RS: before fit = {rmse_before:.4f}, after fit = {rmse_after:.4f}")

    return repeat_fit_is_stable(base_thicknesses, n, lam, cfg, d_front_nm, materials)


def repeat_fit_is_stable(base_thicknesses, n, lam, cfg, d_front_nm, materials,
                         rounds: int = 5, tol_nm: float = 0.05) -> int:
    """
    Running the fit again on its own output must return the same thicknesses.

    This is what "Auto-apply fitted thicknesses" does: it writes the result into
    the stack, so the next fit starts from it. Two things used to break the loop.
    The optimizer started from the midpoint of the bracket rather than from the
    current thickness, so the answer depended on the bracket width. And auto-apply
    re-centered the bracket on the result, which for a layer sitting on a bound
    reopened it 1.5 times wider on the side the optimizer was already pushing
    toward. The two together made a 20 nm PCBM layer walk to 30, 45, 68, 101, 152
    and 183 nm over six fits, with the cost falling the whole way so nothing looked
    wrong, dragging the absorber from 626 to 484 nm.

    The bracket is now an input the fit does not touch, and the start is the current
    thickness, so the loop is a fixed point. A layer pinned on a bracket stays
    pinned and is reported, which is the honest outcome: the bracket set that value.
    """
    print("\n=== Repeat fits with auto-apply: must converge, not walk ===\n")
    thicknesses = np.array(base_thicknesses, dtype=float)
    history = []
    for i in range(rounds):
        result = run_fit(thicknesses, n, lam, cfg, n0=1.0, is_front_glass=True,
                         d_front_nm=d_front_nm)
        # exactly what apply_fitted_thicknesses does, brackets untouched
        for idx, val in result.fitted_thicknesses.items():
            thicknesses[idx] = val
        snapshot = {idx: float(v) for idx, v in result.fitted_thicknesses.items()}
        history.append(snapshot)
        shown = "  ".join(f"[{i}] {v:8.3f} nm" for i, v in sorted(snapshot.items()))
        print(f"  fit {i+1}: {shown}   cost {result.cost:.6f}"
              + (f"   pinned {sorted(result.at_bound)}" if result.at_bound else ""))

    drift = {idx: abs(history[-1][idx] - history[1][idx]) for idx in history[0]}
    worst = max(drift.values())
    ok = worst <= tol_nm
    print()
    print(f"  {'PASS' if ok else 'FAIL'}  drift from fit 2 to fit {rounds} is "
          f"{worst:.4f} nm (tolerance {tol_nm} nm)")
    for idx, d in sorted(drift.items()):
        print(f"          layer[{idx}] {materials[idx]}: {d:.4f} nm")
    print()
    print("ALL CHECKS PASSED" if ok else "REPEAT FITS DO NOT CONVERGE")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

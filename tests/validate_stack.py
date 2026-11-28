"""
Validation script: runs the Python TMM port on a real finished device stack
(Glass/ITO/MeO-2PACz/FAPbI3/PCBM/BCP/Ag) and checks:
  1. Energy conservation (R + T + sum(layer absorbance) == 1) at every wavelength.
  2. Qualitative comparison of computed R(lambda) against the measured "RS"
     (specular reflectance) column from a real IQE log file for a similar sample.

This is a sanity check, not a bit-exact reproduction of any single cached
Mathematica number (see conversation record: the notebook's cached example
outputs come from disjoint, non-reproducible interactive sessions).

NOTE: material assumption - "FAPI_K" was used for FAPbI3 (as opposed to
"FAPI_18nmshift_K"), since the user described the absorber generically as
"FAPbI3" with no shift mentioned. Flag / correct if wrong.
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np

from tmm.materials import MaterialDatabase
from tmm.stack import run_tmm

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def load_rs_log(path):
    wavelengths, rs = [], []
    with open(path, "r") as f:
        lines = f.readlines()
    header_idx = next(i for i, l in enumerate(lines) if l.startswith("wavelength"))
    cols = [c.strip() for c in lines[header_idx].split("\t")]
    rs_col = cols.index("RS")
    for line in lines[header_idx + 1 :]:
        parts = line.strip().split("\t")
        if len(parts) <= rs_col:
            continue
        try:
            wl = float(parts[0])
            rs_val = float(parts[rs_col])
        except ValueError:
            continue
        wavelengths.append(wl)
        rs.append(rs_val)
    return np.array(wavelengths), np.array(rs)


def main():
    db = MaterialDatabase(str(DATA_DIR / "nk_optical_constants.xlsx"))
    lam_min, lam_max = db.range_nm()
    lam = np.arange(max(lam_min, 325), min(lam_max, 850) + 1, 1.0)

    materials = ["GlassSL10ppm", "ITOM", "Meo2PACZ", "FAPI_K", "PCBM (Gevaerts 2011)", "BCP (Liu 2005)", "AgC", "Air"]
    thicknesses = np.array([0, 130, 3, 600, 20, 5, 80, 0], dtype=float)
    d_front_nm = 1.1 * 1e6  # 1.1 mm glass

    n = db.stack_nk(materials, lam)

    result = run_tmm(
        n,
        thicknesses,
        lam,
        n0=1.0,
        is_front_glass=True,
        d_front_nm=d_front_nm,
        sigma=0.0,
        compute_profile=True,
        step_nm=1.0,
    )

    echeck_err = np.abs(result.echeck - 1.0)
    print("=== Energy conservation check ===")
    print(f"max |R+T+sum(A) - 1| = {echeck_err.max():.3e}")
    print(f"mean |R+T+sum(A) - 1| = {echeck_err.mean():.3e}")
    worst_idx = np.argmax(echeck_err)
    print(f"worst at lambda={lam[worst_idx]:.1f} nm: R={result.R[worst_idx]:.4f} "
          f"T={result.T[worst_idx]:.4f} sumA={result.A_total[worst_idx]:.4f} "
          f"echeck={result.echeck[worst_idx]:.6f}")

    print()
    print("=== R range sanity ===")
    print(f"R min={result.R.min():.4f} max={result.R.max():.4f} mean={result.R.mean():.4f}")
    print(f"T min={result.T.min():.4f} max={result.T.max():.4f} mean={result.T.mean():.4f}")

    data = os.environ.get("OPTIQE_DEVICE_DATA")
    log_path = (Path(data) / "kurt_IQE" / "IAAc_day9_d1_p6.log" if data
                else Path(__file__).resolve().parent / "no_device_data" / "IAAc_day9_d1_p6.log")
    if log_path.exists():
        wl_log, rs_log = load_rs_log(log_path)
        rs_on_grid = np.interp(lam, wl_log, rs_log)
        print()
        print("=== Qualitative comparison vs measured RS (not a fit) ===")
        print(f"{'lambda':>8} {'R_model':>10} {'RS_meas':>10}")
        for target in [350, 400, 450, 500, 550, 600, 650, 700, 750, 800, 830]:
            idx = np.argmin(np.abs(lam - target))
            print(f"{lam[idx]:8.0f} {result.R[idx]:10.4f} {rs_on_grid[idx]:10.4f}")

        corr = np.corrcoef(result.R, rs_on_grid)[0, 1]
        print(f"\nPearson correlation (model R vs measured RS, same wavelength grid): {corr:.3f}")
    else:
        print(f"\nskipped: needs the device logs (set OPTIQE_DEVICE_DATA); {log_path} not found")


if __name__ == "__main__":
    main()

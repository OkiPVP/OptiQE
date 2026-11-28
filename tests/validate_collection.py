"""
End-to-end validation of the merged IQE / collection-efficiency chain, with no
GUI involved:

    EQE .log --> RS column --> TMM thickness fit --> Tf(lambda)
             \\-> EQE column ---------------------> IQE = EQE / [(1-R-T)*Tf]
                                                        |
                             strong / weak / Urbach fits +

Run against the real device logs to check that (a) the reflectance fit converges
to a sensible absorber thickness, (b) Tf lands in a physical range, and (c) the
resulting fc(0) is bounded by 1, which the old EQE/(1-R-T) denominator did not
guarantee.

Usage:
    python tests/validate_collection.py [log_directory]
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

# The summary table prints unit strings such as nm⁻¹, and Python picks the
# console's own encoding for stdout, which on a Windows terminal is still cp1252.
# Without this the script dies on the header line in one shell and runs fine in
# another, which makes a green suite depend on where it was launched from.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np

from tmm.collection import analyze_device, compute_iqe
from tmm.fitting import ExperimentalData, FitConfig, run_fit
from tmm.io_utils import import_iqe_log_columns
from tmm.materials import MaterialDatabase
from tmm.stack import front_stack_transmission

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
# The measured devices are not distributed with the code. Point OPTIQE_DEVICE_DATA
# at the folder that holds kurt_fc/ and kurt_IQE/; without it the checks that
# need a measurement are skipped and say so.
DEVICE_DATA = Path(os.environ.get("OPTIQE_DEVICE_DATA", "")) if os.environ.get("OPTIQE_DEVICE_DATA") else None
DEFAULT_LOG_DIR = (DEVICE_DATA / "kurt_fc" / "iqe" / "new" if DEVICE_DATA
                   else Path(__file__).resolve().parent / "no_device_data")

# Same reference architecture as validate_stack.py. Adjust to match the devices
# whose logs are being analyzed.
MATERIALS = ["GlassSL10ppm", "ITOM", "Meo2PACZ", "FAPI_K", "PCBM (Gevaerts 2011)", "BCP (Liu 2005)", "AgC", "Air"]
THICKNESSES = np.array([0, 130, 3, 600, 20, 5, 80, 0], dtype=float)
ACTIVE_LAYER = 3
FIT_LAYER = 3
FIT_BOUNDS = [(300.0, 900.0)]
D_GLASS_MM = 1.1
LAM_MIN, LAM_MAX, LAM_STEP = 325.0, 850.0, 1.0


def analyze_log(path: Path, db: MaterialDatabase, lam: np.ndarray, n: np.ndarray):
    wl_log, cols = import_iqe_log_columns(str(path), ["EQE", "RS"])

    # keep only the wavelengths the model grid also covers
    mask = (wl_log >= lam.min()) & (wl_log <= lam.max())
    wl, eqe, rs = wl_log[mask], cols["EQE"][mask], cols["RS"][mask]
    if wl.size < 10:
        raise ValueError(f"{path.name}: only {wl.size} points overlap {lam.min():.0f}-{lam.max():.0f} nm")

    cfg = FitConfig(
        fit_layer_indices=[FIT_LAYER],
        bounds=FIT_BOUNDS,
        use_R=True,
        use_T=False,
        Rexp=ExperimentalData(lam=wl, values=rs),
    )
    fit = run_fit(
        THICKNESSES, n, lam, cfg,
        n0=1.0, is_front_glass=True, d_front_nm=D_GLASS_MM * 1e6,
    )

    fitted = THICKNESSES.copy()
    for idx, val in fit.fitted_thicknesses.items():
        fitted[idx] = val

    _, _, Tf_model = front_stack_transmission(
        n, fitted, lam, ACTIVE_LAYER,
        n0=1.0, is_front_glass=True, d_front_nm=D_GLASS_MM * 1e6,
    )
    Tf = np.interp(wl, lam, Tf_model)

    k = np.imag(db.nk(MATERIALS[ACTIVE_LAYER], wl))

    result = analyze_device(
        label=path.stem,
        wavelength_nm=wl,
        eqe=eqe,
        Tf=Tf,
        k_absorber=k,
        thickness_nm=float(fitted[ACTIVE_LAYER]),
        R_meas=rs,
        T_meas=None,  # opaque device: Ag back contact, T = 0
    )
    result.fitted_thicknesses = fit.fitted_thicknesses
    result.fit_cost = fit.cost
    result.fit_success = fit.success

    # the old denominator (1 - R - T, no Tf), for side-by-side comparison only
    iqe_old = compute_iqe(eqe, np.ones_like(Tf), R_meas=rs)
    return result, rs, iqe_old


def main():
    log_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_LOG_DIR
    logs = sorted(log_dir.glob("*.log"))
    if not logs:
        print(f"skipped: needs the device logs (set OPTIQE_DEVICE_DATA); no .log files in {log_dir}")
        return 0

    db = MaterialDatabase(str(DATA_DIR / "nk_optical_constants.xlsx"))
    db_min, db_max = db.range_nm()
    lam = np.arange(max(LAM_MIN, db_min), min(LAM_MAX, db_max) + LAM_STEP, LAM_STEP)
    n = db.stack_nk(MATERIALS, lam)

    print(f"Stack: {' / '.join(MATERIALS)}")
    print(f"Active layer: [{ACTIVE_LAYER}] {MATERIALS[ACTIVE_LAYER]}, "
          f"fitting layer [{FIT_LAYER}] to measured RS over {lam.min():.0f}-{lam.max():.0f} nm")
    print()

    rows = []
    for path in logs:
        try:
            result, rs, iqe_old = analyze_log(path, db, lam, n)
        except Exception as e:
            print(f"{path.name}: FAILED, {e}")
            continue

        d = result.thickness_nm
        print(f"--- {path.name} ---")
        print(f"  fit: success={result.fit_success} cost={result.fit_cost:.4g} "
              f"d({MATERIALS[FIT_LAYER]})={d:.1f} nm")
        print(f"  Tf : min={result.Tf.min():.3f} max={result.Tf.max():.3f} "
              f"mean={result.Tf.mean():.3f}")
        print(f"  IQE: max(new, (1-R-T)*Tf denom)={np.nanmax(result.iqe):.3f}  "
              f"max(old, 1-R-T denom)={np.nanmax(iqe_old):.3f}")
        s, w, u = result.strong, result.weak, result.urbach
        print(f"  strong: fc(0)={s.fc0:.4f} fc'(0)={s.fc_prime:.3e} nm^-1 R2={s.r2:.4f} "
              f"window={s.window_nm} n={s.n_points} {s.message}")
        print(f"  weak  : avg fc={w.slope_nm:.2f} nm R2={w.r2:.4f} window={w.window_cm1} "
              f"n={w.n_points} {w.message}")
        print(f"  Urbach: EU={u.EU_eV*1000:.1f} meV R2={u.r2:.4f} n={u.n_points} {u.message}")
        print(f"  verdict: {result.traffic_light}")
        print()
        rows.append(result.summary_row())

    if not rows:
        return 1

    print("=== SUMMARY ===")
    headers = list(rows[0].keys())
    widths = [max(len(h), *(len(f"{r[h]:.4g}" if isinstance(r[h], float) else str(r[h])) for r in rows))
              for h in headers]
    print("  ".join(h.ljust(w) for h, w in zip(headers, widths)))
    for r in rows:
        cells = [(f"{r[h]:.4g}" if isinstance(r[h], float) else str(r[h])).ljust(w)
                 for h, w in zip(headers, widths)]
        print("  ".join(cells))

    key = "fC(0) vs α⁻¹"
    fc0_values = [r[key] for r in rows if np.isfinite(r[key])]
    if fc0_values:
        over = [v for v in fc0_values if v > 1.0]
        print()
        print(f"fC(0) in [0,1] for {len(fc0_values) - len(over)}/{len(fc0_values)} devices"
              + (f", exceeding 1: {[round(v,3) for v in over]}" if over else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

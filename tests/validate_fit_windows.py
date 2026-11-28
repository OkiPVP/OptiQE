"""
Validation of the hand-set fit windows on the IQE analyses.

Why this is worth its own file
------------------------------
Three of the numbers this tool reports come from a straight line fitted over a
window the tool chooses for itself: fC(0) and fC'(0) from the strong-absorption
fit, the average collection length from the weak one, and the Urbach energy from
the sub-gap tail. The window is searched by residual standard error inside
physical bounds, which is the right default and is what every number published
from this tool so far has used.

Letting a user override it is useful and it is dangerous, and the danger is the
reason for these checks. On the bundled example device, moving the
strong-absorption window from 95-130 nm to 110-180 nm moves fC(0) from 0.951 to
0.921. That is a three per cent swing in the headline result, produced by a
control with no visible effect on anything else, so what has to be guaranteed is
that the override is exact and that it is announced:

  * a supplied range replaces the search rather than seeding it, so the points
    fitted are the points asked for and nothing else;
  * the window that comes back says where the fit actually sat;
  * the result says in words that it was set by hand;
  * asking for nothing still searches, so every existing caller is unaffected;
  * a range that cannot support a fit is refused with a reason, not silently
    widened or silently ignored.

Run: python tests/validate_fit_windows.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from tmm.collection import analyze_measurement
from tmm.example_device import (EXAMPLE_ACTIVE, EXAMPLE_GLASS_MM,
                                EXAMPLE_LAYERS, EXAMPLE_THICKNESSES,
                                build_example)
from tmm.materials import MaterialDatabase

_passes = 0
_failures: list[str] = []


def check(label, ok, detail=""):
    global _passes
    if ok:
        _passes += 1
        print(f"  PASS  {label:<62s} {detail}")
    else:
        _failures.append(label)
        print(f"  FAIL  {label:<62s} {detail}")


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print("=" * 74)
    print("hand-set fit windows")
    print("=" * 74)

    db = MaterialDatabase(str(ROOT / "data" / "nk_optical_constants.xlsx"))
    ex = build_example(db)
    n = db.stack_nk(EXAMPLE_LAYERS, ex.lam_nm)
    base = dict(label="Example", wavelength_nm=ex.lam_nm, eqe=ex.eqe,
                R_meas=ex.reflectance, n=n, lam=ex.lam_nm,
                base_thicknesses=np.array(EXAMPLE_THICKNESSES, float),
                active_layer=EXAMPLE_ACTIVE,
                k_absorber=n[:, EXAMPLE_ACTIVE].imag,
                n0=1.0, is_front_glass=True,
                d_front_nm=EXAMPLE_GLASS_MM * 1e6,
                use_modeled_T=True, mode="rt_tf")

    print("\n=== 1. Asking for nothing changes nothing ===")
    auto = analyze_measurement(**base)
    also_auto = analyze_measurement(**base, windows={})
    none_auto = analyze_measurement(**base, windows=None)
    check("an empty windows dict gives the automatic answer",
          auto.strong.fc0 == also_auto.strong.fc0
          and auto.urbach.EU_eV == also_auto.urbach.EU_eV,
          f"fC(0) {auto.strong.fc0:.6f}")
    check("and so does passing None",
          auto.strong.fc0 == none_auto.strong.fc0)
    check("the automatic window is reported and is not empty",
          auto.strong.window_nm is not None and auto.strong.n_points >= 5,
          f"{auto.strong.window_nm[0]:.1f}-{auto.strong.window_nm[1]:.1f} nm, "
          f"{auto.strong.n_points} points")

    print("\n=== 2. A supplied range is used exactly, and said so ===")
    lo, hi = 95.0, 130.0
    got = analyze_measurement(**base, windows={"strong": (lo, hi)}).strong
    check("the fitted window falls inside the range asked for",
          lo <= got.window_nm[0] and got.window_nm[1] <= hi,
          f"asked {lo:.0f}-{hi:.0f}, fitted "
          f"{got.window_nm[0]:.1f}-{got.window_nm[1]:.1f}")
    check("and the result says the window was set by hand",
          "by hand" in got.message, got.message)
    check("the range is not merely a starting point for the search",
          got.n_points >= 5 and got.window_nm[1] - got.window_nm[0] > 0.6 * (hi - lo),
          f"{got.n_points} points spanning "
          f"{got.window_nm[1] - got.window_nm[0]:.1f} nm of {hi - lo:.0f}")

    print("\n=== 3. The choice of window moves the published number ===")
    #
    # Not a defect: it is the fact the control exists to expose. If these two
    # ever agree to the fourth decimal the override has stopped working.
    narrow = analyze_measurement(**base, windows={"strong": (95.0, 130.0)}).strong
    wide = analyze_measurement(**base, windows={"strong": (110.0, 180.0)}).strong
    check("two different windows give two different fC(0)",
          abs(narrow.fc0 - wide.fc0) > 0.01,
          f"{narrow.fc0:.4f} against {wide.fc0:.4f}, "
          f"{abs(narrow.fc0 - wide.fc0) * 100:.1f}% apart")
    check("and both stay physical",
          0.0 <= narrow.fc0 <= 1.0 and 0.0 <= wide.fc0 <= 1.0)

    print("\n=== 4. One analysis at a time ===")
    only_weak = analyze_measurement(**base, windows={"weak": (10.0, 2000.0)})
    check("overriding the weak fit leaves the strong one automatic",
          only_weak.strong.fc0 == auto.strong.fc0,
          f"fC(0) still {only_weak.strong.fc0:.6f}")
    check("and the weak fit itself did change",
          only_weak.weak.window_cm1 != auto.weak.window_cm1
          or "by hand" in (only_weak.weak.message or ""),
          str(only_weak.weak.message))

    print("\n=== 5. A range that cannot work is refused with a reason ===")
    empty = analyze_measurement(**base, windows={"strong": (4000.0, 9000.0)}).strong
    check("a range with no points in it returns no fit",
          not np.isfinite(empty.fc0) or empty.window_nm is None,
          f"fc0 {empty.fc0}")
    check("and says how many points it found",
          "point" in empty.message.lower(), empty.message)
    # Above the absorption edge ln(IQE) is flat or falling in photon energy, so
    # there is no band tail there. A flat line gives a huge 1/slope rather than
    # an error, so the number is returned with the problem named, the way
    # weak_fit reports a collection efficiency above 1.
    above = analyze_measurement(**base, windows={"urbach": (300.0, 500.0)}).urbach
    check("an Urbach window above the edge is flagged as not a band tail",
          "not a band tail" in (above.message or ""), above.message[:80])
    check("and the flag names the reason rather than just the number",
          "above the absorption edge" in (above.message or ""), "")
    # 5.16: the example's noise is proportional to the signal, so its own tail at
    # 820-900 nm is a clean band tail. A falling ln(IQE) is built explicitly: the
    # EQE rises with wavelength there, i.e. falls with photon energy.
    lam_ex = np.asarray(ex.lam_nm, float)
    eqe_fall = np.array(ex.eqe, float)
    tail = lam_ex >= 820.0
    i0 = int(np.argmax(tail))
    eqe_fall[tail] = eqe_fall[i0] * (lam_ex[tail] / lam_ex[i0]) ** 20
    falling = analyze_measurement(**{**base, "eqe": eqe_fall},
                                  windows={"urbach": (820.0, 900.0)}).urbach
    check("a window giving a falling ln(IQE) is refused outright",
          not np.isfinite(falling.EU_eV) and "edge" in falling.message,
          falling.message[:80])

    print()
    if _failures:
        print(f"{len(_failures)} CHECK(S) FAILED: " + ", ".join(_failures))
        return 1
    print(f"ALL {_passes} CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

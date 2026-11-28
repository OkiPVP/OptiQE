"""
The weakly absorbed tail, read in two steps (5.6).

    1 - R - T = A_par + f_path * alpha * d      a line, intercept A_par > 0
    EQE       =         f_path * <fc> * alpha * d   a line through the origin

Until 5.5 the slope of IQE against alpha was divided by d and called <fc>, which puts
f_path into <fc> and, with an IQE divided by an absorptance that itself rises with
alpha, is not a line through the origin to begin with. This file builds a tail with
known f_path, A_par and <fc>, checks the fit gets all three back, and checks that
the old reading would not have.

Usage:
    python tests/validate_weak_decomposition.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

_passes = 0
_failures: list[str] = []


def check(label, ok, detail=""):
    global _passes
    if ok:
        _passes += 1
        print(f"  PASS  {label:<66s} {detail}")
    else:
        _failures.append(label)
        print(f"  FAIL  {label:<66s} {detail}")


from tmm.collection import (WEAK_REMEDY, weak_fit, weak_notes)

D_NM = 500.0
F_PATH, A_PAR, FC = 1.8, 0.12, 0.85
RNG = np.random.default_rng(56)


def tail(f_path=F_PATH, a_par=A_PAR, fc=FC, noise=2e-4, n=40):
    alpha = np.geomspace(20.0, 5000.0, n)                   # cm^-1, alpha*d <= 0.25
    a_act = f_path * alpha * D_NM * 1e-7
    absn = a_par + a_act + RNG.normal(0.0, noise, n)
    eqe = fc * a_act + RNG.normal(0.0, noise, n)
    return alpha, eqe, absn


def main() -> int:
    print("=" * 74)
    print("weak absorption in two steps")
    print("=" * 74)

    print("\n=== 1. A tail with known f_path, A_par and <fc> ===")
    alpha, eqe, absn = tail()
    w = weak_fit(alpha, eqe, absn, D_NM)
    check("a window is found", w.window_cm1 is not None and w.n_points >= 5,
          f"{w.window_cm1}, {w.n_points} points")
    check("f_path is the slope of 1 - R - T over d", abs(w.f_path - F_PATH) / F_PATH < 0.03,
          f"{w.f_path:.3f} against {F_PATH}")
    check("A_par is its intercept", abs(w.a_par - A_PAR) < 0.005,
          f"{w.a_par:.4f} against {A_PAR}")
    check("<fc> is the ratio of the two slopes", abs(w.mean_fc - FC) < 0.03,
          f"{w.mean_fc:.3f} against {FC}")
    old = w.slope_nm / D_NM
    check("and the old reading, slope / d, would have given f_path * <fc>",
          abs(old - F_PATH * FC) / (F_PATH * FC) < 0.03 and abs(old - FC) > 0.5,
          f"{old:.3f}, not {FC}")
    check("the EQE line goes through the origin", w.intercept == 0.0)
    check("nothing to warn about", not w.warnings and not weak_notes(w))
    check("the spread of the tied windows brackets <fc>",
          w.mean_fc_lo <= w.mean_fc <= w.mean_fc_hi,
          f"{w.mean_fc_lo:.3f} to {w.mean_fc_hi:.3f} over {w.n_windows} windows")

    print("\n=== 2. A negative A_par is reported, with what to do about it ===")
    neg = weak_fit(*tail(a_par=-0.03), D_NM)
    check("the intercept comes out negative", neg.a_par < 0, f"{neg.a_par:.4f}")
    check("and the fit says A_par has to be positive",
          any("A_par" in x and "positive" in x for x in neg.warnings), str(neg.warnings))
    check("the note carries the remedy, window or model",
          all(WEAK_REMEDY in n for n in weak_notes(neg)) and weak_notes(neg),
          WEAK_REMEDY[:40] + "...")
    check("the lines are still drawn so the cause can be seen",
          np.isfinite(neg.slope_nm) and np.isfinite(neg.abs_slope_nm))

    print("\n=== 3. A slope that is not positive is reported ===")
    alpha, eqe, absn = tail()
    falling = weak_fit(alpha, eqe, 0.5 - 0.5 * absn / absn.max(), D_NM,
                       window=(20.0, 5000.0))
    check("1 - R - T falling with alpha: no f_path, no <fc>",
          not np.isfinite(falling.mean_fc) and falling.abs_slope_nm < 0,
          f"slope {falling.abs_slope_nm:.3g} nm")
    check("and the warning says the slope is not positive",
          any("slope of 1 - R - T" in x and "not positive" in x for x in falling.warnings),
          str(falling.warnings))

    print("\n=== 4. A window typed by hand is used, and refused when too short ===")
    alpha, eqe, absn = tail()
    hand = weak_fit(alpha, eqe, absn, D_NM, window=(100.0, 2000.0))
    check("the window is the one typed", hand.window_cm1[0] >= 100.0 - 1e-6
          and hand.window_cm1[1] <= 2000.0 + 1e-6 and "by hand" in hand.message,
          f"{hand.window_cm1}")
    check("and gives the same <fc>", abs(hand.mean_fc - FC) < 0.03, f"{hand.mean_fc:.3f}")
    short = weak_fit(alpha, eqe, absn, D_NM, window=(100.0, 110.0))
    check("two points are not a fit", not np.isfinite(short.slope_nm), short.message[:60])

    print("\n=== 5. On the bundled device, whichever IQE method is chosen ===")
    from tmm.collection import analyze_measurement
    from tmm.example_device import (EXAMPLE_ACTIVE, EXAMPLE_GLASS_MM, EXAMPLE_LAYERS,
                                    EXAMPLE_THICKNESSES, build_example)
    from tmm.materials import MaterialDatabase

    db = MaterialDatabase(str(ROOT / "data" / "nk_optical_constants.xlsx"))
    ex = build_example(db)
    n = db.stack_nk(EXAMPLE_LAYERS, ex.lam_nm)
    base = dict(label="Example", wavelength_nm=ex.lam_nm, eqe=ex.eqe,
                R_meas=ex.reflectance, n=n, lam=ex.lam_nm,
                base_thicknesses=np.array(EXAMPLE_THICKNESSES, float),
                active_layer=EXAMPLE_ACTIVE, k_absorber=n[:, EXAMPLE_ACTIVE].imag,
                n0=1.0, is_front_glass=True, d_front_nm=EXAMPLE_GLASS_MM * 1e6,
                use_modeled_T=True)
    results = {m: analyze_measurement(**base, mode=m) for m in ("rt_apar", "rt_tf", "rt")}
    r = results["rt_apar"]
    w = r.weak
    modelled = float(np.mean(r.A_par[(r.alpha_cm1 >= w.window_cm1[0])
                                     & (r.alpha_cm1 <= w.window_cm1[1])]))
    check("f_path is above 1, as a stack with a back reflector gives",
          1.0 < w.f_path < 3.0, f"{w.f_path:.2f}")
    check("A_par is positive and near the TMM's own parasitic absorptance",
          0.0 < w.a_par and abs(w.a_par - modelled) < 0.03,
          f"{w.a_par:.3f} against modeled {modelled:.3f}")
    check("<fC> is a collection efficiency", 0.8 < w.mean_fc < 1.1, f"{w.mean_fc:.3f}")
    check("the result does not depend on the IQE method, it uses EQE and 1 - R - T",
          all(results[m].weak.mean_fc == w.mean_fc and results[m].weak.f_path == w.f_path
              for m in results))
    check("the summary row carries f_path and A_par",
          r.summary_row()["f_path"] == w.f_path and r.summary_row()["A_par low α"] == w.a_par)

    print("\n=== 6. The panels ===")
    import PySide6.QtWidgets                              # noqa: F401  before matplotlib
    from gui.plot_canvas import CollectionPlot

    c = CollectionPlot()
    c.plot([r])
    # 5.16: the two fixed zoom panels are gone, five remain in two rows
    check("five panels, one of them for 1 - R - T",
          len(c._all_axes) == 5 and c.ax_abs in c.fig.axes, str(len(c._all_axes)))
    check("1 - R - T and EQE share the alpha axis", c.ax_weak.get_shared_x_axes().joined(
        c.ax_abs, c.ax_weak))
    xlim = c.ax_abs.get_xlim()
    check("the alpha axis starts at the origin, where A_par is read", xlim[0] == 0.0,
          f"{xlim[0]:.0f} to {xlim[1]:.0f}")
    lo_y, hi_y = c.ax_abs.get_ylim()
    check("A_par is inside the 1 - R - T panel", lo_y <= w.a_par <= hi_y,
          f"{w.a_par:.3f} in {lo_y:.2f} to {hi_y:.2f}")
    texts = " ".join(t.get_text() for t in c.ax_abs.texts)
    check("it prints f_path and A_par for the device", "0.1" in texts and "=" in texts,
          texts[:60])

    bad = analyze_measurement(**base, mode="rt_apar", windows={"weak": (1500.0, 5000.0)})
    bad.weak.warnings = ["the intercept of 1 - R - T against α, the mean parasitic "
                         "absorptance A_par, is -0.02 and has to be positive"]
    c2 = CollectionPlot()
    c2.plot([bad])
    flagged = [" ".join(t.get_text().split()) for t in c2.ax_abs.texts
               if "positive" in t.get_text()]
    check("a warning is written on the panel with its remedy",
          flagged and "Change the fit window" in flagged[0], (flagged or [""])[0][:50])

    print()
    if _failures:
        print(f"{len(_failures)} CHECK(S) FAILED: " + ", ".join(_failures))
        return 1
    print(f"ALL {_passes} CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

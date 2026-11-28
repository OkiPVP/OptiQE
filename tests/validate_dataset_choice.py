"""
Validation of the dataset-choice comparison.

The feature answers the companion paper's own question: what is the choice of
optical constants for one layer worth, in photocurrent? That makes it a claim
about physics rather than about an interface, so it gets checked like one.

The trap it has to stay clear of is silence. `run_tmm` fills the per-layer
absorptances while it walks the internal field, so a solve with
compute_profile=False returns zero absorptance for every interior layer and
every photocurrent here would come back 0.000 with no error raised. That is how
this module was first written, and the check below is what would have caught it.

Usage:
    python tests/validate_dataset_choice.py
"""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np

from tmm.dataset_choice import (base_material, candidates_for,
                                compare_datasets, spread_of)
from tmm.materials import MaterialDatabase
from tmm.photocurrent import flux_on_grid, load_am15

_passes = 0
_failures = []


def check(label, ok, detail=""):
    global _passes
    if ok:
        _passes += 1
        print(f"  PASS  {label:<62s} {detail}")
    else:
        _failures.append(label)
        print(f"  FAIL  {label:<62s} {detail}")


LAYERS = ["Glass [soda-lime, 10 ppm Fe] (Vogt 2016)", "ITO (Minenkov 2024)", "Meo2PACZ",
          "MAPbI₃ [1.61] (Haddad 2020)", "PCBM (Haddad 2020)", "BCP (Liu 2005)",
          "Ag (Ciesielski 2017)", "Air"]
THICK = [0, 124, 10, 600, 30, 8, 100, 0]
ACTIVE = 3


def main() -> int:
    db = MaterialDatabase(str(ROOT / "data" / "nk_optical_constants.xlsx"))
    lam = np.arange(325.0, 850.0 + 1.0, 1.0)
    wl, irr = load_am15(str(ROOT / "data" / "AM15.xls"))
    flux = flux_on_grid(wl, irr, lam)
    kw = dict(n0=1.0, is_front_glass=True, d_front_nm=1.1e6)

    print("=== 1. Which datasets count as alternatives ===")
    check("the band gap tag and the author are stripped",
          base_material("MAPbI₃ [1.62] (Leguy 2015)") == "MAPbI₃",
          base_material("MAPbI₃ [1.62] (Leguy 2015)"))
    check("a trailing vendor digit is not part of the identity",
          base_material("PCBM (Gevaerts 2011)") == base_material("PCBM (Chen 2015)") == "PCBM")
    check("two different materials are not confused",
          base_material("MAPbBr₃ crystal [2.29] (McCleese 2024)") != "MAPbI₃")
    mapi = candidates_for(db, LAYERS[ACTIVE])
    check("every MAPbI₃ determination is offered", len(mapi) >= 4, f"{len(mapi)} found")
    check("and the current one is listed first", mapi[0] == LAYERS[ACTIVE], mapi[0])

    print("\n=== 2. The numbers are real, not silent zeros ===")
    res = compare_datasets(db, LAYERS, THICK, lam, flux, ACTIVE, ACTIVE,
                           solve_kwargs=kw)
    check("every candidate returns a photocurrent", len(res) == len(mapi),
          f"{len(res)} of {len(mapi)}")
    check("and none of them is zero, which is how a lost profile would look",
          all(r.jsc_absorber > 1.0 for r in res),
          f"min {min(r.jsc_absorber for r in res):.3f} mA/cm²")
    check("a 600 nm perovskite absorbs a plausible current",
          all(10.0 < r.jsc_absorber < 30.0 for r in res),
          f"{min(r.jsc_absorber for r in res):.1f} to "
          f"{max(r.jsc_absorber for r in res):.1f} mA/cm²")

    # The one that cannot be wrong: the current dataset has to reproduce a
    # straight solve of the same stack, or the comparison is against something
    # other than what the user is looking at.
    from tmm.stack import run_tmm
    from tmm.photocurrent import jsc_mA_cm2
    direct = run_tmm(db.stack_nk(LAYERS, lam), np.array(THICK, float), lam,
                     compute_profile=True, **kw)
    direct_jsc = jsc_mA_cm2(direct.layer_absorbance[ACTIVE], flux, lam)
    current = next(r for r in res if r.is_current)
    check("the current row reproduces a direct solve of the same stack",
          abs(current.jsc_absorber - direct_jsc) < 1e-9,
          f"{current.jsc_absorber:.6f} against {direct_jsc:.6f}")
    check("and its own delta is exactly zero", current.delta == 0.0)

    print("\n=== 3. The result the companion paper argues for ===")
    by_name = {r.material: r for r in res}
    clean = [r for r in res if r.sub_gap == "Clean"]
    flooring = [r for r in res if r.sub_gap in ("Floor", "Severe")
                and r.covers_range]
    check("at least two determinations grade Clean", len(clean) >= 2,
          ", ".join(r.material for r in clean))
    if len(clean) >= 3:
        # This used to assert that every Clean determination agreed within 0.5
        # mA/cm2. That was true of the datasets in the library at the time and
        # stopped being true when MAPbI3 [1.63] (Imran 2018) arrived: it grades
        # Clean on the sub-gap axis and Excellent on Kramers-Kronig, and
        # predicts 2.0 mA/cm2 less current than the other three, which agree
        # among themselves to 0.32.
        #
        # Loosening the threshold would have thrown the result away. What is
        # asserted instead is the two-part statement the counterexample makes
        # true: the Clean determinations mostly cluster, and a Clean grade on
        # its own still does not settle a photocurrent. Nothing in the status
        # field separates them either, so this is not a provenance check in
        # disguise: Manzoor, Haddad and Imran are all marked declared.
        js = sorted(r.jsc_absorber for r in clean)
        tightest = min(js[i + 2] - js[i] for i in range(len(js) - 2))
        check("most Clean determinations cluster tightly", tightest < 0.5,
              f"the closest three agree to {tightest:.3f} mA/cm²")
        spread_clean = js[-1] - js[0]
        check("but a Clean grade alone does not settle the photocurrent",
              spread_clean > 1.0,
              f"{len(clean)} Clean datasets span {spread_clean:.3f} mA/cm², "
              f"{100 * spread_clean / js[-1]:.1f}% of the largest")
    if flooring and clean:
        worst = max(flooring, key=lambda r: r.jsc_absorber)
        best_clean = max(clean, key=lambda r: r.jsc_absorber)
        check("a flooring dataset collects more than any Clean one",
              worst.jsc_absorber > best_clean.jsc_absorber,
              f"{worst.material} {worst.jsc_absorber:.3f} against "
              f"{best_clean.jsc_absorber:.3f}")

    # The manuscript's number comes from the workbook it was computed on, kept
    # for exactly this: MAPbI3 (Ball 2015) left the live one in 5.4.7.
    pinned = ROOT / "paper" / "survey_workbook_5.4.6.xlsx"
    if not pinned.exists():
        print("  skipped: paper/survey_workbook_5.4.6.xlsx is not distributed")
    else:
        pdb = MaterialDatabase(str(pinned))
        pres = compare_datasets(pdb, LAYERS, THICK, lam, flux, ACTIVE, ACTIVE,
                                solve_kwargs=kw)
        pby = {r.material: r for r in pres}
        ball = pby.get("MAPbI₃ (Ball 2015)")
        phillips = pby.get("MAPbI₃ [1.59] (Phillips 2015)")
        check("and it still holds both datasets the comparison names",
              ball is not None and phillips is not None)
        if ball and phillips:
            pct = 100.0 * (ball.jsc_absorber - phillips.jsc_absorber) / phillips.jsc_absorber
            check("Ball against Phillips reproduces the 8% the manuscript quotes",
                  7.0 <= pct <= 9.5, f"{pct:.1f}%")

    print("\n=== 4. Coverage is reported, not hidden ===")
    leguy = by_name.get("MAPbI₃ [1.62] (Leguy 2015)")
    if leguy:
        check("a dataset that stops short of the range is marked",
              not leguy.covers_range,
              f"covers {leguy.coverage[0]:.0f}-{leguy.coverage[1]:.0f} nm")
    check("one that covers it is not marked",
          current.covers_range,
          f"covers {current.coverage[0]:.0f}-{current.coverage[1]:.0f} nm")

    print("\n=== 5. A parasitic layer can be varied too ===")
    para = compare_datasets(db, LAYERS, THICK, lam, flux, ACTIVE, 1,
                            solve_kwargs=kw)
    check("the electrode offers several datasets", len(para) >= 4, f"{len(para)}")
    check("and varying it still reports the absorber's current",
          all(r.jsc_absorber > 1.0 for r in para))
    s = spread_of(para)
    # Until 5.4.6 the electrode's spread was also smaller than the absorber's.
    # With MAPbI3 (Ball 2015) removed in 5.4.7 and the ITO shelf now holding
    # traced and commercial films, the ITO choice spans more photocurrent than
    # the MAPbI3 one: that is a finding about the library, reported, not a law.
    check("the electrode choice is worth something",
          s["range"] > 0.1,
          f"{s['range']:.3f} mA/cm², against {spread_of(res)['range']:.3f} for the absorber")

    print("\n=== 6. The worked example recovers the answer it was built from ===")
    from tmm.collection import analyze_measurement
    from tmm.example_device import (EXAMPLE_ACTIVE, EXAMPLE_GLASS_MM,
                                    EXAMPLE_LAYERS, EXAMPLE_THICKNESSES,
                                    build_example)
    ex = build_example(db)
    check("the example looks like a measurement, not a flat line",
          0.5 < ex.eqe.max() < 1.0 and ex.eqe.min() >= 0.0,
          f"EQE {ex.eqe.min():.3f} to {ex.eqe.max():.3f}")
    check("and carries a plausible reflectance",
          0.0 < ex.reflectance.min() < 0.3,
          f"R {ex.reflectance.min():.3f} to {ex.reflectance.max():.3f}")
    n_ex = db.stack_nk(EXAMPLE_LAYERS, ex.lam_nm)
    got = analyze_measurement(
        "Example", ex.lam_nm, ex.eqe, ex.reflectance,
        n=n_ex, lam=ex.lam_nm,
        base_thicknesses=np.array(EXAMPLE_THICKNESSES, float),
        active_layer=EXAMPLE_ACTIVE, k_absorber=n_ex[:, EXAMPLE_ACTIVE].imag,
        n0=1.0, is_front_glass=True, d_front_nm=EXAMPLE_GLASS_MM * 1e6,
        use_modeled_T=True, mode="rt_tf").strong
    err = abs(got.fc0 - ex.true_fc0)
    check("the extracted fC(0) is close to the value imposed",
          err < 0.05, f"got {got.fc0:.4f}, true {ex.true_fc0:.2f}, off by {err:.4f}")
    band = got.fc0_se + getattr(got, "fc0_syst", 0.0)
    check("and the true value falls inside the uncertainty reported",
          err <= band,
          f"off by {err:.4f} against a band of {band:.4f}")

    print()
    if _failures:
        print(f"{len(_failures)} CHECK(S) FAILED: " + ", ".join(_failures))
        return 1
    print(f"ALL {_passes} CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

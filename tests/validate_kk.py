"""
Validation of the Kramers-Kronig module, in two parts:

  1. Lorentz oscillator benchmark. A single-oscillator dielectric function has
     closed-form n and k, so the transform can be checked against exact values.
     This reproduces the standalone tool's self-test and pins the accuracy of
     each direction.

  2. Kramers-Kronig consistency of the bundled nk database. Every material's
     tabulated n is compared against the transform of its own k. A dataset whose
     two constants were measured or fitted independently should satisfy the
     relation; a large residual means the pair is not physically consistent, and
     every R, T and Tf computed from that material inherits the error.

Part 2 is a screening tool, not a verdict. Over a finite window the method itself
contributes error, worst for materials whose absorption features sit outside the
tabulated range.

Usage:
    python tests/validate_kk.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np

from tmm.kramers_kronig import (
    k_from_n, n_from_k, omega_to_wavelength_nm, transform, wavelength_nm_to_omega,
)
from tmm.materials import MaterialDatabase

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def lorentz_benchmark():
    """Closed-form n, k for a single Lorentz oscillator."""
    w0, wp, gamma = 4.0e15, 2.0e15, 3.0e14

    def lorentz_n_k(w):
        eps = 1 + wp ** 2 / (w0 ** 2 - w ** 2 - 1j * gamma * w)
        N = np.sqrt(eps)
        return N.real, N.imag

    w = np.linspace(1.0e15, 8.0e15, 800)
    lam = omega_to_wavelength_nm(w)
    n_true, k_true = lorentz_n_k(w)

    print("=== 1. Lorentz oscillator benchmark ===")

    lam_out, n_rec = n_from_k(lam, k_true, trim_edge_points=3)
    n_ref = lorentz_n_k(wavelength_nm_to_omega(lam_out))[0]
    err_n = np.abs(n_rec - n_ref)
    print(f"  k -> n : mean err {err_n.mean():.5f}   max err {err_n.max():.4f}")

    lam_out2, k_rec = k_from_n(lam, n_true, trim_edge_points=3)
    k_ref = lorentz_n_k(wavelength_nm_to_omega(lam_out2))[1]
    err_k = np.abs(k_rec - k_ref)
    print(f"  n -> k : mean err {err_k.mean():.5f}   max err {err_k.max():.4f}")
    print(f"  ratio  : n->k is {err_k.mean()/err_n.mean():.0f}x worse, as expected")

    ok = err_n.mean() < 0.01
    print("  " + ("PASS" if ok else "FAIL: k->n mean error higher than expected"))
    return ok


ANCHOR_NM = 950.0


def database_consistency():
    """
    Transform each material's tabulated k and compare against its tabulated n,
    both unanchored and anchored at ANCHOR_NM. The gap between the two columns is
    the truncation offset that the singly-subtractive form removes.
    """
    db = MaterialDatabase(str(DATA_DIR / "nk_optical_constants.xlsx"))
    lam = db.wavelength
    print()
    print(f"=== 2. Kramers-Kronig consistency, {len(db.names)} materials, "
          f"{lam.min():.0f}-{lam.max():.0f} nm ===")
    print(f"  {'material':<26} {'RMSE plain':>11} {'anchored':>10} {'anch central':>13} {'max k':>10}")

    rows = []
    for name in db.names:
        nk = db.nk(name, lam)
        k, n = np.imag(nk), np.real(nk)
        try:
            plain = transform(lam, k, "k->n", trim_edge_points=2, reference=n)
            anchored = transform(lam, k, "k->n", trim_edge_points=2, reference=n,
                                 anchor_lambda_nm=ANCHOR_NM,
                                 anchor_n=float(np.interp(ANCHOR_NM, lam, n)))
        except Exception as e:
            print(f"  {name:<26} FAILED: {e}")
            continue
        rows.append((name, plain.rmse, anchored.rmse, anchored.rmse_central, float(np.max(k))))

    for name, rmse_plain, rmse_anchored, rmse_central, max_k in sorted(rows, key=lambda r: -r[3]):
        flag = "   <-- check this dataset" if rmse_central > 0.25 or max_k > 10 else ""
        print(f"  {name:<26} {rmse_plain:11.4f} {rmse_anchored:10.4f} {rmse_central:13.4f} {max_k:10.4f}{flag}")

    print()
    print("  Anchoring removes the constant offset left by the spectral weight outside the")
    print("  measured window. What remains is the dispersion mismatch, which is the part a")
    print("  finite measurement can actually judge. Metals stay poor because their response")
    print("  is dominated by free carriers far into the infrared. Read this as a ranking of")
    print("  which datasets to scrutinize, not as a pass/fail per material.")
    return True


def grading():
    """
    The graded verdict that reaches the workbook and the stack table.

    Part 2 above ranks; this decides, so it needs cases whose answer is known
    independently of the code being tested. A Lorentz oscillator satisfies the
    relation exactly, so it must come out Consistent. A pair whose n has been
    given dispersion its k does not imply must come out worse, and the
    distortion has to be something the fitted background cannot absorb: a term
    in 1, lambda^2 or 1/lambda^2 would be removed by construction and would
    prove nothing. And the two kinds of column the method cannot judge must be
    refused rather than scored.
    """
    from tmm.nk_quality import GRADES, grade_for, kk_consistency

    w0, wp, gamma = 4.0e15, 2.0e15, 3.0e14
    w = np.linspace(1.0e15, 8.0e15, 800)
    lam = omega_to_wavelength_nm(w)
    eps = 1 + wp ** 2 / (w0 ** 2 - w ** 2 - 1j * gamma * w)
    N = np.sqrt(eps)
    n_true, k_true = N.real, N.imag

    print()
    print("=== 3. The graded verdict ===")
    ok = True

    exact = kk_consistency(lam, n_true, k_true)
    print(f"  exact Lorentz pair            {exact.label()}")
    ok &= exact.graded and exact.grade == "Consistent"

    # a Gaussian bump on n, 2% of its mean, narrow enough that no smooth
    # background can follow it
    centre = 0.5 * (lam.min() + lam.max())
    bump = 0.02 * n_true.mean() * np.exp(-((lam - centre) / (0.05 * centre)) ** 2)
    distorted = kk_consistency(lam, n_true + bump, k_true)
    print(f"  the same, n given a 2% bump   {distorted.label()}")
    ok &= distorted.graded and distorted.error_pct > exact.error_pct
    # since 5.4.11 the verdict reads the local residual. A 2% bump raises it and
    # is still passed; one of 20% (0.2 in n, the size the negative controls of
    # tools/make_kk_controls.py detect) must be failed
    ok &= distorted.local_pct > exact.local_pct
    big = kk_consistency(lam, n_true + 10.0 * bump, k_true)
    print(f"  the same, n given a 20% bump  {big.label()}")
    ok &= big.graded and big.grade == "Inconsistent"

    # a term the background is meant to absorb must NOT be punished
    absorbed = kk_consistency(lam, n_true + 0.3 * (lam / 1000.0) ** 2, k_true)
    print(f"  the same, n given a lambda^2  {absorbed.label()}")
    ok &= absorbed.graded and abs(absorbed.error_pct - exact.error_pct) < 0.05

    transparent = kk_consistency(lam, np.full_like(lam, 1.8), np.zeros_like(lam))
    print(f"  n = 1.8, k = 0                {transparent.label()}  [{transparent.note}]")
    ok &= (not transparent.graded) and "k is zero" in transparent.note

    # a Drude metal: eps_1 < 0 across the window, which is the screen
    wp_m, gamma_m = 1.3e16, 1.0e14
    eps_m = 1 - wp_m ** 2 / (w ** 2 + 1j * gamma_m * w)
    Nm = np.sqrt(eps_m)
    metal = kk_consistency(lam, Nm.real, Nm.imag)
    print(f"  a Drude metal                 {metal.label()}  [{metal.note[:44]}]")
    ok &= (not metal.graded) and "metallic" in metal.note

    # one limit since 5.4.11, the 95th percentile of the local residual over
    # the 49 exactly causal Palm columns: 4.7% with the series background,
    # 2.0% with the two poles of 5.4.12, 1.5% on the 47 valid columns of 5.4.13
    edges = [(0.0, "Consistent"), (1.5, "Consistent"), (1.51, "Inconsistent"),
             (1e6, "Inconsistent")]
    bad = [(e, grade_for(e), want) for e, want in edges if grade_for(e) != want]
    print(f"  band edges                    {'all correct' if not bad else bad}")
    ok &= not bad
    ok &= [name for name, _ in GRADES] == ["Consistent", "Inconsistent"]

    print("  " + ("PASS" if ok else "FAIL: the grading did not behave as specified"))
    return ok


def sub_gap():
    """
    The second axis: how far absorption falls below the material's own edge.

    Kramers-Kronig is close to blind to a baseline added to k, so this needs its
    own cases. Built from a Lorentz oscillator, whose tail falls away cleanly,
    with a floor added to it: the pair stays self-consistent and the floor has to
    be caught anyway.
    """
    from tmm.nk_quality import (floor_grade_for,
                                kk_consistency, sub_gap_floor, worst_of)

    # A narrow oscillator over a wide window, so its own tail really is clean:
    # a broad one only falls three decades inside 1200 nm and the contrast with
    # a floored copy would be too small to prove anything.
    # 800 points, the grader's own resolution (1.75 nm). At 700 the 0.026 eV
    # line spans three grid steps and the transform's discretization alone
    # scores 1.6%, above the 1.5% limit of 5.4.13: an exact pair read as
    # Inconsistent because the grid, not the data, cannot follow it.
    lam = np.linspace(400.0, 1800.0, 800)
    w = wavelength_nm_to_omega(lam)
    w0, wp, gamma = 3.6e15, 1.6e15, 4.0e13
    eps = 1 + wp ** 2 / (w0 ** 2 - w ** 2 - 1j * gamma * w)
    N = np.sqrt(eps)
    n_true, k_true = N.real, N.imag

    print()
    print("=== 5. The sub-gap floor ===")
    ok = True

    clean = sub_gap_floor(lam, k_true)
    print(f"  a Lorentz tail                 {clean.label()}")
    ok &= clean.graded and clean.grade == "Clean"

    # a flat baseline in k, the defect this exists to find
    floor_k_val = 0.02
    floored = sub_gap_floor(lam, k_true + floor_k_val)
    print(f"  the same, k given a flat floor {floored.label()}")
    ok &= (floored.graded and floored.grade == "Floor"
           and floored.decades < clean.decades - 1.5)

    # and it must survive Kramers-Kronig, which is the whole point
    kk_clean = kk_consistency(lam, n_true, k_true)
    kk_floored = kk_consistency(lam, n_true, k_true + floor_k_val)
    print(f"  Kramers-Kronig on both         {kk_clean.grade} -> {kk_floored.grade}")
    ok &= kk_floored.graded and kk_floored.grade == "Consistent"
    check_worst = worst_of(kk_floored, floored)
    print(f"  the combined verdict shows     {check_worst.grade}")
    ok &= check_worst.grade == floored.grade

    # a transparent material has no edge to fall from and must be refused
    glass = sub_gap_floor(lam, np.full_like(lam, 1e-8))
    print(f"  a transparent material         {glass.label()}  [{glass.note[:44]}]")
    ok &= (not glass.graded) and "transparent" in glass.note

    # free carriers climbing to the red are absorption, not a floor
    rising = k_true + 1e-4 * (lam / 400.0) ** 6
    upturn = sub_gap_floor(lam, rising)
    print(f"  absorption rising to the red   {upturn.label()}  [{upturn.note[:40]}]")
    ok &= (not upturn.graded) and "free carriers" in upturn.note

    # a tail that falls to zero and absorbs again is noise about zero, and the
    # depth it reaches is where it was clipped: refused since 4.82
    crossing = k_true.copy()
    crossing[(lam > 1000) & (lam < 1200)] = 0.0
    crossing[lam >= 1200] = np.maximum(crossing[lam >= 1200], 2e-4)
    crossed = sub_gap_floor(lam, crossing)
    print(f"  a tail that crosses zero        {crossed.label()}  [{crossed.note[:40]}]")
    ok &= (not crossed.graded) and "crosses zero" in crossed.note

    # but a tail that reaches zero and stays there is a tail, and is graded
    settled = k_true.copy()
    settled[lam > 1000] = 0.0
    kept = sub_gap_floor(lam, settled)
    print(f"  one that reaches zero and stays {kept.label()}")
    ok &= kept.graded

    edges = [(6.0, "Clean"), (4.5, "Clean"), (4.4, "Slight"), (3.0, "Slight"),
             (2.9, "Floor"), (2.0, "Floor"), (1.9, "Severe"), (0.0, "Severe")]
    bad = [(d, floor_grade_for(d), want) for d, want in edges
           if floor_grade_for(d) != want]
    print(f"  band edges                     {'all correct' if not bad else bad}")
    ok &= not bad
    print("  " + ("PASS" if ok else "FAIL: the sub-gap check did not behave as specified"))
    return ok


def unresolved():
    """
    The third axis: k that is zero with absorption on both sides of it.

    Added in 4.81, on a plot of three indium tin oxides where two of them fell
    to the bottom of a logarithmic axis across the visible and climbed back out
    in the infrared. Neither of the other two checks sees it, which is the
    reason it exists: the transform integrates k over the whole window and a
    band of zeros barely moves it, and the sub-gap floor reads the tail past the
    edge rather than the middle of the range. Both columns grade well.
    """
    from tmm.nk_quality import ABSORPTION_FLOOR_CM1, unresolved_k

    lam = np.linspace(300.0, 1200.0, 901)
    k = 0.05 * np.exp(-(lam - 400.0) / 250.0) + 1e-3

    print()
    print("=== 6. Bands where k is zero between absorbing points ===")
    ok = True

    clean = unresolved_k(lam, k)
    print(f"  a column with no holes         {clean.grade}")
    ok &= clean.clean and clean.label() == ""

    holed = k.copy()
    holed[(lam >= 600.0) & (lam <= 900.0)] = 0.0
    hole = unresolved_k(lam, holed)
    print(f"  a 300 nm hole in the middle    {hole.grade}: {hole.label()}")
    ok &= (hole.grade == "Unresolved" and len(hole.bands) == 1
           and abs(hole.widest_nm - 300.0) <= 2.0)

    small = k.copy()
    small[(lam >= 600.0) & (lam <= 630.0)] = 0.0
    print(f"  a 30 nm one                    {unresolved_k(lam, small).grade}")
    ok &= unresolved_k(lam, small).grade == "Patchy"

    speck = k.copy()
    speck[500] = 0.0
    print(f"  a single zero from noise       {unresolved_k(lam, speck).grade}")
    ok &= unresolved_k(lam, speck).clean

    tail = k.copy()
    tail[lam >= 1000.0] = 0.0
    print(f"  a zero tail, which is the range ending  "
          f"{unresolved_k(lam, tail).grade}")
    ok &= unresolved_k(lam, tail).clean

    # the 4.22 floor rule, which zeroes k below 0.1 /cm: its holes are not this
    floor_k = ABSORPTION_FLOOR_CM1 * lam * 1e-7 / (4.0 * np.pi)
    glassy = floor_k * 1.2
    glassy[(lam >= 500.0) & (lam <= 800.0)] = 0.0
    print(f"  a hole at the absorption floor {unresolved_k(lam, glassy).grade}")
    ok &= unresolved_k(lam, glassy).clean

    live = MaterialDatabase(str(DATA_DIR / "nk_optical_constants.xlsx"))
    left = [n for n in live.names if not live.unresolved_k(n).clean]
    print(f"  the shipped workbook           {len(left)} of {len(live.names)} "
          f"columns flagged")
    # 5.4.7 filled every band (tools/fill_zero_bands.py), so the detector is
    # checked on the workbook 5.4.6 shipped, which the manuscripts describe
    ok &= not left

    snap_path = DATA_DIR.parent / "paper" / "survey_workbook_5.4.6.xlsx"
    if not snap_path.exists():
        print("  skipped: paper/survey_workbook_5.4.6.xlsx is not distributed")
    else:
        db = MaterialDatabase(str(snap_path))
        flagged = {n: db.unresolved_k(n) for n in db.names
                   if not db.unresolved_k(n).clean}
        print(f"  the 5.4.6 workbook             {len(flagged)} of {len(db.names)} "
              f"columns flagged")
        ok &= 5 <= len(flagged) <= 40

        ito = db.unresolved_k("ITO top (Manzoor 2018)")
        a, b, _ = ito.bands[0]
        print(f"  the column that started it     {ito.grade}, {a:.0f} to {b:.0f} nm")
        ok &= ito.grade == "Unresolved" and 400 <= a <= 410 and 1040 <= b <= 1060
        print(f"  and it passes both older checks {db.kk_quality('ITO top (Manzoor 2018)').grade}"
              f" / {db.sub_gap_quality('ITO top (Manzoor 2018)').grade}")
        ok &= db.kk_quality("ITO top (Manzoor 2018)").graded

        for name in ("Glass [soda-lime, clear] (Rubin 1985)",
                     "Silicone Silgel 612 (McIntosh 2009)"):
            quiet = db.unresolved_k(name).clean
            print(f"  {name[:38]:38} {'not flagged' if quiet else 'FLAGGED'}")
            ok &= quiet

    print("  " + ("PASS" if ok else "FAIL: the unresolved-k check did not behave "
                                    "as specified"))
    return ok


def workbook_column():
    """Every material in the shipped workbook carries a stored verdict."""
    from tmm.sources import load

    book = DATA_DIR / "nk_optical_constants.xlsx"
    if not book.exists():
        print("\n=== 4. The stored column ===\n  workbook not found, skipped")
        return True
    db = MaterialDatabase(str(book))
    src = load(str(book))
    print()
    print("=== 4. The stored column ===")
    missing = [m for m in db.names
               if not getattr(src.get(m), "kk", "")
               or not getattr(src.get(m), "sub_gap", "")]
    print(f"  {len(db.names) - len(missing)} of {len(db.names)} materials carry a "
          f"Kramers-Kronig verdict")
    # the stored string and the live computation must agree, or the sheet is
    # telling a different story from the stack table
    drift = []
    for name in db.names[:12]:
        stored = getattr(src.get(name), "kk", "").split(" (")[0]
        live = db.kk_quality(name).grade or "n/a"
        if stored != live:
            drift.append((name, stored, live))
    print(f"  the first 12 agree with a live recomputation: "
          f"{'yes' if not drift else drift}")
    ok = not missing and not drift
    print("  " + ("PASS" if ok else "FAIL: run tools/refresh_kk_column.py"))
    return ok


def main():
    ok = lorentz_benchmark()
    database_consistency()
    ok = grading() and ok
    ok = sub_gap() and ok
    ok = unresolved() and ok
    ok = workbook_column() and ok
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

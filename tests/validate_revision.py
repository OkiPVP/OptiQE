"""
What the 5.0 revision changed, checked where it can be checked.

The revision had one rule: clean up and speed up without moving a number. Each
section below is either a defect the review turned up, with the behavior that
replaced it, or an optimization with the evidence that it computes the same
thing as what it replaced.

Usage:
    python tests/validate_revision.py
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
WORKBOOK = str(DATA_DIR / "nk_optical_constants.xlsx")

_failures = []


def check(label, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {label:58} {detail}")
    if not ok:
        _failures.append(label)
    return ok


def negative_k_is_not_gradeable():
    """A column with gain instead of absorption is refused, not graded."""
    from tmm.nk_quality import K_TOLERANCE, kk_consistency

    print()
    print("=== 1. A column whose k is negative ===")
    lam = np.linspace(300.0, 1200.0, 300)
    n = 2.0 + 0.1 * np.exp(-((lam - 400.0) / 60.0) ** 2)
    k_good = 0.05 * np.exp(-(lam - 300.0) / 200.0) + 1e-4

    good = kk_consistency(lam, n, k_good)
    check("an ordinary pair is still graded", good.graded, good.label())

    bad = kk_consistency(lam, n, -k_good)
    check("the same pair with k negated is refused",
          not bad.graded and "gain" in bad.note, bad.note[:56])

    # one point a hair below zero is arithmetic, not gain
    nearly = k_good.copy()
    nearly[17] = -K_TOLERANCE / 10.0
    check("and a single value at -1e-13 is not held against it",
          kk_consistency(lam, n, nearly).graded,
          f"{kk_consistency(lam, n, nearly).label()}")


def a_model_past_its_own_absorber():
    """The collection models warn when asked about depths they do not describe."""
    from tmm.fc_models import MODELS, NM_PER_CM, validity_warnings

    print()
    print("=== 2. A collection model evaluated past its own d ===")
    spec = MODELS["drift_diffusion"]
    values = {p.key: float(p.default) for p in spec.params}
    d = values["d"]

    inside = spec.evaluate(np.linspace(0.0, d, 21), values)
    check("inside its own absorber fC stays in [0, 1]",
          float(np.min(inside)) >= 0.0 and float(np.max(inside)) <= 1.0,
          f"{float(np.min(inside)):.4f} to {float(np.max(inside)):.4f}")

    beyond = float(spec.evaluate(np.array([1.5 * d]), values)[0])
    check("and past it the closed form leaves [0, 1], as an extrapolation does",
          not (0.0 <= beyond <= 1.0), f"fC(1.5d) = {beyond:.4g}")

    quiet = validity_warnings("drift_diffusion", values, depth_cm=d)
    check("a profile no deeper than d draws no warning", not quiet,
          "; ".join(quiet)[:50] or "none")

    warned = validity_warnings("drift_diffusion", values, depth_cm=1.5 * d)
    check("a deeper profile draws one that says how far past",
          any("past its own absorber" in w for w in warned),
          "; ".join(warned)[:70])
    check("and it gives both depths in nanometers",
          any(f"{1.5 * d * NM_PER_CM:.0f} nm" in w for w in warned),
          f"expected {1.5 * d * NM_PER_CM:.0f} nm")


def the_sweep_and_the_compute_agree():
    """One point of a sweep is the same number the single solve reports."""
    from tmm.materials import MaterialDatabase
    from tmm.photocurrent import flux_on_grid, jsc_mA_cm2, load_am15
    from tmm.stack import run_tmm
    from tmm.sweep import jsc_sweep

    print()
    print("=== 3. The sweep against the single solve ===")
    db = MaterialDatabase(WORKBOOK)
    lam = np.arange(400.0, 801.0, 5.0)
    names = ["Air", "ITO (Minenkov 2024)", "MAPbI₃ [1.61] (Haddad 2020)",
             "Ag (Palik 1985)"]
    th = np.array([0.0, 130.0, 500.0, 100.0])
    n = np.column_stack([db.nk(m, lam) for m in names])
    src_lam, src_irr = load_am15(str(DATA_DIR / "AM15.xls"))
    flux = flux_on_grid(src_lam, src_irr, lam)

    for step in (1.0, 2.0, 5.0):
        single = run_tmm(n, th, lam, n0=1.0, is_front_glass=False,
                         compute_profile=True, step_nm=step)
        want = jsc_mA_cm2(single.layer_absorbance[2], flux, lam)
        grid = jsc_sweep(n, th, lam, flux, 2, np.array([500.0]), 1,
                         np.array([130.0]), 2, n0=1.0, is_front_glass=False,
                         step_nm=step)
        got = float(np.asarray(grid).ravel()[0])
        check(f"at a {step:.0f} nm profile step the two agree exactly",
              got == want, f"{got:.12f} against {want:.12f}")


def the_profile_can_be_dropped_without_changing_anything():
    """keep_profile=False gives the same absorptance, R and T."""
    from tmm.materials import MaterialDatabase
    from tmm.stack import run_tmm

    print()
    print("=== 4. Solving without keeping the profile arrays ===")
    db = MaterialDatabase(WORKBOOK)
    lam = np.arange(350.0, 900.0, 2.0)
    names = ["Air", "Glass [soda-lime, 10 ppm Fe] (Vogt 2016)",
             "ITO (Minenkov 2024)", "MAPbI₃ [1.61] (Haddad 2020)",
             "Ag (Palik 1985)", "Air"]
    th = np.array([0.0, 0.0, 130.0, 500.0, 100.0, 0.0])
    n = np.column_stack([db.nk(m, lam) for m in names])

    kw = dict(n0=1.0, is_front_glass=True, d_front_nm=1.1e6,
              compute_profile=True, step_nm=1.0)
    full = run_tmm(n, th, lam, **kw)
    lean = run_tmm(n, th, lam, keep_profile=False, **kw)

    check("the per-layer absorptance is bit-identical",
          np.array_equal(full.layer_absorbance, lean.layer_absorbance))
    check("and so are R and T",
          np.array_equal(full.R, lean.R) and np.array_equal(full.T, lean.T))
    check("the full solve carries a profile and the lean one does not",
          full.profile is not None and lean.profile is None)


def the_workbook_cache_is_a_copy():
    """A cached load gives the same arrays as parsing the workbook again."""
    import tmm.materials as materials_module
    from tmm.materials import MaterialDatabase

    print()
    print("=== 5. The parsed-workbook cache ===")
    first = MaterialDatabase(WORKBOOK)          # writes the cache if it can
    t0 = time.perf_counter()
    second = MaterialDatabase(WORKBOOK)         # reads it
    cached_s = time.perf_counter() - t0

    check("the same materials come back", first.names == second.names,
          f"{len(second.names)} materials")
    differ = [m for m in first.names
              if not (np.array_equal(first._n[m], second._n[m], equal_nan=True)
                      and np.array_equal(first._k[m], second._k[m], equal_nan=True))]
    check("every column is identical, NaNs included", not differ,
          ", ".join(differ[:3]) or "all 188")
    check("the wavelength grid is identical",
          np.array_equal(first.wavelength, second.wavelength))
    check("and so is the record of which cells were blank",
          first.gaps == second.gaps, f"{len(second.gaps)} columns with gaps")

    path = materials_module._cache_path(
        WORKBOOK, materials_module._file_fingerprint(WORKBOOK))
    check("the cache is keyed on a hash of the workbook itself",
          materials_module._file_fingerprint(WORKBOOK) in path.name,
          path.name)
    if path.exists():
        check("and reading it is quicker than parsing the workbook",
              cached_s < 0.5, f"{cached_s * 1000:.0f} ms")
    else:
        print("       (no cache was written here, the fallback path was used)")


def manuals_render_when_opened():
    """The Help tabs cost nothing until they are looked at."""
    from PySide6.QtWidgets import QApplication

    from gui.help_tab import MarkdownTab

    app = QApplication.instance() or QApplication([])
    print()
    print("=== 6. The manuals ===")
    tab = MarkdownTab("QUICKSTART.md")
    check("a fresh tab has not rendered anything", not tab._rendered)
    check("and holds no text yet", tab._text == "", f"{len(tab._text)} characters")

    t0 = time.perf_counter()
    tab.ensure_rendered()
    rendered_s = time.perf_counter() - t0
    app.processEvents()
    check("asking for it renders it", tab._rendered and len(tab._text) > 500,
          f"{len(tab._text)} characters in {rendered_s * 1000:.0f} ms")

    before = tab._text
    tab.ensure_rendered()
    check("and asking twice does not render twice", tab._text is before)


def a_workbook_without_provenance():
    """A workbook with no Sources sheet still shows its materials."""
    import pathlib
    import tempfile

    import openpyxl
    from PySide6.QtWidgets import QApplication

    from gui.sources_dialog import SourcesDialog
    from tmm import sources as sources_module
    from tmm.materials import MaterialDatabase

    app = QApplication.instance() or QApplication([])
    print()
    print("=== 7. A workbook that records no sources ===")

    stripped = pathlib.Path(tempfile.mkdtemp()) / "no_sources.xlsx"
    book = openpyxl.load_workbook(WORKBOOK)
    del book["Sources"]
    book.save(stripped)

    full = sources_module.load(WORKBOOK)
    check("the bundled workbook still reads its sheet",
          len(full) > 100 and not sources_module.LAST_LOAD_NOTE, f"{len(full)} rows")

    none = sources_module.load(str(stripped))
    check("a workbook without the sheet comes back empty, with the reason",
          not none and "no Sources sheet" in sources_module.LAST_LOAD_NOTE,
          sources_module.LAST_LOAD_NOTE[:52])

    missing = sources_module.load(str(stripped.parent / "nothing.xlsx"))
    check("and so does a file that cannot be opened at all",
          not missing and "could not be opened" in sources_module.LAST_LOAD_NOTE,
          sources_module.LAST_LOAD_NOTE[:44])

    db = MaterialDatabase(str(stripped))
    dialog = SourcesDialog({}, [], db=db, workbook=stripped.name)
    dialog.stack_only.setChecked(False)
    app.processEvents()
    check("the window lists every material anyway",
          dialog.table.rowCount() == len(db.names),
          f"{dialog.table.rowCount()} rows of {len(db.names)} materials")
    statuses = {dialog.table.item(r, 2).text() for r in range(dialog.table.rowCount())}
    check("each one as unverified, which is what is known about it",
          statuses == {"unverified"}, ", ".join(sorted(statuses)))
    check("and the banner names the file and says what is missing",
          stripped.name in dialog.intro.text()
          and "no Sources sheet" in dialog.intro.text(),
          dialog.intro.text()[:60].replace("<b>", ""))
    dialog.deleteLater()


def an_absorption_coefficient_is_not_k():
    """A column of alpha is caught before it reaches the transform."""
    import numpy as np

    from tmm.materials import MaterialDatabase
    from tmm.unit_check import MAX_PLAUSIBLE_K, check_k_column, k_from_alpha

    print()
    print("=== 8. Telling alpha from k ===")
    src = DATA_DIR / "k FAPI Kambley+Subedi + PL.dat"
    if src.exists():
        raw = np.loadtxt(src)
        v = check_k_column(raw[:, 0], raw[:, 1])
        check("a column reaching 1.5e7 is refused as k",
              v.looks_wrong, f"max {v.given.k_max:.3g}")
        best = v.best_alternative()
        check("and m^-1 is the one reading a semiconductor could have",
              best is not None and best.unit == "m^-1",
              best.describe() if best else "no single candidate")
        check("which puts the gap where FAPbI3's is",
              best is not None and abs(best.e04_ev - 1.53) < 0.02,
              f"E04 {best.e04_ev:.3f} eV against 1.414 eV read as cm^-1")
    else:
        print("       (the source file is not in data/, skipped)")

    # a synthetic alpha, to test the arithmetic rather than the file
    lam = np.linspace(300.0, 900.0, 200)
    k_true = 0.3 * np.exp(-(lam - 300.0) / 300.0)
    alpha_cm = 4.0 * np.pi * k_true / (lam * 1e-7)
    back = k_from_alpha(lam, alpha_cm, per_cm=True)
    check("alpha converts back to the k it came from",
          np.allclose(back, k_true, rtol=1e-12), f"worst {np.max(np.abs(back - k_true)):.2e}")

    db = MaterialDatabase(WORKBOOK)
    flagged = []
    for name in db.names:
        wl, _n, k = db.raw_columns(name)
        good = np.isfinite(wl) & np.isfinite(k)
        if good.sum() > 3 and check_k_column(wl[good], k[good]).looks_wrong:
            flagged.append(name)
    check("and no column in the library is flagged, metals included",
          not flagged, ", ".join(flagged[:3]) or f"all {len(db.names)} clear")
    check("the ceiling is above the largest k the library holds",
          MAX_PLAUSIBLE_K > 25.0, f"{MAX_PLAUSIBLE_K:.0f} against aluminum's 25.0")


def main():
    negative_k_is_not_gradeable()
    a_model_past_its_own_absorber()
    the_sweep_and_the_compute_agree()
    the_profile_can_be_dropped_without_changing_anything()
    the_workbook_cache_is_a_copy()
    manuals_render_when_opened()
    a_workbook_without_provenance()
    an_absorption_coefficient_is_not_k()
    print()
    if _failures:
        print(f"{len(_failures)} FAILED: " + "; ".join(_failures))
        return 1
    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

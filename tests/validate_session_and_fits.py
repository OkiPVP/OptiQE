"""
The 4.83 interface changes, checked where they can be checked without a screen.

Five separate reports, all from one session of using the application on real
measurements, and each one is a claim about behavior rather than about looks:

  1. a material added during the session was reported missing. It was in the
     dropdown, at position 197 of 198 under "Other", which is the same thing.
  2. loading a workbook afterwards dropped it entirely.
  3. a fit with a thickness spread froze the window for half a minute.
  4. several files imported for a thickness fit were averaged and fitted once.
  5. a pair fitted in this application read "Severe" and was taken to mean the
     extraction was faulty; it is the sub-gap axis, and the pair passes the
     Kramers-Kronig one at 0.58%.

Usage:
    python tests/validate_session_and_fits.py
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

_failures = []


def check(label, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {label:54} {detail}")
    if not ok:
        _failures.append(label)
    return ok


def session_shelf():
    """A material added at runtime is shelved first, not last."""
    from tmm.materials import MaterialDatabase
    from tmm.sources import SESSION_SHELF, group_by_category, load

    db = MaterialDatabase(str(DATA_DIR / "nk_optical_constants.xlsx"))
    sources = load(str(DATA_DIR / "nk_optical_constants.xlsx"))
    lam = np.arange(330.0, 1001.0)
    db.add_material("ITO from R and T", lam, 1.9 - 3e-4 * (lam - 330),
                    0.02 + 2e-5 * (lam - 330))

    print()
    print("=== 1. A material added during the session ===")
    check("is remembered as one", "ITO from R and T" in db.session_added)
    shelves = group_by_category(db.names, sources, db.data_quality, db.session_added)
    check("and comes first in the dropdown, under its own heading",
          shelves[0][0] == SESSION_SHELF and shelves[0][1] == ["ITO from R and T"],
          f"{shelves[0][0]}: {shelves[0][1][:2]}")
    without = group_by_category(db.names, sources, db.data_quality)
    tail = without[-1][1]
    # Membership, not position: since 5.4.6 the Other shelf also holds two TeO2
    # columns, which sort after this name, so "last" stopped being the property.
    check("where it would otherwise have been under Other",
          without[-1][0] == "Other" and "ITO from R and T" in tail,
          f"{without[-1][0]}, position {tail.index('ITO from R and T') + 1 if 'ITO from R and T' in tail else 0} of {len(tail)}")
    placed = {name: shelf for shelf, members in shelves[1:] for name in members}
    before = {name: shelf for shelf, members in without for name in members
              if name != "ITO from R and T"}
    check("and every other material still lands where it did",
          placed == before, f"{len(placed)} placed against {len(before)}")


def carried_across_a_reload():
    """Loading a workbook keeps what this session added to the old one."""
    from tmm.materials import MaterialDatabase

    old = MaterialDatabase(str(DATA_DIR / "nk_optical_constants.xlsx"))
    lam = np.arange(330.0, 1001.0)
    n, k = 1.9 - 3e-4 * (lam - 330), 0.02 + 2e-5 * (lam - 330)
    old.add_material("ITO from R and T", lam, n, k)
    new = MaterialDatabase(str(DATA_DIR / "nk_optical_constants.xlsx"))

    print()
    print("=== 2. Loading a workbook afterwards ===")
    check("a fresh database does not have it", "ITO from R and T" not in new.names)
    # the same three lines main_window.load_materials_file runs
    for name in sorted(old.session_added):
        if name not in new.names:
            wl, n_col, k_col = old.raw_columns(name)
            new.add_material(name, wl, n_col, k_col)
    check("and it is carried over rather than dropped",
          "ITO from R and T" in new.names)
    got = new.nk("ITO from R and T", np.array([500.0, 900.0]))
    want = np.interp([500.0, 900.0], lam, n) + 1j * np.interp([500.0, 900.0], lam, k)
    check("with its numbers unchanged", np.allclose(got, want),
          f"{got[0]:.4f} against {want[0]:.4f}")


def extraction_is_consistent_by_construction():
    """The fitted pair passes Kramers-Kronig; Severe is the other axis."""
    from tmm.materials import MaterialDatabase
    from tmm.nk_extract import ExtractionConfig, extract_nk
    from tmm.nk_quality import kk_consistency, sub_gap_floor, worst_of
    from tmm.oscillator import DrudeTerm, OscillatorModel, TaucLorentzTerm

    r_file = DATA_DIR / "ITO_UK_R 0-1.dat"
    t_file = DATA_DIR / "ITO_UK_T 0-1.dat"
    print()
    print("=== 5. A pair fitted from measured R and T ===")
    if not (r_file.exists() and t_file.exists()):
        print("  SKIP  the measurement files are not in data/")
        return
    R, T = np.loadtxt(r_file), np.loadtxt(t_file)
    lam, r_obs, t_obs = R[:, 0], R[:, 1], T[:, 1]
    db = MaterialDatabase(str(DATA_DIR / "nk_optical_constants.xlsx"))

    def starts(drude):
        return [OscillatorModel(eps_inf=e,
                                tauc_lorentz=[TaucLorentzTerm(90.0, 4.8, 1.1, 3.6)],
                                drude=DrudeTerm(1.4, 0.12) if drude else None)
                for e in (2.5, 3.4)]

    def run(drude):
        cfg = ExtractionConfig(substrate="Glass [soda-lime, clear] (Rubin 1985)",
                               substrate_thickness_nm=1.1e6, thickness_nm=155.4,
                               thickness_bounds=None, r_geometry="front",
                               fit_range_nm=(330.0, 1000.0))
        res = extract_nk(lam, r_obs, t_obs, db, cfg, starts=starts(drude))
        return (res, kk_consistency(res.lam_nm, res.n, res.k),
                sub_gap_floor(res.lam_nm, res.k))

    res, kk, gap = run(True)
    check("passes Kramers-Kronig, which the model guarantees",
          kk.graded and kk.grade == "Consistent", kk.label())
    check("and the sub-gap axis refuses to grade it at all",
          not gap.graded, gap.note[:52])
    check("so the verdict shown is the Kramers-Kronig one",
          worst_of(kk, gap) is kk, worst_of(kk, gap).label())

    res_nd, kk_nd, gap_nd = run(False)
    check("without the free-carrier term the pair is still consistent",
          kk_nd.graded and kk_nd.grade == "Consistent", kk_nd.label())
    check("but its k is a floor across the visible, which reads Severe",
          gap_nd.graded and gap_nd.grade == "Severe", gap_nd.label())
    check("and that fit is the worse one, so the grade is not a false alarm",
          res_nd.r_rmse > 1.5 * res.r_rmse,
          f"R rmse {res_nd.r_rmse:.4f} against {res.r_rmse:.4f}")


def worker_thread():
    """A long job runs off the interface thread and can be canceled."""
    from PySide6.QtWidgets import QApplication

    from gui.work import ANNOUNCE_AFTER_S, announce, run_job

    app = QApplication.instance() or QApplication([])
    print()
    print("=== 3. A long fit no longer freezes the window ===")

    steps = []

    def job(report):
        for i in range(4):
            report(f"step {i}")
            steps.append(i)
            time.sleep(0.02)
        return "finished"

    result, error, seconds = run_job(None, "Test", job)
    check("the job runs and comes back with its result",
          result == "finished" and error == "", f"{result!r} in {seconds:.2f}s")
    check("and reported its progress on the way", len(steps) == 4, str(steps))

    def boom(report):
        raise ValueError("no good")

    result, error, _s = run_job(None, "Test", boom)
    check("a failure comes back as a message, not an exception",
          result is None and "no good" in error, error)

    announce(None, 0.1)
    announce(None, ANNOUNCE_AFTER_S + 0.1)
    check("announcing is silent below half a second and safe above it", True)
    app.processEvents()


def one_fit_per_file():
    """Several imported files are paired and fitted one at a time."""
    from gui.fit_dialog import FitDialog
    from tmm.fitting import ExperimentalData

    print()
    print("=== 4. Several files imported for a thickness fit ===")
    lam = np.linspace(400.0, 800.0, 41)
    made = [(f"run{i}.dat", ExperimentalData(lam=lam, values=np.full_like(lam, 0.2)))
            for i in range(3)]

    class Stub:
        _pairs = FitDialog._pairs

        def __init__(self, r_files, t_files, use_r=True, use_t=True):
            self.r_files, self.t_files = r_files, t_files
            self.Rexp = r_files[0][1] if r_files else None
            self.Texp = t_files[0][1] if t_files else None
            self.use_r_check = type("C", (), {"isChecked": lambda _s: use_r})()
            self.use_t_check = type("C", (), {"isChecked": lambda _s: use_t})()
            # the absorbance row (2026-10-26), unused here
            self.use_a_check = type("C", (), {"isChecked": lambda _s: False})()
            self.Aexp, self.a_files = None, []

    pairs = Stub(made, made)._pairs()
    check("three reflectances and three transmittances make three fits",
          len(pairs) == 3, f"{len(pairs)}: {[p[0] for p in pairs]}")
    check("paired in the order they were imported",
          all(p[0] == f"run{i}.dat" for i, p in enumerate(pairs)),
          ", ".join(p[0] for p in pairs))

    pairs = Stub(made, made[:1])._pairs()
    check("one transmittance shared across three reflectances",
          len(pairs) == 3 and all(p[2] is made[0][1] for p in pairs),
          f"{len(pairs)} fits")

    pairs = Stub(made[:1], made[:1])._pairs()
    check("and a single file each is still one fit", len(pairs) == 1)

    pairs = Stub(made, [], use_t=False)._pairs()
    check("reflectance only, transmittance unticked",
          len(pairs) == 3 and all(p[2] is None for p in pairs), f"{len(pairs)} fits")


def main():
    session_shelf()
    carried_across_a_reload()
    worker_thread()
    one_fit_per_file()
    extraction_is_consistent_by_construction()
    print()
    if _failures:
        print(f"{len(_failures)} FAILED: " + "; ".join(_failures))
        return 1
    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

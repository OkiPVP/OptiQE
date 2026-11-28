"""
Validation of tmm.nk_extract.

The central test is a round trip on synthetic data: build R and T from a known
oscillator model at a known thickness, hand them to the extractor, and check that
both come back. Without this there is no way to tell a real disagreement between
a fit and a thickness measurement from a bug in the fit, and that distinction is
the whole reason the module exists.

The round trip is run three ways because the three measurement conventions
(front or total reflectance, absolute or substrate-referenced transmittance,
which face met the beam) each change the forward model, and getting one of them
backwards produces a fit that converges cleanly to the wrong answer.

Noise is added in the last test at the level a real integrating sphere delivers,
to check the thickness does not run away when the data is not exact.

Usage:
    python tests/validate_nk_extract.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np

from tmm.materials import MaterialDatabase
from tmm.nk_extract import ExtractionConfig, extract_nk, forward
from tmm.oscillator import DrudeTerm, OscillatorModel, TaucLorentzTerm

PASS, FAIL = 0, 0
DATA = Path(__file__).resolve().parent.parent / "data" / "nk_optical_constants.xlsx"


def check(name, ok, detail=""):
    global PASS, FAIL
    if ok:
        PASS += 1
        print(f"  PASS  {name}" + (f"   {detail}" if detail else ""))
    else:
        FAIL += 1
        print(f"  FAIL  {name}" + (f"   {detail}" if detail else ""))


def truth_model():
    """A deliberately ITO-like but not ITO-identical film, so nothing can pass
    by accidentally matching a database entry."""
    return OscillatorModel(
        eps_inf=3.1,
        tauc_lorentz=[TaucLorentzTerm(amplitude=95.0, center_ev=4.55,
                                      gamma_ev=1.05, gap_ev=3.52)],
        drude=DrudeTerm(amplitude_ev=1.62, gamma_ev=0.16))


def round_trip(db, r_geometry, t_reference, illumination, d_true=127.0,
               noise_pp=0.0, seed=7):
    lam = np.arange(340.0, 1001.0, 2.0)
    cfg = ExtractionConfig(r_geometry=r_geometry, t_reference=t_reference,
                           illumination=illumination,
                           thickness_nm=120.0, thickness_bounds=(90.0, 170.0),
                           fit_range_nm=(340.0, 1000.0), n_draws=0)
    truth = truth_model()
    R, T = forward(truth, d_true, db, cfg, lam)
    if noise_pp:
        rng = np.random.default_rng(seed)
        R = R + rng.normal(0.0, noise_pp / 100.0, R.shape)
        T = T + rng.normal(0.0, noise_pp / 100.0, T.shape)
    res = extract_nk(lam, R, T, db, cfg)
    N_true = truth.nk_nm(res.lam_nm)
    return res, N_true, d_true


def conventions(db):
    print("\nround trip through each measurement convention")
    for r_geo, t_ref, illum in (("front", "absolute", "film"),
                                ("total", "absolute", "film"),
                                ("total", "substrate", "substrate")):
        res, N_true, d_true = round_trip(db, r_geo, t_ref, illum)
        dn = float(np.max(np.abs(res.n - N_true.real)))
        dk = float(np.max(np.abs(res.k - N_true.imag)))
        dd = abs(res.thickness_nm - d_true)
        tag = f"{r_geo}/{t_ref}/{illum}"
        check(f"{tag}: thickness recovered", dd < 1.0,
              f"got {res.thickness_nm:.2f}, true {d_true:.1f}")
        check(f"{tag}: n recovered", dn < 0.02, f"max |dn| {dn:.4f}")
        check(f"{tag}: k recovered", dk < 0.005, f"max |dk| {dk:.5f}")


def with_noise(db):
    print("\nround trip with realistic instrument noise")
    res, N_true, d_true = round_trip(db, "front", "absolute", "film",
                                     noise_pp=0.20)
    dd = abs(res.thickness_nm - d_true)
    dn = float(np.mean(np.abs(res.n - N_true.real)))
    check("thickness survives 0.2 pp noise", dd < 3.0,
          f"got {res.thickness_nm:.2f}, true {d_true:.1f}")
    check("n survives 0.2 pp noise", dn < 0.03, f"mean |dn| {dn:.4f}")
    check("residual is at the noise level", res.r_rmse < 0.004,
          f"R RMSE {100*res.r_rmse:.3f} pp")


def wrong_convention_is_detectable(db):
    """
    Fitting with the wrong reflectance convention must not quietly succeed.

    This is the failure this module is most exposed to in practice, because the
    convention is a setting the operator supplies rather than something the data
    announces. What protects the user is that the wrong choice leaves a much
    larger residual, so it shows up in the band table.
    """
    print("\nfitting with the wrong reflectance convention")
    lam = np.arange(340.0, 1001.0, 2.0)
    cfg_true = ExtractionConfig(r_geometry="front", t_reference="absolute",
                                illumination="film", thickness_nm=127.0,
                                thickness_bounds=None,
                                fit_range_nm=(340.0, 1000.0), n_draws=0)
    R, T = forward(truth_model(), 127.0, db, cfg_true, lam)

    right = extract_nk(lam, R, T, db, cfg_true)
    cfg_wrong = ExtractionConfig(r_geometry="total", t_reference="absolute",
                                 illumination="film", thickness_nm=127.0,
                                 thickness_bounds=None,
                                 fit_range_nm=(340.0, 1000.0), n_draws=0)
    wrong = extract_nk(lam, R, T, db, cfg_wrong)
    check("the wrong convention fits far worse",
          wrong.r_rmse > 10.0 * right.r_rmse,
          f"{100*right.r_rmse:.4f} pp vs {100*wrong.r_rmse:.4f} pp")


def r_scale_stays_at_one(db):
    print("\nthe r_scale diagnostic on clean data")
    lam = np.arange(340.0, 1001.0, 2.0)
    cfg = ExtractionConfig(r_geometry="front", t_reference="absolute",
                           illumination="film", thickness_nm=127.0,
                           thickness_bounds=None, fit_r_scale=True,
                           fit_range_nm=(340.0, 1000.0), n_draws=0)
    R, T = forward(truth_model(), 127.0, db, cfg, lam)
    res = extract_nk(lam, R, T, db, cfg)
    check("r_scale returns to 1.0 when the reflectance is sound",
          abs(res.r_scale - 1.0) < 0.02, f"got {res.r_scale:.4f}")

    res2 = extract_nk(lam, 0.80 * R, T, db, cfg)
    check("r_scale recovers a deliberate 0.80 reflectance error",
          abs(res2.r_scale - 1.25) < 0.06, f"got {res2.r_scale:.4f}")


def config_guards(db):
    print("\nconfiguration guards")
    for bad in (dict(r_geometry="sideways"), dict(t_reference="relative"),
                dict(illumination="edge")):
        try:
            ExtractionConfig(**bad).validate()
            check(f"rejects {bad}", False)
        except ValueError:
            check(f"rejects {bad}", True)

    lam = np.arange(340.0, 360.0, 2.0)
    try:
        extract_nk(lam, np.full(lam.size, 0.1), np.full(lam.size, 0.8), db,
                   ExtractionConfig(fit_range_nm=(340.0, 360.0)))
        check("refuses a window with too few points", False)
    except ValueError:
        check("refuses a window with too few points", True)


def coherence_length(db):
    """5.4.7: a coherence length averages R and T over the instrument's band."""
    print("\ncoherence length")
    from tmm.nk_extract import _forward_spread
    lam = np.arange(500.0, 900.0, 0.5)
    clear = OscillatorModel(eps_inf=2.5, tauc_lorentz=[TaucLorentzTerm(60.0, 7.0, 1.0, 5.5)])
    sel = (lam > 690) & (lam < 710)

    R0, T0 = forward(truth_model(), 127.0, db, ExtractionConfig(), lam)
    R1, T1 = forward(truth_model(), 127.0, db, ExtractionConfig(coherence_length_nm=0.0), lam)
    check("a coherence length of zero is the coherent model, to the bit",
          np.array_equal(R0, R1) and np.array_equal(T0, T1))

    R0, T0 = forward(clear, 130.0, db, ExtractionConfig(), lam)
    R1, T1 = forward(clear, 130.0, db, ExtractionConfig(coherence_length_nm=100e3), lam)
    worst = max(np.max(abs(R1 - R0)), np.max(abs(T1 - T0)))
    check("a 130 nm film does not notice a 100 um coherence length",
          worst < 1e-4, f"largest change {worst:.1e}")

    _, T0 = forward(clear, 2000.0, db, ExtractionConfig(), lam)
    _, T1 = forward(clear, 2000.0, db, ExtractionConfig(coherence_length_nm=20e3), lam)
    check("a 2 um film's fringes are partly washed out by a 20 um coherence length",
          0.3 * np.ptp(T0[sel]) < np.ptp(T1[sel]) < 0.9 * np.ptp(T0[sel]),
          f"fringe {np.ptp(T0[sel]):.4f} -> {np.ptp(T1[sel]):.4f}")

    # Sampled below the threshold and solved incoherently above it: the two
    # must agree, which checks the sampling against an independent solve.
    _, T1 = forward(clear, 5000.0, db, ExtractionConfig(coherence_length_nm=10e3), lam)
    _, Ti = _forward_spread(clear, 5000.0, db, ExtractionConfig(), lam, incoherent_film=True)
    gap = np.max(abs(T1[sel] - Ti[sel]))
    check("a band holding a few fringes averages to the incoherent film",
          gap < 1e-3 and np.ptp(T1[sel]) < 1e-3, f"largest difference {gap:.1e}")
    _, T2 = forward(clear, 20000.0, db, ExtractionConfig(coherence_length_nm=5e3), lam)
    _, Ti2 = _forward_spread(clear, 20000.0, db, ExtractionConfig(), lam, incoherent_film=True)
    check("and one holding many is solved incoherently, exactly",
          np.array_equal(T2, Ti2))


def main():
    print("=" * 72)
    print("tmm.nk_extract validation")
    print("=" * 72)
    if not DATA.exists():
        print(f"  data file missing: {DATA}")
        return 1
    db = MaterialDatabase(str(DATA))
    conventions(db)
    with_noise(db)
    wrong_convention_is_detectable(db)
    r_scale_stays_at_one(db)
    config_guards(db)
    coherence_length(db)
    print("\n" + "=" * 72)
    print(f"{PASS} passed, {FAIL} failed")
    print("=" * 72)
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

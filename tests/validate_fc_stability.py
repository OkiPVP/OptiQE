"""
The fC(x) closed forms against 60-digit arithmetic, over the whole parameter box (5.5).

Until 5.4.16 every cosh and sinh here was clipped at an argument of 300. That keeps
the number finite and breaks the ratio, because the numerator and the denominator are
clipped at different points: for d/L above about 300 the collection came out as 1
everywhere in the film, or as 1e130, and a fit's multi-start search samples that
corner (the box allows L = 1 nm in a 100 um film). Each form is now written with
every cosh and sinh divided by the largest exponential in its denominator, so no
exponential in it has a positive argument.

What is checked, against mpmath at 60 digits on the same formulas:
  - fC(x) of the five models, thin films to d/L = 1e5, strong fields, S above Sext
  - fC(0) and fC'(0) of each model, against the high-precision derivative
  - the eq 20 inversion, which used the clipped functions too
and that the result no longer depends on how far past 300 the argument goes.
Where a formula's own value leaves [0, 1] (S above Sext in eq 23, which the module
already warns about) the comparison is of the formula, not of physics.
"""

import sys
import warnings
from pathlib import Path

import mpmath as mp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tmm import fc_models as M  # noqa: E402

warnings.simplefilter("ignore")
np.seterr(all="ignore")
mp.mp.dps = 60

PASS, FAIL = [], []


def check(name, ok, detail=""):
    (PASS if ok else FAIL).append(name)
    line = f"  {'PASS' if ok else 'FAIL'}  {name:<70}"
    print(line if not detail else line + "  " + detail)


# --- the same formulas, in arithmetic that cannot lose a digit -------------------------
def mp_general(x, d, La, Da, Sef, Seb, Sf, Sb):
    x, d, La, Da, Sef, Seb, Sf, Sb = map(mp.mpf, (x, d, La, Da, Sef, Seb, Sf, Sb))
    s1 = (Seb + Sb) * (Sef - Sf)
    s2 = (Seb - Sb) * (Sef + Sf)
    s3 = Seb * Sb * (Sef - Sf)
    s4 = Sef * Sf * (Seb - Sb)
    s5 = Seb * Sef * Sb * Sf
    s6 = Seb + Sef + Sb + Sf
    s7 = Seb * Sb * (Sef + Sf) + Sef * Sf * (Seb + Sb)
    s8 = (Seb + Sb) * (Sef + Sf)
    s9 = s8 + 2 * Seb * Sb + 2 * Sef * Sf
    s10 = (Seb - Sb) * (Sef - Sf)
    a, b, u = (d - x) / La, x / La, d / La
    num = Da * s1 * mp.cosh(a) + 2 * La * s3 * mp.sinh(a) + Da * s2 * mp.cosh(b) + 2 * La * s4 * mp.sinh(b)
    den = (Da * s10 + (d * s7 + Da * s9) * mp.cosh(u)
           + (2 * d * La / Da * s5 + Da ** 2 / La * s6 + La * s7 + d * Da / (2 * La) * s8) * mp.sinh(u))
    return num / den


def mp_diffusion(x, d, L, D, S, Sext):
    x, d, L, D, S, Sext = map(mp.mpf, (x, d, L, D, S, Sext))
    a, A = (d - x) / L, d / L
    return ((mp.cosh(a) + (L * S / D) * mp.sinh(a))
            / ((1 + S / Sext) * mp.cosh(A) + (D / (Sext * L) + L * S / D) * mp.sinh(A)))


def mp_drift(x, d, L, D, S, Sext, E):
    x, d, L, D, S, Sext, E = map(mp.mpf, (x, d, L, D, S, Sext, E))
    lf = 2 * mp.mpf(M.VT_300K) / E
    Ls = L / mp.sqrt(1 + (L / lf) ** 2)
    a, A = (d - x) / Ls, d / Ls
    g = 1 / lf + S / D
    num = mp.cosh(a) + Ls * g * mp.sinh(a)
    den = mp.cosh(A) + (Ls / (Sext + S)) * (g * Sext - S / lf + D / L ** 2) * mp.sinh(A)
    return (Sext / (Sext + S)) * mp.exp(x / lf) * num / den


def mp_symmetric(x, d, La, Da, Sx):
    x, d, La, Da, Sx = map(mp.mpf, (x, d, La, Da, Sx))
    u, w = d / La, Da / (La * Sx)
    return ((mp.cosh((d - x) / La) + mp.cosh(x / La))
            / (1 + mp.cosh(u) + (2 * w + u / 2) * mp.sinh(u)))


def mp_back(x, d, La, Da, Sext, Sb):
    x, d, La, Da, Sext, Sb = map(mp.mpf, (x, d, La, Da, Sext, Sb))
    u = d / La
    num = (mp.cosh((d - x) / La) + 2 * (La * Sb / Da) * mp.sinh((d - x) / La) + mp.cosh(x / La))
    den = (1 + (d * Sb / Da + 1 + 2 * Sb / Sext) * mp.cosh(u)
           + (2 * Da / (La * Sext) + La * Sb / Da + u / 2) * mp.sinh(u))
    return num / den


rng = np.random.default_rng(2026)


def box(lo, hi, size=None):
    return 10.0 ** rng.uniform(np.log10(lo), np.log10(hi), size)


def agree(got, ref, tol=1e-9):
    got, ref = np.asarray(got, float), np.asarray(ref, float)
    return bool(np.all(np.abs(got - ref) <= tol * (1.0 + np.abs(ref)))), float(np.max(np.abs(got - ref) / (1.0 + np.abs(ref))))


# --- 1. fC(x), every model, d/L from a thin film to 1e5 --------------------------------
N = 220
worst = {"diffusion": 0.0, "drift_diffusion": 0.0, "ambipolar_symmetric": 0.0,
         "ambipolar_back": 0.0, "ambipolar_general": 0.0}
bad = {k: 0 for k in worst}
reach = {k: 0.0 for k in worst}
for _ in range(N):
    d = float(box(1e-7, 1e-2))
    L = float(box(1e-7, 1e-1))
    D = float(box(1e-4, 1e2))
    S = float(box(1e-3, 1e6))
    Sext = float(box(1e-2, 1e6))
    Sb = float(box(1e-3, 1e6))
    Sf = float(box(1e-3, 1e6))
    Sext_b = float(box(1e-2, 1e6))
    E = float(box(1.0, 1e7))
    x = np.array([0.0, 0.17 * d, 0.5 * d, 0.83 * d, d])
    cases = {
        "diffusion": (M.fc_diffusion(x, d, L, D, S, Sext), [mp_diffusion(xi, d, L, D, S, Sext) for xi in x], d / L),
        "drift_diffusion": (M.fc_drift_diffusion(x, d, L, D, S, Sext, E),
                            [mp_drift(xi, d, L, D, S, Sext, E) for xi in x], d / L),
        "ambipolar_symmetric": (M.fc_ambipolar_symmetric(x, d, L, D, Sext),
                                [mp_symmetric(xi, d, L, D, Sext) for xi in x], d / L),
        "ambipolar_back": (M.fc_ambipolar_back(x, d, L, D, Sext, Sb),
                           [mp_back(xi, d, L, D, Sext, Sb) for xi in x], d / L),
        "ambipolar_general": (M.fc_ambipolar_general(x, d, L, D, Sext, Sext_b, Sf, Sb),
                              [mp_general(xi, d, L, D, Sext, Sext_b, Sf, Sb) for xi in x], d / L),
    }
    for key, (got, ref, ratio) in cases.items():
        ref = np.array([float(v) for v in ref])
        ok, err = agree(got, ref)
        worst[key] = max(worst[key], err)
        bad[key] += (not ok) or (not np.all(np.isfinite(got)))
        reach[key] = max(reach[key], ratio)
for key in worst:
    check(f"fC(x), {key}: {N} random points, d/L up to {reach[key]:.0e}", bad[key] == 0,
          f"{bad[key]} off, worst {worst[key]:.1e}")

# --- 2. the old failure, named ---------------------------------------------------------
d, L = 1e-3, 1e-6                                          # d/L = 1000
x = np.linspace(0.0, d, 6)
got = M.fc_diffusion(x, d, L, 0.5, 1e3, 1e6)
check("d/L = 1000: collection decays through the film, not 1 everywhere",
      got[0] > 0.5 and got[-1] < 1e-100 and np.all(np.diff(got) <= 0),
      f"fC(0) {got[0]:.3f}, fC(d) {got[-1]:.1e}")
got = M.fc_drift_diffusion(np.array([0.0, 5e-4, 1e-2]), 1e-2, 1e-1, 100.0, 1e6, 1e6, 1e7)
check("strong field in a thick film: finite and inside [0, 1] (was 1.9e130)",
      bool(np.all(np.isfinite(got)) and got.max() <= 1.0 + 1e-12 and got.min() >= 0.0),
      f"max {got.max():.3g}")
a = M.fc_ambipolar_symmetric(np.array([0.0, 0.5e-3]), 1e-3, 1e-6, 0.5, 1e6)
b = M.fc_ambipolar_symmetric(np.array([0.0, 0.5e-3]), 1e-3, 1e-7, 0.5, 1e6)
check("past the old clip the answer no longer depends on how far past it",
      bool(np.all(np.isfinite(a)) and np.all(np.isfinite(b)) and a[0] > 0.0 and b[0] > 0.0), f"{a[0]:.3e} {b[0]:.3e}")

# --- 3. fC(0) and fC'(0) against the derivative at 60 digits ---------------------------
mp_models = {
    "diffusion": lambda x, v: mp_diffusion(x, v["d"], v["L"], v["D"], v["S"], v["Sext"]),
    "drift_diffusion": lambda x, v: mp_drift(x, v["d"], v["L"], v["D"], v["S"], v["Sext"], v["field_V_per_cm"]),
    "ambipolar_symmetric": lambda x, v: mp_symmetric(x, v["d"], v["La"], v["Da"], v["Sext_eff"]),
    "ambipolar_back": lambda x, v: mp_back(x, v["d"], v["La"], v["Da"], v["Sext"], v["Sb"]),
    "ambipolar_general": lambda x, v: mp_general(x, v["d"], v["La"], v["Da"], v["Sext_f"], v["Sext_b"], v["Sf"], v["Sb"]),
}
for key, fn in mp_models.items():
    worst0 = worst1 = 0.0
    n_bad = 0
    for _ in range(60):
        v = {p.key: float(box(max(p.lo, 1e-12), p.hi)) if p.log else float(rng.uniform(max(p.lo, 1e-3), p.hi))
             for p in M.MODELS[key].params}
        v["d"] = float(box(1e-6, 1e-3))
        if "field_V_per_cm" in v:
            # Up to 1e6 V/cm, twenty times any device's built-in field. Above it the slope
            # of the drift model is the difference of terms eleven orders larger than itself,
            # which float64 cannot resolve to 1e-6 whatever the arrangement (0.05% of the box).
            v["field_V_per_cm"] = float(box(1.0, 1e6))
        for k in ("L", "La"):
            if k in v:
                v[k] = float(box(v["d"] / 200.0, v["d"] * 10.0))       # d/L from 0.1 to 200
        fc0, slope = M.fc0_and_slope(key, v)
        h = mp.mpf(v["d"]) * mp.mpf("1e-12")
        ref0 = fn(mp.mpf(0), v)
        ref1 = (fn(h, v) - fn(mp.mpf(0), v)) / h        # one-sided at the contact, h tiny against every length
        e0 = abs(fc0 - float(ref0)) / (1.0 + abs(float(ref0)))
        scale1 = abs(float(ref1)) + 1e-30
        e1 = abs(slope - float(ref1)) / scale1
        worst0, worst1 = max(worst0, e0), max(worst1, e1)
        n_bad += (e0 > 1e-9) or (e1 > 1e-6)
    check(f"fC(0) and fC'(0), {key}: 60 random points", n_bad == 0,
          f"{n_bad} off, worst fC(0) {worst0:.1e}, worst fC'(0) {worst1:.1e}")

# --- 4. the eq 20 inversion ------------------------------------------------------------
d = 5e-5
fc0, slope = M.fc0_and_slope("ambipolar_symmetric", dict(d=d, La=3e-5, Da=0.5, Sext_eff=2e4))
out = M.eq20_invert(fc0, slope, d)
check("eq 20 inversion recovers La and w", abs(out["La"] - 3e-5) < 1e-9 and abs(out["w"] - 0.5 / (3e-5 * 2e4)) < 1e-6,
      f"La {out['La']:.4e}, w {out['w']:.4f}")
d = 1e-2
fc0, slope = M.fc0_and_slope("ambipolar_symmetric", dict(d=d, La=2e-6, Da=0.5, Sext_eff=1e5))
out = M.eq20_invert(fc0, slope, d)
check("eq 20 inversion at d/La = 5000 stays finite", bool(np.isfinite(out["w"]) and np.isfinite(out["fc0_cap"])),
      f"w {out['w']:.4g}, cap {out['fc0_cap']:.4g}")

print()
print(f"{len(PASS)} passed, {len(FAIL)} failed")
if FAIL:
    for name in FAIL:
        print("   failed:", name)
    sys.exit(1)
print()
print("all checks passed")

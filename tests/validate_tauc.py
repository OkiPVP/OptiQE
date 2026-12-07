"""
The Tauc extraction, against synthetic data whose answer is known and against
the bundled absorbers whose labeled gap is in their name.

Why this file exists. Until 4.39 tauc_bandgap returned 0.973 eV for a MAPbI3
labeled 1.62 and 0.680 eV for one labeled 1.59, and nothing tested it. Two
independent faults produced that:

  the window was clamped. tauc_bandgap passed search=slice(onset, last_start)
  meaning to bound where the window may start, and best_linear_window used the
  slice end to bound where it may finish as well, so every fit was confined to
  the 0.10 eV onset band and came out 8 points wide.

  the selection was not scale free. best_linear_window chose by residual
  standard error, which is in the units of y, and (alpha*E)^2 crosses four or
  five decades over an absorption edge, so a flat piece of sub-gap tail always
  won against the edge itself.

Each of those has a check here that fails if it comes back.

Usage:
    python tests/validate_tauc.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np

from tmm.bandgap import HC_EV_NM, e04_bandgap, tauc_bandgap
from tmm.fitutils import best_linear_window
from tmm.materials import MaterialDatabase

DATA = Path(__file__).resolve().parent.parent / "data" / "nk_optical_constants.xlsx"

PASS, FAIL = [], []


def check(name, ok, detail=""):
    (PASS if ok else FAIL).append(name)
    print(f"  {'PASS' if ok else 'FAIL'}  {name:<58} {detail}")


def synthetic(eg_ev=1.60, tail_alpha=0.0, lam_nm=None, amplitude=2.0e5):
    """
    A direct-allowed absorber with a known gap, as tabulated k.

    (alpha*E)^2 = A*(E - Eg) above the gap by construction, so the exact answer
    is Eg. tail_alpha adds a flat sub-gap floor, which is the defect that used
    to capture the fit.
    """
    lam = np.arange(325.0, 1000.0, 1.0) if lam_nm is None else np.asarray(lam_nm, float)
    E = HC_EV_NM / lam
    alpha = np.where(E > eg_ev, amplitude * np.sqrt(np.maximum(E - eg_ev, 0.0)) / E, 0.0)
    alpha = alpha + tail_alpha
    k = alpha * lam * 1e-7 / (4 * np.pi)
    return lam, k


print("Tauc extraction")
print("=" * 78)

# --- 1. exact recovery on data built to a known gap --------------------------
for eg in (1.20, 1.60, 2.10):
    # The grid reaches below every gap. 1.20 eV is 1033 nm, past the default
    # 999 nm, and passed here until 5.4.9 by extrapolating from data that held
    # no edge; such data is refused now (section 11).
    lam, k = synthetic(eg, lam_nm=np.arange(325.0, 1200.0, 1.0))
    t = tauc_bandgap(lam, k)
    check(f"recovers a synthetic gap of {eg:.2f} eV",
          np.isfinite(t.eg_ev) and abs(t.eg_ev - eg) < 0.02,
          f"got {t.eg_ev:.4f} eV, R2={t.r2:.4f}, {t.n_points} points")

# --- 2. it is the fitted line's intercept, not where the data leaves zero ----
lam, k = synthetic(1.60)
t = tauc_bandgap(lam, k)
E = HC_EV_NM / lam
first_positive = float(np.min(E[k > 0]))
check("Eg is the fit's x-intercept, not the first point with k > 0",
      np.isfinite(t.eg_ev) and abs(t.eg_ev - 1.60) < 0.02,
      f"Eg={t.eg_ev:.4f}, lowest E with k>0 is {first_positive:.4f}")
check("the intercept equals -b/m of the reported line",
      abs(t.eg_ev - (-t.fit_intercept / t.fit_slope)) < 1e-9)

# --- 3. a sub-gap floor does not capture the fit -----------------------------
lam, k = synthetic(1.60, tail_alpha=3.0e3)
t = tauc_bandgap(lam, k)
check("a 3e3 /cm sub-gap floor does not drag the fit onto the tail",
      np.isfinite(t.eg_ev) and abs(t.eg_ev - 1.60) < 0.10,
      f"got {t.eg_ev:.4f} eV, window {t.fit_window_ev}")

# --- 4. the window is not clamped to the onset band --------------------------
lam, k = synthetic(1.60)
t = tauc_bandgap(lam, k, start_span_ev=0.05, max_span_ev=0.35)
span = (t.fit_window_ev[1] - t.fit_window_ev[0]) if t.fit_window_ev else 0.0
check("the fitted window may exceed the 0.05 eV start band",
      span > 0.05, f"window spans {span:.3f} eV over {t.n_points} points")

# Noise on purpose. On an exactly straight line every window has zero residual
# scatter, the F test that defines the indistinguishable set divides by it, and
# which window comes back is decided by floating-point dust rather than by the
# rule under test.
rng = np.random.default_rng(0)
x = np.linspace(0.0, 10.0, 200)
y = 3.0 * x + 1.0 + rng.normal(0.0, 0.05, x.size)
for mode in ("rse", "r2_longest"):
    w = best_linear_window(x, y, min_points=5, search=slice(0, 20), select=mode)
    check(f"search slice bounds the window's start, not its end ({mode})",
          w.stop > 19, f"starts at {w.start}, ends at index {w.stop} of 199")

# --- 5. the length rule: longest inside the R2 tolerance, not min_points -----
check("selection does not collapse to the 5-point minimum",
      t.n_points > 5, f"{t.n_points} points chosen")

# --- 6. real absorbers land on the gap their name declares -------------------
print()
print("bundled absorbers, against the gap in their own name")
db = MaterialDatabase(str(DATA))
labelled = []
for name in db.names:
    if "[" in name and "]" in name:
        try:
            labelled.append((name, float(name.split("[")[1].split("]")[0])))
        except ValueError:
            pass

worst, checked, agree = None, 0, 0
for name, label in labelled:
    lam, _n, k = db.raw_columns(name)
    t = tauc_bandgap(lam, k)
    if not np.isfinite(t.eg_ev) or t.warning:
        continue                       # warned results are excluded by design
    checked += 1
    diff = abs(t.eg_ev - label)
    if diff <= 0.10:
        agree += 1
    if worst is None or diff > worst[1]:
        worst = (name, diff, t.eg_ev, label)
print(f"  {agree} of {checked} unwarned labeled absorbers within 0.10 eV of their label")
if worst:
    print(f"  worst: {worst[0]} gives {worst[2]:.3f} against {worst[3]:.2f}")
check("at least 85% of unwarned labeled absorbers match their own label",
      checked > 0 and agree / checked >= 0.85, f"{agree}/{checked}")

# --- 7. Tauc sits at or just below E04, where both are available -------------
offsets = []
for name, _label in labelled:
    lam, _n, k = db.raw_columns(name)
    t, e = tauc_bandgap(lam, k), e04_bandgap(lam, k)
    if np.isfinite(t.eg_ev) and np.isfinite(e.eg_ev) and not t.warning:
        offsets.append(e.eg_ev - t.eg_ev)
offsets = np.array(offsets)
# The two conventions are independent: E04 reads a threshold off the data, Tauc
# extrapolates a line. Agreement between them is the check. Before 4.39 they
# disagreed by up to 0.9 eV. They now straddle zero with a median of +0.004 eV,
# so the old claim that E04 always sits above Tauc is not asserted here; the
# 0.15 eV bound is the same one that raises the warning.
check("E04 and Tauc agree to 0.15 eV for every unwarned absorber",
      offsets.size > 0 and float(np.abs(offsets).max()) <= 0.15,
      f"E04 - Tauc runs {offsets.min():+.3f} to {offsets.max():+.3f} eV over {offsets.size}")
check("the median E04 - Tauc offset is under 20 meV",
      offsets.size > 0 and abs(float(np.median(offsets))) < 0.02,
      f"median {np.median(offsets):+.4f} eV")

# --- 8. the prefix-sum window search agrees with a plain loop ----------------
# The R2 selection computes every window's fit from running sums rather than one
# least-squares call each, which is what took solve_shift_for_gap from 18 s to
# under 1 s. This checks that shortcut against an independent implementation.
def reference_r2_longest(x, y, min_points=5, max_points=None, lo=0, hi=None,
                         tol=1e-3):
    hi = len(x) if hi is None else hi
    best = []
    for i in range(lo, hi - min_points + 1):
        top = len(x) if max_points is None else min(len(x), i + max_points)
        for j in range(i + min_points - 1, top):
            xs, ys = x[i:j + 1], y[i:j + 1]
            m, b = np.polyfit(xs, ys, 1)
            if m <= 0:
                continue
            ss_res = float(np.sum((ys - (m * xs + b)) ** 2))
            ss_tot = float(np.sum((ys - ys.mean()) ** 2))
            best.append((1.0 - ss_res / ss_tot, j - i + 1, i, j, -b / m))
    if not best:
        return None
    top_r2 = max(c[0] for c in best)
    near = [c for c in best if c[0] >= top_r2 - tol]
    return max(near, key=lambda c: (c[1], c[0]))


rng = np.random.default_rng(3)
xr = np.linspace(1.5, 2.2, 240)
yr = np.where(xr > 1.7, 4.0e10 * (xr - 1.7), 0.0) + rng.normal(0, 2.0e8, xr.size)
ref = reference_r2_longest(xr, yr, min_points=5, max_points=120, lo=0, hi=40)
got = best_linear_window(xr, yr, min_points=5, max_points=120,
                         search=slice(0, 40), select="r2_longest",
                         r2_tolerance=1e-3)
check("the prefix-sum search picks the same window as a plain loop",
      ref is not None and (got.start, got.stop) == (ref[2], ref[3]),
      f"got ({got.start}, {got.stop}), reference {(ref[2], ref[3]) if ref else None}")
check("and the same x-intercept",
      ref is not None and abs(got.x_intercept - ref[4]) < 1e-6,
      f"{got.x_intercept:.6f} vs {ref[4]:.6f}" if ref else "")

# --- 9. the shift solver stays interactive ------------------------------------
# It calls tauc_bandgap on a 160-point grid, so a slow extraction is felt as a
# frozen dialog rather than as a slow number. 18 s before the prefix-sum search.
import time

from tmm.bandgap import solve_shift_for_gap

_db = MaterialDatabase(str(DATA))
_lam = _db.wavelength
_k = np.imag(_db.nk("FAPbI\u2083 [1.50] (Ndione 2016)", _lam))
_t0 = time.perf_counter()
_delta, _achieved, _msg = solve_shift_for_gap(_lam, _k, 1.60)
_elapsed = time.perf_counter() - _t0
check("solve_shift_for_gap answers in under 3 s",
      _elapsed < 3.0, f"{_elapsed:.2f} s, shift {_delta:+.2f} nm")

# --- 10. the warning fires where it should -----------------------------------
# A column whose alpha never falls below the onset was warned here until 5.4.9,
# CsPbI3 alpha-phase on Si (Yuan 2020) and before it MAPbI3 (Ball 2015). It is
# refused now, which section 11 checks.
lam, k = synthetic(1.60)
t = tauc_bandgap(lam, k)
check("a clean synthetic absorber carries no warning", not t.warning, t.warning)

# A flat sub-gap plateau that grazes the E04 threshold, as the Leguy 2016
# MAPbBr3 and MAPbCl3 crystals have from their ellipsometry model, is not an
# edge: alpha never climbs past it. It used to put MAPbBr3 at 1.62 eV.
lam, k = synthetic(2.30)
clean = e04_bandgap(lam, k).eg_ev
plateau = np.where((lam > 600) & (lam < 900), 1.06e4, 8.0e3)
E = HC_EV_NM / lam
alpha = np.where(E > 2.30, 2.0e5 * np.sqrt(np.maximum(E - 2.30, 0.0)) / E, 0.0) + plateau
got = e04_bandgap(lam, alpha * lam * 1e-7 / (4 * np.pi)).eg_ev
check("a sub-gap plateau grazing 1e4 /cm is passed over for the real edge",
      abs(got - clean) < 0.03, f"{got:.3f} eV against {clean:.3f} eV clean")

# --- 11. no absorption edge inside the data, no gap --------------------------
# Refused with the reason, for the two reasons e04_bandgap refuses. Both used
# to come back as a number with a warning, and on the 304 workbook columns not
# one of those numbers was a gap (5.4.9).
lam, k = synthetic(1.60, lam_nm=np.arange(325.0, 701.0, 1.0))
t = tauc_bandgap(lam, k)
check("data that stops above the gap is refused",
      not np.isfinite(t.eg_ev) and "lies beyond the data" in t.message, t.message[:70])
# An ideal edge cut short still extrapolates correctly, but nothing in the data
# tells it from a sub-gap floor or free-carrier absorption, and on the workbook
# every such column gave nonsense. Fitting it anyway is a deliberate choice,
# made by raising the onset past the red end, as the bandgap dialog says.
t = tauc_bandgap(lam, k, onset_alpha_cm1=6.0e4)
check("and fitted when the onset is raised past its red end",
      np.isfinite(t.eg_ev) and abs(t.eg_ev - 1.60) < 0.02, f"{t.eg_ev:.4f} eV")

lam, k = synthetic(1.60, amplitude=2.0e3)
t = tauc_bandgap(lam, k)
check("an absorber that never reaches the onset is refused",
      not np.isfinite(t.eg_ev) and "never reaches" in t.message, t.message[:70])
t = tauc_bandgap(lam, k, onset_alpha_cm1=100.0)
check("and is fitted once the onset is lowered to suit it",
      np.isfinite(t.eg_ev) and abs(t.eg_ev - 1.60) < 0.02 and not t.warning,
      f"{t.eg_ev:.4f} eV")

lam, k = synthetic(1.60)
check("a column ending in k = 0 below its gap has its edge inside it",
      np.isfinite(tauc_bandgap(lam, k).eg_ev) and k[-1] == 0.0)

for name in ("CsPbI₃ α-phase on Si (Yuan 2020)", "InSb (Djurišić 2000)"):
    lam, _n, k = db.raw_columns(name)
    t = tauc_bandgap(lam, k)
    check(f"{name} is refused, with the reason",
          not np.isfinite(t.eg_ev) and "lies beyond the data" in t.message,
          t.message[:70])

print()
print("=" * 78)
print(f"{len(PASS)} passed, {len(FAIL)} failed")
if FAIL:
    for f in FAIL:
        print("  FAILED:", f)
raise SystemExit(1 if FAIL else 0)

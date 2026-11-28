"""
One fit window for every device (5.4.7).

With several devices loaded, the IQE analysis fits all of them over one window
per analysis, so they are compared on the same stretch of spectrum. The window
is the one, of those the devices chose for themselves, that fits all of them
best. Checked here on copies of the bundled synthetic device, each with its own
noise and collection scale, so their own windows differ.
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("OPTIQE_SETTINGS_SCOPE", "validate_common_windows")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from tmm.collection import (COMMON_PREFIX, HAND_SET_PREFIX, WINDOW_KEYS, _fit_of, _own_window,
                            _refit, _scatter, _usable, analyze_measurement,
                            apply_common_windows, common_windows, window_candidates)
from tmm.example_device import (EXAMPLE_ACTIVE, EXAMPLE_GLASS_MM, EXAMPLE_LAYERS,
                                EXAMPLE_THICKNESSES, build_example)
from tmm.materials import MaterialDatabase

_failures = []


def check(label, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {label:62} {detail}")
    if not ok:
        _failures.append(label)


db = MaterialDatabase(str(ROOT / "data" / "nk_optical_constants.xlsx"))
ex = build_example(db)
n_ex = db.stack_nk(EXAMPLE_LAYERS, ex.lam_nm)


def analyse(label, eqe):
    return analyze_measurement(
        label, ex.lam_nm, eqe, ex.reflectance, n=n_ex, lam=ex.lam_nm,
        base_thicknesses=np.array(EXAMPLE_THICKNESSES, float),
        active_layer=EXAMPLE_ACTIVE, k_absorber=n_ex[:, EXAMPLE_ACTIVE].imag,
        n0=1.0, is_front_glass=True, d_front_nm=EXAMPLE_GLASS_MM * 1e6,
        use_modeled_T=True, mode="rt_tf")


# Three devices that lose collection towards the red by different amounts, as
# cells with different diffusion lengths do, each with its own noise.
rng = np.random.default_rng(7)
red = np.clip((ex.lam_nm - 550.0) / 300.0, 0.0, None)
results = [analyse(f"device {i}",
                   np.clip(ex.eqe * (1.0 - c * red) + rng.normal(0, 0.008, ex.eqe.size),
                           0, None))
           for i, c in enumerate((0.0, 0.25, 0.5))]

print("\n=== 1. On their own, the devices land in different windows ===")
own = {k: [_own_window(r, k) for r in results] for k in WINDOW_KEYS}
differs = [k for k in WINDOW_KEYS
           if len({None if w is None else tuple(np.round(w, 3)) for w in own[k]}) > 1]
check("at least one analysis has windows that differ between devices",
      bool(differs), ", ".join(differs) or "all identical")

print("\n=== 2. One window each, for all of them ===")
shared = common_windows(results)
check("a common window is found for the strong fit", "strong" in shared,
      str(shared.get("strong")))
check("and it is one the devices chose for themselves",
      any(w is not None and np.allclose(w, shared["strong"], rtol=1e-8) for w in own["strong"]))
# the chosen one is the best of the candidates by the stated score
scores = []
for w in window_candidates(results, "strong"):
    total = 0.0
    for r in results:
        f = _refit(r, "strong", w)
        o = _scatter(r.strong, "strong")
        total = np.inf if not _usable(f, "strong") else total + _scatter(f, "strong") / o
    scores.append((total, w))
best = min(scores)[1]
check("and the one with the least total relative scatter",
      np.allclose(best, shared["strong"], atol=1e-5), f"{best}")
SPREAD = {"strong": ("fc0_lo", "fc0_hi"), "moment": ("fc0_lo", "fc0_hi"),
          "weak": ("mean_fc_lo", "mean_fc_hi"), "urbach": ("EU_lo_eV", "EU_hi_eV")}


def half_spread(fit, key):
    if fit is None:
        return np.nan
    lo, hi = SPREAD[key]
    return 0.5 * (getattr(fit, hi) - getattr(fit, lo))


own_half = {k: [half_spread(_fit_of(r, k), k) for r in results] for k in shared}
apply_common_windows(results, shared)
for key in shared:
    lo, hi = sorted(shared[key])
    ws = [_own_window(r, key) for r in results]
    # a fit reports the span of the points it used inside the window, which can
    # stop short of the window's ends on one device and not another
    check(f"after it, every device's {key} fit sits inside that window",
          all(w is not None and lo - 1e-6 * abs(lo) <= min(w) and max(w) <= hi * (1 + 1e-6)
              for w in ws), f"{lo:.4g}-{hi:.4g}")
notes = [n for r in results for n in r.notes]
check("the fits say the window is shared, not set by hand",
      any(n.startswith(COMMON_PREFIX) for n in notes)
      and not any(n.startswith(HAND_SET_PREFIX) for n in notes))
check("and every fC(0) stays inside [0, 1], as the search's own would",
      all(0.0 <= r.strong.fc0 <= 1.0 for r in results if "strong" in shared),
      ", ".join(f"{r.strong.fc0:.4f}" for r in results))
# A fit over one given window has no near-best windows to spread across, so its
# systematic error came out as zero, and the fC tab's constraint then took the
# slope as exact. Each device keeps the window-choice spread its own search found.
for key, halves in own_half.items():
    now = [half_spread(_fit_of(r, key), key) for r in results]
    check(f"the {key} fits keep their own systematic spread",
          all(not np.isfinite(h) or abs(n - h) <= 1e-12 * max(1.0, abs(h))
              for h, n in zip(halves, now))
          and any(np.isfinite(n) and n > 0 for n in now),
          ", ".join(f"{n:.3g}" for n in now))
check("and fC'(0) against the moment still has an error bar",
      all(r.strong_moment is None or not np.isfinite(r.strong_moment.fc0)
          or r.strong_moment.fc_prime_hi > r.strong_moment.fc_prime_lo
          for r in results))

print("\n=== 3. One device has nothing to share ===")
check("a single device gets no common window", common_windows(results[:1]) == {})

print()
if _failures:
    print(f"{len(_failures)} FAILED: " + ", ".join(_failures))
    sys.exit(1)
print("all checks passed")

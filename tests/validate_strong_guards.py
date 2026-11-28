"""
Guards on the strong-absorption intercept, added in 5.2.8.

All three came out of one measured cell whose fC(0) panel looked wrong and was:
a 250 nm perovskite on a 5 nm wavelength grid, where the shortest absorption
length in the whole scan is 95 nm. Nothing in that measurement generates
carriers near the illuminated face, so every admissible window sits in the
middle of the film, and the search returned a window 2 nm wide sitting 85 nm
from the origin. It reported fC(0) = -0.80 and drew a confident dashed line.

  1. an intercept below zero is rejected the same way one above one already was
  2. the lever arm, window distance from the origin over window width, is named
  3. so is a scan that never brings generation near the front

None of the three changes a number that was already supported. That is what the
last section checks.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tmm.collection import (FRONT_REACH_FRAC, LEVER_ARM_RATIO, strong_fit,
                            strong_fit_on_depth)
from tmm.fitutils import best_linear_window

PASS, FAIL = [], []


def check(name, ok, detail=""):
    (PASS if ok else FAIL).append(name)
    mark = "PASS" if ok else "FAIL"
    line = f"  {mark}  {name:<62}"
    print(line if not detail else line + "  " + detail)


# --- 1. the lower intercept bound ------------------------------------------
x = np.linspace(80.0, 200.0, 40)
y = -0.8 + 0.006 * x                     # crosses zero at 133 nm, intercept -0.8
fit = strong_fit_on_depth(x, y, thickness_nm=400.0)
check("a negative intercept is not reported as if it were measured",
      fit.fc0 >= 0.0 or bool(fit.unsupported),
      f"fc0 = {fit.fc0:.3f}")
check("the search itself can be told to reject one",
      not np.isfinite(best_linear_window(x, y, min_points=5, slope_sign=None,
                                         require_positive_slope=False,
                                         min_intercept=0.0).slope))
check("and accepts it when the bound is left off",
      np.isfinite(best_linear_window(x, y, min_points=5, slope_sign=None,
                                     require_positive_slope=False).slope))

# every window of this line extrapolates below zero, so the fallback fires and
# has to say which bound it is
forced = strong_fit_on_depth(np.linspace(80.0, 120.0, 30),
                             -0.8 + 0.006 * np.linspace(80.0, 120.0, 30),
                             thickness_nm=400.0, min_fc0=0.0, max_fc0=1.0)
check("the fallback message names the bound that was missed",
      "fc(0) >= 0" in forced.message, forced.message[:58])
check("and the result carries the flag",
      bool(forced.unsupported), repr(forced.unsupported))

# --- 2. the lever arm -------------------------------------------------------
# The arm is a property of the window the search settled on, not of the data
# handed in, so it is checked through a hand-set window where that window is
# exactly what was asked for. A searched window on noiseless data is always the
# shortest one allowed, which would make the "inside the ratio" half of this
# impossible to construct.
d = 400.0
x = np.linspace(20.0, 180.0, 160)
y = 0.7 - 0.0005 * x
near = strong_fit_on_depth(x, y, thickness_nm=d, window=(120.0, 125.0))
check("the far window was actually fitted", np.isfinite(near.fc0),
      f"fc0 = {near.fc0:.3f}")
check("a window carried far past its own width is flagged",
      "past a" in (near.unsupported or ""), repr(near.unsupported))
w_lo, w_hi = near.window_nm
expected = f"{w_lo / (w_hi - w_lo):.0f}x"
check("the flag names the lever arm", expected in (near.unsupported or ""),
      f"{w_lo:.0f} nm out over a {w_hi - w_lo:.0f} nm window, {expected}")
check("the message says the same in words",
      "carried" in near.message and "from x = 0" in near.message)
check("a hand-set window keeps its own heading as well",
      near.message.startswith("window set by hand"), near.message[:40])

# the ratio is the threshold it says it is: a window whose near edge is just
# inside LEVER_ARM_RATIO spans is not flagged for the lever arm
span = 40.0
lo = LEVER_ARM_RATIO * span * 0.9
ok_arm = strong_fit_on_depth(x, y, thickness_nm=d, window=(lo, lo + span))
check("the near window was actually fitted", np.isfinite(ok_arm.fc0),
      f"fc0 = {ok_arm.fc0:.3f}")
check("a window inside the ratio is not flagged for the arm",
      "past a" not in (ok_arm.unsupported or ""), repr(ok_arm.unsupported))
check("and its message does not claim one either",
      "carried" not in ok_arm.message)

# --- 3. the front is never probed ------------------------------------------
d = 250.0
x = np.linspace(0.4 * d, 0.6 * d, 30)          # closest is 0.4 d, well past 0.15 d
y = 0.9 - 0.0008 * x
never = strong_fit_on_depth(x, y, thickness_nm=d)
check("a scan that never generates near the front says so",
      "illuminated face" in never.message, never.message[-70:])
check("the closest approach is quoted in whole nanometers",
      f"{0.4 * d:.0f} nm to the" in never.message)

x = np.linspace(0.05 * d, 0.45 * d, 30)        # closest is 0.05 d, inside the rule
y = 0.9 - 0.0008 * x
reaches = strong_fit_on_depth(x, y, thickness_nm=d)
check("a scan that does reach the front is left alone",
      "illuminated face" not in reaches.message)
check("FRONT_REACH_FRAC is the fraction the rule advertises",
      0.0 < FRONT_REACH_FRAC < 0.5, f"{FRONT_REACH_FRAC}")

# --- 4. a supported fit is untouched ---------------------------------------
# alpha^-1 from d/10 to d/2 on a 400 nm absorber, a clean falling line
d = 400.0
alpha_inv = np.linspace(0.08 * d, 0.55 * d, 60)
truth_fc0, truth_slope = 0.94, -3.0e-4
y = truth_fc0 + truth_slope * alpha_inv
alpha = 1e7 / alpha_inv
good = strong_fit(alpha, y, thickness_nm=d)
check("a supported fit is not flagged", not good.unsupported,
      repr(good.unsupported))
check("and still returns the intercept it should",
      abs(good.fc0 - truth_fc0) < 5e-3, f"{good.fc0:.4f} vs {truth_fc0}")
check("and the slope",
      abs(good.fc_prime - truth_slope) < 1e-5, f"{good.fc_prime:.3e}")
check("its message carries neither new sentence",
      "carried" not in good.message and "illuminated face" not in good.message,
      good.message or "(empty)")

# a hand-set window inside the supported region carries no extra sentence
hand = strong_fit(alpha, y, thickness_nm=d, window=(0.30 * d, 0.50 * d))
check("a supported hand-set window says only that it was set by hand",
      hand.message == f"window set by hand, {0.30 * d:.0f}-{0.50 * d:.0f} nm",
      hand.message)

# --- 5.4.16: the lever arm read against the tied windows' fC(0) range ------
from tmm.collection import FC0_SPREAD_LIMIT, _lever_grade  # noqa: E402

text, flagged = _lever_grade((150.0, 190.0), 0.90, 0.95, 40)
check("a long lever arm quotes the tied windows' fC(0) range",
      "the 40 tied windows give fC(0) 0.900 to 0.950" in text, text)
check("and is only a caution when they agree within the limit", not flagged,
      f"half-width 0.025 against {FC0_SPREAD_LIMIT}")
text, flagged = _lever_grade((150.0, 190.0), 0.80, 0.95, 40)
check("but unsupported when they do not", flagged, text)
text, flagged = _lever_grade((150.0, 190.0), np.nan, np.nan, 1)
check("and unsupported when there are no tied windows to judge by",
      flagged and "tied" not in text, text)
text, flagged = _lever_grade((150.0, 300.0), 0.80, 0.95, 40)
check("a window close to the origin is neither", text == "" and not flagged)

print()
print(f"{len(PASS)} passed, {len(FAIL)} failed")
if FAIL:
    for name in FAIL:
        print("   failed:", name)
    sys.exit(1)
print()
print("all checks passed")

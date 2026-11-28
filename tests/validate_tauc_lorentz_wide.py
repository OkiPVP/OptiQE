"""
Tauc-Lorentz eps1 closed form against a principal-value Kramers-Kronig transform of eps2 (mpmath, 30 digits),
over the whole box the R,T fit may sample (oscillator.bounds: C up to 2*E0).

Audit 2026-11-26: eps1 took sqrt(E0^2 - C^2/2) and then squared it; for sqrt(2)*E0 < C < 2*E0 the square
root is NaN, so eps1 was NaN over part of the allowed range. Only gamma^2 enters the formula.
"""
import sys
import warnings
from pathlib import Path

import mpmath as mp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from tmm import oscillator as O  # noqa: E402

mp.mp.dps = 30


def eps1_ref(E, A, E0, C, Eg):
    E, A, E0, C, Eg = map(mp.mpf, (E, A, E0, C, Eg))

    def g(x):
        return x * A * E0 * C * (x - Eg) ** 2 / (x * ((x ** 2 - E0 ** 2) ** 2 + C ** 2 * x ** 2))

    if E <= Eg:
        val = mp.quad(lambda x: g(x) / (x ** 2 - E ** 2), [Eg, E0, 10 * E0, mp.inf])
    else:
        gE = g(E)
        val = mp.quad(lambda x: (g(x) - gE) / (x ** 2 - E ** 2), [Eg, E, max(E0, E + 1), mp.inf])
        val += gE * mp.log((E + Eg) / (E - Eg)) / (2 * E)
    return float(2 / mp.pi * val)


def main() -> int:
    warnings.simplefilter("error")
    rng = np.random.default_rng(3)
    worst, n_wide = 0.0, 0
    for _ in range(40):
        E0 = rng.uniform(1.5, 8)
        C = rng.uniform(0.05, 1.99 * E0)
        Eg = rng.uniform(0.3, 0.98 * E0)
        A = rng.uniform(1, 200)
        n_wide += C > np.sqrt(2) * E0
        Es = np.r_[rng.uniform(0.2, 12, 3), Eg * 1.001, Eg * 0.999]
        got = O.tauc_lorentz_eps1(Es, A, E0, C, Eg)
        for e, v in zip(Es, got):
            ref = eps1_ref(e, A, E0, C, Eg)
            worst = max(worst, np.inf if not np.isfinite(v) else abs(v - ref) / max(abs(ref), 1e-3))
    ok = worst < 1e-9 and n_wide > 0
    print(f"[{'PASS' if ok else 'FAIL'}] TL eps1 vs PV transform, 40 parameter sets ({n_wide} with C > sqrt(2) E0): "
          f"worst relative error {worst:.1e}")
    print("ALL PASS" if ok else "1 FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

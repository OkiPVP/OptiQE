"""
Coherent transfer matrix against a 60-digit characteristic-matrix solve (mpmath), thick absorbers included.

Audit 2026-11-26: exp(-i*phase) in the layer matrix overflowed once a coherent layer had
4*pi*k*d/lambda > 1418 (10 um of c-Si at 300 nm): R came out NaN. physics.coherent_stack now takes
exp(Im(phase)) out of every layer matrix and carries it as a logarithm.
Checks: 120 random stacks (thin to 1 mm, k 0 to 6) agree with mpmath to 1e-9 in R and T with no
floating-point warning; a 1 mm metal gives T = 0 and the bare-surface R; behind 20 um of c-Si at
300-400 nm (NaN before) R equals R with Si as a semi-infinite exit medium and the profile is finite.
"""
import sys
import warnings
from pathlib import Path

import mpmath as mp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from tmm import physics as P  # noqa: E402

mp.mp.dps = 60


def mp_rt(ns, ds, lam):
    """R, T at normal incidence, Macleod characteristic matrix with N = n - ik, 60 digits."""
    k0 = 2 * mp.pi / lam
    M = mp.matrix([[1, 0], [0, 1]])
    for n, d in zip(ns[1:-1], ds[1:-1]):
        n = mp.mpc(n.real, -n.imag)
        dl = k0 * n * d
        M = M * mp.matrix([[mp.cos(dl), 1j * mp.sin(dl) / n], [1j * n * mp.sin(dl), mp.cos(dl)]])
    n0, ns_ = mp.mpc(ns[0].real, 0), mp.mpc(ns[-1].real, 0)
    B = M[0, 0] + M[0, 1] * ns_
    C = M[1, 0] + M[1, 1] * ns_
    return float(abs((n0 * B - C) / (n0 * B + C)) ** 2), float(ns_.real / n0.real * abs(2 * n0 / (n0 * B + C)) ** 2)


def solve(ns, ds, lam):
    n = np.array([ns], complex).repeat(lam.size, 0)
    S, R, Tamp, SP, SD = P.coherent_stack(n, np.asarray(ds, float), lam)
    return n, R, np.real(n[:, -1]) / np.real(n[:, 0]) * np.abs(Tamp) ** 2, SP, SD


def main() -> int:
    warnings.simplefilter("error")
    fails = 0
    lam = np.array([300.0, 550.0, 1000.0])
    rng = np.random.default_rng(1)
    worst = 0.0
    for _ in range(120):
        L = int(rng.integers(3, 7))
        ns = [1.0 + 0j] + [complex(rng.uniform(1.2, 4.5), rng.choice([0, rng.uniform(0, 0.5), rng.uniform(0, 6)]))
                           for _ in range(L - 2)] + [complex(rng.uniform(1.0, 2.0), 0)]
        ds = [0.0] + list(rng.choice([rng.uniform(1, 300), rng.uniform(300, 5000), 10 ** rng.uniform(4, 6)],
                                     size=L - 2)) + [0.0]
        _, R, T, _, _ = solve(ns, ds, lam)
        for j, lm in enumerate(lam):
            Rm, Tm = mp_rt(ns, ds, lm)
            worst = max(worst, abs(R[j] - Rm), abs(T[j] - Tm))
    ok = worst < 1e-9
    fails += not ok
    print(f"[{'PASS' if ok else 'FAIL'}] 120 random stacks vs mpmath: worst |dR|, |dT| {worst:.1e}")

    _, R, T, _, _ = solve([1, 0.2 + 8j, 1.5], [0, 1e6, 0], lam)
    r_bare = abs((1 - (0.2 + 8j)) / (1 + (0.2 + 8j))) ** 2
    ok = np.all(T == 0) and np.allclose(R, r_bare, rtol=0, atol=1e-12)
    fails += not ok
    print(f"[{'PASS' if ok else 'FAIL'}] 1 mm metal: T {T}, R {R[0]:.6f} (bare surface {r_bare:.6f})")

    lam2 = np.array([300.0, 350.0, 400.0])
    n, R, T, SP, SD = solve([1, 2.0 + 0.01j, 5.0 + 4.2j, 1.5], [0, 100, 2e4, 0], lam2)
    _, R_semi, _, _, _ = solve([1, 2.0 + 0.01j, 5.0 + 4.2j], [0, 100, 0], lam2)
    A, _ = P.field_and_absorption_profile(n, np.array([0, 100, 2e4, 0.0]), lam2, np.ones(3, complex), SP, SD,
                                          want_profile=False)
    ok = np.all(np.isfinite(A)) and np.max(np.abs(R - R_semi)) < 1e-12 and np.all(T == 0)
    fails += not ok
    print(f"[{'PASS' if ok else 'FAIL'}] 20 um c-Si (NaN before): R {np.round(R, 6)} = semi-infinite "
          f"{np.round(R_semi, 6)}, T 0, A finite")
    print("ALL PASS" if not fails else f"{fails} FAILED")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())

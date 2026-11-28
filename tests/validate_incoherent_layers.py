"""
Validation of incoherent layers inside the stack (tmm.incoherent, 5.4.7).

The checks are the ones that would catch a wrong derivation, and one that ties
the result to physics rather than to another implementation:

  1. Nothing moves for a stack without interior incoherent layers. run_tmm keeps
     its old path, and the new solver, forced onto such a stack, agrees with it.
  2. Energy. R + T + sum(A) = 1 exactly while the incoherent layers are lossless,
     and departs from it only at the size of their own k when they absorb.
  3. The reference. Kurt Taretto's tmm_core.py, the transcription of the
     notebook in which this was first implemented, kept in tests/reference.
     R, T and every layer's absorbance must agree on random stacks.
  4. What incoherence means. Averaging coherent solves over a full fringe period
     of the incoherent layer's thickness must give the incoherent answer.
  5. The profile. Integrated over each layer it returns that layer's absorbance,
     the incoherent layers included, and x runs over them in order.

Usage:
    python tests/validate_incoherent_layers.py
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE / "reference"))

import numpy as np

from tmm.incoherent import solve_incoherent
from tmm.materials import MaterialDatabase
from tmm.stack import front_stack_transmission, run_tmm

import tmm_core as ref

DATA_DIR = HERE.parent / "data"
_failures = []


def check(label, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {label:62} {detail}")
    if not ok:
        _failures.append(label)
    return ok


def device(lam):
    """The bundled p-i-n stack, glass superstrate in front."""
    db = MaterialDatabase(str(DATA_DIR / "nk_optical_constants.xlsx"))
    names = ["Glass [soda-lime, 10 ppm Fe] (Vogt 2016)", "ITO (Minenkov 2024)",
             "Meo2PACZ", "FAPbI₃ [1.56] (Ndione 2016)", "PCBM (Gevaerts 2011)",
             "BCP (Liu 2005)", "Ag (Ciesielski 2017)", "Air"]
    n = db.stack_nk([db.resolve(m) for m in names], lam)
    th = np.array([0, 124, 3, 600, 20, 5, 80, 0], float)
    return n, th


def reduction():
    print("\n=== 1. Nothing moves without interior incoherent layers ===")
    lam = np.arange(330.0, 851.0, 5.0)
    n, th = device(lam)
    a = run_tmm(n, th, lam, is_front_glass=True, d_front_nm=1.1e6)
    b = run_tmm(n, th, lam, is_front_glass=True, d_front_nm=1.1e6,
                incoherent=[False] * len(th))
    check("run_tmm with all flags False is the old solve, to the bit",
          np.array_equal(a.R, b.R) and np.array_equal(a.layer_absorbance, b.layer_absorbance))
    R, T, A, _ = solve_incoherent(n, th, lam, None, is_front_glass=True, d_front_nm=1.1e6)
    d = max(np.max(np.abs(R - a.R)), np.max(np.abs(T - a.T)),
            np.max(np.abs(A - a.layer_absorbance)))
    # not zero: the old front slab takes the interface transmittance squared,
    # the network the product of the two directions, which differ at O(k) of
    # the glass, 1e-7 here
    check("the new solver agrees with the old one on the same stack", d < 1e-5, f"{d:.1e}")

    # and with a back slab too: the same stack reversed, glass at the back
    nr, thr = n[:, ::-1].copy(), th[::-1].copy()
    a = run_tmm(nr, thr, lam, is_front_glass=False, is_back_incoherent=True,
                d_back_nm=1.1e6)
    R, T, A, _ = solve_incoherent(nr, thr, lam, None, is_front_glass=False,
                                  is_back_incoherent=True, d_back_nm=1.1e6)
    d = max(np.max(np.abs(R - a.R)), np.max(np.abs(T - a.T)),
            np.max(np.abs(A - a.layer_absorbance)))
    check("... and with a glass substrate at the back", d < 1e-5, f"{d:.1e}")


def energy():
    print("\n=== 2. Energy ===")
    lam = np.linspace(350, 1000, 131)
    nk = [(1.5, 0), (2.0, 0), (1.9, 0.01), (2.6, 0.30), (2.1, 0.02), (1.45, 0), (1.9, 0.0),
          (2.2, 0.05), (1.0, 0)]
    n = np.array([[complex(a, b)] * len(lam) for a, b in nk]).T
    th = np.array([0, 116, 5, 361, 36, 20000, 80, 60, 0], float)
    inc = [False] * len(th)
    inc[5] = True
    # The absorbances come from integrating the field on a grid, as they always
    # have, so R + T + sum(A) carries that integration error whether or not a
    # layer is incoherent. The all-coherent solve of the same stack at the same
    # step is the baseline: the network must add nothing to it.
    r = run_tmm(n, th, lam, is_front_glass=False, incoherent=inc, step_nm=0.25)
    base = run_tmm(n, th, lam, is_front_glass=False, step_nm=0.25)
    e = float(np.max(np.abs(r.echeck - 1)))
    e0 = float(np.max(np.abs(base.echeck - 1)))
    check("R + T + sum(A) = 1 with a lossless incoherent layer, to the "
          "integration error the coherent solve has", e <= 1.1 * e0 + 1e-12,
          f"{e:.1e} against {e0:.1e}")

    n2 = n.copy()
    n2[:, 5] = 1.45 + 1e-4j
    r2 = run_tmm(n2, th, lam, is_front_glass=False, incoherent=inc)
    e2 = float(np.max(np.abs(r2.echeck - 1)))
    check("with k = 1e-4 in it the error is of that order, and reported", e2 < 1e-3, f"{e2:.1e}")
    check("... and the lossy layer absorbs", float(r2.layer_absorbance[5].min()) > 0)

    # two incoherent layers, front glass and back glass all at once
    inc2 = list(inc)
    inc2[2] = True
    r3 = run_tmm(n, th, lam, is_front_glass=True, d_front_nm=1e6, incoherent=inc2)
    e3 = float(np.max(np.abs(r3.echeck - 1)))
    check("two incoherent layers and a glass superstrate", e3 < 2e-3, f"{e3:.1e}")


def reference():
    print("\n=== 3. Against Kurt Taretto's tmm_core.py ===")
    rng = np.random.default_rng(7)
    worst = worst_a = 0.0
    for trial in range(12):
        L = int(rng.integers(5, 9))
        lam = np.linspace(380, 1000, 40)
        nk = [(1.5, 0.0)]
        for _ in range(L - 2):
            nk.append((float(rng.uniform(1.4, 2.8)), float(rng.choice([0.0, 0.0, rng.uniform(0, 0.4)]))))
        nk.append((1.0, 0.0))
        n_ref = np.array([[complex(a, b)] * len(lam) for a, b in nk])
        th = np.concatenate(([0.0], rng.uniform(5, 400, L - 2), [0.0]))
        inc = np.zeros(L, bool)
        j = int(rng.integers(1, L - 1))
        inc[j] = True
        th[j] = float(rng.uniform(2000, 50000))
        n_ref[j] = complex(float(rng.uniform(1.4, 1.6)), 0.0)   # lossless: exact in both
        active = [i for i in range(1, L - 1) if i != j][0]
        front = bool(trial % 2)
        st = ref.Stack(n=n_ref, t=th, active=active, lam=lam, incoherent=inc,
                       front_incoherent=front, d_front_mm=1.0, back_incoherent=False)
        rr = ref.solve(st, profile=False)
        ours = run_tmm(n_ref.T.copy(), th, lam, is_front_glass=front, d_front_nm=1e6,
                       incoherent=inc)
        worst = max(worst, np.max(np.abs(ours.R - rr.R)), np.max(np.abs(ours.T - rr.T)))
        worst_a = max(worst_a, np.max(np.abs(ours.layer_absorbance - rr.A)))
    check("R and T agree on 12 random stacks", worst < 1e-12, f"{worst:.1e}")
    # the reference integrates each layer in closed form, OptiQE on a 1 nm grid
    check("every A agrees, to OptiQE's own 1 nm integration error", worst_a < 2e-5,
          f"{worst_a:.1e}")


def phase_average():
    print("\n=== 4. Incoherent = coherent averaged over the layer's phase ===")
    # The front medium is index-matched to the ambient. With a reflecting
    # air|glass face in front, light returning to the stack after a bounce
    # meets the SAME thickness again, which an average taken afterwards keeps
    # and the incoherent chain (here, in tmm_core and in every incoherent TMM)
    # deliberately does not: the two then differ at second order, 3e-4 on this
    # stack. Without that face the single incoherent layer is the only phase,
    # and the Airy average must equal the chain exactly.
    worst = 0.0
    for lam0 in (420.0, 555.0, 730.0, 910.0):
        lam = np.array([lam0])
        nk = [(1.0, 0), (2.0, 0.0), (2.5, 0.2), (1.52, 0.0), (1.8, 0.01), (1.0, 0)]
        n = np.array([[complex(a, b)] for a, b in nk]).T
        th = np.array([0, 90, 200, 30000, 150, 0], float)
        inc = [False, False, False, True, False, False]
        r_inc = run_tmm(n, th, lam, is_front_glass=False, incoherent=inc)
        period = lam0 / (2 * 1.52)
        N = 256
        R = T = 0.0
        A = np.zeros(len(th))
        for i in range(N):
            t = th.copy()
            t[3] = th[3] + period * (i + 0.5) / N
            r = run_tmm(n, t, lam, is_front_glass=False)
            R += r.R[0] / N
            T += r.T[0] / N
            A += r.layer_absorbance[:, 0] / N
        worst = max(worst, abs(R - r_inc.R[0]), abs(T - r_inc.T[0]),
                    float(np.max(np.abs(A - r_inc.layer_absorbance[:, 0]))))
    check("R, T and every A of a 30 um layer, averaged over a fringe period",
          worst < 1e-12, f"{worst:.1e}")


def profile():
    print("\n=== 5. The profile ===")
    lam = np.linspace(400, 900, 51)
    nk = [(1.5, 0), (2.0, 0.01), (1.6, 0.002), (2.5, 0.3), (1.8, 0.02), (1.0, 0)]
    n = np.array([[complex(a, b)] * len(lam) for a, b in nk]).T
    th = np.array([0, 100, 5000, 400, 60, 0], float)
    inc = [False, False, True, False, False, False]
    r = run_tmm(n, th, lam, is_front_glass=False, incoherent=inc, step_nm=1.0)
    x, G = r.profile["x"], r.profile["G"]
    edges = np.concatenate(([0.0], np.cumsum(th[1:-1])))
    worst = 0.0
    for j in range(1, 5):
        sel = (x >= edges[j - 1]) & (x < edges[j])
        dx = th[j] / max(sel.sum(), 1)
        integral = dx * G[:, sel].sum(axis=1)
        a = r.layer_absorbance[j]
        rel = np.max(np.abs(integral - a) / np.maximum(a, 1e-12))
        worst = max(worst, rel)
    check("x covers every interior layer in order", bool(np.all(np.diff(x) > 0))
          and abs(x[-1] - edges[-1]) < 1.0)
    check("each layer's profile integrates to its absorbance", worst < 2e-3, f"{worst:.1e}")

    # the front stack stops at the absorber and keeps the flags in front of it
    R_f, T_f, Tf = front_stack_transmission(n, th, lam, 3, is_front_glass=False,
                                            incoherent=inc)
    check("front stack transmission runs with an incoherent layer in front",
          bool(np.all(np.isfinite(Tf)) and np.all((Tf > 0) & (Tf <= 1))))


def main():
    print("Incoherent layers inside the stack")
    reduction()
    energy()
    reference()
    phase_average()
    profile()
    print()
    if _failures:
        print(f"{len(_failures)} CHECK(S) FAILED: " + "; ".join(_failures))
        sys.exit(1)
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()

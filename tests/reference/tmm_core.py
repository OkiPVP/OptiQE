"""
tmm_core.py — the notebook's optical core in Python.

A faithful transcription of TMM_RT_Tf_parasitic_fit.nb cells 012 (stack
bookkeeping), 014 (transfer-matrix core) and 016 (derived spectra), including
the mid-stack incoherent layers added in v106. Names follow the notebook so the
two can be compared line by line.

WHAT IS HERE
    Stack              the declared stack and its flags
    solve()            R, T, per-layer absorbance, field and generation profile
    Derived            Aactive / Afront / Arear / Aparasitic / Atotal / Tf /
                       Tfext / Echeck, the generation weights and their moments
    iqe_act/meas/str    the three IQEs and their ceilings
    eqe_from_fc()      EQE(lambda) from a typed collection function fc(x)
    self_test()        the checks that keep it honest

WHAT IS NOT HERE, DELIBERATELY
    The rough-interface (Debye-Waller + escape fraction) model, the Gaussian
    thickness spread, the Bruggeman two-component layers, and the fitting
    machinery. Those are phenomenological or numerical add-ons layered ON TOP
    of this core; half-transcribing them would be worse than leaving them out.
    Everything below is the optics proper.

FOUR TRAPS, EACH PAID FOR ONCE
    1. CoherentBlock's amplitude carries Re(n0_ambient)/Re(n_entry). Drop it
       and every per-layer absorbance of a block whose entry medium is not the
       ambient is too large by exactly Re(n_entry). A regression test against
       another implementation that shares the same block function CANNOT see
       this - both sides carry it. Only Rf + Tc + sum(A) = 1 in absolute terms
       exposes it.
    2. The ambient|layer-1 interface is ALWAYS present, but the exit medium is
       semi-infinite unless it is declared a slab. Adding a back interface
       unconditionally is worth 3.5e-2 in R.
    3. A coherent block's forward and backward transmittances are equal only
       while its bounding media are lossless. An incoherent layer with any k at
       all breaks that, so every block is solved from both sides.
    4. The uniform profile grid does not respect layer boundaries. If the
       cumulative thicknesses are not whole multiples of `step`, the active
       layer is covered by cells whose total width is not its thickness and
       step*sum(g)/A_active departs from 1 - by 2e-3 for a 0.16 nm miss with a
       thick absorber, 1.8e-2 for a 0.5 nm miss with a thin one. Pass
       grid="aligned" for a per-layer grid that removes it (7e-6).

Author: written for Kurt Taretto's TMM notebook, 2026-09.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

__all__ = [
    "Stack", "Result", "solve", "iqe_act", "iqe_meas", "iqe_str",
    "eqe_from_fc", "fc_const", "fc_exp", "fc_model", "self_test",
]

HC_EV_NM = 1239.841984


# ----------------------------------------------------------------- stack ----
@dataclass
class Stack:
    """The declared stack, in the notebook's convention.

    Layer 0 and layer -1 are the BOUNDING MEDIA. Both carry zero thickness in
    `t`; each may instead be a thick incoherent slab, whose thickness is given
    in millimetres by d_front_mm / d_back_mm and enabled by
    front_incoherent / back_incoherent.

    n has shape (nlayer, nlambda) and is complex, n - ik with k >= 0.
    `incoherent` flags INTERIOR layers only; entries 0 and -1 are ignored and
    the active layer is forced coherent, because the incoherent treatment's
    energy error scales with the layer's own k and an absorber is the worst
    case there is (3e-3 at k = 1e-2, 1.7e-2 at k = 0.1).
    """

    n: np.ndarray                      # (nlayer, nlambda) complex
    t: np.ndarray                      # (nlayer,) nm; t[0] = t[-1] = 0
    active: int
    lam: np.ndarray                    # (nlambda,) nm
    layers: Optional[list] = None
    incoherent: Optional[np.ndarray] = None
    front_incoherent: bool = True
    d_front_mm: float = 1.0
    back_incoherent: bool = False
    d_back_mm: float = 1.0
    illum_from_back: bool = False
    n0: complex = 1.0 + 0j

    def __post_init__(self):
        self.n = np.asarray(self.n, dtype=complex)
        self.t = np.asarray(self.t, dtype=float).copy()
        self.lam = np.asarray(self.lam, dtype=float)
        nl = self.n.shape[0]
        if self.n.shape[1] != len(self.lam):
            raise ValueError("n must be (nlayer, nlambda)")
        if len(self.t) != nl:
            raise ValueError("t must have one entry per layer")
        if self.layers is None:
            self.layers = [f"layer{i}" for i in range(nl)]
        # NormalizeStack: the bounding media never propagate
        self.t[0] = 0.0
        self.t[-1] = 0.0
        if self.incoherent is None:
            self.incoherent = np.zeros(nl, dtype=bool)
        self.incoherent = np.asarray(self.incoherent, dtype=bool).copy()
        self.incoherent[0] = False
        self.incoherent[-1] = False
        self.incoherent[self.active] = False      # always coherent

    @property
    def nlayer(self) -> int:
        return self.n.shape[0]

    @property
    def d_front(self) -> float:
        return self.d_front_mm * 1e6          # nm

    @property
    def d_back(self) -> float:
        return self.d_back_mm * 1e6           # nm


# --------------------------------------------------- coherent sub-stack ----
def _imat(n1: complex, n2: complex) -> np.ndarray:
    r = (n1 - n2) / (n1 + n2)
    tt = 2 * n1 / (n1 + n2)
    return np.array([[1.0, r], [r, 1.0]], dtype=complex) / tt


def _lmat(nn: complex, d: float, lam: float) -> np.ndarray:
    xi = 2 * np.pi * nn / lam
    return np.array([[np.exp(-1j * xi * d), 0.0],
                     [0.0, np.exp(1j * xi * d)]], dtype=complex)


def coherent_block(nv, tv, lam, x_req=None, n0=1.0 + 0j, input_i=1.0):
    """One coherent stack bounded by two semi-infinite media.

    nv  (m+1,) indices; nv[0] is the entry medium, nv[m] the exit medium
    tv  (m,)   thicknesses; tv[0] = 0, the entry medium does not propagate
    x_req      local positions at which |E|^2 is wanted, or None

    Returns (Rf, Rb, Tc, A, esq) with A the absorbance of each entry of tv,
    normalised so that Rf + Tc + sum(A) = 1 exactly.  TRAP 1 lives here.
    """
    nv = np.asarray(nv, dtype=complex)
    tv = np.asarray(tv, dtype=float)
    m = len(tv)

    S = _imat(nv[0], nv[1])
    for k in range(1, m):
        S = S @ _lmat(nv[k], tv[k], lam) @ _imat(nv[k], nv[k + 1])
    Rf = abs(S[1, 0] / S[0, 0]) ** 2
    Rb = abs(S[0, 1] / S[0, 0]) ** 2
    Tc = abs(1.0 / S[0, 0]) ** 2 * nv[m].real / nv[0].real

    # TRAP 1: the entry-medium normalisation. Without it every A below is too
    # large by exactly Re(nv[0]).
    amp = np.sqrt(input_i * n0.real / nv[0].real) + 0j

    SP = [np.eye(2, dtype=complex) for _ in range(m)]
    if m >= 2:
        SP[1] = _imat(nv[0], nv[1])
        for k in range(2, m):
            SP[k] = SP[k - 1] @ _lmat(nv[k - 1], tv[k - 1], lam) @ _imat(nv[k - 1], nv[k])
    SD = [np.eye(2, dtype=complex) for _ in range(m)]
    if m >= 2:
        SD[m - 1] = _imat(nv[m - 1], nv[m])
        for k in range(m - 2, 0, -1):
            SD[k] = _imat(nv[k], nv[k + 1]) @ _lmat(nv[k + 1], tv[k + 1], lam) @ SD[k + 1]

    A = np.zeros(m)
    for k in range(1, m):
        dj = tv[k]
        if dj <= 0:
            continue
        xi = 2 * np.pi * nv[k] / lam
        xiR, xiI = xi.real, xi.imag
        den = (SP[k][0, 0] * SD[k][0, 0] * np.exp(-1j * xi * dj)
               + SP[k][0, 1] * SD[k][1, 0] * np.exp(1j * xi * dj))
        A0 = amp / den
        if xiI > 1e-14 and abs(xiR) > 1e-14:
            A[k] = nv[k].real * abs(A0) ** 2 * (
                abs(SD[k][0, 0]) ** 2 * (np.exp(2 * xiI * dj) - 1.0)
                + abs(SD[k][1, 0]) ** 2 * (1.0 - np.exp(-2 * xiI * dj))
                + (2 * xiI / xiR)
                * (SD[k][0, 0] * np.conj(SD[k][1, 0])
                   * (1.0 - np.exp(-2j * xiR * dj))).imag)

    esq = np.zeros(0)
    if x_req is not None and len(x_req):
        xp = np.asarray(x_req, dtype=float)
        tcum = np.cumsum(tv)
        esq = np.zeros(len(xp))
        xM = np.sum(np.greater_equal.outer(xp, tcum), axis=1)
        for k in range(1, m):
            dj = tv[k]
            idx = np.where(xM == k)[0]
            if dj <= 0 or len(idx) == 0:
                continue
            xi = 2 * np.pi * nv[k] / lam
            den = (SP[k][0, 0] * SD[k][0, 0] * np.exp(-1j * xi * dj)
                   + SP[k][0, 1] * SD[k][1, 0] * np.exp(1j * xi * dj))
            xloc = xp[idx] - (0.0 if k == 0 else tcum[k - 1])
            ev = amp * (SD[k][0, 0] * np.exp(-1j * xi * (dj - xloc))
                        + SD[k][1, 0] * np.exp(1j * xi * (dj - xloc))) / den
            esq[idx] = abs(ev) ** 2
    return Rf, Rb, Tc, A, esq


# ------------------------------------------------ incoherent 2-port net ----
_IDENT = (0.0, 0.0, 1.0, 1.0)


def _combine(a, b):
    """Two intensity 2-ports (Rf, Rb, Tf, Tb) in series. Associative."""
    Rfa, Rba, Tfa, Tba = a
    Rfb, Rbb, Tfb, Tbb = b
    d = 1.0 - Rba * Rfb
    if abs(d) < 1e-14:
        d = 1e-14
    return (Rfa + Tfa * Rfb * Tba / d,
            Rbb + Tbb * Rba * Tfb / d,
            Tfa * Tfb / d,
            Tbb * Tba / d)


def _junctions(elems):
    """Forward and backward intensity at every junction, unit input on the left.

    Junction k sits BEFORE element k, so element k sees xf[k] on its left face
    and yb[k+1] on its right one.
    """
    ne = len(elems)
    left = [_IDENT]
    for e in elems:
        left.append(_combine(left[-1], e))
    right = [_IDENT] * (ne + 1)
    for k in range(ne - 1, -1, -1):
        right[k] = _combine(elems[k], right[k + 1])
    xf = np.zeros(ne + 1)
    yb = np.zeros(ne + 1)
    for k in range(ne + 1):
        d = 1.0 - left[k][1] * right[k][0]
        if abs(d) < 1e-14:
            d = 1e-14
        xf[k] = left[k][2] / d
        yb[k] = xf[k] * right[k][0]
    return xf, yb


def _slab(a):
    return (0.0, 0.0, a, a)


def _interface(na, nb):
    R = abs((na - nb) / (na + nb)) ** 2
    Tf = abs(2 * na / (na + nb)) ** 2 * nb.real / na.real
    Tb = abs(2 * nb / (na + nb)) ** 2 * na.real / nb.real
    return (R, R, Tf, Tb)


# --------------------------------------------------------- the profile ----
def _device_grid(t, step, mode="uniform"):
    """(x, cell width, layer index) for the whole device.

    "uniform"  the notebook's grid: Range[step/2, Total[t], step]. Layer
               boundaries are wherever they fall — see TRAP 4.
    "aligned"  one grid per layer, cell width d_k/ceil(d_k/step), so no cell
               straddles a boundary. step*sum(g)/A_active then holds to ~1e-6
               instead of ~1e-3.
    """
    tcum = np.cumsum(t)
    if mode == "uniform":
        x = np.arange(step / 2.0, tcum[-1], step)
        w = np.full(len(x), step)
        lay = np.sum(np.greater_equal.outer(x, tcum), axis=1)
        return x, w, lay
    xs, ws, ls = [], [], []
    off = 0.0
    for k, d in enumerate(t):
        if d <= 0:
            continue
        mm = max(1, int(np.ceil(d / step)))
        h = d / mm
        xs.append(off + (np.arange(mm) + 0.5) * h)
        ws.append(np.full(mm, h))
        ls.append(np.full(mm, k))
        off += d
    if not xs:
        return np.zeros(0), np.zeros(0), np.zeros(0, dtype=int)
    return (np.concatenate(xs), np.concatenate(ws),
            np.concatenate(ls).astype(int))


# ------------------------------------------------------------- results ----
@dataclass
class Result:
    lam: np.ndarray
    R: np.ndarray
    T: np.ndarray
    A: np.ndarray                 # (nlayer, nlambda)
    Aactive: np.ndarray
    Afront: np.ndarray
    Arear: np.ndarray
    Aparasitic: np.ndarray
    Atotal: np.ndarray
    Tf: np.ndarray                # internal transmittance of the front stack
    Tfext: np.ndarray             # 1 - R - Afront
    Echeck: np.ndarray            # R + T + sum(A); must be 1
    x: np.ndarray = field(default_factory=lambda: np.zeros(0))
    xw: np.ndarray = field(default_factory=lambda: np.zeros(0))
    Esq: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    g: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    GxLoc: np.ndarray = field(default_factory=lambda: np.zeros(0))
    GxNorm: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    GxScale: np.ndarray = field(default_factory=lambda: np.zeros(0))
    centroid: np.ndarray = field(default_factory=lambda: np.zeros(0))

    @property
    def energy_error(self) -> float:
        return float(np.max(np.abs(self.Echeck - 1.0)))

    @property
    def gx_scale_error(self) -> float:
        good = self.GxScale[np.isfinite(self.GxScale)]
        return float(np.max(np.abs(good - 1.0))) if len(good) else float("nan")


# --------------------------------------------------------------- solve ----
def solve(stack: Stack, step: float = 1.0, profile: bool = True,
          grid: str = "uniform") -> Result:
    """R, T, the per-layer absorbance and the generation profile.

    This is TMMrun. The stack is reversed when illum_from_back is set, solved
    in that working order, and every per-layer result mapped back to the
    DECLARED order, so x is always measured from the layer-0 side while the
    generation moments are measured from the ILLUMINATED face.
    """
    N = stack.nlayer
    nlam = len(stack.lam)
    rev = bool(stack.illum_from_back)

    tW = stack.t[::-1].copy() if rev else stack.t.copy()
    flagW = stack.incoherent[::-1].copy() if rev else stack.incoherent.copy()
    front_inc = stack.back_incoherent if rev else stack.front_incoherent
    back_inc = stack.front_incoherent if rev else stack.back_incoherent
    d_front = stack.d_back if rev else stack.d_front
    d_back = stack.d_front if rev else stack.d_back
    n0 = stack.n0

    cuts = [0] + [j for j in range(1, N - 1) if flagW[j]] + [N - 1]
    nblk = len(cuts) - 1

    R = np.zeros(nlam)
    T = np.zeros(nlam)
    Adev = np.zeros((N, nlam))

    if profile:
        xW, wW, layW = _device_grid(tW, step, grid)
        blk_idx = [np.where((layW > cuts[b]) & (layW < cuts[b + 1]))[0]
                   for b in range(nblk)]
        Esq = np.zeros((len(xW), nlam))
        gW = np.zeros((len(xW), nlam))
    else:
        xW = wW = np.zeros(0)
        layW = np.zeros(0, dtype=int)
        blk_idx = [np.zeros(0, dtype=int)] * nblk
        Esq = gW = np.zeros((0, nlam))

    tcumW = np.cumsum(tW)

    for li, lam in enumerate(stack.lam):
        nAll = stack.n[:, li]
        nW = nAll[::-1] if rev else nAll
        aW = np.zeros(N)

        R01 = abs((n0 - nW[0]) / (n0 + nW[0])) ** 2
        T01in = abs(2 * n0 / (n0 + nW[0])) ** 2 * nW[0].real / n0.real
        T10out = abs(2 * nW[0] / (n0 + nW[0])) ** 2 * n0.real / nW[0].real
        a1 = np.exp(-4 * np.pi * max(0.0, nW[0].imag) * d_front / lam) if front_inc else 1.0

        elems, tags = [], []
        elems.append((R01, R01, T01in, T10out)); tags.append(("i", None))
        elems.append(_slab(a1));                 tags.append(("s", 0))

        blocks = []
        for b in range(nblk):
            p, qb = cuts[b], cuts[b + 1]
            nv = nW[p:qb + 1]
            tv = np.concatenate(([0.0], tW[p + 1:qb]))
            xreq = None
            if profile and len(blk_idx[b]):
                off = 0.0 if p == 0 else tcumW[p]
                xreq = xW[blk_idx[b]] - off
            Rf, Rb, Tc, Af, ef = coherent_block(nv, tv, lam, xreq, n0)
            # TRAP 3: Tf and Tb differ once a bounding medium absorbs
            xreqB = None if xreq is None else float(np.sum(tv)) - xreq
            RfB, RbB, TcB, Ab, eb = coherent_block(nv[::-1],
                                                   np.concatenate(([0.0], tW[p + 1:qb][::-1])),
                                                   lam, xreqB, n0)
            elems.append((Rf, RfB, Tc, TcB)); tags.append(("b", len(blocks)))
            blocks.append((p, qb, Af, ef, Ab, eb))
            if qb != N - 1:
                aq = np.exp(-4 * np.pi * max(0.0, nW[qb].imag) * tW[qb] / lam)
                elems.append(_slab(aq)); tags.append(("s", qb))

        # TRAP 2: the exit medium is semi-infinite unless declared a slab
        if back_inc:
            aB = np.exp(-4 * np.pi * max(0.0, nW[N - 1].imag) * d_back / lam)
            RB0 = abs((nW[N - 1] - n0) / (nW[N - 1] + n0)) ** 2
            TB0 = abs(2 * nW[N - 1] / (nW[N - 1] + n0)) ** 2 * n0.real / nW[N - 1].real
            TB0b = abs(2 * n0 / (nW[N - 1] + n0)) ** 2 * nW[N - 1].real / n0.real
            elems.append(_slab(aB));               tags.append(("s", N - 1))
            elems.append((RB0, RB0, TB0, TB0b));   tags.append(("i", None))

        tot = elems[0]
        for e in elems[1:]:
            tot = _combine(tot, e)
        xf, yb = _junctions(elems)
        R[li], T[li] = tot[0], tot[2]

        slab_in = {}
        esqW = np.zeros(len(xW)) if profile else np.zeros(0)
        for k, (kind, info) in enumerate(tags):
            xin, ybk = xf[k], yb[k + 1]
            if kind == "s":
                a = elems[k][2]
                slab_in[info] = (xin, ybk)
                aW[info] += (xin + ybk) * (1.0 - a)
            elif kind == "b":
                p, qb, Af, ef, Ab, eb = blocks[info]
                mB = qb - p
                for i in range(1, mB):
                    aW[p + i] += xin * Af[i] + ybk * Ab[mB - i]
                if profile and len(blk_idx[info]):
                    esqW[blk_idx[info]] += xin * ef + ybk * eb

        # back to the declared order
        aD = aW[::-1] if rev else aW
        Adev[:, li] = aD
        if profile:
            esqD = esqW[::-1] if rev else esqW
            Esq[:, li] = esqD
            layD = (N - 1 - layW)[::-1] if rev else layW
            for k in range(N):
                idx = np.where(layD == k)[0]
                if not len(idx):
                    continue
                alpha = 4 * np.pi * max(0.0, nAll[k].imag) / lam
                gc = nAll[k].real * alpha * esqD[idx]
                if stack.incoherent[k] and aD[k] > 0:
                    # no coherent field in a slab: the two passes it receives,
                    # shape Beer-Lambert, scale pinned to the layer absorbance
                    kk = (N - 1 - k) if rev else k
                    fin, bin_ = slab_in.get(kk, (0.0, 0.0))
                    xloc = (np.cumsum(stack.t)[k] - (xW[::-1] if rev else xW)[idx]
                            if rev else
                            xW[idx] - (0.0 if k == 0 else np.cumsum(stack.t)[k - 1]))
                    tk = max(0.0, stack.t[k])
                    ww = fin * np.exp(-alpha * xloc) + bin_ * np.exp(-alpha * (tk - xloc))
                    s = np.sum(ww * (wW[::-1] if rev else wW)[idx])
                    gc = aD[k] * ww / s if s > 0 else gc
                gW[idx, li] = gc

    # ------------------------------------------------- derived spectra ----
    act = stack.active
    Aactive = Adev[act]
    Afront = Adev[:act].sum(axis=0) if act > 0 else np.zeros(nlam)
    Arear = Adev[act + 1:].sum(axis=0) if act < N - 1 else np.zeros(nlam)
    Aparasitic = Afront + Arear
    Atotal = Adev.sum(axis=0)
    Tfext = 1.0 - R - Afront
    with np.errstate(divide="ignore", invalid="ignore"):
        Tf = np.where(1.0 - R > 1e-12, Tfext / (1.0 - R), 0.0)
    Echeck = R + T + Atotal

    res = Result(stack.lam, R, T, Adev, Aactive, Afront, Arear, Aparasitic,
                 Atotal, Tf, Tfext, Echeck)

    if profile:
        xD = ((np.cumsum(stack.t)[-1] - xW)[::-1] if rev else xW)
        wD = (wW[::-1] if rev else wW)
        layD = ((N - 1 - layW)[::-1] if rev else layW)
        gD = gW[::-1, :] if rev else gW
        esqD_all = Esq[::-1, :] if rev else Esq
        res.x, res.xw, res.Esq, res.g = xD, wD, esqD_all, gD

        sel = np.where(layD == act)[0]
        if len(sel):
            # depth from the ILLUMINATED face of the absorber
            tc = np.cumsum(stack.t)
            xloc = (tc[act] - xD[sel]) if rev else (xD[sel] - (0.0 if act == 0 else tc[act - 1]))
            order = np.argsort(xloc)
            sel, xloc = sel[order], xloc[order]
            res.GxLoc = xloc
            w = wD[sel][:, None] * gD[sel, :]
            tot = w.sum(axis=0)
            with np.errstate(divide="ignore", invalid="ignore"):
                res.GxNorm = np.where(tot > 0, w / np.where(tot > 0, tot, 1.0), 0.0).T
                res.GxScale = np.where(Aactive > 1e-10, tot / np.where(Aactive > 1e-10, Aactive, 1.0), np.nan)
                res.centroid = np.where(tot > 0, (xloc[:, None] * w).sum(axis=0) / np.where(tot > 0, tot, 1.0), np.nan)
    return res


# ----------------------------------------------------------- the IQEs ----
def iqe_act(res: Result, eqe: np.ndarray) -> np.ndarray:
    """EQE/(1-R-T-A_par) = EQE/A_active. Ceiling 1 by construction. IT IS <fc>."""
    return eqe / np.maximum(res.Aactive, 1e-12)


def iqe_meas(res: Result, eqe: np.ndarray) -> np.ndarray:
    """EQE/(1-R-T). Needs no model. Ceiling A_act/A_tot."""
    return eqe / np.maximum(1.0 - res.R - res.T, 1e-12)


def iqe_str(res: Result, eqe: np.ndarray) -> np.ndarray:
    """EQE/(Tf(1-R)) = EQE/Tfext. Needs only A_front. Ceiling A_act/Tfext."""
    return eqe / np.maximum(res.Tfext, 1e-12)


# ------------------------------------------- forward EQE from a typed fc ----
def fc_const(fc0: float) -> Callable[[np.ndarray], np.ndarray]:
    return lambda x: np.full_like(np.asarray(x, dtype=float), fc0)


def fc_exp(fc0: float, La: float) -> Callable[[np.ndarray], np.ndarray]:
    return lambda x: fc0 * np.exp(-np.asarray(x, dtype=float) / max(La, 1e-6))


def fc_model(which: str, fc0: float, amp2: float, La: float, d: float):
    """The notebook's A/B/C shapes: fc = fc0*b1 + amp2*b2.

    A   b1 = cosh(x/La),  b2 = La sinh(x/La)          amp2 = fc'(0)
    B   fc = [fc0 sinh((d-x)/La) + fc(d) sinh(x/La)]/sinh(d/La)
    C   fc = fc0 sinh((d/2-x)/La)/sinh(y/2)
             + <fc> y sinh(x/La)/(2 sinh(y/2)^2),      y = d/La
    """
    L = max(La, 1e-3)

    def f(x):
        x = np.asarray(x, dtype=float)
        if which == "A":
            u = np.clip(x / L, -300, 300)
            return fc0 * np.cosh(u) + amp2 * L * np.sinh(u)
        if which == "B":
            s = np.sinh(d / L)
            return (fc0 * np.sinh((d - x) / L) + amp2 * np.sinh(x / L)) / s
        if which == "C":
            y = d / L
            sh = np.sinh(y / 2.0)
            return (fc0 * np.sinh((d / 2.0 - x) / L) / sh
                    + amp2 * y * np.sinh(x / L) / (2.0 * sh ** 2))
        raise ValueError("model must be A, B or C")
    return f


def eqe_from_fc(res: Result, fc: Callable[[np.ndarray], np.ndarray]) -> dict:
    """EQE(lambda) implied by a collection function fc(x).

        IQE_act(lambda) = <fc> = GxNorm[lambda] . fc(GxLoc)
        EQE(lambda)     = A_active(lambda) * IQE_act(lambda)

    GxNorm sums to 1 at each wavelength, so the dot product is the
    generation-weighted mean of fc; A_active is the fraction of the INCIDENT
    photons absorbed in the absorber, which R + T + sum(A) = 1 pins down. The
    product is therefore carriers per INCIDENT photon - an EQE.
    """
    if not len(res.GxLoc):
        raise ValueError("no generation profile: call solve(..., profile=True)")
    fcv = np.asarray(fc(res.GxLoc), dtype=float)
    iq = res.GxNorm @ fcv
    return {"lam": res.lam, "fc_x": res.GxLoc, "fc": fcv,
            "iqe_act": iq, "eqe": iq * res.Aactive,
            "fc_max": float(np.max(fcv))}


def jsc(lam_nm: np.ndarray, eqe: np.ndarray, flux: np.ndarray) -> float:
    """q * integral(EQE * flux dlambda). flux in photons/m^2/s/nm."""
    qe = 1.602176634e-19
    return qe * np.trapezoid(eqe * flux, lam_nm)


# ----------------------------------------------------------- self test ----
def _demo_stack(nlam=60, incoherent_mid=False, lam0=350.0, lam1=1000.0):
    lam = np.linspace(lam0, lam1, nlam)
    nk = [(1.5, 0.0), (2.0, 0.0), (1.9, 0.01), (2.6, 0.30), (2.1, 0.02),
          (1.45, 0.0), (1.0, 0.0)]
    n = np.array([[complex(a, b)] * nlam for a, b in nk], dtype=complex)
    t = np.array([0.0, 116.16, 5.0, 361.0, 36.0, 4.0, 0.0])
    inc = np.zeros(7, dtype=bool)
    if incoherent_mid:
        inc[5] = True
    return Stack(n=n, t=t, active=3, lam=lam, incoherent=inc,
                 front_incoherent=False, back_incoherent=False)


def self_test(verbose=True):
    ok = True

    def say(label, value, passed, fmt="{:.3e}"):
        nonlocal ok
        ok &= passed
        if verbose:
            print(f"  {label:<52} {fmt.format(value):>12}  "
                  f"{'PASS' if passed else 'FAIL'}")

    if verbose:
        print("tmm_core self test\n" + "=" * 74)

    st = _demo_stack()
    r = solve(st, step=1.0, profile=True)
    say("energy:  max |R + T + sum(A) - 1|", r.energy_error, r.energy_error < 1e-12)

    st2 = _demo_stack(incoherent_mid=True)
    r2 = solve(st2, step=1.0, profile=True)
    say("energy with a lossless incoherent layer", r2.energy_error, r2.energy_error < 1e-10)

    # the partition is an identity, not an approximation
    d = np.max(np.abs(r.Aactive + r.Aparasitic - r.Atotal))
    say("A_active + A_parasitic - A_total", d, d < 1e-12)
    d = np.max(np.abs((1.0 - r.R - r.T - r.Aparasitic) - r.Aactive))
    say("(1-R-T-A_par) - A_active", d, d < 1e-12)
    d = np.max(np.abs(r.Aactive + r.Arear + r.T - r.Tfext))
    say("A_act + A_rear + T - Tfext", d, d < 1e-12)

    # fc = 1 must give EQE = A_active exactly: that IS the definition
    e1 = eqe_from_fc(r, fc_const(1.0))
    d = np.max(np.abs(e1["eqe"] - r.Aactive))
    say("fc = 1  =>  EQE - A_active", d, d < 1e-10)
    d = np.max(np.abs(e1["iqe_act"] - 1.0))
    say("fc = 1  =>  IQE_act - 1", d, d < 1e-10)

    # round trip through the IQE definitions
    e2 = eqe_from_fc(r, fc_exp(0.9, 250.0))
    d = np.max(np.abs(iqe_act(r, e2["eqe"]) - e2["iqe_act"]))
    say("iqe_act(EQE) - <fc>", d, d < 1e-10)

    # the weights: GxNorm sums to 1, and step*sum(g) integrates to A_active
    d = np.max(np.abs(r.GxNorm.sum(axis=1) - 1.0))
    say("max |sum GxNorm - 1|", d, d < 1e-12)

    ru = solve(_demo_stack(), step=1.0, profile=True, grid="uniform")
    ra = solve(_demo_stack(), step=1.0, profile=True, grid="aligned")
    say("GxScale error, UNIFORM grid (TRAP 4)", ru.gx_scale_error,
        ru.gx_scale_error < 1e-2)
    say("GxScale error, ALIGNED grid", ra.gx_scale_error,
        ra.gx_scale_error < 1e-4)

    if verbose:
        print("=" * 74)
        print("ALL PASS" if ok else "SOMETHING FAILED")
    return ok


if __name__ == "__main__":
    import sys
    sys.exit(0 if self_test() else 1)

"""
Incoherent layers anywhere in the stack, not only at its two ends.

Until 5.4.7 the solver took one incoherent medium in front of the coherent films
(the superstrate, physics.front_incoherent) and one behind them (the substrate,
back_slab.apply_back_slab), and a thick layer buried in the middle had to be
computed coherently, fringes and all. This module lifts that restriction.

The method is the one in Kurt Taretto's notebook, cell 014, v106, of which
tmm_core.py is a line-by-line transcription. The stack is cut at every
incoherent layer into coherent blocks. Each block is solved on its own, bounded
by the incoherent layers either side of it as semi-infinite media, from the
front AND from the back, because a block's forward and backward reflectances
differ and, once a bounding medium absorbs, so do its transmittances. The
blocks and the incoherent layers are then chained as intensity two-ports
(Rf, Rb, Tf, Tb) with no phase, which is what incoherence means: every round
trip between two blocks adds as a power, not as an amplitude.

Where each block is illuminated from, and how strongly, comes out of the same
chain. With a unit flux entering from the ambient, the forward flux arriving at
the left face of every element and the backward flux arriving at its right face
are found once (`_junctions`), and every block's per-layer absorbance is then

    A_i = F_in * A_i(front, unit flux) + B_in * A_i(back, unit flux)

the incoherent sum of the two illuminations. An incoherent layer absorbs
(F_in + B_in) * (1 - exp(-alpha d)), and its generation profile is the two
Beer-Lambert passes, exact rather than a shape rescaled to fit.

It is vectorized over wavelength, like the rest of the solver: the coherent
blocks reuse physics.coherent_stack and physics.field_and_absorption_profile,
so a block is computed by exactly the code that computes an ordinary stack.

Three things were paid for in the notebook and are kept here (the numbering is
tmm_core's):

1. A block's absorbance is normalized to unit flux in ITS entry medium, which
   means an entry amplitude of sqrt(n0 / Re(n_entry)). Without it every
   absorbance of a block that does not start at the ambient is too large by
   exactly Re(n_entry), and only R + T + sum(A) = 1 shows it.
2. The exit medium is semi-infinite unless the stack says it is a slab. The
   exit index follows run_tmm's own rule: the last layer when its thickness is
   0, air otherwise.
3. Every block is solved from both sides; nothing is assumed by reciprocity.

What it does not do: the incoherent treatment's energy balance is exact only
while the incoherent layers are lossless. A lossy one bounds a coherent block
with an absorbing medium, where the power Fresnel coefficients are an
approximation, and R + T + sum(A) departs from 1 by an amount that scales with
that layer's k (tmm_core: 3e-3 at k = 1e-2). The energy check reports it. The
absorber itself is therefore never taken incoherent by the callers.
"""

from __future__ import annotations

import numpy as np

from .physics import MAX_PROFILE_POINTS, coherent_stack, field_and_absorption_profile

_TINY = 1e-14


def interior_flags(incoherent, L: int) -> np.ndarray:
    """The flags run_tmm acts on: interior layers only, as a bool array."""
    flags = np.zeros(L, dtype=bool)
    if incoherent is None:
        return flags
    given = np.asarray(list(incoherent), dtype=bool)
    m = min(len(given), L)
    flags[:m] = given[:m]
    flags[0] = False
    flags[-1] = False
    return flags


def any_interior(incoherent, L: int) -> bool:
    return bool(interior_flags(incoherent, L).any())


# ------------------------------------------------------ intensity 2-ports ----
def _combine(a, b):
    """Two intensity two-ports (Rf, Rb, Tf, Tb) in series, every entry (nlambda,)."""
    Rfa, Rba, Tfa, Tba = a
    Rfb, Rbb, Tfb, Tbb = b
    d = 1.0 - Rba * Rfb
    d = np.where(np.abs(d) < _TINY, _TINY, d)
    return (Rfa + Tfa * Rfb * Tba / d,
            Rbb + Tbb * Rba * Tfb / d,
            Tfa * Tfb / d,
            Tbb * Tba / d)


def _identity(nlambda: int):
    z, o = np.zeros(nlambda), np.ones(nlambda)
    return (z, z, o, o)


def _junctions(elems):
    """
    Forward flux arriving at the left of every element and backward flux leaving
    it, for unit flux entering from the ambient.

    Junction k sits before element k: element k sees xf[k] on its left face and
    yb[k + 1] on its right one.
    """
    ne = len(elems)
    nlambda = len(elems[0][0])
    left = [_identity(nlambda)]
    for e in elems:
        left.append(_combine(left[-1], e))
    right = [_identity(nlambda)] * (ne + 1)
    for k in range(ne - 1, -1, -1):
        right[k] = _combine(elems[k], right[k + 1])
    xf = np.zeros((ne + 1, nlambda))
    yb = np.zeros((ne + 1, nlambda))
    for k in range(ne + 1):
        d = 1.0 - left[k][1] * right[k][0]
        d = np.where(np.abs(d) < _TINY, _TINY, d)
        xf[k] = left[k][2] / d
        yb[k] = xf[k] * right[k][0]
    return xf, yb


def _slab(a):
    return (np.zeros_like(a), np.zeros_like(a), a, a)


def _interface(na, nb):
    """Power coefficients of the plane interface between two media, both ways."""
    R = np.abs((na - nb) / (na + nb)) ** 2
    Tf = np.abs(2 * na / (na + nb)) ** 2 * np.real(nb) / np.real(na)
    Tb = np.abs(2 * nb / (na + nb)) ** 2 * np.real(na) / np.real(nb)
    return (R, R, Tf, Tb)


def _single_pass(n_layer, d_nm, lam):
    """exp(-alpha d), the one-way intensity transmittance of a slab."""
    alpha = 4 * np.pi * np.maximum(np.imag(n_layer), 0.0) / lam
    return np.exp(-alpha * d_nm)


# ------------------------------------------------------- one coherent block ----
def _block(n_blk, th_blk, lam, n0, exit_index, want_profile, step_nm):
    """
    One coherent block between two semi-infinite media, lit from either side.

    n_blk (nlambda, m+1) with the entry medium first and the exit medium last;
    th_blk (m+1,) with both ends zero. Returns the two-port and, for unit flux
    entering from each side, the per-layer absorbance (indexed on the block,
    ends zero) and the absorption-rate profile (positions from the block's
    front face).
    """
    nlambda, mp1 = n_blk.shape
    n_entry = n_blk[:, 0]
    n_exit = exit_index

    S, Rf, Tamp, SP, SD = coherent_stack(n_blk, th_blk, lam)
    Tf = np.abs(Tamp) ** 2 * np.real(n_exit) / np.real(n_entry)

    n_rev = n_blk[:, ::-1].copy()
    th_rev = th_blk[::-1].copy()
    Sr, Rb, Tamp_r, SPr, SDr = coherent_stack(n_rev, th_rev, lam)
    Tb = np.abs(Tamp_r) ** 2 * np.real(n_entry) / np.real(n_rev[:, 0])

    # TRAP 1: unit flux in the entry medium is an amplitude of sqrt(n0/Re(n))
    amp_f = np.sqrt(n0 / np.real(n_entry)).astype(complex)
    amp_b = np.sqrt(n0 / np.real(n_rev[:, 0])).astype(complex)

    A_f = np.zeros((mp1, nlambda))
    A_b = np.zeros((mp1, nlambda))
    prof_f = prof_b = None
    if mp1 >= 3:
        A_f, prof_f = field_and_absorption_profile(
            n_blk, th_blk, lam, amp_f, SP, SD, step_nm=step_nm, want_profile=want_profile)
        A_br, prof_br = field_and_absorption_profile(
            n_rev, th_rev, lam, amp_b, SPr, SDr, step_nm=step_nm, want_profile=want_profile)
        A_b = A_br[::-1]
        if want_profile and prof_br is not None:
            # positions measured from the reversed block's front are the
            # distance from this block's back face; map and reorder
            total = float(np.sum(th_blk[1:-1]))
            x_b = total - prof_br["x"][::-1]
            prof_b = {"x": x_b, "G": prof_br["G"][:, ::-1]}
    return (Rf, Rb, Tf, Tb), A_f, A_b, prof_f, prof_b


# ------------------------------------------------------------------ solve ----
def solve_incoherent(
    n: np.ndarray,
    thicknesses: np.ndarray,
    lam: np.ndarray,
    incoherent,
    *,
    n0: float = 1.0,
    is_front_glass: bool = True,
    d_front_nm: float = 0.0,
    is_back_incoherent: bool = False,
    d_back_nm: float = 0.0,
    compute_profile: bool = True,
    keep_profile: bool = True,
    step_nm: float = 1.0,
):
    """
    R, T, per-layer absorbance and the absorption profile of a stack with
    incoherent layers in it, in run_tmm's conventions.

    n (nlambda, L); thicknesses (L,), the two ends ignored for phase; incoherent
    flags the interior layers solved incoherently. The ends are governed by
    is_front_glass / is_back_incoherent exactly as in run_tmm.

    Returns (R, T, layer_absorbance (L, nlambda), profile or None).
    """
    lam = np.asarray(lam, dtype=float)
    thicknesses = np.asarray(thicknesses, dtype=float)
    nlambda, L = n.shape
    flags = interior_flags(incoherent, L)
    want_profile = bool(compute_profile and keep_profile)

    cuts = [0] + [j for j in range(1, L - 1) if flags[j]] + [L - 1]
    nblk = len(cuts) - 1

    # the exit index for the last block, by run_tmm's rule (TRAP 2)
    if is_back_incoherent:
        n_exit_last = n[:, -1]
    else:
        n_exit_last = n[:, -1] if thicknesses[-1] == 0 else np.full(nlambda, 1.0 + 0j)

    n0c = np.full(nlambda, n0, dtype=complex)
    elems, tags = [], []

    # the ambient | first-layer interface, then the front layer as a slab
    elems.append(_interface(n0c, n[:, 0]))
    tags.append(("interface", None))
    a_front = (_single_pass(n[:, 0], d_front_nm, lam) if is_front_glass
               else np.ones(nlambda))
    elems.append(_slab(a_front))
    tags.append(("slab", 0))

    blocks = []
    for b in range(nblk):
        p, q = cuts[b], cuts[b + 1]
        n_blk = n[:, p:q + 1]
        th_blk = np.concatenate(([0.0], thicknesses[p + 1:q], [0.0]))
        exit_idx = n_exit_last if q == L - 1 else n[:, q]
        port, A_f, A_b, pf, pb = _block(n_blk, th_blk, lam, n0, exit_idx,
                                        want_profile, step_nm)
        elems.append(port)
        tags.append(("block", b))
        blocks.append((p, q, A_f, A_b, pf, pb))
        if q != L - 1:
            elems.append(_slab(_single_pass(n[:, q], thicknesses[q], lam)))
            tags.append(("slab", q))

    if is_back_incoherent:
        elems.append(_slab(_single_pass(n[:, -1], d_back_nm, lam)))
        tags.append(("slab", L - 1))
        elems.append(_interface(n[:, -1], n0c))
        tags.append(("interface", None))

    tot = elems[0]
    for e in elems[1:]:
        tot = _combine(tot, e)
    xf, yb = _junctions(elems)
    R = np.real(tot[0])
    T = np.real(tot[2])

    layer_absorbance = np.zeros((L, nlambda))
    slab_flux = {}
    block_flux = {}
    for k, (kind, info) in enumerate(tags):
        f_in, b_in = xf[k], yb[k + 1]
        if kind == "slab":
            a = elems[k][2]
            layer_absorbance[info] += (f_in + b_in) * (1.0 - a)
            slab_flux[info] = (f_in, b_in)
        elif kind == "block":
            p, q, A_f, A_b, _pf, _pb = blocks[info]
            m = q - p
            for i in range(1, m):
                layer_absorbance[p + i] += f_in * A_f[i] + b_in * A_b[i]
            block_flux[info] = (f_in, b_in)

    profile = None
    if want_profile:
        profile = _assemble_profile(n, thicknesses, lam, flags, blocks, block_flux,
                                    slab_flux, step_nm)
    return R, T, layer_absorbance, profile


def _assemble_profile(n, thicknesses, lam, flags, blocks, block_flux, slab_flux,
                      step_nm):
    """
    Absorption rate against depth over layers 1..L-2, positions measured from
    the front of layer 1, which is run_tmm's convention for a coherent stack.
    """
    nlambda, L = n.shape
    x_chunks, G_chunks = [], []
    # front position of every interior layer
    starts = np.concatenate(([0.0], np.cumsum(thicknesses[1:L - 1])))
    block_of_layer = {}
    for b, (p, q, *_rest) in enumerate(blocks):
        for j in range(p + 1, q):
            block_of_layer[j] = b

    for j in range(1, L - 1):
        d = float(thicknesses[j])
        if flags[j]:
            npts = max(min(int(round(d / step_nm)), MAX_PROFILE_POINTS), 1)
            dx = d / npts
            x_local = (np.arange(npts) + 0.5) * dx
            alpha = 4 * np.pi * np.maximum(np.imag(n[:, j]), 0.0) / lam
            f_in, b_in = slab_flux[j]
            G = (f_in[:, None] * alpha[:, None] * np.exp(-alpha[:, None] * x_local[None, :])
                 + b_in[:, None] * alpha[:, None]
                 * np.exp(-alpha[:, None] * (d - x_local)[None, :]))
            x_chunks.append(starts[j - 1] + x_local)
            G_chunks.append(G)
            continue
        b = block_of_layer[j]
        p, q, _A_f, _A_b, pf, pb = blocks[b]
        if pf is None or pb is None:
            continue
        f_in, b_in = block_flux[b]
        # the block's profile covers its layers in order; pick this layer's part
        blk_start = float(np.sum(thicknesses[p + 1:j]))
        sel = (pf["x"] >= blk_start) & (pf["x"] < blk_start + d)
        if not np.any(sel):
            continue
        G = f_in[:, None] * pf["G"][:, sel] + b_in[:, None] * pb["G"][:, sel]
        x_chunks.append(starts[p] + pf["x"][sel])
        G_chunks.append(G)

    x = np.concatenate(x_chunks) if x_chunks else np.zeros(0)
    G = np.concatenate(G_chunks, axis=1) if G_chunks else np.zeros((nlambda, 0))
    return {"x": x, "G": G}

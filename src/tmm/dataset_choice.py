"""
What does the choice of optical constant dataset cost, in photocurrent?

The companion paper's central claim is that picking between competing published
determinations of the same material is worth mA/cm², and that the choice is
usually made on the citation rather than on the numbers. The library holds three
methylammonium lead iodides, eight indium tin oxides and three titanias, so a
user faces that choice routinely and has had no way to price it except by
swapping the layer by hand and recomputing, once per candidate.

This does that sweep. One layer is held variable, every dataset in the library
for the same material is substituted into it in turn, the stack is solved, and
the absorber photocurrent is reported against the one currently selected.

Only the varying layer's column of n changes between solves, so the wavelength
grid, the thicknesses and every geometry setting are built once by the caller and
handed in. That keeps this honest: the comparison differs from the user's own
result in exactly one input and nothing else.

The physics is deliberately thin here. Everything is computed by the same
`run_tmm` the rest of the tool uses, on the same grid, with the same settings, so
a number produced here and a number produced by pressing Compute cannot disagree.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from .photocurrent import jsc_mA_cm2
from .stack import run_tmm


@dataclass
class DatasetOption:
    """One candidate dataset for the layer under test."""
    material: str
    is_current: bool
    jsc_absorber: float          # mA/cm^2 in the active layer
    jsc_layer: float             # mA/cm^2 absorbed in the layer being varied
    delta: float                 # jsc_absorber minus the current choice's
    kk: str
    sub_gap: str
    coverage: tuple
    covers_range: bool
    note: str = ""

    @property
    def delta_pct(self) -> float:
        base = self.jsc_absorber - self.delta
        return 100.0 * self.delta / base if base else float("nan")


def base_material(name: str) -> str:
    """
    'MAPbI₃ [1.62] (Leguy 2015)' -> 'MAPbI₃'.

    The library names a column after the material, then the band gap it was
    measured at, then who measured it. Stripping the last two leaves the thing
    two columns have in common, which is what makes them alternatives for one
    another rather than different materials.
    """
    n = re.sub(r"\s*\[[^\]]*\]", "", name)      # the [1.62] band gap tag
    n = re.sub(r"\s*\([^)]*\)\s*$", "", n)      # the trailing (Author Year)
    n = n.strip()
    # A trailing digit distinguishes one vendor file from another, PCBM2 against
    # PCBM, and is not part of the material's identity.
    return n.rstrip("0123456789").strip() or name


def candidates_for(db, material: str) -> list:
    """Every dataset in the library that is an alternative to `material`."""
    want = base_material(material)
    out = [m for m in db.names if base_material(m) == want]
    # the current one first, then alphabetical, so the table opens on the
    # comparison the user actually asked about
    out.sort(key=lambda m: (m != material, m.lower()))
    return out


def compare_datasets(db, layers, thicknesses, lam, flux, active_index,
                     layer_index, solve_kwargs=None, sources=None,
                     candidates=None) -> list:
    """
    Solve the stack once per candidate dataset for `layer_index`.

    layers        the stack's material names, as the editor reports them
    active_index  which layer the absorber photocurrent is taken from
    layer_index   which layer is being varied. May be the absorber itself.
    solve_kwargs  the geometry settings the caller already built for run_tmm

    Returns a list of DatasetOption, the current choice first.
    """
    solve_kwargs = dict(solve_kwargs or {})
    # Not optional, and not an optimization to switch off. The per-layer
    # absorptances are filled while the internal field is walked, so with
    # compute_profile=False every interior layer comes back absorbing exactly
    # zero and every photocurrent here would be 0.000 without a single error
    # being raised. Forced on rather than defaulted, so a caller cannot turn it
    # off and get silent zeros.
    solve_kwargs["compute_profile"] = True
    current = layers[layer_index]
    names = list(candidates if candidates is not None else candidates_for(db, current))
    if current not in names:
        names.insert(0, current)

    base_n = db.stack_nk(list(layers), lam)
    want_lo, want_hi = float(np.min(lam)), float(np.max(lam))

    results = []
    for name in names:
        n = base_n.copy()
        try:
            n[:, layer_index] = db.nk(name, lam)
        except Exception:
            continue
        try:
            res = run_tmm(n, np.asarray(thicknesses, float), lam, **solve_kwargs)
        except Exception:
            continue
        jsc_abs = jsc_mA_cm2(res.layer_absorbance[active_index], flux, lam)
        jsc_layer = jsc_mA_cm2(res.layer_absorbance[layer_index], flux, lam)

        try:
            lo, hi = db.coverage_nm(name)
        except Exception:
            lo, hi = float("nan"), float("nan")
        covers = bool(np.isfinite(lo) and np.isfinite(hi)
                      and lo <= want_lo + 1e-9 and hi >= want_hi - 1e-9)

        kk = sg = ""
        try:
            kk = db.kk_quality(name).grade or ""
            sg = str(db.sub_gap_quality(name).grade or "")
        except Exception:
            if sources and name in sources:
                kk = (getattr(sources[name], "kk", "") or "").split(" (")[0]
                sg = (getattr(sources[name], "sub_gap", "") or "").split(" (")[0]

        results.append(DatasetOption(
            material=name, is_current=(name == current),
            jsc_absorber=float(jsc_abs), jsc_layer=float(jsc_layer),
            delta=0.0, kk=kk, sub_gap=sg, coverage=(lo, hi),
            covers_range=covers))

    base = next((r.jsc_absorber for r in results if r.is_current), None)
    if base is not None:
        for r in results:
            r.delta = r.jsc_absorber - base
    return results


def spread_of(results) -> dict:
    """The headline: how much the choice is worth, across the candidates."""
    if len(results) < 2:
        return {}
    j = np.array([r.jsc_absorber for r in results], dtype=float)
    base = next((r.jsc_absorber for r in results if r.is_current), float(j.mean()))
    return {
        "n": len(results),
        "min": float(j.min()),
        "max": float(j.max()),
        "range": float(j.max() - j.min()),
        "range_pct": float(100.0 * (j.max() - j.min()) / base) if base else float("nan"),
    }

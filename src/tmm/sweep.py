"""
Jsc(active layer) as a function of two layer thicknesses, holding the rest of
the stack fixed. Used for the thickness-optimization sweep tab.
"""

from __future__ import annotations

import numpy as np

from .stack import run_tmm
from .photocurrent import jsc_mA_cm2


def jsc_sweep(
    n: np.ndarray,
    base_thicknesses: np.ndarray,
    lam: np.ndarray,
    flux: np.ndarray,
    layer_a_idx: int,
    a_values: np.ndarray,
    layer_b_idx: int,
    b_values: np.ndarray,
    active_layer_idx: int,
    *,
    n0: float = 1.0,
    is_front_glass: bool = True,
    d_front_nm: float = 0.0,
    step_nm: float = 1.0,
    progress_callback=None,
    incoherent=None,
) -> np.ndarray:
    """
    Computes Jsc (mA/cm^2) absorbed by `active_layer_idx` over the
    (a_values x b_values) grid of layer_a_idx/layer_b_idx thicknesses,
    holding every other layer's thickness fixed at base_thicknesses.

    n: (nlambda, L) complex refractive index array. Since only thicknesses
    vary across the sweep (not materials), this is computed once by the
    caller and reused for every grid point.

    progress_callback(done, total), if given, is called after every grid point.

    Returns grid of shape (len(a_values), len(b_values)).
    """
    # The two axes may name the same layer. That happens whenever one box is
    # swept and the other is left pointing at the same material, which the
    # interface allows because it only forbids a collision when both are swept.
    # Writing B after A then overwrote the swept value with the layer's own
    # thickness and the sweep came back a flat line: every point in it was the
    # same stack. The axis that varies is written last, so it wins; if both
    # vary and name one layer there is no grid to compute and it is an error.
    same_layer = layer_a_idx == layer_b_idx
    if same_layer and len(a_values) > 1 and len(b_values) > 1:
        raise ValueError(
            f"both axes sweep layer {layer_a_idx}, so the grid is not defined: "
            f"a thickness cannot take two values at once")
    a_last = same_layer and len(a_values) > 1

    grid = np.zeros((len(a_values), len(b_values)))
    total = len(a_values) * len(b_values)
    count = 0
    for i, a_val in enumerate(a_values):
        for j, b_val in enumerate(b_values):
            th = base_thicknesses.copy()
            if a_last:
                th[layer_b_idx] = b_val
                th[layer_a_idx] = a_val
            else:
                th[layer_a_idx] = a_val
                th[layer_b_idx] = b_val
            # The same profile step the single compute uses, and no profile
            # arrays: the per-layer absorptance is integrated from the field
            # either way, so a 2 nm step here against 1 nm there made the same
            # stack report two photocurrents 2e-4 mA/cm2 apart, which is small
            # and is still two answers to one question. keep_profile=False drops
            # only the assembly of x and G, which nothing here reads.
            result = run_tmm(
                n, th, lam,
                n0=n0, is_front_glass=is_front_glass, d_front_nm=d_front_nm,
                sigma=0.0, compute_profile=True, step_nm=step_nm,
                keep_profile=False, incoherent=incoherent,
            )
            grid[i, j] = jsc_mA_cm2(result.layer_absorbance[active_layer_idx], flux, lam)
            count += 1
            if progress_callback is not None:
                progress_callback(count, total)
    return grid

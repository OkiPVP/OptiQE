"""
A worked example whose right answer is known exactly.

Somebody who opens OptiQE for the first time sees an empty window and has to
supply a stack and a measurement before anything happens, which is a poor first
five minutes for a tool whose argument is that it tells you things you would
otherwise miss.

So the tool ships one device. It is not a real measurement, deliberately. A
synthetic one is better here for two reasons: no question of whose data it is or
whether it may be redistributed, and the answer is known in closed form, so the
example doubles as an end-to-end test of the whole chain. The collection
efficiency put in is the collection efficiency that should come back out.

How it is built. The stack below is solved with the tool's own transfer matrix
code, which gives the generation profile G(x, lambda) inside the absorber. A
collection efficiency

    fC(x) = fC(0) * exp(-x / L)

is imposed, with fC(0) and L fixed in this file, and the external quantum
efficiency follows from what that profile actually collects:

    EQE(lambda) = sum_x G(x, lambda) * fC(x) * dx

which is the definition, not an approximation. The reflectance handed over is
the modeled reflectance of the same stack. A little noise is added so the fit
has something to do and the uncertainty machinery has something to chew on;
without it every window is a perfect line and the systematic term collapses to
zero, which is not what real data looks like.

What should come back: fitting the strong-absorption region returns fC(0) close
to TRUE_FC0, and the analysis is being asked to recover a number this module
already knows.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .fc_fit import absorber_slice
from .stack import run_tmm

#: The device. A conventional n-i-p perovskite cell on glass, using only
#: materials that carry a citable source, so the example can be redistributed
#: with the software.
EXAMPLE_LAYERS = [
    "Glass [soda-lime, 10 ppm Fe] (Vogt 2016)",
    "ITO (Minenkov 2024)",
    "Meo2PACZ (Phung 2022)",
    "MAPbI₃ [1.61] (Haddad 2020)",
    "PCBM (Haddad 2020)",
    "BCP (Liu 2005)",
    "Ag (Ciesielski 2017)",
    "Air",
]
EXAMPLE_THICKNESSES = [0.0, 124.0, 10.0, 480.0, 30.0, 8.0, 100.0, 0.0]
EXAMPLE_ACTIVE = 3
EXAMPLE_GLASS_MM = 1.1
#: Ends at 850 nm, the last wavelength of the MAPbI3 (Haddad 2020) column: the
#: EQE is not made up past the absorber's own data.
EXAMPLE_LAMBDA = (325.0, 850.0, 5.0)

#: The truth the example is built from. A cell losing a little collection with
#: depth, which is what the method exists to detect.
TRUE_FC0 = 0.94
TRUE_L_NM = 1800.0

#: Enough noise to look like a measurement and not enough to hide the answer.
#: Fixed seed, so the example is the same every time it is opened and a number
#: quoted from it can be reproduced.
NOISE_EQE = 0.004
NOISE_R = 0.003
SEED = 20260911


@dataclass
class ExampleDevice:
    lam_nm: np.ndarray
    eqe: np.ndarray
    reflectance: np.ndarray
    true_fc0: float
    true_L_nm: float
    true_fc_slope: float          # dfC/dx at x = 0, per nm
    label: str = "Example cell (synthetic)"


def true_fc(x_nm):
    return TRUE_FC0 * np.exp(-np.asarray(x_nm, float) / TRUE_L_NM)


def build_example(db) -> ExampleDevice:
    """Solve the example stack and impose a known collection profile on it."""
    lo, hi, step = EXAMPLE_LAMBDA
    lam = np.arange(lo, hi + step, step)
    n = db.stack_nk(EXAMPLE_LAYERS, lam)
    thicknesses = np.array(EXAMPLE_THICKNESSES, dtype=float)

    result = run_tmm(
        n, thicknesses, lam,
        n0=1.0, is_front_glass=True, d_front_nm=EXAMPLE_GLASS_MM * 1e6,
        compute_profile=True, step_nm=max(step, 1.0),
    )

    sl, npts = absorber_slice(thicknesses, EXAMPLE_ACTIVE, max(step, 1.0))
    d_nm = float(thicknesses[EXAMPLE_ACTIVE])
    dx = d_nm / npts
    x_nm = (np.arange(npts) + 0.5) * dx
    # G is generation per incident photon per nm of depth, so summing G*dx over
    # the absorber gives its absorptance and weighting by fC gives the EQE.
    G = np.asarray(result.profile["G"][:, sl], dtype=float)

    fc = true_fc(x_nm)
    eqe = (G * fc[None, :]).sum(axis=1) * dx
    reflectance = np.asarray(result.reflectance(hemispherical=False), dtype=float)

    rng = np.random.default_rng(SEED)
    # Noise proportional to the signal, NOISE_EQE at the EQE maximum. A
    # constant 0.004 buried the sub-gap EQE (1e-4 and below past 800 nm) in
    # noise, so the Urbach tail of the example came out ragged on a log axis
    # (Herman, 2026-11-19). A real EQE set-up with lock-in detection has a
    # noise that scales with the photocurrent in the same way, to first order.
    sigma = NOISE_EQE * eqe / max(float(eqe.max()), 1e-12)
    eqe = np.clip(eqe + rng.normal(0.0, 1.0, eqe.shape) * sigma, 0.0, 1.0)
    reflectance = np.clip(
        reflectance + rng.normal(0.0, NOISE_R, reflectance.shape), 0.0, 1.0)

    return ExampleDevice(
        lam_nm=lam, eqe=eqe, reflectance=reflectance,
        true_fc0=TRUE_FC0, true_L_nm=TRUE_L_NM,
        true_fc_slope=-TRUE_FC0 / TRUE_L_NM,
    )


def example_stack() -> dict:
    """The stack dictionary the editor expects, matching the device above."""
    lo, hi, step = EXAMPLE_LAMBDA
    return {
        "layers": list(EXAMPLE_LAYERS),
        "thicknesses": list(EXAMPLE_THICKNESSES),
        "lambdaMin": lo,
        "lambdaMax": hi,
        "lambdastep": step,
        "activeLayer": EXAMPLE_ACTIVE,
        "dGlassmm": EXAMPLE_GLASS_MM,
        "dBackmm": 1.1,
        "roughInterface": None,
        "roughSigma": 0.0,
        "roughLc": 50.0,
    }

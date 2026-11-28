"""
Which tabulated n,k of one layer explains the measured reflectance or
transmittance best.

    rows = screen_layer_materials(devices, db=db, layers=layers, layer_index=2,
                                  candidates=[...], bounds=(100, 200), ...)

Asked for on 2026-10-07 by Herman, who was swapping the ITO of a stack by hand
between the IQE tab and the Stack tab to see which published electrode matched
his reflectance. For each candidate the layer is replaced, its thickness fitted
inside the given range together with the layers already being fitted, against
every loaded device, exactly as the IQE tab's thickness fit runs (same targets,
same roughness, same weights). The candidates are ranked by the root mean
square difference between modeled and measured spectra, in percentage points,
averaged over the devices.

What the ranking does not say: that the best candidate is right. A layer whose
thickness is free can absorb part of a wrong n,k, and two candidates within a
fraction of a point of each other are not distinguished by the measurement. The
fitted thickness is reported beside the score so a candidate that wins only by
running to its bracket can be seen doing so.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .collection import as_fraction
from .fitting import MAX_FIT_LAYERS, ExperimentalData, FitConfig, run_fit


@dataclass
class ScreenRow:
    material: str
    #: the screened layer's fitted thickness, mean over the devices, nm
    thickness_nm: float = np.nan
    #: device label -> that device's fitted thickness of the screened layer
    thickness_by_device: dict = field(default_factory=dict)
    #: mean fitted thickness of each other fitted layer, layer index -> nm
    others_nm: dict = field(default_factory=dict)
    #: RMSE of the modeled against the measured spectrum, percentage points,
    #: mean over the devices that measured it; nan where none did
    rmse_r: float = np.nan
    rmse_t: float = np.nan
    #: the same for an absorbance (2026-11-01); an optical density in
    #: hundredths of a unit
    rmse_a: float = np.nan
    #: what the ranking reads: the mean of the fitted spectra's RMSE
    score: float = np.nan
    #: True when the screened layer stopped on its bracket for any device
    at_bound: bool = False
    error: str = ""


def _rmse_pp(lam_model, model, wl, measured) -> float:
    if measured is None or model is None:
        return np.nan
    m = np.interp(wl, lam_model, model)
    ok = np.isfinite(m) & np.isfinite(measured)
    if not ok.any():
        return np.nan
    return float(100.0 * np.sqrt(np.mean((m[ok] - np.asarray(measured, float)[ok]) ** 2)))


def screen_layer_materials(devices, *, db, layers, layer_index: int, candidates,
                           bounds, base_thicknesses, lam, fit_target: str = "R",
                           other_fit=(), n0: float = 1.0, is_front_glass: bool = True,
                           d_front_nm: float = 0.0, sigma: float = 0.0,
                           k_interface=None, Lc: float = 50.0,
                           r_hemispherical: bool = True, t_hemispherical: bool = True,
                           incoherent=None, r_error=None, t_error=None,
                           a_kind: str = "absorptance", a_error=None,
                           global_search: bool = False, progress=None,
                           should_stop=None) -> list[ScreenRow]:
    """
    One ScreenRow per candidate, best first; candidates that failed come last
    with their error.

    devices      dicts with label, wl, r_meas, t_meas, as the IQE tab's dialogs
                 receive them
    other_fit    (layer index, (min, max)) of the other layers to refit with it
    global_search
                 search every fitted layer's whole bracket for each candidate.
                 Off by default, as on the IQE tab: with the absorber refitted
                 too, the search over a 300 to 900 nm bracket moved a 630 nm
                 perovskite to its 830 nm fringe order for every ITO tried, and
                 ranked candidates in an order the film does not have. A
                 descent from the stack's thicknesses keeps each layer in its
                 order; widen the screened layer's range instead.
    progress     called as progress(done, total) after each candidate
    should_stop  returns True to stop early; the rows done so far come back
    """
    want_r = "R" in fit_target.upper()
    want_t = "T" in fit_target.upper()
    want_a = "A" in fit_target.upper()      # an absorbance, as a_kind says
    others = [(int(i), tuple(b)) for i, b in other_fit if int(i) != int(layer_index)]
    indices = [int(layer_index)] + [i for i, _ in others]
    all_bounds = [tuple(bounds)] + [b for _, b in others]
    if len(indices) > MAX_FIT_LAYERS:
        raise ValueError(f"{len(indices)} layers to fit, the limit is {MAX_FIT_LAYERS}: "
                         f"untick a layer on the IQE tab")

    rows = []
    for c, material in enumerate(candidates):
        if should_stop is not None and should_stop():
            break
        row = ScreenRow(material=material)
        try:
            trial_layers = list(layers)
            trial_layers[layer_index] = material
            n = db.stack_nk(trial_layers, lam)
            thick, others_by, r_list, t_list, scores = {}, {i: [] for i, _ in others}, [], [], []
            a_list = []
            for dev in devices:
                # fractions whatever the file held, as the IQE tab reads them
                r_meas = None if dev.get("r_meas") is None else as_fraction(dev["r_meas"])
                t_meas = None if dev.get("t_meas") is None else as_fraction(dev["t_meas"])
                a_meas = None if dev.get("a_meas") is None else np.asarray(dev["a_meas"], float)
                missing = [q for q, want, got in (("R", want_r, r_meas), ("T", want_t, t_meas),
                                                  ("A", want_a, a_meas)) if want and got is None]
                if missing:
                    raise ValueError(f"{dev['label']} has no measured {missing[0]} to fit")
                cfg = FitConfig(
                    fit_layer_indices=indices, bounds=all_bounds,
                    use_R=want_r, use_T=want_t,
                    Rexp=ExperimentalData(lam=dev["wl"], values=r_meas) if want_r else None,
                    Texp=ExperimentalData(lam=dev["wl"], values=t_meas) if want_t else None,
                    roughness_mode=sigma > 0, sigma=sigma, k_interface=k_interface, Lc=Lc,
                    r_hemispherical=r_hemispherical, t_hemispherical=t_hemispherical,
                    incoherent=incoherent, global_search=global_search,
                    r_error=r_error, t_error=t_error,
                    use_A=want_a, a_kind=a_kind, a_error=a_error,
                    Aexp=ExperimentalData(lam=dev["wl"], values=a_meas) if want_a else None)
                fit = run_fit(np.asarray(base_thicknesses, float), n, lam, cfg,
                              n0=n0, is_front_glass=is_front_glass, d_front_nm=d_front_nm)
                thick[dev["label"]] = float(fit.fitted_thicknesses[int(layer_index)])
                for i, _ in others:
                    others_by[i].append(float(fit.fitted_thicknesses[i]))
                row.at_bound = row.at_bound or int(layer_index) in fit.at_bound
                r_rmse = _rmse_pp(fit.lam, fit.R_at_fit, dev["wl"], r_meas)
                t_rmse = _rmse_pp(fit.lam, fit.T_at_fit, dev["wl"], t_meas)
                a_rmse = (_rmse_pp(fit.lam, fit.A_at_fit, dev["wl"], a_meas)
                          if want_a and fit.A_at_fit is not None else np.nan)
                r_list.append(r_rmse)
                t_list.append(t_rmse)
                a_list.append(a_rmse)
                fitted = (([r_rmse] if want_r else []) + ([t_rmse] if want_t else [])
                          + ([a_rmse] if want_a else []))
                scores.append(float(np.mean(fitted)))
            row.thickness_by_device = thick
            row.thickness_nm = float(np.mean(list(thick.values())))
            row.others_nm = {i: float(np.mean(v)) for i, v in others_by.items() if v}
            row.rmse_r = float(np.nanmean(r_list)) if np.isfinite(r_list).any() else np.nan
            row.rmse_t = float(np.nanmean(t_list)) if np.isfinite(t_list).any() else np.nan
            row.rmse_a = float(np.nanmean(a_list)) if np.isfinite(a_list).any() else np.nan
            row.score = float(np.mean(scores))
        except Exception as exc:          # one bad candidate must not end the screen
            row.error = str(exc)
        rows.append(row)
        if progress is not None:
            progress(c + 1, len(candidates))
    rows.sort(key=lambda r: (not np.isfinite(r.score), r.score if np.isfinite(r.score) else 0.0))
    return rows

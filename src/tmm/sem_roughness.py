#!/usr/bin/env python3
"""
sem_interface_roughness.py
==========================

Written by Kurt Taretto (Universidad Nacional del Comahue) and included in
OptiQE from 5.4.4, where it is driven by the "Roughness from SEM" window
(gui/sem_roughness_dialog.py). The analysis is his, unchanged. What OptiQE
added, and nothing else:

  - `analyse` and `write_outputs` accept an image already loaded as an array as
    well as a path, since the window has the image open already
  - a trace that reaches the edge of its search band is recorded in the result
    (`notes`) as well as printed, so the window can show it
  - a layer between two interfaces whose names carry no "/" is named after the
    lower interface instead of raising IndexError
  - the overview figure is drawn on a matplotlib Figure of its own instead of
    through pyplot after matplotlib.use("Agg"), which inside the program would
    switch the backend under its own plots; the picture is the same
  - the output files are written as UTF-8, since on Windows the default
    encoding cannot write the subscripts in the library's material names
  - an interface can be given as a guide, points clicked along it, instead of
    a band of rows: the tracker then searches a corridor of +-half_width rows
    that follows the guide (`trace_interface_guided`). Same score, same
    dynamic program, same sub-pixel step; only the region searched differs.
    A rectangle of rows cannot separate two edges that lie close together,
    such as the top of a film and the dim tops of the grains behind the
    cleave, and a band wide enough for an undulating surface lets the trace
    hop between them. `band` configs work exactly as before.
  - `database_from_library` builds the n,k database from OptiQE's own workbook,
    and `suggest_polarity` reads the contrast polarity off a band; both are
    conveniences for the window and are not used by the command line

Extract interface roughness, correlation length and layer-thickness statistics
from a cross-sectional SEM micrograph.

What it does
------------
1.  Traces each interface across every image column with a dynamic-programming
    edge tracker running on the vertical intensity gradient, then refines each
    point to sub-pixel accuracy by parabolic interpolation.
2.  Per interface: rms roughness sigma (after linear detrend), autocorrelation
    function, correlation length L_c (1/e crossing) plus Gaussian, exponential
    and self-affine fits, and the finite-field-of-view statistical error.
3.  Per layer (between consecutive interfaces): mean thickness and its rms
    fluctuation.
4.  Given an n,k database, estimates how much light each interface throws out
    of the specular beam and sets two boolean flags -- `is_highest_scattering`
    on the worst interface, and `is_most_variable` on the layer with the
    largest thickness rms.  Without a database it falls back to flagging the
    interface with the largest sigma (`is_roughest`).

What it does NOT do
-------------------
It cannot find the scale bar or the interfaces for you.  You must supply
`nm_per_px` and, for each interface, a row band to search in and the contrast
polarity.  Open the image, read off those numbers, put them in the CONFIG block
(or a JSON file via --config), and check the overlay PNG before trusting output.

Scattering metric
-----------------
For each interface and each wavelength, the fraction of the light arriving
there that leaves the specular beam:

    S(lam) = (1 - R_flat) * (1 - T_fac)  +  R_flat * (1 - R_fac)

    T_fac = exp[-(2*pi*sigma*(n2-n1)/lam)^2]     Filinski, phys. stat. sol. (b)
                                                 49, 577 (1972); Carniglia,
                                                 Opt. Eng. 18, 104 (1979)
    R_fac = exp[-(4*pi*sigma*n_inc/lam)^2]       Bennett & Porteus, JOSA 51,
                                                 123 (1961)
    R_flat = |(n1~ - n2~)/(n1~ + n2~)|^2         normal-incidence Fresnel,
                                                 complex n

These are Kirchhoff scalar-theory results, strictly valid when the lateral
correlation length is much larger than the wavelength in the medium.  That is
NOT the case here, so the script also reports `prop_frac`: the fraction of the
roughness power spectrum with lateral period longer than lam/max(n1,n2), which
is the part that can diffract into a propagating order at all (grating
equation).  `S_gated = S * prop_frac` is reported as a more conservative
figure; choose which one the flag follows with --flag-on.

Several n,k datasets usually exist per material.  The script evaluates every
above x below combination and reports the median with the full min-max spread,
so dataset choice shows up as an explicit uncertainty rather than a hidden one.

Usage
-----
    python sem_interface_roughness.py micrograph.png --outdir results
    python sem_interface_roughness.py micrograph.png --nk-db nk_data.xlsx
    python sem_interface_roughness.py micrograph.png --config fu2015.json \
        --nk-db nk_data.xlsx --flag-on S_gated

Requires: numpy, scipy, pillow; openpyxl for an .xlsx database; matplotlib for
the overview plot.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.optimize import curve_fit


# --------------------------------------------------------------------------
# CONFIG -- edit this, or override with --config file.json
# --------------------------------------------------------------------------
# Values below reproduce Fu et al., Nat. Commun. 6:8932 (2015), Fig. 4a.
#
#   nm_per_px : scale-bar length in nm divided by its length in pixels.
#   interfaces: ordered TOP to BOTTOM.  `band` = (row_min, row_max) to search.
#               `polarity` = "dark_to_bright" if the material below the
#               interface is brighter, "bright_to_dark" if it is darker.
#               `material_above` / `material_below` are substring queries into
#               the n,k database; every dataset matching them is used.
#   optics    : `eval_band_nm` is the wavelength range the metric averages over.
#               `illumination_side` says which end of the stack the light
#               enters -- "top" or "bottom" of the IMAGE.  For Fu 2015 the
#               glass/FTO is at the bottom, so front illumination is "bottom".

DEFAULT_CONFIG = {
    "nm_per_px": 1000.0 / 212.5,          # 1 um scale bar spanning 212.5 px
    "grad_sigma": 1.0,                    # px, Gaussian pre-smoothing
    "step_penalty": 0.8,                  # DP curvature penalty per px of jump
    "max_step": 2,                        # px, max row change between columns
    "x_range": None,                      # (x0, x1) or null for the full width
    "optics": {
        "eval_band_nm": [400, 1000],
        "illumination_side": "bottom",
        "reduce": "mean",            # "mean" or "max" over eval_band_nm
        "min_overlap_frac": 0.95,    # drop pairs not covering this much of the band
    },
    "interfaces": [
        {"name": "Spiro/perovskite", "band": [86, 145],
         "polarity": "dark_to_bright",
         "material_above": "Spiro-OMeTAD",
         "material_below": {"match": "MAPbI3", "exclude": ["Cl", "crystal"]}},
        {"name": "perovskite/PCBM", "band": [150, 182],
         "polarity": "bright_to_dark",
         "material_above": {"match": "MAPbI3", "exclude": ["Cl", "crystal"]},
         "material_below": {"match": "PCBM", "exclude": ["P3HT"]}},
        {"name": "PCBM/ZnO", "band": [172, 212],
         "polarity": "dark_to_bright",
         "material_above": {"match": "PCBM", "exclude": ["P3HT"]},
         "material_below": "ZnO"},
    ],
}


# --------------------------------------------------------------------------
# Tracing
# --------------------------------------------------------------------------

def load_gray(path: str) -> np.ndarray:
    """Load an image as a float64 greyscale array, shape (rows, cols)."""
    return np.asarray(Image.open(path).convert("L"), dtype=float)


def scale_from_bar(bar_length_px: float, bar_length_nm: float) -> float:
    """Convenience: nm per pixel from a measured scale bar."""
    return bar_length_nm / bar_length_px


def _dp_path(score: np.ndarray, max_step: int, step_penalty: float) -> np.ndarray:
    """
    Maximum-score path left to right through `score` (rows x cols), moving at
    most `max_step` rows per column and paying `step_penalty` per row of jump.

    Returns the row index chosen in each column.
    """
    n, m = score.shape
    D = np.full((n, m), -np.inf)
    P = np.zeros((n, m), dtype=np.int64)
    D[:, 0] = score[:, 0]

    for x in range(1, m):
        best = np.full(n, -np.inf)
        arg = np.zeros(n, dtype=np.int64)
        for k in range(-max_step, max_step + 1):
            # shifted[i] = D[i - k, x-1]: arriving at row i from row i-k
            shifted = np.roll(D[:, x - 1], k)
            if k > 0:
                shifted[:k] = -np.inf
            elif k < 0:
                shifted[k:] = -np.inf
            cand = shifted - step_penalty * abs(k)
            upd = cand > best
            best[upd] = cand[upd]
            arg[upd] = k
        D[:, x] = best + score[:, x]
        P[:, x] = arg

    y = int(np.argmax(D[:, m - 1]))
    path = [y]
    for x in range(m - 1, 0, -1):
        y = y - P[y, x]
        path.append(y)
    return np.asarray(path[::-1])


def _subpixel(score: np.ndarray, path: np.ndarray) -> np.ndarray:
    """Parabolic refinement of each path point against its vertical neighbors."""
    n = score.shape[0]
    out = np.empty(len(path), dtype=float)
    for x, y in enumerate(path):
        y = int(np.clip(y, 1, n - 2))
        a, b, c = score[y - 1, x], score[y, x], score[y + 1, x]
        den = a - 2.0 * b + c
        d = 0.5 * (a - c) / den if abs(den) > 1e-12 else 0.0
        out[x] = y + float(np.clip(d, -1.0, 1.0))
    return out


def trace_interface(img: np.ndarray, band, polarity: str,
                    grad_sigma: float, max_step: int,
                    step_penalty: float) -> np.ndarray:
    """
    Trace one interface.  Returns its sub-pixel row position in every column,
    in ABSOLUTE image row coordinates (not band-relative).
    """
    r0, r1 = int(band[0]), int(band[1])
    grad = np.gradient(gaussian_filter(img, grad_sigma), axis=0)
    if polarity == "dark_to_bright":
        score_full = grad            # brightness increasing downward
    elif polarity == "bright_to_dark":
        score_full = -grad
    else:
        raise ValueError(f"polarity must be dark_to_bright or bright_to_dark, got {polarity!r}")

    score = score_full[r0:r1, :]
    score = (score - score.mean()) / score.std()
    path = _dp_path(score, max_step=max_step, step_penalty=step_penalty)
    return _subpixel(score, path) + r0


def guide_rows(ncols: int, guide_x, guide_y) -> np.ndarray:
    """The guide's row in every column: straight lines between the clicked
    points, held flat beyond the first and the last."""
    gx = np.asarray(guide_x, dtype=float)
    gy = np.asarray(guide_y, dtype=float)
    order = np.argsort(gx)
    return np.interp(np.arange(ncols, dtype=float), gx[order], gy[order])


def trace_interface_guided(img: np.ndarray, guide_x, guide_y, half_width: float,
                           polarity: str, grad_sigma: float, max_step: int,
                           step_penalty: float):
    """
    Trace one interface inside a corridor that follows a guide.

    `trace_interface` searches a rectangle of rows. This searches the rows
    within `half_width` of the guide in each column, and nothing else: the
    score is Kurt's, normalized over the corridor, and every pixel outside it is
    given a score no path can afford. Returns the sub-pixel row in every column,
    in absolute image rows, and the guide's own row in every column.
    """
    n_rows, n_cols = img.shape
    guide = guide_rows(n_cols, guide_x, guide_y)
    w = float(half_width)
    r0 = max(int(np.floor(guide.min() - w)) - 1, 0)
    r1 = min(int(np.ceil(guide.max() + w)) + 2, n_rows)
    grad = np.gradient(gaussian_filter(img, grad_sigma), axis=0)
    if polarity == "dark_to_bright":
        score_full = grad
    elif polarity == "bright_to_dark":
        score_full = -grad
    else:
        raise ValueError(f"polarity must be dark_to_bright or bright_to_dark, got {polarity!r}")
    score = score_full[r0:r1, :].copy()
    rows = np.arange(r0, r1, dtype=float)[:, None]
    inside = np.abs(rows - guide[None, :]) <= w
    vals = score[inside]
    score = (score - vals.mean()) / (vals.std() or 1.0)
    score[~inside] = -1e6
    path = _dp_path(score, max_step=max_step, step_penalty=step_penalty)
    return _subpixel(score, path) + r0, guide


def suggest_polarity_guided(img: np.ndarray, guide_x, guide_y, half_width: float,
                            grad_sigma: float = 1.0) -> str:
    """
    The polarity of the edge a guide was drawn along: in every column, the
    sign of the strongest vertical gradient inside the corridor, and the
    majority of those. A suggestion for the user to confirm.
    """
    img = np.asarray(img, dtype=float)
    guide = guide_rows(img.shape[1], guide_x, guide_y)
    grad = np.gradient(gaussian_filter(img, grad_sigma), axis=0)
    votes = 0
    for x in range(img.shape[1]):
        lo = max(int(round(guide[x] - half_width)), 0)
        hi = min(int(round(guide[x] + half_width)) + 1, img.shape[0])
        if hi - lo < 2:
            continue
        g = grad[lo:hi, x]
        votes += 1 if g[int(np.argmax(np.abs(g)))] > 0 else -1
    return "dark_to_bright" if votes >= 0 else "bright_to_dark"


def interface_contrast(img: np.ndarray, rows: np.ndarray, half_win: int = 6) -> float:
    """
    Greyscale step across the interface, as a fraction of the image range.
    A rough trust indicator: below ~0.15 the trace is only weakly constrained.
    """
    above, below = [], []
    n = img.shape[0]
    for x, y in enumerate(rows):
        y = int(round(y))
        lo, hi = max(y - half_win, 0), min(y + half_win + 1, n)
        if y - 2 >= lo:
            above.append(img[lo:y - 1, x].mean())
        if y + 2 < hi:
            below.append(img[y + 2:hi, x].mean())
    if not above or not below:
        return float("nan")
    return abs(np.mean(below) - np.mean(above)) / (img.max() - img.min())


# --------------------------------------------------------------------------
# n,k database and the scattering metric
# --------------------------------------------------------------------------

_SUB = str.maketrans("\u2080\u2081\u2082\u2083\u2084\u2085\u2086\u2087\u2088\u2089", "0123456789")


def _norm(text: str) -> str:
    """Fold subscript digits and case so 'MAPbI3' matches 'MAPbI\u2083'."""
    return text.translate(_SUB).lower()


def load_nk_database(path: str, sheet: str = "nk") -> dict:
    """
    Read an n,k workbook laid out as one wavelength column followed by
    '<material>_n' / '<material>_k' pairs.  Blank cells mark the ends of each
    material's own range and are dropped.  Also accepts a .csv with the same
    header convention.

    Returns {material_name: {"lam": ndarray, "n": ndarray, "k": ndarray}}.
    """
    if path.lower().endswith((".xlsx", ".xlsm")):
        try:
            import openpyxl
        except ImportError:                                     # pragma: no cover
            raise SystemExit("reading .xlsx needs openpyxl (pip install openpyxl)")
        ws = openpyxl.load_workbook(path, data_only=True)[sheet]
        header = [c.value for c in ws[1]]
        body = list(ws.iter_rows(min_row=2, values_only=True))
    else:
        with open(path, newline="") as fh:
            rd = list(csv.reader(fh))
        header, body = rd[0], rd[1:]

    def column(j):
        out = np.full(len(body), np.nan)
        for i, row in enumerate(body):
            v = row[j] if j < len(row) else None
            if isinstance(v, (int, float)):
                out[i] = float(v)
            elif isinstance(v, str):
                try:
                    out[i] = float(v.strip().replace(",", "."))
                except ValueError:
                    pass
        return out

    lam = column(0)
    db = {}
    for j, name in enumerate(header):
        if not isinstance(name, str) or not name.endswith("_n"):
            continue
        base = name[:-2]
        try:
            jk = header.index(base + "_k")
        except ValueError:
            continue
        n, k = column(j), column(jk)
        good = ~np.isnan(lam) & ~np.isnan(n)
        if good.sum() < 5:
            continue
        kk = np.where(np.isnan(k[good]), 0.0, k[good])
        db[base] = {"lam": lam[good], "n": n[good], "k": kk}
    return db


def find_materials(db: dict, query) -> list:
    """
    Resolve a material selector against the database.  Matching is substring,
    subscript- and case-insensitive, so it is deliberately loose -- ALWAYS look
    at what it returned.  Three selector forms:

        "PCBM"                                  substring
        ["PCBM (Chen 2015)", "PCBM (Haddad 2020)"]   exact names
        {"match": "PCBM", "exclude": ["P3HT"]}  substring minus substrings

    The loose form is a trap on its own: "PCBM" also hits "P3HT:PCBM", and
    "MAPbI3" also hits "MAPbI3-xClx".  Use `exclude`, or list names outright.
    """
    if isinstance(query, (list, tuple)):
        missing = [q for q in query if q not in db]
        if missing:
            raise KeyError(f"not in database: {missing}")
        return sorted(query)
    excl = []
    if isinstance(query, dict):
        excl = [_norm(e) for e in query.get("exclude", [])]
        query = query["match"]
    q = _norm(query)
    return sorted(name for name in db
                  if q in _norm(name) and not any(e in _norm(name) for e in excl))


def _fresnel_R(n1, k1, n2, k2):
    a = n1 - 1j * k1
    b = n2 - 1j * k2
    return np.abs((a - b) / (a + b)) ** 2


def propagating_fraction(profile_nm: np.ndarray, dx_nm: float, lam_nm, n_max):
    """
    Fraction of the roughness power spectrum with lateral period longer than
    lam/n_max -- the components that can diffract into a propagating order
    (grating equation).  Kirchhoff scalar theory implicitly assumes this is 1.
    """
    m = len(profile_nm)
    w = np.hanning(m)
    corr = np.sum(w ** 2) / m
    psd = (np.abs(np.fft.rfft(profile_nm * w)) ** 2) * dx_nm / (m * corr)
    freq = np.fft.rfftfreq(m, dx_nm)
    total = np.trapezoid(psd[1:], freq[1:])
    out = np.empty(len(np.atleast_1d(lam_nm)))
    for i, (lam, nmx) in enumerate(zip(np.atleast_1d(lam_nm), np.atleast_1d(n_max))):
        sel = (freq > 0) & (freq < nmx / lam)
        out[i] = np.trapezoid(psd[sel], freq[sel]) / total if sel.any() else 0.0
    return out


def scattering_for_pair(sigma_nm, profile_nm, dx_nm, above, below,
                        grid_nm, incidence="above"):
    """
    Specular loss spectrum S(lam) for one pair of n,k datasets.

    Returns (S, S_gated, prop_frac, valid_mask) on `grid_nm`.  Wavelengths
    outside either dataset's own range are masked out, never extrapolated.
    """
    lo = max(above["lam"].min(), below["lam"].min())
    hi = min(above["lam"].max(), below["lam"].max())
    valid = (grid_nm >= lo) & (grid_nm <= hi)
    if not valid.any():
        return None

    lam = grid_nm[valid]
    n1 = np.interp(lam, above["lam"], above["n"])
    k1 = np.interp(lam, above["lam"], above["k"])
    n2 = np.interp(lam, below["lam"], below["n"])
    k2 = np.interp(lam, below["lam"], below["k"])

    n_inc = n1 if incidence == "above" else n2
    T_fac = np.exp(-((2 * np.pi * sigma_nm * (n2 - n1) / lam) ** 2))
    R_fac = np.exp(-((4 * np.pi * sigma_nm * n_inc / lam) ** 2))
    R_flat = _fresnel_R(n1, k1, n2, k2)

    S = (1.0 - R_flat) * (1.0 - T_fac) + R_flat * (1.0 - R_fac)
    prop = propagating_fraction(profile_nm, dx_nm, lam, np.maximum(n1, n2))
    return {"lam": lam, "S": S, "S_gated": S * prop, "prop": prop,
            "valid_frac": float(valid.mean())}


def interface_scattering(iface, db, optics):
    """
    Run `scattering_for_pair` over every above x below dataset combination and
    summarize.  Median across combinations is the headline; the min-max spread
    is how much the choice of n,k dataset matters.
    """
    band = optics.get("eval_band_nm", [400, 1000])
    grid = np.arange(float(band[0]), float(band[1]) + 1.0, 1.0)
    reduce_how = optics.get("reduce", "mean")
    min_ov = optics.get("min_overlap_frac", 0.95)
    inc = "above" if optics.get("illumination_side", "top") == "top" else "below"

    names_a = find_materials(db, iface["material_above"])
    names_b = find_materials(db, iface["material_below"])
    if not names_a or not names_b:
        return {"error": f"no database match for "
                         f"{iface['material_above'] if not names_a else iface['material_below']!r}"}

    rows = []
    for na in names_a:
        for nb in names_b:
            res = scattering_for_pair(iface["sigma_nm"], iface["profile_nm"],
                                      iface["_dx_nm"], db[na], db[nb], grid, inc)
            if res is None or res["valid_frac"] < min_ov:
                continue
            red = np.max if reduce_how == "max" else np.mean
            rows.append({
                "above": na, "below": nb,
                "S": float(red(res["S"])),
                "S_gated": float(red(res["S_gated"])),
                "S_max": float(res["S"].max()),
                "S_max_lam": float(res["lam"][int(np.argmax(res["S"]))]),
                "prop": float(np.mean(res["prop"])),
                "coverage": res["valid_frac"],
                "mean_dn": float(np.mean(np.interp(res["lam"], db[nb]["lam"], db[nb]["n"])
                                         - np.interp(res["lam"], db[na]["lam"], db[na]["n"]))),
            })
    if not rows:
        return {"error": "no dataset pair covers enough of the evaluation band"}

    S = np.array([r["S"] for r in rows])
    Sg = np.array([r["S_gated"] for r in rows])
    return {
        "n_pairs": len(rows),
        "n_datasets": (len(names_a), len(names_b)),
        "datasets_above": names_a,
        "datasets_below": names_b,
        "S_median": float(np.median(S)), "S_min": float(S.min()), "S_max_over_pairs": float(S.max()),
        "S_gated_median": float(np.median(Sg)),
        "S_gated_min": float(Sg.min()), "S_gated_max": float(Sg.max()),
        "prop_mean": float(np.mean([r["prop"] for r in rows])),
        "coverage_min": float(min(r["coverage"] for r in rows)),
        "worst_pair": max(rows, key=lambda r: r["S"]),
        "pairs": rows,
    }


# --------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------

def autocovariance(h: np.ndarray) -> np.ndarray:
    """Unbiased autocovariance (divide by N-k), normalized to C(0) = 1."""
    n = len(h)
    ac = np.array([np.mean(h[:n - k] * h[k:]) for k in range(n // 2)])
    return ac / ac[0]


def roughness_stats(rows_px: np.ndarray, nm_per_px: float) -> dict:
    """
    sigma_rms, correlation length and ACF model fits for one traced interface.
    Input is the row position per column; a linear tilt is removed first.
    """
    x = np.arange(len(rows_px)) * nm_per_px
    h = rows_px * nm_per_px
    h = h - np.polyval(np.polyfit(x, h, 1), x)       # remove specimen tilt

    sigma = float(h.std(ddof=1))
    C = autocovariance(h)
    r = np.arange(len(C)) * nm_per_px

    # L_c: first crossing of 1/e, linearly interpolated
    below = np.flatnonzero(C < 1.0 / np.e)
    if len(below) == 0:
        return {"sigma_nm": sigma, "Lc_nm": float("nan")}
    i = below[0]
    Lc = float(np.interp(1.0 / np.e, [C[i], C[i - 1]], [r[i], r[i - 1]]))

    zeros = np.flatnonzero(C < 0.0)
    first_zero = float(r[zeros[0]]) if len(zeros) else float("nan")

    # model fits over the initial decay
    mask = r <= min(3.0 * Lc, 0.25 * x[-1])
    fits = {}
    models = [
        ("gauss",      lambda rr, L: np.exp(-(rr / L) ** 2),            [Lc],      ([1.0], [1e4])),
        ("exp",        lambda rr, L: np.exp(-rr / L),                   [Lc],      ([1.0], [1e4])),
        ("self_affine", lambda rr, L, a: np.exp(-(rr / L) ** (2 * a)),  [Lc, 0.8], ([1.0, 0.1], [1e4, 2.0])),
    ]
    for name, fn, p0, bounds in models:
        try:
            p, _ = curve_fit(fn, r[mask], C[mask], p0=p0, bounds=bounds, maxfev=60000)
            rmse = float(np.sqrt(np.mean((fn(r[mask], *p) - C[mask]) ** 2)))
            fits[name] = {"L_nm": float(p[0]), "rmse": rmse}
            if len(p) > 1:
                fits[name]["alpha"] = float(p[1])
        except Exception as exc:                                    # pragma: no cover
            fits[name] = {"L_nm": float("nan"), "rmse": float("nan"), "error": str(exc)}

    # finite field of view: how many independent correlation lengths fit in it
    L_total = x[-1]
    n_ind = L_total / (2.0 * Lc)
    return {
        "sigma_nm": sigma,
        "sigma_stat_err_pct": float(100.0 / np.sqrt(2.0 * n_ind)),
        "Lc_nm": Lc,
        "first_acf_zero_nm": first_zero,
        "n_independent": float(n_ind),
        "fits": fits,
        "profile_nm": h,
        "acf": C,
        "acf_lag_nm": r,
    }


def spectral_budget(h: np.ndarray, nm_per_px: float, cuts=(1600, 1200, 800, 600, 400, 300, 220, 150, 100, 50, 20)):
    """
    Cumulative rms carried by lateral wavelengths LONGER than each cut.
    If the value is still climbing steeply at the longest cut, sigma has not
    converged in this field of view and should be quoted as a lower bound.
    """
    n = len(h)
    w = np.hanning(n)
    corr = np.sum(w ** 2) / n
    psd = (np.abs(np.fft.rfft(h * w)) ** 2) * nm_per_px / (n * corr)
    freq = np.fft.rfftfreq(n, nm_per_px)
    out = {}
    for cut in cuts:
        m = (freq > 0) & (freq < 1.0 / cut)
        out[cut] = float(np.sqrt(2.0 * np.trapezoid(psd[m], freq[m]))) if m.any() else 0.0
    return out


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------

def analyse(image_path, cfg: dict, db: dict | None = None) -> dict:
    img = (load_gray(image_path) if isinstance(image_path, str)
           else np.asarray(image_path, dtype=float))
    if cfg.get("x_range"):
        x0, x1 = cfg["x_range"]
        img = img[:, int(x0):int(x1)]
    nm = float(cfg["nm_per_px"])

    interfaces = []
    notes = []
    x_shift = int(cfg["x_range"][0]) if cfg.get("x_range") else 0
    for spec in cfg["interfaces"]:
        guide = None
        if spec.get("guide"):
            g = spec["guide"]
            rows, guide = trace_interface_guided(
                img, np.asarray(g["x"], dtype=float) - x_shift, g["y"],
                g.get("half_width", 15.0), spec["polarity"],
                grad_sigma=cfg.get("grad_sigma", 1.0),
                max_step=cfg.get("max_step", 2),
                step_penalty=cfg.get("step_penalty", 0.8),
            )
        else:
            rows = trace_interface(
                img, spec["band"], spec["polarity"],
                grad_sigma=cfg.get("grad_sigma", 1.0),
                max_step=cfg.get("max_step", 2),
                step_penalty=cfg.get("step_penalty", 0.8),
            )
        st = roughness_stats(rows, nm)
        st.update({
            "name": spec["name"],
            "rows_px": rows,
            "depth_nm": rows * nm,
            "_dx_nm": nm,
            "contrast": interface_contrast(img, rows),
            "spectral_budget": spectral_budget(st["profile_nm"], nm),
            "is_roughest": False,
            "is_highest_scattering": False,
            "scatter": None,
        })
        # sigma convergence: fraction of variance beyond half the field of view
        half_field = 0.5 * len(rows) * nm
        cut = min(st["spectral_budget"], key=lambda c: abs(c - half_field))
        st["converge_cut_nm"] = cut
        st["frac_variance_beyond_half_field"] = (
            float((st["spectral_budget"][cut] / st["sigma_nm"]) ** 2) if st["sigma_nm"] else float("nan"))
        st["sigma_converged"] = bool(st["frac_variance_beyond_half_field"] < 0.35)

        # did the tracker run into the edge of its search band?
        if guide is not None:
            # a guided trace touches its corridor where it is within 1.5 rows
            # of either wall; the columns are kept so they can be shown
            w = float(spec["guide"].get("half_width", 15.0))
            touch = np.abs(rows - guide) > w - 1.5
            st["guide_rows"] = guide
            st["touch_columns"] = np.flatnonzero(touch)
            st["band_touched"] = bool(touch.any())
            spec = {**spec, "band": (int(np.floor(guide.min() - w)),
                                     int(np.ceil(guide.max() + w)))}
        else:
            r0, r1 = spec["band"]
            st["band_touched"] = bool((rows < r0 + 1.5).any() or (rows > r1 - 2.5).any())
            st["touch_columns"] = np.flatnonzero((rows < r0 + 1.5) | (rows > r1 - 2.5))
        if st["band_touched"]:
            notes.append(
                f"'{spec['name']}' trace reaches the edge of its search band "
                f"{tuple(spec['band'])}. Either the band is too tight, or the "
                f"interface is not resolvable there and the band is doing the work "
                f"of a prior. Compare a wider band: if sigma jumps and the layer "
                f"thickness goes implausible, keep the tight band.")
            try:        # a console that cannot print the name must not stop the run
                print(f"NOTE: '{spec['name']}' trace reaches the edge of its search band "
                      f"{tuple(spec['band'])}. Either the band is too tight, or the interface is "
                      f"not resolvable there and the band is doing the work of a prior. Inspect "
                      f"overview.png, and compare a wider band: if sigma jumps and the layer "
                      f"thickness goes implausible, keep the tight band.", file=sys.stderr)
            except (UnicodeEncodeError, AttributeError, OSError):
                pass
        interfaces.append(st)

    layers = []
    for a, b in zip(interfaces[:-1], interfaces[1:]):
        t = (b["rows_px"] - a["rows_px"]) * nm
        layers.append({
            "name": (a["name"].split("/")[1].strip() if "/" in a["name"]
                     else f"below {a['name']}"),        # medium between the two
            "bounded_by": (a["name"], b["name"]),
            "thickness_mean_nm": float(t.mean()),
            "thickness_rms_nm": float(t.std(ddof=1)),
            "thickness_cv_pct": float(100.0 * t.std(ddof=1) / t.mean()) if t.mean() else float("nan"),
            "interface_correlation": float(np.corrcoef(a["rows_px"], b["rows_px"])[0, 1]),
            "thickness_nm": t,
            "is_most_variable": False,
        })

    # ---- optical scattering per interface --------------------------------
    optics = cfg.get("optics", {})
    flag_on = optics.get("flag_on", "S")          # "S" or "S_gated"
    if db:
        for st, spec in zip(interfaces, cfg["interfaces"]):
            if "material_above" not in spec or "material_below" not in spec:
                continue
            st["scatter"] = interface_scattering({**spec, **st}, db, optics)

    # ---- the two flags -------------------------------------------------
    if interfaces:
        interfaces[int(np.argmax([i["sigma_nm"] for i in interfaces]))]["is_roughest"] = True
        scored = [i for i in interfaces
                  if i["scatter"] and "error" not in i["scatter"]]
        if scored:
            key = "S_gated_median" if flag_on == "S_gated" else "S_median"
            best = max(scored, key=lambda i: i["scatter"][key])
            best["is_highest_scattering"] = True
    if layers:
        layers[int(np.argmax([l["thickness_rms_nm"] for l in layers]))]["is_most_variable"] = True
        # secondary, relative criterion -- reported, not flagged
        for l in layers:
            l["is_most_variable_relative"] = False
        layers[int(np.argmax([l["thickness_cv_pct"] for l in layers]))]["is_most_variable_relative"] = True

    return {"nm_per_px": nm, "n_columns": img.shape[1],
            "field_of_view_nm": img.shape[1] * nm,
            "eval_band_nm": optics.get("eval_band_nm", [400, 1000]),
            "illumination_side": optics.get("illumination_side", "top"),
            "reduce": optics.get("reduce", "mean"),
            "flag_on": flag_on,
            "interfaces": interfaces, "layers": layers, "notes": notes}


def report(res: dict) -> str:
    L = []
    L.append(f"pixel size {res['nm_per_px']:.4f} nm   field of view {res['field_of_view_nm']:.0f} nm "
             f"({res['n_columns']} columns)")
    L.append("")
    L.append("INTERFACES -- geometry")
    L.append(f"{'':2} {'name':<22}{'sigma':>9}{'+-stat':>8}{'Lc(1/e)':>9}{'Lc gauss':>10}"
             f"{'Lc exp':>8}{'alpha':>7}{'contrast':>10}{'conv':>6}")
    for i in res["interfaces"]:
        f = i["fits"]
        L.append(f"   {i['name']:<22}{i['sigma_nm']:>7.1f}nm{i['sigma_stat_err_pct']:>7.0f}%"
                 f"{i['Lc_nm']:>8.0f}nm{f['gauss']['L_nm']:>9.0f}nm{f['exp']['L_nm']:>7.0f}nm"
                 f"{f['self_affine'].get('alpha', float('nan')):>7.2f}{i['contrast']:>10.2f}"
                 f"{('yes' if i['sigma_converged'] else 'NO'):>6}"
                 + ("   <- trace hits band edge, see note" if i.get("band_touched") else ""))
    L.append("")

    scored = [i for i in res["interfaces"] if i["scatter"] and "error" not in i["scatter"]]
    if scored:
        b = res["eval_band_nm"]
        L.append(f"INTERFACES -- specular loss, {res['reduce']} over {b[0]}-{b[1]} nm, "
                 f"light entering from the {res['illumination_side']} of the image")
        L.append(f"{'':2} {'name':<22}{'S':>8}{'(min-max over nk)':>21}{'S_gated':>10}"
                 f"{'prop':>7}{'pairs':>7}{'cover':>7}   worst n,k pair")
        for i in res["interfaces"]:
            sc = i["scatter"]
            if not sc:
                L.append(f"   {i['name']:<22}   (no materials given)")
                continue
            if "error" in sc:
                L.append(f"   {i['name']:<22}   {sc['error']}")
                continue
            flag = ">>" if i["is_highest_scattering"] else "  "
            w = sc["worst_pair"]
            span = "{:.2f}-{:.2f}%".format(100 * sc["S_min"], 100 * sc["S_max_over_pairs"])
            L.append(f"{flag} {i['name']:<22}{100*sc['S_median']:>7.2f}%{span:>21}"
                     f"{100*sc['S_gated_median']:>9.2f}%{sc['prop_mean']:>7.2f}"
                     f"{sc['n_pairs']:>7}{sc['coverage_min']:>7.2f}   {w['above']} / {w['below']}")
        L.append(f"   >> = highest scattering  (flagged on {res['flag_on']})")
        L.append("")
        L.append("   n,k datasets used -- check these are the materials you meant:")
        for i in res["interfaces"]:
            sc = i["scatter"]
            if not sc or "error" in sc:
                continue
            L.append(f"     {i['name']}")
            L.append(f"       above: {', '.join(sc['datasets_above'])}")
            L.append(f"       below: {', '.join(sc['datasets_below'])}")
        roughest = [i['name'] for i in res['interfaces'] if i['is_roughest']]
        if roughest and not any(i['is_highest_scattering'] for i in res['interfaces'] if i['is_roughest']):
            L.append(f"   note: the ROUGHEST interface is {roughest[0]}, which is NOT the "
                     f"highest scatterer -- index contrast overrides sigma here.")
        L.append("")
    else:
        L.append("No n,k database supplied -- falling back to flagging the roughest interface:")
        for i in res["interfaces"]:
            if i["is_roughest"]:
                L.append(f"   >> {i['name']}  (sigma {i['sigma_nm']:.1f} nm)")
        L.append("")
    L.append("LAYERS")
    L.append(f"{'':2} {'name':<22}{'thickness':>12}{'rms':>9}{'CV':>8}{'iface corr':>12}")
    for l in res["layers"]:
        flag = ">>" if l["is_most_variable"] else "  "
        L.append(f"{flag} {l['name']:<22}{l['thickness_mean_nm']:>10.1f}nm"
                 f"{l['thickness_rms_nm']:>7.1f}nm{l['thickness_cv_pct']:>7.1f}%"
                 f"{l['interface_correlation']:>12.3f}")
    L.append("   >> = largest absolute thickness fluctuation")
    rel = [l for l in res["layers"] if l.get("is_most_variable_relative")]
    if rel and not rel[0]["is_most_variable"]:
        L.append(f"   (largest RELATIVE fluctuation is {rel[0]['name']}, CV {rel[0]['thickness_cv_pct']:.1f}%)")
    L.append("")
    L.append("Notes: sigma is after linear detrend.  'conv' = NO means more than 35% of the")
    L.append("variance sits at lateral wavelengths longer than half the field of view, so")
    L.append("sigma is a LOWER BOUND -- widen the field or use AFM.  'contrast' below ~0.15")
    L.append("means the interface is only weakly visible and its trace is unreliable.")
    L.append("A negative interface correlation inflates the thickness rms above the")
    L.append("quadrature sum of the two interface sigmas.")
    L.append("")
    L.append("S is the fraction of light arriving at the interface that leaves the specular")
    L.append("beam, in the Kirchhoff scalar limit.  'prop' is the fraction of the roughness")
    L.append("spectrum coarse enough to diffract into a propagating order; when it is well")
    L.append("below 1 the Kirchhoff result overstates real scattering and S_gated is the")
    L.append("safer figure.  The min-max column is the spread over every n,k dataset pair:")
    L.append("if it straddles another interface's median, the ranking is not decided by the")
    L.append("data.  'cover' is the smallest fraction of the evaluation band any surviving")
    L.append("dataset pair spans; below 1 those pairs were scored on a narrower, bluer band")
    L.append("where sigma/lambda is larger, which inflates their S -- raise min_overlap_frac")
    L.append("if it matters.  S is NOT a correction to subtract from an integrating-sphere")
    L.append("measurement -- that instrument collects the scattered light.")
    return "\n".join(L)


# UTF-8 with a byte-order mark, which is what Excel needs to read the
# subscripts in a material name such as MAPbI3 written with a subscript 3. The
# platform default on Windows, cp1252, cannot write them at all.
CSV_ENCODING = "utf-8-sig"


def write_outputs(res: dict, outdir: str, image_path: str, plot: bool = True):
    import os
    os.makedirs(outdir, exist_ok=True)

    with open(os.path.join(outdir, "profiles.csv"), "w", newline="", encoding=CSV_ENCODING) as fh:
        w = csv.writer(fh)
        w.writerow(["x_nm"] + [f"z_{i['name'].replace('/', '_')}_nm" for i in res["interfaces"]])
        n = res["n_columns"]
        for j in range(n):
            w.writerow([f"{j * res['nm_per_px']:.3f}"] +
                       [f"{i['depth_nm'][j]:.3f}" for i in res["interfaces"]])

    with open(os.path.join(outdir, "summary.csv"), "w", newline="", encoding=CSV_ENCODING) as fh:
        w = csv.writer(fh)
        w.writerow(["kind", "name", "sigma_nm", "sigma_stat_err_pct", "Lc_1e_nm",
                    "Lc_gauss_nm", "Lc_exp_nm", "alpha", "contrast", "sigma_converged",
                    "S_pct", "S_pct_min", "S_pct_max", "S_gated_pct", "prop_frac",
                    "n_nk_pairs", "worst_nk_pair",
                    "thickness_mean_nm", "thickness_rms_nm", "thickness_cv_pct",
                    "interface_correlation",
                    "IS_HIGHEST_SCATTERING", "IS_MOST_VARIABLE_THICKNESS", "is_roughest"])
        for i in res["interfaces"]:
            f = i["fits"]
            sc = i["scatter"] if (i["scatter"] and "error" not in i["scatter"]) else None
            w.writerow(["interface", i["name"], f"{i['sigma_nm']:.2f}",
                        f"{i['sigma_stat_err_pct']:.0f}", f"{i['Lc_nm']:.1f}",
                        f"{f['gauss']['L_nm']:.1f}", f"{f['exp']['L_nm']:.1f}",
                        f"{f['self_affine'].get('alpha', float('nan')):.3f}",
                        f"{i['contrast']:.3f}", i["sigma_converged"],
                        f"{100*sc['S_median']:.3f}" if sc else "",
                        f"{100*sc['S_min']:.3f}" if sc else "",
                        f"{100*sc['S_max_over_pairs']:.3f}" if sc else "",
                        f"{100*sc['S_gated_median']:.3f}" if sc else "",
                        f"{sc['prop_mean']:.3f}" if sc else "",
                        sc["n_pairs"] if sc else "",
                        f"{sc['worst_pair']['above']} | {sc['worst_pair']['below']}" if sc else "",
                        "", "", "", "",
                        i["is_highest_scattering"], "", i["is_roughest"]])
        for l in res["layers"]:
            w.writerow(["layer", l["name"]] + [""] * 15 +
                       [f"{l['thickness_mean_nm']:.2f}", f"{l['thickness_rms_nm']:.2f}",
                        f"{l['thickness_cv_pct']:.2f}", f"{l['interface_correlation']:.3f}",
                        "", l["is_most_variable"], ""])

    # every n,k dataset pair, so the ranking can be audited
    any_sc = [i for i in res["interfaces"] if i["scatter"] and "error" not in i["scatter"]]
    if any_sc:
        with open(os.path.join(outdir, "scattering_by_nk_pair.csv"), "w", newline="", encoding=CSV_ENCODING) as fh:
            w = csv.writer(fh)
            w.writerow(["interface", "nk_above", "nk_below", "S_pct", "S_gated_pct",
                        "S_max_pct", "S_max_lambda_nm", "prop_frac", "mean_delta_n",
                        "band_coverage"])
            for i in any_sc:
                for r in i["scatter"]["pairs"]:
                    w.writerow([i["name"], r["above"], r["below"], f"{100*r['S']:.4f}",
                                f"{100*r['S_gated']:.4f}", f"{100*r['S_max']:.4f}",
                                f"{r['S_max_lam']:.0f}", f"{r['prop']:.3f}",
                                f"{r['mean_dn']:.4f}", f"{r['coverage']:.3f}"])

    with open(os.path.join(outdir, "report.txt"), "w", encoding="utf-8") as fh:
        fh.write(report(res) + "\n")

    if plot:
        # A Figure of its own rather than pyplot with matplotlib.use("Agg"): the
        # same picture, but inside OptiQE switching the pyplot backend would
        # pull it out from under the program's own plots.
        try:
            from matplotlib.figure import Figure
        except ImportError:
            return
        img = (load_gray(image_path) if isinstance(image_path, str)
               else np.asarray(image_path, dtype=float))
        nm = res["nm_per_px"]
        fig = Figure(figsize=(11, 10), dpi=120)
        axs = fig.subplots(3, 1, gridspec_kw={"height_ratios": [1.3, 1, 1], "hspace": 0.33})
        axs[0].imshow(img, cmap="gray", extent=[0, img.shape[1] * nm, img.shape[0] * nm, 0])
        for i in res["interfaces"]:
            lab = i["name"] + ("  [HIGHEST SCATTERING]" if i["is_highest_scattering"]
                               else ("  [ROUGHEST]" if i["is_roughest"] and
                                     not any(j["is_highest_scattering"] for j in res["interfaces"])
                                     else ""))
            axs[0].plot(np.arange(len(i["depth_nm"])) * nm, i["depth_nm"], lw=1.2, label=lab)
        lo = min(i["depth_nm"].min() for i in res["interfaces"]) - 120
        hi = max(i["depth_nm"].max() for i in res["interfaces"]) + 120
        axs[0].set_ylim(hi, lo)
        axs[0].set_xlabel("x (nm)"); axs[0].set_ylabel("depth (nm)")
        axs[0].legend(fontsize=8, loc="lower left", framealpha=0.85)
        axs[0].set_title("traced interfaces -- CHECK THIS BEFORE TRUSTING THE NUMBERS", fontsize=10)
        for i in res["interfaces"]:
            axs[1].plot(i["acf_lag_nm"], i["acf"], lw=1.3,
                        label=f"{i['name']}  Lc={i['Lc_nm']:.0f} nm")
        axs[1].axhline(1 / np.e, color="k", ls=":", lw=0.8)
        axs[1].set_xlim(0, 4 * max(i["Lc_nm"] for i in res["interfaces"]))
        axs[1].set_ylim(-0.4, 1.05)
        axs[1].set_xlabel("lag r (nm)"); axs[1].set_ylabel("C(r)")
        axs[1].legend(fontsize=8); axs[1].grid(alpha=0.3)
        for l in res["layers"]:
            lab = l["name"] + ("  [MOST VARIABLE]" if l["is_most_variable"] else "")
            axs[2].plot(np.arange(len(l["thickness_nm"])) * nm, l["thickness_nm"], lw=1.0,
                        label=f"{lab}: {l['thickness_mean_nm']:.0f} +- {l['thickness_rms_nm']:.0f} nm")
        axs[2].set_xlabel("x (nm)"); axs[2].set_ylabel("local thickness (nm)")
        axs[2].legend(fontsize=8); axs[2].grid(alpha=0.3)
        fig.savefig(os.path.join(outdir, "overview.png"), bbox_inches="tight")


def database_from_library(library, names) -> dict:
    """
    The n,k database `interface_scattering` reads, built from an OptiQE
    MaterialDatabase instead of a workbook file: each named material over its
    own stored range only, on the workbook grid, never extrapolated.
    """
    db = {}
    for name in names:
        lo, hi = library.coverage_nm(name)
        lam = np.asarray(library.wavelength, dtype=float)
        lam = lam[(lam >= lo) & (lam <= hi)]
        if lam.size < 5:
            continue
        nk = library.nk(name, lam)
        db[name] = {"lam": lam, "n": np.real(nk), "k": np.imag(nk)}
    return db


def suggest_polarity(img: np.ndarray, band, grad_sigma: float = 1.0) -> str:
    """
    The contrast polarity of the strongest edge in a band: "dark_to_bright" if
    the image gets brighter downward across it, "bright_to_dark" if darker.
    Read from the band's mean vertical profile, so it is a suggestion for the
    user to confirm on the overlay, not a measurement.
    """
    r0, r1 = int(min(band)), int(max(band))
    profile = gaussian_filter(np.asarray(img, dtype=float), grad_sigma)[r0:r1].mean(axis=1)
    if profile.size < 3:
        return "dark_to_bright"
    d = np.gradient(profile)
    return "dark_to_bright" if d[int(np.argmax(np.abs(d)))] > 0 else "bright_to_dark"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image", help="cross-sectional SEM image (png/tif/jpg)")
    ap.add_argument("--config", help="JSON config; defaults to the built-in Fu 2015 setup")
    ap.add_argument("--outdir", default="roughness_out")
    ap.add_argument("--nk-db", help="n,k workbook (.xlsx) or .csv; enables the scattering flag")
    ap.add_argument("--nk-sheet", default="nk")
    ap.add_argument("--flag-on", choices=["S", "S_gated"], default=None,
                    help="rank interfaces by raw or propagation-gated specular loss")
    ap.add_argument("--list-materials", metavar="QUERY",
                    help="print database entries matching QUERY and exit")
    ap.add_argument("--no-plot", action="store_true")
    a = ap.parse_args(argv)

    cfg = DEFAULT_CONFIG if not a.config else json.load(open(a.config))
    if a.flag_on:
        cfg.setdefault("optics", {})["flag_on"] = a.flag_on

    db = None
    if a.nk_db:
        db = load_nk_database(a.nk_db, a.nk_sheet)
        if a.list_materials is not None:
            for name in find_materials(db, a.list_materials):
                d = db[name]
                print(f"{name}   {len(d['lam'])} pts   {d['lam'].min():.0f}-{d['lam'].max():.0f} nm")
            return 0
        print(f"n,k database: {len(db)} datasets from {a.nk_db}")
    elif a.list_materials is not None:
        ap.error("--list-materials needs --nk-db")

    res = analyse(a.image, cfg, db=db)
    print(report(res))
    write_outputs(res, a.outdir, a.image, plot=not a.no_plot)
    extra = ", scattering_by_nk_pair.csv" if db else ""
    print(f"\nwritten to {a.outdir}/ : profiles.csv, summary.csv{extra}, report.txt"
          + ("" if a.no_plot else ", overview.png"))
    return 0


if __name__ == "__main__":
    sys.exit(main())

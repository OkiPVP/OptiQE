"""
Fill the runs of k = 0 that sit between absorbing points.

    python tools/fill_zero_bands.py --dry-run [--plot out.png]
    python tools/fill_zero_bands.py

A k of exactly zero with absorption on both sides is not a measurement of
transparency. It is where a source stopped resolving k: a traced curve lying
within a pixel of its axis, a tabulation rounded to its last digit, or a
fit's sub-gap noise crossing zero and clipped. On OptiQE's logarithmic k axis
each one is a cliff into nothing and back, and in a solve it is a layer that
absorbs nothing over a stretch where the source only says "less than this".
5.4.6 graded them (nk_quality.unresolved_k); this repairs them, per dataset,
by the method that fits how the zero arose:

- **bridge**, a trace or a rounded table whose k fell under its resolution
  `res`. The unresolved stretch runs from the last point at or above `res`
  before the zeros to the first one after. Each flank is continued into it at
  the logarithmic slope of its last `fit_nm` of resolved points, the two
  continuations are summed with amplitudes that meet both anchors exactly,
  and the result is held under `res`, since the source says k is below it,
  and over the library's 0.1 per cm floor, since the stretch lies between
  absorbing points. Every value written is inside what the source allows.
- **smooth**, a trace whose near-zero stretch is pixel noise rather than a
  line: zeros alternating with values two or three pixels up. ln k is fitted
  as a quartic in wavelength over the whole column, in k and with a robust
  loss, the zeros entering at half a pixel, and replaces the stretch from `lo`
  to `hi`, blended into the trace over `blend_nm`. Refused unless every
  replaced point was within `max_px` pixels of the curve.
- **urbach**, a tabulated fit whose sub-gap values are its noise. The source
  is kept down to the last point at or above `res` on the absorption edge;
  from there the edge is continued at the Urbach slope fitted to it between
  k = `res` and `fit_hi` (ln alpha linear in photon energy) until alpha
  reaches the floor, and is zero beyond, as below the floor everywhere else.
- **interp**, a hole of one to three points inside resolved data: ln k is
  interpolated linearly between its neighbours.

The workbook is backed up first, and each column's note records what was
done and the largest change. Trace files in data/digitised/ are updated with
the workbook where the entry names one, so a re-trace does not bring the
zeros back. Afterwards run tools/refresh_kk_column.py.
"""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
from pathlib import Path

import numpy as np
import openpyxl

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from scipy.optimize import least_squares  # noqa: E402

from tmm.materials import MODELLED_SHEET, MaterialDatabase  # noqa: E402

BOOK = ROOT / "data" / "nk_optical_constants.xlsx"
TRACES = ROOT / "data" / "digitised"
FLOOR_CM1 = 0.1            # tmm.bandgap.ABSORPTION_FLOOR_CM1
HC_EV_NM = 1239.841984
MARK = "Zero band filled in 5.4.7"

GHIMIRE = dict(method="urbach", res=0.01, fit_hi=0.03,
               why="the ellipsometric inversion's sub-gap k is its noise: it "
                   "crosses zero, was clipped, and returns in humps of up to "
                   "about 0.006, which no film of this composition absorbs")

#: material -> how its zeros arose and how they are filled
ENTRIES = {
    # --- traces whose k fell under a pixel -----------------------------------
    "ITO (Liu 2021)": dict(
        method="bridge", res=1.0 / 99.25, fit_nm=20.0, trace="liu2021_ITO.csv",
        why="k ran under one pixel of the figure (0.010) and was stored as zero"),
    "ITO top (Manzoor 2018)": dict(
        method="bridge", res=0.016, fit_nm=60.0, fit_nm_r=300.0, trace="ito_manzoor_ITO_top.csv",
        why="k ran inside the figure's four-pixel axis line (under 0.016), "
            "where the trace cannot tell the curve from the axis"),
    "ITO rear (Manzoor 2018)": dict(
        method="bridge", res=0.016, fit_nm=60.0, trace="ito_manzoor_ITO_rear.csv",
        why="k ran inside the figure's four-pixel axis line (under 0.016), "
            "where the trace cannot tell the curve from the axis"),
    "PBQx-TF:ASe-5 [1.40] (Xiao 2023)": dict(
        method="bridge", res=0.25 / 52.33, fit_nm=12.0, trace="xiao2023_PBQx-TF-ASe-5.csv",
        why="k ran under one pixel of the figure (0.0048) and was stored as zero"),
    "MoO₃ (Zhang 2024)": dict(
        method="smooth", px=0.1 / 59.1, lo=410.0, hi=899.0, blend_nm=0.0, max_px=6.0,
        trace="zhang2024_MoO3.csv",
        why="the figure draws k as one smooth line a few pixels (0.0017 each) "
            "above its axis, carrying triangle markers; the trace alternates "
            "between zero and the markers from 410 to 600 nm and dips by up "
            "to five pixels at each bridged marker beyond"),
    # --- a table rounded to its last digit ---------------------------------------
    "MoOₓ ALD (Macco 2015)": dict(
        method="bridge", res=5e-7, fit_nm=4.0,
        why="the tabulation carries six decimals, and between its model's "
            "band edge and its sub-gap band k rounds to zero"),
    # --- tabulated sub-gap noise ---------------------------------------------------
    "MAPbI₃ [1.61] (Ghimire 2017)": GHIMIRE,
    "FASnI₃ [1.43] (Ghimire 2017)": GHIMIRE,
    "MA₀.₂FA₀.₈Sn₀.₈Pb₀.₂I₃ [1.40] (Ghimire 2017)": GHIMIRE,
    "MA₀.₃₅FA₀.₆₅Sn₀.₆₅Pb₀.₃₅I₃ [1.32] (Ghimire 2017)": GHIMIRE,
    "MA₀.₄FA₀.₆Sn₀.₆Pb₀.₄I₃ [1.28] (Ghimire 2017)": GHIMIRE,
    "MA₀.₆FA₀.₄Sn₀.₄Pb₀.₆I₃ [1.33] (Ghimire 2017)": GHIMIRE,
    "MAPbBr₃ crystal [2.31] (Ishteev 2022)": dict(
        method="urbach", res=0.01, fit_hi=0.1,
        why="the sub-gap k of this single crystal is the ellipsometric model's, "
            "not the crystal's: it is zero or noise to 700 nm and then a "
            "plateau of 0.01 to 0.04 to 2500 nm, an absorption of thousands "
            "per cm that a millimetre crystal transparent in the near infrared "
            "cannot have"),
    # --- a trace whose tail is its noise floor (2026-10-13) ---------------------
    "MAPbI₃₋ₓClₓ [1.60] (Chen 2015)": dict(
        method="urbach", res=0.01, fit_hi=0.1,
        why="the traced k reaches the figure's noise floor (about 0.01) near 800 nm, where its negative values "
            "were clipped to zero and past 820 nm it was cut off, because the trace there reads something other "
            "than the curve; the edge is continued at its own Urbach slope to the floor instead"),
    # --- traces whose k lies on the zero row for stretches (2026-10-13) --------------------------------------
    # "ITO (Raja 2022)" removed 2026-11-23: its zero band was a tracing error (the line is gray, the trace followed the
    # black frame and ticks). k retraced by tools/retrace_raja2022_ito_k_2026_11_23.py; nothing here to fill.
    # "(PEA)₂PbI₄ film extraordinary [2.56] (Steger 2022)" removed 2026-11-26: the column was retraced (now [2.37]) and
    # its k across the exciton is taken on the crystal-e trace; no zero band left to fill.
    "CH₃NH₃I (Ghimire 2015)": dict(
        method="bridge", res=0.012, fit_nm=15.0,
        why="eps2 of this salt is within a pixel of zero (0.051 in eps2, a k of 0.012) over most of the range, and the trace "
            "alternates between zero and the pixel floor"),
    # --- holes of a few points ---------------------------------------------------------
    "TiO₂ (Woollam VASE)": dict(method="interp", why="two single-point zeros"),
    "PEDOT:PSS (Hasan 2019)": dict(
        method="bridge", res=0.000781, fit_nm=5.0,
        why="the figure draws this k no lower than 0.0008, and the dip to zero "
            "at 456 to 459 nm is where the grey line meets the Cu₂O curve"),
    "FA₀.₈₅Cs₀.₁₅PbBrI₂ [1.69] (Ndione 2016)": dict(method="interp", why="a single-point zero"),
    "PBDB-TF/IT-2F ordinary [1.58] (Li 2023)": dict(method="interp", why="a two-point zero"),
}


def floor_k(lam_nm):
    return FLOOR_CM1 * np.asarray(lam_nm, float) * 1e-7 / (4 * np.pi) * 1.0001


def zero_runs(k):
    """(start, stop) of interior runs of k <= 0, stop exclusive."""
    z = np.asarray(k) <= 0
    e = np.diff(np.concatenate(([0], z.view(np.int8), [0])))
    s, t = np.where(e == 1)[0], np.where(e == -1)[0]
    return [(a, b) for a, b in zip(s, t) if a > 0 and b < len(k)]


def _flank_slope(lam, k, idx, direction, res, fit_nm):
    """d ln k / d lambda over the resolved flank beyond `idx`."""
    lam0 = lam[idx]
    if direction < 0:
        sel = (lam <= lam0) & (lam >= lam0 - fit_nm)
    else:
        sel = (lam >= lam0) & (lam <= lam0 + fit_nm)
    sel &= k >= res
    if sel.sum() < 2:
        return None
    return float(np.polyfit(lam[sel], np.log(k[sel]), 1)[0])


def bridge(lam, k, res, fit_nm, fit_nm_r=None, **_):
    out, log = k.copy(), []
    stretches = []
    for a, b in zero_runs(k):
        i = a - 1
        while i > 0 and k[i] < res:
            i -= 1
        j = b
        while j < len(k) - 1 and k[j] < res:
            j += 1
        if stretches and i <= stretches[-1][1]:
            stretches[-1] = (stretches[-1][0], j)
        else:
            stretches.append((i, j))
    for i, j in stretches:
        sL = _flank_slope(lam, k, i, -1, res, fit_nm)
        sR = _flank_slope(lam, k, j, +1, res, fit_nm_r or fit_nm)
        # a flank must fall toward the stretch; if it does not, it is given the
        # other flank's fall, or one e-fold per fit_nm if neither falls
        fallback = []
        if sL is None or sL >= 0:
            sL = -sR if (sR is not None and sR > 0) else -1.0 / fit_nm
            fallback.append("left")
        if sR is None or sR <= 0:
            sR = -sL if sL < 0 else 1.0 / fit_nm
            fallback.append("right")
        lL, lR, kL, kR = lam[i], lam[j], k[i], k[j]
        m = np.array([[1.0, np.exp(sR * (lL - lR))],
                      [np.exp(sL * (lR - lL)), 1.0]])
        cL, cR = np.linalg.solve(m, [kL, kR])
        cL, cR = max(cL, 0.0), max(cR, 0.0)
        x = lam[i + 1:j]
        val = cL * np.exp(sL * (x - lL)) + cR * np.exp(sR * (x - lR))
        val = np.maximum(np.minimum(val, res), floor_k(x))
        out[i + 1:j] = val
        log.append(dict(lo=float(x[0]), hi=float(x[-1]), n=int(x.size),
                        min=float(val.min()), at=float(x[np.argmin(val)]),
                        eL=-1.0 / sL, eR=1.0 / sR, fallback=fallback))
    return out, log


def smooth(lam, k, px, lo, hi, blend_nm, max_px, **_):
    # ln k as a quartic in wavelength, fitted in k with a robust loss so the
    # dips at bridged markers pull on it no harder than a pixel's worth
    y = np.where(k > 0, k, 0.5 * px)
    mid, half = 0.5 * (lam[0] + lam[-1]), 0.5 * (lam[-1] - lam[0])
    x = (lam - mid) / half

    def model(p):
        return np.exp(np.polyval(p, x))

    fit = least_squares(lambda p: (model(p) - y) / px, np.polyfit(x, np.log(y), 4),
                        loss="soft_l1", f_scale=1.0)
    curve = np.maximum(model(fit.x), floor_k(lam))
    out = k.copy()
    inside = (lam >= lo) & (lam <= hi)
    out[inside] = curve[inside]
    if blend_nm > 0:
        ramp = (lam > hi) & (lam <= hi + blend_nm)
        w = (lam[ramp] - hi) / blend_nm
        out[ramp] = (1 - w) * curve[ramp] + w * k[ramp]
    dev = float(np.max(np.abs(curve[inside] - k[inside]))) / px
    rms = float(np.sqrt(np.mean((curve - y) ** 2))) / px
    if dev > max_px:
        raise ValueError(f"smooth curve {dev:.1f} px from a replaced point")
    return out, [dict(lo=lo, hi=hi, dev_px=dev, rms_px=rms,
                      params=[float(v) for v in fit.x],
                      min=float(curve[inside].min()),
                      at=float(lam[inside][np.argmin(curve[inside])]))]


def urbach(lam, k, res, fit_hi, **_):
    runs = zero_runs(k)
    if not runs:
        return k.copy(), []
    peak = int(np.argmax(k[:runs[0][0]]))
    a = runs[0][0]
    last = a - 1
    while last > peak and k[last] < res:
        last -= 1
    first = last
    while first - 1 > peak and k[first - 1] <= fit_hi:
        first -= 1
    E = HC_EV_NM / lam
    alpha = 4 * np.pi * k / (lam * 1e-7)
    sel = slice(first, last + 1)
    slope = float(np.polyfit(E[sel], np.log(alpha[sel]), 1)[0])
    if slope <= 0:
        raise ValueError("edge does not fall")
    eu = 1.0 / slope
    out = k.copy()
    tail = np.arange(last + 1, len(k))
    a_new = alpha[last] * np.exp((E[tail] - E[last]) / eu)
    k_new = a_new * lam[tail] * 1e-7 / (4 * np.pi)
    below = np.flatnonzero(a_new < FLOOR_CM1)
    if below.size:
        k_new[below[0]:] = 0.0
    out[tail] = k_new
    reach = float(lam[tail][below[0]]) if below.size else float(lam[-1])
    removed = k[tail]
    return out, [dict(kept_to=float(lam[last]), fit=(float(lam[first]), float(lam[last])),
                      eu_meV=eu * 1000, reach=reach,
                      removed_max=float(removed.max()),
                      removed_alpha=float((4 * np.pi * removed / (lam[tail] * 1e-7)).max()))]


def interp(lam, k, **_):
    out, log = k.copy(), []
    for a, b in zero_runs(k):
        i, j = a - 1, b
        x = lam[a:b]
        out[a:b] = np.exp(np.interp(x, [lam[i], lam[j]], np.log([k[i], k[j]])))
        log.append(dict(lo=float(x[0]), hi=float(x[-1]), n=int(x.size)))
    return out, log


METHODS = {"bridge": bridge, "smooth": smooth, "urbach": urbach, "interp": interp}

#: Tails continued in 5.4.6 by tools/smooth_traced_tail.py, registered here so
#: the sub-gap grade stops reading them as measured: from the first point under
#: one pixel past the stairs to the end of the column.
EARLIER = {
    "PDINN (Ju 2024)": (684.0, 3.0 / 506.7),
    "PTB7-Th:IEICO-4F [1.26] (Ju 2024)": (999.0, 3.0 / 506.7),
}


def spans_for(e, log, lam):
    """The (from, to) stretches this entry wrote, for the Modelled k sheet."""
    m = e["method"]
    if m == "bridge":
        return [(b["lo"], b["hi"]) for b in log]
    if m == "smooth":
        return [(log[0]["lo"], log[0]["hi"])]
    if m == "urbach" and log:
        return [(float(lam[lam > log[0]["kept_to"]][0]), float(lam[-1]))]
    return []          # a hole of a few points is filled, not modelled


def write_modelled(wb, rows):
    """Replace these materials' rows of the Modelled k sheet, creating it."""
    if MODELLED_SHEET in wb.sheetnames:
        ws = wb[MODELLED_SHEET]
    else:
        ws = wb.create_sheet(MODELLED_SHEET)
        ws.append(["Material", "From (nm)", "To (nm)", "Method", "Written by"])
        for col, width in zip("ABCDE", (48, 11, 11, 44, 40)):
            ws.column_dimensions[col].width = width
    names = {r[0] for r in rows}
    for row in range(ws.max_row, 1, -1):
        if ws.cell(row, 1).value in names:
            ws.delete_rows(row)
    for r in rows:
        ws.append(list(r))


def note_for(mat, e, log, lam, old, new):
    changed = np.abs(new - old) > 0
    span = (f"{lam[changed][0]:.0f} to {lam[changed][-1]:.0f} nm" if changed.any() else "")
    m = e["method"]
    head = f" {MARK} (tools/fill_zero_bands.py): {e['why']}. "
    if m == "bridge":
        parts = []
        for b in log:
            parts.append(f"{b['lo']:.0f} to {b['hi']:.0f} nm now continues each flank at its own "
                         f"logarithmic slope, held under {e['res']:.2g} and over the 0.1 per cm floor, "
                         f"with its lowest value {b['min']:.2g} at {b['at']:.0f} nm")
        return (head + "; ".join(parts) + ". Any value from zero to the resolution is what the "
                "source allows there; this is the smooth one its own flanks imply, not a measurement.")
    if m == "smooth":
        b = log[0]
        return (head + f"From {b['lo']:.0f} to {b['hi']:.0f} nm k is now a smooth curve fitted to the "
                f"whole trace (ln k quartic in wavelength, robust to the marker dips), lowest "
                f"{b['min']:.2g} at {b['at']:.0f} nm"
                + (f", blended into the trace over the next {e['blend_nm']:.0f} nm"
                   if e["blend_nm"] > 0 else "")
                + f". The trace scattered about it by {b['rms_px']:.1f} pixels rms and at most "
                f"{b['dev_px']:.1f}, at the markers.")
    if m == "urbach":
        b = log[0]
        return (head + f"The source is kept to {b['kept_to']:.0f} nm, the last point of its edge at "
                f"k of {e['res']:.2g} or more. Beyond it the edge is continued at the Urbach slope "
                f"fitted from {b['fit'][0]:.0f} to {b['fit'][1]:.0f} nm ({b['eu_meV']:.1f} meV) until "
                f"alpha reaches the library's 0.1 per cm floor at {b['reach']:.0f} nm, and is zero "
                f"beyond. The sub-gap values it replaces reached k {b['removed_max']:.3f} "
                f"(alpha {b['removed_alpha']:.0f} per cm); the 5.4.6 column keeps them.")
    return (head + f"ln k is interpolated linearly across {span} between its resolved neighbours.")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--plot", type=Path, default=None)
    ap.add_argument("--only", action="append", default=None,
                    help="process only this material (repeatable); a rerun of the whole table re-smooths the filled ones")
    args = ap.parse_args()

    db = MaterialDatabase(str(BOOK))
    results = {}
    for mat, e in ENTRIES.items():
        if args.only and mat not in args.only:
            continue
        lam_all, _n, k_all = [np.asarray(a, float) for a in db.raw_columns(mat)]
        ok = np.isfinite(lam_all) & np.isfinite(k_all)
        lam, k = lam_all[ok], k_all[ok]
        order = np.argsort(lam)
        lam, k = lam[order], k[order]
        new, log = METHODS[e["method"]](lam, k, **e)
        left = zero_runs(new)
        d = np.abs(new - k)
        print(f"{mat}: {e['method']}, {int((d > 0).sum())} points, largest change {d.max():.3g}; "
              f"interior zero runs left {len(left)}")
        for b in log:
            print("   ", {kk: (round(v, 4) if isinstance(v, float) else v) for kk, v in b.items()})
        results[mat] = (lam, k, new, log)

    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        n = len(results)
        cols = 3
        rows = -(-n // cols)
        fig, axes = plt.subplots(rows, cols, figsize=(15, 3.2 * rows))
        for ax, (mat, (lam, k, new, _)) in zip(axes.flat, results.items()):
            ax.semilogy(lam, np.where(k > 0, k, np.nan), ".", ms=2, color="0.6", label="5.4.6")
            ax.semilogy(lam, np.where(new > 0, new, np.nan), "-", lw=1, color="C3", label="5.4.7")
            ax.set_title(mat, fontsize=8)
            ax.tick_params(labelsize=7)
        for ax in list(axes.flat)[n:]:
            ax.axis("off")
        fig.tight_layout()
        fig.savefig(args.plot, dpi=110)
        print(f"plot: {args.plot}")

    if args.dry_run:
        print("dry run, nothing written")
        return 0

    backup = BOOK.with_name("nk_optical_constants.before_zero_bands_2026-09-29.xlsx.bak")
    if not backup.exists():
        shutil.copy2(BOOK, backup)
    results = {m: v for m, v in results.items() if v[3]}      # entries already filled change nothing and are skipped
    wb = openpyxl.load_workbook(BOOK)
    nk, src = wb["nk"], wb["Sources"]
    head = [c.value for c in nk[1]]
    mc = [c.value for c in src[1]].index("Material") + 1
    nc = [c.value for c in src[1]].index("Note") + 1
    for mat, (lam, old, new, log) in results.items():
        e = ENTRIES[mat]
        lookup = {round(float(a), 6): float(v) for a, v in zip(lam, new)}
        kc = head.index(f"{mat}_k") + 1
        changed = 0
        for row in range(2, nk.max_row + 1):
            wl = nk.cell(row, 1).value
            cur = nk.cell(row, kc).value
            if wl is None or cur in (None, ""):
                continue
            v = lookup.get(round(float(wl), 6))
            if v is None or abs(v - float(cur)) == 0:
                continue
            nk.cell(row, kc).value = v
            changed += 1
        note = note_for(mat, e, log, lam, old, new)
        for row in range(2, src.max_row + 1):
            if src.cell(row, mc).value == mat:
                t = src.cell(row, nc).value or ""
                if MARK not in t:
                    src.cell(row, nc).value = t.rstrip() + note
        msg = f"{mat}: {changed} workbook cells written"
        if e.get("trace") and np.any(np.abs(new - old) > 0):
            path = TRACES / e["trace"]
            rows = list(csv.reader(open(path, encoding="utf-8")))
            moved = np.abs(new - old) > 0
            lo, hi = lam[moved][0], lam[moved][-1]
            touched = 0
            for r in rows[1:]:
                wl = float(r[0])
                if lo <= wl <= hi:
                    r[2] = f"{float(np.interp(wl, lam, new)):.6g}"
                    touched += 1
            with open(path, "w", encoding="utf-8", newline="") as f:
                csv.writer(f).writerows(rows)
            msg += f", {touched} trace points updated"
        print(msg)

    tool = "tools/fill_zero_bands.py (5.4.7)"
    described = {"bridge": "zero band bridged under the resolution",
                 "smooth": "noisy trace replaced by a smooth fit",
                 "urbach": "tail continued at the edge's Urbach slope"}
    modelled = []
    for mat, (lam, old, new, log) in results.items():
        e = ENTRIES[mat]
        for lo, hi in spans_for(e, log, lam):
            modelled.append((mat, lo, hi, described[e["method"]], tool))
    for mat, (start, px) in EARLIER.items():
        lam, _n, k = [np.asarray(a, float) for a in db.raw_columns(mat)]
        ok = np.isfinite(lam) & np.isfinite(k)
        lam, k = lam[ok], k[ok]
        under = np.flatnonzero((lam >= start) & (k < px))
        if under.size:
            modelled.append((mat, float(lam[under[0]]), float(lam[-1]),
                             "tail continued under one pixel to the floor",
                             "tools/smooth_traced_tail.py (5.4.6)"))
    write_modelled(wb, modelled)
    print(f"{MODELLED_SHEET}: {len(modelled)} stretches registered")
    wb.save(BOOK)
    print("now run tools/refresh_kk_column.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Reads Fig. 8 of Holman et al., J. Appl. Phys. 113, 013107 (2013), DOI 10.1063/1.4772975, from the vector paths of the PDF
(2026-11-23). Replaces the pixel trace data/Holman2013_Fig8_ITO_nk.csv, whose k was stepped (one pixel = 0.001 to 0.002).

The figure is vector graphics: each curve is one filled outline (a stroke converted to a shape) of its own color, so curves
that overlap on the page are separate objects. Calibration uses the tick marks of the same page (0.635 pt wide marks):
  x: major ticks 300, 600, 900, 1200, 1500 nm; n (left): 0 to 2.5 every 0.5; k (right): 0 to 0.6 every 0.1.
Centerline: midpoint of the vertical chord through the outline at each x (exact for a stroked band at any slope).
k is drawn dashed (dashes about 1.07 pt long, 0.5 pt apart): one point per dash, its center; PCHIP between dashes.
The 6.1e20 k path continues above the frame top (clipped on the page); it is cut at the frame (k = 0.64).

    python tools/vector_holman2013.py <pdf>          (from tmm-tool)
Writes data/digitised/holman2013_fig8_vector.csv (1 nm grid, plateaus of the 0.1055 pt quantum of the PDF removed; raw
values in holman2013_fig8_vector_raw.csv) and prints the tick-fit residuals.
"""
import ctypes
import sys
from pathlib import Path

import numpy as np
import pypdfium2 as pdfium
import pypdfium2.raw as R
from scipy.interpolate import PchipInterpolator

PDF = Path(sys.argv[1])
PAGE = 5
OUT = Path(__file__).resolve().parent.parent / "data" / "digitised" / "holman2013_fig8_vector.csv"
COLORS = {(0, 0, 0): "1.7e19", (21, 21, 255): "4.9e19", (0, 128, 0): "1.0e20", (255, 128, 0): "2.4e20",
          (255, 191, 191): "6.1e20"}
BOX = (365.0, 512.0, 108.0, 256.0)  # Fig. 8 region in page points (x0, x1, y0, y1), y up
FRAME_TOP = 249.58
DASH_TRIM = 0.55  # pt, about one line width


def objects(page):
    out = []

    def walk(obj, M):
        m = R.FS_MATRIX()
        R.FPDFPageObj_GetMatrix(obj, ctypes.byref(m))
        A, B, C, D, E, F = M
        N = (m.a * A + m.b * C, m.a * B + m.b * D, m.c * A + m.d * C, m.c * B + m.d * D,
             m.e * A + m.f * C + E, m.e * B + m.f * D + F)
        t = R.FPDFPageObj_GetType(obj)
        if t == R.FPDF_PAGEOBJ_FORM:
            for i in range(R.FPDFFormObj_CountObjects(obj)):
                walk(R.FPDFFormObj_GetObject(obj, i), N)
            return
        if t != R.FPDF_PAGEOBJ_PATH:
            return
        c = [ctypes.c_uint() for _ in range(4)]
        R.FPDFPageObj_GetFillColor(obj, *(ctypes.byref(v) for v in c))
        subs, cur = [], []
        for i in range(R.FPDFPath_CountSegments(obj)):
            s = R.FPDFPath_GetPathSegment(obj, i)
            x, y = ctypes.c_float(), ctypes.c_float()
            R.FPDFPathSegment_GetPoint(s, ctypes.byref(x), ctypes.byref(y))
            if R.FPDFPathSegment_GetType(s) == R.FPDF_SEGMENT_MOVETO and cur:
                subs.append(np.array(cur))
                cur = []
            X, Y = x.value, y.value
            cur.append((X * N[0] + Y * N[2] + N[4], X * N[1] + Y * N[3] + N[5]))
        if cur:
            subs.append(np.array(cur))
        if not subs:
            return
        allp = np.vstack(subs)
        if (BOX[0] <= allp[:, 0].min() and allp[:, 0].max() <= BOX[1]
                and BOX[2] <= allp[:, 1].min() and allp[:, 1].max() <= BOX[3]):
            out.append((tuple(v.value for v in c[:3]), subs))

    for i in range(R.FPDFPage_CountObjects(page)):
        walk(R.FPDFPage_GetObject(page, i), (1, 0, 0, 1, 0, 0))
    return out


def fit(px, val, name):
    px = np.asarray(px, float)
    val = np.asarray(val, float)
    p = np.polyfit(px, val, 1)
    r = np.polyval(p, px) - val
    print(f"{name}: {1 / p[0]:.4f} pt per unit, max residual {np.abs(r).max():.2e} units = {np.abs(r).max() * abs(1 / p[0]):.3f} pt")
    return p


def chord_centerline(poly, step=0.02):
    """Boundary densely sampled; per 0.05 pt x bin, (min y + max y) / 2 and the chord height."""
    P = np.vstack([poly, poly[:1]])
    seg = np.diff(P, axis=0)
    L = np.hypot(seg[:, 0], seg[:, 1])
    pts = [P[i] + np.outer(np.linspace(0, 1, max(2, int(L[i] / step) + 1)), seg[i]) for i in range(len(seg)) if L[i] > 0]
    B = np.vstack(pts)
    edges = np.arange(B[:, 0].min(), B[:, 0].max() + 0.05, 0.05)
    idx = np.digitize(B[:, 0], edges)
    xs, ys, hs = [], [], []
    for b in np.unique(idx):
        s = B[idx == b]
        xs.append(s[:, 0].mean())
        ys.append((s[:, 1].min() + s[:, 1].max()) / 2)
        hs.append(s[:, 1].max() - s[:, 1].min())
    return np.array(xs), np.array(ys), np.array(hs)


def dash_centerline(poly, step=0.01):
    """One dash (about 1.07 pt long with caps, 0.67 pt wide, 0.5 pt apart): the mean of its densely sampled outline.
    A short symmetric stroked dash has this center on the curve's centerline."""
    P = np.vstack([poly, poly[:1]])
    seg = np.diff(P, axis=0)
    L = np.hypot(seg[:, 0], seg[:, 1])
    B = np.vstack([P[i] + np.outer(np.linspace(0, 1, max(2, int(L[i] / step) + 1))[:-1], seg[i]) for i in range(len(seg)) if L[i] > 0])
    c = B.mean(axis=0)
    return np.array([c[0]]), np.array([c[1]])


def center(s):
    return (s[:, 0].min() + s[:, 0].max()) / 2, (s[:, 1].min() + s[:, 1].max()) / 2


pdf = pdfium.PdfDocument(str(PDF))
obj = objects(pdf[PAGE])
def is_axes(subs):  # frame and tick object: holds a 138 pt frame line, 0.635 pt thick
    return any((np.ptp(q[:, 0]) > 130 and np.ptp(q[:, 1]) < 1) or (np.ptp(q[:, 1]) > 130 and np.ptp(q[:, 0]) < 1) for q in subs)


small = [s for c, subs in obj if is_axes(subs) for s in subs]
# major x ticks: 5.08 pt long vertical marks hanging from the bottom frame (y 111.67 to 116.75)
xt = sorted(center(s)[0] for s in small if np.ptp(s[:, 0]) < 0.7 and 5.0 < np.ptp(s[:, 1]) < 5.2 and s[:, 1].min() < 112)
# major n ticks: 5.08 pt horizontal marks on the left frame; major k ticks: on the right frame
nt = sorted(center(s)[1] for s in small if np.ptp(s[:, 1]) < 0.7 and 5.0 < np.ptp(s[:, 0]) < 5.2 and s[:, 0].min() < 370)
kt = sorted(center(s)[1] for s in small if np.ptp(s[:, 1]) < 0.7 and 5.0 < np.ptp(s[:, 0]) < 5.2 and s[:, 0].min() > 502)
assert len(xt) == 5 and len(nt) == 6 and len(kt) == 7, (xt, nt, kt)
px = fit(xt, [300, 600, 900, 1200, 1500], "x (nm)")
pn = fit(nt, [0, 0.5, 1.0, 1.5, 2.0, 2.5], "n")
pk = fit(kt, [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6], "k")

grid = np.arange(300, 1501)
cols = {}
for c, subs in obj:
    if c not in COLORS or is_axes(subs) or sum(len(s) for s in subs) < 200 or np.ptp(np.vstack(subs)[:, 0]) < 100:
        continue  # legend sample lines are short objects
    lab = COLORS[c]
    if len(subs) == 1:  # solid outline: n
        x, y, h = chord_centerline(subs[0])
        lam, v = np.polyval(px, x), np.polyval(pn, y)
        w = np.median(h[(lam > 600) & (lam < 1400)])
        keep = (lam >= 300) & (lam <= 1500)
        lo, hi = lam[keep].min(), lam[keep].max()
        f = PchipInterpolator(lam[keep], v[keep])
        cols[f"n_{lab}"] = np.where((grid >= np.ceil(lo)) & (grid <= np.floor(hi)), f(np.clip(grid, lo, hi)), np.nan)
        print(f"n {lab}: line width {w:.3f} pt, {lo:.1f}-{hi:.1f} nm")
    else:  # dashes: k
        X, Y = [], []
        for s in subs:
            if len(s) < 4:
                continue
            x, y = dash_centerline(s)
            X.append(x)
            Y.append(y)
        x, y = np.concatenate(X), np.concatenate(Y)
        o = np.argsort(x)
        x, y = x[o], y[o]
        _, iu = np.unique(np.round(x, 3), return_index=True)
        x, y = x[iu], y[iu]
        top = y <= FRAME_TOP
        lam, v = np.polyval(px, x[top]), np.polyval(pk, y[top])
        lo, hi = max(300.0, lam.min()), min(1500.0, lam.max())
        f = PchipInterpolator(lam, v)
        cols[f"k_{lab}"] = np.where((grid >= np.ceil(lo)) & (grid <= np.floor(hi)), f(np.clip(grid, lo, hi)), np.nan)
        print(f"k {lab}: {len(subs)} dashes, {lo:.1f}-{hi:.1f} nm, largest gap {np.diff(lam).max():.1f} nm, "
              f"min k {v[lam > 450].min():.5f}")

# The PDF stores the curves on a 0.211 pt grid (dash centers of the 1.7e19 k in y: 120.247, 120.457, 120.670, 120.881;
# dashes that straddle a step give the half values), so the published figure itself is stepped: 0.00104 in k and 0.0040
# in n, with plateaus up to 200 nm long at the lowest k. destair() of digitise_yan2020.py follows steps that long. Here:
# runs of equal value (within 0.1 step) longer than 2 nm become one point at their middle; the short transition between
# two plateaus one or two steps apart is dropped; PCHIP through what is left. k below half a step (1.7e19 on the zero line
# near 500 nm) is unresolved and bridged in ln k between resolved neighbors, not set to zero.
STEP = {"n": 0.211 / 52.1332, "k": 0.211 / 202.4566}


def dequantize(x, y, q):
    segs, i = [], 0  # (is_plateau, i0, i1)
    while i < len(y):
        j = i
        while j + 1 < len(y) and abs(y[j + 1] - y[i]) < 0.1 * q:
            j += 1
        segs.append((x[j] - x[i] > 2, i, j))
        i = j + 1
    keep = []
    for n_, (plat, i0, i1) in enumerate(segs):
        if plat:
            keep.append(((x[i0] + x[i1]) / 2, y[i0]))
            continue
        prev = next((sg for sg in reversed(segs[:n_]) if sg[0]), None)
        nxt = next((sg for sg in segs[n_ + 1:] if sg[0]), None)
        between = (prev is not None and nxt is not None and x[nxt[1]] - x[prev[2]] <= 20
                   and abs(y[nxt[1]] - y[prev[1]]) <= 2.5 * q)
        if not between:
            keep += [(x[t], y[t]) for t in range(i0, i1 + 1)]
    keep.sort()
    kx = np.array([a for a, _ in keep]); ky = np.array([b for _, b in keep])
    kx[0], kx[-1] = x[0], x[-1]
    return PchipInterpolator(kx, ky)(x)


def bridge_unresolved(x, k, floor):
    bad = k < floor
    if bad.any():
        k = k.copy()
        k[bad] = np.exp(np.interp(x[bad], x[~bad], np.log(k[~bad])))
    return k, int(bad.sum())


raw = {key: y.copy() for key, y in cols.items()}
for key, y in cols.items():
    q = STEP[key[0]]
    m = ~np.isnan(y)
    xg = grid[m].astype(float)
    sm = y.copy()
    yy = y[m]
    nb = 0
    if key[0] == "k":
        yy, nb = bridge_unresolved(xg, yy, 0.5 * q)
    sm[m] = dequantize(xg, yy, q)
    cols[key] = sm
    d = np.abs(sm[m] - y[m])
    print(f"dequantize {key}: max change {d.max():.5f} = {d.max() / q:.2f} step, median {np.median(d) / q:.2f}"
          + (f"; {nb} nm below half a step bridged in ln k" if nb else ""))

order = ["1.7e19", "4.9e19", "1.0e20", "2.4e20", "6.1e20"]
hdr = ["wavelength_nm"] + [f"{q}_{d}_cm-3" for d in order for q in ("n", "k")]
for path, src in ((OUT, cols), (OUT.with_name(OUT.stem + "_raw.csv"), raw)):
    M = np.column_stack([grid] + [src[f"{q}_{d}"] for d in order for q in ("n", "k")])
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(",".join(hdr) + "\n")
        for r in M:
            fh.write(",".join(["%d" % r[0]] + ["" if np.isnan(v) else "%.7g" % v for v in r[1:]]) + "\n")
    print("wrote", path)

"""
Negative controls for the Kramers-Kronig grade of the Solar RRL survey: what
the transform detects when a known fault is put into data that are exactly
causal.

    python tools/make_kk_controls.py [--descriptor] [--csv <out.csv>]

The 49 commercial transparent-conductor columns computed from the published
Drude, pole and Tauc-Lorentz parameters of Palm et al. are causal by
construction, so any rise in their residual comes from the fault added. Each
fault is applied at a few sizes, and a fault counts as detected on a column when
the residual rises above the 95th percentile of the 49 unperturbed residuals,
the level exact data reach by themselves. The faults are the ones a tabulation
can carry without looking wrong:

  n offset        n + c, a constant
  n slope         n tilted linearly across the window, as in the NiOx case
  n bump          a Gaussian in photon energy, 0.3 eV wide, at mid-window
  n scale         n multiplied by 1 + s
  k baseline      k + b, the sub-gap floor of the survey
  k shift         k moved rigidly in photon energy against n, as in the
                  FA1-xCsxPbI3 panel that was 0.082 eV off its table

The same faults are applied to the measured datasets of the survey graded
Excellent, to see whether real data behave as the exact ones do.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from tmm import sources as S  # noqa: E402
from tmm.materials import MaterialDatabase  # noqa: E402
import tmm.nk_quality as Q  # noqa: E402
from tmm.nk_quality import kk_consistency, set_crossover_grading  # noqa: E402

sys.path.insert(0, str(ROOT / "tools"))
from survey_scope import BOOK, model_output  # noqa: E402
HC = 1239.841984


def columns(db, names):
    out = {}
    for m in names:
        lam, n, k = [np.asarray(a, float) for a in db.raw_columns(m)]
        ok = np.isfinite(lam) & np.isfinite(n) & np.isfinite(k)
        if ok.sum() > 50:
            out[m] = (lam[ok], n[ok], k[ok])
    return out


def residual(lam, n, k):
    """(rms %, local %) of the transform residual; nan when not graded."""
    q = kk_consistency(lam, n, k)
    if not (q.graded and np.isfinite(q.error_pct)):
        return np.nan, np.nan
    return float(q.error_pct), float(q.local_pct)


def faults(lam, n, k):
    E = HC / lam
    mid = 0.5 * (E.min() + E.max())
    span = (lam - lam.min()) / (lam.max() - lam.min())

    def shifted(d):
        order = np.argsort(E)
        return np.interp(E - d, E[order], k[order])

    yield "n offset", "+0.05", n + 0.05, k
    yield "n offset", "+0.20", n + 0.20, k
    yield "n slope", "0.05 across", n + 0.05 * (span - 0.5), k
    yield "n slope", "0.20 across", n + 0.20 * (span - 0.5), k
    yield "n bump", "0.05", n + 0.05 * np.exp(-0.5 * ((E - mid) / 0.3) ** 2), k
    yield "n bump", "0.20", n + 0.20 * np.exp(-0.5 * ((E - mid) / 0.3) ** 2), k
    yield "n scale", "2%", n * 1.02, k
    yield "n scale", "5%", n * 1.05, k
    yield "k baseline", "0.005", n, k + 0.005
    yield "k baseline", "0.02", n, k + 0.02
    yield "k shift", "0.03 eV", n, np.clip(shifted(0.03), 0, None)
    yield "k shift", "0.08 eV", n, np.clip(shifted(0.08), 0, None)


ROWS = []   # one row per (set, fault, size), written by --csv <path>


def run(label, cols, thresholds):
    base = {m: residual(*c) for m, c in cols.items()}
    base = {m: v for m, v in base.items() if np.isfinite(v[0])}
    b = np.array(list(base.values()))
    print(f"--- {label}: {len(base)} columns, unperturbed median rms {np.median(b[:, 0]):.2f}%, "
          f"local {np.median(b[:, 1]):.2f}%; detected = above the Palm 95th percentile "
          f"(rms {thresholds[0]:.2f}%, local {thresholds[1]:.2f}%)")
    table = {}
    for m in base:
        lam, n, k = cols[m]
        for kind, size, n2, k2 in faults(lam, n, k):
            table.setdefault((kind, size), []).append(residual(lam, n2, k2))
    for (kind, size), vals in table.items():
        r = np.array(vals)
        print(f"   {kind:11s} {size:12s} detected by rms {100*np.nanmean(r[:, 0] > thresholds[0]):5.1f}%, "
              f"by the local verdict {100*np.nanmean(r[:, 1] > thresholds[1]):5.1f}%")
        ROWS.append({"set": label, "columns": len(base), "fault": kind, "size": size,
                     "detected_by_whole_window_pct": round(100 * float(np.nanmean(r[:, 0] > thresholds[0])), 1),
                     "detected_by_local_residual_pct": round(100 * float(np.nanmean(r[:, 1] > thresholds[1])), 1),
                     "limit_whole_window_pct": round(thresholds[0], 2), "limit_local_pct": round(thresholds[1], 2)})
    return base


def main() -> int:
    set_crossover_grading(True)
    db = MaterialDatabase(str(BOOK))
    src = S.load(str(BOOK))
    # The 47 Palm columns the grid can represent (5.4.13): two hold a
    # Tauc-Lorentz line narrower than one grid step and are left out.
    palm = [m for m in db.names if src.get(m) and src[m].category == S.COMMERCIAL_TCO_SHELF
            and m not in (() if "--descriptor" in sys.argv else Q.KK_CALIBRATION_EXCLUDED)]
    # --descriptor (Scientific Data, 5.12 book): no Palm column is left out (lines under 1 meV
    # are not computed; Techinstro 7 was removed from the library on 2026-11-17).
    pc = columns(db, palm)
    pr = np.array([residual(*c) for c in pc.values()])
    pr = pr[np.isfinite(pr[:, 0])]
    thresholds = (float(np.percentile(pr[:, 0], 95)), float(np.percentile(pr[:, 1], 95)))
    print(f"Palm set: {len(pr)} exactly causal columns; 95th percentile rms {thresholds[0]:.2f}%, "
          f"local {thresholds[1]:.2f}% (the software's limit is KK_LOCAL_LIMIT_PCT)")
    run("exactly causal (Palm 2022)", pc, thresholds)

    # the model output in the survey (5.4.15): exact like Palm, from other sources
    model = model_output(BOOK)
    run("exactly causal, the survey's model output (5.4.15)",
        columns(db, [m for m in db.names if m in model]), thresholds)
    measured = [m for m in db.names if src.get(m) and not src[m].derived
                and src[m].category != S.COMMERCIAL_TCO_SHELF and m not in model]
    # the measured datasets that 5.4.10 graded Excellent: an rms under 1%
    exc = [m for m in measured if (q := db.kk_quality(m)).graded and q.error_pct < 1.0]
    run("measured, rms under 1% (Excellent up to 5.4.10)", columns(db, exc), thresholds)
    graded = [db.kk_quality(m) for m in measured]
    g = [q for q in graded if q.graded]
    print(f"survey: {sum(q.grade == 'Inconsistent' for q in g)} of {len(g)} gradeable are Inconsistent; "
          f"{sum(q.error_pct > thresholds[0] for q in g)} have an rms above {thresholds[0]:.2f}%")
    if "--csv" in sys.argv:
        import csv
        out = Path(sys.argv[sys.argv.index("--csv") + 1])
        with open(out, "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=list(ROWS[0]))
            w.writeheader(); w.writerows(ROWS)
        print(f"wrote {out} ({len(ROWS)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

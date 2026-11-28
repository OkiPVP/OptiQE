"""
Zero bands filled, and graded on what the sources measured (5.4.7).

tools/fill_zero_bands.py filled every run of k = 0 that sat between absorbing
points, and listed each stretch it modeled in the workbook's "Modelled k"
sheet. What is checked here: that no such run is left except the ones the 0.1
per cm floor rule makes on purpose; that every fill stays inside what its
source allows; that the sheet survives the reader's cache; that the sub-gap
grade reads the source's own values and not the continuation; and that the
5.4.6 snapshot the manuscripts were computed on is still the one they describe.
"""

import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np

from tmm import materials as M
from tmm.materials import MaterialDatabase
from tmm.nk_quality import sub_gap_floor, unresolved_k

_failures = []


def check(label, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {label:64} {detail}")
    if not ok:
        _failures.append(label)


BOOK = ROOT / "data" / "nk_optical_constants.xlsx"
SNAPSHOT = ROOT / "paper" / "survey_workbook_5.4.6.xlsx"
db = MaterialDatabase(str(BOOK))
FLOOR = 0.1


def column(name):
    lam, _n, k = [np.asarray(a, float) for a in db.raw_columns(name)]
    ok = np.isfinite(lam) & np.isfinite(k)
    order = np.argsort(lam[ok])
    return lam[ok][order], k[ok][order]


print("\n=== 1. No hole is left ===")
holes = [m for m in db.names if not unresolved_k(*column(m)).clean]
check("no column's k falls to zero and comes back", not holes, ", ".join(holes[:4]))
interior = []
for m in db.names:
    lam, k = column(m)
    z = k <= 0
    e = np.diff(np.concatenate(([0], z.view(np.int8), [0])))
    for a, b in zip(np.where(e == 1)[0], np.where(e == -1)[0]):
        if a > 0 and b < k.size:
            alpha = [4 * np.pi * k[i] / (lam[i] * 1e-7) for i in (a - 1, b)]
            if max(alpha) >= 10 * FLOOR:
                interior.append(f"{m} {lam[a]:.0f}-{lam[b - 1]:.0f}")
check("any zero left inside a column sits against the 0.1 per cm floor", not interior,
      "; ".join(interior[:3]))

print("\n=== 2. Every fill is inside what its source allows ===")
from fill_zero_bands import EARLIER, ENTRIES, floor_k  # noqa: E402

for name, e in ENTRIES.items():
    if e["method"] != "bridge":
        continue
    lam, k = column(name)
    spans = db.modelled.get(name, [])
    sel = np.zeros_like(lam, bool)
    for lo, hi in spans:
        sel |= (lam >= lo) & (lam <= hi)
    inside = k[sel]
    ok = (sel.any() and np.all(inside <= e["res"] * (1 + 1e-9))
          and np.all(inside >= floor_k(lam[sel]) * (1 - 1e-6)))
    check(f"{name[:40]}: under its resolution, over the floor", ok,
          f"{inside.min():.2g} to {inside.max():.2g}, resolution {e['res']:.2g}"
          if sel.any() else "no stretch registered")

for name, e in ENTRIES.items():
    if e["method"] != "urbach":
        continue
    lam, k = column(name)
    lo = min(a for a, _b in db.modelled[name])
    tail = k[lam >= lo]
    pos = tail[tail > 0]
    falls = np.all(np.diff(pos) <= 0) and np.all(tail[np.flatnonzero(tail == 0)[0]:] == 0
                                                  if (tail == 0).any() else True)
    check(f"{name[:40]}: tail falls, then stays at zero", bool(falls),
          f"from {lo:.0f} nm")

print("\n=== 3. The Modelled k sheet ===")
names = set(db.names)
rows = [(m, a, b) for m, spans in db.modelled.items() for a, b in spans]
check("every modeled stretch names a column of the workbook",
      rows and all(m in names for m, _a, _b in rows), f"{len(rows)} stretches")
cover = []
for m, a, b in rows:
    lo, hi = db.coverage_nm(m)
    if not (lo <= a <= b <= hi):
        cover.append(m)
check("and lies inside that column's range", not cover, ", ".join(cover[:3]))
check("the 5.4.6 tail continuations are listed too",
      all(m in db.modelled for m in EARLIER))

# the reader's cache carries the sheet: a fresh copy of the workbook is read
# twice, once parsing it and once from the cache
tmp = Path(tempfile.mkdtemp()) / "copy.xlsx"
shutil.copy2(BOOK, tmp)
cache = M._cache_path(str(tmp), M._file_fingerprint(str(tmp)))
if cache.exists():
    cache.unlink()
first = MaterialDatabase(str(tmp)).modelled
hit = cache.exists()
second = MaterialDatabase(str(tmp)).modelled
check("the sheet comes back the same from a parse and from the cache",
      hit and first == second == db.modelled, f"cache written: {hit}")
try:
    cache.unlink()
    tmp.unlink()
except OSError:
    pass

print("\n=== 4. Grades read the source, not the fill ===")
lam = np.arange(300.0, 1200.0, 1.0)
edge = 700.0
k = np.where(lam < edge, 0.5, 0.5 * np.exp(-(lam - edge) / 40.0))
k[k * 4 * np.pi / (lam * 1e-7) < FLOOR] = 0.0
plain = sub_gap_floor(lam, k)
cut = sub_gap_floor(lam, k, modelled=[(900.0, 1199.0)])
check("a continued tail alone grades as a long dynamic range", plain.graded
      and plain.decades > 5, plain.label())
check("registered as modeled from 900 nm, only what lies before is graded",
      cut.graded and cut.decades < plain.decades - 1.5 and "modeled" in cut.note,
      cut.label())
short = sub_gap_floor(lam, k, modelled=[(720.0, 1199.0)])
check("and with too little measured tail left, it is refused and says why",
      not short.graded and "modeled" in short.note, short.note[:60])
tiny = sub_gap_floor(lam, k, modelled=[(800.0, 802.0)])
check("a filled hole of a few nm does not cut the column",
      tiny.label() == plain.label(), tiny.label())

pdinn = db.sub_gap_quality("PDINN (Ju 2024)")
check("PDINN is no longer graded on its 5.4.6 continuation",
      not (pdinn.graded and pdinn.decades > 5), pdinn.label())
mapi = db.sub_gap_quality("MAPbI₃ [1.61] (Ghimire 2017)")
check("MAPbI3 (Ghimire) is graded to its edge, not to its Urbach fill",
      "modeled" in mapi.note and not (mapi.graded and mapi.decades > 4), mapi.label())

print("\n=== 5. The manuscripts' snapshot ===")
if not SNAPSHOT.exists():
    print("  skipped: paper/survey_workbook_5.4.6.xlsx is not distributed")
else:
    snap = MaterialDatabase(str(SNAPSHOT))
    flagged = [m for m in snap.names if not snap.unresolved_k(m).clean]
    check("the 5.4.6 snapshot has no Modelled k sheet", not snap.modelled)
    check("and still carries the zero bands the survey counted", len(flagged) == 13,
          f"{len(flagged)} flagged")

print()
if _failures:
    print(f"{len(_failures)} FAILED: " + ", ".join(_failures))
    sys.exit(1)
print("ALL CHECKS PASSED")

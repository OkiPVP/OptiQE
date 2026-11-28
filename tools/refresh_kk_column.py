"""
Recompute the Kramers-Kronig verdict for every material and write it into the
workbook's Sources sheet.

Run this after adding or replacing a column. The application does not need it:
MaterialDatabase.kk_quality computes the same number on demand for anything the
sheet does not carry, which is what makes a material added at runtime gradeable.
The sheet is a precomputed copy so the Sources table can be opened without
running a hundred O(N^2) transforms, and so the grade travels with the file.

    python tools/refresh_kk_column.py [workbook.xlsx] [--quiet]
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from tmm import sources as S
from tmm.materials import MaterialDatabase
from tmm.nk_quality import (GRADE_NAMES, grade_database,
                           set_crossover_grading)

# The sheet holds what the application shows, so it is written with the shipped
# default rather than with whatever the person running this tool has switched on
# for themselves. Until 4.75 that default was refusal and this line pinned it
# off; since 4.75 a crossover is graded over the part below it and the stored
# verdict says where it stopped, so the two agree again. Passing --published
# writes the refusal rule instead, for anyone reproducing the survey as the
# companion paper's earlier drafts reported it.
set_crossover_grading("--published" not in sys.argv)

DEFAULT = ROOT / "data" / "nk_optical_constants.xlsx"


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    quiet = "--quiet" in argv
    argv = [a for a in argv if not a.startswith("--")]
    book = Path(argv[0]) if argv else DEFAULT
    if not book.exists():
        print(f"No such workbook: {book}")
        return 1

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    db = MaterialDatabase(str(book))
    verdicts = grade_database(db)
    src = S.load(str(book))

    missing = [m for m in db.names if m not in src]
    for name, quality in verdicts.items():
        record = src.get(name)
        if record is None:
            record = S.MaterialSource(material=name)
            src[name] = record
        record.kk = quality.label() if quality.graded else f"n/a ({quality.note})"
        floor = db.sub_gap_quality(name)
        record.sub_gap = (floor.label() if floor.graded
                          else f"n/a ({floor.note})")

    stale = [m for m in src if m not in verdicts]
    S.write(str(book), src)

    if not quiet:
        counts = Counter(q.grade or "not applicable" for q in verdicts.values())
        print(f"{len(verdicts)} materials graded in {book.name}")
        for name in list(GRADE_NAMES) + ["not applicable"]:
            if counts.get(name):
                print(f"  {name:<15} {counts[name]:3d}")
        for name, quality in sorted(verdicts.items()):
            if quality.graded and quality.grade == "Inconsistent":
                print(f"  KK flagged:      {quality.local_pct:6.2f}%  {name}")
        for name in sorted(verdicts):
            floor = db.sub_gap_quality(name)
            if floor.graded and floor.grade in ("Floor", "Severe"):
                print(f"  sub-gap flagged: {floor.decades:5.1f} dec  "
                      f"{floor.grade:<7} {name}")
        if missing:
            print(f"  {len(missing)} material(s) had no Sources row and were added")
        if stale:
            print(f"  {len(stale)} Sources row(s) name a material the workbook "
                  f"no longer has: {', '.join(sorted(stale)[:5])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

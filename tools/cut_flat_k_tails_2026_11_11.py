"""
Cut three semiconductor columns back to the last wavelength where k still falls.

Herman, 2026-11-11, for at least the third time: a semiconductor's k cannot stay at
a non-negligible constant past its gap. Two of these he named; the third (Chen 2015
polycrystalline Sb2Se3) has the same fault and was imported in the same batch.

  Sb2S0.7Se2.3 (De Bray Sanchez 2018): k falls smoothly to 0.00441 at 859 nm and is
      then exactly 0.00441 at every point to 1000 nm. A held end value, not data: the
      sibling column Sb2SSe2 from the same paper decays to 3e-6 by 1000 nm.
  Sb2S3 amorphous (Resl 2023): k falls to its minimum 0.0478 at 529 nm and then rises
      linearly to 0.077 at 1688 nm. That rise is in the authors' deposited file, so it
      is their ellipsometry model, not a transcription fault; but it is not the
      absorption of a 1.7 eV semiconductor below its gap, and the user wants the
      column cut where k stops genuinely falling.
  Sb2Se3 polycrystalline (Chen 2015): k falls to 0.0636 at 1388 nm, then steps flat
      (0.0636 to 0.0586) to 1678 nm, the trace riding a curve about 7 pixels above
      the axis. Nothing past 1388 nm says more than "below 0.06".

Nothing is invented to fill the gap: the points past the cut are removed, n with k.

    python tools/cut_flat_k_tails_2026_11_11.py [--dry-run]
    then python tools/refresh_kk_column.py
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import openpyxl

ROOT = Path(__file__).resolve().parent.parent
BOOK = ROOT / "data" / "nk_optical_constants.xlsx"
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

#: material -> (first wavelength to remove, what was there)
CUTS = {
    "Sb₂S₀.₇Se₂.₃ [1.53] (De Bray Sánchez 2018)": (
        860.0,
        "Past 859 nm k was exactly 0.00441 at every point to 1000 nm, a held end value; "
        "the Sb2SSe2 column of the same paper decays to 3e-6 by 1000 nm."),
    "Sb₂S₃ amorphous (Resl 2023)": (
        530.0,
        "k reaches its minimum, 0.0478, at 529 nm and then rose linearly to 0.077 at "
        "1688 nm. The rise is in the authors' deposited file (their model), but a "
        "semiconductor's k does not grow below its gap."),
    "Sb₂Se₃ polycrystalline (Chen 2015)": (
        1390.0,
        "Past 1388 nm the trace stepped flat between 0.064 and 0.059 to 1678 nm, a curve "
        "about seven pixels above the axis; it no longer resolves a decay."),
}

NOTE = (" Cut back to {cut:.0f} nm on 2026-11-11 (the column used to run to {was:.0f} nm): "
        "{why} A k that stays constant or grows past the gap is not absorption, so the "
        "points past the cut were removed, not replaced.")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    wb = openpyxl.load_workbook(BOOK)
    nk, sources = wb["nk"], wb["Sources"]
    head = [c.value for c in nk[1]]
    shead = [c.value for c in sources[1]]
    mat_col, note_col = shead.index("Material") + 1, shead.index("Note") + 1

    for material, (cut, why) in CUTS.items():
        cols = [head.index(f"{material}_{p}") + 1 for p in ("n", "k")]
        removed, was, last = 0, 0.0, 0.0
        for row in range(2, nk.max_row + 1):
            lam = nk.cell(row, 1).value
            if lam is None or all(nk.cell(row, c).value is None for c in cols):
                continue
            was = max(was, float(lam))
            if float(lam) >= cut:
                if not args.dry_run:
                    for c in cols:
                        nk.cell(row, c).value = None
                removed += 1
            else:
                last = max(last, float(lam))
        print(f"{material}: {removed} rows removed, end {was:.0f} -> {last:.0f} nm")
        for row in range(2, sources.max_row + 1):
            if sources.cell(row, mat_col).value == material:
                note = sources.cell(row, note_col).value or ""
                if "2026-11-11" in note:
                    print("   note already records this cut")
                elif not args.dry_run:
                    sources.cell(row, note_col).value = note.rstrip() + NOTE.format(cut=last, was=was, why=why)
                break

    if args.dry_run:
        print("\ndry run, nothing written")
        return 0
    backup = BOOK.with_name("nk_optical_constants.before_flat_k_cut_2026-11-11.xlsx.bak")
    if not backup.exists():
        shutil.copy2(BOOK, backup)
    wb.save(BOOK)
    print(f"saved {BOOK.name}; now run tools/refresh_kk_column.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

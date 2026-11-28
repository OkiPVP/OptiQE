"""
Replaces the five ITO (Holman 2013) columns with Fig. 8 read from the vector paths of the paper's PDF (2026-11-23).

Source: data/digitised/holman2013_fig8_vector.csv, written by tools/vector_holman2013.py from page 6 of the open-access
copy of the paper (EPFL Infoscience record 183989; DOI 10.1063/1.4772975). The previous columns came from the pixel
trace data/Holman2013_Fig8_ITO_nk.csv (supplied 2026-10-08), whose k was stepped. The vector reading shows that the
steps are in the published figure: the PDF stores the curves on a 0.211 pt grid (0.00104 in k, 0.0040 in n). Against
the vector values the old trace differs by at most 0.0024 in n and 0.0035 in k, with mean offsets below 0.0004.

    python tools/import_holman2013_vector_2026_11_23.py [--dry-run]
"""
from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "src"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import add_material  # noqa: E402

SRC = ROOT / "data" / "digitised" / "holman2013_fig8_vector.csv"
OLD = ROOT / "data" / "Holman2013_Fig8_ITO_nk.csv"
DIG = ROOT / "data" / "digitised"
BOOK = ROOT / "data" / "nk_optical_constants.xlsx"
DOI = "10.1063/1.4772975"
REF = ("Z. C. Holman, M. Filipic, A. Descoeudres, S. De Wolf, F. Smole, M. Topic, C. Ballif, "
       "Infrared light management in high-efficiency silicon heterojunction and rear-passivated "
       "solar cells, J. Appl. Phys. 113, 013107 (2013). https://doi.org/10.1063/1.4772975")
SETS = ["1.7e19", "4.9e19", "1.0e20", "2.4e20", "6.1e20"]


def main() -> int:
    dry = "--dry-run" in sys.argv
    book = BOOK
    if dry:
        book = Path(tempfile.mkdtemp()) / "nk_dry.xlsx"
        shutil.copy2(BOOK, book)
    else:
        bak = BOOK.with_name("nk_optical_constants.before_holman_vector_2026-11-23.xlsx")
        assert not bak.exists(), "already run: backup exists"
        shutil.copy2(BOOK, bak)
        print("backup", bak.name)
    v = pd.read_csv(SRC)
    o = pd.read_csv(OLD)
    m = o.merge(v, on="wavelength_nm", suffixes=("_old", ""))
    for conc in SETS:
        n, k = v[f"n_{conc}_cm-3"].values, v[f"k_{conc}_cm-3"].values
        lam = v.wavelength_nm.values
        ok = ~(np.isnan(n) | np.isnan(k))
        lo, hi = int(lam[ok].min()), int(lam[ok].max())
        assert (k[ok] > 0).all() and np.all(np.diff(lam[ok]) == 1)
        dn = (m[f"n_{conc}_cm-3_old"] - m[f"n_{conc}_cm-3"]).abs().max()
        dk = (m[f"k_{conc}_cm-3_old"] - m[f"k_{conc}_cm-3"]).abs().max()
        path = DIG / f"holman2013_vector_{conc}.csv"
        with path.open("w", encoding="utf-8") as fh:
            fh.write("wavelength_nm,n,k\n")
            for w, x, y in zip(lam[ok], n[ok], k[ok]):
                fh.write(f"{w:.0f},{x:.7g},{y:.7g}\n")
        name = f"ITO [{conc} cm⁻³] (Holman 2013)"
        note = (f"DIGITISED from Fig. 8 of the paper (ellipsometry, per its caption) by reading the vector paths of the "
                f"published PDF (page 6) with tools/vector_holman2013.py, not from pixels: each curve is a filled outline of its "
                f"own color, so overlapping curves are read apart; axes from the tick marks of the same page (residuals "
                f"under 0.11 pt; 1 pt = 8.7 nm, 0.019 in n, 0.0049 in k). n is the centerline of the solid outline, k "
                f"one point per dash (dashes 0.5 pt apart, about 4 nm), on a 1 nm grid by PCHIP. This is the {conc} "
                f"cm-3 set, {lo}-{hi} nm. The PDF stores the curves on a 0.211 pt grid, so the figure itself is stepped "
                f"by 0.00104 in k and 0.0040 in n; the plateaus were replaced by their midpoints (largest change from the "
                f"raw vector values below one step).")
        if conc == "1.7e19":
            note += (" Near 480-530 nm the curve lies on the zero line, below half a step; k there is bridged in ln k "
                     "between its resolved neighbors and is not resolved by the figure.")
        if conc == "6.1e20":
            note += (" k leaves the top of the frame (0.64) at 1411 nm, so the column stops there. n falls below 1 from "
                     "about 1175 nm: the free-carrier plasma edge of a 6.1e20 cm-3 film, so the import is forced.")
        note += (f" Replaces the pixel trace of the same figure (5 nm grid), which differs from this reading by at most "
                 f"{dn:.4f} in n and {dk:.4f} in k.")
        rc = add_material.main([str(path), name, "--status", "close", "--doi", DOI, "--reference", REF,
                                "--matched-against", "vector paths of Fig. 8, page 6 of the published PDF; raw values in "
                                "data/digitised/holman2013_fig8_vector_raw.csv",
                                "--note", note, "--category", "Transparent conductors", "--book", str(book),
                                "--replace"] + (["--force"] if conc == "6.1e20" else []))
        if rc:
            print(f"stopped at {name}")
            return rc
        print(f"{name}: {lo}-{hi} nm, old trace max |dn| {dn:.4f}, |dk| {dk:.4f}")
    print("now: tools/refresh_kk_column.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

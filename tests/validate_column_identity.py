"""
Does each column hold the material its name says?

OptiQE 5.12 shipped ZrO2 (Synowicki 2004) with As2S3 numbers: n 2.60 at 633 nm where ZrO2 is 2.14. The refractiveindex.info
catalog links the ZrO2 page of that paper to main/As2S3/nk/Synowicki.yml. Nothing caught it: the grades test whether n and
k fit each other, and As2S3 fits perfectly well. The DOI was right too, because one paper covers both.

So this checks identity, which no grade can: the file a column cites must belong to the material in the column's name.

    python tests/validate_column_identity.py [workbook]

Limit: it can only judge columns that cite a catalog path. A traced figure read for the wrong curve is not caught here.
"""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import openpyxl

from tmm.materials import MaterialDatabase

BOOK = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "nk_optical_constants.xlsx"
SUB = str.maketrans("₀₁₂₃₄₅₆₇₈₉ₓ", "0123456789x")
# catalog books whose name differs from the library's; each entry is a deliberate statement of identity
ALIASES = {"pbdbt2f": ["pm6"], "in2o3sno2": ["ito"], "si3n4": ["sin"], "c": ["graphite", "swcnt"], "csphbrcl3": ["cspb"],
           "cspbbrcl3": ["cspb"], "pilkingtonoptiwhite": ["glass"], "sodalime": ["glass"]}
failures = []


def check(label, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {label:<62} {detail}")
    if not ok:
        failures.append(label)


def norm(s):
    return re.sub(r"[^a-z0-9]", "", s.translate(SUB).lower())


def book_of(path):
    """The material folder of a catalog path; organic books read '(C35H42N2S)n - F8BT'."""
    parts = path.split("/nk/")[0].split("/") if "/nk/" in path else path.split("/")[:-1]
    return parts[-1].split(" - ")[-1]


def matches(book, material):
    b, m = norm(book), norm(material)
    return m.startswith(b) or any(m.startswith(a) for a in ALIASES.get(b, []))


rows = [r for r in openpyxl.load_workbook(BOOK, read_only=True, data_only=True)["Sources"].iter_rows(values_only=True)]
head, rows = rows[0], [r for r in rows[1:] if r[0]]
col = {h: i for i, h in enumerate(head)}
print("=== Each cited catalog file belongs to the column's material ===")
cited, wrong = 0, []
for r in rows:
    text = f"{r[col['Matched against']]} {r[col['Note']]}"
    paths = set(re.findall(r"(?:main|other|organic|glass)/[^\s,;)\]]+?\.yml", text))
    for p in paths:
        cited += 1
        if not matches(book_of(p), r[0]):
            wrong.append(f"{r[0]} cites {p}")
check("no column cites another material's file", not wrong, f"{cited} citations, {len(wrong)} wrong")
for w in wrong:
    print("        ", w)
check("the screen reads the catalog citations at all", cited >= 25, f"{cited}")

print("=== The screen can tell materials apart ===")
check("ZrO2 is not As2S3", not matches("As2S3", "ZrO₂ (Synowicki 2004)"))
check("an organic book resolves to its short name", matches(book_of("organic/(C35H42N2S)n - F8BT/nk/Kamptner-o.yml"), "F8BT ordinary"))
check("PM6 is PBDB-T-2F", matches("PBDB-T-2F", "PM6 ordinary (Kamptner 2024)"))

print("=== The column that shipped wrong ===")
if "ZrO₂ (Synowicki 2004)" in {r[0] for r in rows}:
    n = float(MaterialDatabase(str(BOOK)).nk("ZrO₂ (Synowicki 2004)", np.array([633.0]))[0].real)
    check("ZrO2 (Synowicki 2004) reads its own file at 633 nm", abs(n - 2.141) < 0.01, f"n = {n:.3f}, file 2.141")

print(f"\n{len(failures)} FAILED: {', '.join(failures)}" if failures else "\nALL CHECKS PASSED")
sys.exit(1 if failures else 0)

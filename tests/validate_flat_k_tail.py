"""
Does any column hold k flat, or rising, past its absorption edge?

Herman, 2026-11-11, for at least the third time: "a semiconductor's k cannot stay at some
non-negligible constant beyond its gap". Two cases that round: Sb2S0.7Se2.3 (De Bray Sanchez
2018) held 0.00441 at every point from 859 to 1000 nm, and Sb2S3 amorphous (Resl 2023) rose
linearly from 0.048 to 0.077 over 530-1688 nm. Both were cut (tools/cut_flat_k_tails_2026_11_11.py).

The sub-gap grade (Floor, Severe) already measures how far k falls, but a grade is a label:
nothing stopped a new column carrying the fault into a release. This test does.

Rule: outside metals and transparent conductors, a column whose k peaks above 0.05 and then,
past the peak, stops falling at a k above 1e-3 (more than 50 nm within 15% of its minimum, or
rising from it) fails, unless it is in KNOWN.

KNOWN is the backlog found on 2026-11-11, not an approval. Some are real (InSb and InAs end
above their gap, so they still absorb); most are model or trace floors awaiting Herman's
decision. A name that no longer shows the fault must be taken off the list, so it only shrinks.

    python tests/validate_flat_k_tail.py [workbook]
"""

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
SKIP_CATEGORIES = {"Metals", "Transparent conductors", "Commercial TCO glass"}
K_PEAK, K_FLOOR, NEAR_MIN, MIN_RUN_NM = 0.05, 1e-3, 1.15, 50.0

KNOWN = {
    'InSb (Djurišić 2000)',
    'InAs crystalline (Herzinger 1994)',
    'MA₀.₀₅FA₀.₉₅Pb(I₀.₉₈Br₀.₀₂)₃ + 2% Cs (El-naggar 2022)',
    'MAPbI₃ on Si/SiO₂ (Kumar 2023)',
    'PbS quantum-dots 6 nm [0.78] (Whitworth 2021)',
    'CsPbI₃ quantum-dots FAI-treated (Shivarudraiah 2020)',
    'CsPbI₃ quantum-dots (Shivarudraiah 2020)',
    'MAPbBr₃ crystal (Laysandra 2022)',
    'CdSe crystal ordinary (Ninomiya 1995)',
    'Sb₂Se₃ polycrystalline (Chen 2015)',
    'MA₀.₀₅FA₀.₉₅Pb(I₀.₉₈Br₀.₀₂)₃ + 5% Cs (El-naggar 2022)',
    'FAPbBr₃ crystal (Mannino 2021)',
    'FASnI₃ [1.40] (Mannino 2023)',
    'MAPbI₃ on glass/ITO (Kumar 2023)',
    'MoSe₂ [polycrystal] (Richter 2013)',
    'MA₀.₀₅FA₀.₉₅Pb(I₀.₉₈Br₀.₀₂)₃ + 0% Cs (El-naggar 2022)',
    'Cs₃Bi₂I₆Br₃ (Kamppinen 2026)',
    'CsPbI₃:Eu γ-phase [1.74] (Valastro 2021)',
    'MAPbBr₃ crystal (Mannino 2021)',
    'CuInSe₂ (Paulson 2003)',
    'CsPbBr₃ crystal (Mannino 2021)',
    'CdTe (Adachi 1993)',
    'CuIn₀.₆₉Ga₀.₃₁Se₂ (Paulson 2003)',
    'CuIn₀.₅₅Ga₀.₄₅Se₂ (Paulson 2003)',
    'MAPbI₃ on glass/TiO₂ (Kumar 2023)',
    'CuGaSe₂ (Paulson 2003)',
    'CdS crystal ordinary (Ninomiya 1995)',
    'CuIn₀.₃₄Ga₀.₆₆Se₂ (Paulson 2003)',
    'RbCsFAPbI [1.54] (Tejada 2022)',
    '(PEA)₂PbI₄ [n=1] [2.32] (Jung 2021)',
    'μc-Si:H [κ 1.0] (Yuguchi 2012)',
    'BiOI [2.07] (Hoye 2017)',
    'C₆₀ (Bordovalos 2023)',
    'ZnO (Aguilar 2019)',
    'MoOₓ [3.00] (Fujimoto 2018)',
    'MAPbI₃ [1.59] (Phillips 2015)',
    'PBDTTT [1.61] (Kollender 2014)',
    'C₆₀ (Sittinger 2022)',
    'CuI (Li 2022)',
    'PCBM (Chen 2015)',
    'P3HT:PC₇₀BM [1:1] (Emmott 2015)',
    'SnOₓ:Sm (Kravets 2011)',
    'DJ (4AMP)MAPb₂I₇ [n=2] [2.11] (Song 2021)',
    'RbCsMAFAPbBrI [1.60] (Tejada 2022)',
    'PCBM (Gevaerts 2011)',
    'CsPbBr₃ [2.31] (Yan 2020)',
    'PTB7 (Hammond 2011)',
    'PTB7:PC₇₀BM [1:1.5] (Emmott 2015)',
    'SnOₓ (Kravets 2011)',
    # 'CH₃NH₃I (Ghimire 2015)' left 2026-11-23: its 2026-11-19 retrace (k zero above 510 nm) is now in the library
    'SnO₂ (Yahi 2019)',
    'μc-Si:H [κ 0.5] (Yuguchi 2012)',
    'SnO₂ (Bordovalos 2023)',
    'RP (BA)₂MA₃Pb₄I₁₃ [n=4] [1.86] (Song 2021)',
    'PDINN (Zheng 2026)',
    'DJ (4AMP)PbI₄ [n=1] [2.31] (Song 2021)',
    'Spiro-OMeTAD (Filipic 2015)',
    'PCBM (Haddad 2020)',
    'RP (BA)₂MA₂Pb₃I₁₀ [n=3] [1.84] (Song 2021)',
    'Spiro-OMeTAD (Ma 2021)',
    'Alq₃ (Xie 2003)',
    'Cu₂ZnSnSe₄ (Choi 2012)',
    'MoSeₓ (Carron 2018)',
    'CsPbBr₃ [2.37] (Chen 2021)',
    'Polyimide (Campoy-Quiles 2007)',
    'ZnS evaporated (Siqueiros 1988)',
    'FA₀.₈Cs₀.₂PbI₃ [1.58] (Subedi 2018)',
}  # Spiro-TTB (Sittinger 2022) left the backlog 2026-12-06: traced from its figure


failures = []


def check(label, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {label:<62} {detail}")
    if not ok:
        failures.append(label)


def flat_tail(wl, k):
    """(start_nm, k_min) of a tail that stops falling above K_FLOOR, or None."""
    ip = int(np.argmax(k))
    post = k[ip:]
    if k[ip] < K_PEAK or post.size < 60:
        return None
    kmin = float(post.min())
    if not (K_FLOOR < kmin < 0.1 * k[ip]):
        return None
    p = ip + int(np.argmax(post <= NEAR_MIN * kmin))
    return (float(wl[p]), kmin) if wl[-1] - wl[p] >= MIN_RUN_NM else None


print("=== The detector ===")
w = np.arange(400.0, 1001.0)
edge = 1.5 / (1 + np.exp((w - 700) / 15))
check("a held end value is caught", flat_tail(w, np.maximum(edge, 4.4e-3)) is not None)
check("a linearly rising tail is caught", flat_tail(w, np.maximum(edge, 0.03 + 3e-5 * (w - 400))) is not None)
check("an edge falling to the floor passes", flat_tail(w, edge + 1e-6) is None)

db = MaterialDatabase(str(BOOK))
rows = list(openpyxl.load_workbook(BOOK, read_only=True)["Sources"].iter_rows(values_only=True))
cat = {r[0]: (r[rows[0].index("Category")] or "") for r in rows[1:] if r[0]}
found = {}
for name in db.names:
    if cat.get(name, "") in SKIP_CATEGORIES:
        continue
    lo, hi = db.coverage_nm(name)
    wl = np.arange(np.ceil(lo), np.floor(hi) + 1.0)
    hit = flat_tail(wl, db.nk(name, wl).imag)
    if hit:
        found[name] = hit

print("=== No new column holds k past its edge ===")
new = sorted(set(found) - KNOWN)
check("no column outside the known backlog has a flat k tail", not new, f"{len(new)} new")
for n in new:
    print(f"         {n}: k stops falling at {found[n][1]:.1e} from {found[n][0]:.0f} nm")
stale = sorted(KNOWN - set(found))
check("the known backlog has no names that are fixed or gone", not stale, f"{len(stale)} stale")
for n in stale:
    print(f"         remove from KNOWN: {n}")
check("the two columns cut on 2026-11-11 stay cut",
      not {"Sb₂S₀.₇Se₂.₃ [1.53] (De Bray Sánchez 2018)", "Sb₂S₃ amorphous (Resl 2023)"} & set(found))
print(f"  backlog: {len(set(found) & KNOWN)} known columns still to decide")

print(f"\n{len(failures)} FAILED: {', '.join(failures)}" if failures else "\nALL CHECKS PASSED")
sys.exit(1 if failures else 0)

"""
The material and author search boxes (2026-11-26).

Herman: "before, I wrote ITO and it showed only ITO; now it also shows MAPbI3
over ITO". The Sources window and "Try other materials" matched any substring
of the name, so "ITO" also listed "MAPbI3 on glass/ITO (Kumar 2023)", two
Khan 2024 films and seventeen Aulika 2025 films "[on ITO]". They now use the
dropdowns' rule (tmm.sources.match_material), and the Sources window has a
second box for the author.

    python tests/validate_material_search.py
"""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("OPTIQE_SETTINGS_SCOPE", "suite")

from PySide6.QtWidgets import QApplication  # noqa: E402

from tmm.materials import MaterialDatabase  # noqa: E402
from tmm.sources import (author_tag, base_name, load, match_author,  # noqa: E402
                         match_material)

BOOK = ROOT / "data" / "nk_optical_constants.xlsx"
failed = []


def check(label, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {label:<62} {detail}")
    if not ok:
        failed.append(label)


def main():
    app = QApplication.instance() or QApplication(sys.argv)
    db = MaterialDatabase(str(BOOK))
    names = list(db.names)

    ito = match_material("ITO", names)
    check("ITO finds only names that begin with ITO",
          ito and all(base_name(n).startswith("ito") for n in ito), f"{len(ito)} names")
    check("and the material itself comes first",
          base_name(ito[0]) == "ito", ito[0])
    check("MAPbI3 on glass/ITO is not among them",
          not any("Kumar 2023" in n for n in ito))
    check("a fragment no name begins with still reaches the middle (4AMP)",
          len(match_material("4AMP", names)) > 0)
    check("subscripts need not be typed (MAPbI3)",
          any("MAPbI₃" in n for n in match_material("MAPbI3", names)))
    check("the author tag is read without the material",
          author_tag("ITO [NanoCS, 10 Ω/sq] (Palm 2022)") == "palm 2022")
    palm = match_author("Palm", names)
    check("Palm finds the Palm 2022 sets and nothing else",
          palm and all(author_tag(n).startswith("palm") for n in palm), f"{len(palm)}")
    check("Li matches a word start: not Aulika",
          not any("Aulika" in n for n in match_author("Li", names)))
    check("accents need not be typed (Konig finds König)",
          any("König" in n for n in match_author("Konig", names)))
    check("an empty query keeps everything",
          len(match_material("", names)) == len(names) == len(match_author(" ", names)))

    from gui.sources_dialog import SourcesDialog

    dlg = SourcesDialog(load(str(BOOK)), db=db)
    dlg.search.setText("ITO")
    shown = [dlg.table.item(r, 1).text() for r in range(dlg.table.rowCount())]
    check("Sources window: ITO lists no film on ITO",
          shown and not any(" on " in n or "[on ITO]" in n for n in shown), f"{len(shown)} rows")
    dlg.author_search.setText("Palm")
    both = [dlg.table.item(r, 1).text() for r in range(dlg.table.rowCount())]
    check("Sources window: ITO + Palm is the Palm ITO glasses",
          both and all("Palm 2022" in n and n.startswith("ITO") for n in both), f"{len(both)} rows")
    dlg.search.setText("")
    only = [dlg.table.item(r, 1).text() for r in range(dlg.table.rowCount())]
    check("the author box works alone", len(only) == len(palm), f"{len(only)} rows")
    dlg.close()

    print()
    print("ALL CHECKS PASSED" if not failed else f"{len(failed)} CHECK(S) FAILED: {', '.join(failed)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

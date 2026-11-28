"""
The publication report (5.4.7), end to end on the worked example: the dialog
offers what was used, the .docx it writes carries the stack, the sources with
their DOIs as links, the IQE analysis and the collection model with its window,
the figures and the references; and the citation-manager files carry the DOIs.
"""

import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("OPTIQE_SETTINGS_SCOPE", "validate_publication")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from PySide6.QtWidgets import QApplication, QMessageBox

_failures = []


def check(label, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {label:62} {detail}")
    if not ok:
        _failures.append(label)


app = QApplication.instance() or QApplication([])
for name in ("warning", "information", "critical"):
    setattr(QMessageBox, name, staticmethod(lambda *a, **k: None))
# open_example asks to save when the stack is not the new-window one (Air alone)
QMessageBox.question = staticmethod(lambda *a, **k: QMessageBox.StandardButton.Discard)

from docx import Document

from gui.main_window import MainWindow
from gui.publication_dialog import PublicationDialog
from tmm import publication as pub

win = MainWindow()

win.editor.load_reference_stack()  # new windows start with Air alone (2026-11-20)
app.processEvents()

print("\n=== 1. Before anything is computed ===")
dlg = PublicationDialog(win)
check("the software part is always offered", dlg.checks["software"].isEnabled())
check("a part with nothing to report is grayed out, and says why",
      not dlg.checks["fc"].isEnabled() and "Nothing to report" in dlg.checks["fc"].toolTip())
dlg.close()

print("\n=== 2. The worked example, analyzed ===")
win.open_example()
app.processEvents()
win.collection_tab.run_analysis()
app.processEvents()
win.fc_tab.calc_btn.click()
app.processEvents()
dlg = PublicationDialog(win)
on = dlg.selected()
check("the parts that were used are ticked",
      {"software", "stack", "nk", "operation", "iqe", "fc"} <= set(on), ", ".join(on))
check("and the toolbar has the button",
      any(a.text() == "Publication..." for a in win.toolbar.actions()))

with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "report.docx"
    written = dlg.write(str(path))
    check("the .docx and the three citation files are written",
          len(written) == 4 and all(p.exists() for p in written),
          ", ".join(p.name for p in written))
    doc = Document(str(path))
    heads = [p.text for p in doc.paragraphs if p.style.name.startswith("Heading")]
    for h in ("Optical stack", "Optical constants and their sources", "IQE analysis",
              "Collection model fC(x)", "References"):
        check(f"it has a section '{h}'", h in heads)
    text = "\n".join(p.text for p in doc.paragraphs)
    cells = "\n".join(c.text for t in doc.tables for r in t.rows for c in r.cells)
    stack = win.last_stack["layers"]
    check("every layer of the stack is in its tables",
          all(m in cells for m in stack if m != "Air"), f"{len(doc.tables)} tables")
    links = [r._target for r in doc.part.rels.values() if "hyperlink" in r.reltype]
    check("DOIs are links", sum("doi.org/10." in u for u in links) >= 3, f"{len(links)} links")
    check("the method paper is cited with its DOI",
          any(pub.METHOD_DOI in u for u in links))
    check("the fC window is stated",
          f"{win.fc_tab.lam_min.value():.0f} to {win.fc_tab.lam_max.value():.0f} nm" in text)
    check("figures are embedded", len(doc.inline_shapes) >= 3, f"{len(doc.inline_shapes)}")
    check("the draft methods paragraph opens the report",
          "Draft, to be edited" in text)
    dois = (Path(tmp) / "report_DOIs.txt").read_text(encoding="utf-8").split()
    check("the DOI list is ready for 'Add by identifier'",
          len(dois) >= 3 and all(d.startswith("10.") for d in dois), f"{len(dois)} DOIs")
    bib = (Path(tmp) / "report.bib").read_text(encoding="utf-8")
    check("the BibTeX carries the same DOIs",
          all(f"doi = {{{d}}}" in bib for d in dois))
dlg.close()

print("\n=== 3. The parts are independent ===")
dlg = PublicationDialog(win)
for key, cb in dlg.checks.items():
    cb.setChecked(key == "nk")
dlg.figures_check.setChecked(False)
dlg.methods_check.setChecked(False)
report = dlg.build()
check("one part ticked, one section written",
      [s.title for s in report.sections] == ["Optical constants and their sources"])
check("clean_doi takes a URL or a doi: prefix",
      pub.clean_doi("https://doi.org/10.1/x") == "10.1/x" == pub.clean_doi("doi: 10.1/x"))
dlg.close()
win.close()

print()
if _failures:
    print(f"{len(_failures)} FAILED: " + ", ".join(_failures))
    sys.exit(1)
print("all checks passed")

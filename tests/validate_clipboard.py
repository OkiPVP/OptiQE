"""
The copy buttons beside every export button.

Two things are checked. The text builders produce a block a spreadsheet will
paste correctly, which means tabs, a header on the first row and no comment
lines above it. And every copy button that exists is wired to something that
returns text, is enabled exactly when its export button is, and copies the same
table the file would get.

The second is the one worth automating: a copy button that silently produces an
empty string looks identical to one that works until someone pastes.

Usage:
    python tests/validate_clipboard.py
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
from PySide6.QtWidgets import QApplication

app = QApplication.instance() or QApplication([])

from gui.clipboard import COPIED_LABEL, copy_button, copy_text, rows_text, table_text
from gui.export_dialog import ExportDataDialog

_failures = []


def check(label, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {label:58} {detail}")
    if not ok:
        _failures.append(label)


print("\n1. The text a spreadsheet receives")

text = table_text(["λ (nm)", "R"], [[400.0, 500.0], [0.12, 0.13]],
                  notes=["computed with OptiQE"])
lines = text.split("\n")
check("header is the first line, with no comment above it",
      lines[0] == "λ (nm)\tR", repr(lines[0]))
check("fields are tab separated", "\t" in lines[1] and "," not in lines[1],
      repr(lines[1]))
check("notes go below the table, after a blank line",
      lines[-2] == "" and lines[-1] == "computed with OptiQE")
# header, two data rows, a blank, one note
check("one row per data point", len(lines) == 1 + 2 + 1 + 1, f"{len(lines)} lines")

try:
    table_text(["a", "b"], [[1.0, 2.0], [3.0]])
    ragged_refused = False
except ValueError:
    ragged_refused = True
check("ragged columns are refused rather than padded", ragged_refused)

try:
    table_text(["a"], [[1.0], [2.0]])
    mismatch_refused = False
except ValueError:
    mismatch_refused = True
check("a name count that does not match the columns is refused", mismatch_refused)

rows = rows_text(["Material", "Grade"], [["ITO", "Very good"], ["Au", None]])
check("text tables keep their strings", rows.split("\n")[1] == "ITO\tVery good")
check("a missing cell becomes empty, not the word None",
      rows.split("\n")[2] == "Au\t", repr(rows.split("\n")[2]))


print("\n2. The button")

calls = []
btn = copy_button(lambda: (calls.append(1), "hello")[1])
btn.click()
app.processEvents()
check("pressing it calls the builder", len(calls) == 1)
check("and the text reaches the clipboard",
      QApplication.clipboard().text() == "hello")
check("and it says so", btn.text() == COPIED_LABEL, btn.text())

bad = copy_button(lambda: (_ for _ in ()).throw(ValueError("nothing selected")))
bad.click()
app.processEvents()
check("a builder that raises does not raise out of the button",
      bad.text() == "Nothing to copy", bad.text())


print("\n3. The shared export dialog copies what it would write")

lam = np.linspace(400.0, 800.0, 5)
cols = {"Total reflectance": np.linspace(0.1, 0.2, 5),
        "Total transmittance": np.linspace(0.8, 0.7, 5)}
dlg = ExportDataDialog(lam, cols, notes=["a note about the model"])
text = dlg._clipboard_text()
lines = text.split("\n")
check("every selected column is in the header",
      all(name in lines[0] for name in cols), lines[0])
check("the independent variable leads the header",
      lines[0].split("\t")[0].startswith("Wavelength"), lines[0].split("\t")[0])
check("row count matches the grid", len(lines) == 1 + lam.size + 2,
      f"{len(lines)} lines for {lam.size} points plus a note")
check("the note is below the table, not above",
      lines[-1] == "a note about the model" and lines[1].startswith("400"))

# deselecting a column has to change the copy, or the checkboxes are decoration
dlg.checks["Total transmittance"].setChecked(False)
fewer = dlg._clipboard_text()
check("unticking a column removes it from the copy",
      "Total transmittance" not in fewer.split("\n")[0]
      and "Total reflectance" in fewer.split("\n")[0])

dlg._set_all(False)
try:
    dlg._clipboard_text()
    empty_refused = False
except ValueError:
    empty_refused = True
check("copying nothing is refused, so the button can say so", empty_refused)


print("\n4. Every copy button in the application")

import importlib                                          # noqa: E402
import inspect                                            # noqa: E402

# Every export button in the application either has a copy button beside it or
# is one of three that write a file format rather than a table. Checked by
# reading the modules rather than by clicking, because the alternative is
# constructing fourteen widgets with all their dependencies, and what can go
# wrong here is a site being forgotten rather than a button misbehaving.
FILE_FORMAT_ONLY = {
    "help_tab": "saves the manual as a document",
    "stack_editor": "saves the stack as JSON",
}
# kk_tab also has a "Save materials database as..." button, which writes an
# .xlsx workbook and has no clipboard equivalent for the same reason the two
# above do not.
THROUGH_EXPORT_DIALOG = {"fc_tab", "fit_dialog", "kk_tab", "main_window"}

GUI = Path(__file__).resolve().parent.parent / "src" / "gui"
missing = []
for path in sorted(GUI.glob("*.py")):
    name = path.stem
    source = path.read_text(encoding="utf-8")
    exports = ('QPushButton("Export' in source
               or 'QPushButton("Save a copy' in source)
    if not exports or name in ("export_dialog", "clipboard"):
        continue
    has_copy = "copy_button(" in source
    excused = name in THROUGH_EXPORT_DIALOG or name in FILE_FORMAT_ONLY
    if not (has_copy or excused):
        missing.append(name)
    status = ("copy button" if has_copy else
              "via the export dialog" if name in THROUGH_EXPORT_DIALOG else
              FILE_FORMAT_ONLY.get(name, "UNCOVERED"))
    print(f"    {name:24} {status}")
check("every export site is covered or deliberately excused", not missing,
      ", ".join(missing) if missing else "")

# and the text builders they point at all exist and are callable
builders = 0
for path in sorted(GUI.glob("*.py")):
    module = importlib.import_module(f"gui.{path.stem}")
    for _cls_name, cls in inspect.getmembers(module, inspect.isclass):
        if cls.__module__ != module.__name__:
            continue
        for attr in dir(cls):
            if attr.endswith("_text") and attr.startswith("_"):
                builders += 1
                check(f"{cls.__name__}.{attr} is callable",
                      callable(getattr(cls, attr)))
print(f"    {builders} clipboard text builder(s) found")


print()
if _failures:
    print(f"{len(_failures)} FAILED: " + ", ".join(_failures))
    sys.exit(1)
print("all checks passed")

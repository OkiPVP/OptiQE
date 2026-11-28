"""
Put a table on the clipboard, next to every button that writes one to a file.

Exporting to a file is the right thing when the numbers are going into a
script or an archive. It is the wrong thing when they are going into the
spreadsheet already open on the other monitor, which is what most of them are
for: save, find the file, open it, pick a delimiter, and the column that was
one click away has cost six. A copy button is that one click.

Two rules make the pasted block land correctly, and both were arrived at by
pasting into Excel, LibreOffice and Origin rather than by reasoning about it.

**Tabs, not commas.** Every spreadsheet splits a pasted block on tabs without
asking, and none of them splits on commas without an import dialog. The file
exports keep offering both, because a .csv is a file format; the clipboard has
one sensible answer.

**No comment lines above the header.** The file writes its provenance as
`# ...` lines, which a spreadsheet pastes into column A as text and which then
push every heading down a row. The same notes go on the clipboard *below* the
data, separated by a blank line, where they can be read and deleted without
disturbing the table. Nothing is lost and nothing has to be cleaned up before
the numbers are usable.

`copy_button` returns a button already wired to a callable that produces the
text. The callable is invoked at click time rather than at build time, so it
always copies what is on screen now.
"""

from __future__ import annotations

import numpy as np
from PySide6.QtWidgets import QApplication, QPushButton

#: What the button says before and after a click. The confirmation matters more
#: here than for most actions: a copy produces no window, no file and no sound,
#: so without it there is no way to tell a click that worked from one that
#: missed.
COPY_LABEL = "Copy"
COPIED_LABEL = "Copied"
CONFIRM_MS = 1200


def table_text(names, columns, notes=(), fmt: str = "%.6g") -> str:
    """One tab-separated block: a header row, the rows, then any notes.

    `columns` is a sequence of equal-length sequences, one per name. Ragged
    input raises rather than being padded, because a silently padded column is
    a wrong number in a spreadsheet.
    """
    names = list(names)
    arrays = [np.asarray(c, dtype=float).ravel() for c in columns]
    if len(names) != len(arrays):
        raise ValueError(f"{len(names)} names for {len(arrays)} columns")
    if arrays and len({a.size for a in arrays}) != 1:
        raise ValueError("columns have different lengths: "
                         + ", ".join(f"{n} {a.size}" for n, a in zip(names, arrays)))

    lines = ["\t".join(str(n) for n in names)]
    if arrays:
        for row in np.column_stack(arrays):
            lines.append("\t".join(fmt % v for v in row))
    if notes:
        lines.append("")
        lines.extend(str(n) for n in notes)
    return "\n".join(lines)


def rows_text(header, rows, notes=()) -> str:
    """The same, for a table of text rather than of numbers.

    Used by the result tables, where a cell can hold a grade, a material name
    or an em-space, and formatting it as a float would be nonsense.
    """
    lines = ["\t".join(str(h) for h in header)]
    for row in rows:
        lines.append("\t".join("" if c is None else str(c) for c in row))
    if notes:
        lines.append("")
        lines.extend(str(n) for n in notes)
    return "\n".join(lines)


def copy_text(text: str) -> None:
    QApplication.clipboard().setText(text or "")


def copy_button(text_fn, tooltip: str = "", label: str = COPY_LABEL) -> QPushButton:
    """A button that copies whatever `text_fn()` returns when it is pressed.

    Errors are swallowed into the button's own label rather than raised into a
    message box: this sits beside an export button, it is never the reason the
    user opened the window, and a modal complaining about a clipboard would be
    out of proportion to what was asked for.
    """
    button = QPushButton(label)
    button.setToolTip(tooltip or
                      "Copy this table to the clipboard, tab separated, ready "
                      "to paste into a spreadsheet.")

    def run():
        try:
            copy_text(text_fn())
        except Exception:
            _flash(button, "Nothing to copy", label)
            return
        _flash(button, COPIED_LABEL, label)

    button.clicked.connect(run)
    return button


def _flash(button: QPushButton, message: str, restore: str) -> None:
    from PySide6.QtCore import QTimer
    button.setText(message)
    QTimer.singleShot(CONFIRM_MS, lambda: button.setText(restore))

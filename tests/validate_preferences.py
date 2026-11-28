"""
The theme and text size are remembered, and only the user changes them.

Two properties, both reported as one complaint:

  1. a theme or text size chosen in the program is there the next time the
     program opens: written through at once, and read back at start
  2. nothing but the user writes to that store. The test suite drives the real
     main window through theme and text-size changes, and one pass of it had
     turned the user's dark theme light and normal text large. Tests now get a
     store of their own
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import PySide6.QtWidgets  # noqa: F401
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication

app = QApplication.instance() or QApplication([])

import tmm.version as version
from gui.main_window import MainWindow

_failures = []


def check(label, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {label:62} {detail}")
    if not ok:
        _failures.append(label)


USER = version._SETTINGS_APP_USER

print("the store")
check("a test runs in a store of its own", version.SETTINGS_APP != USER,
      repr(version.SETTINGS_APP))
check("and the user's store keeps its name, so nothing already saved is lost",
      USER == "TMM Optical Modeling Tool")

user = QSettings(version.SETTINGS_ORG, USER)
before = (user.value("theme"), user.value("font_size"))

# start the test store from a known state
QSettings(version.SETTINGS_ORG, version.SETTINGS_APP).clear()

print()
print("a change is remembered")
first = MainWindow()
first.editor.load_reference_stack()  # new windows start with Air alone (2026-11-20)
app.processEvents()
themes = [first.theme_combo.itemData(i) for i in range(first.theme_combo.count())]
sizes = [first.font_combo.itemData(i) for i in range(first.font_combo.count())]
theme = next(t for t in themes if t != first.theme_mode)
size = next(k for k in sizes if k != first.font_size)
first.theme_combo.setCurrentIndex(first.theme_combo.findData(theme))
first.font_combo.setCurrentIndex(first.font_combo.findData(size))
app.processEvents()

on_disk = QSettings(version.SETTINGS_ORG, version.SETTINGS_APP)
check("the chosen theme is on disk at once", on_disk.value("theme") == theme,
      f"{on_disk.value('theme')!r}")
check("and the chosen text size", on_disk.value("font_size") == size,
      f"{on_disk.value('font_size')!r}")
first.close()
first.deleteLater()
app.processEvents()

second = MainWindow()

second.editor.load_reference_stack()  # new windows start with Air alone (2026-11-20)
app.processEvents()
check("the next opening starts in that theme", second.theme_mode == theme,
      f"{second.theme_mode!r}")
check("and at that text size", second.font_size == size, f"{second.font_size!r}")
check("with the selectors showing them",
      second.theme_combo.currentData() == theme
      and second.font_combo.currentData() == size)

print()
print("the user's store")
after = (QSettings(version.SETTINGS_ORG, USER).value("theme"),
         QSettings(version.SETTINGS_ORG, USER).value("font_size"))
check("the user's theme and text size were not touched", after == before,
      f"{before} -> {after}")

QSettings(version.SETTINGS_ORG, version.SETTINGS_APP).clear()

print()
if _failures:
    print(f"{len(_failures)} FAILED: " + ", ".join(_failures))
    sys.exit(1)
print("all checks passed")

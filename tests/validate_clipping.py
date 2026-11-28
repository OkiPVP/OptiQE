"""
No label drawn narrower than its text.

Written 2026-11-28 after Herman found "Same material" drawn as "ame materia"
and the OK of an error box drawn as "O". The cause was one stylesheet rule:
`QPushButton:default` took 2 px more side padding than a plain button, and Qt
sizes a button before it becomes a dialog's default, so a default button lost
4 px and its centered label a letter at each end. Every dialog had one.

Nothing caught it because the suite runs on the offscreen platform, whose
fallback font measures text about twice as wide as Segoe UI: there every
button was roomy. This test therefore runs on the real Windows platform, with
every window kept off the screen (WA_DontShowOnScreen), and drives the whole of
tests/validate_dialogs.py, which opens every tab and dialog. Each time a window
is shown or hidden, every visible button, check box, label and tab in it is
compared with the width its text needs:

- buttons and check boxes: re-polished first, so a state the stylesheet
  styles differently (:default, :checked) is measured as it is drawn;
- labels without word wrap: their own size hint;
- tabs: their own size hint, which Qt takes in the bold font for the selected tab.

Skipped by design: the circled 'i' (a fixed circle) and labels that elide
themselves with an ellipsis (the toolbar's material count).

Usage:
    python tests/validate_clipping.py [size]
    size is a FONT_SIZES name of gui.theme (default: the normal size); run it
    at the largest too, where a label needs most room.
"""

import os
import sys
# Advanced mode, as in the other suite tests: without it the mode follows the
# Windows user's saved settings, and a clean clone starts in Basic.
os.environ.setdefault("OPTIQE_SETTINGS_SCOPE", "suite")
from pathlib import Path

if sys.platform == "win32":
    os.environ["QT_QPA_PLATFORM"] = "windows"
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from PySide6.QtCore import QEvent, QObject, Qt, QTimer  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QAbstractButton, QApplication, QLabel, QTabBar, QWidget,
)

SLACK = 1          # px of rounding allowed
findings = {}      # (window, kind, text) -> detail


def _title(w):
    win = w.window()
    return (win.windowTitle() or type(win).__name__)[:60]


def _add(w, kind, text, detail):
    findings.setdefault((_title(w), kind, text.strip()[:70]), detail)


def audit(root):
    if root is None:
        return
    try:
        widgets = [root] + root.findChildren(QWidget)
    except RuntimeError:
        return
    for w in widgets:
        try:
            if not w.isVisible():
                continue
            if w.property("infoDot"):           # a fixed circle around one 'i', by design
                continue
            if "Elided" in type(w).__name__:    # shortens itself with an ellipsis, by design
                continue
            if isinstance(w, QAbstractButton) and w.text().strip():
                style = w.style()
                style.unpolish(w)
                style.polish(w)
                need = w.sizeHint().width()
                if w.width() + SLACK < need:
                    _add(w, type(w).__name__, w.text(), f"{w.width()} px of {need}")
            elif isinstance(w, QLabel) and w.text().strip() and not w.wordWrap() \
                    and w.textFormat() != Qt.TextFormat.RichText and not w.pixmap().isNull() is False:
                if "<" in w.text():         # rich text decides its own width
                    continue
                need = w.sizeHint().width()
                if w.width() + SLACK < need and w.maximumWidth() >= need:
                    _add(w, "QLabel", w.text(), f"{w.width()} px of {need}")
            elif isinstance(w, QTabBar):
                # Qt sizes the selected tab with its own (bold) font, so the
                # tab's size hint is the measure.
                for i in range(w.count()):
                    text = w.tabText(i).replace("&", "")
                    if text and w.tabRect(i).width() + SLACK < w.tabSizeHint(i).width():
                        _add(w, "tab", text, f"{w.tabRect(i).width()} px of {w.tabSizeHint(i).width()}")
        except RuntimeError:
            continue


class Watcher(QObject):
    def eventFilter(self, obj, event):
        t = event.type()
        if isinstance(obj, QWidget) and obj.isWindow():
            if t == QEvent.Type.Polish or t == QEvent.Type.Show:
                obj.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
            if t == QEvent.Type.Show:
                QTimer.singleShot(0, lambda o=obj: audit(o))
            elif t == QEvent.Type.Hide:
                audit(obj)
        return False


def main():
    import validate_dialogs

    size = sys.argv[1] if len(sys.argv) > 1 else None
    sys.argv = sys.argv[:1]              # validate_dialogs reads argv[1] as a log folder
    if size:
        import gui.theme as theme

        base_apply = theme.apply_theme
        points = theme.point_size_for(size)

        def apply_at_size(app, mode="light", point_size=None):
            base_apply(app, mode, point_size=points)
        theme.apply_theme = apply_at_size
        validate_dialogs.apply_theme = apply_at_size
        print(f"  text size {size}: {points} pt")

    app = QApplication.instance() or QApplication(sys.argv)
    watcher = Watcher(app)
    app.installEventFilter(watcher)
    if app.platformName() != "windows":
        print(f"  SKIP  platform is {app.platformName()}: text widths are only real on Windows")
        return 0
    rc = validate_dialogs.main()
    print()
    if rc:
        print("  NOTE  validate_dialogs itself failed; the clipping result below still stands")
    for (win, kind, text), detail in sorted(findings.items()):
        print(f"  FAIL  [{win}] {kind} '{text}': {detail}")
    if findings:
        print(f"\n{len(findings)} CLIPPED LABEL(S)")
        return 1
    print("ALL CHECKS PASSED (no clipped label)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

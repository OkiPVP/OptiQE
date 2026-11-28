"""
Startup dialog: detects the screen resolution and asks the user which window
size they prefer, so the main window and any dialogs it opens (fit dialog,
etc.) start at a sensible size instead of a fixed pixel size that's too big
for a laptop screen or too small for a large monitor.
"""

from __future__ import annotations

from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QRadioButton,
    QButtonGroup, QPushButton, QApplication,
)

# fraction of the available screen geometry each preset uses
PRESETS = {
    "Compact": 0.65,
    "Standard": 0.80,
    "Large": 0.92,
}


class ResolutionChoiceDialog(QDialog):
    def __init__(self, screen_width: int, screen_height: int, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Window size")
        self.chosen_scale = PRESETS["Standard"]

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(f"Detected screen resolution: {screen_width} x {screen_height}"))
        layout.addWidget(QLabel("Choose a window size (you can still resize/maximize any window later):"))

        self.group = QButtonGroup(self)
        for name, frac in PRESETS.items():
            w, h = int(screen_width * frac), int(screen_height * frac)
            rb = QRadioButton(f"{name}  ({w} x {h}, {int(frac*100)}% of screen)")
            rb.setProperty("scale", frac)
            if name == "Standard":
                rb.setChecked(True)
            self.group.addButton(rb)
            layout.addWidget(rb)

        btn_row = QHBoxLayout()
        ok_btn = QPushButton("Continue")
        ok_btn.clicked.connect(self._accept)
        btn_row.addWidget(ok_btn)
        layout.addLayout(btn_row)

    def _accept(self):
        checked = self.group.checkedButton()
        if checked is not None:
            self.chosen_scale = checked.property("scale")
        self.accept()

    @staticmethod
    def ask() -> tuple[float, int, int]:
        """Shows the dialog (if a screen can be detected) and returns
        (scale_fraction, screen_width, screen_height)."""
        screen = QApplication.primaryScreen()
        geo = screen.availableGeometry() if screen else None
        if geo is None:
            return PRESETS["Standard"], 1280, 800
        dlg = ResolutionChoiceDialog(geo.width(), geo.height())
        dlg.exec()
        return dlg.chosen_scale, geo.width(), geo.height()

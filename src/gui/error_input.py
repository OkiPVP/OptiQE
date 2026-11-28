"""
The two numbers that state how well a measured spectrum is known.

"± p % + a pp": a relative error in percent of the reading, and an absolute floor
in percentage points. The floor is the one people leave out and the one that
matters most, because without it a reading near zero is claimed as exact and
carries almost unlimited weight in a fit. Both at zero means "not stated", and a
fit given no errors is exactly the unweighted fit it always was.

Stored as tmm.measurement_error.MeasurementError, with the floor as a fraction:
0.5 pp here is 0.005 there, since every spectrum is a fraction inside the tool.
"""

from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QDoubleSpinBox, QHBoxLayout, QLabel, QWidget

from tmm.measurement_error import MeasurementError

from .notation import set_tip

#: Everything a spin box needs around its digits: the stepper column, the
#: padding and the border. The same figure the stack table uses, for the same
#: reason: a fixed pixel width that fits one font clips the next.
SPIN_CHROME = 32

#: The floor is capped well short of 100 pp. A reflectance known only to within
#: twenty percentage points is not a measurement worth fitting, and the cap is
#: what the field is sized for.
MAX_FLOOR_PP = 20.0


class ErrorInput(QWidget):
    """'± [p] % + [a] pp' for one measured quantity."""

    changed = Signal()

    def __init__(self, quantity: str, parent=None, label: str | None = None):
        super().__init__(parent)
        self.quantity = quantity
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(3)

        if label:
            layout.addWidget(QLabel(label))
        layout.addWidget(QLabel("±"))
        self.percent = QDoubleSpinBox()
        self.percent.setRange(0.0, 100.0)
        self.percent.setDecimals(1)
        self.percent.setSingleStep(0.5)
        self.percent.setSuffix(" %")
        layout.addWidget(self.percent)
        layout.addWidget(QLabel("+"))
        self.floor = QDoubleSpinBox()
        self.floor.setRange(0.0, MAX_FLOOR_PP)
        self.floor.setDecimals(2)
        self.floor.setSingleStep(0.1)
        self.floor.setSuffix(" pp")
        layout.addWidget(self.floor)
        self._size_fields()

        tip = (f"Measurement error of {quantity}, used to weight the fit: "
               f"σ = √((p·{quantity}/100)² + a²).<br><br>"
               f"<b>%</b> is relative, a fraction of the reading. "
               f"<b>pp</b> is an absolute floor in percentage points, so 0.5 pp "
               f"means ±0.005 on a reading of 0 to 1. Set the floor: without it a "
               f"reading near zero is treated as exact and dominates the fit.<br><br>"
               f"Both at zero leaves {quantity} unweighted, which is the fit as it "
               f"was before errors could be entered.")
        for widget in (self.percent, self.floor):
            set_tip(widget, tip)
            widget.valueChanged.connect(self.changed)

    def _size_fields(self) -> None:
        """Width each field needs for the widest value it can hold, measured."""
        from PySide6.QtGui import QFontMetrics
        for spin, widest in ((self.percent, "100.0 %"),
                             (self.floor, f"{MAX_FLOOR_PP:.2f} pp")):
            width = QFontMetrics(spin.font()).horizontalAdvance(widest) + SPIN_CHROME
            spin.setMinimumWidth(width)
            spin.setMaximumWidth(width)

    def changeEvent(self, event):
        # re-measure when the text size changes, as the rest of the tool does
        from PySide6.QtCore import QEvent
        if event.type() == QEvent.Type.FontChange:
            self._size_fields()
        super().changeEvent(event)

    def error(self) -> MeasurementError:
        return MeasurementError(percent=float(self.percent.value()),
                                floor=float(self.floor.value()) / 100.0)

    def set_error(self, error: MeasurementError | None) -> None:
        error = error or MeasurementError()
        for widget, value in ((self.percent, error.percent),
                              (self.floor, 100.0 * error.floor)):
            widget.blockSignals(True)
            widget.setValue(float(value))
            widget.blockSignals(False)
        self.changed.emit()

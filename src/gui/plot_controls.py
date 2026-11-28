"""
Controls that sit under a figure and decide what it draws.

Two of them, both answering complaints that the figures decided for you.

A stack with five curves on one axes is unreadable when only two are wanted, and
until now the only way to see R against its measurement was to look past T, the
absorptance and both front-stack curves. The visibility bar turns each off
without recomputing anything: the curves are already drawn, and hiding one is a
property change and a redraw.

The generation profile picked five wavelengths evenly across the computed range
and offered no say in it. Evenly spaced is a reasonable default and almost never
the set anyone wants, because the interesting positions are the absorption edge,
a peak in the interference fringes, and whatever the measurement was taken at.
The picker keeps the default and lets every one of them be moved.
"""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox, QDoubleSpinBox, QLabel, QPushButton, QSizePolicy, QWidget,
)

from .flow_layout import flow_strip
from .notation import SymbolLabel
from .theme import muted


def _caption(text: str) -> QLabel:
    """
    A muted label that yields rather than dictating the width of its row.

    Preferred rather than Fixed, and with a small minimum, because these rows sit
    in the right half of a splitter: a caption that refuses to shrink sets a floor
    for the whole pane, and the pane's floor is what stops the splitter moving.
    """
    label = QLabel(text)
    label.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
    label.setMinimumWidth(0)
    muted(label)
    return label


class CurveVisibilityBar(QWidget):
    """
    A checkbox per labeled curve on an axes.

    Rebuilt from the axes each time the figure is replotted, because a compute
    can add or remove curves: the front-stack pair only exists when the absorber
    is not the front layer, and the measured overlays only when a measurement is
    attached. Boxes the user has already unticked stay unticked across a
    replot, since a curve hidden on purpose should not come back on its own.
    """

    def __init__(self, canvas, axes, parent=None):
        super().__init__(parent)
        self.canvas = canvas
        self.axes = axes
        self._hidden: set[str] = set()
        self._boxes: dict[str, QCheckBox] = {}
        self._names: dict = {}

        # A wrapping layout, not a box: a box's minimum width is the sum of its
        # children and it cannot give that up, which is what pinned the right
        # half of the splitter open and froze the handle. See flow_layout.
        self._row = flow_strip(self, margin=2, hspace=6, vspace=2)
        self._caption = _caption("Show")
        self._row.addWidget(self._caption)
        # Hidden until there is something to show. A bare "Show" over an empty
        # figure is a caption for a list of nothing: it labels a control that
        # does not exist yet, and on a freshly opened window it appeared under
        # every plot at once. refresh() brings the strip back the moment a
        # compute puts curves on the axes.
        self.setVisible(False)

    def refresh(self):
        """Rebuild the boxes from whatever the axes now holds."""
        for widget in list(self._boxes.values()) + list(self._names.values()):
            self._row.removeWidget(widget)
            widget.deleteLater()
        self._boxes.clear()
        self._names.clear()

        for line in self.axes.get_lines():
            label = line.get_label()
            if not label or label.startswith("_"):
                continue
            # The tick and its name are two widgets, because a QCheckBox draws
            # its text as plain text and these names carry subscripts: Rtotal
            # is R with a subscript on the figure and would be "Rtotal" here.
            # SymbolLabel renders the same plain name as rich text, so the box
            # and the legend key agree.
            box = QCheckBox()
            box.setChecked(label not in self._hidden)
            name = SymbolLabel(label)
            for widget in (box, name):
                widget.setToolTip("Show or hide this curve")
            box.toggled.connect(lambda on, key=label: self._set(key, on))
            # No click handler on the label. Replacing its mousePressEvent binds
            # the checkbox into the label's Python attributes, and these widgets
            # are torn down and rebuilt on every recompute: the pair outlived
            # their C++ objects and Qt came back to a deleted one, which is an
            # access violation rather than an exception. The tick is the target.
            self._row.addWidget(box)
            self._row.addWidget(name)
            self._boxes[label] = box
            self._names[label] = name
        # Same rule on every rebuild, not only at construction: a stack whose
        # curves all disappear should take its caption with them.
        self.setVisible(bool(self._boxes))
        self._apply()

    def _set(self, label: str, on: bool):
        if on:
            self._hidden.discard(label)
        else:
            self._hidden.add(label)
        self._apply()

    def _apply(self):
        for line in self.axes.get_lines():
            label = line.get_label()
            if label and not label.startswith("_"):
                line.set_visible(label not in self._hidden)
        # the legend is rebuilt from the visible curves, so a hidden one leaves
        # no key behind claiming it is there
        rebuild = getattr(self.axes, "_optiqe_rebuild_legend", None)
        if rebuild is not None:
            rebuild()
        self.canvas.draw_idle()


class WavelengthPicker(QWidget):
    """
    Which wavelengths the generation profile is drawn at.

    Six slots, each a checkbox and a value. Five are filled evenly across the
    computed range the first time a result appears, which is what the figure
    used to do on its own; after that they are the user's, and a recompute
    leaves them alone unless the range no longer contains them. Reset puts the
    even spread back.
    """

    changed = Signal()
    SLOTS = 6

    def __init__(self, parent=None):
        super().__init__(parent)
        self._filled = False
        self.boxes: list[QCheckBox] = []
        self.spins: list[QDoubleSpinBox] = []

        row = flow_strip(self, margin=2, hspace=6, vspace=2)
        row.addWidget(_caption("Wavelengths (nm)"))
        for i in range(self.SLOTS):
            box = QCheckBox()
            box.setChecked(i < 5)
            box.setToolTip("Draw the profile at this wavelength")
            spin = QDoubleSpinBox()
            # The range decides the box's *minimum* size hint, because Qt sizes it
            # to hold the widest value it could ever show. At 1 to 100000 that
            # hint was 142 px, and setMaximumWidth caps the maximum rather than
            # the minimum, so six of them nailed this row to a 973 px floor. That
            # floor became the right pane's, and then the whole window's, which is
            # how a 1366 px screen ended up unable to show the left panel or move
            # the splitter. A wavelength never needs five digits.
            spin.setRange(100.0, 9999.0)
            spin.setDecimals(0)
            spin.setSingleStep(10.0)
            spin.setMinimumWidth(52)
            spin.setMaximumWidth(66)
            spin.setToolTip("The nearest computed wavelength to this one is used")
            box.toggled.connect(self._emit)
            spin.valueChanged.connect(self._emit)
            row.addWidget(box)
            row.addWidget(spin)
            self.boxes.append(box)
            self.spins.append(spin)
        self.reset_btn = QPushButton("Reset")
        self.reset_btn.setToolTip("Spread the wavelengths evenly across the "
                                  "computed range again")
        self.reset_btn.clicked.connect(self._reset_clicked)
        row.addWidget(self.reset_btn)

    def _emit(self, *_):
        self.changed.emit()

    def _reset_clicked(self):
        self.spread(self._lo, self._hi, force=True)
        self.changed.emit()

    _lo, _hi = 325.0, 850.0

    def spread(self, lo: float, hi: float, force: bool = False):
        """
        Fill the slots evenly across `lo` to `hi`.

        Only the first time, unless forced or the values on screen no longer sit
        in the range: a recompute over the same band must not throw away a
        wavelength the user typed, and one over a different band must not leave
        the profile pinned outside it.
        """
        self._lo, self._hi = float(lo), float(hi)
        for spin in self.spins:
            spin.setRange(float(lo), float(hi))
        stale = any(not (lo <= s.value() <= hi) for s in self.spins)
        if not (force or stale or not self._filled):
            return
        self._filled = True
        # The five that are ticked span the whole range, which is what the
        # figure did before there were any controls. Spreading all six over it
        # and leaving the last unticked would have quietly dropped the red end,
        # and the red end is where the absorption edge is.
        #
        # The spare goes between the last two, not at the midpoint: the midpoint
        # of an odd spread is one of the five already, so ticking the spare
        # added nothing at all. Between the last two it lands near the band edge
        # of a typical absorber, which is where a sixth curve is worth having.
        ticked = list(np.linspace(lo, hi, self.SLOTS - 1))
        values = ticked + [0.5 * (ticked[-2] + ticked[-1])]
        for spin, value in zip(self.spins, values):
            spin.blockSignals(True)
            spin.setValue(float(value))
            spin.blockSignals(False)

    def values(self) -> list[float]:
        """The ticked wavelengths, in order, deduplicated."""
        out = []
        for box, spin in zip(self.boxes, self.spins):
            if box.isChecked() and spin.value() not in out:
                out.append(float(spin.value()))
        return sorted(out)

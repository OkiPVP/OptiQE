"""
Plot the optical constants of several materials against each other.

Why this exists
---------------
The Sources dialog says where each column came from and how good it is, in
words: Consistent, Floor, 2.4 decades. Those verdicts are computed from the
numbers and they are honest, but a grade is a summary and a summary cannot show
where two datasets part company. Two methylammonium lead iodides can both pass
Kramers-Kronig and still differ by 8% in the photocurrent they predict, and the
reason is visible in one glance at the curves and invisible in the table.

So the table gets a checkbox on every row and this window draws what is ticked.

Two things about how it is drawn
--------------------------------
**n and k share one wavelength axis, stacked.** They are two halves of one
complex quantity and the interesting questions are about where a feature in k
sits relative to a feature in n. Side by side, the eye has to carry a position
across the page; stacked with a shared abscissa, the comparison is vertical and
free.

**k is logarithmic.** This is the whole point of plotting it. On a linear axis
every extinction coefficient below about 0.01 is indistinguishable from zero and
from every other value below 0.01, which is exactly the range where datasets
disagree and where the sub-gap grade lives. A dataset whose absorption floors at
1e-3 and one that falls cleanly through 1e-6 look identical on a linear axis and
could not look more different on a log one. Values at or below zero cannot be
drawn on a log axis at all, and rather than dropping them silently the count is
reported under the plot, because a k of exactly zero is a statement about the
data that the reader should see.
"""

from __future__ import annotations

import numpy as np

from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication, QDialog, QHBoxLayout, QLabel, QPushButton, QVBoxLayout,
)

from .theme import muted, remember_legend, series_style

#: Below this, a k is drawn at the floor rather than dropped. Chosen because the
#: sub-gap grade stops counting decades at six and no measurement in this
#: library resolves anything smaller.
K_FLOOR = 1e-8


class NkPlotDialog(QDialog):
    """n and k of the selected materials, on a shared wavelength axis."""

    def __init__(self, db, names, parent=None, curves=None, add_fn=None):
        """curves: [(name, lam, n, k)] to draw instead of reading `names` from
        the database (an import not yet added). add_fn: called by "Add to
        current database"; the button is shown only when it is given."""
        super().__init__(parent)
        self._given = curves
        self._add_fn = add_fn
        self.setWindowTitle("Optical constants: " + ", ".join(names[:3])
                            + (f" and {len(names) - 3} more" if len(names) > 3 else ""))
        self.db = db
        self.names = list(names)
        self.resize(920, 720)

        layout = QVBoxLayout(self)

        # The buttons sit above the figure (5.4.15): at the bottom they were
        # below the fold on a laptop screen once the window was taller than it.
        row = QHBoxLayout()
        self.add_btn = None
        if add_fn is not None:
            self.add_btn = QPushButton("Add to current database")
            self.add_btn.setToolTip("Register this n,k as a material of the loaded "
                                    "database, usable as a layer at once. Save the "
                                    "database or the session to keep it.")
            self.add_btn.clicked.connect(self._add)
            row.addWidget(self.add_btn)
        self.copy_btn = QPushButton("Copy data")
        self.copy_btn.setToolTip(
            "Copy every plotted curve to the clipboard as a tab separated "
            "table, one wavelength column and an n and a k column per material.")
        self.copy_btn.clicked.connect(self._copy)
        row.addWidget(self.copy_btn)
        row.addStretch(1)
        close = QPushButton("Close")
        close.clicked.connect(self.accept)
        row.addWidget(close)
        layout.addLayout(row)

        # Readout of the curves under the pointer (2026-10-26): the wavelength
        # and n or k of every material, whichever panel the pointer is over.
        self.readout = QLabel("Point at a plot to read λ and n or k.")
        self.readout.setTextFormat(Qt.TextFormat.PlainText)
        self.readout.setWordWrap(True)
        layout.addWidget(self.readout)

        fig = Figure(figsize=(7.5, 6.4), layout="constrained")
        self.canvas = FigureCanvasQTAgg(fig)
        self.canvas.setParent(self)
        # sharex is the point of the layout: one wavelength, two quantities.
        self.ax_n = fig.add_subplot(211)
        self.ax_k = fig.add_subplot(212, sharex=self.ax_n)
        layout.addWidget(self.canvas, 1)
        self.canvas.mpl_connect("motion_notify_event", self._on_hover)
        self.canvas.mpl_connect("axes_leave_event", lambda e: self._on_hover(None))
        self._marks = []

        self.foot = QLabel()
        self.foot.setWordWrap(True)
        muted(self.foot)
        layout.addWidget(self.foot)

        self._draw()

    # -- data ---------------------------------------------------------------

    def _add(self):
        message = self._add_fn()
        if message:
            self.foot.setText(message)
            self.add_btn.setEnabled(False)
            self.add_btn.setText("Added")

    def _curves(self):
        """(name, lam, n, k) for each selected material, over its own range."""
        if self._given is not None:
            return list(self._given)
        out = []
        for name in self.names:
            try:
                lo, hi = self.db.coverage_nm(name)
                lam = self.db.wavelength[(self.db.wavelength >= lo)
                                         & (self.db.wavelength <= hi)]
                if lam.size < 2:
                    continue
                nk = self.db.nk(name, lam)
            except Exception:
                continue
            out.append((name, lam, nk.real, nk.imag))
        return out

    def _draw(self):
        curves = self._curves()
        self._curves_cache = curves
        self.ax_n.clear()
        self.ax_k.clear()
        if not curves:
            self.foot.setText("None of the selected materials could be read.")
            self.canvas.draw_idle()
            return

        nonpositive = 0
        for i, (name, lam, n, k) in enumerate(curves):
            style = series_style(i)
            self.ax_n.plot(lam, n, label=name, **style)
            bad = ~(k > 0)
            nonpositive += int(np.count_nonzero(bad))
            self.ax_k.plot(lam, np.where(bad, K_FLOOR, k), label=name, **style)

        self.ax_n.set_ylabel("n")
        self.ax_k.set_ylabel("k")
        self.ax_k.set_xlabel("Wavelength (nm)")
        self.ax_k.set_yscale("log")
        for ax in (self.ax_n, self.ax_k):
            ax.grid(True, alpha=0.3)
        # The tick labels on the upper axes are redundant with the lower ones
        # and steal a line of height from a figure that needs it.
        self.ax_n.tick_params(labelbottom=False)
        # Inside the axes, not beside them. Material names in this library run
        # to forty characters and a legend placed outside took the whole figure
        # width, collapsing the axes to nothing and defeating constrained
        # layout. Inside, a long name costs the plot some space but never all
        # of it, and the reader can still see every curve.
        # ncol is passed as None on purpose. remember_legend turns any truthy
        # ncol into "one row, one column per curve", which is right for the
        # two- and three-curve figures in the main window and wrong here: five
        # forty-character names in one row run off the side of the page. None
        # is dropped before the call and matplotlib stacks them instead.
        remember_legend(self.ax_n, fontsize=7, ncol=None, loc="best",
                        framealpha=0.85)

        spans = ", ".join(f"{name} {lam.min():.0f}-{lam.max():.0f} nm"
                          for name, lam, _, _ in curves)
        note = (f"{len(curves)} material(s), each over its own measured range: "
                f"{spans}. The extinction coefficient is logarithmic, which is "
                f"the only scale on which a dataset that falls cleanly through "
                f"1e-6 looks different from one that floors at 1e-3.")
        if nonpositive:
            note += (f" {nonpositive} point(s) have k at or below zero and "
                     f"cannot be drawn on a log axis; they are shown at the "
                     f"bottom of it, at {K_FLOOR:g}.")
        self.foot.setText(note)
        self.canvas.draw_idle()

    # -- readout ------------------------------------------------------------

    def readout_text(self, lam: float, quantity: str) -> str:
        """'λ = 612 nm  n: A 2.451 | B 2.310', each material inside its own range."""
        parts = []
        for name, wl, n, k in self._curves_cache:
            if wl.min() <= lam <= wl.max():
                v = np.interp(lam, wl, n if quantity == "n" else k)
                parts.append(f"{name} {v:.4g}" if quantity == "n" else f"{name} {v:.3e}")
            else:
                parts.append(f"{name} (no data)")
        return f"λ = {lam:.0f} nm   {quantity}:  " + "  |  ".join(parts)

    def _on_hover(self, event):
        for line in self._marks:
            line.remove()
        self._marks = []
        ax = getattr(event, "inaxes", None)
        if event is None or ax not in (self.ax_n, self.ax_k) or event.xdata is None:
            self.canvas.unsetCursor()
            self.canvas.draw_idle()
            return
        self.canvas.setCursor(Qt.CursorShape.CrossCursor)
        lam = float(event.xdata)
        self.readout.setText(self.readout_text(lam, "n" if ax is self.ax_n else "k"))
        for a in (self.ax_n, self.ax_k):
            self._marks.append(a.axvline(lam, color="0.5", lw=0.8, ls=":"))
        self.canvas.draw_idle()

    # -- clipboard ----------------------------------------------------------

    def _copy(self):
        curves = self._curves()
        if not curves:
            return
        # One shared wavelength column, so the paste lines up in a spreadsheet.
        # Every material is interpolated onto the union of the grids it already
        # sits on, which is a no-op inside its own range and leaves blanks
        # outside it rather than inventing an extrapolation.
        grid = np.unique(np.concatenate([lam for _, lam, _, _ in curves]))
        head = ["wavelength_nm"]
        cols = [grid]
        for name, lam, n, k in curves:
            head += [f"{name} n", f"{name} k"]
            inside = (grid >= lam.min()) & (grid <= lam.max())
            for values in (n, k):
                col = np.full(grid.size, np.nan)
                col[inside] = np.interp(grid[inside], lam, values)
                cols.append(col)
        lines = ["\t".join(head)]
        for r in range(grid.size):
            lines.append("\t".join(
                "" if (isinstance(c[r], float) and not np.isfinite(c[r]))
                else f"{c[r]:.6g}" for c in cols))
        QApplication.clipboard().setText("\n".join(lines))
        self.foot.setText(f"Copied {grid.size} rows for {len(curves)} "
                          f"material(s) to the clipboard.")

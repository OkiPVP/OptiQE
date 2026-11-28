"""Matplotlib canvas widgets embedded in the PyQt GUI."""

from __future__ import annotations

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT
from matplotlib.figure import Figure
from PySide6.QtWidgets import QVBoxLayout, QWidget

from .i18n import chart_font, tr_chart
from .notation import (MPL_ALPHA, MPL_ALPHA_INV, MPL_APAR, MPL_CM_1, MPL_FC0,
                       MPL_FPATH, MPL_MEAN_FC, MPL_MEAN_X, mathify)
from .theme import (
    IBM_BLUE, IBM_GOLD, IBM_MAGENTA, IBM_ORANGE, IBM_PURPLE,
    apply_plot_style, marker_color, remember_legend, role_line, series_color,
    series_marker, series_style,
)

# Named roles rather than raw colors, so every figure in the application uses
# the same color for the same quantity, and all of them come from the IBM
# sequence rather than matplotlib's defaults.
C_R = IBM_BLUE        # reflectance
C_T = IBM_ORANGE      # transmittance
C_A = IBM_PURPLE      # absorptance
C_ERR = IBM_MAGENTA   # residuals, energy-check, anything that flags a problem
C_ALT = IBM_GOLD
C_MUTED = "#8A8F97"

# --- axis text that follows the interface language ---------------------------
#
# A figure's labels are written when it is drawn, so switching language left
# every plot in the language it had been drawn in while the menus around it
# changed. Storing the English source on the axes means the text can be put
# back through the catalog without recomputing anything: `relabel_figures`
# walks the open canvases after a language change and re-applies it.
#
# Symbols are not translated and are not stored here: alpha, IQE, n, k, R and T
# are the same in every language, which is why the labels that are only a symbol
# still go through set_xlabel directly.


def label_axes(ax, *, xlabel=None, ylabel=None, title=None, fmt=None, **kw):
    """Set axis text from its English source, remembering the source.

    kw is passed to set_title, which is the only one of the three that takes
    styling here (fontsize on the crowded panels).
    """
    store = getattr(ax, "_i18n_text", None)
    if store is None:
        store = {}
        ax._i18n_text = store
    for key, value in (("xlabel", xlabel), ("ylabel", ylabel), ("title", title)):
        if value is not None:
            store[key] = value
    if fmt is not None:
        store["fmt"] = dict(fmt)
    if kw:
        store["title_kw"] = dict(kw)
    _apply_axis_text(ax)


def _apply_axis_text(ax) -> None:
    store = getattr(ax, "_i18n_text", None)
    if not store:
        return
    fmt = store.get("fmt")

    def rendered(key):
        text = tr_chart(store[key])
        return text.format(**fmt) if fmt else text

    if "xlabel" in store:
        ax.set_xlabel(rendered("xlabel"))
    if "ylabel" in store:
        ax.set_ylabel(rendered("ylabel"))
    if "title" in store:
        ax.set_title(rendered("title"), **store.get("title_kw", {}))
    # matplotlib's own font has no CJK glyphs and draws a box per character
    # without raising, so the three labels are given a fallback stack: the
    # system font sets the words, matplotlib's sets the symbols and digits it
    # carries and the CJK font does not.
    family = chart_font()
    if family:
        for artist in (ax.xaxis.label, ax.yaxis.label, ax.title):
            try:
                artist.set_fontfamily([family, "DejaVu Sans"])
            except Exception:
                pass


def relabel_figures(root) -> int:
    """Re-apply every stored axis label under `root` in the current language.

    Returns the number of axes touched, which is what the status line reports.
    """
    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as _Canvas

    count = 0
    canvases = root.findChildren(_Canvas) if hasattr(root, "findChildren") else []
    for canvas in canvases:
        figure = getattr(canvas, "figure", None)
        if figure is None:
            continue
        touched = False
        for ax in figure.get_axes():
            if getattr(ax, "_i18n_text", None):
                _apply_axis_text(ax)
                count += 1
                touched = True
        if touched:
            canvas.draw_idle()
    return count


# at import, not from main(), so a canvas built by a script or a test
# comes out looking the same as one built by the application
apply_plot_style()


def _merge_spans(spans, gap=0.0):
    """
    Union of a list of (lo, hi) intervals, sorted and coalesced.

    Drawing translucent bands one per device would stack their alphas wherever
    two devices flag the same region, so the union is taken first and each
    resulting interval drawn once.
    """
    out = []
    for lo, hi in sorted(spans):
        if out and lo <= out[-1][1] + gap:
            out[-1][1] = max(out[-1][1], hi)
        else:
            out.append([lo, hi])
    return [(lo, hi) for lo, hi in out]


def placeholder(ax, message: str) -> None:
    """
    Say what this panel is waiting for, instead of drawing empty axes.

    A figure that opens on a bare frame from 0.0 to 1.0 says nothing: the
    numbers on it are matplotlib's defaults and mean nothing about this
    application, and a reader has to work out for themselves whether the panel
    is empty because there is no data or because the data is all zero. One line
    of gray text answers that, and the ticks come off, because there is nothing
    for them to be ticks of.
    """
    ax.clear()
    ax.text(0.5, 0.5, message, ha="center", va="center",
            transform=ax.transAxes, color=C_MUTED, fontsize=8.5)
    ax.set_xticks([])
    ax.set_yticks([])


def _halo(ax, lw: float):
    """
    A fitted line drawn over a thin band of the panel's own background.

    The fits used to be the same hue as their points at the same weight, and
    over a cloud of points the line was the hardest thing on the panel to see,
    although it is the thing the panel reports (5.4.3). The halo separates it
    from the points under it without a second color.
    """
    import matplotlib.patheffects as pe
    return [pe.Stroke(linewidth=lw + 2.8, foreground=ax.get_facecolor()), pe.Normal()]


def _rmse_pp(measured, model) -> float:
    """Root-mean-square of model - measured, in percentage points."""
    m = np.asarray(measured, dtype=float)
    f = np.asarray(model, dtype=float)
    ok = np.isfinite(m) & np.isfinite(f)
    return float(np.sqrt(np.mean((f[ok] - m[ok]) ** 2)) * 100.0) if ok.any() else float("nan")


class PlotPanel(QWidget):
    """
    A canvas with a navigation toolbar above it.

    The toolbar is what makes a plot in this application inspectable: the
    magnifier draws a rectangle to zoom into, the crossed arrows pan, the house
    returns to the original view, and the disk saves the figure at publication
    resolution. Before this the figures were fixed pictures, and reading a
    crowded region meant exporting the numbers and plotting them elsewhere.

    Zoom deliberately lives here and not on the mouse wheel. These plots sit at
    the bottom of tall scrolling pages, and a canvas that answered the wheel
    would trap the scroll exactly where the user is trying to get past it.

    Wraps rather than subclasses the canvas, so the existing plot classes are
    untouched and any of them can be given a toolbar by construction.
    """

    # matplotlib's default toolbar also carries Subplots and Customize, which open
    # its own configuration dialogs. Those set margins and line styles that this
    # application decides itself, in a window that looks nothing like the rest of
    # it, so they are dropped. What is left is navigation and export.
    KEEP_TOOLS = ("Home", "Back", "Forward", "Pan", "Zoom", "Save")

    def __init__(self, canvas_class, parent=None, **kwargs):
        super().__init__(parent)
        self.canvas = canvas_class(**kwargs)
        self.toolbar = NavigationToolbar2QT(self.canvas, self)
        self.toolbar.setIconSize(self.toolbar.iconSize() * 0.8)
        for action in self.toolbar.actions():
            if action.text() and action.text() not in self.KEEP_TOOLS:
                action.setVisible(False)
        _tip = {
            "Zoom": "Zoom to a rectangle: drag a box over the region to enlarge. "
                    "Right-drag zooms back out.",
            "Pan": "Drag to move the view, right-drag to stretch an axis.",
            "Home": "Back to the full view.",
            "Save": "Save this figure as PNG, PDF or SVG at publication resolution.",
        }
        for action in self.toolbar.actions():
            if action.text() in _tip:
                action.setToolTip(_tip[action.text()])
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        layout.addWidget(self.toolbar)
        layout.addWidget(self.canvas, stretch=1)

    def plot(self, *args, **kwargs):
        """Forwarded, so a PlotPanel is a drop-in for the canvas it wraps."""
        result = self.canvas.plot(*args, **kwargs)
        # a new dataset invalidates the old zoom history, which would otherwise
        # send the Home button back to the limits of a previous device
        self.toolbar.update()
        return result

    def __getattr__(self, name):
        # ax_strong, figure, grab and the rest still reach the canvas
        return getattr(self.canvas, name)


class RTAPlot(FigureCanvasQTAgg):
    """
    R, T and A against wavelength.

    The energy-conservation error used to share this figure as a second
    subplot. It is its own canvas now, so the control strip that decides which
    of these curves are drawn can sit directly under the curves it acts on
    rather than below a second plot it has nothing to do with. The two are no
    longer linked by a shared x axis; they are given the same limits instead,
    which is what the link was doing for figures that carry no zoom toolbar.
    """

    def __init__(self, parent=None, figsize=(6, 3.6)):
        # Constrained rather than tight layout, because the legend sits outside
        # the axes and tight_layout does not reserve room for an artist placed
        # there: it would be drawn over the figure's top edge or clipped away.
        fig = Figure(figsize=figsize, layout="constrained")
        super().__init__(fig)
        self.setParent(parent)
        self.ax_main = fig.add_subplot(111)
        placeholder(self.ax_main, "R, T and A appear here after Compute R / T / A")

    def plot(self, lam, R, T, A, Rexp=None, Texp=None, extra_curves=None):
        self.ax_main.clear()

        # "(model)" on three of these was saying the obvious three times over,
        # and the labels have to be short now that they share one row.
        self.ax_main.plot(lam, R, label="Rtotal", **role_line("R"))
        self.ax_main.plot(lam, T, label="Ttotal", **role_line("T"))
        self.ax_main.plot(lam, A, label="Atotal", **role_line("A"))
        if Rexp is not None:
            self.ax_main.plot(Rexp[0], Rexp[1], "o", ms=2, color=C_R, alpha=0.5,
                              label="R meas")
        if Texp is not None:
            self.ax_main.plot(Texp[0], Texp[1], "o", ms=2, color=C_T, alpha=0.5,
                              label="T meas")
        # Gold, and shape-coded. Left to the property cycle these two came out
        # blue and purple, the colors R and A already own on the same axes,
        # which the one-row legend made obvious. Gold is the one role color
        # nothing else on this figure uses, and the pair share it because they
        # are the same quantity twice: the light reaching the absorber, as a
        # fraction of what arrived and of what got past the front surface. The
        # dash tells them apart, so the distinction survives a greyscale print.
        for (label, y), dashes in zip((extra_curves or {}).items(),
                                      ((5, 2), (1.5, 1.5))):
            self.ax_main.plot(lam, y, color=C_ALT, dashes=dashes, lw=1.5,
                              label=label, gid="optiqe:fixed")
        label_axes(self.ax_main, xlabel="Wavelength (nm)")
        label_axes(self.ax_main, ylabel="Fraction")
        self.ax_main.set_ylim(-0.02, 1.02)
        self._legend_above(self.ax_main)
        self.ax_main.grid(alpha=0.3)

        self.draw()

    @staticmethod
    def _legend_above(ax):
        """
        One row of keys over the plot instead of a box inside it.

        Inside the axes there is nowhere safe to put it: R, T and A between them
        cover the top left, the top right and the middle at some wavelength or
        other, so any fixed corner overlaps a curve for some stack. Above the
        frame it can never overlap anything, and one row keeps the space it
        costs to a single line.

        No frame, because it is no longer sitting on top of data and does not
        need to be lifted off it, and a border there would read as a second
        title bar.
        """
        # handlelength is deliberately not set here. The colorblind theme
        # raises it to 3.4 so that a dash pattern is long enough to read in a
        # legend key, and hardcoding 1.6 overrode that: every key came out
        # solid in the one theme whose whole point is that they are not.
        #
        # ncol=True rather than a number: remember_legend counts the curves that
        # are actually visible, here and every time it rebuilds, so switching a
        # curve off closes its column up instead of leaving a gap.
        #
        # labeler=mathify: the curves carry plain names, "Rtotal" and
        # "Tf into absorber", and each renderer is handed its own spelling of
        # them. matplotlib gets mathtext, the checkboxes under the figure get
        # HTML, and neither list has to be maintained twice.
        remember_legend(ax, labeller=mathify, ncol=True, loc="lower center",
                        bbox_to_anchor=(0.5, 1.0), frameon=False, fontsize=7.5,
                        handletextpad=0.5, columnspacing=1.1, borderaxespad=0.2)


class EnergyCheckPlot(FigureCanvasQTAgg):
    """
    |R + T + A - 1| against wavelength: how far the solve is from conserving
    energy, which is arithmetic rather than a fit and so is the one curve on
    screen that has a right answer.

    No longer used by the main window. As of 4.45 that slot carries the per
    layer loss budget instead: on a converged stack this error sits at a
    hundredth of a percent and never moves, so a ninth of the window was being
    spent confirming something that is either fine or a bug. It is still
    reported, as a mean and a maximum in the status line under the stack and
    again on the Consistency tab.

    Kept because it is three lines of drawing and a debugging session on the
    solver would want it back. Delete it if a second version goes by without one.
    """

    def __init__(self, parent=None, figsize=(6, 1.6)):
        fig = Figure(figsize=figsize, layout="constrained")
        super().__init__(fig)
        self.setParent(parent)
        self.ax = fig.add_subplot(111)

    def plot(self, lam, echeck, xlim=None):
        self.ax.clear()
        self.ax.plot(lam, abs(np.asarray(echeck) - 1.0) * 100, **role_line("err"))
        label_axes(self.ax, xlabel="Wavelength (nm)")
        label_axes(self.ax, ylabel="|R+T+A-1| (%)")
        if xlim is not None:
            self.ax.set_xlim(*xlim)
        self.ax.grid(alpha=0.3)
        self.draw()


class MeasurementPreviewPlot(FigureCanvasQTAgg):
    """
    What has actually been loaded: EQE, R and T for every device in the list.

    Nothing here is modeled and nothing is fitted. The panel exists because
    until now the only sign that a file had been read was its name appearing in
    a table, and a name does not show that the reflectance column was the wrong
    one, that a spectrum is in percent while its neighbor is in fractions, or
    that an attached file covers 400-800 nm when the EQE runs to 1100. All three
    are visible at a glance here and all three used to be found much later, in a
    result that made no sense.

    Everything is drawn as a fraction. `as_fraction` is the same
    percent-or-unity test the analysis applies, so what is plotted is what will
    be computed with, and a file that trips the test the wrong way shows up as a
    curve at a hundred times the height of its neighbors rather than as a
    silently wrong IQE.

    One color per device, one line style per quantity. Not one panel per
    quantity: the question this answers is whether a device's three spectra
    agree with each other, which means they have to share an axes.
    """

    STYLES = {"EQE": dict(ls="-", lw=1.6),
              "R": dict(ls="--", lw=1.3),
              "T": dict(ls=":", lw=1.3)}

    def __init__(self, parent=None, figsize=(4.2, 2.6)):
        fig = Figure(figsize=figsize, layout="constrained")
        super().__init__(fig)
        self.setParent(parent)
        self.ax = fig.add_subplot(111)
        self._empty()

    def _empty(self, message="Add EQE files to see them here"):
        placeholder(self.ax, message)
        self.draw()

    #: the modeled R and T of the thickness fit, drawn over the measurement
    FIT_STYLE = dict(ls="-", lw=2.4, alpha=0.45)

    def plot(self, devices, fits=None):
        """
        devices: [{"label": str, "EQE": (x, y) | None, "R": ..., "T": ...}, ...]
        with every y already a fraction.

        fits: {label: DeviceResult} after Run analysis. The R the thickness fit
        produced is drawn as a wide pale band in the device's color under its
        measured (dashed) reflectance, and T likewise when T was fitted, with
        the RMSE in the legend. Until 2026-11-12 this had a two-panel box of its
        own beside the settings.
        """
        self.ax.clear()
        drew = False
        fitted = False
        fits = fits or {}
        for i, device in enumerate(devices or []):
            colour = series_color(i)
            res = fits.get(device.get("label"))
            fit_note = ""
            if res is not None:
                lam = res.wavelength_nm
                self.ax.plot(lam, res.R_model, color=colour, label="_nolegend_",
                             zorder=1, **self.FIT_STYLE)
                fit_note = f"  (R fit {_rmse_pp(res.R_used, res.R_model):.2f} pp"
                t_model = getattr(res, "T_model", None)
                t_meas = getattr(res, "T_used", None)
                if ("T" in str(getattr(res, "fit_target", "") or "").upper()
                        and t_model is not None and t_meas is not None
                        and not getattr(res, "t_was_modelled", False)):
                    self.ax.plot(lam, t_model, color=colour, label="_nolegend_",
                                 zorder=1, **self.FIT_STYLE)
                    fit_note += f", T fit {_rmse_pp(t_meas, t_model):.2f} pp"
                fit_note += ")"
                fitted = True
            for quantity, style in self.STYLES.items():
                data = device.get(quantity)
                if data is None:
                    continue
                x, y = data
                if x is None or len(x) == 0:
                    continue
                # The device name goes on the EQE key only. Three keys per
                # device fills the legend with the same word three times and
                # the line style already says which quantity is which.
                label = (device["label"] + fit_note if quantity == "EQE"
                         else "_nolegend_")
                self.ax.plot(x, y, color=colour, label=label, zorder=3, **style)
                drew = True
        if not drew:
            self._empty("No readable spectra yet")
            return
        label_axes(self.ax, xlabel="Wavelength (nm)")
        label_axes(self.ax, ylabel="Fraction")
        self.ax.set_ylim(bottom=0)
        self.ax.grid(alpha=0.3)
        # The line-style key is drawn once, in gray, as its own legend, because
        # it describes the figure rather than any curve on it. Added first so
        # the device legend can replace the axes' single legend slot.
        from matplotlib.lines import Line2D
        style_keys = [Line2D([], [], color=C_MUTED, **st)
                      for st in self.STYLES.values()]
        style_names = list(self.STYLES)
        if fitted:
            style_keys.append(Line2D([], [], color=C_MUTED, **self.FIT_STYLE))
            style_names.append("fitted")
        # Both keys sit above the axes since 2026-11-12. Inside, the style key
        # lay on the reflectance curve at the lower left and the device names on
        # the EQE plateau at the upper right, on every spectrum loaded.
        # One row always (2026-11-25). With a fit the key had four entries in
        # two columns, so two rows, and the upper row, EQE and T, was drawn
        # above the top of the canvas: Herman saw only "R" and "fitted".
        key = self.ax.legend(
            style_keys, style_names, loc="lower left",
            bbox_to_anchor=(0.0, 1.0), fontsize=7, borderaxespad=0.2,
            frameon=False, ncol=len(style_names), handlelength=2.0,
            columnspacing=0.8, handletextpad=0.4)
        self.ax.add_artist(key)
        key.set_in_layout(True)
        self.ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), fontsize=7,
                       borderaxespad=0.2, frameon=False, labelspacing=0.3)
        self.draw()


class LayerAbsorptancePlot(FigureCanvasQTAgg):
    """
    Where the light that does not become current goes: absorptance per layer,
    each curve named after its material.

    This panel used to show |R + T + A - 1|, the energy-closure error. That
    number is arithmetic, not physics: it says whether the solver added up, and
    on a converged stack it sits at a hundredth of a percent and never moves.
    Watching it occupied a ninth of the window to confirm something that is
    either fine or a bug, and it is checked anyway, in the status line under the
    stack and again on the Consistency tab, which is where a diagnostic belongs.

    What the space is worth is the loss budget. A cell that transmits 8% and
    reflects 12% has 80% left, and the only question that matters next is how
    much of that 80% landed in the absorber and how much was spent in the
    electrodes, the transport layers and the glass. That is one curve per layer,
    and it is actionable in a way the energy check never was: a curve peaking in
    the blue is a window layer to thin, a flat one under everything is an
    electrode to change.

    The absorber is drawn heavy and everything else light, so the split reads
    without consulting the legend, and the parasitic total is drawn on top of
    the individual layers because the sum is what the absorber is competing
    with. Layers that never absorb anything worth naming, an air exit medium or
    a 2 nm interlayer, are left out of the legend rather than crowding it with
    flat lines at zero.
    """

    #: below this peak absorptance a layer is not worth a legend key, in percent
    FLOOR_PC = 0.05

    def __init__(self, parent=None, figsize=(6, 2.6)):
        fig = Figure(figsize=figsize, layout="constrained")
        super().__init__(fig)
        self.setParent(parent)
        self.ax = fig.add_subplot(111)
        self.ax_main = self.ax          # so CurveVisibilityBar can take either

    def plot(self, lam, layer_absorbance, names, active: int, xlim=None):
        """
        lam                (nlambda,) wavelengths
        layer_absorbance   (L, nlambda) as run_tmm returns it
        names              L material names, in stack order
        active             index of the absorber
        """
        self.ax.clear()
        A = np.asarray(layer_absorbance, dtype=float) * 100.0
        n_layers = min(len(names), A.shape[0])

        parasitic = np.zeros_like(lam, dtype=float)
        drawn = 0
        for i in range(n_layers):
            if i != active:
                parasitic = parasitic + A[i]
            if np.nanmax(A[i]) < self.FLOOR_PC:
                continue
            # The layer index goes in the label, not only the name. Two ITO
            # electrodes in one stack are the common case for a semitransparent
            # cell, and two legend keys reading "ITO (Minenkov 2024)" would be
            # indistinguishable in exactly the situation the panel is for.
            label = f"[{i}] {names[i]}"
            if i == active:
                self.ax.plot(lam, A[i], color=C_A, lw=2.4,
                             label=f"{label}, absorber", zorder=5)
            else:
                self.ax.plot(lam, A[i], lw=1.2, **series_style(drawn))
                self.ax.lines[-1].set_label(label)
            drawn += 1

        self.ax.plot(lam, parasitic, color=C_ERR, lw=1.8, ls="--",
                     label="parasitic total", zorder=4)

        label_axes(self.ax, xlabel="Wavelength (nm)")
        label_axes(self.ax, ylabel="Absorptance (%)")
        self.ax.set_ylim(bottom=0)
        if xlim is not None:
            self.ax.set_xlim(*xlim)
        self.ax.grid(alpha=0.3)
        # Outside the axes and in as many columns as there are curves, the same
        # treatment the R/T/A figure gets: with eight layers there is no corner
        # of these axes that some curve does not pass through.
        # Inside the axes, not in the margin beside them. A legend placed
        # outside is laid out by taking width from the axes, and eight material
        # names are wide: in a panel a third of a column tall, constrained
        # layout gave the whole width to the keys and collapsed the axes to
        # zero, which it then reported as a warning and drew as an empty frame.
        # Inside, the keys can never take space the curves need.
        #
        # Upper right is the one corner a loss budget reliably leaves free:
        # parasitic absorption is a blue-end phenomenon and every curve here is
        # falling by the time it reaches the red end of the axes.
        #
        # No ncol, deliberately. remember_legend reads a truthy ncol as "one
        # row, as many columns as there are curves", which is right for the
        # three-curve figure above and wrong for a stack's worth of names.
        remember_legend(self.ax, labeller=mathify, loc="upper right",
                        fontsize=7.0, handletextpad=0.5, labelspacing=0.3,
                        borderpad=0.4, framealpha=0.85)
        self.draw()


class FitComparisonPlot(FigureCanvasQTAgg):
    """
    Fit against data, and nothing else: R with its measurement on top, and T with
    its measurement below when transmittance was used. The absorptance and
    energy-check curves that used to share this figure are not fit residuals, and
    reading a fit is easier without them.
    """

    def __init__(self, parent=None):
        self.fig = Figure(figsize=(7, 6), tight_layout=True)
        super().__init__(self.fig)
        self.setParent(parent)
        self.ax_r = None
        self.ax_t = None
        #: Scale each y axis to what it shows, instead of 0 to 1. A reflectance
        #: of a few percent is a line along the bottom of a 0-to-1 axis.
        self.auto_range = False
        self._last = None

    def set_auto_range(self, on: bool):
        self.auto_range = bool(on)
        if self._last is not None:
            args, kwargs = self._last
            self.plot(*args, **kwargs)

    def _ylim(self, ax, *series):
        if not self.auto_range:
            ax.set_ylim(-0.02, 1.02)
            return
        vals = np.concatenate([np.asarray(v, dtype=float).ravel()
                               for v in series if v is not None])
        vals = vals[np.isfinite(vals)]
        if not vals.size:
            ax.set_ylim(-0.02, 1.02)
            return
        lo, hi = float(vals.min()), float(vals.max())
        pad = max(0.05 * (hi - lo), 0.005)
        ax.set_ylim(lo - pad, hi + pad)

    def plot(self, lam, R, T, Rexp=None, Texp=None, r_sigma=None, t_sigma=None,
             A=None, Aexp=None, a_sigma=None, a_name="A", previous=None,
             fit_index=None, fit_label="fit", fit_range=None, range_note=""):
        """r_sigma, t_sigma, a_sigma: the stated error of each measured point,
        drawn as error bars when given.

        Since 2026-11-11 (Herman: "plot the whole data range"): the measurements
        are drawn over the whole file, and fit_range (lo, hi) is the part the
        stack can be solved over. Outside it the panel is shaded and range_note
        says which layer's n,k stops it; the RMSE is taken inside it only.

        Since 2026-10-26 (Herman):
          R, T and A may be None, which draws the measurements alone, as soon
            as a file is loaded and before anything is fitted;
          Aexp and A are an absorbance and its model, in a third panel, named
            by `a_name` (A, or OD for an optical density);
          previous is up to three earlier fits, [{label, lam, R, T, A, index}],
            drawn thinner, each in the color it had when it was the newest;
          fit_index picks the color of this fit, so a fit keeps its color as
            newer ones arrive. None keeps the R, T and A role colors.
        """
        self._last = ((lam, R, T), dict(Rexp=Rexp, Texp=Texp, r_sigma=r_sigma,
                                       t_sigma=t_sigma, A=A, Aexp=Aexp, a_sigma=a_sigma,
                                       a_name=a_name, previous=previous,
                                       fit_index=fit_index, fit_label=fit_label,
                                       fit_range=fit_range, range_note=range_note))
        self.fig.clear()
        previous = list(previous or [])
        panels = []
        if Rexp is not None or (R is not None and Texp is None and Aexp is None):
            panels.append("R")
        if Texp is not None:
            panels.append("T")
        if Aexp is not None:
            panels.append("A")
        if not panels:
            panels = ["R"]
        axes = {}
        first = None
        for i, key in enumerate(panels):
            ax = self.fig.add_subplot(len(panels), 1, i + 1, sharex=first)
            first = first or ax
            axes[key] = ax
        self.ax_r = axes.get("R")
        self.ax_t = axes.get("T")
        self.ax_a = axes.get("A")

        def style(role, index):
            if index is None:
                return role_line(role)
            return series_style(index)

        sources = {"R": (R, Rexp, r_sigma, "R"), "T": (T, Texp, t_sigma, "T"),
                   "A": (A, Aexp, a_sigma, a_name)}
        for key, ax in axes.items():
            model, data, sigma, name = sources[key]
            for old in previous[-3:]:
                y = old.get(key)
                if y is None:
                    continue
                ax.plot(old["lam"], y, lw=1.2, alpha=0.85, zorder=3,
                        label=old.get("label", "earlier fit"),
                        **series_style(old.get("index", 0)))
            if model is not None:
                label = f"{name} ({fit_label})"
                if data is not None:
                    x_d, y_d = np.asarray(data[0], float), np.asarray(data[1], float)
                    inside = (x_d >= np.min(lam)) & (x_d <= np.max(lam))
                    if inside.sum() >= 2:
                        label += (f", RMSE {_rmse_pp(y_d[inside], np.interp(x_d[inside], lam, model)):.2f}"
                                  " pp")
                ax.plot(lam, model, lw=2.2, label=label, zorder=5,
                        path_effects=_halo(ax, 2.2), **style(key, fit_index))
            if data is not None and sigma is not None:
                ax.errorbar(data[0], data[1], yerr=sigma, fmt="o", ms=3.2,
                            mfc="none", color=marker_color(), alpha=0.6,
                            elinewidth=0.8, capsize=0, label=f"{name} (data, ±σ)")
            elif data is not None:
                ax.plot(data[0], data[1], "o", ms=3.2, mfc="none",
                        color=marker_color(), alpha=0.6, label=f"{name} (data)")
            ax.set_ylabel(name)
            if key == "A" and a_name != "A":
                # an optical density is not a fraction; no 0 to 1 axis for it
                vals = [v for v in (model, None if data is None else data[1]) if v is not None]
                if vals:
                    allv = np.concatenate([np.asarray(v, float).ravel() for v in vals])
                    allv = allv[np.isfinite(allv)]
                    if allv.size:
                        pad = max(0.05 * (allv.max() - allv.min()), 0.01)
                        ax.set_ylim(allv.min() - pad, allv.max() + pad)
            else:
                self._ylim(ax, model, None if data is None else data[1])
            ax.grid(alpha=0.3)
            if fit_range is not None and data is not None:
                lo, hi = float(fit_range[0]), float(fit_range[1])
                x_d = np.asarray(data[0], float)
                for a, b in ((x_d.min(), lo), (hi, x_d.max())):
                    if b > a:
                        ax.axvspan(a, b, color="0.5", alpha=0.15, lw=0, zorder=0)
            if ax.get_legend_handles_labels()[0]:
                ax.legend(fontsize=8)
        if fit_range is not None and range_note:
            first.set_title(range_note, fontsize=8, loc="left", wrap=True)
        label_axes(axes[panels[-1]], xlabel="Wavelength (nm)")
        self.draw()


class ReflectanceFitPlot(FigureCanvasQTAgg):
    """
    What the thickness fit actually matched, on the tab that depends on it.

    Every number this tab reports rests on a thickness that was fitted to each
    device's own reflectance, and until 4.68 there was nothing here that showed
    whether that fit succeeded. The fit cost was in a column of the results
    table, which is a single number for a whole spectrum, and the curves were on
    a different tab showing a different stack: the one in the editor, at the
    thickness typed into it, not the one at the thickness this analysis fitted
    for this device.

    Two panels, because a reflectance fit is read from its residual. The top is
    measurement against model; the bottom is model minus measurement on its own
    scale, where a systematic offset, a band that misses, and a fringe shifted
    in wavelength look like three different things instead of all looking like
    a good fit.
    """

    def __init__(self, parent=None):
        self.fig = Figure(figsize=(4.6, 3.6), layout="constrained")
        super().__init__(self.fig)
        self.setParent(parent)
        grid = self.fig.add_gridspec(2, 1, height_ratios=(1.7, 1.0))
        self.ax_r = self.fig.add_subplot(grid[0, 0])
        self.ax_res = self.fig.add_subplot(grid[1, 0], sharex=self.ax_r)
        self._empty()

    def _empty(self, message="The thickness fit appears here after Run analysis"):
        for ax in (self.ax_r, self.ax_res):
            placeholder(ax, "")
        placeholder(self.ax_r, message)
        self.draw()

    def plot(self, results):
        """results: the DeviceResult list the analysis returns.

        R always, and T beside it whenever the thickness fit used it (5.4.3):
        a fit to "Reflectance and transmittance" was drawn as R alone, which
        showed half of what it had matched. R is solid over circles and T
        dashed over triangles, in each device's color, and each device's
        legend entry carries how well it fitted."""
        drawn = 0
        any_t = False
        for ax in (self.ax_r, self.ax_res):
            ax.clear()
        for i, res in enumerate(results or []):
            measured = getattr(res, "R_used", None)
            model = getattr(res, "R_model", None)
            if measured is None or model is None or not len(measured):
                continue
            lam = res.wavelength_nm
            colour = series_color(i)
            t_model = getattr(res, "T_model", None)
            t_meas = getattr(res, "T_used", None)
            fit_t = ("T" in str(getattr(res, "fit_target", "") or "").upper()
                     and t_model is not None and t_meas is not None
                     and not getattr(res, "t_was_modelled", False))
            any_t = any_t or fit_t

            parts = [f"RMSE R {_rmse_pp(measured, model):.2f} pp"]
            if fit_t:
                parts.append(f"T {_rmse_pp(t_meas, t_model):.2f} pp")
            chi = getattr(res, "fit_chi2_reduced", np.nan)
            if chi is not None and np.isfinite(chi):
                parts.append(f"χ²/dof {chi:.3g}")
            label = f"{res.label}: " + ", ".join(parts)

            # With an error entered the points carry it, as the IQE points on
            # the collection-model tab do, and the residual panel shows the band
            # it allows: a residual inside it is a fit within the stated error.
            for values, mdl, sigma, marker, ls, on in (
                    (measured, model, getattr(res, "R_sigma", None), "o", "-", True),
                    (t_meas, t_model, getattr(res, "T_sigma", None), "^", "--", fit_t)):
                if not on:
                    continue
                if sigma is not None and len(sigma) == len(values):
                    self.ax_r.errorbar(lam, values, yerr=sigma, fmt=marker, ms=3.2,
                                       mfc="none", color=colour, alpha=0.55,
                                       elinewidth=0.8, capsize=0)
                    self.ax_res.fill_between(lam, -sigma * 100.0, sigma * 100.0,
                                             color=colour, alpha=0.12, lw=0)
                else:
                    self.ax_r.plot(lam, values, marker, ms=3.2, mfc="none",
                                   color=colour, alpha=0.55, ls="none")
                self.ax_r.plot(lam, mdl, ls=ls, lw=2.2, color=colour, zorder=5,
                               path_effects=_halo(self.ax_r, 2.2),
                               label=label if marker == "o" else None)
                self.ax_res.plot(lam, (mdl - values) * 100.0, ls=ls, lw=1.3,
                                 color=colour)
            drawn += 1
        if not drawn:
            self._empty("No measured reflectance to fit against")
            return
        self.ax_r.set_ylabel("R, T" if any_t else "R")
        self.ax_r.set_ylim(-0.02, 1.02)
        self.ax_r.grid(alpha=0.3)
        self.ax_r.legend(fontsize=7, ncols=1)
        self.ax_r.tick_params(labelbottom=False)
        # The points are the measurement and the line is the model, said once
        # here rather than twice per device in the legend.
        self.ax_r.set_title("Points measured, lines fitted"
                            + ("  (R solid, T dashed)" if any_t else ""),
                            fontsize=8, color=C_MUTED)
        self.ax_res.axhline(0.0, lw=0.8, color=C_MUTED)
        label_axes(self.ax_res, xlabel="Wavelength (nm)",
                   ylabel="Model - measured (pp)")
        self.ax_res.grid(alpha=0.3)
        self.draw()


class ProfilePlot(FigureCanvasQTAgg):
    """Absorption-rate / field profile vs position, one curve per selected wavelength."""

    def __init__(self, parent=None):
        # constrained, not tight: this canvas sits in a short pane, and tight
        # layout cannot always fit the axis labels into the height it is given.
        # It then warns on every redraw, which is noise in the log of a build
        # that is otherwise clean.
        fig = Figure(figsize=(6, 3), layout="constrained")
        super().__init__(fig)
        self.setParent(parent)
        self.ax = fig.add_subplot(111)
        placeholder(self.ax, "The absorption profile appears here after Compute R / T / A")

    def plot(self, x, curves: dict):
        self.ax.clear()
        for label, y in curves.items():
            self.ax.plot(x, y, label=label)
        label_axes(self.ax, xlabel="Position from front of coherent stack (nm)")
        label_axes(self.ax, ylabel="Absorption rate (a.u.)")
        if curves:
            self.ax.legend(fontsize=8)
        self.ax.grid(alpha=0.3)
        self.draw()


#: How far above 1 the weak-absorption panel will follow its data. An IQE over
#: 1 is a real result and has to be visible; an IQE of 40, which a sub-gap point
#: divided by a vanishing absorptance can reach, is a division by almost zero
#: and would flatten everything else in the panel.
MAX_WEAK_IQE = 1.6

#: Named once so the legend entry and the tests agree on its spelling.
WEAK_CEILING_LABEL = "⟨fC⟩ = 1"

#: Opacity of the high-parasitic-absorptance warning band.
#:
#: It was 0.10, and at that value it was reported as not showing at all. It was
#: being drawn: on the measurement that prompted this, eighteen spans were
#: present in the figure and the largest pixel it changed moved by 23 of 255,
#: which against a dark background is nothing. The bands are also narrow, a few
#: points each, so there is little area over which to notice a faint tint.
#:
#: 0.25 moves the same pixels by 55 of 255 and is plainly visible on both
#: themes while still reading as a background wash rather than as data. Both
#: figures were measured by rendering the same panel with and without the band
#: and differencing the images; tests/validate_repairs_5_2.py keeps a floor
#: under it so it cannot quietly fade again.
PARASITIC_ALPHA = 0.25


def _weak_ylim(results, xlim, floor: float = 0.05, headroom: float = 1.25,
               attr: str = "iqe") -> float:
    """
    Top of the weak-absorption axis, from the data actually inside the panel.

    The old fixed 1.1 was right only for a device whose IQE approaches unity
    somewhere in the weakly absorbed tail. It does not: the relation there is
    IQE = <fc>*alpha*d, and with alpha*d small by definition the whole series can
    sit below 0.1, leaving nine tenths of the panel empty.

    Only points within the x limits count, since the panel is already cropped to
    the fit windows and a far-off point would set a limit for something nobody
    can see. The floor stops a device with a nearly flat tail from being blown up
    until its noise looks like structure, and it is never allowed above 1.1,
    which is where a physical IQE stops.
    """
    lo, hi = xlim
    top = 0.0
    for res in results or []:
        alpha = np.asarray(res.alpha_cm1, dtype=float)
        iqe = np.asarray(getattr(res, attr), dtype=float)
        inside = np.isfinite(alpha) & np.isfinite(iqe) & (alpha >= lo) & (alpha <= hi)
        if inside.any():
            top = max(top, float(np.nanmax(iqe[inside])))
    if top <= 0:
        return 1.1
    # The cap used to be 1.1, "where a physical IQE stops". A measured IQE does
    # not stop there, and when it goes past it that is the finding: EQE larger
    # than the absorptance the model allows. Clipping the axis at 1.1 hid
    # exactly the points worth looking at, and on a device whose weak tail sits
    # between 1.10 and 1.20 it emptied the panel. The axis follows the data now,
    # to a ceiling high enough to show a real excursion and low enough that a
    # sub-gap IQE running to hundreds does not flatten everything else.
    return float(min(max(top * headroom, floor), MAX_WEAK_IQE))


def _abs_ylim(results, xlim, headroom: float = 1.15):
    """Limits of the 1 - R - T panel: the data in view and the intercept A_par.

    The intercept is the result of the fit, so it has to be inside the panel
    whatever its sign; a negative one is the thing the panel has to show.
    """
    lo, hi = xlim
    values = [0.0]
    for res in results or []:
        alpha = np.asarray(res.alpha_cm1, dtype=float)
        absn = (1.0 - np.asarray(res.R_used, dtype=float)
                - np.asarray(res.T_used, dtype=float))
        inside = np.isfinite(alpha) & np.isfinite(absn) & (alpha >= lo) & (alpha <= hi)
        if inside.any():
            values += [float(np.nanmin(absn[inside])), float(np.nanmax(absn[inside]))]
        a_par = getattr(res.weak, "a_par", np.nan)
        if np.isfinite(a_par):
            values.append(float(a_par))
    top, bottom = max(values), min(values)
    if top <= bottom:
        return 0.0, 1.1
    span = top - bottom
    return (bottom - 0.08 * span if bottom < 0 else 0.0), top + 0.15 * span


#: alpha*d at which the weak-absorption expansion, EQE = f_path*<fc>*alpha*d, is taken
#: to stop. The same number tmm.collection.weak_fit searches under, so the panel
#: shows the range the fit looked at rather than a different one.
WEAK_ALPHA_D = 0.3


def _weak_xmax(results, fallback: float = 25000.0) -> float:
    """Top of the weak-absorption axis: where the weak regime itself ends."""
    ceilings = [WEAK_ALPHA_D / (float(r.thickness_nm) * 1e-7)
                for r in results or []
                if np.isfinite(getattr(r, "thickness_nm", np.nan))
                and r.thickness_nm > 0]
    return max(ceilings) if ceilings else fallback


def _depth_xmax(results, fallback: float = 300.0) -> float:
    """How far the strong-absorption panels run: the absorber's thickness.

    Beyond it the abscissa is a generation depth larger than the film, which
    means the light is not absorbed in the film, and the first-order expansion
    these panels read has nothing left to describe. On the measurement that
    exposed this, half the points sat beyond a 200 nm absorber and the furthest
    was 1/alpha of 164 mm, so the axis was set by a point 800000 times the
    thickness and everything real was crushed against the origin.

    Devices can carry different thicknesses once each has been fitted to its
    own reflectance, so the largest is used and the panel is shared.
    """
    thicknesses = [float(r.thickness_nm) for r in results or []
                   if np.isfinite(getattr(r, "thickness_nm", np.nan))
                   and r.thickness_nm > 0]
    if not thicknesses:
        return fallback
    return max(thicknesses)


def _strong_zoom(results, depth_of, x_max: float | None = None):
    """
    Limits for the strong-absorption panels: the region fC(0) is read from.

    The full axis wastes itself. Both abscissae run to hundreds of nanometers
    while the data sits between 0.85 and 1.0, so nine tenths of the panel is
    empty and the one number the panel exists to show, the intercept, is a few
    pixels tall.

    Both bounds follow the data rather than being fixed:

      x   supplied by the caller as `x_max`, which is the absorber thickness,
          so this panel and the one beside it share an abscissa. Computed here
          only when the caller passes nothing, for the tests that call this
          directly.

      y   what this panel is actually for. Around the fC(0) values, their error
          bars and the body of the data inside the window, with the deep
          ultraviolet excluded by Tukey's lower fence rather than by a tuned
          cutoff. Never above 1.02, since fC is a probability, and never
          narrower than a tenth so a tight cluster is not magnified until its
          scatter looks like structure.

    `depth_of(res)` returns the abscissa for one device, so the same function
    serves both panels and the two share limits.
    """
    xs, ys, floors = [], [], []
    for res in results or []:
        depth = depth_of(res)
        if depth is None:
            continue
        depth = np.asarray(depth, dtype=float)
        good = np.isfinite(depth) & np.isfinite(res.iqe)
        if good.any():
            xs.append(np.nanmin(depth[good]))
        if np.isfinite(res.thickness_nm) and res.thickness_nm > 0:
            floors.append(res.thickness_nm)

    if not floors:
        return (0.0, float(x_max) if x_max else 50.0), (0.8, 1.02)
    # 0.09 of a 600 nm absorber is about 55 nm, which is the scale the panel was
    # asked for; expressed as a fraction so a 300 nm film gets 27 and a 1 um film
    # gets 90 rather than all three getting the same window.
    if x_max is None:
        x_max = 0.09 * float(np.mean(floors))
        if xs:
            x_max = max(x_max, 1.8 * float(np.min(xs)))
        x_max = float(np.clip(x_max, 20.0, 0.5 * max(floors)))
    x_max = float(x_max)

    for res in results or []:
        for fit in (res.strong, res.strong_moment):
            if fit is not None and np.isfinite(fit.fc0):
                span = fit.fc0_total if np.isfinite(fit.fc0_total) else 0.0
                ys.extend([fit.fc0 - span, fit.fc0 + span])

    # The plotted points inside the x window, not only the intercepts.
    #
    # This panel used to take its y range from the fC(0) values alone, on the
    # reasoning that the deep ultraviolet dips well below the plateau and would
    # undo the zoom. The effect was a panel scaled to the intercepts with the
    # measurement running off the top or bottom of it, which is the one thing a
    # zoom must not do: the point of the panel is to show the data the intercept
    # was extrapolated from.
    #
    # Both are used now, and the ultraviolet dip is excluded by the ordinary
    # outlier rule rather than by a tuned percentile: the floor is Tukey's lower
    # fence, the first quartile less one and a half interquartile ranges, and
    # then raised to the lowest value actually present if the fence reaches
    # below it. On a device whose plateau runs 0.90 to 0.99 with a handful of
    # ultraviolet points at 0.35, the fence lands near 0.83 and the panel shows
    # the plateau. On a device with no outliers the fence falls below the data
    # and the data sets the floor, which is what it should do.
    seen = []
    for res in results or []:
        depth = depth_of(res)
        if depth is None:
            continue
        depth = np.asarray(depth, dtype=float)
        iqe = np.asarray(res.iqe, dtype=float)
        inside = (np.isfinite(depth) & np.isfinite(iqe)
                  & (depth >= 0.0) & (depth <= x_max))
        if not inside.any():
            continue
        v = iqe[inside]
        top = float(np.max(v))
        if v.size >= 8:
            q1, q3 = np.percentile(v, [25.0, 75.0])
            fence = q1 - 1.5 * (q3 - q1)
            bottom = max(float(fence), float(np.min(v)))
        else:
            bottom = float(np.min(v))
        seen.append([bottom, top])
    if seen:
        seen = np.asarray(seen, dtype=float)
        ys.extend([float(seen[:, 0].min()), float(seen[:, 1].max())])

    if not ys:
        return (0.0, x_max), (0.8, 1.02)
    lo, hi = min(ys), max(ys)
    # a little room either side, and never above 1.02 since fC is a probability
    pad = max(0.02, 0.08 * (hi - lo))
    lo, hi = lo - pad, min(hi + pad, 1.02)
    if hi - lo < 0.10:                     # never magnify a tight cluster
        lo = hi - 0.10
    return (0.0, x_max), (max(lo, 0.0), hi)


def _wrap_to_axes(ax, text: str, fontsize: float, fraction: float = 0.9) -> str:
    """
    Break `text` into lines that fit `fraction` of the width of `ax`, and spell
    its symbols for mathtext (fC(0) as f with subscript C, A_par, A_act).

    matplotlib's own wrap=True wraps at the edge of the figure, not of the axes,
    so a note in one panel of a row of three ran across its neighbors. The width
    is the axes' share of the figure as it is now, in points, over an average
    character width of 0.55 em; each paragraph is wrapped on its own.
    """
    import textwrap

    from .notation import mathify

    try:
        fig = ax.figure
        width_pt = ax.get_position().width * fig.get_figwidth() * 72.0
    except Exception:
        width_pt = 300.0
    chars = max(18, int(width_pt * fraction / (0.55 * float(fontsize))))
    lines = []
    for paragraph in str(text).split(chr(10)):
        lines.append(textwrap.fill(paragraph, width=chars) if paragraph else "")
    return mathify(chr(10).join(lines))


class CollectionPlot(FigureCanvasQTAgg):
    """
    Five panels in two rows (2026-11-19, Herman).

      top     weak absorption: 1 - R - T against alpha, the EQE against alpha,
              and the Urbach tail
      bottom  strong absorption: the IQE against alpha^-1 and against <x>

    The two zoomed panels that sat in a third column are gone: the toolbar
    above the figure zooms any panel, so a fixed zoom took a third of the
    width for a view the user can make. The two strong-absorption abscissae
    stay in separate panels, side by side: with five devices, drawn together
    they were ten overlapping series.
    """

    def __init__(self, parent=None):
        # constrained rather than tight: with two rows of titled panels, tight
        # layout cannot always find margins that fit the decorations and warns,
        # which on a short canvas it did on every redraw. Constrained layout
        # solves the same problem as a system of constraints and degrades by
        # shrinking the axes instead of giving up.
        self.fig = Figure(figsize=(17, 9.6), layout="constrained")
        super().__init__(self.fig)
        self.setParent(parent)
        # Six columns so the top row holds three panels and the bottom row
        # two, each panel of a row the same width.
        grid = self.fig.add_gridspec(2, 6)
        self.ax_abs = self.fig.add_subplot(grid[0, 0:2])
        self.ax_weak = self.fig.add_subplot(grid[0, 2:4], sharex=self.ax_abs)
        self.ax_urbach = self.fig.add_subplot(grid[0, 4:6])
        self.ax_strong = self.fig.add_subplot(grid[1, 0:3])
        self.ax_moment = self.fig.add_subplot(grid[1, 3:6], sharex=self.ax_strong)

    @property
    def _all_axes(self):
        return (self.ax_abs, self.ax_weak, self.ax_urbach, self.ax_strong,
                self.ax_moment)

    @staticmethod
    def _draw_strong(axes, depth, res, fit, color, marker, label):
        """
        One device's strong-absorption series, into every axis that shows it.

        The full-range and the zoomed panel carry identical content and differ
        only in their limits, so the drawing happens once per axis from one place
        rather than being written out twice and left to drift apart.
        """
        window = getattr(fit, "window_nm", None) if fit is not None else None
        w_lo, w_hi = (float(window[0]), float(window[1])) if window else (np.nan, np.nan)
        has_window = np.isfinite(w_lo) and np.isfinite(w_hi) and w_hi > w_lo
        # An extrapolation the data does not carry is drawn faintly and named.
        # It used to be drawn like any other fit: on one cell a 2 nm window 85
        # nm from the origin produced a confident dashed line across an empty
        # panel, which is what the line is supposed to look like when it means
        # something.
        unsupported = getattr(fit, "unsupported", "") if fit is not None else ""
        line_alpha = 0.3 if unsupported else 1.0

        for ax in axes:
            ax.scatter(depth, res.iqe, s=36, alpha=0.32, edgecolors="none",
                       color=color, marker=marker, label=label)
            if fit is None or not np.isfinite(fit.fc0):
                continue
            # The line has to reach the points it was fitted to. It used to stop
            # at d/3, which is inside the searched window and outside a hand-set
            # one: a window typed as 210 to 250 nm on a 637 nm absorber drew its
            # line from 0 to 212 and never touched the region it describes.
            x_end = res.thickness_nm / 3
            if has_window:
                x_end = max(x_end, w_hi * 1.05)
            x = np.linspace(0, x_end, 200)
            # Until 5.4.15 a shaded band here spanned every statistically
            # indistinguishable window, fanning out towards the origin. Herman
            # asked for it to go for now; the window range of fC(0) is still in
            # the results table (fit.fc0_lo, fit.fc0_hi).
            ax.plot(x, fit.fc0 + fit.fc_prime * x, "--", lw=2.2, color=color,
                    alpha=line_alpha, zorder=5, path_effects=_halo(ax, 2.2))
            # The window the fit actually used, in the device's own color: the
            # extrapolation is dashed, the fitted stretch is solid over a light
            # band. Without this the panel showed a line and an intercept and
            # said nothing about which points produced them.
            if has_window:
                ax.axvspan(w_lo, w_hi, color=color, alpha=0.07, lw=0, zorder=0,
                           gid="fit-window")
                xw = np.linspace(w_lo, w_hi, 60)
                ax.plot(xw, fit.fc0 + fit.fc_prime * xw, "-", lw=3.4,
                        color=color, alpha=1.0, zorder=6, path_effects=_halo(ax, 3.4))
            # The lower arm is shortened so the bar does not reach below zero,
            # which is what min(span, fc0) was for. It goes negative as soon as
            # fC(0) itself does, and matplotlib refuses a negative yerr, so a
            # fit that returned a negative intercept took the whole analysis
            # down with a ValueError instead of being drawn and disbelieved.
            # A negative fC(0) is a real outcome and the panel's job is to show
            # it: the transport model cannot produce one, so seeing it is how a
            # user learns the optics are wrong, most often a roughness or a
            # thickness the reflectance does not support.
            span = fit.fc0_total if np.isfinite(fit.fc0_total) else 0.0
            span = max(float(span), 0.0)
            lower = max(0.0, min(span, float(fit.fc0)))
            ax.errorbar([0], [fit.fc0], yerr=[[lower], [span]],
                        fmt=marker, ms=5, capsize=4, color=color, zorder=5,
                        alpha=line_alpha)
            if unsupported:
                # A wrapped box rather than one long line. The sentence is
                # forty characters and it was written across the panel in 7 pt,
                # over the data it is about. Held to a third of the axes width,
                # in the corner the extrapolation is not in.
                ax.text(0.02, 0.04, _wrap_to_axes(
                            ax, "fC(0) unsupported:" + chr(10) + unsupported, 7, 0.55),
                        transform=ax.transAxes, fontsize=7, color=C_ERR,
                        ha="left", va="bottom", zorder=6,
                        bbox=dict(boxstyle="round,pad=0.35", facecolor="white",
                                  edgecolor=C_ERR, alpha=0.85, linewidth=0.8),
                        ).set_in_layout(False)
            elif getattr(fit, "caution", ""):
                # A long extrapolation the tied windows agree on (5.4.16): said,
                # with their range, in the muted color, and the line is not
                # faded, because the number is as good as its error bar says.
                ax.text(0.02, 0.04, _wrap_to_axes(
                            ax, "fC(0) extrapolated:" + chr(10) + fit.caution, 7, 0.55),
                        transform=ax.transAxes, fontsize=7, color=C_MUTED,
                        ha="left", va="bottom", zorder=6,
                        bbox=dict(boxstyle="round,pad=0.35", facecolor="white",
                                  edgecolor=C_MUTED, alpha=0.85, linewidth=0.8),
                        ).set_in_layout(False)

    @staticmethod
    def _shade_parasitic(ax, series):
        """
        Shade the intervals of THIS axis where the parasitic absorptance is high.

        series is a list of (x, mask) pairs, one per device, each on that
        device's own grid. Devices are not required to share a wavelength axis,
        which is why the masks are not simply OR-ed together.

        The flag is a function of wavelength, but the six panels use four
        different abscissas, so flagged wavelengths are grouped into contiguous
        runs and each run is shaded over the span its own abscissa covers. The
        band can therefore land in different places on different panels while
        marking the same photons.

        Intervals from all devices are merged before drawing. Overlapping
        translucent spans would otherwise stack into a darker band wherever two
        devices agree, which reads as a stronger warning for no reason.
        """
        spans = []
        for x, mask in series:
            if x is None or mask is None:
                continue
            x = np.asarray(x, dtype=float)
            m = np.asarray(mask, dtype=bool)
            if m.shape != x.shape:
                continue
            idx = np.where(m & np.isfinite(x))[0]
            if idx.size == 0:
                continue
            for run in np.split(idx, np.where(np.diff(idx) > 1)[0] + 1):
                lo, hi = float(np.min(x[run])), float(np.max(x[run]))
                if hi > lo:
                    spans.append((lo, hi))
        for lo, hi in _merge_spans(spans):
            # tagged so a test, or a later restyle, can tell the parasitic band
            # from the fit-window band drawn beside it
            ax.axvspan(lo, hi, color=C_ERR, alpha=PARASITIC_ALPHA, lw=0, zorder=0,
                       gid="parasitic")

    def _flag_weak(self, results):
        """Say on the 1 - R - T panel what the two weak lines found wrong.

        Negative A_par, or a slope that is not positive, means the window or the
        model is wrong; the fit still draws its lines so the user can see why.
        """
        from tmm.collection import WEAK_REMEDY

        many = len(results or []) > 1
        lines = [f"{r.label}: {w}" if many else w
                 for r in results or [] for w in getattr(r.weak, "warnings", ())]
        if not lines:
            return
        text = _wrap_to_axes(self.ax_abs, "; ".join(lines) + ". " + WEAK_REMEDY, 7,
                             0.94)
        self.ax_abs.text(
            0.02, 0.97, text, transform=self.ax_abs.transAxes, fontsize=7,
            color=C_ERR, ha="left", va="top", zorder=8,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white",
                      edgecolor=C_ERR, alpha=0.9, linewidth=0.8),
        ).set_in_layout(False)

    def _explain_no_weak_fit(self, results):
        """Say why the weak panel has no line, instead of leaving it bare.

        An empty panel is indistinguishable from a broken one, and on this
        measurement it was: the fit declined because the IQE in the weak tail
        is above 1, which is a finding rather than a failure, and the panel
        reported that by showing nothing at all. Every reason the fit declines
        is already recorded on the result; this puts it where the line would
        have been.
        """
        reasons = []
        for res in results or []:
            note = (getattr(res.weak, "message", "") or "").strip()
            if note and note not in reasons:
                reasons.append(note)
        if not reasons:
            return
        text = reasons[0] if len(reasons) == 1 else reasons[0] + ", and others"
        # Wrapped to the panel's own width (2026-11-25). wrap=True wraps at the
        # edge of the FIGURE, so the sentence ran across the Urbach panel and
        # the 1 - R - T panel beside it.
        self.ax_weak.text(
            0.5, 0.5, _wrap_to_axes(self.ax_weak,
                                    "No weak-absorption fit:" + chr(10) + text, 8, 0.9),
            transform=self.ax_weak.transAxes, ha="center", va="center",
            fontsize=8, alpha=0.75, multialignment="center").set_in_layout(False)

    def plot(self, results, parasitic_threshold=None):
        """
        parasitic_threshold: fraction, not percent. Wavelengths whose modeled
        parasitic absorptance exceeds it are shaded on every panel. None or a
        non-positive value disables the shading.

        The mask is the union over the loaded devices. They share a stack and
        differ only in absorber thickness, so their parasitic absorptances agree
        closely; taking the union marks a wavelength as suspect if it is suspect
        for any of them, which is the cautious reading.
        """
        for ax in self._all_axes:
            ax.clear()

        weak_windows = []
        urbach_windows = []
        drew_moment = False
        for i, res in enumerate(results):
            color = series_color(i)
            # several devices share one axes here and hue is the only thing
            # separating them, so in the pattern theme each also gets its own
            # marker and its own dash on the fit
            mark = series_marker(i)
            fit = series_style(i, dashed=True)
            alpha_inv = np.divide(1e7, res.alpha_cm1, out=np.full_like(res.alpha_cm1, np.nan),
                                  where=res.alpha_cm1 > 0)
            energy = 1240.0 / res.wavelength_nm

            weak = res.weak
            # Step 1: what the whole device takes, 1 - R - T. A line whose slope
            # is f_path * d and whose value at alpha = 0 is A_par.
            absn = 1.0 - np.asarray(res.R_used, dtype=float) - np.asarray(res.T_used, dtype=float)
            self.ax_abs.scatter(res.alpha_cm1, absn, s=36, alpha=0.32, marker=mark,
                                edgecolors="none", color=color, label=res.label)
            # Step 2: the EQE, a line through the origin whose slope is
            # f_path * <fC> * d.
            self.ax_weak.scatter(res.alpha_cm1, res.eqe, s=36, alpha=0.32, marker=mark,
                                 edgecolors="none", color=color, label=res.label)
            # The ceiling. <fC> = 1 is the EQE line with the slope of the
            # absorber's own absorptance, f_path * alpha * d, which is the
            # 1 - R - T line with A_par taken off: every point above it, and every
            # fitted slope steeper than it, implies more carriers collected than
            # photons absorbed. Drawn per device because f_path and d differ.
            if np.isfinite(weak.abs_slope_nm) and weak.abs_slope_nm > 0:
                a_hi = float(np.nanmax(res.alpha_cm1[np.isfinite(res.alpha_cm1)]))
                if np.isfinite(a_hi) and a_hi > 0:
                    a_line = np.linspace(0.0, a_hi, 2)
                    self.ax_weak.plot(a_line, a_line * weak.abs_slope_nm / 1e7,
                                      ls=":", lw=1.2, color=C_MUTED, zorder=1,
                                      label=(WEAK_CEILING_LABEL if i == 0 else None))
            if weak.window_cm1 and np.isfinite(weak.abs_slope_nm):
                lo, hi = weak.window_cm1
                x0 = np.linspace(0.0, hi, 200)
                x = np.linspace(lo, hi, 200)
                s_abs = weak.abs_slope_nm / 1e7
                # back to the axis in a lighter line: the intercept is the result
                self.ax_abs.plot(x0, weak.a_par + s_abs * x0, lw=1.4, zorder=3,
                                 alpha=0.45, **fit)
                self.ax_abs.plot(x, weak.a_par + s_abs * x, lw=2.6, zorder=5,
                                 path_effects=_halo(self.ax_abs, 2.6), **fit)
                self.ax_abs.plot([0.0], [weak.a_par], ls="none", marker=mark, ms=6,
                                 color=color, zorder=6)
                self.ax_abs.axvspan(lo, hi, color=color, alpha=0.07, lw=0, zorder=0,
                                    gid="fit-window")
                s_eqe = weak.slope_nm / 1e7
                self.ax_weak.plot(x0, s_eqe * x0, lw=1.4, zorder=3, alpha=0.45, **fit)
                self.ax_weak.plot(x, s_eqe * x, lw=2.6, zorder=5,
                                  path_effects=_halo(self.ax_weak, 2.6), **fit)
                self.ax_weak.axvspan(lo, hi, color=color, alpha=0.07, lw=0, zorder=0,
                                     gid="fit-window")
                weak_windows.append((lo, hi))
                # what each line says, in the device's own color, one row per device
                self.ax_abs.text(
                    0.98, 0.04 + 0.09 * i, f"{MPL_FPATH} = {weak.f_path:.2f},  "
                    f"{MPL_APAR} = {weak.a_par:.3f}", transform=self.ax_abs.transAxes,
                    ha="right", va="bottom", fontsize=8, color=color, zorder=7)
                if np.isfinite(weak.mean_fc):
                    self.ax_weak.text(
                        0.98, 0.04 + 0.09 * i, f"{MPL_MEAN_FC} = {weak.mean_fc:.3f}",
                        transform=self.ax_weak.transAxes, ha="right", va="bottom",
                        fontsize=8, color=color, zorder=7)

            self._draw_strong((self.ax_strong,), alpha_inv,
                              res, res.strong, color, "o", res.label)

            if res.mean_depth_nm is not None:
                self._draw_strong((self.ax_moment,),
                                  res.mean_depth_nm, res, res.strong_moment,
                                  color, "s", res.label)
                if res.strong_moment is not None and np.isfinite(res.strong_moment.fc0):
                    drew_moment = True

            with np.errstate(divide="ignore", invalid="ignore"):
                ln_iqe = np.log(res.iqe)
            self.ax_urbach.scatter(energy, ln_iqe, s=36, alpha=0.32, marker=mark,
                                   edgecolors="none", color=color, label=res.label)
            if np.isfinite(res.urbach.EU_eV):
                # the energies the slope was actually fitted over, so a window
                # typed into the box can be checked against the panel rather
                # than taken on trust
                window = res.urbach.window_ev
                lo_e = hi_e = np.nan
                if window and np.isfinite(window[0]) and np.isfinite(window[1]):
                    lo_e, hi_e = float(min(window)), float(max(window))
                    urbach_windows.append((lo_e, hi_e))
                # The extrapolation used to be drawn over a fixed 1.45 to 1.7 eV,
                # which is the perovskite band edge and nothing else: a window
                # set by hand outside it had its line drawn somewhere the fit
                # never went.
                span_lo = min(1.45, lo_e - 0.1) if np.isfinite(lo_e) else 1.45
                span_hi = max(1.7, hi_e + 0.1) if np.isfinite(hi_e) else 1.7
                x = np.linspace(span_lo, span_hi, 200)
                self.ax_urbach.plot(x, res.urbach.intercept + res.urbach.slope * x,
                                    lw=2.4, zorder=5,
                                    path_effects=_halo(self.ax_urbach, 2.4), **fit)
                if np.isfinite(lo_e):
                    self.ax_urbach.axvspan(lo_e, hi_e, color=color, alpha=0.07,
                                           lw=0, zorder=0, gid="fit-window")
                    xw = np.linspace(lo_e, hi_e, 60)
                    self.ax_urbach.plot(
                        xw, res.urbach.intercept + res.urbach.slope * xw,
                        "-", lw=3.4, color=color, alpha=1.0, zorder=6,
                        path_effects=_halo(self.ax_urbach, 3.4))

        # --- high parasitic absorption -------------------------------------
        #
        # Drawn after the data so the union mask is known, and at zorder 0 so it
        # sits behind every series. Where this shading covers the fit window, the
        # IQE there is a small measured EQE divided by an absorbed fraction the
        # model had to guess at, and fC(0) read through it inherits that guess.
        if parasitic_threshold is not None and parasitic_threshold > 0 and results:
            by_axis = {ax: [] for ax in self._all_axes}
            for res in results:
                if res.A_par is None:
                    continue
                # A_par / A_act since 2026-11-19: the same quantity, and the
                # same limit, that keeps points out of the strong window.
                from tmm.collection import parasitic_ratio
                mask = parasitic_ratio(res.A_par, res.absorbed_fraction) > float(parasitic_threshold)
                if not np.any(mask):
                    continue
                with np.errstate(divide="ignore", invalid="ignore"):
                    a_inv = np.divide(1e7, res.alpha_cm1,
                                      out=np.full_like(res.alpha_cm1, np.nan),
                                      where=res.alpha_cm1 > 0)
                # Strong-absorption panels only (2026-11-20). In the weak and
                # sub-gap range the absorber takes little light, so A_par/A_act
                # exceeds any useful limit everywhere and the panels turned
                # red end to end; the weak fit models A_par itself.
                for ax, xv in ((self.ax_strong, a_inv),
                               (self.ax_moment, res.mean_depth_nm)):
                    by_axis[ax].append((xv, mask))
            for ax, series in by_axis.items():
                self._shade_parasitic(ax, series)

        # --- left column ----------------------------------------------------
        self.ax_weak.set_xlabel(MPL_ALPHA + " (" + MPL_CM_1 + ")")
        self.ax_weak.set_ylabel("EQE")
        label_axes(self.ax_weak, title="Weak absorption (2): EQE")
        self.ax_abs.set_ylabel("1 - R - T")
        label_axes(self.ax_abs, title="Weak absorption (1): 1 - R - T")
        self.ax_abs.tick_params(labelbottom=True)
        if weak_windows:
            # from the origin: the intercept of step 1 and the zero of step 2 are
            # read there, and a window typed by hand can sit anywhere
            hi = max(w[1] for w in weak_windows)
            self.ax_weak.set_xlim(0.0, hi + 0.2 * hi)
        else:
            # No fit, so no window to crop to. The panel is cropped to the weak
            # regime itself, alpha*d <= 0.3, which is the range the fit would
            # have searched. 25000 cm^-1 was used here whatever the absorber,
            # and on a thin one that is several times the regime's own width.
            self.ax_weak.set_xlim(0, _weak_xmax(results))
            self._explain_no_weak_fit(results)
        # The weak-absorption IQE reaches whatever alpha*d reaches, which for a
        # well-collected device in its own tail can be a few percent. Fixing the
        # top at 1.1 then spends nine tenths of the panel on empty space and the
        # data is a line along the bottom. Scaled to what is actually in view,
        # with a floor so a near-zero slope is not magnified until its noise
        # looks like structure.
        self.ax_weak.set_ylim(0, _weak_ylim(results, self.ax_weak.get_xlim(), attr="eqe"))
        self.ax_abs.set_ylim(*_abs_ylim(results, self.ax_abs.get_xlim()))
        self._flag_weak(results)

        label_axes(self.ax_urbach, xlabel="Energy (eV)")
        self.ax_urbach.set_ylabel("ln(IQE)")
        label_axes(self.ax_urbach, title="Urbach tail")
        if urbach_windows:
            lo = min(w[0] for w in urbach_windows)
            hi = max(w[1] for w in urbach_windows)
            pad = max(0.05, 0.25 * (hi - lo))
            x_lo, x_hi = min(1.45, lo - pad), max(1.7, hi + pad)
        else:
            x_lo, x_hi = 1.45, 1.7
        # The right edge is 1.1 Eg,PV, with the gap itself marked (5.4.3). A
        # fixed 1.7 eV was the perovskite band edge and nothing else, and above
        # the gap the tail has ended: what is left there is the band itself.
        gaps = [(i, float(r.eg_pv_ev)) for i, r in enumerate(results)
                if np.isfinite(getattr(r, "eg_pv_ev", np.nan))]
        if gaps:
            x_hi = 1.1 * max(g for _, g in gaps)
            x_lo = (lo - pad) if urbach_windows else min(g for _, g in gaps) - 0.3
            if x_lo >= x_hi - 0.05:
                x_lo = x_hi - 0.3
            for i, eg in gaps:
                c = series_color(i) if len(gaps) > 1 else C_MUTED
                self.ax_urbach.axvline(eg, ls=":", lw=1.4, color=c, zorder=3)
                self.ax_urbach.text(
                    eg, 0.97, f" $E_{{g,PV}}$ = {eg:.2f} eV", rotation=90,
                    transform=self.ax_urbach.get_xaxis_transform(),
                    ha="right", va="top", fontsize=8, color=c)
        self.ax_urbach.set_xlim(x_lo, x_hi)

        # --- bottom row, strong absorption -----------------------------------
        #
        # The upper limit is the absorber's own thickness, not a constant. It
        # was 300 nm, which referred to nothing: on a 200 nm absorber the panel
        # ran half as far again as the film, and the points out there are
        # 1/alpha of a hundred micrometers and more, where the light is not
        # absorbed in the film at all and the expansion this panel reads,
        # IQE = fC(0) + fC'(0)<x>, has stopped describing anything.
        depth_max = _depth_xmax(results)
        for ax in (self.ax_strong, self.ax_moment):
            ax.set_ylabel("IQE")
            ax.set_xlim(0.0, depth_max)
            ax.set_ylim(0.0, 1.1)

        # One sentence each, with the symbols substituted after translation:
        # glued-together fragments do not survive a change of word order.
        label_axes(self.ax_strong, title="vs {x}:  intercept = {fc0}",
                   fmt={"x": MPL_ALPHA_INV, "fc0": MPL_FC0}, fontsize=10)
        if drew_moment:
            label_axes(self.ax_moment,
                       title="vs {x}, the generation-profile moment",
                       fmt={"x": MPL_MEAN_X}, fontsize=10)
        else:
            # Two different failures used to read as one. A stack with no
            # generation profile has no ⟨x⟩ at all; a stack that has one and
            # whose fit did not converge, which is what a hand-set window with
            # too few points in it produces, was reported as "no generation
            # profile" while the panel was full of points. The fit's own message
            # says which, so it is shown instead of being guessed at.
            has_depth = any(r.mean_depth_nm is not None for r in results)
            if not has_depth:
                title = "{x} unavailable: no generation profile"
                fmt = {"x": MPL_MEAN_X}
            else:
                reason = ""
                for r in results:
                    fit = getattr(r, "strong_moment", None)
                    if fit is not None and getattr(fit, "message", ""):
                        reason = str(fit.message)
                        break
                if len(reason) > 64:
                    reason = reason[:61] + "..."
                title = "vs {x}: no fit ({reason})" if reason else "vs {x}: no fit"
                fmt = {"x": MPL_MEAN_X, "reason": reason}
            label_axes(self.ax_moment, title=title, fmt=fmt, fontsize=10)
        # Side by side now, so both carry the axis label.
        self.ax_strong.tick_params(labelbottom=True)
        self.ax_strong.set_xlabel(MPL_ALPHA_INV + " (nm)")
        label_axes(self.ax_moment, xlabel="generation depth (nm)")

        for ax in self._all_axes:
            ax.grid(alpha=0.3)
        if results:
            self.ax_urbach.legend(fontsize=8)
        self.draw()


class NKPlot(FigureCanvasQTAgg):
    """
    n and k on twin axes, with the tabulated value of the computed constant
    overlaid as a dashed line when one is available, and the residual below.
    """

    def __init__(self, parent=None):
        self.fig = Figure(figsize=(8, 6), tight_layout=True)
        super().__init__(self.fig)
        self.setParent(parent)
        self.ax_n = self.fig.add_subplot(211)
        self.ax_k = self.ax_n.twinx()
        self.ax_res = self.fig.add_subplot(212, sharex=self.ax_n)

    def plot(self, result, x_mode="wavelength", log_k=False):
        from tmm.kramers_kronig import wavelength_nm_to_energy_ev

        self.ax_n.clear()
        self.ax_k.clear()
        self.ax_res.clear()

        if x_mode == "energy":
            x = wavelength_nm_to_energy_ev(result.lambda_nm)
            xlabel = "Photon energy (eV)"
        else:
            x = result.lambda_nm
            xlabel = "Wavelength (nm)"
        order = np.argsort(x)
        xs = x[order]

        computed_is_n = result.direction == "k->n"
        self.ax_n.plot(xs, result.n[order], **role_line("R"),
                       label="n (computed)" if computed_is_n else "n (input)")
        self.ax_k.plot(xs, result.k[order], **role_line("T"),
                       label="k (input)" if computed_is_n else "k (computed)")

        if result.reference is not None:
            ref_ax = self.ax_n if computed_is_n else self.ax_k
            ref_color = C_R if computed_is_n else C_T
            ref_ax.plot(xs, result.reference[order], "--", color=ref_color, alpha=0.6,
                        label=("n (tabulated)" if computed_is_n else "k (tabulated)"))

        self.ax_n.set_ylabel("n", color=C_R)
        self.ax_n.tick_params(axis="y", labelcolor=C_R)
        self.ax_k.set_ylabel("k", color=C_T)
        self.ax_k.tick_params(axis="y", labelcolor=C_T)
        if log_k:
            self.ax_k.set_yscale("log")
        self.ax_n.grid(alpha=0.3)

        handles = self.ax_n.get_legend_handles_labels()[0] + self.ax_k.get_legend_handles_labels()[0]
        labels = self.ax_n.get_legend_handles_labels()[1] + self.ax_k.get_legend_handles_labels()[1]
        self.ax_n.legend(handles, labels, fontsize=8, loc="best")
        self.ax_n.set_title(f"Kramers-Kronig: {result.direction}")

        if result.reference is not None:
            residual = (result.computed - result.reference)[order]
            self.ax_res.plot(xs, residual, **role_line("err"))
            self.ax_res.axhline(0, color=C_MUTED, lw=0.8)
            label_axes(self.ax_res, ylabel="computed - tabulated")
            self.ax_res.set_title(f"RMSE {result.rmse:.4g}, max |error| {result.max_abs_error:.4g}",
                                  fontsize=9)
        else:
            self.ax_res.text(0.5, 0.5, "No tabulated reference to compare against",
                             ha="center", va="center", transform=self.ax_res.transAxes,
                             color=C_MUTED, fontsize=9)
            label_axes(self.ax_res, ylabel="residual")
        self.ax_res.set_xlabel(xlabel)
        self.ax_res.grid(alpha=0.3)

        self.draw()


class FCPlot(FigureCanvasQTAgg):
    """
    Collection efficiency profile fC(x) through the absorber (left), and the IQE
    it implies against the measurement (right). The right panel stays empty in
    calculator mode, when there is no measurement to compare against.

    The right panel used to be titled EQE, over the integral of fC against the
    generation profile. That integral is the IQE: it is normalized to one, so
    what it returns is the fraction of the carriers generated at each wavelength
    that reach a contact, with the optics already divided out. Multiplying it by
    the absorber's own absorptance is what makes an EQE, and the panel was
    doing that to the curve while labeling it with the equation for the thing
    before the multiplication.

    Both halves are now at the IQE level, which is also the level the fit runs
    at. The measured points on this panel are EQE / (1 - R - T - A_par), so
    every optical quantity has been removed from both sides and what is left to
    compare is transport against transport.
    """

    def __init__(self, parent=None):
        self.fig = Figure(figsize=(11, 4), tight_layout=True)
        super().__init__(self.fig)
        self.setParent(parent)
        self.ax_fc = self.fig.add_subplot(121)
        self.ax_eqe = self.fig.add_subplot(122)
        placeholder(self.ax_fc, "Pick a model and click Calculate")
        placeholder(self.ax_eqe,
                    "The measured IQE appears here once a device is loaded")

    def set_fc_ylim(self, mode: str, lo=None, hi=None):
        """The y range of the fC(x) panel: "unit" (0 to 1, widened to the curve),
        "fit" (the curve alone, so a shallow U shape fills the panel) or
        "manual" (lo to hi). Applied at once if a curve is drawn."""
        self._fc_ylim = (mode, lo, hi)
        if getattr(self, "_fc_last", None) is not None:
            self._apply_fc_ylim()
            self.draw()

    def _apply_fc_ylim(self):
        fc = self._fc_last
        mode, lo, hi = getattr(self, "_fc_ylim", ("unit", None, None))
        if mode == "manual" and lo is not None and hi is not None and hi > lo:
            self.ax_fc.set_ylim(lo, hi)
        elif mode == "fit" and fc.size:
            a, b = float(np.nanmin(fc)), float(np.nanmax(fc))
            pad = max(0.05 * (b - a), 1e-3)
            self.ax_fc.set_ylim(a - pad, b + pad)
        else:
            self.ax_fc.set_ylim(min(-0.02, float(np.min(fc)) * 1.05),
                                max(1.02, float(np.max(fc)) * 1.05))

    def plot(self, x_nm, fc, eqe_curves=None, eqe_measured=None, level="IQE",
             denominator="1-R-T-A_{par}", measured_sigma=None):
        # `denominator` names what the measured points were divided by. It used
        # to be written into the title as a constant, so with the whole device
        # selected the panel said EQE/(1-R-T-A_par) over points that were
        # EQE/(1-R-T): a caption describing a different quantity from the one
        # plotted under it.
        self.ax_fc.clear()
        self.ax_eqe.clear()

        self.ax_fc.plot(x_nm, fc, color=C_R, lw=2)
        self.ax_fc.axhline(1.0, color=C_MUTED, lw=0.8, ls=":")
        label_axes(self.ax_fc, xlabel="Position from the front of the absorber (nm)")
        self.ax_fc.set_ylabel(r"$f_C(x)$")
        self._fc_last = np.asarray(fc, dtype=float)
        self._apply_fc_ylim()
        self.ax_fc.grid(alpha=0.3)
        self.ax_fc.set_title(f"$f_C(0)$ = {fc[0]:.3f},   $f_C(d)$ = {fc[-1]:.3f}")

        drew = False
        if eqe_measured is not None:
            # With errors stated, the points carry them: the fit was weighted by
            # these bars, and a curve that misses a point by less than its bar
            # is not missing it.
            if measured_sigma is not None:
                self.ax_eqe.errorbar(eqe_measured[0], eqe_measured[1],
                                     yerr=measured_sigma, fmt="o", ms=2.5,
                                     alpha=0.6, elinewidth=0.8, capsize=0,
                                     color=marker_color(),
                                     label=f"{level} (measured, ±σ)")
            else:
                self.ax_eqe.plot(eqe_measured[0], eqe_measured[1], "o", ms=2.5,
                                 alpha=0.5, color=marker_color(),
                                 label=f"{level} (measured)")
            drew = True
        for label, (lam, y) in (eqe_curves or {}).items():
            style = "--" if "start" in label.lower() else "-"
            self.ax_eqe.plot(lam, y, style, lw=1.8, label=label)
            drew = True
        label_axes(self.ax_eqe, xlabel="Wavelength (nm)")
        self.ax_eqe.set_ylabel(level)
        # Fixed rather than autoscaled. Both quantities are bounded by one, so
        # a panel that rescales itself to whatever the fit happened to produce
        # makes two runs impossible to compare by eye and hides the fact that a
        # curve has gone somewhere it cannot go. The 1.1 leaves room to see it
        # when it does.
        self.ax_eqe.set_ylim(0.0, 1.1)
        self.ax_eqe.grid(alpha=0.3)
        if drew:
            self.ax_eqe.legend(fontsize=8)
            # G is normalized to unit integral at every wavelength, so this
            # integral is a weighted average of fC over the absorber and lands
            # between 0 and 1: an IQE. The measured points beside it are
            # EQE/(1-R-T-A_par), which is the same quantity.
            if level == "IQE":
                # the denominator goes inside the math, or "A_{par}" is drawn
                # as those seven characters (it was, until 5.4.7)
                denom = denominator.replace("A_{par}", r"A_{\mathrm{par}}")
                self.ax_eqe.set_title(
                    r"IQE $= \int f_C(x)\, G(x,\lambda)\, dx$"
                    "\n" r"measured as EQE$\,/\,(" + denom + r")$", fontsize=9)
            else:
                self.ax_eqe.set_title(
                    r"EQE $= A_{active}(\lambda) \int f_C(x)\, G(x,\lambda)\, dx$")
        else:
            self.ax_eqe.text(0.5, 0.5, f"Load a measurement to compare {level}",
                             ha="center", va="center", transform=self.ax_eqe.transAxes,
                             color=C_MUTED, fontsize=9)
        self.draw()


class BandgapPlot(FigureCanvasQTAgg):
    """
    Left: Tauc plot of the tabulated k, before and after the shift, with the
    extrapolated intercepts marked. Right: dEQE/dE for each measured device,
    whose peak defines Eg,PV.
    """

    def __init__(self, parent=None):
        self.fig = Figure(figsize=(11, 4), tight_layout=True)
        super().__init__(self.fig)
        self.setParent(parent)
        self.ax_tauc = self.fig.add_subplot(121)
        self.ax_deriv = self.fig.add_subplot(122)

    def plot(self, tauc, tauc_shifted, results, material, target_ev=None, delta_nm=None,
             tauc_target_ev=None):
        self.ax_tauc.clear()
        self.ax_deriv.clear()

        if tauc is not None and tauc.energy is not None:
            self._draw_tauc(tauc, C_R, f"{material} (as tabulated)")
            if tauc_shifted is not None and tauc_shifted.energy is not None:
                self._draw_tauc(tauc_shifted, C_A,
                                f"shifted {delta_nm:+.1f} nm" if delta_nm is not None else "shifted")
        if target_ev is not None:
            self.ax_tauc.axvline(target_ev, color=C_ERR, ls="--", lw=1.5,
                                 label=rf"$E_{{g,PV}}$ = {target_ev:.3f} eV")
        # 5.4.15: the Tauc gap that puts the modeled edge on the measured one,
        # which is what the shift is solved for and no longer E_g,PV itself
        if tauc_target_ev is not None and np.isfinite(tauc_target_ev) and (
                target_ev is None or abs(tauc_target_ev - target_ev) > 1e-4):
            self.ax_tauc.axvline(tauc_target_ev, color=C_ERR, ls=":", lw=1.5,
                                 label=rf"Tauc target = {tauc_target_ev:.3f} eV")

        p = tauc.exponent if tauc is not None else 2.0
        label_axes(self.ax_tauc, xlabel="Photon energy (eV)")
        # "lpha" preceded by an invisible BEL byte is what an un-raw "\alpha"
        # leaves behind. The r prefix was added later, by which time the damaged
        # text was already saved in the source, so it looked correct on review.
        # Mathtext refuses to parse it, and because the figure is drawn from
        # inside a Qt slot the ValueError took the whole application down instead
        # of reporting itself.
        self.ax_tauc.set_ylabel(rf"$(\alpha E)^{{{p:g}}}$")
        label_axes(self.ax_tauc, title="Tauc plot of the tabulated k")
        self.ax_tauc.grid(alpha=0.3)
        self.ax_tauc.legend(fontsize=8)
        if tauc is not None and np.isfinite(tauc.eg_ev):
            lo = tauc.eg_ev - 0.25
            hi = (tauc.fit_window_ev[1] if tauc.fit_window_ev else tauc.eg_ev + 0.3) + 0.15
            self.ax_tauc.set_xlim(lo, hi)
            inside = (tauc.energy >= lo) & (tauc.energy <= hi)
            if inside.any():
                self.ax_tauc.set_ylim(0, float(np.nanmax(tauc.tauc_y[inside])) * 1.1)

        drew = False
        for i, r in enumerate(results or []):
            from tmm.bandgap import eg_pv_from_eqe
            eg = eg_pv_from_eqe(r.wavelength_nm, r.eqe)
            if eg.energy is None:
                continue
            self.ax_deriv.plot(eg.energy, eg.derivative, lw=1.4, color=f"C{i%10}",
                               label=f"{r.label}: {eg.eg_ev:.3f} eV")
            if np.isfinite(eg.eg_ev):
                self.ax_deriv.axvline(eg.eg_ev, color=f"C{i%10}", ls=":", lw=1)
            drew = True
        label_axes(self.ax_deriv, xlabel="Photon energy (eV)")
        label_axes(self.ax_deriv, ylabel="dEQE / dE  (1/eV)")
        self.ax_deriv.set_title(r"$E_{g,PV}$ from the EQE edge")
        self.ax_deriv.grid(alpha=0.3)
        if drew:
            self.ax_deriv.legend(fontsize=8)
            if target_ev is not None:
                self.ax_deriv.set_xlim(target_ev - 0.35, target_ev + 0.35)
        else:
            self.ax_deriv.text(0.5, 0.5, "No measured EQE with a usable edge",
                               ha="center", va="center", transform=self.ax_deriv.transAxes,
                               color=C_MUTED, fontsize=9)
        self.draw()

    def _draw_tauc(self, tauc, color, label):
        self.ax_tauc.plot(tauc.energy, tauc.tauc_y, color=color, lw=1.6, label=label)
        if np.isfinite(tauc.eg_ev) and tauc.fit_window_ev:
            x = np.linspace(tauc.eg_ev, tauc.fit_window_ev[1], 50)
            self.ax_tauc.plot(x, tauc.fit_slope * x + tauc.fit_intercept, "--",
                              color=color, lw=1.2, alpha=0.8)
            self.ax_tauc.plot([tauc.eg_ev], [0], "o", color=color, ms=7)
            self.ax_tauc.annotate(f"{tauc.eg_ev:.3f} eV", (tauc.eg_ev, 0),
                                  textcoords="offset points", xytext=(4, 10),
                                  fontsize=8, color=color)


class LandscapePlot(FigureCanvasQTAgg):
    """
    A fit's cost surface. One axis gives a curve with the indistinguishable band
    shaded; two axes give a heatmap with that band outlined, which is where a
    trade-off shows up as a valley rather than a basin.
    """

    def __init__(self, parent=None):
        self.fig = Figure(figsize=(11, 4.5), tight_layout=True)
        super().__init__(self.fig)
        self.setParent(parent)
        self._colorbar = None

    def plot(self, result, region=None, extra_key=None):
        self.fig.clear()
        if result.ndim == 1:
            self._plot_1d(result, region, extra_key)
        else:
            self._plot_2d(result, region, extra_key)
        self.draw()

    def _plot_1d(self, result, region, extra_key):
        ax = self.fig.add_subplot(121)
        axis = result.axes[0]
        ax.plot(axis.values, result.cost, "o-", ms=3, color=C_ERR)
        if region is not None:
            lo, hi = region["spans"][axis.key]
            ax.axvspan(lo, hi, color=C_ERR, alpha=0.12)
            ax.axhline(region["threshold"], color=C_MUTED, ls=":", lw=1)
        ax.set_xlabel(axis.label)
        label_axes(ax, ylabel="cost")
        label_axes(ax, title="Cost")
        ax.grid(alpha=0.3)
        if axis.log:
            ax.set_xscale("log")

        ax2 = self.fig.add_subplot(122)
        if extra_key and extra_key in result.extras:
            ax2.plot(axis.values, result.extras[extra_key], "o-", ms=3, color=C_R)
            if region is not None:
                lo, hi = region["spans"][axis.key]
                ax2.axvspan(lo, hi, color=C_ERR, alpha=0.12)
            ax2.set_ylabel(extra_key)
            ax2.set_title(f"{extra_key} across the scan")
        else:
            ax2.text(0.5, 0.5, "no reported quantity selected", ha="center", va="center",
                     transform=ax2.transAxes, color=C_MUTED, fontsize=9)
        ax2.set_xlabel(axis.label)
        ax2.grid(alpha=0.3)
        if axis.log:
            ax2.set_xscale("log")

    def _plot_2d(self, result, region, extra_key):
        ax = self.fig.add_subplot(121)
        a0, a1 = result.axes
        # cost is indexed [axis0, axis1]; pcolormesh wants (X=axis1, Y=axis0)
        mesh = ax.pcolormesh(a1.values, a0.values, result.cost, shading="auto",
                             cmap="viridis")
        self.fig.colorbar(mesh, ax=ax, label="cost")
        if region is not None:
            ax.contour(a1.values, a0.values, region["mask"].astype(float),
                       levels=[0.5], colors="white", linewidths=1.6)
        idx = result.best_index()
        if idx is not None:
            ax.plot([a1.values[idx[1]]], [a0.values[idx[0]]], "r*", ms=13)
        ax.set_xlabel(a1.label)
        ax.set_ylabel(a0.label)
        label_axes(ax, title="Cost surface (white outline: indistinguishable)")
        if a0.log:
            ax.set_yscale("log")
        if a1.log:
            ax.set_xscale("log")

        ax2 = self.fig.add_subplot(122)
        if extra_key and extra_key in result.extras:
            m2 = ax2.pcolormesh(a1.values, a0.values, result.extras[extra_key],
                                shading="auto", cmap="magma")
            self.fig.colorbar(m2, ax=ax2, label=extra_key)
            if region is not None:
                ax2.contour(a1.values, a0.values, region["mask"].astype(float),
                            levels=[0.5], colors="white", linewidths=1.6)
            ax2.set_title(f"{extra_key} over the same grid")
        else:
            ax2.text(0.5, 0.5, "no reported quantity selected", ha="center", va="center",
                     transform=ax2.transAxes, color=C_MUTED, fontsize=9)
        ax2.set_xlabel(a1.label)
        ax2.set_ylabel(a0.label)
        if a0.log:
            ax2.set_yscale("log")
        if a1.log:
            ax2.set_xscale("log")


class LossBudgetPlot(FigureCanvasQTAgg):
    """Waterfall of the photocurrent: incident at the left, each loss stepping
    down, what reaches the absorber at the right."""

    def __init__(self, parent=None):
        # 3.5 in tall, not 4.5: with the table above it the taller figure made the
        # dialog's content higher than the dialog, and the bar labels sat below
        # the fold (2026-11-12)
        self.fig = Figure(figsize=(10, 3.5), layout="constrained")
        super().__init__(self.fig)
        self.setParent(parent)
        self.ax = self.fig.add_subplot(111)

    def plot(self, budget):
        self.ax.clear()
        bars = budget.waterfall()
        colors = {"incident": C_R, "loss": C_ERR, "output": C_A}
        labels = []
        for i, (name, bottom, height, kind) in enumerate(bars):
            self.ax.bar(i, height, bottom=bottom, color=colors.get(kind, C_MUTED),
                        edgecolor=marker_color(), linewidth=0.6, width=0.68)
            top = bottom + height
            self.ax.text(i, top + 0.012 * max(budget.incident, 1e-9),
                         f"{height:.2f}", ha="center", va="bottom", fontsize=8)
            # long names wrap onto a second line; at full length and a slant
            # they ran off the bottom of the figure
            import textwrap
            labels.append("\n".join(textwrap.wrap(
                name.replace("Absorbed in ", ""), 18)[:3]))
        self.ax.set_xticks(range(len(bars)))
        self.ax.set_xticklabels(labels, rotation=0, ha="center", fontsize=8)
        label_axes(self.ax, ylabel="Photocurrent (mA/cm$^2$)")
        self.ax.set_title(
            f"Optical loss budget: {budget.absorber:.2f} of {budget.incident:.2f} "
            f"mA/cm$^2$ reaches the absorber "
            f"({100*budget.absorber/max(budget.incident,1e-9):.1f}%)")
        self.ax.grid(alpha=0.3, axis="y")
        self.draw()


class UncertaintyPlot(FigureCanvasQTAgg):
    """
    What the optical-constant uncertainty does to the two extracted numbers.

    The intercept and the slope are drawn side by side because the point of the
    figure is that they do not respond the same way. A multiplicative error in k
    rescales the alpha^-1 axis, which moves the slope and leaves the intercept
    alone, so the left histogram is usually far narrower in relative terms than
    the right one. Both are drawn as fractions of their own median so the two
    panels can be read against each other.

    The dashed line is the unperturbed answer and the shaded band is the central
    95% of the realizations.
    """

    def __init__(self, parent=None):
        self.fig = Figure(figsize=(11, 3.8), tight_layout=True)
        super().__init__(self.fig)
        self.setParent(parent)
        self.ax_fc0 = self.fig.add_subplot(121)
        self.ax_slope = self.fig.add_subplot(122)

    def plot(self, propagated):
        self.ax_fc0.clear()
        self.ax_slope.clear()

        panels = (
            (self.ax_fc0, propagated.fc0, propagated.baseline_fc0,
             propagated.fc0_interval, r"$f_C(0)$", C_R, "{:.4f}"),
            (self.ax_slope, propagated.fc_prime, propagated.baseline_fc_prime,
             propagated.fc_prime_interval, r"$f_C'(0)$  (nm$^{-1}$)", C_A, "{:.2e}"),
        )
        for ax, values, base, interval, label, color, fmt in panels:
            v = np.asarray(values, dtype=float)
            v = v[np.isfinite(v)]
            if v.size < 2:
                ax.text(0.5, 0.5, "not enough usable realizations",
                        ha="center", va="center", transform=ax.transAxes,
                        color=C_MUTED, fontsize=9)
                ax.set_xlabel(label)
                continue

            bins = max(min(int(np.sqrt(v.size) * 1.5), 40), 8)
            ax.hist(v, bins=bins, color=color, alpha=0.75,
                    edgecolor=marker_color(), linewidth=0.4)
            lo, hi = interval
            if np.isfinite(lo) and np.isfinite(hi):
                ax.axvspan(lo, hi, color=color, alpha=0.15)
            if np.isfinite(base):
                ax.axvline(base, color=C_ERR, ls="--", lw=1.4,
                           label=f"unperturbed {fmt.format(base)}")
                ax.legend(fontsize=8, loc="upper right")
            ax.set_xlabel(label)
            label_axes(ax, ylabel="realisations")
            ax.grid(alpha=0.3, axis="y")

            # the relative spread, which is the quantity the two panels share
            med = float(np.median(v))
            sd = float(v.std(ddof=1))
            rel = abs(sd / med) * 100 if med else float("nan")
            ax.set_title(f"sigma {fmt.format(sd)}"
                         + (f"  ({rel:.1f}% relative)" if np.isfinite(rel) else ""),
                         fontsize=9)

        self.draw()


class SigmaScanPlot(FigureCanvasQTAgg):
    """
    Roughness scan: how much the reflectance match improves with sigma (left),
    and what that choice costs you in the answer, fc(0) and Tf (right). The
    shaded band marks the sigma values that fit the reflectance essentially as
    well as the best one, which is the region the measurement cannot resolve.
    """

    def __init__(self, parent=None):
        self.fig = Figure(figsize=(11, 4), tight_layout=True)
        super().__init__(self.fig)
        self.setParent(parent)
        self.ax_rmse = self.fig.add_subplot(121)
        self.ax_out = self.fig.add_subplot(122)
        self.ax_tf = self.ax_out.twinx()

    def plot(self, points, span=None, fit_ran: bool = True):
        self.ax_rmse.clear()
        self.ax_out.clear()
        self.ax_tf.clear()

        sigma = [p.sigma for p in points]
        rmse = [p.rmse for p in points]
        fc0 = [p.fc0 for p in points]
        tf = [p.Tf_mean for p in points]
        thickness = [p.absorber_thickness_nm for p in points]

        self.ax_rmse.plot(sigma, rmse, "o-", color=C_ERR, label="R RMSE")
        label_axes(self.ax_rmse, xlabel="sigma (nm)")
        self.ax_rmse.set_ylabel("RMSE vs measured R", color=C_ERR)
        self.ax_rmse.tick_params(axis="y", labelcolor=C_ERR)
        self.ax_rmse.grid(alpha=0.3)

        if fit_ran:
            ax_d = self.ax_rmse.twinx()
            ax_d.plot(sigma, thickness, "s--", color=C_MUTED, ms=4, label="fitted absorber d")
            ax_d.set_ylabel("fitted absorber thickness (nm)", color=C_MUTED)
            ax_d.tick_params(axis="y", labelcolor=C_MUTED)

        if span is not None:
            lo, hi, d_lo, d_hi = span
            self.ax_rmse.axvspan(lo, hi, color=C_ERR, alpha=0.12)
            self.ax_out.axvspan(lo, hi, color=C_ERR, alpha=0.12)
            self.ax_rmse.set_title(f"sigma {lo:g} to {hi:g} nm fit R within 5% of best")
        else:
            label_axes(self.ax_rmse, title="Reflectance match vs roughness")
        self.ax_out.plot(sigma, fc0, "o-", color=C_R, label=r"$f_C(0)$")
        label_axes(self.ax_out, xlabel="sigma (nm)")
        self.ax_out.set_ylabel(r"$f_C(0)$", color=C_R)
        self.ax_out.tick_params(axis="y", labelcolor=C_R)
        self.ax_out.grid(alpha=0.3)

        self.ax_tf.plot(sigma, tf, "^--", color=C_A, ms=5, label=r"mean $T_f$")
        self.ax_tf.set_ylabel(r"mean $T_f$", color=C_A)
        self.ax_tf.tick_params(axis="y", labelcolor=C_A)
        label_axes(self.ax_out, title="Effect on the extracted answer")
        self.draw()


class SweepPlot(FigureCanvasQTAgg):
    """J_SC,max against one layer thickness as a curve, or two as a heatmap
    or a 3D surface."""

    def __init__(self, parent=None):
        self.fig = Figure(figsize=(6, 5), tight_layout=True)
        super().__init__(self.fig)
        self.setParent(parent)
        self.ax = self.fig.add_subplot(111)
        self._colorbar = None
        placeholder(self.ax, "Choose the layers to sweep, then click Run sweep")

    def plot_2d(self, a_values, a_label, b_values, b_label, grid, z_label,
                zlim=None):
        """zlim = (low, high) for the color scale, or None to let the data set it.

        Matplotlib scales a mesh to the range the data happens to cover, which
        makes two sweeps of the same stack incomparable by eye: a map running
        from 21.4 to 21.9 mA/cm2 and one running from 4 to 22 are drawn with the
        same colors end to end. A fixed floor at zero is what lets a reader see
        that a sweep barely moves.
        """
        self.fig.clear()
        self.ax = self.fig.add_subplot(111)
        vmin, vmax = (zlim if zlim else (None, None))
        mesh = self.ax.pcolormesh(b_values, a_values, grid, shading="auto",
                                  cmap="viridis", vmin=vmin, vmax=vmax)
        self.ax.set_xlabel(b_label)
        self.ax.set_ylabel(a_label)
        self.ax.set_title(z_label)
        self._colorbar = self.fig.colorbar(mesh, ax=self.ax, label=z_label)
        self.draw()

    def plot_1d(self, x_values, x_label, y_values, y_label):
        """One layer swept, drawn as a curve with its maximum marked.

        The marker is the point of the sweep: a thickness scan is run to find
        where the photocurrent peaks, and reading that off a curve by eye is
        exactly the step the user would otherwise do by hand.
        """
        self.fig.clear()
        self.ax = self.fig.add_subplot(111)
        self._colorbar = None
        self.ax.plot(x_values, y_values, lw=1.8)
        best = int(np.argmax(y_values))
        self.ax.plot([x_values[best]], [y_values[best]], "o", ms=7,
                     color=self.ax.lines[0].get_color())
        self.ax.annotate(f"{y_values[best]:.2f} mA/cm²\nat {x_values[best]:.1f} nm",
                         xy=(x_values[best], y_values[best]),
                         xytext=(6, -6), textcoords="offset points",
                         va="top", fontsize=8)
        self.ax.set_xlabel(x_label)
        self.ax.set_ylabel(y_label)
        self.ax.grid(True, alpha=0.3)
        self.draw()

    def plot_3d(self, a_values, a_label, b_values, b_label, grid, z_label):
        self.fig.clear()
        self.ax = self.fig.add_subplot(111, projection="3d")
        B, A = np.meshgrid(b_values, a_values)
        surf = self.ax.plot_surface(B, A, grid, cmap="viridis", edgecolor="none")
        self.ax.set_xlabel(b_label)
        self.ax.set_ylabel(a_label)
        self.ax.set_zlabel(z_label)
        self.fig.colorbar(surf, ax=self.ax, shrink=0.6, label=z_label)
        self.draw()


class ExtractPlot(FigureCanvasQTAgg):
    """
    The n,k extraction, in six panels.

    Top row is the fit itself, reflectance and transmittance beside each other.
    Middle row is the residual for each, on its own scale, because a residual
    plotted inside a panel that spans 0 to 90% is invisible at the 1 pp level
    where the interesting structure lives. Bottom row is the answer, n and k.

    The residual row is the one to read first. A fit that is good everywhere
    except one band means something specific about that band; a fit that is
    uniformly poor means the model is too small or the sample is not a single
    uniform film. Neither is visible in the top row, where both look fine.
    """

    def __init__(self, parent=None):
        self.fig = Figure(figsize=(9, 8), layout="constrained")
        super().__init__(self.fig)
        self.setParent(parent)
        grid = self.fig.add_gridspec(3, 2, height_ratios=(1.0, 0.6, 1.0))
        self.ax_r = self.fig.add_subplot(grid[0, 0])
        self.ax_t = self.fig.add_subplot(grid[0, 1])
        self.ax_rr = self.fig.add_subplot(grid[1, 0], sharex=self.ax_r)
        self.ax_tr = self.fig.add_subplot(grid[1, 1], sharex=self.ax_t)
        self.ax_n = self.fig.add_subplot(grid[2, 0], sharex=self.ax_r)
        self.ax_k = self.fig.add_subplot(grid[2, 1], sharex=self.ax_t)
        for ax, what in ((self.ax_r, "Reflectance"), (self.ax_t, "Transmittance"),
                         (self.ax_rr, "R residual"), (self.ax_tr, "T residual"),
                         (self.ax_n, "n"), (self.ax_k, "k")):
            placeholder(ax, what)

    def plot(self, result, references=None, log_k=True):
        """
        references: optional {label: (n, k)} already interpolated onto
        result.lam_nm, drawn dashed so the extracted constants can be read
        against whatever the stack is currently using.
        """
        for ax in (self.ax_r, self.ax_t, self.ax_rr, self.ax_tr,
                   self.ax_n, self.ax_k):
            ax.clear()
        x = result.lam_nm

        for ax, meas, model, color, name in (
                (self.ax_r, result.R_meas, result.R_model, C_R, "R"),
                (self.ax_t, result.T_meas, result.T_model, C_T, "T")):
            ax.plot(x, 100 * meas, "o", ms=2.2, color=color, alpha=0.45,
                    label=f"{name} measured")
            ax.plot(x, 100 * model, lw=1.6, label=f"{name} model",
                    **role_line(name))
            ax.set_ylabel(f"{name} (%)")
            ax.legend(loc="best", fontsize=8)

        for ax, meas, model, color, name in (
                (self.ax_rr, result.R_meas, result.R_model, C_R, "R"),
                (self.ax_tr, result.T_meas, result.T_model, C_T, "T")):
            ax.axhline(0.0, color=C_MUTED, lw=0.8)
            ax.plot(x, 100 * (model - meas), lw=1.2, **role_line("err"))
            ax.set_ylabel(f"{name} residual (pp)")
            label_axes(ax, xlabel="Wavelength (nm)")
        self.ax_n.plot(x, result.n, "-", lw=1.8, color=C_R, label="n extracted")
        if result.n_sigma is not None:
            self.ax_n.fill_between(x, result.n - result.n_sigma,
                                   result.n + result.n_sigma,
                                   color=C_R, alpha=0.18, lw=0)
        self.ax_k.plot(x, result.k, "-", lw=1.8, color=C_T, label="k extracted")
        if result.k_sigma is not None:
            self.ax_k.fill_between(x, np.maximum(result.k - result.k_sigma, 1e-6),
                                   result.k + result.k_sigma,
                                   color=C_T, alpha=0.18, lw=0)

        for j, (label, (n_ref, k_ref)) in enumerate(sorted((references or {}).items())):
            # dashed in every theme, so a reference curve never reads as the
            # extracted one; its own dash pattern in the theme that has them
            style = series_style(j, dashed=True)
            self.ax_n.plot(x, n_ref, lw=1.2, alpha=0.85, label=label, **style)
            self.ax_k.plot(x, k_ref, lw=1.2, alpha=0.85, label=label, **style)

        self.ax_n.set_ylabel("n")
        self.ax_k.set_ylabel("k")
        if log_k and np.any(result.k > 0):
            self.ax_k.set_yscale("log")
        for ax in (self.ax_n, self.ax_k):
            label_axes(ax, xlabel="Wavelength (nm)")
            ax.legend(loc="best", fontsize=8)

        self.fig.suptitle(
            f"d = {result.thickness_nm:.1f} nm"
            + (f" +/- {result.thickness_sigma:.1f}"
               if np.isfinite(result.thickness_sigma) else "")
            + f"    R RMSE {100*result.r_rmse:.2f} pp"
            f"    T RMSE {100*result.t_rmse:.2f} pp", fontsize=10)
        self.draw()

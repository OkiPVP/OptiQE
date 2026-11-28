"""
Figures for the Documentation tab, computed rather than drawn.

Every plot here runs the same code the application runs, on the bundled example
device and the bundled optical constants. That is the point: a hand-drawn
illustration of a Tauc fit drifts away from what the tool actually does the first
time the fit changes, and nobody notices. These cannot drift, because if the
method changes the picture changes with it. If one fails to build it is left out
rather than allowed to break the tab.

They are registered as document resources under `figure:NAME`, so the Markdown
can reference one as `![caption](figure:tauc)` and stay plain text on disk.
"""

from __future__ import annotations

import io

import numpy as np

from .i18n import chart_font, tr_chart as tr

#: rendered width in pixels at scale 1, which is the size the figure occupies
#: in the document. The pixels it is drawn with are this times the scale below.
WIDTH_PX = 760
DPI = 110

#: How many pixels are drawn per document pixel. A figure drawn one for one is
#: soft on any screen with display scaling, because the window is painted into
#: more device pixels than the document has, and at 150% a 760 px image is
#: stretched across 1140 of them. Drawing it larger and telling Qt the ratio
#: keeps the same size on the page with the detail to fill the screen. Set by
#: `build`, read by `_canvas`, so the five builders do not each have to carry it.
_SCALE = 1.0


def _canvas(palette, w=WIDTH_PX, h=300):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    # The figure is the same number of inches whatever the scale: only the dots
    # per inch change, so the layout, the fonts and the line widths are
    # identical and the result is the same picture with more pixels in it.
    dpi = DPI * _SCALE
    fig, ax = plt.subplots(figsize=(w / DPI, h / DPI), dpi=dpi)
    bg = palette.get("fig_bg", "#FFFFFF")
    fg = palette.get("text", "#161616")
    edge = palette.get("axes_edge", "#8D8D8D")
    grid = palette.get("grid", "#E0E0E0")
    fig.patch.set_facecolor(bg)
    ax.set_facecolor(bg)
    for s in ax.spines.values():
        s.set_color(edge)
    ax.tick_params(colors=fg, labelsize=8)
    ax.xaxis.label.set_color(fg)
    ax.yaxis.label.set_color(fg)
    ax.title.set_color(fg)
    ax.grid(True, color=grid, linewidth=0.6, alpha=0.7)
    ax.set_axisbelow(True)
    return fig, ax


def _png(fig) -> bytes:
    # The language decides the font, not the palette: a Chinese label drawn in
    # matplotlib's own font is a row of empty boxes. Applied to the text objects
    # of this figure rather than to rcParams, which would leak into every figure
    # the application draws afterwards.
    family = chart_font()
    if family:
        # A list, not a name: matplotlib falls back glyph by glyph, so the CJK
        # font draws the words and the default font still draws the ⟨⟩ and the
        # subscripts it does not carry.
        stack = [family, "DejaVu Sans"]
        for text in fig.findobj(match=lambda o: hasattr(o, "set_fontfamily")):
            try:
                text.set_fontfamily(stack)
            except Exception:
                pass
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=fig.get_facecolor(),
                bbox_inches="tight", pad_inches=0.12)
    import matplotlib.pyplot as plt
    plt.close(fig)
    return buf.getvalue()


def _colors(palette):
    from . import theme
    return list(getattr(theme, "DATA_COLORS", ("#648FFF", "#DC267F", "#FFB000",
                                               "#785EF0", "#FE6100")))


# --------------------------------------------------------------- the figures

def fig_nk(db, palette):
    """n and k of one absorber, k on a log scale, which is where a floor shows."""
    from tmm.bandgap import ABSORPTION_FLOOR_CM1  # noqa: F401
    name = "MAPbI₃ [1.61] (Haddad 2020)"
    lam = np.arange(320.0, 1000.0, 2.0)
    n = db.nk(name, lam)
    c = _colors(palette)
    fig, ax = _canvas(palette, h=300)
    ax.plot(lam, n.real, color=c[0], lw=1.8, label="n")
    ax.set_xlabel(tr("Wavelength (nm)"))
    ax.set_ylabel("n", color=c[0])
    ax2 = ax.twinx()
    ax2.semilogy(lam, np.maximum(n.imag, 1e-8), color=c[1], lw=1.8, label="k")
    ax2.set_ylabel("k", color=c[1])
    ax2.tick_params(colors=palette.get("text", "#161616"), labelsize=8)
    for s in ax2.spines.values():
        s.set_color(palette.get("axes_edge", "#8D8D8D"))
    ax.set_title(f"{name}: " + tr("n linear, k logarithmic"), fontsize=9)
    return _png(fig)


def fig_kk(db, palette):
    """The measured n against the one the Kramers-Kronig transform implies."""
    from tmm.nk_quality import kk_consistency
    name = "MAPbI₃ [1.61] (Haddad 2020)"
    lam = np.arange(330.0, 1000.0, 2.0)
    nk = db.nk(name, lam)
    res = kk_consistency(lam, nk.real, nk.imag)
    c = _colors(palette)
    fig, ax = _canvas(palette, h=300)
    ax.plot(lam, nk.real, color=c[0], lw=1.8, label=tr("n, measured"))
    implied = getattr(res, "n_kk", None)
    if implied is not None and np.size(implied) == np.size(lam):
        ax.plot(lam, implied, color=c[1], lw=1.6, ls="--",
                label=tr("n from k, by transform"))
    ax.set_xlabel(tr("Wavelength (nm)"))
    ax.set_ylabel("n")
    ax.legend(fontsize=8, frameon=False,
              labelcolor=palette.get("text", "#161616"))
    ax.set_title(tr("Kramers-Kronig consistency") + f": {res.label()}", fontsize=9)
    return _png(fig)


def fig_tauc(db, palette):
    """A Tauc plot with the window the search actually chose."""
    from tmm.bandgap import absorption_coefficient, energy_ev, tauc_bandgap
    name = "MAPbI₃ [1.61] (Haddad 2020)"
    lam = np.arange(330.0, 900.0, 1.0)
    nk = db.nk(name, lam)
    a = absorption_coefficient(nk.imag, lam)
    E = energy_ev(lam)
    y = (a * E) ** 2
    res = tauc_bandgap(lam, nk.imag, exponent=2.0)
    c = _colors(palette)
    fig, ax = _canvas(palette, h=300)
    ax.plot(E, y, color=c[0], lw=1.6, label=r"$(\alpha E)^2$")
    # `fit_window_ev`, not `window_ev`. Read under the wrong name this silently
    # returned (None, None), so the figure drew the curve and the gap line and
    # left out both the linear region and the extrapolation, which are the two
    # things a Tauc plot exists to show.
    lo, hi = getattr(res, "fit_window_ev", (None, None)) or (None, None)
    if lo and hi:
        m = (E >= lo) & (E <= hi)
        if m.any():
            ax.plot(E[m], y[m], color=c[1], lw=3.0, solid_capstyle="round",
                    label=tr("fitted linear region"))
            slope = getattr(res, "fit_slope", None)
            intercept = getattr(res, "fit_intercept", None)
            if slope is None or intercept is None:
                slope, intercept = np.polyfit(E[m], y[m], 1)
            # Drawn from the intercept out past the window, so the
            # extrapolation back to the x axis is the visible part.
            xs = np.array([res.eg_ev, hi + 0.15 * (hi - lo)])
            ax.plot(xs, slope * xs + intercept, color=c[2], lw=1.3, ls="--",
                    label=tr("extrapolation to") + " $E_{g,Tauc}$")
    ax.axvline(res.eg_ev, color=c[2], lw=1.0, ls=":")
    ax.legend(fontsize=7, loc="upper left", frameon=False)
    # Framed on the absorption edge, not on the whole tabulation. (αE)² rises by
    # orders of magnitude into the UV, so an axis that reaches 2.6 eV puts the
    # fitted window and the intercept in the bottom two percent of the panel,
    # where neither can be seen. Both are the point of the figure.
    if lo and hi:
        left, right = res.eg_ev - 0.12, hi + 0.5 * (hi - lo) + 0.08
        ax.set_xlim(left, right)
        inside = (E >= left) & (E <= right)
        if inside.any():
            ax.set_ylim(0, float(np.nanmax(y[inside])) * 1.25)
    else:
        ax.set_xlim(1.3, 2.6)
        ax.set_ylim(bottom=0)
    ax.set_xlabel(tr("Photon energy (eV)"))
    ax.set_ylabel(r"$(\alpha E)^2$")
    ax.set_title(f'{tr("Tauc gap")} {res.eg_ev:.3f} eV, '
                 + tr("fitted over the highlighted range"), fontsize=9)
    return _png(fig)


def fig_generation(db, palette):
    """Where light is absorbed in the absorber, and the mean depth."""
    from tmm.example_device import (EXAMPLE_ACTIVE, EXAMPLE_GLASS_MM,
                                    EXAMPLE_LAYERS, EXAMPLE_THICKNESSES)
    from tmm.stack import run_tmm
    lam = np.arange(350.0, 800.0, 10.0)
    n = db.stack_nk(EXAMPLE_LAYERS, lam)
    res = run_tmm(n, np.array(EXAMPLE_THICKNESSES, float), lam,
                  compute_profile=True, n0=1.0, is_front_glass=True,
                  d_front_nm=EXAMPLE_GLASS_MM * 1e6, step_nm=2.0)
    prof = res.profile
    if not prof:
        raise RuntimeError("no generation profile")
    x, G = np.asarray(prof["x"], float), np.asarray(prof["G"], float)
    start = float(np.sum(EXAMPLE_THICKNESSES[1:EXAMPLE_ACTIVE]))
    d = float(EXAMPLE_THICKNESSES[EXAMPLE_ACTIVE])
    m = (x >= start) & (x <= start + d)
    g = G[:, m].sum(axis=0)
    xr = x[m] - start
    if g.sum() <= 0:
        raise RuntimeError("flat generation")
    mean = float(np.trapezoid(xr * g, xr) / np.trapezoid(g, xr))
    c = _colors(palette)
    fig, ax = _canvas(palette, h=290)
    ax.fill_between(xr, 0, g, color=c[0], alpha=0.30)
    ax.plot(xr, g, color=c[0], lw=1.8)
    ax.axvline(mean, color=c[1], lw=1.4, ls="--")
    ax.annotate(f"⟨x⟩ = {mean:.0f} nm", (mean, g.max() * 0.92),
                xytext=(8, 0), textcoords="offset points",
                color=palette.get("text", "#161616"), fontsize=8)
    ax.set_xlabel(tr("Depth into the absorber (nm)"))
    ax.set_ylabel(tr("Generation (arb.)"))
    ax.set_title(tr("Generation profile summed over 350-800 nm"), fontsize=9)
    ax.set_xlim(0, d)
    ax.set_ylim(bottom=0)
    return _png(fig)


def fig_fc(db, palette):
    """The collection models, all normalized to the same fC(0)."""
    from tmm.fc_models import fc_diffusion
    d = 600.0
    x = np.linspace(0.0, d, 400)
    c = _colors(palette)
    fig, ax = _canvas(palette, h=290)
    for i, L in enumerate((200.0, 400.0, 800.0, 2000.0)):
        y = fc_diffusion(x, d=d, L=L, D=0.05, S=1e3, Sext=1e7)
        ax.plot(x, np.clip(y, 0, 1), color=c[i % len(c)], lw=1.8,
                label=f"L = {L:.0f} nm")
    ax.set_xlabel(tr("Depth into the absorber (nm)"))
    ax.set_ylabel(r"$f_C(x)$")
    ax.set_ylim(0, 1.02)
    ax.set_xlim(0, d)
    ax.legend(fontsize=8, frameon=False,
              labelcolor=palette.get("text", "#161616"))
    ax.set_title(tr("Collection efficiency against depth, by diffusion length"),
                 fontsize=9)
    return _png(fig)


#: name -> builder. The Markdown refers to these by `figure:<name>`.
BUILDERS = {
    "nk": fig_nk,
    "kk": fig_kk,
    "tauc": fig_tauc,
    "generation": fig_generation,
    "fc": fig_fc,
}


def build(names, db, palette, scale: float = 1.0) -> dict:
    """Render the named figures. A failure drops that one and keeps the rest.

    `scale` is how many pixels to draw per document pixel. The caller is
    expected to tell Qt the same number through `QImage.setDevicePixelRatio`,
    or the figures come out that many times too large on the page.
    """
    global _SCALE
    previous = _SCALE
    _SCALE = max(1.0, float(scale))
    out = {}
    try:
        for name in names:
            fn = BUILDERS.get(name)
            if fn is None:
                continue
            try:
                out[name] = fn(db, palette)
            except Exception:
                continue
    finally:
        _SCALE = previous
    return out

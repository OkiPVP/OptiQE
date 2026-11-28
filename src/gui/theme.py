"""
One place for how the application looks: palette, widget styling and figure
styling, in a light and a dark variant.

The palette is IBM's five color sequence, #648FFF #785EF0 #DC267F #FE6100
#FFB000, which is designed to stay distinguishable under deuteranopia, protanopia
and tritanopia. Everything with a hue comes from it: the plotted series, the
interactive accent, and the status colors. The neutrals are plain grays carrying
no hue at all, so they cannot interfere.

The palette reaches further than the plots. The consistency panel grades results
by color, so the usual green for pass and red for fail would have been the one
pair that disappears for roughly one man in twelve. Failure is magenta, warning is
amber and success is blue, all from the sequence above, and every status also
carries a word, so color is never the only channel.

Three rules shaped the widget half.

Everything is central, so a tab added later inherits the look without doing
anything.

Every sub-control is styled explicitly. The moment a stylesheet touches a
QComboBox or a QSpinBox, Qt stops drawing its sub-controls natively and falls back
to primitives: drop-down arrows, spin arrows, checkbox and radio indicators,
scrollbar handles and the combo popup all revert to plain black shapes. Styling
the parent without the children is what leaves stray black marks in an otherwise
light interface.

Indicators are drawn, not described. A stylesheet can color a checkbox but cannot
put a tick inside it, so a checked box came out as a filled square that reads as
"selected" rather than "on". The tick and the radio dot are rendered here into
small PNG files at startup and referenced from the stylesheet, which is the only
way to get a real checkmark out of Qt style sheets without shipping image assets.

The figure half matters as much. Nine plot classes had been accumulating their own
defaults, so fonts and grid weights drifted between tabs. rcParams are set at
import of plot_canvas, so a figure built by a script matches one built by the app.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from PySide6.QtGui import QFont

# --- the IBM palette --------------------------------------------------------
# The five colors, in the published order. Every hue in the application is one
# of these or a shade of one, derived below.
IBM_BLUE = "#648FFF"
IBM_PURPLE = "#785EF0"
IBM_MAGENTA = "#DC267F"
IBM_ORANGE = "#FE6100"
IBM_GOLD = "#FFB000"
DATA_COLORS = (IBM_BLUE, IBM_PURPLE, IBM_MAGENTA, IBM_ORANGE, IBM_GOLD)


def shade(hex_color: str, factor: float) -> str:
    """
    Darken (factor < 1) or lighten (factor > 1) one of the palette colors.

    Shades are derived rather than picked so that every hue in the interface
    traces back to the five published colors. The palette is tuned for fills and
    for plotted lines, which sit on a white figure; the same color used as small
    text on white needs darkening to stay legible, and on a dark background needs
    lightening.
    """
    value = hex_color.lstrip("#")
    rgb = [int(value[i:i + 2], 16) for i in (0, 2, 4)]
    if factor <= 1:
        out = [int(round(c * factor)) for c in rgb]
    else:
        out = [int(round(c + (255 - c) * (factor - 1))) for c in rgb]
    return "#" + "".join(f"{max(0, min(255, c)):02X}" for c in out)


# Neutrals carry no hue, so they cannot compete with or distort the palette.
G05, G10, G20, G30 = "#FAFAFA", "#F2F3F5", "#E3E5E8", "#C9CCD1"
G40, G50, G60 = "#A9ADB4", "#8A8F97", "#6B7178"
G70, G80, G90, G100 = "#525860", "#383D44", "#24282E", "#16191D"

LIGHT = {
    "accent": IBM_BLUE,
    "accent_dark": shade(IBM_BLUE, 0.72),      # accent text and hover on white
    "accent_soft": shade(IBM_BLUE, 1.82),
    "border": G30,
    "border_light": G20,
    "surface": "#FFFFFF",
    "panel": G10,
    "header": G20,
    "text": G100,
    "muted": G70,
    "disabled": G40,
    # Lightened from 1.82, which put the selection at #E3EBFF against a
    # #FFFFFF surface: a difference of eight values in the blue channel and
    # nothing in the other two, so a selected row was indistinguishable from
    # an unselected one across a table of white cells. #AAC1FF still takes the
    # body text color without straining.
    "select": shade(IBM_BLUE, 1.45),
    "warning": shade(IBM_ORANGE, 0.74),        # amber, legible on white
    "ok": shade(IBM_BLUE, 0.72),
    # the run action. Orange is the one palette color not already carrying a
    # meaning in the interface, so it reads as "do this" and not as a verdict.
    "run": IBM_ORANGE,
    "run_dark": shade(IBM_ORANGE, 0.82),
    "error": shade(IBM_MAGENTA, 0.86),
    "tooltip_bg": G90,
    "tooltip_fg": "#FFFFFF",
    "fig_bg": "#FFFFFF",
    "axes_edge": G50,
    "grid": G20,
    "marker": G90,
}

DARK = {
    "accent": IBM_BLUE,
    "accent_dark": shade(IBM_BLUE, 1.25),
    "accent_soft": shade(IBM_BLUE, 0.32),
    "border": "#464C54",
    "border_light": G80,
    "surface": G90,
    "panel": G100,
    "header": G80,
    "text": G05,
    "muted": "#B4B9C0",
    "disabled": G60,
    "select": shade(IBM_BLUE, 0.60),   # same reason, against a dark panel
    "warning": IBM_GOLD,
    "ok": shade(IBM_BLUE, 1.15),
    "run": IBM_ORANGE,
    "run_dark": shade(IBM_ORANGE, 1.18),
    "error": shade(IBM_MAGENTA, 1.35),
    "tooltip_bg": G20,
    "tooltip_fg": G100,
    "fig_bg": G90,
    "axes_edge": G50,
    "grid": "#343941",
    "marker": G05,
}

# The third mode. Not a different set of colors: the five above were already
# chosen to survive deuteranopia, protanopia and tritanopia, and swapping them
# for another hue wheel would not add anything. What this mode adds is a second
# channel. Every curve gets its own dash pattern and its own marker, so two
# series are told apart by shape as well as by hue, which also survives a
# black-and-white printout, a projector with the color balance off, and a
# reader with a form of color vision none of the three standard simulations
# covers. The neutrals are pushed harder at the same time, since the people who
# reach for this setting are often also the people helped by more contrast.
CB = dict(LIGHT)
CB.update({
    "border": G40,
    "border_light": G30,
    "muted": G80,
    "disabled": G50,
    "grid": G30,
    "axes_edge": G70,
    "select": shade(IBM_BLUE, 1.40),   # same reason, high-contrast palette
    "warning": shade(IBM_ORANGE, 0.62),
    "ok": shade(IBM_BLUE, 0.60),
    "error": shade(IBM_MAGENTA, 0.74),
})

PALETTES = {"light": LIGHT, "dark": DARK, "cb": CB}

# Modes in which a plotted line carries a dash pattern and a marker as well as
# a color.
PATTERN_MODES = {"cb"}

# --- shape as a second channel ----------------------------------------------
#
# Five dash patterns and five markers, paired with the five colors. Ordered so
# that neighboring series differ as much as possible in two ways at once.
#
# The color order is by relative luminance rather than the published order,
# because the published order puts purple next to magenta, and those two differ
# by 0.002 in luminance: identical in a greyscale print. This order holds the
# smallest neighboring gap at 0.11, which is the best five of these five can
# do. It is an improvement, not a fix, which is why the dashes exist.
CB_COLORS = (IBM_BLUE, IBM_GOLD, IBM_MAGENTA, IBM_ORANGE, IBM_PURPLE)

# On-off lengths in points. Solid first, then patterns that stay apart at the
# 1.9 pt line width these figures use: a long dash cannot be confused with a
# dot, and the two dash-dots differ by a whole dot.
DASHES = ((), (7, 2.5), (1, 2), (7, 2, 1.5, 2), (7, 2, 1.5, 2, 1.5, 2))
MARKERS = ("o", "s", "^", "D", "v")

# For a curve that has to read as secondary in every theme: a fit over its
# points, a reference over an extracted curve. Solid would let it compete with
# the thing it is drawn against, so it keeps a dash even where nothing else has
# one, and it stands in for the solid entry of DASHES in the pattern theme too.
SECONDARY_DASH = (5, 2)

# Fixed quantities get a fixed pattern, so R is the same shape on every tab.
# Reflectance solid, transmittance long-dashed, absorptance dash-dot, and
# anything flagging a problem dotted.
ROLE_DASH = {"R": 0, "T": 1, "A": 3, "err": 2, "alt": 4}

# Updated by apply_plot_style so plot code can read the active figure colors
# without importing a mode from every call site.
CURRENT = dict(LIGHT)
_PATTERNS = False

# Where the generated indicator images live for this session.
_ICON_DIR: Path | None = None
_ICONS: dict = {}
# Which palette is live, so a widget that draws its own icon can ask for ink
# that will be legible on it without being handed the mode every time.
_MODE: str = "light"


# ---------------------------------------------------------------------------
# indicator images
# ---------------------------------------------------------------------------


def _make_icons(p: dict) -> dict:
    """
    Draw the checkbox tick and the radio dot into small PNGs.

    Qt style sheets can color an indicator but cannot put a glyph inside one, so
    a checked box was a filled square: it read as "highlighted", not as "on", and
    a checked radio and a checked box looked nearly identical. These are rendered
    at 3x and scaled down so the stroke stays clean on a high DPI display.
    """
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QColor, QImage, QPainter, QPen

    global _ICON_DIR
    if _ICON_DIR is None:
        _ICON_DIR = Path(tempfile.mkdtemp(prefix="optiqe-icons-"))

    def canvas(size=48):
        image = QImage(size, size, QImage.Format.Format_ARGB32)
        image.fill(Qt.GlobalColor.transparent)
        painter = QPainter(image)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        return image, painter

    paths = {}

    for name, colour in (("check", p["surface"]), ("check_disabled", p["disabled"])):
        image, painter = canvas()
        pen = QPen(QColor(colour))
        pen.setWidthF(6.0)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)
        painter.drawPolyline([QPointF(11, 25), QPointF(20, 34), QPointF(37, 15)])
        painter.end()
        out = _ICON_DIR / f"{name}.png"
        image.scaled(16, 16, Qt.AspectRatioMode.IgnoreAspectRatio,
                     Qt.TransformationMode.SmoothTransformation).save(str(out))
        paths[name] = out.as_posix()

    for name, colour in (("radio", p["surface"]), ("radio_disabled", p["disabled"])):
        image, painter = canvas()
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(colour))
        painter.drawEllipse(QPointF(24, 24), 10.5, 10.5)
        painter.end()
        out = _ICON_DIR / f"{name}.png"
        image.scaled(16, 16, Qt.AspectRatioMode.IgnoreAspectRatio,
                     Qt.TransformationMode.SmoothTransformation).save(str(out))
        paths[name] = out.as_posix()

    # a dash for the partially checked state, so it is not mistaken for checked
    image, painter = canvas()
    pen = QPen(QColor(p["surface"]))
    pen.setWidthF(6.0)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    painter.setPen(pen)
    painter.drawLine(QPointF(13, 24), QPointF(35, 24))
    painter.end()
    out = _ICON_DIR / "dash.png"
    image.scaled(16, 16, Qt.AspectRatioMode.IgnoreAspectRatio,
                 Qt.TransformationMode.SmoothTransformation).save(str(out))
    paths["dash"] = out.as_posix()
    return paths


# ---------------------------------------------------------------------------
# stylesheet
# ---------------------------------------------------------------------------


def build_stylesheet(p: dict, icons: dict, scale: float = 1.0) -> str:
    # The three sizes written in pixels rather than points: a group box title,
    # the info dot and the dot's own box. They are the only text in the sheet
    # that does not follow the application font, so they are scaled here or
    # they would stay put while everything around them grew.
    title_px = round(11 * scale)
    # The band above a group box that its title is drawn in. Fixed at 18 px it
    # held the Normal title (14 px) and not the Large one (17 px, about 22 px of
    # line), so at Large every box title ran into the box under it (Herman,
    # 2026-11-25). Normal keeps its 18; above it the band grows with the title.
    box_top = 18 if scale <= 1.0 else round(18 * scale + 6)
    dot_px = round(10 * scale)
    dot_box = round(16 * scale)
    dot_radius = round(8 * scale)
    return f"""
QWidget {{ color: {p['text']}; }}
QMainWindow, QDialog {{ background: {p['panel']}; }}

/* --- toolbars ------------------------------------------------------------ */
/* Two kinds, and until 4.67 they shared one rule. The application toolbar runs
   across the top of the window and is separated from it by a line; matplotlib's
   navigation toolbar sits under each figure and is a handful of small icons. The
   window's rules gave every figure a full-width rule beneath it and twelve
   pixels of padding around each icon, which is what made those strips read as a
   piece of another application dropped onto the page. The general rule is now
   the quiet one, and the window's toolbar asks for its own by name. */
QToolBar {{
    background: transparent; border: none; padding: 0px; spacing: 2px;
}}
QToolBar QToolButton {{
    background: transparent; border: 1px solid transparent;
    border-radius: 6px; padding: 3px 5px; color: {p['text']};
}}
QToolBar#mainToolbar {{
    background: {p['surface']};
    border-bottom: 1px solid {p['border_light']};
    padding: 3px 8px; spacing: 2px;
}}
QToolBar#mainToolbar QToolButton {{ padding: 4px 7px; }}
/* The Basic / Advanced switch (2026-11-25): two halves of one pill, the mode
   in force filled with the accent. */
QToolBar#mainToolbar QToolButton[modeSwitch="left"],
QToolBar#mainToolbar QToolButton[modeSwitch="right"] {{
    border: 1px solid {p['border']}; padding: 3px 10px; color: {p['muted']};
    background: {p['surface']};
}}
QToolBar#mainToolbar QToolButton[modeSwitch="left"] {{
    border-top-right-radius: 0; border-bottom-right-radius: 0;
}}
QToolBar#mainToolbar QToolButton[modeSwitch="right"] {{
    border-top-left-radius: 0; border-bottom-left-radius: 0; border-left: none;
}}
QToolBar#mainToolbar QToolButton[modeSwitch="left"]:checked,
QToolBar#mainToolbar QToolButton[modeSwitch="right"]:checked {{
    background: {p['accent']}; color: #FFFFFF; border-color: {p['accent']};
    font-weight: 600;
}}
QToolBar QToolButton:hover {{ background: {p['header']}; border-color: {p['border_light']}; }}
QToolBar QToolButton:pressed {{ background: {p['border_light']}; }}
/* Pan and Zoom stay pressed while they are the active tool, and a figure whose
   wheel and drag have been taken over should say so. */
QToolBar QToolButton:checked {{
    background: {p['accent_soft']}; border-color: {p['accent']}; color: {p['text']};
}}
QToolBar QToolButton:disabled {{ color: {p['disabled']}; }}
QToolBar::separator {{
    background: {p['border_light']}; width: 1px; margin: 4px 8px;
}}

/* --- tabs ---------------------------------------------------------------- */
/* The bar needs its own background. Styling only ::tab leaves the strip around
   the tabs unpainted, which is correct on screen and bare black in a grab. */
QTabWidget {{ background: {p['panel']}; }}
QTabBar {{ background: {p['panel']}; }}
/* 2026-11-12: the page is the panel gray and the boxes on it are white, so a
   group reads as a card. Before, white boxes with a hairline sat on a white
   page and nothing on a tab had more weight than anything else. The selected
   tab is marked by a bar in the accent under it, not by a box around it. */
QTabWidget::pane {{
    border: none; border-top: 1px solid {p['border']};
    background: {p['panel']}; top: -1px;
}}
QTabBar::tab {{
    background: transparent; color: {p['muted']};
    padding: 8px 16px 6px 16px; margin-right: 2px;
    border: none; border-bottom: 3px solid transparent;
}}
QTabBar::tab:hover {{ color: {p['text']}; border-bottom-color: {p['border']}; }}
QTabBar::tab:selected {{
    color: {p['text']}; border-bottom: 3px solid {p['accent']};
    font-weight: 600;
}}
/* nested tabs, used inside the Stack and Help areas, read as a segmented
   control rather than as a second row of the same thing */
QTabWidget#subtabs::pane {{
    border: none; border-top: 1px solid {p['border_light']};
    border-radius: 0; background: {p['panel']};
}}
QTabWidget#subtabs > QTabBar::tab {{
    padding: 4px 14px; margin: 5px 0 5px 6px;
    border-radius: 12px; border: 1px solid {p['border']};
    background: {p['surface']}; font-weight: 400; color: {p['muted']};
}}
QTabWidget#subtabs > QTabBar::tab:selected {{
    background: {p['accent']}; color: #FFFFFF;
    border-color: {p['accent']}; font-weight: 600;
}}

/* --- grouping ------------------------------------------------------------ */
QGroupBox {{
    background: {p['surface']}; border: 1px solid {p['border_light']};
    border-radius: 10px; margin-top: {box_top}px; padding: 10px 12px 8px 12px;
    font-weight: 600;
}}
QGroupBox::title {{
    subcontrol-origin: margin; subcontrol-position: top left;
    left: 4px; padding: 0 4px 3px 4px; color: {p['text']};
    font-size: {title_px + 3}px;
}}

/* --- buttons --------------------------------------------------------------
   Heights were cut by about a fifth in 4.37. A 22 px minimum with 7 px of
   padding gives a 36 px button, and a panel that stacks a dozen of them spends
   most of a laptop screen on the space around the words rather than on the
   figures. The text is unchanged; only the room around it is smaller. */
QPushButton {{
    background: {p['surface']}; border: 1px solid {p['border']};
    border-radius: 6px; padding: 5px 14px; min-height: 18px;
}}
QPushButton:hover {{ border-color: {p['accent']}; background: {p['header']}; }}
QPushButton:pressed {{ background: {p['border_light']}; }}
QPushButton:disabled {{
    color: {p['disabled']}; background: {p['panel']}; border-color: {p['border_light']};
}}
/* the one primary action per view, filled rather than outlined, so the eye finds
   it without reading every label */
QPushButton[primary="true"] {{
    background: {p['accent']}; border: 1px solid {p['accent']};
    color: #FFFFFF; font-weight: 600; padding: 6px 20px;
}}
QPushButton[primary="true"]:hover {{ background: {p['accent_dark']}; border-color: {p['accent_dark']}; }}
QPushButton[primary="true"]:disabled {{
    background: {p['border_light']}; border-color: {p['border_light']}; color: {p['disabled']};
}}
/* The run action, in the one color nothing else in the interface uses. Orange
   rather than the conventional green: green and red are the pair that disappears
   under the common forms of color blindness, and the whole palette here is
   chosen to avoid them. Blue is already the primary and the OK verdict, gold is
   the warning, magenta is the failure, so orange is what is left and it reads as
   an action rather than as a state. */
QPushButton[run="true"] {{
    background: {p['run']}; border: 1px solid {p['run']};
    color: #FFFFFF; font-weight: 700; padding: 7px 22px;
}}
QPushButton[run="true"]:hover {{ background: {p['run_dark']}; border-color: {p['run_dark']}; }}
QPushButton[run="true"]:pressed {{ background: {p['run_dark']}; }}
QPushButton[run="true"]:disabled {{
    background: {p['border_light']}; border-color: {p['border_light']}; color: {p['disabled']};
}}
/* A tool that opens its own window, set a shade apart from the buttons that act
   on the panel they sit in: the accent's soft tint, so it reads as belonging to
   the interface and not as the one primary action. */
QPushButton[tool="true"] {{
    background: {p['surface']}; border: 1px solid {p['border']}; color: {p['accent_dark']};
}}
QPushButton[tool="true"]:hover {{ background: {p['accent_soft']}; border-color: {p['accent']}; }}

/* The circled 'i' that replaces a paragraph of standing explanation. Small,
   quiet, and obviously clickable rather than decorative. */
QToolButton[infoDot="true"] {{
    color: {p['muted']}; background: transparent;
    border: 1px solid {p['border']}; border-radius: {dot_radius}px;
    min-width: {dot_box}px; max-width: {dot_box}px;
    min-height: {dot_box}px; max-height: {dot_box}px;
    font-size: {dot_px}px; font-weight: 700; font-style: italic; padding: 0px;
}}
QToolButton[infoDot="true"]:hover {{
    color: {p['accent']}; border-color: {p['accent']};
}}

/* (2026-11-28) The default button only changes its border. It used to take
   2 px more side padding, but Qt sizes a button before it becomes the default
   (a dialog's first button, a message box's OK), so the label lost 4 px and,
   centered, a letter at each end: "ame materia", "O". */
QPushButton:default {{ border-color: {p['accent']}; }}
/* Narrowed by theme.narrow(). The padding is what a button can give up
   without hiding a word, so this is where the width actually comes from.
   Loosened in 4.83: 9 px of side padding fitted every label exactly and looked
   squeezed, which was the next thing reported after the clipping was fixed. */
QPushButton[compact="true"] {{ padding: 5px 13px; }}
QPushButton[primary="true"][compact="true"] {{ padding: 6px 16px; }}
QPushButton[run="true"][compact="true"] {{ padding: 7px 17px; }}

/* --- text inputs and their sub-controls -----------------------------------
   Cut by about a fifth in 4.37, with the rest of the controls: a spin box was
   37 px tall around a 16 px font, and the stack table puts three of them in
   every row. 3 px of padding on a 16 px minimum comes to 30, and the font
   still has 14 px of room it does not need. */
QComboBox, QLineEdit, QSpinBox, QDoubleSpinBox, QTextBrowser, QPlainTextEdit {{
    background: {p['surface']}; border: 1px solid {p['border']};
    border-radius: 6px; padding: 3px 8px; min-height: 16px;
    selection-background-color: {p['accent']}; selection-color: #FFFFFF;
}}
QComboBox:focus, QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus {{
    border-color: {p['accent']};
}}
QComboBox:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QLineEdit:disabled {{
    background: {p['panel']}; color: {p['disabled']};
}}
QComboBox::drop-down {{
    subcontrol-origin: padding; subcontrol-position: center right;
    border: none; background: transparent; width: 22px;
}}
QComboBox::down-arrow {{
    image: none; width: 0; height: 0; margin-right: 7px;
    border-left: 4px solid transparent; border-right: 4px solid transparent;
    border-top: 5px solid {p['muted']};
}}
QComboBox::down-arrow:disabled {{ border-top-color: {p['disabled']}; }}
QComboBox QAbstractItemView {{
    background: {p['surface']}; color: {p['text']};
    border: 1px solid {p['border']}; border-radius: 6px;
    selection-background-color: {p['select']}; selection-color: {p['text']};
    outline: none; padding: 3px;
}}
/* A spin box is mostly chrome. The shared rule above gives it 8 px of padding
   on each side, and the two stepper buttons took another 18, so a field showing
   "1.00" was 46 px of frame around 30 px of number, five times over on the stack
   settings and three times in every row of the layer table. The digits keep
   their left padding; the right side is the button column and needs none. */
QSpinBox, QDoubleSpinBox {{ padding-left: 7px; padding-right: 2px; }}
QSpinBox::up-button, QDoubleSpinBox::up-button {{
    subcontrol-origin: border; subcontrol-position: top right;
    width: 15px; border-left: 1px solid {p['border_light']};
    border-top-right-radius: 6px; background: transparent;
}}
QSpinBox::down-button, QDoubleSpinBox::down-button {{
    subcontrol-origin: border; subcontrol-position: bottom right;
    width: 15px; border-left: 1px solid {p['border_light']};
    border-bottom-right-radius: 6px; background: transparent;
}}
QSpinBox::up-button:hover, QDoubleSpinBox::up-button:hover,
QSpinBox::down-button:hover, QDoubleSpinBox::down-button:hover {{
    background: {p['header']};
}}
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {{
    image: url({_spin_icon('plus', p['muted'])}); width: 9px; height: 9px;
}}
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{
    image: url({_spin_icon('minus', p['muted'])}); width: 9px; height: 9px;
}}
QSpinBox::up-arrow:disabled, QDoubleSpinBox::up-arrow:disabled {{
    image: url({_spin_icon('plus', p['disabled'])});
}}
QSpinBox::down-arrow:disabled, QDoubleSpinBox::down-arrow:disabled {{
    image: url({_spin_icon('minus', p['disabled'])});
}}

/* --- check boxes and radio buttons ---------------------------------------- */
QCheckBox, QRadioButton {{ spacing: 8px; padding: 2px 0; background: transparent; }}
QCheckBox::indicator, QRadioButton::indicator {{
    width: 17px; height: 17px;
    border: 1px solid {p['border']}; background: {p['surface']};
}}
QCheckBox::indicator {{ border-radius: 4px; }}
QRadioButton::indicator {{ border-radius: 9px; }}
QCheckBox::indicator:hover, QRadioButton::indicator:hover {{ border-color: {p['accent']}; }}
QCheckBox::indicator:checked {{
    background: {p['accent']}; border-color: {p['accent']};
    image: url({icons['check']});
}}
QCheckBox::indicator:indeterminate {{
    background: {p['accent']}; border-color: {p['accent']};
    image: url({icons['dash']});
}}
QRadioButton::indicator:checked {{
    background: {p['accent']}; border-color: {p['accent']};
    image: url({icons['radio']});
}}
QCheckBox::indicator:checked:disabled {{
    background: {p['border_light']}; border-color: {p['border_light']};
    image: url({icons['check_disabled']});
}}
QRadioButton::indicator:checked:disabled {{
    background: {p['border_light']}; border-color: {p['border_light']};
    image: url({icons['radio_disabled']});
}}
/* Empty and faint, not filled. The old rule filled it with `panel`, which is
   lighter than the surface in the light theme and darker in the dark one, so
   the same gray box that read as inert on white read as a solid black square
   on a dark row, and a solid square is what a ticked box looks like. An
   unchecked box is empty whether or not it can be clicked; what "disabled"
   changes is how loudly it is drawn, so only the border dims. It dims towards
   the surface rather than towards the text: `disabled` is a mid gray, which on
   a dark row is brighter than the ordinary border and made the unavailable
   boxes the loudest thing in the column. */
QCheckBox::indicator:unchecked:disabled, QRadioButton::indicator:unchecked:disabled {{
    background: {p['surface']}; border-color: {p['border_light']};
}}

/* --- tables and lists ------------------------------------------------------ */
QTableWidget, QTableView {{
    background: {p['surface']}; alternate-background-color: {p['panel']};
    gridline-color: {p['border_light']};
    border: 1px solid {p['border_light']}; border-radius: 6px;
    selection-background-color: {p['select']}; selection-color: {p['text']};
}}
QTableView::indicator {{
    width: 15px; height: 15px; border: 1px solid {p['muted']};
    border-radius: 4px; background: {p['surface']};
}}
QTableView::indicator:checked {{
    background: {p['accent']}; border-color: {p['accent']};
    image: url({icons['check']});
}}
QTableWidget#checksTable {{ selection-background-color: {p['border_light']}; }}
QHeaderView {{ background: {p['panel']}; }}
QHeaderView::section {{
    background: {p['panel']}; color: {p['muted']};
    border: none; border-right: 1px solid {p['border_light']};
    border-bottom: 1px solid {p['border']};
    /* tight horizontally: a results table here is eighteen columns wide, and
       nine pixels either side of every heading is a hundred and fifty pixels of
       nothing that pushes the last columns off the window */
    padding: 5px 4px; font-weight: 600;
}}
QTableCornerButton::section {{ background: {p['panel']}; border: none; }}
QListWidget, QListView, QTreeView {{
    background: {p['surface']}; color: {p['text']};
    border: 1px solid {p['border_light']}; border-radius: 6px;
    selection-background-color: {p['select']}; selection-color: {p['text']};
    outline: none;
}}

/* --- scroll areas and scrollbars -------------------------------------------- */
QScrollArea {{ border: none; background: transparent; }}
QScrollArea > QWidget > QWidget {{ background: transparent; }}
QScrollBar:vertical {{ background: transparent; width: 13px; margin: 0; }}
QScrollBar:horizontal {{ background: transparent; height: 13px; margin: 0; }}
QScrollBar::handle:vertical {{
    background: {p['border']}; border-radius: 6px; min-height: 30px; margin: 2px;
}}
QScrollBar::handle:horizontal {{
    background: {p['border']}; border-radius: 6px; min-width: 30px; margin: 2px;
}}
QScrollBar::handle:hover {{ background: {p['muted']}; }}
QScrollBar::add-line, QScrollBar::sub-line {{
    width: 0; height: 0; border: none; background: transparent;
}}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}

/* --- misc -------------------------------------------------------------------- */
QProgressBar {{
    border: none; border-radius: 3px; background: {p['border_light']};
    text-align: center; min-height: 6px; max-height: 6px; color: transparent;
}}
QProgressBar::chunk {{ background: {p['accent']}; border-radius: 3px; }}
QSplitter::handle {{ background: {p['border_light']}; }}
QSplitter::handle:horizontal {{ width: 5px; }}
QSplitter::handle:vertical {{ height: 5px; }}
QMenu {{
    background: {p['surface']}; color: {p['text']};
    border: 1px solid {p['border']}; border-radius: 6px; padding: 5px;
}}
QMenu::item {{ padding: 5px 20px; border-radius: 4px; }}
QMenu::item:selected {{ background: {p['select']}; }}
QToolTip {{
    background: {p['tooltip_bg']}; color: {p['tooltip_fg']};
    border: none; padding: 7px 9px; border-radius: 4px;
}}
QFrame[role="separator"] {{ background: {p['border_light']}; max-height: 1px; border: none; }}
"""


# IBM Plex is Carbon's typeface. If it is not installed the platform default is
# kept, so this can never leave the application without a font.
UI_FONTS = ("IBM Plex Sans", "Segoe UI Variable Text", "Segoe UI", "Inter",
            "Noto Sans", "DejaVu Sans")



# --- spin box + and - glyphs -------------------------------------------------
#
# Styling a QSpinBox's up-button and down-button stops Qt drawing the arrow
# natively, and a stylesheet cannot draw a plus: there are no pseudo-elements, so
# the old rules built a triangle out of borders on a zero-sized box, which some
# styles render as a filled square. Setting buttonSymbols to PlusMinus does not
# help either, because the style is no longer the thing doing the drawing; with
# the button styled and the arrow not, nothing is drawn at all. That was measured
# rather than assumed: the two modes produced pixel-identical output.
#
# So the glyphs are painted into small PNGs and handed to the stylesheet as
# images. They are cached by color, and written once per color into the
# temporary directory, so switching themes does not accumulate files.

_SPIN_ICON_CACHE: dict = {}


def _spin_icon(kind: str, colour: str) -> str:
    """Path to a + or - glyph in `colour`, drawn once and reused."""
    key = (kind, colour)
    if key in _SPIN_ICON_CACHE:
        return _SPIN_ICON_CACHE[key]

    import pathlib
    import tempfile

    from PySide6.QtCore import QRectF, Qt
    from PySide6.QtGui import QColor, QPainter, QPen, QPixmap

    size, stroke = 18, 2.0            # drawn at 2x and scaled down by the sheet
    pm = QPixmap(size, size)
    pm.fill(QColor(0, 0, 0, 0))
    painter = QPainter(pm)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    pen = QPen(QColor(colour))
    pen.setWidthF(stroke)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    painter.setPen(pen)
    mid, arm = size / 2.0, size / 2.0 - 4.0
    painter.drawLine(QRectF(0, 0, size, size).center().toPoint().x() - int(arm),
                     int(mid), int(mid + arm), int(mid))
    if kind == "plus":
        painter.drawLine(int(mid), int(mid - arm), int(mid), int(mid + arm))
    painter.end()

    path = pathlib.Path(tempfile.gettempdir()) / f"optiqe-spin-{kind}-{colour.lstrip('#')}.png"
    pm.save(str(path), "PNG")
    _SPIN_ICON_CACHE[key] = path.as_posix()
    return _SPIN_ICON_CACHE[key]


# --- theme icons ---------------------------------------------------------
#
# A sun, a moon and a split disc, drawn rather than typed. The obvious way to
# put a sun on a control is to write the character for one, and on Windows that
# lands in whichever emoji font happens to be installed, at whichever size that
# font thinks is right, in color, next to text that is not. Drawing them keeps
# all three the same weight as the label beside them and lets them take the
# theme's own foreground color, so the icon on a dark background is light and
# the one on a light background is dark, which a glyph cannot do.
#
# The split disc is the colorblind theme. Its whole idea is that every curve
# carries a second channel besides hue, so the icon is a disc told apart by
# fill rather than by color: the same statement, in a shape.

_THEME_ICON_CACHE: dict = {}


#: Toolbar glyphs, by name, from the icon font Windows ships: Segoe Fluent
#: Icons on Windows 11, Segoe MDL2 Assets on Windows 10. The code points are the
#: same in both. On a system with neither, glyph_icon returns None and the
#: toolbar keeps its words.
GLYPHS = {
    "new": "\uE7C3", "open": "\uE8E5", "recent": "\uE81C", "save": "\uE74E",
    "publication": "\uE8A5", "example": "\uE82F", "materials": "\uE8F1",
    "sources": "\uE8FD", "nk": "\uE9D9",
}
_GLYPH_ICON_CACHE: dict = {}
_GLYPH_FONT = None


def _glyph_font() -> str:
    global _GLYPH_FONT
    if _GLYPH_FONT is None:
        from PySide6.QtGui import QFontDatabase
        have = set(QFontDatabase.families())
        _GLYPH_FONT = next((f for f in ("Segoe Fluent Icons", "Segoe MDL2 Assets")
                            if f in have), "")
    return _GLYPH_FONT


def glyph_icon(name: str, colour: str | None = None):
    """QIcon for a toolbar action, in the palette's text color, or None when
    the system has no icon font (the action then shows its text alone)."""
    family = _glyph_font()
    char = GLYPHS.get(name)
    if not family or not char:
        return None
    from PySide6.QtCore import QRectF, Qt
    from PySide6.QtGui import QColor, QFont, QIcon, QPainter, QPixmap

    if colour is None:
        colour = PALETTES.get(_MODE, LIGHT)["text"]
    key = (name, colour)
    if key not in _GLYPH_ICON_CACHE:
        size = 64
        pm = QPixmap(size, size)
        pm.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pm)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing)
        font = QFont(family)
        font.setPixelSize(52)
        painter.setFont(font)
        painter.setPen(QColor(colour))
        painter.drawText(QRectF(0, 0, size, size), Qt.AlignmentFlag.AlignCenter, char)
        painter.end()
        _GLYPH_ICON_CACHE[key] = QIcon(pm)
    return _GLYPH_ICON_CACHE[key]


def theme_icon(kind: str, colour: str | None = None):
    """QIcon for a theme mode: "light" sun, "dark" moon, "cb" split disc."""
    from PySide6.QtCore import QRectF, Qt
    from PySide6.QtGui import QBrush, QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap

    if colour is None:
        colour = PALETTES.get(_MODE, LIGHT)["text"]
    key = (kind, colour)
    if key in _THEME_ICON_CACHE:
        return _THEME_ICON_CACHE[key]

    size = 32                      # drawn large, scaled down by Qt when painted
    pm = QPixmap(size, size)
    pm.fill(QColor(0, 0, 0, 0))
    painter = QPainter(pm)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    ink = QColor(colour)
    pen = QPen(ink)
    pen.setWidthF(2.4)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    painter.setPen(pen)
    mid = size / 2.0

    if kind == "dark":
        # A crescent, cut rather than drawn: a full disc minus a second disc
        # offset up and to the right. Drawing two arcs and hoping they meet
        # leaves a hairline at the horns at some sizes; subtracting one path
        # from another cannot.
        full = QPainterPath()
        full.addEllipse(QRectF(6, 6, size - 12, size - 12))
        bite = QPainterPath()
        bite.addEllipse(QRectF(11, 2, size - 12, size - 12))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(ink))
        painter.drawPath(full.subtracted(bite))
    elif kind == "cb":
        rect = QRectF(6, 6, size - 12, size - 12)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawEllipse(rect)
        path = QPainterPath()
        path.moveTo(mid, 6)
        path.arcTo(rect, 90, -180)
        path.closeSubpath()
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(ink))
        painter.drawPath(path)
    else:
        # sun: a disc and eight rays, the rays short enough not to touch the
        # icon's edge so it does not look clipped beside a taller label
        painter.setBrush(QBrush(ink))
        painter.drawEllipse(QRectF(mid - 5.5, mid - 5.5, 11, 11))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        import math
        for step in range(8):
            angle = math.radians(45 * step)
            dx, dy = math.cos(angle), math.sin(angle)
            painter.drawLine(int(mid + dx * 9.5), int(mid + dy * 9.5),
                             int(mid + dx * 13.5), int(mid + dy * 13.5))
    painter.end()

    icon = QIcon(pm)
    _THEME_ICON_CACHE[key] = icon
    return icon


#: Interface text sizes offered in the toolbar. Normal is the size every build
#: up to 4.64 used and is what every measured width in this application was
#: laid out against; Large is for a projector, a large screen or an eye that
#: wants one. The value is a point size, so it scales with the system DPI the
#: same way the default did.
FONT_SIZES = (("normal", "Normal", 10), ("large", "Large", 13))
BASE_POINT_SIZE = 10

#: The size in force. Read by anything that has to lay itself out against the
#: interface font rather than ask a widget for it.
_POINT_SIZE = BASE_POINT_SIZE


def point_size_for(key: str) -> int:
    """The point size of a named interface size, Normal if the name is unknown."""
    for name, _label, size in FONT_SIZES:
        if name == key:
            return size
    return BASE_POINT_SIZE


def current_point_size() -> int:
    """The interface point size now in force."""
    return _POINT_SIZE


def font_scale() -> float:
    """How much larger the interface is than the size it was designed at."""
    return _POINT_SIZE / float(BASE_POINT_SIZE)


def apply_theme(app, mode: str = "light", point_size: int | None = None) -> None:
    """Apply the palette to the whole application, widgets and figures alike.

    `point_size` is the interface text size. Passing None keeps whatever is in
    force, so a theme change does not quietly reset a chosen size.
    """
    from PySide6.QtGui import QFontDatabase

    p = PALETTES.get(mode, LIGHT)
    global _ICONS, _MODE, _POINT_SIZE
    _MODE = mode
    if point_size is not None:
        _POINT_SIZE = int(point_size)
    _ICONS = _make_icons(p)

    available = set(QFontDatabase.families())
    font = QFont()
    for family in UI_FONTS:
        if family in available:
            font = QFont(family)
            break
    font.setPointSize(_POINT_SIZE)
    app.setFont(font)
    app.setPalette(_qt_palette(p))
    app.setStyleSheet(build_stylesheet(p, _ICONS, scale=font_scale()))
    apply_plot_style(mode, scale=font_scale())


def _qt_palette(p: dict):
    """
    The same colors as a QPalette, not only as a stylesheet.

    The stylesheet paints what the user sees, so setting the palette as well
    looks redundant. It is not. Anything that asks Qt what color the interface
    is gets the palette, not the stylesheet, and on a machine whose desktop is in
    dark mode Qt hands out a dark palette while this application is painting
    itself light. Matplotlib's navigation toolbar asks exactly that question: it
    recolours its icons to the foreground when it believes the background is
    dark, so on a light-themed window on a dark-themed desktop every enabled
    icon was drawn white on white and the toolbar looked empty apart from the two
    disabled arrows.

    Only the roles that matter are set; the rest keep Qt's defaults.
    """
    from PySide6.QtGui import QColor, QPalette

    pal = QPalette()
    roles = {
        QPalette.ColorRole.Window: p["panel"],
        QPalette.ColorRole.WindowText: p["text"],
        QPalette.ColorRole.Base: p["surface"],
        QPalette.ColorRole.AlternateBase: p["panel"],
        QPalette.ColorRole.Text: p["text"],
        QPalette.ColorRole.Button: p["surface"],
        QPalette.ColorRole.ButtonText: p["text"],
        QPalette.ColorRole.Highlight: p["accent"],
        QPalette.ColorRole.HighlightedText: "#FFFFFF",
        QPalette.ColorRole.ToolTipBase: p["tooltip_bg"],
        QPalette.ColorRole.ToolTipText: p["tooltip_fg"],
        QPalette.ColorRole.PlaceholderText: p["muted"],
    }
    for role, value in roles.items():
        pal.setColor(role, QColor(value))
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text,
                 QColor(p["disabled"]))
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.ButtonText,
                 QColor(p["disabled"]))
    return pal


def apply_plot_style(mode: str = "light", scale: float | None = None) -> None:
    """One matplotlib look for every figure, matched to the interface palette.

    `scale` is the interface text size relative to the size the figures were
    laid out at. A larger interface with unchanged axis labels reads as a
    mistake, so the figures follow it.
    """
    if scale is None:
        scale = font_scale()
    import matplotlib as mpl
    from cycler import cycler

    global _PATTERNS
    p = PALETTES.get(mode, LIGHT)
    CURRENT.clear()
    CURRENT.update(p)
    _PATTERNS = mode in PATTERN_MODES
    cycle = (cycler(color=list(CB_COLORS)) + cycler(dashes=list(DASHES))
             if _PATTERNS else cycler(color=list(DATA_COLORS)))

    mpl.rcParams.update({
        "figure.facecolor": p["fig_bg"],
        "savefig.facecolor": p["fig_bg"],
        "axes.facecolor": p["fig_bg"],
        "axes.edgecolor": p["axes_edge"],
        "axes.labelcolor": p["text"],
        "axes.labelsize": 9.5 * scale,
        "axes.titlesize": 10.5 * scale,
        "axes.titleweight": "600",
        "axes.titlecolor": p["text"],
        "axes.grid": True,
        "axes.axisbelow": True,
        "axes.prop_cycle": cycle,
        "grid.color": p["grid"],
        "grid.linewidth": 0.7,
        "text.color": p["text"],
        "xtick.color": p["muted"],
        "ytick.color": p["muted"],
        "xtick.labelsize": 8.5 * scale,
        "ytick.labelsize": 8.5 * scale,
        "legend.frameon": True,
        "legend.framealpha": 0.92,
        "legend.facecolor": p["fig_bg"],
        "legend.edgecolor": p["grid"],
        "legend.fontsize": 8.5 * scale,
        # A dash-dot and a dash-dot-dot are the same picture inside a two-unit
        # legend swatch, which would waste the channel exactly where the reader
        # goes to decode it.
        "legend.handlelength": 3.4 if _PATTERNS else 2.0,
        "lines.linewidth": 1.9,
        "font.size": 9.5 * scale,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def patterns_on() -> bool:
    """Whether the active theme separates curves by shape as well as by hue."""
    return _PATTERNS


def series_color(index: int) -> str:
    """Colorblind safe color for series `index`, cycling through the sequence."""
    seq = CB_COLORS if _PATTERNS else DATA_COLORS
    return seq[index % len(seq)]


def series_style(index: int, dashed: bool = False) -> dict:
    """
    Everything that distinguishes series `index` from its neighbors.

    Hand it straight to `ax.plot(x, y, **series_style(i))`. In the ordinary
    themes that is a color and nothing else, so a figure looks exactly as it
    did; in the pattern theme it also carries a dash pattern and a sparse
    marker. The `gid` is what lets a live figure be restyled when the theme
    changes, since a line that was drawn by this function can be found again and
    a line that was not is left alone.

    `dashed` is for a curve that has to read as secondary in every theme: a
    fitted line over its points, a reference over an extracted curve. It stays
    dashed when there are no patterns instead of going solid and competing with
    the thing it is drawn against, and it takes no marker, since its companion
    already is one.
    """
    i = index % len(DASHES)
    out = {"color": series_color(index), "gid": f"optiqe:{'d' if dashed else 's'}{i}"}
    if dashed:
        out["dashes"] = DASHES[i] if _PATTERNS and i else SECONDARY_DASH
    elif _PATTERNS:
        out.update(dashes=DASHES[i], marker=MARKERS[i],
                   markersize=4.0, markevery=0.12, markeredgewidth=0.0)
    return out


def series_marker(index: int) -> str:
    """
    Marker for series `index`, for the scatter plots the line helpers cannot
    reach. A circle in the ordinary themes, so nothing moves; its own shape in
    the pattern theme, which is the only channel a scatter of points has.
    """
    return MARKERS[index % len(MARKERS)] if _PATTERNS else "o"


def role_line(role: str, **kwargs) -> dict:
    """
    The same, for a curve that is always the same quantity.

    R, T and A are not series 0, 1 and 2: they are reflectance, transmittance
    and absorptance, and they should look the same on the eight tabs that draw
    them. Their dash patterns are fixed in ROLE_DASH for that reason, so a
    reader who has learned that transmittance is the long-dashed one on the
    stack tab does not have to learn it again on the sweep tab.
    """
    colours = {"R": IBM_BLUE, "T": IBM_ORANGE, "A": IBM_PURPLE,
               "err": IBM_MAGENTA, "alt": IBM_GOLD}
    out = {"color": colours.get(role, IBM_BLUE), "gid": f"optiqe:{role}"}
    if _PATTERNS and role in ROLE_DASH:
        out["dashes"] = DASHES[ROLE_DASH[role]]
    out.update(kwargs)
    return out


def remember_legend(ax, **kwargs):
    """
    Build a legend and record how, so a theme change can build it again.

    Restyling the swatches in place is not enough. A legend key is about a
    centimeter of line, and a dash pattern is specified in points and then
    scaled by the line width, so the 7-point dash this theme gives transmittance
    becomes a 13-point one and covers a short handle end to end: correctly
    styled, and drawn as a solid line. The pattern theme therefore widens
    legend.handlelength to 3.4, and a legend created under another theme keeps
    the narrow handle it was born with until it is built again.
    """
    ax._optiqe_legend_kwargs = dict(kwargs)
    ax._optiqe_rebuild_legend = lambda: _rebuild_legend(ax)
    # built through the same path that rebuilds it, so creating and restyling a
    # legend cannot drift apart: one place decides which curves get a key
    return _rebuild_legend(ax)


def _rebuild_legend(ax):
    """Re-create a legend recorded by remember_legend, under current rcParams."""
    kwargs = getattr(ax, "_optiqe_legend_kwargs", None)
    if kwargs is None:
        return False
    # Only what is on screen. A key for a curve the user has switched off would
    # be describing something that is not there, which is worse than a shorter
    # legend.
    pairs = [(h, l) for h, l in zip(*ax.get_legend_handles_labels())
             if getattr(h, "get_visible", lambda: True)()]
    existing = ax.get_legend()
    if not pairs:
        if existing is not None:
            existing.remove()
        return False
    handles, labels = [p[0] for p in pairs], [p[1] for p in pairs]
    kwargs = dict(kwargs)
    # The curve's label is the plain name it is known by everywhere else; the
    # figure gets whatever spelling this renderer wants, so a rebuild cannot
    # drift from the checkboxes that share the same names.
    labeller = kwargs.pop("labeller", None)
    if labeller is not None:
        labels = [labeller(x) for x in labels]
    kwargs["ncol"] = kwargs.get("ncol") and len(handles)
    ax.legend(handles, labels, **{k: v for k, v in kwargs.items() if v is not None})
    return True


def _legend_handles(ax) -> dict:
    """
    The legend's swatches, by the label they sit against.

    A legend does not draw the artist it describes: it builds its own copy when
    it is created, and nothing afterwards keeps the two in step. Restyling the
    lines alone therefore changed every curve and left the key describing the
    theme before last, which is exactly as misleading as no key at all. This is
    what lets the same change reach both.
    """
    legend = ax.get_legend()
    if legend is None:
        return {}
    handles = (getattr(legend, "legend_handles", None)
               or getattr(legend, "legendHandles", None) or [])
    return {text.get_text(): handle
            for handle, text in zip(handles, legend.get_texts())}


def _restyle_lines(ax, mode: str) -> None:
    """
    Put the dash patterns and markers of `mode` onto lines already drawn, and
    onto the legend swatches that describe them.

    Only lines that carry a gid this module wrote are touched. That matters:
    an axes also holds threshold rules, fit overlays and measured-point series
    whose dashes and markers mean something specific, and rewriting those would
    turn a deliberately dotted threshold line into a curve.
    """
    patterns = mode in PATTERN_MODES
    swatches = _legend_handles(ax)

    for line in ax.get_lines():
        gid = line.get_gid() or ""
        if not gid.startswith("optiqe:"):
            continue
        key = gid.split(":", 1)[1]
        # s: a series, colored from the cycle and patterned by its index.
        # d: a secondary series, colored from the cycle and always dashed.
        # f: fixed. Both color and dash were chosen at plot time for a reason,
        #    so nothing here touches them. The R/T/A figure's two front-stack
        #    curves are gold because they are one quantity twice, and dashed
        #    against dotted to tell the pair apart; an earlier version handed
        #    them the cycle's colors and then the roles' dash patterns, which
        #    put one of them in transmittance's exact shape.
        if key.startswith("f"):
            continue
        numbered = key[0] in "sd" and key[1:].isdigit()
        series = numbered
        i = int(key[1:]) if numbered else ROLE_DASH.get(key)
        if i is None:
            continue

        # The line and its key in the legend, styled identically. A swatch that
        # cannot take a dash, a scatter's, is left out rather than half-done.
        targets = [line]
        swatch = swatches.get(line.get_label())
        if swatch is not None and hasattr(swatch, "set_dashes"):
            targets.append(swatch)

        for target in targets:
            if series:
                # the two modes order the same five colors differently, by hue
                # in one and by luminance in the other, so the color moves too
                seq = CB_COLORS if patterns else DATA_COLORS
                target.set_color(seq[i % len(seq)])
            if key[0] == "d":
                # secondary curves keep a dash in every theme, and in the
                # pattern theme each gets its own
                target.set_dashes(DASHES[i] if patterns and i else SECONDARY_DASH)
                continue
            if not patterns:
                target.set_linestyle("-")
                target.set_marker("None")
                continue
            target.set_dashes(DASHES[i % len(DASHES)])
            if series:
                target.set_marker(MARKERS[i % len(MARKERS)])
                target.set_markersize(4.0)
                target.set_markeredgewidth(0.0)
        # markevery only means anything on the curve; a legend swatch is a
        # couple of centimeters of line and would show no marker at all
        if patterns and series and key[0] != "d":
            line.set_markevery(0.12)


def restyle_figures(root, mode: str = "light") -> int:
    """
    Recolour figures that already exist.

    rcParams only affect figures created afterwards, so switching theme at runtime
    has to walk the live canvases and repaint them. Returns how many were updated.
    """
    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg

    # rcParams first, and not only because apply_theme normally has. Rebuilding
    # a legend reads legend.handlelength from them, so a caller that restyled
    # without setting them got keys the length of the previous theme's, and in
    # the pattern theme that is the difference between a dash pattern being
    # visible and every key rendering solid. Idempotent, so the ordinary path
    # through apply_theme pays nothing for it.
    apply_plot_style(mode)
    p = PALETTES.get(mode, LIGHT)
    n = 0
    for canvas in root.findChildren(FigureCanvasQTAgg):
        fig = canvas.figure
        fig.patch.set_facecolor(p["fig_bg"])
        for ax in fig.get_axes():
            _restyle_lines(ax, mode)
            # after the curves, so the rebuilt keys copy their new styling, and
            # so the handles take the length the new theme asks for
            _rebuild_legend(ax)
            ax.set_facecolor(p["fig_bg"])
            for spine in ax.spines.values():
                spine.set_color(p["axes_edge"])
            ax.tick_params(colors=p["muted"])
            ax.xaxis.label.set_color(p["text"])
            ax.yaxis.label.set_color(p["text"])
            ax.title.set_color(p["text"])
            for gl in ax.get_xgridlines() + ax.get_ygridlines():
                gl.set_color(p["grid"])
            legend = ax.get_legend()
            if legend is not None:
                legend.get_frame().set_facecolor(p["fig_bg"])
                legend.get_frame().set_edgecolor(p["grid"])
                for text in legend.get_texts():
                    text.set_color(p["text"])
        canvas.draw_idle()
        n += 1
    return n


def marker_color() -> str:
    """Color for measured-data points, which must not be hardcoded black:
    black markers vanish against a dark figure background."""
    return CURRENT.get("marker", LIGHT["marker"])


def style_result_table(table, stretch_last: bool = True) -> None:
    """
    Make a table that reports results look and behave like one.

    Output tables were editable by default, which invites a user to type over a
    computed number and believe it. This makes them read-only, banded, and sized to
    their content.
    """
    from PySide6.QtWidgets import QAbstractItemView, QHeaderView

    from .notation import rich_table

    table.setAlternatingRowColors(True)
    table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    table.verticalHeader().setVisible(False)
    # installed before the resize mode, since it replaces the header object
    rich_table(table)
    table.horizontalHeader().setStretchLastSection(stretch_last)
    table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
    table.setShowGrid(False)


def primary(button) -> None:
    """Mark the one action a view exists to perform. Filled, so the eye finds it.

    For a dialog's confirming button. A button that computes something uses
    run_action instead, which is the orange one.
    """
    button.setProperty("primary", "true")
    button.style().unpolish(button)
    button.style().polish(button)


def fit_columns(table, min_width: int = 46) -> bool:
    """
    Make a wide results table fit the space it has.

    Sizing every column to its contents is right for a handful of columns and
    wrong for eighteen: the total runs past the window and the table has to be
    scrolled sideways, which for these columns defeats the point, since the
    comparison the table exists to support is between neighboring columns.

    Content sizing first, then, if the total does not fit, the surplus is taken
    off the widest columns until it does, down to `min_width`. Squeezing the
    widest first means the device name and the traffic light give up their
    generous padding before a column of numbers is asked to truncate anything.

    Returns whether it managed to fit.
    """
    from PySide6.QtWidgets import QHeaderView

    header = table.horizontalHeader()
    header.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
    table.resizeColumnsToContents()

    count = table.columnCount()
    if count == 0:
        return True
    widths = [table.columnWidth(i) for i in range(count)]
    available = table.viewport().width()
    if available <= 0:
        return False

    surplus = sum(widths) - available
    # take from the widest column repeatedly, which converges on an even ceiling
    # rather than shaving the same fraction off a column that had none to spare
    guard = 0
    while surplus > 0 and guard < 10000:
        guard += 1
        i = max(range(count), key=lambda j: widths[j])
        if widths[i] <= min_width:
            break
        take = min(surplus, widths[i] - min_width, max(1, widths[i] // 20))
        widths[i] -= take
        surplus -= take

    for i, w in enumerate(widths):
        table.setColumnWidth(i, w)
    return surplus <= 0


#: Frame, padding and the two arrows, beyond the digits themselves.
SPIN_CHROME = 34


def size_to_value(box, widest: str):
    """
    Cap a numeric field at the width of the widest number it should hold.

    A spin box in a form layout takes every pixel the row can give it, so a
    four-digit thickness was being offered a field 690 px wide. That is not a
    bigger target, it is a field that looks like it is waiting for something
    else, and a column of them makes a panel read as unfinished.

    The string it was sized for is stored on the widget, so the measurement can
    be taken again when the interface font changes underneath it, which is what
    keeps Large from clipping what Normal fitted. A longer value than the one
    sized for still scrolls inside the field rather than being lost.
    """
    from PySide6.QtGui import QFontMetrics

    box.setProperty("widestValue", widest)
    box.setMaximumWidth(QFontMetrics(box.font()).horizontalAdvance(widest)
                        + SPIN_CHROME)
    return box


def remeasure(root) -> dict:
    """
    Re-measure every widget under `root` whose size came from the font.

    Called when the interface text size changes and when the language changes,
    which are the two things that alter how much room a label needs. Returns a
    count per kind, for a test to assert on.

    The four kinds, each from its own report at the Large size:

      buttons    narrow() capped them in pixels, so Large clipped the label
      fields     size_to_value capped them for the widest number they hold, and
                 "0.0 cm-1" needs more room at 13 pt than at 10
      tables     columns sized to their headers, rows to their contents, and
                 the one-row result tables carry a fixed height computed from
                 the row they draw
      hints      anything whose sizeHint is cached until something invalidates it
    """
    from PySide6.QtWidgets import QAbstractButton, QTableWidget

    done = {"buttons": 0, "fields": 0, "tables": 0}
    for button in root.findChildren(QAbstractButton):
        if button.property("narrow_cap") is not None:
            refit(button)
            done["buttons"] += 1
    done["fields"] = resize_numeric_fields(root)
    for table in root.findChildren(QTableWidget):
        # Not a table that measures its own columns. The stack table sizes each
        # one to its heading and to the widget it holds, and a generic
        # resizeColumnsToContents undoes that: it sized the thickness column to
        # the number in it and took the room the millimeter slabs need.
        if not table.property("ownColumns"):
            table.resizeColumnsToContents()
        table.resizeRowsToContents()
        # A table told to be exactly as tall as its rows was told that in pixels.
        # The two one-row result tables are the ones that matter: at Large the
        # row grew and the widget did not, so the values were drawn and then
        # clipped by the widget's own height.
        if table.property("fixedToRows") and table.rowCount():
            table.setFixedHeight(table.horizontalHeader().height()
                                 + sum(table.rowHeight(r)
                                       for r in range(table.rowCount()))
                                 + 2 * table.frameWidth() + 2)
        table.updateGeometry()
        done["tables"] += 1
    root.updateGeometry()
    return done


def refit_narrow_buttons(root) -> int:
    """
    Re-measure every button `narrow` capped, under `root`.

    The cap is a pixel width taken from the font the button was built with, so
    it goes stale the moment that font changes and it goes stale in the one
    direction that shows: at Large the label needs more room than the cap
    allows and a QPushButton clips rather than eliding. Reported as "if I use
    large text option, all buttons become unreadable".

    The same pass serves a change of interface language, where the new label is
    a different length; see theme.refit.
    """
    from PySide6.QtWidgets import QAbstractButton

    done = 0
    for button in root.findChildren(QAbstractButton):
        if button.property("narrow_cap") is not None:
            refit(button)
            done += 1
    return done


def resize_numeric_fields(root) -> int:
    """Re-measure every field under `root` that size_to_value capped."""
    from PySide6.QtGui import QFontMetrics
    from PySide6.QtWidgets import QAbstractSpinBox

    done = 0
    for box in root.findChildren(QAbstractSpinBox):
        widest = box.property("widestValue")
        if widest:
            box.setMaximumWidth(
                QFontMetrics(box.font()).horizontalAdvance(str(widest)) + SPIN_CHROME)
            done += 1
    return done


def empty_message(view, text: str):
    """
    Say what an empty table is waiting for, over the space it is not using.

    A results table before its button has been pressed is a header row and six
    hundred pixels of nothing, which reads as a table that failed to load
    rather than as one that has not been asked for anything yet. The figures in
    this application already answer that question with a line of gray text;
    this is the same answer for the tables.

    Implemented as a label over the viewport rather than as a painted row: a
    placeholder row would be selectable, exportable and indistinguishable from
    a result, and the first thing a reader would do is try to read it as data.
    """
    from PySide6.QtCore import QEvent, QObject, Qt
    from PySide6.QtWidgets import QLabel

    label = QLabel(text, view.viewport())
    label.setAlignment(Qt.AlignmentFlag.AlignCenter)
    label.setWordWrap(True)
    label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
    muted(label)

    def sync():
        # The model outlives the widget during teardown, so a row signal can
        # arrive after the table it belongs to has been destroyed. That is not
        # an error worth reporting; there is simply nothing left to label.
        try:
            model = view.model()
            empty = model is None or model.rowCount() == 0
            label.setGeometry(view.viewport().rect())
            label.setVisible(empty)
            if empty:
                label.raise_()
        except RuntimeError:
            pass

    class _Watcher(QObject):
        def eventFilter(self, obj, event):
            if event.type() in (QEvent.Type.Resize, QEvent.Type.Show):
                sync()
            return False

    watcher = _Watcher(view)
    view.viewport().installEventFilter(watcher)
    model = view.model()
    if model is not None:
        for signal in (model.rowsInserted, model.rowsRemoved, model.modelReset):
            signal.connect(sync)
    sync()
    #: held so the label is not garbage collected and can be inspected
    view._empty_label = label
    return label


def compact_combo(combo, chars: int = 16) -> None:
    """
    Stop a combo box from demanding the width of its longest entry.

    Qt sizes a QComboBox to its widest item by default, so one long option sets
    the width of the control, of the form it is in, and of the column that form
    sits in. An interface named "GlassSL10ppm - ITOM (front of absorber)" was
    enough on its own to push the whole right-hand column off the window and
    force a horizontal scroll bar across the page.

    The full text has to stay available, and this used to claim it did without
    arranging it. Qt does not widen a combo's popup beyond the control that
    owns it, and a closed QComboBox clips rather than eliding, so a stack
    interface named after two perovskites read "FA₀.₈₅Cs₀.₁₅PbI₃ [1.57] (Ndio"
    with no ellipsis to say it had been cut and a dropdown just as narrow. The
    name was unreadable in both states.

    So both states are handled here. The popup view is widened to its longest
    entry, which costs nothing because it is only on screen while open, and the
    closed control carries the current text as its tooltip. Entries added after
    this call are picked up, since most callers fill the combo afterwards.
    """
    from PySide6.QtWidgets import QComboBox, QSizePolicy

    combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
    combo.setMinimumContentsLength(chars)
    combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
    widen_combo_popup(combo)


def widen_combo_popup(combo) -> None:
    """Let a narrow combo's dropdown be as wide as its longest entry.

    Kept separate so a combo that is not `compact_combo`-narrowed can still
    get it, and so the behavior can be tested on its own.
    """
    from PySide6.QtGui import QFontMetrics

    # (2026-11-26) Measured incrementally. Every inserted row used to re-measure
    # every row, so filling a 700-material combo row by row cost 240,000 text
    # measurements and 1.2 s of the 2.5 s it took to build the main window.
    # Inserts now measure only the new rows against the widest so far; a
    # removal or a reset, which can make the widest entry go away, measures all.
    state = {"widest": 0}

    def apply(widest):
        state["widest"] = widest
        if widest:
            # room for the frame, the scrollbar and a little air
            combo.view().setMinimumWidth(widest + 56)
        combo.setToolTip(combo.currentText())

    def measure(first, last):
        metrics = QFontMetrics(combo.font())
        return max((metrics.horizontalAdvance(combo.itemText(i))
                    for i in range(first, last + 1)), default=0)

    def refresh(*_):
        apply(measure(0, combo.count() - 1))

    def inserted(_parent, first, last):
        widest = max(state["widest"], measure(first, last))
        if widest != state["widest"]:
            apply(widest)
        else:
            combo.setToolTip(combo.currentText())

    # A selection change measures everything again, as before 2026-11-26, so a
    # font change (text size Large) is picked up on the next selection exactly
    # as it was; it is one pass over the rows, not one per inserted row.
    combo.currentIndexChanged.connect(refresh)
    model = combo.model()
    model.rowsInserted.connect(inserted)
    model.rowsRemoved.connect(refresh)
    model.modelReset.connect(refresh)
    refresh()


def run_action(button) -> None:
    """
    Mark the button that does this view's work.

    One accent for one meaning. Until 4.67 there were two: Run analysis and
    Extract n and k were orange while Compute, Run all checks and the
    uncertainty Run were blue, which told a user that the five buttons doing
    the same job on five tabs were two different kinds of thing. They are not,
    so they are all orange now, and orange means "this is the button that makes
    this tab produce a number".

    Orange rather than blue because blue is the interactive accent and appears
    on every focused field, every checked box and every selected row; a button
    colored like the thing that is merely selected does not stand out from a
    row of Load, Attach and Export.
    """
    button.setProperty("run", "true")
    button.style().unpolish(button)
    button.style().polish(button)


def muted(label) -> None:
    """Secondary text: explanatory notes that should not compete with results."""
    label.setStyleSheet(f"color: {CURRENT.get('muted', LIGHT['muted'])};")


def warning(label) -> None:
    label.setStyleSheet(
        f"color: {CURRENT.get('warning', LIGHT['warning'])}; font-weight: 600;")


STATUS_KEYS = {"ok": "ok", "warn": "warning", "fail": "error", "skip": "disabled"}


def status_color(status: str) -> str:
    """Color for a consistency-check verdict, from the active palette.

    Blue, amber and magenta rather than green, amber and red: the green/red pair
    is the one that disappears under the common forms of color blindness, and
    these three are taken from IBM's colorblind safe sequence."""
    key = STATUS_KEYS.get(status, "muted")
    return CURRENT.get(key, LIGHT.get(key, LIGHT["text"]))


def center_in_cell(widget):
    """
    Wrap a control so it sits centered in a table cell.

    A QCheckBox or QRadioButton placed straight into setCellWidget aligns left,
    under a header that is centered, so the column reads as misaligned. Qt offers
    no alignment for a cell widget, so the only way is to put it in a container
    that centers it.
    """
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QHBoxLayout, QWidget

    holder = QWidget()
    layout = QHBoxLayout(holder)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(0)
    layout.addWidget(widget, 0, Qt.AlignmentFlag.AlignCenter)
    holder.setStyleSheet("background: transparent;")
    return holder


#: How much of its width a narrowed button may give up. At full width three
#: stack buttons take a panel that shares its space with the plots.
BUTTON_WIDTH_FRACTION = 0.6


def narrow(button, fraction: float = BUTTON_WIDTH_FRACTION):
    """Take the slack out of a button, and never the label with it.

    Two things make a button wider than its words: the padding the stylesheet
    gives it, and the space a layout hands it. This takes the first away, by
    marking the button compact, and caps the result at `fraction` of the width
    it started with.

    The cap is a cap, not a target. Until 4.79 it was applied to the label's own
    width, which is below what the label needs by construction, and a
    QPushButton does not elide: it centers the text and clips both ends, so
    "Add layer" was drawn as "d la" and "Compute R / T / A" as "ute R /". The
    floor here is the button's own size hint once it is compact, which is
    exactly the width of the label plus its padding, so a narrowed button is
    now as small as it can be while still saying what it does.
    """
    natural = button.sizeHint().width()
    button.setProperty("compact", True)
    style = button.style()
    style.unpolish(button)
    style.polish(button)
    button.setProperty("narrow_cap", int(round(natural * fraction)))
    refit(button)
    return button


def refit(button) -> None:
    """Recompute a narrowed button's cap for the label it carries now.

    Called when the interface language changes. The cap was worked out from the
    English label, and a Spanish one is longer: "Dataset choice..." becomes
    "Elección del conjunto de datos...", half as wide again, which the English
    cap would have clipped.
    """
    cap = button.property("narrow_cap")
    if cap is None:
        return
    button.setMaximumWidth(16777215)            # QWIDGETSIZE_MAX, to re-ask
    button.updateGeometry()
    needed = button.sizeHint().width()          # the label, and nothing spare
    button.setMaximumWidth(max(int(cap), needed))

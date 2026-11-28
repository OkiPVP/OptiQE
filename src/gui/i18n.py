"""
Interface language: English, Spanish and Mandarin Chinese.

Two decisions shape this file.

**The catalog is keyed on the English string, not on a symbolic name.** The
application was written with its English text inline, in about a thousand
places, and rewriting every one of those into `tr("stack.compute")` would be a
large change with nothing to show for it until the catalogs were also written.
Keying on the source text means the English build is exactly what it was, an
untranslated string falls back to English on its own, and a catalog can be
filled in a bit at a time.

**Translation is applied to the built widget tree, not at each call site.**
`retranslate()` walks a window and replaces the text of every widget that shows
any, remembering the original English on the widget itself so that switching
language twice does not translate a translation. The alternative, wrapping every
string where it is written, needs all thousand call sites touched before the
first word appears in Spanish. This needs none of them, and the call sites that
build text dynamically can be converted to `tr()` afterwards, one at a time.

What the walk cannot reach is a string built after it runs, which is most status
lines and every message box. Those use `tr()` directly.

Flags are drawn rather than written as emoji. Windows renders a regional
indicator pair as two letters rather than as a flag, so `🇪🇸` would have shown up
as "ES" in the one place the icon exists to be recognized at a glance.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

#: Code, endonym, and the colors the flag icon is drawn from. The endonym is
#: what goes in the menu: a reader looking for Spanish is looking for "Español".
LANGUAGES = (
    ("en", "English", "United States"),
    ("es", "Español", "Spain"),
    ("zh", "中文", "China"),
)

LANGUAGE_NAMES = {code: name for code, name, _ in LANGUAGES}

#: Where the catalogs live. One JSON file per language, mapping the English
#: source string to its translation. Missing keys fall back to English, so a
#: partial catalog is a usable catalog.
def _locale_dir() -> Path:
    """Where the catalogs are, running from source or frozen.

    PyInstaller unpacks data files under sys._MEIPASS, not beside the module, so
    the path next to __file__ exists only when running from the source tree.
    Both are tried, source first, so a corrected catalog dropped into the
    repository wins while developing.
    """
    import sys

    here = Path(__file__).resolve().parent / "locale"
    if here.is_dir():
        return here
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        return Path(meipass) / "gui" / "locale"
    return here


LOCALE_DIR = _locale_dir()

_current = "en"
_catalogue: dict[str, str] = {}
_missing: set[str] = set()


def available() -> list[str]:
    """Language codes with a catalog on disk, English always first."""
    codes = ["en"]
    for code, _, _ in LANGUAGES:
        if code != "en" and (LOCALE_DIR / f"{code}.json").exists():
            codes.append(code)
    return codes


def current() -> str:
    return _current


def set_language(code: str) -> None:
    """Load a catalog. Unknown or missing falls back to English silently."""
    global _current, _catalogue
    _missing.clear()
    if code == "en" or code not in LANGUAGE_NAMES:
        _current, _catalogue = "en", {}
        return
    path = LOCALE_DIR / f"{code}.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        _current, _catalogue = "en", {}
        return
    # The file may carry metadata alongside the strings; only the strings map.
    _catalogue = {k: v for k, v in data.get("strings", data).items()
                  if isinstance(v, str) and v}
    _current = code


def tr(text: str) -> str:
    """The catalog's version of `text`, or `text` itself.

    Whitespace around the string is preserved rather than translated, because a
    label written with a trailing space is using it for layout and a catalog
    keyed on the trimmed string is easier to fill.
    """
    if not text or _current == "en":
        return text
    stripped = text.strip()
    if not stripped:
        return text
    hit = _catalogue.get(stripped)
    if hit is None:
        _missing.add(stripped)
        return text
    lead = text[:len(text) - len(text.lstrip())]
    tail = text[len(text.rstrip()):]
    return f"{lead}{hit}{tail}"


#: Languages whose text matplotlib's bundled font cannot draw at all. A label
#: in one of these comes out as a row of empty boxes unless a system font with
#: the glyphs is installed, which is worse than leaving the label in English.
_NEEDS_GLYPH_FONT = {"zh"}

#: Candidates, in preference order. Microsoft YaHei ships with every supported
#: Windows; the rest cover a machine that has a Noto or Source Han installed.
_CJK_FONTS = ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC",
              "Source Han Sans SC", "Microsoft JhengHei", "SimSun")


@lru_cache(maxsize=8)
def _chart_font(code: str) -> str | None:
    """A font installed on this machine that can draw `code`, or None.

    matplotlib falls back to DejaVu Sans, which has no CJK glyphs and draws a
    box per character without raising, so the check has to be made before the
    text is handed to a figure rather than after.
    """
    if code not in _NEEDS_GLYPH_FONT:
        return None
    try:
        from matplotlib import font_manager
    except Exception:
        return None
    installed = {f.name for f in font_manager.fontManager.ttflist}
    for name in _CJK_FONTS:
        if name in installed:
            return name
    return None


def chart_font() -> str | None:
    """The font a figure has to be drawn in for the current language, if any."""
    return _chart_font(_current)


def tr_chart(text: str) -> str:
    """`tr`, but only where the result can actually be drawn in a figure.

    Axis labels go through this rather than `tr`: an untranslated label is
    readable, a translated one in a font without the glyphs is not.
    """
    if _current in _NEEDS_GLYPH_FONT and chart_font() is None:
        return text
    return tr(text)


def missing() -> list[str]:
    """Strings asked for in this session that the catalog did not have."""
    return sorted(_missing)


# --- applying a language to a window ---------------------------------------
#
# Each widget keeps its English text in a Qt property the first time it is
# translated, and every later translation starts from that. Without it, switching
# from Spanish to Chinese would look up the Spanish string in the Chinese
# catalog, miss, and leave the interface in Spanish.

_ORIGINAL = "i18nSource"
#: Marks a widget whose text is data rather than language. A material combo
#: holds database keys and the code reads them back with currentText(), so
#: translating one would not merely look odd, it would stop the material being
#: found. Same for a column picker filled from a file's own header.
_SKIP = "i18nSkip"


def skip(widget):
    """Leave this widget's text alone, whatever the language. Returns it."""
    widget.setProperty(_SKIP, True)
    return widget


def skipped(widget) -> bool:
    return bool(widget.property(_SKIP))


def _source(widget, getter, key: str) -> str:
    """The English text of one property, remembered on first use.

    What the walk last wrote is remembered beside it. A label rewritten at run
    time, a status line or a result summary, no longer shows what the walk left
    there, and its own text is then the new source: without that check, the next
    language switch would quietly put the older sentence back.
    """
    prop = f"{_ORIGINAL}_{key}"
    shown = f"{_ORIGINAL}_{key}_shown"
    stored = widget.property(prop)
    current = getter()
    last_written = widget.property(shown)
    if stored is None or (last_written is not None and last_written != current):
        stored = current
        widget.setProperty(prop, stored)
    return stored


def _retranslate_text(widget, getter, setter, key: str) -> None:
    """Translate one property and record what was written."""
    setter(tr(_source(widget, getter, key)))
    widget.setProperty(f"{_ORIGINAL}_{key}_shown", getter())


def retranslate(root) -> None:
    """Translate every piece of text under `root` that a person can read."""
    from PySide6.QtWidgets import (
        QAbstractButton, QComboBox, QGroupBox, QLabel, QLineEdit, QMenu,
        QTableWidget, QTabWidget, QWidget,
    )

    if root is None:
        return
    for widget in [root] + root.findChildren(QWidget):
        try:
            if skipped(widget):
                continue
            _retranslate_one(widget, QAbstractButton, QComboBox, QGroupBox,
                             QLabel, QLineEdit, QTableWidget, QTabWidget)
        except RuntimeError:
            # A widget deleted between the findChildren call and here.
            continue
    for menu in root.findChildren(QMenu):
        for action in menu.actions():
            if action.text():
                action.setText(tr(_source(action, action.text, "action")))


def _retranslate_one(widget, QAbstractButton, QComboBox, QGroupBox, QLabel,
                     QLineEdit, QTableWidget, QTabWidget) -> None:
    if isinstance(widget, QGroupBox) and widget.title():
        _retranslate_text(widget, widget.title, widget.setTitle, "title")
    elif isinstance(widget, QAbstractButton) and widget.text():
        _retranslate_text(widget, widget.text, widget.setText, "text")
        if widget.property("narrow_cap") is not None:
            # A narrowed button is held at the width its English label needed.
            # Ask again for the label it has now, or the translation is clipped.
            from gui.theme import refit
            refit(widget)
    elif isinstance(widget, QLabel) and widget.text():
        # A label showing a number or a path has nothing to translate, and
        # `tr` passes it through, so there is no need to tell them apart.
        # A SymbolLabel renders its text as HTML, so its source is asked for in
        # the plain form it was given in: reading the rendered form back and
        # setting it again escapes the markup and shows it literally.
        getter = getattr(widget, "plainText", widget.text)
        _retranslate_text(widget, getter, widget.setText, "text")
    elif isinstance(widget, QComboBox):
        stored = widget.property(f"{_ORIGINAL}_items")
        if stored is None:
            stored = [widget.itemText(i) for i in range(widget.count())]
            widget.setProperty(f"{_ORIGINAL}_items", stored)
        index = widget.currentIndex()
        widget.blockSignals(True)
        for i, original in enumerate(stored):
            if i < widget.count():
                widget.setItemText(i, tr(original))
        widget.setCurrentIndex(index)
        widget.blockSignals(False)
    elif isinstance(widget, QLineEdit) and widget.placeholderText():
        widget.setPlaceholderText(
            tr(_source(widget, widget.placeholderText, "placeholder")))

    if isinstance(widget, QTabWidget):
        stored = widget.property(f"{_ORIGINAL}_tabs")
        if stored is None:
            stored = [widget.tabText(i) for i in range(widget.count())]
            widget.setProperty(f"{_ORIGINAL}_tabs", stored)
        for i, original in enumerate(stored):
            if i < widget.count() and original:
                widget.setTabText(i, tr(original))

    if isinstance(widget, QTableWidget):
        stored = widget.property(f"{_ORIGINAL}_headers")
        if stored is None:
            stored = [(widget.horizontalHeaderItem(i).text()
                       if widget.horizontalHeaderItem(i) else None)
                      for i in range(widget.columnCount())]
            widget.setProperty(f"{_ORIGINAL}_headers", stored)
        for i, original in enumerate(stored):
            item = widget.horizontalHeaderItem(i)
            if item is not None and original:
                item.setText(tr(original))

    tip = widget.toolTip()
    if tip:
        _retranslate_text(widget, widget.toolTip, widget.setToolTip, "tip")


# --- flags ------------------------------------------------------------------


def flag_icon(code: str, height: int = 12):
    """A small flag for one language, drawn rather than loaded.

    Simplified on purpose: at twelve pixels the Spanish coat of arms and the
    exact geometry of fifty stars are a few gray pixels either way. What has to
    survive is which flag it is, and the bands and the canton do that.
    """
    from PySide6.QtCore import QRectF, Qt
    from PySide6.QtGui import QBrush, QColor, QIcon, QPainter, QPixmap, QPolygonF

    width = int(round(height * 1.5))
    pix = QPixmap(width, height)
    pix.fill(Qt.GlobalColor.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setPen(Qt.PenStyle.NoPen)

    if code == "es":
        red, gold = QColor("#AA151B"), QColor("#F1BF00")
        p.fillRect(QRectF(0, 0, width, height / 4), red)
        p.fillRect(QRectF(0, height / 4, width, height / 2), gold)
        p.fillRect(QRectF(0, 3 * height / 4, width, height / 4), red)
    elif code == "zh":
        red, gold = QColor("#DE2910"), QColor("#FFDE00")
        p.fillRect(QRectF(0, 0, width, height), red)
        p.setBrush(QBrush(gold))
        _star(p, QPolygonF, width * 0.22, height * 0.34, height * 0.22)
        for fx, fy in ((0.44, 0.14), (0.53, 0.28), (0.53, 0.50), (0.44, 0.64)):
            _star(p, QPolygonF, width * fx, height * fy, height * 0.08)
    else:
        blue, red = QColor("#3C3B6E"), QColor("#B22234")
        p.fillRect(QRectF(0, 0, width, height), QColor("#FFFFFF"))
        for band in range(0, 13, 2):
            p.fillRect(QRectF(0, band * height / 13.0, width, height / 13.0), red)
        p.fillRect(QRectF(0, 0, width * 0.42, height * 7 / 13.0), blue)
    p.end()
    return QIcon(pix)


def _star(painter, QPolygonF, cx: float, cy: float, r: float) -> None:
    """One five-pointed star, point up."""
    import math

    from PySide6.QtCore import QPointF

    points = []
    for i in range(10):
        angle = -math.pi / 2 + i * math.pi / 5
        radius = r if i % 2 == 0 else r * 0.4
        points.append(QPointF(cx + radius * math.cos(angle),
                              cy + radius * math.sin(angle)))
    painter.drawPolygon(QPolygonF(points))

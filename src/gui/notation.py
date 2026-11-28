"""
One place for how quantities are written in the interface.

Symbols and units had been typed by hand in every tab, so the same quantity
appeared as `mA/cm^2` in one table and `mA/cm2` in another, and `sigma`, `Sigma`
and `sigma_nm` all meant the roughness. Defining them once means a tab added later
inherits the spelling instead of inventing a new one.

Three rules, and the third is a limitation worth stating plainly.

**Superscripts are Unicode.** Qt widgets take plain text, and ² ³ ⁻¹ exist as
characters, so they work everywhere: table headers, combo entries, buttons,
tooltips and exported CSV alike.

**Subscripts are Unicode where the character exists.** It usually does not.
Unicode has subscript digits and ₐ ₑ ₒ ₓ ₕ ₖ ₗ ₘ ₙ ₚ ₛ ₜ, and nothing else, so
E_g, T_f and f_C cannot be written as plain text at all. `sub()` falls back to the
plain letter rather than to a lookalike from another script, which would break
copy and paste and search.

**Rich text is used wherever it can be made to work**, which is more places than
Qt supports out of the box:

  QLabel            renders HTML natively. `SymbolLabel` subclasses it and routes
                    every setText through `richify`, so a label reassigned later
                    keeps its subscripts without each call site remembering.
  Tooltips          render HTML natively; `set_tip` applies the same conversion.
  Tab titles        QTabBar draws plain text, so `RichTabWidget` paints the title
                    itself. An earlier attempt put a QLabel inside the tab with
                    setTabButton; Qt still reserved room for the tab's own empty
                    text and centered the pair, which left the title visibly off
                    center.
  Push buttons      QPushButton draws plain text, so `RichTextButton` lets the
                    style draw the button with an empty label and paints the text
                    over it, keeping hover, pressed and disabled states intact.
  Result tables     both the header and the cells, through `RichHeaderView` and
                    `RichCellDelegate`, installed together by `rich_table` from
                    `theme.style_result_table`. The custom header view and item
                    delegate this needed are the reason these were the last place
                    in the application where the notation was still wrong.
  The manual        `markdown_render` reads `_RICH_SUBS` below, so DOCUMENTATION.md
                    and CHANGELOG.md spell a quantity the way the tabs do without
                    the list being written twice.
  Figures           matplotlib mathtext, `$f_C(0)$`.

Two contexts remain plain, because Qt paints them itself and nothing short of a
custom view would change that: **combo box entries and group box titles**. Those
keep the flat `fC`, `Tf`, `Eg`, which is why `FC` and `FC_RICH` both exist: same
quantity, two contexts.

`richify` escapes before it substitutes, so every angle bracket in its output is
one it put there. That is what makes it safe to pass interpolated file names and
material names through it.

Exports are written UTF-8 with a BOM so Excel reads the superscripts correctly
instead of showing mojibake.
"""

from __future__ import annotations

from functools import lru_cache

_SUP = {
    "0": "⁰", "1": "¹", "2": "²", "3": "³", "4": "⁴",
    "5": "⁵", "6": "⁶", "7": "⁷", "8": "⁸", "9": "⁹",
    "+": "⁺", "-": "⁻", "=": "⁼", "(": "⁽", ")": "⁾",
    "n": "ⁿ", "i": "ⁱ",
}

_SUB = {
    "0": "₀", "1": "₁", "2": "₂", "3": "₃", "4": "₄",
    "5": "₅", "6": "₆", "7": "₇", "8": "₈", "9": "₉",
    "+": "₊", "-": "₋", "=": "₌", "(": "₍", ")": "₎",
    "a": "ₐ", "e": "ₑ", "o": "ₒ", "x": "ₓ", "h": "ₕ",
    "k": "ₖ", "l": "ₗ", "m": "ₘ", "n": "ₙ", "p": "ₚ",
    "s": "ₛ", "t": "ₜ",
}


def sup(text: str) -> str:
    """Superscript a short string. Every character used in a unit exponent exists."""
    return "".join(_SUP.get(c, c) for c in str(text))


def sub(text: str) -> str:
    """
    Subscript a short string, falling back to the plain character.

    The fallback is the point: `sub("C")` returns "C", not a small capital or a
    modifier letter that merely looks lowered. A lookalike would render as a
    subscript and then fail to match when the user searches or copies the text.
    Use the rich-text form below when a true subscript is needed and the widget
    can render one.
    """
    return "".join(_SUB.get(c, c) for c in str(text))


# --- symbols ---------------------------------------------------------------

ALPHA = "α"
SIGMA = "σ"
LAMBDA = "λ"
DELTA = "Δ"

# --- units and derived quantities ------------------------------------------

CM_1 = f"cm{sup('-1')}"          # cm⁻¹
NM_1 = f"nm{sup('-1')}"          # nm⁻¹
MA_CM2 = f"mA/cm{sup('2')}"      # mA/cm²
R2 = f"R{sup('2')}"              # R²
ALPHA_INV = f"{ALPHA}{sup('-1')}"

# --- quantities whose subscript Unicode cannot express ----------------------

FC = "fC"
FC_RICH = "f<sub>C</sub>"
TF = "Tf"
TF_RICH = "T<sub>f</sub>"
EG = "Eg"
EG_RICH = "E<sub>g</sub>"

# --- matplotlib -------------------------------------------------------------
#
# Figures are the one place where both directions work, since mathtext renders
# real subscripts, so plot labels use it rather than the flat forms above.

MPL_ALPHA = r"$\alpha$"
MPL_ALPHA_INV = r"$\alpha^{-1}$"
MPL_CM_1 = r"cm$^{-1}$"
MPL_NM_1 = r"nm$^{-1}$"
MPL_MA_CM2 = r"mA/cm$^2$"
MPL_FC0 = r"$f_C(0)$"
MPL_FC_X = r"$f_C(x)$"
MPL_TF = r"$T_f$"
MPL_MEAN_X = r"$\langle x \rangle$"   # generation-profile moment
MPL_FPATH = r"$f_{\mathrm{path}}$"      # light-path enhancement of the stack
MPL_APAR = r"$A_{\mathrm{par}}$"        # parasitic absorptance
MPL_MEAN_FC = r"$\langle f_C \rangle$"  # average collection efficiency

# Encoding for every CSV this application writes. The BOM is what makes Excel
# read the superscripts as superscripts instead of as two bytes of mojibake.
CSV_ENCODING = "utf-8-sig"


def esc(value) -> str:
    """Escape a value being interpolated into a rich-text label.

    Material names and file names come from files the application did not write,
    so a stray '<' or '&' would otherwise be swallowed as markup or render as
    nothing at all."""
    import html as _html

    return _html.escape(str(value))


def set_rich(label, html: str) -> None:
    """Set a QLabel's text as rich text explicitly, rather than relying on Qt's
    auto-detection, which guesses from the content and can be surprised by data."""
    from PySide6.QtCore import Qt

    label.setTextFormat(Qt.TextFormat.RichText)
    label.setText(html)


# Flat spellings and their true-subscript forms. Ordered longest first so
# "Eg,PV" is matched before "Eg". Word boundaries keep "Tf" from firing inside a
# device name that happens to contain those two letters.
_RICH_SUBS = (
    (r"\bEg,PV\b", "E<sub>g,PV</sub>"),
    (r"\bEg,Tauc\b", "E<sub>g,Tauc</sub>"),
    (r"\bEg\b", "E<sub>g</sub>"),
    # (2026-11-26) not the conference: "36th EU PVSEC" in a reference became E-sub-U
    (r"\bEU\b(?! PVSEC)", "E<sub>U</sub>"),
    (r"\bfC\b", "f<sub>C</sub>"),
    (r"\bfc\b", "f<sub>C</sub>"),
    (r"\bTf\b", "T<sub>f</sub>"),
    # A_par, the parasitic absorptance. Written with an underscore everywhere in
    # the source because that is what it is called in the code; the underscore is
    # a word character, so \b still anchors the match at both ends.
    (r"\bA_par\b", "A<sub>par</sub>"),
    (r"\bf_path\b", "f<sub>path</sub>"),
    (r"\bA_active\b", "A<sub>active</sub>"),
    # The absorber's own absorptance, as the shading limit A_par/A_act names it
    # (Herman, 2026-11-25: the underscore was on screen).
    (r"\bA_act\b", "A<sub>act</sub>"),
    # The R/T/A figure's own quantities. Written without a space on purpose:
    # "A total" also begins an ordinary English sentence, and richify runs over
    # prose as well as labels, so a rule matching it would subscript the word
    # "total" in "A total of five materials were clamped".
    (r"\bRtotal\b", "R<sub>total</sub>"),
    (r"\bTtotal\b", "T<sub>total</sub>"),
    (r"\bAtotal\b", "A<sub>total</sub>"),
    # The device quantities keep their subscripts in capitals: J_SC and V_OC are
    # how they are set in the literature, and at subscript size a capital is
    # simply easier to read than a lowercase letter. Both spellings are listed
    # because both occur in the source, `Jsc` in most labels and `J_sc` in the
    # dataset-comparison header.
    # Longest first: Jsc,max has to be matched before Jsc, or the comma and the
    # "max" are left stranded outside the subscript. J_SC,max is the optical
    # ceiling on photocurrent, taken from a modeled absorptance with no
    # transport in it, and it is a different quantity from a device's J_SC.
    (r"\bJsc,max\b", "J<sub>SC,max</sub>"),
    (r"\bJ_sc,max\b", "J<sub>SC,max</sub>"),
    (r"\bJ_SC,max\b", "J<sub>SC,max</sub>"),
    (r"\bJsc\b", "J<sub>SC</sub>"),
    (r"\bJ_sc\b", "J<sub>SC</sub>"),
    (r"\bVoc\b", "V<sub>OC</sub>"),
    (r"\bV_oc\b", "V<sub>OC</sub>"),
)

# The same symbols for matplotlib, which wants mathtext rather than HTML. Two
# spellings of one list is exactly what richify exists to avoid, so both come
# from one place: a label is written once, in plain text, and each renderer is
# handed its own form of it.
_MPL_SUBS = (
    (r"\bRtotal\b", r"$R_{total}$"),
    (r"\bTtotal\b", r"$T_{total}$"),
    (r"\bAtotal\b", r"$A_{total}$"),
    (r"\bTf\b", r"$T_f$"),
    (r"\bf_path\b", r"$f_{path}$"),
    # 2026-11-25: the text boxes on the IQE figure ("fC(0) unsupported", the
    # weak-fit warnings) wrote these with a plain C and a visible underscore.
    (r"\bfC\b", r"$f_C$"),
    (r"\bA_par\b", r"$A_{par}$"),
    (r"\bA_act\b", r"$A_{act}$"),
    (r"\bJsc,max\b", r"$J_{SC,max}$"),
    (r"\bJ_sc,max\b", r"$J_{SC,max}$"),
    (r"\bJsc\b", r"$J_{SC}$"),
    (r"\bJ_sc\b", r"$J_{SC}$"),
    (r"\bVoc\b", r"$V_{OC}$"),
    (r"\bV_oc\b", r"$V_{OC}$"),
)


def mathify(text: str) -> str:
    """
    The same plain label, spelled for matplotlib.

    Nothing is escaped here, unlike richify: mathtext has no injection surface
    and these strings are the application's own labels, never a file name or a
    material name arriving from outside.
    """
    import re

    out = str(text)
    for pattern, replacement in _MPL_SUBS:
        out = re.sub(pattern, replacement, out)
    return out



@lru_cache(maxsize=8192)
def richify(text: str) -> str:
    """
    Turn a plain sentence into rich text with real subscripts.

    The order matters and is the whole trick: the text is escaped first, so any
    '<' or '&' arriving from a file name or a material name is neutralized, and
    only then are the symbol spellings replaced. Every angle bracket in the result
    is therefore one this function put there, which is what makes it safe to feed
    arbitrary interpolated data through.

    Call sites keep writing plain strings, so nothing has to be maintained in two
    spellings, and a sentence that never mentions one of these symbols passes
    through unchanged apart from escaping.

    Cached because of where it ended up being called from. The result-table
    delegate runs it on every cell of every repaint, and a table of a few
    hundred rows repaints continuously while the mouse is dragged across it.
    Escaping and twenty regular expressions per cell per frame was enough to
    make the Sources list crawl. The function is pure, so the cache is only a
    question of size.
    """
    import re

    out = esc(text).replace("\n", "<br>")
    for pattern, replacement in _RICH_SUBS:
        out = re.sub(pattern, replacement, out)
    return out


#: Formatting an author may put into a help string by hand. richify escapes
#: everything, which is right for a material name arriving from a workbook and
#: wrong for these: the circled-i tooltips are written with <br> and <b> in the
#: source and were showing them as text, so every explanation in the program
#: read as one paragraph with tag names in it.
_KEEP_MARKUP = (
    "br", "br/", "b", "/b", "i", "/i", "u", "/u",
    "sub", "/sub", "sup", "/sup", "small", "/small",
)
_KEEP_ENTITIES = ("amp", "ndash", "mdash", "plusmn", "prime", "nbsp", "times",
                  "deg", "alpha", "sigma", "lambda", "le", "ge", "rarr",
                  "Delta", "sup2", "micro", "epsilon", "infin")


def richify_markup(text: str) -> str:
    """
    richify, for a string whose HTML the author wrote on purpose.

    Everything is escaped first, exactly as richify does, so interpolated data
    stays neutralized. Then the handful of formatting tags and entities that
    appear in this program's own help text are put back. A tag spelling that
    arrives from data therefore renders as formatting rather than as text,
    which for a <b> in a material name is a cosmetic surprise and not a hole:
    nothing here can produce a link, a script or an image.
    """
    out = richify(text)
    for tag in _KEEP_MARKUP:
        out = out.replace(f"&lt;{tag}&gt;", f"<{tag}>")
    for name in _KEEP_ENTITIES:
        out = out.replace(f"&amp;{name};", f"&{name};")
    return out


def set_text(label, text: str) -> None:
    """Set a label from a plain string, rendering the symbols as subscripts."""
    set_rich(label, richify(text))


def tip_html(text: str) -> str:
    """A help string as a tooltip Qt is sure to read as rich text.

    Qt decides between plain and rich text by looking for a tag. A sentence
    with no tag in it but an apostrophe, which richify escapes to &#x27;, was
    taken for plain text and shown with the entity spelled out: the help on
    "T measured as" read "the model&#x27;s total" (Herman, 2026-11-25). A
    plain-text tooltip is also never wrapped, so a long one ran across the
    screen as a single line, which is how the Auto ranges help looked like a
    sentence rather than a window. The <qt> wrapper settles both.
    """
    out = richify_markup(text)
    return out if out.startswith("<qt>") else f"<qt>{out}</qt>"


def set_tip(widget, text: str) -> None:
    """Same, for a tooltip, through tip_html.

    Through richify_markup, because a tooltip written in this program is
    written with paragraph breaks and bold in it. Escaping those turned the
    explanation of the IQE method into one run-on paragraph with tag names
    through it.
    """
    widget.setToolTip(tip_html(text))


#: Plain tooltips longer than this are rewritten as wrapped rich text.
LONG_TIP_CHARS = 70


def install_tooltip_wrapper(app) -> None:
    """Show every long plain-text tooltip in the application wrapped, once.

    Many tooltips are set with setToolTip directly, and Qt shows a plain one on
    a single line however long it is. An application-wide filter catches the
    moment a tooltip is about to be shown and shows it as rich text instead,
    with the symbols subscripted as everywhere else. The stored tooltip is not
    touched, so code and tests that read toolTip() see the text that was set.
    (A first version rewrote the stored text on ToolTipChange; that changed
    what toolTip() returned, 2026-11-25.)
    """
    import re

    from PySide6.QtCore import QEvent, QObject
    from PySide6.QtWidgets import QToolTip, QWidget

    tag = re.compile(r"<[A-Za-z/!][^<>]*>")

    if getattr(app, "_optiqe_tip_wrapper", None) is not None:
        return

    class _TipWrapper(QObject):
        def eventFilter(self, obj, event):
            if event.type() != QEvent.Type.ToolTip or not isinstance(obj, QWidget):
                return False
            try:
                text = obj.toolTip()
            except Exception:
                return False
            if not text or len(text) <= LONG_TIP_CHARS or tag.search(text):
                return False
            QToolTip.showText(event.globalPos(), f"<qt>{richify(text)}</qt>", obj)
            return True

    wrapper = _TipWrapper(app)
    app.installEventFilter(wrapper)
    app._optiqe_tip_wrapper = wrapper


# --- one way to write a number ---------------------------------------------

DECIMALS = 3

#: Significant digits in scientific notation, wherever a number is written that
#: way. Four: an extraction velocity or a diffusion coefficient is not known to
#: more, and a field documented as carrying four digits was printing five.
SIG_DIGITS = 4


def nm_with_error(value: float, sd: float | None) -> str:
    """
    A thickness and its statistical error, in whole nanometers.

    Nanometers carry no decimals anywhere in this program, and an error below
    half a nanometer would round to a "± 0" that claims the thickness is exact.
    It reads "± <1" instead. An error the data cannot bound reads as such.
    """
    import math

    base = f"{value:.0f}"
    if sd is None or (isinstance(sd, float) and math.isnan(sd)):
        return f"{base} nm"
    if not math.isfinite(sd):
        return f"{base} nm (error not determined)"
    return f"{base} ± {'<1' if sd < 0.5 else f'{sd:.0f}'} nm"


def fmt_value(value, decimals: int = DECIMALS) -> str:
    """
    One number, at most `decimals` places, in whichever notation keeps them.

    Three decimals is the house style, and taken literally it destroys half the
    quantities here: fc'(0) is around -7e-5 and "%.3f" renders that as "-0.000",
    which is not a rounded value but a wrong one. So the rule is three decimals in
    the notation that can carry them. Plain decimal where the magnitude allows it,
    scientific where it does not, and the switch is at the point where a fixed
    format would start eating significant digits rather than at a round number of
    zeros.

    Integers stay integers, because "600.000 nm" reads as a precision claim the
    thickness does not make.
    """
    import math

    if isinstance(value, str):
        return value
    try:
        v = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not math.isfinite(v):
        return "-"
    if v == 0:
        return "0"
    magnitude = abs(v)
    if magnitude >= 1e5 or magnitude < 10 ** (-decimals):
        # Four significant digits, always, whatever `decimals` says. In
        # scientific notation one digit sits before the point, so four digits
        # is three places: .4e wrote 1.0000e+06, five significant digits from
        # a field documented as carrying four, and a velocity is not known to
        # five. `decimals` still sets the fixed-point branch below, where it
        # means decimal places and a quantity between 1 and 1e5 is read at a
        # fixed precision rather than a fixed count of digits.
        return f"{v:.{SIG_DIGITS - 1}e}"
    if float(v).is_integer() and magnitude < 1e5:
        return f"{int(v)}"
    return f"{v:.{decimals}f}"


def ScientificSpinBox(parent=None, decimals: int = DECIMALS,
                      precision: int | None = None):
    """
    A number field that writes what it holds the way the rest of the tool does.

    A QDoubleSpinBox has a fixed number of decimal places, which is the wrong
    shape for a quantity that ranges over eleven decades: four places print the
    surface recombination velocity as 1000000.0000, where the four zeros after
    the point are not precision but padding, and the same four places would
    print a diffusion coefficient of 1e-4 as 0.0001 with one digit left. The
    field displays through fmt_value instead, which keeps a fixed number of
    significant figures and switches to scientific notation at the magnitude
    where a fixed format would start eating them.

    Typing is parsed with float, so "2e6" and "2000000" are the same entry, and
    the validator accepts a partly typed number rather than rejecting the "e"
    the moment it is pressed.

    `precision` is how many decimal places the box STORES, when that has to be
    more than it shows. A QDoubleSpinBox rounds its value to its decimals, so a
    slope of -5.3e-4 nm^-1 in a four-decimal box is held as -0.0005. With
    precision=12 it is held whole and still written -5.300e-04.
    """
    from PySide6.QtGui import QValidator
    from PySide6.QtWidgets import QDoubleSpinBox

    class _ScientificSpinBox(QDoubleSpinBox):
        def textFromValue(self, value):
            return fmt_value(value, decimals)

        def valueFromText(self, text):
            try:
                return float(str(text).strip().replace(",", ""))
            except ValueError:
                return self.value()

        def validate(self, text, pos):
            body = str(text).strip()
            if not body or body in ("-", "+", ".", "-.", "+."):
                return (QValidator.State.Intermediate, text, pos)
            try:
                float(body)
            except ValueError:
                # "1e", "1e-": on the way to a number, not a rejected one.
                if body.rstrip("eE+-") and body[-1] in "eE+-":
                    return (QValidator.State.Intermediate, text, pos)
                return (QValidator.State.Invalid, text, pos)
            return (QValidator.State.Acceptable, text, pos)

    box = _ScientificSpinBox(parent)
    box.setDecimals(decimals if precision is None else precision)
    return box


def _render_html(painter, rect, html: str, font, color: str, bold: bool = False,
                 align_center: bool = True, wrap: bool = False) -> None:
    """Draw a rich-text fragment centered in `rect`, in the given color.

    `wrap` (table cells, 2026-11-26): a fragment wider than the cell is broken
    into lines at the cell width and clipped to it. Without it a long reference
    with one symbol in it was drawn on one line across the neighboring columns.
    """
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QFont, QTextDocument, QTextOption

    doc = QTextDocument()
    doc.setDocumentMargin(0)
    doc_font = QFont(font)
    doc_font.setBold(bold)
    doc.setDefaultFont(doc_font)
    if wrap and align_center:
        doc.setDefaultTextOption(QTextOption(Qt.AlignmentFlag.AlignHCenter))
    doc.setHtml(f'<span style="color:{color};">{html}</span>')
    doc.setTextWidth(-1)
    if wrap and doc.size().width() > rect.width() - 4 > 0:
        doc.setTextWidth(rect.width() - 4)
    size = doc.size()
    if align_center:
        x = rect.x() + (rect.width() - size.width()) / 2.0
    else:
        x = rect.x()
    y = rect.y() + (rect.height() - size.height()) / 2.0
    painter.save()
    if wrap:
        painter.setClipRect(rect)
    painter.translate(QPointF(x, y))
    doc.drawContents(painter)
    painter.restore()


def _tab_colors(selected: bool):
    from .theme import CURRENT, LIGHT

    key = "accent" if selected else "muted"
    return CURRENT.get(key, LIGHT[key])


def _build_classes():
    """Defined lazily so importing this module does not require a QApplication."""
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QPainter
    from PySide6.QtWidgets import (
        QApplication, QCheckBox, QLabel, QPushButton, QStyle, QStyleOptionButton,
        QStyleOptionViewItem, QTabBar, QTabWidget,
    )

    class _SymbolLabel(QLabel):
        """
        Label that renders fC, Tf, Eg and EU with true subscripts.

        Overriding setText rather than converting at each call site means a label
        assigned new text later, which is most of the status and note labels, keeps
        its subscripts without every assignment having to remember. The text is
        escaped on the way through, so interpolated file and material names cannot
        inject markup.

        Do not use this for a label that is already written as HTML: its markup
        would be escaped and shown literally. Those few labels set their own.
        """

        def __init__(self, text: str = "", parent=None):
            super().__init__(parent)
            self.setTextFormat(Qt.TextFormat.RichText)
            self._plain = ""
            self.setText(text)

        def setText(self, text: str):
            self._plain = text
            super().setText(richify(text))

        def plainText(self) -> str:
            """The text as it was given, before the symbols were rendered.

            The retranslation walk reads a label's text to remember its English
            source and writes the translation back. Reading `text()` here hands
            it markup this class put there, and writing that back escapes it, so
            the label ends up showing a literal E&lt;sub&gt;g,PV&lt;/sub&gt;. The
            walk asks for this instead.
            """
            return self._plain

    class _RichTabBar(QTabBar):
        """
        Tab bar that can draw one or more titles as rich text.

        The first attempt put a QLabel inside the tab with `setTabButton`. Qt still
        reserves room for the tab's own (empty) text and centers the pair, so the
        label sat left of center and the tab looked lopsided. Painting the text
        ourselves puts it exactly where Qt would have put plain text, and picks up
        the selected and muted colors without a second widget to keep in sync.
        """

        def __init__(self, parent=None):
            super().__init__(parent)
            self._html: dict[int, str] = {}

        def set_html(self, index: int, html: str):
            self._html[index] = html
            self.updateGeometry()
            self.update()

        def tabSizeHint(self, index):
            hint = super().tabSizeHint(index)
            html = self._html.get(index)
            if html:
                from PySide6.QtGui import QFont, QTextDocument

                doc = QTextDocument()
                doc.setDocumentMargin(0)
                font = QFont(self.font())
                font.setBold(True)          # size for the selected (bold) state
                doc.setDefaultFont(font)
                doc.setHtml(html)
                doc.setTextWidth(-1)
                # the stylesheet's own 8px/16px tab padding
                hint.setWidth(int(doc.idealWidth()) + 34)
                hint.setHeight(max(hint.height(), int(doc.size().height()) + 16))
            return hint

        def paintEvent(self, event):
            # the tab text is empty for rich tabs, so this draws the shapes only
            super().paintEvent(event)
            if not self._html:
                return
            painter = QPainter(self)
            for index, html in self._html.items():
                if index >= self.count() or not self.isTabVisible(index):
                    continue
                selected = index == self.currentIndex()
                _render_html(painter, self.tabRect(index), html, self.font(),
                             _tab_colors(selected), bold=selected)
            painter.end()

    class _RichTabWidget(QTabWidget):
        """QTabWidget carrying the tab bar above. setTabBar is protected, so the
        only way to install one is from a subclass."""

        def __init__(self, parent=None):
            super().__init__(parent)
            self.setTabBar(_RichTabBar(self))

        def set_rich_tab_title(self, index: int, html: str, tooltip: str = ""):
            self.setTabText(index, "")
            self.tabBar().set_html(index, html)
            if tooltip:
                self.setTabToolTip(index, tooltip)

    class _RichTextButton(QPushButton):
        """
        Push button whose label is rich text.

        QPushButton renders plain text only, so a subscript is impossible in the
        ordinary way, and Unicode has no subscript C to fall back on. The button is
        drawn by the style as usual with an empty label, then the text is painted
        over it, which keeps every hover, pressed and disabled state intact.
        """

        def __init__(self, html: str, parent=None):
            super().__init__(parent)
            self._html = html
            self.setText("")

        def setRichText(self, html: str):
            self._html = html
            self.updateGeometry()
            self.update()

        def sizeHint(self):
            from PySide6.QtGui import QTextDocument

            hint = super().sizeHint()
            doc = QTextDocument()
            doc.setDocumentMargin(0)
            doc.setDefaultFont(self.font())
            doc.setHtml(self._html)
            doc.setTextWidth(-1)
            hint.setWidth(int(doc.idealWidth()) + 34)   # the stylesheet's padding
            # And the height. A subscript sits below the baseline, so the
            # document is taller than the line of plain text the base class
            # measured, and _render_html centers it in whatever room it is
            # given: at 10 pt the slack absorbed the difference, at 13 pt it did
            # not and the descenders were cut off.
            hint.setHeight(max(hint.height(), int(doc.size().height()) + 12))
            return hint

        def paintEvent(self, event):
            from .theme import CURRENT, LIGHT

            painter = QPainter(self)
            opt = QStyleOptionButton()
            self.initStyleOption(opt)
            opt.text = ""
            self.style().drawControl(QStyle.ControlElement.CE_PushButton, opt, painter, self)
            key = "text" if self.isEnabled() else "disabled"
            _render_html(painter, self.rect(), self._html, self.font(),
                         CURRENT.get(key, LIGHT[key]))
            painter.end()

    class _RichTextCheckBox(QCheckBox):
        """
        Check box whose label is rich text.

        Same problem and same remedy as _RichTextButton: Qt draws the label
        itself as plain text, so the box is drawn by the style with an empty
        label and the text is painted beside it. The indicator's own geometry is
        taken from the style rather than guessed, so the label lines up with the
        box at any font size or platform theme, and the whole widget stays
        clickable because only the painting changed.
        """

        def __init__(self, html: str, parent=None):
            super().__init__(parent)
            self._html = html
            self.setText("")

        def setRichText(self, html: str):
            self._html = html
            self.updateGeometry()
            self.update()

        def _indicator_width(self) -> int:
            opt = QStyleOptionButton()
            self.initStyleOption(opt)
            w = self.style().subElementRect(
                QStyle.SubElement.SE_CheckBoxIndicator, opt, self).width()
            gap = self.style().pixelMetric(
                QStyle.PixelMetric.PM_CheckBoxLabelSpacing, opt, self)
            return int(w + max(gap, 4))

        def sizeHint(self):
            from PySide6.QtGui import QTextDocument

            hint = super().sizeHint()
            doc = QTextDocument()
            doc.setDocumentMargin(0)
            doc.setDefaultFont(self.font())
            doc.setHtml(self._html)
            doc.setTextWidth(-1)
            hint.setWidth(self._indicator_width() + int(doc.idealWidth()) + 6)
            hint.setHeight(max(hint.height(), int(doc.size().height()) + 6))
            return hint

        def paintEvent(self, event):
            from .theme import CURRENT, LIGHT

            painter = QPainter(self)
            opt = QStyleOptionButton()
            self.initStyleOption(opt)
            opt.text = ""
            self.style().drawControl(QStyle.ControlElement.CE_CheckBox,
                                     opt, painter, self)
            rect = self.rect().adjusted(self._indicator_width(), 0, 0, 0)
            key = "text" if self.isEnabled() else "disabled"
            _render_html(painter, rect, self._html, self.font(),
                         CURRENT.get(key, LIGHT[key]), align_center=False)
            painter.end()

    from PySide6.QtWidgets import QHeaderView, QStyledItemDelegate, QToolButton

    class _RichHeaderView(QHeaderView):
        """
        Header that draws its section titles as rich text.

        A QTableWidget header is painted by the style from a plain string, so
        "fC(0)" stays flat there however carefully the rest of the interface
        renders it. Every result table in this application is headed by symbols
        that need subscripts, which made the tables the last place the notation
        was wrong. The section is drawn without its label and the text is painted
        over it, the same trick the tab bar and the buttons use.
        """

        def __init__(self, orientation, parent=None):
            super().__init__(orientation, parent)
            self.setSectionsClickable(False)
            self.setHighlightSections(False)

        def _html_for(self, index: int) -> str:
            model = self.model()
            if model is None:
                return ""
            text = model.headerData(index, self.orientation(), Qt.ItemDataRole.DisplayRole)
            return richify(str(text)) if text else ""

        def paintSection(self, painter, rect, index):
            from .theme import CURRENT, LIGHT

            html = self._html_for(index)
            painter.save()
            model = self.model()
            saved = None
            # The label is blanked for the paint with the model's signals
            # blocked. Unblocked, each swap emitted headerDataChanged, the header
            # measured every section again, and the IQE tab spent 85 % of each
            # scroll step (77 ms) laying out header text (2026-10-26).
            blocked = False
            if model is not None and html:
                # draw the section furniture with an empty label, then the text
                saved = model.headerData(index, self.orientation(), Qt.ItemDataRole.DisplayRole)
                blocked = model.blockSignals(True)
                model.setHeaderData(index, self.orientation(), "", Qt.ItemDataRole.DisplayRole)
            super().paintSection(painter, rect, index)
            if saved is not None:
                model.setHeaderData(index, self.orientation(), saved, Qt.ItemDataRole.DisplayRole)
                model.blockSignals(blocked)
            painter.restore()
            if html:
                _render_html(painter, rect, html, self.font(),
                             CURRENT.get("muted", LIGHT["muted"]), bold=True)

        def sectionSizeFromContents(self, index):
            from PySide6.QtCore import QSize
            from PySide6.QtGui import QFont, QTextDocument

            size = super().sectionSizeFromContents(index)
            html = self._html_for(index)
            if html:
                key = (html, self.font().key())
                cache = self.__dict__.setdefault("_size_cache", {})
                if key in cache:
                    w_, h_ = cache[key]
                    return QSize(max(size.width(), w_), max(size.height(), h_))
                doc = QTextDocument()
                doc.setDocumentMargin(0)
                font = QFont(self.font())
                font.setBold(True)
                doc.setDefaultFont(font)
                doc.setHtml(html)
                doc.setTextWidth(-1)
                cache[key] = (int(doc.idealWidth()) + 10, int(doc.size().height()) + 10)
                size = QSize(max(size.width(), cache[key][0]),
                             max(size.height(), cache[key][1]))
            return size

    class _RichCellDelegate(QStyledItemDelegate):
        """
        Cell painter for the few columns whose contents carry a symbol.

        Only cells whose text actually contains one of the known spellings are
        drawn this way; everything else goes through the ordinary delegate, so a
        table of numbers pays nothing for this.
        """

        def _needs_rich(self, text: str) -> bool:
            return bool(text) and richify(text) != esc(text)

        def initStyleOption(self, option, index):
            super().initStyleOption(option, index)
            # Center every cell. A results table is a grid of short numbers under
            # centered headers, and left-aligning the numbers puts each one at the
            # far edge of its column, away from the heading it belongs to.
            option.displayAlignment = (Qt.AlignmentFlag.AlignCenter
                                       | Qt.AlignmentFlag.AlignVCenter)

        def paint(self, painter, option, index):
            text = index.data(Qt.ItemDataRole.DisplayRole)
            if not self._needs_rich(str(text or "")):
                super().paint(painter, option, index)
                return
            from .theme import CURRENT, LIGHT

            opt = QStyleOptionViewItem(option)
            self.initStyleOption(opt, index)
            opt.text = ""
            style = opt.widget.style() if opt.widget else QApplication.style()
            style.drawControl(QStyle.ControlElement.CE_ItemViewItem, opt, painter, opt.widget)
            _render_html(painter, option.rect, richify(str(text)), option.font,
                         CURRENT.get("text", LIGHT["text"]), align_center=True,
                         wrap=True)

        def sizeHint(self, option, index):
            from PySide6.QtCore import QSize
            from PySide6.QtGui import QTextDocument

            hint = super().sizeHint(option, index)
            text = str(index.data(Qt.ItemDataRole.DisplayRole) or "")
            if self._needs_rich(text):
                doc = QTextDocument()
                doc.setDocumentMargin(0)
                doc.setDefaultFont(option.font)
                doc.setHtml(richify(text))
                doc.setTextWidth(-1)
                hint = QSize(int(doc.idealWidth()) + 8, hint.height())
            return hint

    class _InfoDot(QToolButton):
        """
        A small circled 'i' carrying one sentence of explanation.

        The explanations used to sit under the controls as permanent paragraphs.
        They are worth having and worth reading once, and after that they are
        clutter that pushes the actual controls off the screen. This keeps the
        text and hides it: the icon marks that there is something to know, and
        hovering or clicking says what.
        """

        def __init__(self, text: str, parent=None):
            super().__init__(parent)
            self.setText("i")
            self.setProperty("infoDot", "true")
            self.setCursor(Qt.CursorShape.WhatsThisCursor)
            self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            self.setAutoRaise(True)
            self.set_info(text)
            self.clicked.connect(self._show)

        def set_info(self, text: str):
            self._info = text
            self.setToolTip(tip_html(text))

        def _show(self):
            # A tooltip alone is not enough on a touchpad, where hovering long
            # enough is awkward, so a click shows the same text as a popup.
            from PySide6.QtWidgets import QToolTip
            QToolTip.showText(self.mapToGlobal(self.rect().bottomLeft()),
                              tip_html(self._info), self)

    # Index-addressed by the factory functions below, so APPEND only: inserting
    # in the middle silently renumbers SymbolLabel, InfoDot and rich_table.
    return (_RichTabBar, _RichTabWidget, _RichTextButton, _SymbolLabel,
            _RichHeaderView, _RichCellDelegate, _InfoDot, _RichTextCheckBox)


_CLASSES = None


def _classes():
    global _CLASSES
    if _CLASSES is None:
        _CLASSES = _build_classes()
    return _CLASSES


def RichTabWidget(parent=None):
    """A QTabWidget whose tab titles may be rich text."""
    return _classes()[1](parent)


def RichTextButton(text: str, parent=None):
    """A QPushButton whose label carries true subscripts."""
    return _classes()[2](richify(text), parent)


def RichTextCheckBox(text: str, parent=None):
    """A QCheckBox whose label carries true subscripts."""
    return _classes()[7](richify(text), parent)


def SymbolLabel(text: str = "", parent=None):
    """A QLabel that renders fC, Tf, Eg and EU with true subscripts."""
    return _classes()[3](text, parent)


def InfoDot(text: str, parent=None):
    """A small circled 'i' that reveals its explanation, wrapped, on demand."""
    return _classes()[6](text, parent)


def rich_table(table) -> None:
    """
    Make one QTableWidget render symbols properly, header and cells alike.

    Called from theme.style_result_table, so every result table in the
    application gets it without each one remembering to ask.
    """
    from PySide6.QtCore import Qt

    _, _, _, _, header_cls, delegate_cls, _, _ = _classes()
    header = header_cls(Qt.Orientation.Horizontal, table)
    table.setHorizontalHeader(header)
    delegate = delegate_cls(table)
    table.setItemDelegate(delegate)
    # keep a reference: Qt does not take ownership of a delegate set this way
    table._rich_delegate = delegate


def refresh_rich_tab_titles(tabs) -> None:
    """Repaint rich tab titles after a theme or selection change."""
    bar = tabs.tabBar()
    if hasattr(bar, "set_html"):
        bar.update()

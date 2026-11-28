"""
Render the bundled Markdown documents as styled rich text.

Written because `QTextDocument.setMarkdown` gives no control over how the result
looks. It parses the Markdown correctly and then hardcodes the appearance into
the document it builds:

    <body style=" font-family:'Sans Serif'; font-size:9pt; ...">

'Sans Serif' resolves to a generic bitmap face on Windows, 9pt is small, and
every heading, paragraph and table cell carries its own inline `style=`
attribute. A default stylesheet cannot override any of it, because inline styles
win. The document therefore looked like a text editor rather than a manual, which
is what prompted this.

So the Markdown is converted here instead, to clean HTML with no inline styles,
and the appearance comes from one stylesheet that follows the application theme.
Only the subset the two documents actually use is supported: headings,
paragraphs, bold, italic, inline code, fenced code blocks, tables, bulleted and
numbered lists, block quotes, horizontal rules and links.

The second thing this fixes is notation. The documents are plain text on disk, so
a subscript can only be written `f_C` and a superscript `cm^-1`. Rendered
verbatim those read as typing errors. `_notation` turns them into real `<sub>`
and `<sup>` where an underscore means a subscript, and leaves them alone where
`add_material.py` and `nk_optical_constants.xlsx` mean exactly what they say.

Telling those two apart is the whole difficulty, and the first attempt got it
wrong in a way worth recording. It accepted at most three characters after the
underscore, on the theory that anything longer was an identifier. That converted
`T_f` and `E_g` and left `T_glass`, `J_incident` and `A_slab` exactly as typed,
so the same paragraph showed both spellings and the result read worse than no
conversion at all. What actually separates them is what comes *before* the
underscore: a quantity has a single symbol there, an identifier has a word. So
`led_2700K` and `best_linear_window` are left alone by the rule itself rather
than by a length limit, and the length limit is gone.

The third thing is that equations are set rather than printed. A fenced block of
equations used to be held in a `<pre>`, which preserved the author's alignment
and made the mathematics look like console output. It is laid out as a borderless
table here instead, split on the columns the author aligned by hand. That became
necessary as well as nicer once the subscripts were real: a subscript is narrower
than a full character, so a fixed pitch had stopped lining anything up anyway.
Blocks whose layout *is* the notation, meaning the matrices and the one fraction
bar, are tagged ```fixed in the source and keep their pitch.
"""

from __future__ import annotations

import html
import re

#: Monospace faces, best first. Cascadia and Consolas ship with Windows.
CODE_FONTS = ("Cascadia Mono", "Consolas", "IBM Plex Mono", "DejaVu Sans Mono",
              "Courier New", "monospace")

#: Faces for set equations, best first. Cambria Math ships with Windows and
#: draws Greek, the integral sign and the primes at the same weight as the
#: Latin letters, which is the part a UI face gets wrong.
MATH_FONTS = ("Cambria Math", "Cambria", "Georgia", "STIX Two Text",
              "Times New Roman", "serif")

#: Faces for the manual, best first. The interface is set in a sans because an
#: interface is read in glances; the manual is the one place in this
#: application where somebody reads continuously, and for that a serif is
#: easier, which is why nearly every book is set in one.
#:
#: Cambria leads because it was drawn for screens, because it ships with
#: Windows, and because the equations are already set in Cambria Math: prose
#: and formula then share one design rather than colliding at every display
#: line. Georgia is the usual second choice but sits below Constantia here,
#: since Georgia's numerals are old-style and this manual is full of numbers
#: inside sentences. The Song faces at the end are the Chinese serif, so a
#: translated manual is set in a serif too rather than falling back to the
#: system sans.
DOC_FONTS = ("Cambria", "Constantia", "Charter", "Source Serif 4",
             "IBM Plex Serif", "Noto Serif", "Georgia", "Times New Roman",
             "Noto Serif CJK SC", "Source Han Serif SC", "SimSun", "serif")

#: What can carry a subscript: a Latin letter, the two non-Latin symbols these
#: documents use as quantities (ñ for a complex index, ℓ for a length), or the
#: closing bracket of an average, as in ⟨fC⟩_G.
_BASE = "[A-Za-zñℓ⟩]"

#: One base character, then one or more underscore groups: E_g, T_f, A_active,
#: A_film_2nd. Exactly one character before the first underscore is what keeps
#: `add_material`, `led_2700K` and `best_linear_window` out: an identifier has a
#: whole word there, a subscripted quantity has a single symbol.
_SUB_PROSE = re.compile(
    rf"(?<![A-Za-z0-9_]){_BASE}(?:_[A-Za-z0-9]{{1,12}})+(?![A-Za-z0-9_])")
#: The same inside an equation, with two differences. Up to four characters may
#: precede the underscore, since IQE_al and EQE_meas are quantities too and
#: nothing in an equation block is a file name. And a digit may sit immediately
#: before the symbol, because in an equation that is a coefficient: `2S_b` is
#: twice S_b, and the prose rule, which forbids it to keep `led_2700K` intact,
#: was leaving every such coefficient unsubscripted in the middle of otherwise
#: correct formulas.
_SUB_MATH = re.compile(
    rf"(?<![A-Za-z_]){_BASE}{{1,4}}(?:_[A-Za-z0-9]{{1,12}})+(?![A-Za-z0-9_])")

#: cm^-1, cm^2, 10^4, ∫₀^∞. The caret never means anything else in these
#: documents.
_SUP = re.compile(r"\^(-?[0-9]{1,3}|-?[A-Za-z]{1,2}|∞)")

#: The braced forms, which the equations use where the script is more than a
#: character or two: I_{L-2,L-1}, e^{-alpha x}.
_SUB_BRACED = re.compile(r"_\{([^{}]{1,24})\}")
_SUP_BRACED = re.compile(r"\^\{([^{}]{1,24})\}")


def _one_subscript(m) -> str:
    """`A_film_2nd` to A with the subscript `film,2nd`.

    A chain of underscores is one subscript with several parts, never several
    subscripts, so the parts are joined with a comma the way they would be
    written by hand.
    """
    base, _, rest = m.group(0).partition("_")
    return f"{base}<sub>{','.join(p for p in rest.split('_') if p)}</sub>"


def _notation(text: str, math: bool = False) -> str:
    """Subscripts and superscripts, on already-escaped text outside code.

    `math` widens the subscript rule for equation blocks and equation spans,
    where every underscore is a subscript. Anything in those that must stay
    literal, such as the `rt_apar` mode key, is written in backticks and never
    reaches this function.
    """
    text = _SUB_BRACED.sub(r"<sub>\1</sub>", text)
    text = _SUP_BRACED.sub(r"<sup>\1</sup>", text)
    text = (_SUB_MATH if math else _SUB_PROSE).sub(_one_subscript, text)
    return _SUP.sub(r"<sup>\1</sup>", text)


#: Anything that smells like something you would type at a prompt or read in a
#: source file. Generous on purpose: mistaking an equation for a command only
#: leaves a literal caret, while the reverse would put a subscript inside a file
#: name and change what the documentation tells you to run.
_COMMAND = re.compile(
    r"(^\s*(python|pip|py|\$|>|#|from\s|import\s|set\s|export\s))"
    r"|(\.py\b)|(\.xlsx\b)|(\.csv\b)|(\.exe\b)|(--[a-z])|(/>)|(\bdef\s)",
    re.MULTILINE)


def _looks_like_a_command(text: str) -> bool:
    return bool(_COMMAND.search(text))


#: Operators that appear in an equation and never in a file name, an identifier
#: or a control label. A backticked span carrying one of these is a formula that
#: happens to be in backticks, and `(1 − R − T) − A_par` should read as an
#: equation rather than as something you would type.
_MATH_CHARS = set("−·∫Σ⟨⟩≈≤≥"
                  "√×∂αβτωξ")
#: Brackets and quotes mark the span as a literal string instead: a column
#: header such as `Absorption coefficient (λ) [cm⁻¹]` must be shown exactly as
#: the workbook spells it, and `<Name>_k` is a naming rule, not a subscript.
_LITERAL_CHARS = set('[]"<>')


def _is_math_span(text: str) -> bool:
    """Whether a backticked span is a formula rather than something literal."""
    if _looks_like_a_command(text) or _LITERAL_CHARS & set(text):
        return False
    return bool(_MATH_CHARS & set(text))


def _inline(text: str) -> str:
    """One line of Markdown inline markup to HTML.

    Code spans are pulled out first and put back last, so nothing inside a
    backtick is escaped twice, emphasized, or given a subscript.
    """
    spans: list[str] = []

    def stash(m):
        body = m.group(1)
        if _is_math_span(body):
            spans.append(f'<span class="mth">{_math_text(body)}</span>')
        else:
            spans.append(f"<code>{html.escape(body)}</code>")
        return f"\x00{len(spans) - 1}\x00"

    text = re.sub(r"`([^`]+)`", stash, text)
    text = html.escape(text)
    # Images before links, since the syntax differs by one leading '!'. A
    # `figure:` target is resolved by the tab against a rendered plot rather
    # than a file on disk, which is what lets the document stay plain text.
    text = re.sub(r"!\[([^\]]*)\]\(([^)]+)\)",
                  r'<p class="fig"><img src="\2"><br><span class="cap">\1</span></p>',
                  text)
    # links before emphasis: a URL can contain underscores
    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"(?<![\w*])\*([^*\n]+)\*(?![\w*])", r"<i>\1</i>", text)
    text = _flat_spellings(_notation(text))
    for i, s in enumerate(spans):
        text = text.replace(f"\x00{i}\x00", s)
    return text


#: Two or more spaces is a column break inside an equation block. The documents
#: align their equations by hand, and that alignment is the author's statement of
#: which parts belong together. It is read back here and turned into a table,
#: rather than preserved by holding the whole block at a fixed pitch, which is
#: what made the equations look like terminal output.
_GAP = re.compile(r"\s{2,}")
#: The sign an equation is aligned on. Arrows and inequalities are deliberately
#: absent: they occur inside expressions, where a break would be wrong.
_RELATION = re.compile(r"\s(=|≈|≡)\s")
#: Below this, leading spaces are an offset inside the first column; at or above
#: it, the line is a continuation of the one before and belongs in the second.
_CONTINUATION_INDENT = 6


def _math_text(text: str) -> str:
    """One equation fragment as HTML, with backticked runs kept literal.

    The escape hatch matters in exactly one place and would matter again: the
    IQE-denominator table names the mode keys `rt_apar` and `rt_tf`, which are
    strings the software understands, next to quantities such as IQE_al, which
    are subscripts. Backticks say which is which.
    """
    spans: list[str] = []

    def stash(m):
        spans.append(f"<code>{html.escape(m.group(1))}</code>")
        return f"\x00{len(spans) - 1}\x00"

    out = _notation(html.escape(re.sub(r"`([^`]+)`", stash, text)), math=True)
    out = _flat_spellings(out)
    for i, s in enumerate(spans):
        out = out.replace(f"\x00{i}\x00", s)
    return out


def _outside_tags(text: str, fn) -> str:
    """Apply `fn` to the text between tags, never to a tag itself.

    Two things depend on this. A link's href must not be rewritten, or a DOI
    containing one of the spellings below would stop resolving, and the body of
    a `<sub>` must not be rewritten either, or a subscript would be nested
    inside a subscript.
    """
    parts = re.split(r"(<[^>]*>)", text)
    return "".join(p if i % 2 else fn(p) for i, p in enumerate(parts))


def _flat_spellings(text: str) -> str:
    """Jsc, Tf, fC, Eg as the interface renders them.

    The documents write these flat, because that is how they have to be written
    in a plain-text file, and the tabs already render them with true subscripts
    through `notation.richify`. Reusing that module's list rather than repeating
    it here is the point: the manual and the interface then spell a quantity the
    same way by construction, and a spelling added later is added once.

    Three things keep this off text that only looks like a quantity. Code spans
    are lifted out before it runs, so a file name in backticks is untouched;
    `_outside_tags` keeps it off hrefs and out of existing subscripts; and every
    pattern is anchored on word boundaries. Checked against all three bundled
    documents: every one of the 150-odd matches is the quantity, not a file name
    and not two letters inside a longer word.
    """
    try:
        from .notation import _RICH_SUBS
    except Exception:                      # rendered outside the package
        return text

    def once(chunk: str) -> str:
        for pattern, replacement in _RICH_SUBS:
            chunk = re.sub(pattern, replacement, chunk)
        return chunk

    return _outside_tags(text, once)


def _fixed_block(body: str) -> str:
    """A block whose layout is part of the notation: a matrix, a fraction bar.

    Set at a fixed pitch, because the alignment carries meaning here, but in the
    same one-cell table the equations use. Qt ignores `margin-left` on a `<pre>`
    while honoring it on a table, so a `<pre>` sat twelve pixels left of every
    equation near it, which read as a mistake rather than as a different kind of
    block. Spaces become hard spaces for the same reason they would in a `<pre>`:
    the columns are the notation.
    """
    lines = [_math_text(ln).replace(" ", "&nbsp;")
             for ln in body.rstrip("\n").split("\n")]
    return ('<table class="eq" border="0" cellspacing="0" cellpadding="3">'
            f'<tr><td class="eqf">{"<br>".join(lines)}</td></tr></table>')


def _is_note(cell: str) -> bool:
    """Whether a trailing cell is prose about the equation rather than more of it.

    A note is set muted and italic, so this has to be wrong in the safe
    direction: a second equation mistaken for a note would be italicised, which
    reads as a mistake, while a note left upright merely looks plain.
    """
    return bool(cell) and not _RELATION.search(cell) and cell[0] in "(abcdefghijklmnopqrstuvwxyz"


def _equation_cells(line: str, split: bool = True):
    """One source line as (indent, cells), or None if it is blank."""
    body = line.rstrip()
    if not body.strip():
        return None
    indent = len(body) - len(body.lstrip())
    cells = [c for c in _GAP.split(body.strip()) if c]
    # Split the first cell on its relation sign, so `R_glass = |...|²`, written
    # with single spaces, lands in the same two columns as `x        = R_b · τ`,
    # where the author already put the sign in a column of its own.
    m = _RELATION.search(cells[0]) if split else None
    if m:
        cells = [cells[0][:m.start()].rstrip(),
                 m.group(1) + " " + cells[0][m.end():].lstrip()] + cells[1:]
    return indent, cells


def _equation_block(body: str) -> str:
    """An equation block as a set table rather than as preformatted text.

    Qt's rich text has no maths support, so the choice is between holding the
    block at a fixed pitch, which preserves the author's alignment and looks like
    a console, and laying it out as a borderless table, which reads as an
    equation. The table wins, and it wins twice over once the subscripts are
    real: a subscript is narrower than a full character, so a fixed pitch stopped
    lining anything up the moment the notation started rendering.
    """
    rough = [_equation_cells(ln) for ln in body.split("\n")]
    # Break the equals sign into a column of its own only when two or more lines
    # would line up on it. A lone equation has nothing to align with, and
    # splitting it just opens a gap between the quantity and its own sign.
    aligned = sum(1 for p in rough if p and len(p[1]) > 1
                  and (p[1][1].startswith(("=", "≈", "≡"))
                       or _RELATION.search(p[1][0])))
    parsed = rough if aligned >= 2 else [
        _equation_cells(ln, split=False) for ln in body.split("\n")]
    if not any(p for p in parsed):
        return ""
    width = max(len(p[1]) for p in parsed if p)
    rows = []
    for item in parsed:
        if item is None:
            if rows:                       # a blank line is a gap, not a border
                rows.append(f'<tr><td class="eqg" colspan="{width}">&nbsp;</td></tr>')
            continue
        indent, cells = item
        if indent >= _CONTINUATION_INDENT and len(cells) == 1 and rows:
            rows.append(f'<tr><td class="eqa"></td>'
                        f'<td class="eqb" colspan="{max(width - 1, 1)}">'
                        f'{_math_text(cells[0])}</td></tr>')
            continue
        out = ["<tr>"]
        for i in range(width):
            cell = cells[i] if i < len(cells) else ""
            last = i == len(cells) - 1 and len(cells) > 1
            cls = "eqa" if i == 0 else ("eqc" if last and _is_note(cell) else "eqb")
            lead = "&nbsp;" * indent if i == 0 else ""
            out.append(f'<td class="{cls}">{lead}{_math_text(cell)}</td>')
        out.append("</tr>")
        rows.append("".join(out))
    return ('<table class="eq" border="0" cellspacing="0" cellpadding="3">'
            + "".join(rows) + "</table>")


def _table(rows: list[str]) -> str:
    """A GitHub-style pipe table. The second row is the alignment rule."""
    def cells(line):
        line = line.strip()
        if line.startswith("|"):
            line = line[1:]
        if line.endswith("|"):
            line = line[:-1]
        return [c.strip() for c in line.split("|")]

    head = cells(rows[0])
    body = [cells(r) for r in rows[2:]]
    out = ['<table cellspacing="0" cellpadding="7">', "<tr>"]
    out += [f"<th>{_inline(c)}</th>" for c in head]
    out.append("</tr>")
    for r in body:
        out.append("<tr>")
        out += [f"<td>{_inline(c)}</td>" for c in (r + [""] * len(head))[:len(head)]]
        out.append("</tr>")
    out.append("</table>")
    return "".join(out)


def to_html(md: str) -> str:
    """The Markdown subset these documents use, as clean HTML."""
    lines = md.replace("\r\n", "\n").split("\n")
    out: list[str] = []
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]

        if line.startswith("```"):
            info = line[3:].strip().lower()
            i += 1
            block = []
            while i < n and not lines[i].startswith("```"):
                block.append(lines[i])
                i += 1
            i += 1
            body = "\n".join(block)
            # Most fenced blocks in these documents are equations, not commands,
            # and an equation showing a literal `E_U` or `^2` reads as a typo.
            # Three destinations:
            #
            #   fixed    a matrix or a fraction bar, where the layout is the
            #            notation. Held at a fixed pitch, notation rendered.
            #   equation everything else that is not a command: laid out as a
            #            set table in a maths face.
            #   code     anything that looks like something you would type, so
            #            `add_material.py --replace` survives exactly as written.
            if info == "fixed":
                out.append(_fixed_block(body))
            elif info in ("", "text", "math") and not _looks_like_a_command(body):
                out.append(_equation_block(body))
            else:
                out.append("<pre>" + html.escape(body) + "</pre>")
            continue

        if not line.strip():
            i += 1
            continue

        if re.match(r"^\s{0,3}(-{3,}|\*{3,}|_{3,})\s*$", line):
            out.append("<hr>")
            i += 1
            continue

        m = re.match(r"^(#{1,6})\s+(.*)$", line)
        if m:
            lvl = len(m.group(1))
            out.append(f"<h{lvl}>{_inline(m.group(2).strip())}</h{lvl}>")
            i += 1
            continue

        # a table needs a pipe row followed by a rule row
        if "|" in line and i + 1 < n and re.match(r"^\s*\|?[\s:\-|]+\|[\s:\-|]*$",
                                                  lines[i + 1]):
            block = [line, lines[i + 1]]
            i += 2
            while i < n and "|" in lines[i] and lines[i].strip():
                block.append(lines[i])
                i += 1
            out.append(_table(block))
            continue

        if re.match(r"^\s*>", line):
            block = []
            while i < n and re.match(r"^\s*>", lines[i]):
                block.append(re.sub(r"^\s*>\s?", "", lines[i]))
                i += 1
            out.append("<blockquote>" + to_html("\n".join(block)) + "</blockquote>")
            continue

        m = re.match(r"^(\s*)([-*+]|\d+[.)])\s+(.*)$", line)
        if m:
            ordered = not m.group(2) in "-*+"
            tag = "ol" if ordered else "ul"
            items = []
            while i < n:
                mm = re.match(r"^(\s*)([-*+]|\d+[.)])\s+(.*)$", lines[i])
                if not mm:
                    # a continuation line belongs to the item above it
                    if items and lines[i].strip() and lines[i].startswith(("  ", "\t")):
                        items[-1] += " " + lines[i].strip()
                        i += 1
                        continue
                    break
                items.append(mm.group(3).strip())
                i += 1
            out.append(f"<{tag}>" + "".join(f"<li>{_inline(x)}</li>" for x in items)
                       + f"</{tag}>")
            continue

        para = []
        while i < n and lines[i].strip() and not lines[i].startswith(("#", "```", ">")) \
                and not re.match(r"^\s*([-*+]|\d+[.)])\s+", lines[i]) \
                and not re.match(r"^\s{0,3}(-{3,}|\*{3,}|_{3,})\s*$", lines[i]):
            para.append(lines[i].strip())
            i += 1
        if para:
            out.append("<p>" + _inline(" ".join(para)) + "</p>")
        else:
            i += 1
    return "\n".join(out)


def stylesheet(palette: dict, ui_fonts, point_size: int = 10) -> str:
    """The document stylesheet, following the application theme.

    Qt's rich text understands a small subset of CSS. Everything here is inside
    it: font, color, margins, padding, borders and background. Spacing is done
    with margins rather than line-height, which Qt applies inconsistently.

    Every block that carries body text names its color, rather than inheriting
    it from `body`. Qt does not take the document's default text color from a
    stylesheet, only from the widget palette, so a document rendered anywhere
    other than inside a themed QTextBrowser came out in the platform's default
    text color, which on a dark Windows theme is white on white.
    """
    text = palette.get("text", "#161616")
    muted = palette.get("muted", "#6F6F6F")
    accent = palette.get("accent_dark", palette.get("accent", "#0F62FE"))
    border = palette.get("border", "#C6C6C6")
    panel = palette.get("panel", "#F4F4F4")
    surface = palette.get("surface", "#FFFFFF")
    header = palette.get("header", "#E0E0E0")
    body_font = ", ".join(f"'{f}'" for f in ui_fonts)
    mono_font = ", ".join(f"'{f}'" for f in CODE_FONTS)
    math_font = ", ".join(f"'{f}'" for f in MATH_FONTS)
    s = point_size
    return f"""
    body   {{ font-family: {body_font}; font-size: {s + 1}pt; color: {text};
              background-color: {surface}; }}
    p      {{ font-family: {body_font}; font-size: {s + 1}pt; color: {text};
              margin-top: 7px; margin-bottom: 7px; }}
    h1     {{ font-family: {body_font}; font-size: {s + 11}pt; font-weight: 600;
              color: {text}; margin-top: 20px; margin-bottom: 10px; }}
    h2     {{ font-family: {body_font}; font-size: {s + 7}pt; font-weight: 600;
              color: {text}; margin-top: 22px; margin-bottom: 8px; }}
    h3     {{ font-family: {body_font}; font-size: {s + 4}pt; font-weight: 600;
              color: {text}; margin-top: 18px; margin-bottom: 6px; }}
    h4     {{ font-family: {body_font}; font-size: {s + 2}pt; font-weight: 600;
              color: {muted}; margin-top: 14px; margin-bottom: 4px; }}
    h5, h6 {{ font-family: {body_font}; font-size: {s + 1}pt; font-weight: 600;
              color: {muted}; margin-top: 12px; margin-bottom: 4px; }}
    a      {{ color: {accent}; text-decoration: none; }}
    code   {{ font-family: {mono_font}; font-size: {s}pt;
              background-color: {panel}; color: {text}; }}
    pre    {{ font-family: {mono_font}; font-size: {s}pt;
              background-color: {panel}; color: {text};
              border: 1px solid {border};
              margin-top: 9px; margin-bottom: 9px; }}
    span.mth {{ font-family: {math_font}; font-size: {s + 2}pt; color: {text}; }}
    td.eqf {{ border-style: none; font-family: {mono_font};
              font-size: {s + 1}pt; color: {text}; }}
    table.eq {{ border-style: none; background-color: {surface};
                margin-left: 10px; margin-top: 12px; margin-bottom: 14px; }}
    td.eqa {{ border-style: none; font-family: {math_font};
              font-size: {s + 3}pt; color: {text}; }}
    td.eqb {{ border-style: none; font-family: {math_font};
              font-size: {s + 3}pt; color: {text}; }}
    td.eqc {{ border-style: none; font-family: {body_font};
              font-size: {s}pt; color: {muted}; font-style: italic; }}
    td.eqg {{ border-style: none; font-size: {max(s - 5, 2)}pt; }}
    table  {{ border: 1px solid {border}; margin-top: 10px; margin-bottom: 12px; }}
    th     {{ font-family: {body_font}; font-size: {s}pt;
              background-color: {header}; color: {text}; font-weight: 600;
              border: 1px solid {border}; }}
    td     {{ font-family: {body_font}; font-size: {s}pt; color: {text};
              border: 1px solid {border}; }}
    blockquote {{ font-family: {body_font}; font-size: {s + 1}pt; color: {muted};
                  margin-left: 14px; margin-right: 8px;
                  margin-top: 8px; margin-bottom: 8px; }}
    hr     {{ height: 1px; border-width: 0; background-color: {border}; }}
    li     {{ font-family: {body_font}; font-size: {s + 1}pt; color: {text};
              margin-top: 3px; margin-bottom: 3px; }}
    p.fig  {{ margin-top: 14px; margin-bottom: 16px; }}
    span.cap {{ font-family: {body_font}; color: {muted};
                 font-size: {s - 1}pt; font-style: italic; }}
    """


_FIGREF = re.compile(r"!\[[^\]]*\]\(figure:([A-Za-z0-9_]+)\)")


def figure_names(md: str) -> list:
    """The `figure:` targets a document asks for, in order, without repeats."""
    seen, out = set(), []
    for name in _FIGREF.findall(md):
        if name not in seen:
            seen.add(name)
            out.append(name)
    return out

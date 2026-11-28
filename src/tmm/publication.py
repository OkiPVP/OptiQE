"""
The publication report (5.4.7): everything a methods section and its
supporting information need, in a Word document.

A result is only as reproducible as its description. The stack, each layer's
thickness and treatment, where every n and k came from, the fit windows, the
collection model and its parameters with their errors: all of it is on screen
somewhere, across six tabs, and all of it has to be copied out by hand before a
paper can say it. This module holds the report as data (sections of paragraphs,
tables and figures, and a numbered reference list) and writes it as .docx, with
every DOI a link. Beside it, the references are written as BibTeX, RIS and a
plain list of DOIs, which is what a citation manager imports: Zotero, Mendeley
and EndNote all take a DOI and fetch the rest themselves.

Nothing here knows about Qt; the dialog in gui/publication_dialog.py gathers
the content from the tabs and hands it over.
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from .version import APP_NAME, RELEASE_DATE, __version__

#: The method paper the software implements, as CITATION.cff gives it.
METHOD_REFERENCE = (
    "K. Taretto, H. Heffner, J. R. Bautista-Quijano, M. Córdoba, E. Olguín, A. Bou, "
    "Y. Du, B. Rivkin, Y. Vaynzof, Simple Detection of Imperfect Charge Extraction at "
    "Contacts - Application to Perovskite Solar Cells, Advanced Energy Materials 15 "
    "(2025) e04734.")
METHOD_DOI = "10.1002/aenm.202504734"
SOFTWARE_REFERENCE = (
    f"H. Heffner, K. Taretto, {APP_NAME}: optical and charge-collection analysis of "
    f"thin-film solar cells, version {__version__} ({RELEASE_DATE[:4]}), software.")


@dataclass
class Link:
    """A table cell or run of text that is a hyperlink."""
    text: str
    url: str


@dataclass
class Table:
    headers: list
    rows: list                  # of lists of str | Link
    caption: str = ""


@dataclass
class Figure:
    png: bytes
    caption: str


@dataclass
class Section:
    title: str
    #: in order: ("p", str) | ("bullets", [str]) | ("table", Table) | ("figure", Figure)
    blocks: list = field(default_factory=list)

    def p(self, text: str):
        if text:
            self.blocks.append(("p", text))

    def bullets(self, items):
        items = [i for i in items if i]
        if items:
            self.blocks.append(("bullets", items))

    def table(self, table: Table):
        if table.rows:
            self.blocks.append(("table", table))

    def figure(self, figure: Figure):
        self.blocks.append(("figure", figure))


@dataclass
class Reference:
    text: str
    doi: str = ""

    @property
    def url(self) -> str:
        return f"https://doi.org/{self.doi}" if self.doi else ""


class References:
    """A numbered list, each reference numbered by its first citation."""

    def __init__(self):
        self.items: list[Reference] = []
        self._index: dict = {}

    def cite(self, text: str, doi: str = "") -> int:
        doi = clean_doi(doi)
        key = doi.lower() if doi else " ".join((text or "").split()).lower()
        if not key:
            return 0
        if key not in self._index:
            self.items.append(Reference(" ".join((text or "").split()) or doi, doi))
            self._index[key] = len(self.items)
        return self._index[key]


@dataclass
class Report:
    title: str
    sections: list = field(default_factory=list)
    references: References = field(default_factory=References)
    created: str = field(default_factory=lambda: datetime.now().strftime("%Y-%m-%d %H:%M"))


def clean_doi(doi: str) -> str:
    """A bare DOI from whatever form it was stored in."""
    doi = (doi or "").strip()
    doi = re.sub(r"^(https?://)?(dx\.)?doi\.org/", "", doi, flags=re.I)
    doi = re.sub(r"^doi:\s*", "", doi, flags=re.I)
    return doi if doi.startswith("10.") else ""


# --- Word --------------------------------------------------------------------

def _hyperlink(paragraph, url: str, text: str):
    """python-docx has no hyperlink API; this is the documented workaround."""
    from docx.opc.constants import RELATIONSHIP_TYPE
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    r_id = paragraph.part.relate_to(url, RELATIONSHIP_TYPE.HYPERLINK, is_external=True)
    link = OxmlElement("w:hyperlink")
    link.set(qn("r:id"), r_id)
    run = OxmlElement("w:r")
    props = OxmlElement("w:rPr")
    style = OxmlElement("w:rStyle")
    style.set(qn("w:val"), "Hyperlink")
    props.append(style)
    color = OxmlElement("w:color")
    color.set(qn("w:val"), "0563C1")
    props.append(color)
    under = OxmlElement("w:u")
    under.set(qn("w:val"), "single")
    props.append(under)
    run.append(props)
    t = OxmlElement("w:t")
    t.text = text
    t.set(qn("xml:space"), "preserve")
    run.append(t)
    link.append(run)
    paragraph._p.append(link)


def _shade(cell, hex_fill: str):
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_fill)
    cell._tc.get_or_add_tcPr().append(shd)


def write_docx(report: Report, path: str) -> None:
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Cm, Pt, RGBColor

    doc = Document()
    for s in doc.sections:
        s.left_margin = s.right_margin = Cm(2.0)
        s.top_margin = s.bottom_margin = Cm(2.0)
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10.5)
    props = doc.core_properties
    props.title = report.title
    props.author = f"{APP_NAME} {__version__}"
    props.comments = "Generated by the Publication report of " + APP_NAME

    doc.add_heading(report.title, level=0)
    sub = doc.add_paragraph()
    run = sub.add_run(f"Generated by {APP_NAME} {__version__} ({RELEASE_DATE}) on "
                      f"{report.created}. Every value is as the program held it when "
                      f"the report was written; references are numbered in order of "
                      f"first citation and listed at the end, with their DOIs.")
    run.italic = True
    run.font.color.rgb = RGBColor(0x55, 0x55, 0x55)

    n_table = n_figure = 0
    for section in report.sections:
        doc.add_heading(section.title, level=1)
        for kind, content in section.blocks:
            if kind == "p":
                doc.add_paragraph(content)
            elif kind == "bullets":
                for item in content:
                    doc.add_paragraph(item, style="List Bullet")
            elif kind == "table":
                n_table += 1
                cap = doc.add_paragraph()
                r = cap.add_run(f"Table {n_table}. ")
                r.bold = True
                cap.add_run(content.caption)
                table = doc.add_table(rows=1 + len(content.rows), cols=len(content.headers))
                table.style = "Table Grid"
                for j, h in enumerate(content.headers):
                    cell = table.rows[0].cells[j]
                    cell.text = ""
                    cell.paragraphs[0].add_run(str(h)).bold = True
                    _shade(cell, "DCE6F1")
                for i, row in enumerate(content.rows, start=1):
                    for j, value in enumerate(row):
                        cell = table.rows[i].cells[j]
                        cell.text = ""
                        para = cell.paragraphs[0]
                        if isinstance(value, Link):
                            _hyperlink(para, value.url, value.text)
                        else:
                            para.add_run("" if value is None else str(value))
                for row in table.rows:
                    for cell in row.cells:
                        for para in cell.paragraphs:
                            for run in para.runs:
                                run.font.size = Pt(9)
                doc.add_paragraph()
            elif kind == "figure":
                n_figure += 1
                doc.add_picture(io.BytesIO(content.png), width=Cm(16.5))
                doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
                cap = doc.add_paragraph()
                r = cap.add_run(f"Figure {n_figure}. ")
                r.bold = True
                cap.add_run(content.caption)

    if report.references.items:
        doc.add_heading("References", level=1)
        for i, ref in enumerate(report.references.items, start=1):
            para = doc.add_paragraph()
            para.paragraph_format.left_indent = Cm(0.8)
            para.paragraph_format.first_line_indent = Cm(-0.8)
            para.add_run(f"[{i}]  {ref.text} ")
            if ref.doi:
                _hyperlink(para, ref.url, ref.url)
    doc.save(path)


# --- citation managers -------------------------------------------------------

def _bib_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("{", "\\{").replace("}", "\\}")


def write_bibtex(refs: References, path: str) -> None:
    """One entry per reference: the DOI a manager resolves, the text as a note."""
    out = [f"% {APP_NAME} {__version__} publication report, references in order of "
           f"first citation. Entries carry the DOI; import them and let the citation "
           f"manager complete the record from it.\n"]
    for i, r in enumerate(refs.items, start=1):
        kind = "article" if r.doi else "misc"
        fields = []
        if r.doi:
            fields += [f"  doi = {{{r.doi}}}", f"  url = {{{r.url}}}"]
        fields.append(f"  note = {{{_bib_escape(r.text)}}}")
        out.append(f"@{kind}{{optiqe_ref{i},\n" + ",\n".join(fields) + "\n}\n")
    Path(path).write_text("\n".join(out), encoding="utf-8")


def write_ris(refs: References, path: str) -> None:
    lines = []
    for r in refs.items:
        lines.append("TY  - JOUR" if r.doi else "TY  - GEN")
        if r.doi:
            lines += [f"DO  - {r.doi}", f"UR  - {r.url}"]
        lines.append(f"N1  - {r.text}")
        lines.append("ER  - ")
        lines.append("")
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def write_doi_list(refs: References, path: str) -> int:
    """The DOIs, one per line: paste into Zotero's "Add Item by Identifier"."""
    dois = [r.doi for r in refs.items if r.doi]
    Path(path).write_text("\n".join(dois) + ("\n" if dois else ""), encoding="utf-8")
    return len(dois)

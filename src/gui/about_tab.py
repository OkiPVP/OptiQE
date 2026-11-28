"""
About tab: who made this, what it computes, and exactly which build is running.

The last part is the one that earns its place. Most of what makes a result hard to
reproduce later is not the physics but the context: which executable, which
materials workbook, which library versions, whether the wavelength grid came from
the bundled file or one dropped next to the exe. All of that is collected here and
can be copied to the clipboard in one click, so a question about a number six
months from now starts from facts instead of recollection.

Logos are loaded from files rather than embedded. An institution's logo is its
trademark and the application has no business shipping a copy it was not given, so
the tab looks for image files and shows a labeled placeholder naming the file it
wants when they are absent. The same external-first rule the materials database
uses applies: a `logos/` folder next to the executable wins over the bundled one,
so a logo can be added or updated without a rebuild.
"""

from __future__ import annotations

import platform
import sys
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QApplication, QFrame, QGroupBox, QHBoxLayout, QLabel, QPushButton,
    QScrollArea, QVBoxLayout, QWidget,
)

from tmm import provenance
from tmm.version import APP_NAME, RELEASE_DATE, __version__

from .notation import SymbolLabel
from .scroll_guard import harden_focus
from .theme import muted

# A common bounding box rather than a common height. The logos have very
# different shapes, a square emblem beside wide wordmarks, and scaling them all
# to one height would leave the square one looking half the size of the others.
# 250 rather than 290 since a fourth logo joined the row (2026-11-25): four at
# 290 asked for 1200 px and a 1280 px screen scrolled sideways.
LOGO_MAX_W, LOGO_MAX_H = 250, 80
LOGO_EXTENSIONS = (".png", ".jpg", ".jpeg", ".svg", ".svgz", ".webp")

# (display name, preferred file name, keywords, what the institution is)
#
# The keywords matter more than the preferred name. A logo downloaded from an
# institution arrives called something like "IFW_Logo_EN.svg" or
# "isologotipo-unco-azul.png", and renaming it is a step people forget and then
# spend ten minutes debugging. Any file in the folder whose name contains one of
# these keywords is accepted.
INSTITUTIONS = [
    ("IFW Dresden",
     "ifw_dresden", ("ifw", "leibniz"),
     "Leibniz Institute for Solid State and Materials Research, Dresden, Germany"),
    # 5.4.7: the combined CONICET, PROBIEN and Comahue logo replaces the
    # university's own, and the institute is named beside the university.
    ("Universidad Nacional del Comahue, PROBIEN CONICET institute",
     "uncomahue_probien", ("probien", "unco", "comahue"),
     "National University of Comahue and the PROBIEN institute of CONICET, "
     "Neuquén, Argentina"),
    # The Cluster of Excellence of Prof. Yana Vaynzof, its speaker, which funds
    # this work. The logo is TU Dresden's own file, Rec2-Logo_RGB.png, which
    # the keywords find under that name.
    ("REC² Cluster of Excellence",
     "rec2", ("rec2", "rec²", "responsible"),
     "Responsible Electronics in the Climate Change Era, TU Dresden, Germany"),
    # 2026-11-25 (Herman): the fellowship that supported the project. The logo
    # is the foundation's two-color wordmark (green and blue, the colors of
    # its own website), cropped to its content, logos/fundacion_williams.png.
    ("Fundación Williams",
     "fundacion_williams", ("williams",),
     "Williams Foundation, Buenos Aires, Argentina"),
]

#: The acknowledgment in the form the cluster asks for it, quoted from TU
#: Dresden's own project page for REC², not composed here: the EXC number and
#: the project ID are what a funder searches for, and a paraphrase that drops
#: or mistypes either is an acknowledgment that cannot be found.
#: Source: https://nano.tu-dresden.de/project/2032_dfg_rec2/ (funding period
#: 1 January 2026 to 31 December 2032).
FUNDING_ACKNOWLEDGMENT = (
    "Funding by the DFG via the \u2018Responsible Electronics in the Climate Change "
    "Era \u2013 REC\u00b2\u2019 Cluster of Excellence (EXC 3035, Project-ID "
    "533607596) is gratefully acknowledged. This project was supported by the "
    "Williams Foundation through the Argentinian fellowship 2026."
)


def _logo_dirs() -> list:
    """External folder first, so a logo can be added without a rebuild."""
    dirs = []
    if getattr(sys, "frozen", False):
        dirs.append(Path(sys.executable).resolve().parent / "logos")
        dirs.append(Path(sys._MEIPASS) / "data" / "logos")
    root = Path(__file__).resolve().parent.parent.parent
    dirs.append(root / "logos")
    dirs.append(root / "data" / "logos")
    return dirs


def find_logo(base: str, keywords=()) -> Path | None:
    """
    The preferred file name first, then any image in the folder whose name
    contains one of the institution's keywords, so a file kept under the name the
    institution published it with is still found.

    The preferred name is looked for in every folder before any keyword is.
    When a logo is replaced (5.4.7: Comahue's by the PROBIEN one), a `logos/`
    folder beside an older executable still holds the old file, and its name
    matches the keywords; searched folder by folder, it would win over the new
    file bundled inside the build.
    """
    dirs = _logo_dirs()
    for folder in dirs:
        for ext in LOGO_EXTENSIONS:
            candidate = folder / f"{base}{ext}"
            if candidate.exists():
                return candidate
    for folder in dirs:
        if not folder.is_dir():
            continue
        for candidate in sorted(folder.iterdir()):
            if candidate.suffix.lower() not in LOGO_EXTENSIONS:
                continue
            name = candidate.stem.lower()
            if any(word in name for word in keywords):
                return candidate
    return None


class LogoBlock(QWidget):
    """One institution: its logo if a file was supplied, its name either way."""

    def __init__(self, display: str, base: str, keywords, subtitle: str, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setAlignment(Qt.AlignmentFlag.AlignHCenter)

        path = find_logo(base, keywords)
        pixmap = QPixmap(str(path)) if path else QPixmap()
        image = QLabel()
        image.setAlignment(Qt.AlignmentFlag.AlignCenter)
        if not pixmap.isNull():
            image.setPixmap(pixmap.scaled(
                LOGO_MAX_W, LOGO_MAX_H,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation))
            image.setToolTip(str(path))
        else:
            # Say what is missing and where to put it, rather than leaving a gap
            image.setText(f"[ {display} logo ]\n\nDrop {base}.png into the\n"
                          f"logos folder beside the executable")
            image.setFrameShape(QFrame.Shape.StyledPanel)
            image.setMinimumSize(LOGO_MAX_W, LOGO_MAX_H + 24)
            muted(image)
        layout.addWidget(image)

        name = QLabel(f"<b>{display}</b>")
        name.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(name)

        sub = QLabel(subtitle)
        sub.setAlignment(Qt.AlignmentFlag.AlignCenter)
        sub.setWordWrap(True)
        muted(sub)
        layout.addWidget(sub)


class AboutTab(QWidget):
    """
    get_context is supplied by the main window and returns the few runtime facts
    the tab cannot see for itself: the materials file in use and how many
    materials it holds.
    """

    def __init__(self, get_context=None, parent=None):
        super().__init__(parent)
        self.get_context = get_context

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        outer.addWidget(scroll)
        content = QWidget()
        scroll.setWidget(content)
        layout = QVBoxLayout(content)

        # --- title -----------------------------------------------------------
        title = QLabel(f"<h2>{APP_NAME}</h2>")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(title)

        version = QLabel(f"Version {__version__}, {RELEASE_DATE}")
        version.setAlignment(Qt.AlignmentFlag.AlignCenter)
        muted(version)
        layout.addWidget(version)

        blurb = SymbolLabel(
            "Optical and charge-collection analysis of thin-film solar cells. "
            "Transfer matrix modeling of the stack, thickness fitting against "
            "measured reflectance, the front-stack transmittance Tf that corrects "
            "EQE, collection efficiency fC from the IQE, analytical fC(x) models, "
            "Kramers-Kronig transforms and a consistency panel over all of it."
        )
        blurb.setWordWrap(True)
        blurb.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(blurb)

        # --- institutions -----------------------------------------------------
        logo_box = QGroupBox("Institutions and funding")
        logo_row = QHBoxLayout(logo_box)
        logo_row.addStretch(1)
        for display, base, keywords, subtitle in INSTITUTIONS:
            logo_row.addWidget(LogoBlock(display, base, keywords, subtitle))
            logo_row.addStretch(1)
        layout.addWidget(logo_box)

        # --- acknowledgment ----------------------------------------------------
        ack_box = QGroupBox("Acknowledgment")
        ack_layout = QVBoxLayout(ack_box)
        ack = QLabel(f"<p>{FUNDING_ACKNOWLEDGMENT}</p>")
        ack.setWordWrap(True)
        ack.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        ack_layout.addWidget(ack)
        layout.addWidget(ack_box)

        # --- authors ----------------------------------------------------------
        authors_box = QGroupBox("Authors")
        authors_layout = QVBoxLayout(authors_box)
        # 2026-11-25 (Herman): his title is Dr. Dr.-Ing., TU Dresden is his
        # second affiliation, and IFW Dresden is written with its abbreviation
        # last; Kurt's second affiliation is the PROBIEN institute of CONICET.
        authors = QLabel(
            "<p><b>Dr. Dr.-Ing. Herman Heffner</b><br>"
            "Leibniz Institute for Solid State and Materials Research (IFW Dresden)<br>"
            "Technical University of Dresden (TU Dresden)</p>"
            "<p><b>Prof. Dr. Kurt Taretto</b><br>"
            "Universidad Nacional del Comahue<br>"
            "Instituto de Investigaci&oacute;n y Desarrollo en Ingenier&iacute;a de "
            "Procesos, Biotecnolog&iacute;a y Energ&iacute;as Alternativas "
            "(PROBIEN-CONICET)</p>"
            "<p>Developed with Claude Code (Anthropic).</p>"
        )
        authors.setWordWrap(True)
        authors_layout.addWidget(authors)
        layout.addWidget(authors_box)

        # --- citing -----------------------------------------------------------
        cite_box = QGroupBox("Citing this work")
        cite_layout = QVBoxLayout(cite_box)
        cite = QLabel(
            "<p>The collection analysis, and the analytical f<sub>C</sub>(x) models "
            "behind the Collection Model tab, implement the method published in:</p>"
            "<p style='margin-left:12px'>"
            "Taretto, K.; Heffner, H.; Bautista-Quijano, J. R.; C&oacute;rdoba, M.; "
            "Olgu&iacute;n, E.; Bou, A.; Du, Y.; Rivkin, B.; Vaynzof, Y. "
            "Simple Detection of Imperfect Charge Extraction at Contacts &ndash; "
            "Application to Perovskite Solar Cells. "
            "<i>Adv. Energy Mater.</i> <b>2025</b>, <i>15</i> (48), e04734. "
            "<a href='https://doi.org/10.1002/aenm.202504734'>"
            "https://doi.org/10.1002/aenm.202504734</a></p>"
            "<p>Cite that paper for f<sub>C</sub>(0), f<sub>C</sub>&#x27;(0), the "
            "Urbach extraction and the f<sub>C</sub>(x) models. The transfer matrix "
            "implementation and the T<sub>f</sub> correction are this tool's own "
            "and need no separate citation.</p>"
        )
        cite.setWordWrap(True)
        cite.setOpenExternalLinks(True)
        cite.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction)
        cite_layout.addWidget(cite)

        self.copy_cite_btn = QPushButton("Copy the citation")
        self.copy_cite_btn.clicked.connect(self.copy_citation)
        self.copy_cite_btn.setToolTip("Puts the reference on the clipboard in ACS style.")
        cite_layout.addWidget(self.copy_cite_btn, alignment=Qt.AlignmentFlag.AlignLeft)
        layout.addWidget(cite_box)

        # --- honest limits ----------------------------------------------------
        limits_box = QGroupBox("Before publishing a number from this tool")
        limits_layout = QVBoxLayout(limits_box)
        limits = SymbolLabel(
            "Run the Consistency tab. It grades every self-test the tool can "
            "perform, failures first, and it is the fastest way to find out that an "
            "input is wrong rather than a fit.\n\n"
            "Two limits are worth carrying in your head. Everything the model says "
            "about a device is conditional on the layer stack being right, and the "
            "tool cannot verify the stack for you: it can only tell you when the "
            "measurement contradicts it. And fC(0) is an extrapolation, so quote it "
            "with the systematic error bar the tool reports, not with the regression "
            "error alone.\n\n"
            "Calculations are for normal incidence, unpolarised light."
        )
        limits.setWordWrap(True)
        limits_layout.addWidget(limits)
        layout.addWidget(limits_box)

        # --- license ----------------------------------------------------------
        licence_box = QGroupBox("Copyright and license")
        licence_layout = QVBoxLayout(licence_box)
        licence = QLabel(
            f"<p><b>{provenance.COPYRIGHT}</b></p>"
            "<p>Free software under the MIT license. You may use it, study it, "
            "change it, and build on it, including in commercial work, as long "
            "as the copyright notice travels with it.</p>"
            "<p>The interface is built on Qt through PySide6, used under the "
            "LGPL v3; the full source of this application is published, so Qt "
            "can be replaced. See THIRD_PARTY_LICENSES.md.</p>"
            "<p>Results obtained with it may be published without restriction. "
            "Please cite the paper above.</p>"
            "<p>Provided without warranty of any kind. It is a research "
            "instrument, and the physical model rests on assumptions the "
            "Consistency tab exists to expose. Verify before publishing.</p>"
            "<p>See LICENSE.txt beside the executable for the full terms. The "
            "bundled optical constant workbook is covered separately: each "
            "column's own terms are recorded in the Sources dialog.</p>"
        )
        licence.setWordWrap(True)
        licence_layout.addWidget(licence)

        self.integrity_label = QLabel("")
        self.integrity_label.setWordWrap(True)
        licence_layout.addWidget(self.integrity_label)
        layout.addWidget(licence_box)

        # --- environment ------------------------------------------------------
        env_box = QGroupBox("This build")
        env_layout = QVBoxLayout(env_box)
        self.env_label = QLabel("")
        self.env_label.setWordWrap(True)
        self.env_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse)
        env_layout.addWidget(self.env_label)

        btn_row = QHBoxLayout()
        self.copy_btn = QPushButton("Copy this report")
        self.copy_btn.clicked.connect(self.copy_report)
        self.copy_btn.setToolTip(
            "Copies the block above to the clipboard. Paste it into a message when "
            "asking about a result, so the answer starts from the actual build and "
            "data rather than from memory.")
        self.refresh_btn = QPushButton("Refresh")
        self.refresh_btn.clicked.connect(self.refresh)
        btn_row.addWidget(self.copy_btn)
        btn_row.addWidget(self.refresh_btn)
        btn_row.addStretch(1)
        env_layout.addLayout(btn_row)
        layout.addWidget(env_box)

        layout.addStretch(1)

        harden_focus(self)
        self.refresh()

    # -- environment report --------------------------------------------------

    def report_lines(self) -> list:
        """What is needed to reproduce a result, as plain lines.

        Trimmed for publication (Herman, 2026-11-25): no folder the program runs
        from, no logo file paths, no theme, and no Qt line, which printed
        "Qt: ? (PyQt ?)" under PySide6 and does not touch a number anyway. What
        is left is the build, the data and the numerical libraries.
        """
        lines = [
            f"{APP_NAME} {__version__} ({RELEASE_DATE})",
            provenance.build_line(),
            f"Data integrity: {provenance.integrity_summary()[1]}",
        ]
        lines.append(f"Python {platform.python_version()} on "
                     f"{platform.system()} {platform.release()} ({platform.machine()})")

        for module, label in (("numpy", "NumPy"), ("scipy", "SciPy"),
                              ("matplotlib", "Matplotlib"), ("openpyxl", "openpyxl")):
            lines.append(f"{label}: {self._version_of(module)}")

        ctx = {}
        if self.get_context is not None:
            try:
                ctx = self.get_context() or {}
            except Exception:
                ctx = {}
        if ctx.get("materials_path"):
            lines.append(f"Materials file: {Path(str(ctx['materials_path'])).name}")
        if ctx.get("materials_count") is not None:
            lines.append(f"Materials available: {ctx['materials_count']}")
        if ctx.get("wavelength_range"):
            lo, hi = ctx["wavelength_range"]
            lines.append(f"Materials cover: {lo:.0f} to {hi:.0f} nm")
        return lines

    CITATION = (
        "Taretto, K.; Heffner, H.; Bautista-Quijano, J. R.; Córdoba, M.; "
        "Olguín, E.; Bou, A.; Du, Y.; Rivkin, B.; Vaynzof, Y. Simple Detection of "
        "Imperfect Charge Extraction at Contacts – Application to Perovskite Solar "
        "Cells. Adv. Energy Mater. 2025, 15 (48), e04734. "
        "https://doi.org/10.1002/aenm.202504734"
    )

    def copy_citation(self):
        clipboard = QApplication.clipboard()
        if clipboard is None:
            return
        clipboard.setText(self.CITATION)
        self.copy_cite_btn.setText("Copied")
        from PySide6.QtCore import QTimer
        QTimer.singleShot(1500, lambda: self.copy_cite_btn.setText("Copy the citation"))

    @staticmethod
    def _version_of(module_name: str) -> str:
        try:
            module = __import__(module_name, fromlist=["__version__"])
        except Exception:
            return "not available"
        return str(getattr(module, "__version__", "unknown"))

    def refresh(self):
        lines = self.report_lines()
        self.env_label.setText("<br>".join(
            line.replace("&", "&amp;").replace("<", "&lt;") for line in lines))

        from .theme import status_color

        status, sentence = provenance.integrity_summary()
        colour = status_color({"ok": "ok", "fail": "fail"}.get(status, "skip"))
        self.integrity_label.setText(
            f"<p style='color:{colour}'><b>Data integrity:</b> "
            f"{sentence.replace('&', '&amp;').replace('<', '&lt;')}</p>")

    def copy_report(self):
        clipboard = QApplication.clipboard()
        if clipboard is not None:
            clipboard.setText("\n".join(self.report_lines()))
            self.copy_btn.setText("Copied")
            self.copy_btn.setEnabled(False)
            from PySide6.QtCore import QTimer
            QTimer.singleShot(1500, self._restore_copy_button)

    def _restore_copy_button(self):
        self.copy_btn.setText("Copy this report")
        self.copy_btn.setEnabled(True)

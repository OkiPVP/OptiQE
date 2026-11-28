"""
Where each material's optical constants came from, and how to cite them.

Why this exists
---------------
A stack is built from other people's measurements. Anyone publishing a result
computed with them owes those measurements a citation, and until now the
workbook carried no way to give one: the column names hint at an author, ITOM,
ITOKoe, PEDOTCh, MoO3Stell, but a hint is not a reference.

How the attributions were established
-------------------------------------
By matching numbers, not names. Every material was compared against the
refractiveindex.info catalog over the range the two share, and a citation is
recorded only where the values agree. Attributing a dataset to a paper because
its column name resembles an author's would put an unverifiable reference in
front of the next person to cite it, which is worse than admitting ignorance.

The name hints turned out to be right in every case where a match exists. That
is a reason to trust the person who named them, not a reason to have skipped the
check: the same procedure found that ITOM is the Minenkov ITO-on-glass data to
5e-15, and that AgC is Ciesielski, which no one had written down anywhere.

What the status field means
---------------------------
  exact       identical to the published values, to floating-point round-off.
  3dp / 2dp   the published values rounded to three or two decimal places. Same
              data, fewer digits.
  close       consistent but not provably the same file. Cite with care.
  software    supplied by a simulation package's own material library. The origin
              is known and named, but the library ships no reference, so there is
              nothing to cite. Distinct from unverified, which means the origin
              itself is unknown.
  unverified  no match found. The name may still hint at a source, and that hint
              is recorded in `note`, but nothing here confirms it. Do not cite a
              paper on the strength of an unverified row.

An unverified material is not a broken one. Most of the perovskites and the
organic transport layers in this workbook have no counterpart in any public
catalog, so their provenance can only come from whoever supplied them.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

SHEET_NAME = "Sources"
HEADER = ["Material", "Status", "Reference", "DOI", "Matched against", "Note",
          "Category", "KK check", "Sub-gap", "Native step (nm)"]

# The shelves the material lists are grouped under, in the order they appear in
# a dropdown. That order is a stack read front to back rather than the
# alphabet: a user building a device picks a substrate, then a contact, then a
# transport layer, then an absorber, and finding them in that order is worth
# more than finding them in alphabetical order, which the names already give
# inside each shelf.
COMMERCIAL_TCO_SHELF = "Commercial TCO glass"
QUASI_2D_SHELF = "Quasi-2D perovskites"

CATEGORIES = (
    "Ambient, glass and substrates",
    "Transparent conductors",
    # Coated glass as bought: 49 ITO, FTO and AZO slides from twelve suppliers,
    # all measured in one study (Palm 2022). A shelf of their own because a
    # user looking for one knows the supplier and the sheet resistance on the
    # box, and because 35 more ITOs would bury the literature films above.
    COMMERCIAL_TCO_SHELF,
    "Transport and contact layers",
    "Perovskite absorbers",
    # Layered (2D and quasi-2D) lead-halide perovskites: inorganic slabs n
    # octahedra thick between organic spacer layers. A shelf of their own
    # (5.4.14) because a user after a spacer phase is not browsing the
    # three-dimensional absorbers, and because their names carry the layer
    # number, "[n=2]", which the shelf heading explains.
    QUASI_2D_SHELF,
    "Organic absorbers",
    # Sensitizer dyes. Their own shelf rather than a corner of the organics:
    # a dye is a monolayer that absorbs, not a bulk organic absorber, and a
    # user looking for one is not browsing the blends.
    "Dyes",
    "Inorganic absorbers",
    "Metals",
    "Other",
)

# Numerically proven: the workbook's numbers were compared against the published
# ones and agree. These are the only attributions this software established by
# itself.
VERIFIED = {"exact", "3dp", "2dp"}

# Stated by whoever assembled the workbook. Real evidence, and for most of a
# perovskite stack the only evidence there can be, since no public catalog
# carries formamidinium perovskites, PCBM, BCP or the carbazole SAMs. But it is
# testimony rather than proof, and it is kept in its own category so a reader can
# see which is which.
DECLARED = {"declared"}

# Not a measurement at all: a constant standing in for a layer whose optical
# constants were never obtained. There is nothing to cite, and saying so is the
# point. Meo2PACZ is n = 1.800 and k = 0 at every wavelength.
ASSUMED = {"assumed"}

# Taken from a simulation package's material library. Knowing that is worth
# recording: it is a real answer to "where did this come from", and it rules out
# the guesswork that "unverified" invites. It is not a citation. Commercial
# libraries generally do not say which measurement each entry came from, so
# attributing one to a paper on the strength of a resemblance would put an
# unverifiable reference in front of the next reader, which is the thing this
# module exists to prevent.
SOFTWARE = {"software"}

# Numerically proven against a catalog entry, exactly as "exact" is, but the
# catalog states that its numbers came from the authors by private
# communication rather than from the paper's supplementary information. The
# measurement is published and citable; the tabulation is not, so it may not be
# redistributable. Recorded separately so a public deposit of this workbook can
# be reviewed row by row rather than assumed to be clear.
COMMUNICATED = {"communicated"}

# One of the pair was computed from the other, here, by this application: an n
# obtained by transforming a measured k, or a k obtained from a measured n. The
# numbers are usable and the k half may be somebody's measurement, but the two
# are not independent determinations, so the pair cannot be asked whether they
# agree with each other. A Kramers-Kronig residual on such a column tests the
# transform against itself and passes by construction, which is why the survey
# leaves these out and says so rather than counting a free pass.
DERIVED = {"derived"}

CITABLE = VERIFIED | DECLARED | COMMUNICATED | {"close"}

# The trailing tags a material name can carry: the optical gap in square
# brackets and the source in parentheses. Here rather than in the GUI because
# the shelf headings explain them and the headings are built from this module.
_GAP_TAG = re.compile(r"\[[\d.]+\]")
_SOURCE_TAG = re.compile(r"\([^)]*\)\s*$")
# Any square-bracketed qualifier, not only a gap: 4.67 put the composition of a
# glass in there, "Glass [soda-lime, 10 ppm Fe] (Vogt 2016)", and a name is
# sorted and matched on what it is, not on which variant of it this is.
_ANY_TAG = re.compile(r"\[[^\]]*\]")
# The layer number of a layered perovskite, "[n=2]": inorganic octahedra per
# slab. Nominal, from the formula, unless the note says otherwise.
_LAYER_TAG = re.compile(r"\[n=\d+\]")

# The subscript digits and the handful of subscript letters a formula uses.
# Sorting and matching are done on the plain spelling so that "SiO₂" files
# beside "SiO2" instead of after every Latin letter, since the subscript block
# sits at U+2080 and would otherwise sort last.
_PLAIN = {ord(a): b for a, b in zip("₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎ₐₑₒₓₕₖₗₘₙₚₛₜ",
                                    "0123456789+-=()aeoxhklmnpst")}


def base_name(material: str) -> str:
    """
    A material's name with its tags removed and its subscripts flattened.

    "Glass [soda-lime, 10 ppm Fe] (Vogt 2016)" and "Glass (Centurioni 2005)"
    both reduce to "glass", and "SiO₂ (Ma 2021)" to "sio2". What is left is the
    material itself, which is what a menu should sort on and what a name test
    should look at: everything stripped here says which measurement of the
    material this is, not which material it is.
    """
    stem = _SOURCE_TAG.sub("", material or "")
    stem = _ANY_TAG.sub(" ", stem)
    return " ".join(stem.translate(_PLAIN).split()).casefold()


def _fold(text: str) -> str:
    """Casefolded, subscripts flattened and accents dropped: "König" -> "konig"."""
    import unicodedata

    text = unicodedata.normalize("NFKD", (text or "").translate(_PLAIN))
    return "".join(c for c in text if not unicodedata.combining(c)).casefold()


def author_tag(material: str) -> str:
    """
    The trailing "(Author year)" of a name, folded: "ITO [NanoCS] (Palm 2022)"
    gives "palm 2022". Empty when the name has no such tag.
    """
    m = _SOURCE_TAG.search(material or "")
    return " ".join(_fold(m.group(0).strip("() ")).split()) if m else ""


def match_material(query: str, names) -> list:
    """
    The names a material query means, best first.

    The rule the stack dropdowns have used since 5.4.6, shared here so every
    search box answers a query the same way: the material itself first
    ("ITO" is ITO), then names that begin with the query ("ITO top"), and
    only when no name begins with it, names that contain it ("4AMP" reaching
    the middle of a Dion-Jacobson formula). Until 2026-11-26 the Sources window and
    "Try other materials" matched any substring, so "ITO" also listed
    "MAPbI₃ on glass/ITO (Kumar 2023)" and seventeen Aulika films "[on ITO]".
    """
    needle = base_name(query)
    if not needle:
        return list(names)
    pairs = [(n, base_name(n)) for n in names]
    exact = [n for n, b in pairs if b == needle]
    rows = exact + [n for n, b in pairs if b.startswith(needle) and b != needle]
    if not rows:
        rows = [n for n, b in pairs if needle in b]
    return rows


def match_author(query: str, names) -> list:
    """
    The names whose "(Author year)" tag has a word beginning with the query:
    "Palm" finds Palm 2022, "Li" finds Li, Liu and Lin but not Aulika, and
    "2015" finds every dataset of that year. Accents need not be typed.
    """
    needle = _fold(query).strip()
    if not needle:
        return list(names)
    parts = needle.split()
    out = []
    for n in names:
        words = author_tag(n).split()
        if all(any(w.startswith(p) for w in words) for p in parts):
            out.append(n)
    return out


#: The shelf whose materials are windows, substrates and encapsulants: things a
#: device is built on or sealed under, which come in millimeters rather than
#: nanometers and are therefore solved incoherently when they sit at an end of
#: the stack.
SLAB_CATEGORY = "Ambient, glass and substrates"

# The fallback, for a material the Sources sheet does not cover: anything added
# during the session, or a workbook assembled elsewhere. Matched on the base
# name and anchored at its start, which is the difference between "Glass
# [soda-lime, clear] (Rubin 1985)", a sheet of glass, and "FAPbI₃ on glass
# [1.43] (Khan 2024)", a perovskite film that merely mentions one.
SLAB_PREFIXES = ("glass", "soda-lime", "fused silica", "quartz", "n-bk7", "sio2")

#: The one member of that shelf that is not a slab. Air is what the stack sits
#: in rather than something it is built on, and giving it a thickness would be
#: giving the ambient a far side.
AMBIENT_NAMES = ("air", "vacuum")


def is_slab_material(material: str, sources: dict | None = None) -> bool:
    """
    Whether a front or back layer of this material is a thick window.

    The shelf decides it when the shelf is known. That is a better test than
    the spelling of a name for the reason the whole provenance layer exists:
    somebody has already looked at each material and said what kind of thing it
    is, and reading that back is more reliable than pattern-matching the label
    they wrote. It also picks up the members a name test misses, the silicone
    encapsulant among them, without anyone having to add a prefix for each.

    It is a default rather than a verdict. Some materials on that shelf are
    thin in some devices: magnesium fluoride is a hundred nanometers of
    antireflection coat as often as it is a window. The stack editor offers the
    choice per layer and uses this to decide which way the box starts.
    """
    stem = base_name(material)
    if stem in AMBIENT_NAMES:
        return False
    if sources:
        record = lookup(sources, material)
        if record is not None and record.category:
            return record.category == SLAB_CATEGORY
    return any(stem.startswith(p) for p in SLAB_PREFIXES)


# The bracket on a commercial film: "[Ossila, 20 Ω/sq]", supplier then the sheet
# resistance printed on the box.
_PRODUCT_TAG = re.compile(r"\[[^\],]+,\s*[\d.–-]+\s*Ω/sq\]")


def category_legend(members) -> str:
    """
    What the trailing tags on this shelf's names mean.

    "MAPbI₃ [1.61] (Ghimire 2017)" carries two pieces of metadata and neither is
    labeled. 1.61 could be a thickness, a refractive index or a concentration.
    It is the optical gap, and nothing in the name says so. The shelf heading is
    the one place to say it once for the twenty names underneath.

    Measured from the members actually present, so a shelf whose materials have
    no gaps does not advertise one, and a shelf of bare names gets no legend at
    all.
    """
    parts = []
    if any(_LAYER_TAG.search(m) for m in members):
        # n is the refractive index everywhere else in this application
        parts.append("[n = inorganic layers per slab]")
    if any(_GAP_TAG.search(m) for m in members):
        parts.append("[gap in eV]")
    if any(_PRODUCT_TAG.search(m) for m in members):
        parts.append("[supplier, quoted sheet resistance]")
    if any(_SOURCE_TAG.search(m) for m in members):
        parts.append("(author, year)")
    return " ".join(parts)


@dataclass
class MaterialSource:
    """One material's provenance."""
    material: str
    status: str = "unverified"
    reference: str = ""
    doi: str = ""
    matched_against: str = ""
    note: str = ""
    category: str = ""
    # The Kramers-Kronig verdict, precomputed into the workbook so the Sources
    # table can be read without running a hundred transforms. Provenance and
    # self-consistency are different questions and a row can score well on one
    # and badly on the other: a column can be exactly some paper's published
    # numbers and still have an n that does not follow from its own k.
    kk: str = ""
    # The second axis: how far absorption falls below the material's own
    # edge. A column can pass the Kramers-Kronig check and fail this one,
    # and MAPbI3 (Ball 2015) does exactly that.
    sub_gap: str = ""
    # Median wavelength step of the file the column was imported from, before it was
    # put on the workbook grid. The Kramers-Kronig verdict is only valid when the
    # narrowest feature spans MIN_FEATURE_STEPS of these (tmm.nk_quality). Empty
    # where the source file was not kept; "(traced figure)" marks a digitized
    # column, whose step is that of the trace, not of the figure.
    native_step: str = ""

    @property
    def derived(self) -> bool:
        """One of n and k was computed from the other, so they cannot be tested
        against each other. See DERIVED."""
        return self.status in DERIVED

    @property
    def verified(self) -> bool:
        """Proven by comparing numbers, not by being told."""
        return self.status in VERIFIED

    @property
    def declared(self) -> bool:
        """Attributed by the workbook's author; real evidence, not proof."""
        return self.status in DECLARED

    @property
    def assumed(self) -> bool:
        """A stated constant, not a measurement. Nothing to cite."""
        return self.status in ASSUMED

    @property
    def software(self) -> bool:
        """From a simulation package's material library. Known origin, no citation."""
        return self.status in SOFTWARE

    @property
    def communicated(self) -> bool:
        """Numbers obtained by private communication; cite the paper, check the
        license before redistributing the tabulation."""
        return self.status in COMMUNICATED

    @property
    def citable(self) -> bool:
        """Whether there is something a reader could actually look up."""
        return bool(self.reference) and self.status in CITABLE

    def plain_reference(self) -> str:
        """The reference with the catalog's markdown stripped out."""
        t = self.reference
        t = re.sub(r"\[([^\]]*)\]\((https?://[^)]*)\)", r"\1", t)
        t = t.replace("<br>", " ").replace("*", "")
        t = re.sub(r"<sub>(.*?)</sub>", r"\1", t)
        t = re.sub(r"<[^>]+>", "", t)
        return " ".join(t.split())

    def display_source(self) -> str:
        """
        The reference, or what stands in for it when there is none.

        "Source not verified" is the right thing to say only when the origin
        really is unknown. Once it is known and simply is not a paper, saying so
        is both more accurate and more useful than admitting ignorance, and it
        stops a blank cell in the Sources table from reading as an oversight.

        A software row can now carry a reference, because several of the SETFOS
        library files name where their numbers came from: a handbook, a thesis,
        an instrument maker's database. That name is worth showing, since a user
        looking at "NiO (SETFOS)" cannot tell whether nobody checked or whether
        there is genuinely nothing to find. But it is the library's word and not
        a check against the publication, so it is labeled every time it is
        shown and the row stays uncitable.
        """
        ref = self.plain_reference()
        if ref and self.software:
            return (f"{ref} [named by the {self.matched_against or 'library'} "
                    f"file, not verified here, not citable]")
        if ref:
            return ref
        if self.software:
            return (f"{self.matched_against or 'simulation package library'}, "
                    f"no citation available")
        if self.assumed:
            where = f", from {self.matched_against}" if self.matched_against else ""
            return f"a stated constant{where}, nothing to cite"
        return ""

    def one_line(self) -> str:
        src = self.display_source()
        if not src:
            return f"{self.material}: source not verified"
        out = f"{self.material}: {src}"
        if self.doi and self.doi.lower() not in out.lower():
            out += f" https://doi.org/{self.doi}"
        return out


#: Why the last `load` returned what it did, for an interface that wants to say
#: so. Empty when the sheet was read. Module-level rather than returned,
#: because `load` is called from a dozen places that want the dictionary alone.
LAST_LOAD_NOTE = ""


def load(xlsx_path: str) -> dict:
    """
    Read the Sources sheet, if the workbook has one.

    A workbook without the sheet is not an error: earlier versions of this file
    and any workbook the user assembles themselves will not have it, and the
    application has to keep working. Missing provenance is reported as
    unverified rather than as a failure.
    """
    global LAST_LOAD_NOTE
    LAST_LOAD_NOTE = ""
    try:
        from openpyxl import load_workbook
    except ImportError:                                        # pragma: no cover
        LAST_LOAD_NOTE = "openpyxl is not available in this build"
        return {}
    try:
        wb = load_workbook(xlsx_path, read_only=True, data_only=True)
    except Exception as exc:                                   # noqa: BLE001
        LAST_LOAD_NOTE = f"the workbook could not be opened: {exc}"
        return {}
    if SHEET_NAME not in wb.sheetnames:
        have = ", ".join(wb.sheetnames) or "none"
        wb.close()
        LAST_LOAD_NOTE = (f"the workbook has no {SHEET_NAME} sheet "
                          f"(it has: {have})")
        return {}
    ws = wb[SHEET_NAME]
    out = {}
    rows = ws.iter_rows(values_only=True)
    next(rows, None)                                    # header
    for row in rows:
        if not row or not row[0]:
            continue
        # 8 fields since 4.32, 7 since 4.24; an older workbook comes back with
        # the tail empty, which means uncategorised (the GUI groups those under
        # "Other") and no stored Kramers-Kronig verdict, which the application
        # then computes for itself rather than refusing to list the material.
        vals = [("" if v is None else str(v)).strip() for v in row[:len(HEADER)]]
        vals += [""] * (len(HEADER) - len(vals))
        out[vals[0]] = MaterialSource(*vals)
    wb.close()
    if not out:
        LAST_LOAD_NOTE = f"the {SHEET_NAME} sheet is there but carries no rows"
    return out


def _fit_data_sheet(ws) -> None:
    """
    Widen every column of the data sheet to show its whole header.

    Material names now carry their source, so "Glass [soda-lime, 703 ppm Fe]
    (Vogt 2016)_n" is 43 characters and the default column width truncates it to
    something ambiguous. Done here because this is the one function that already
    reopens the workbook to write, so the widths cannot drift out of step with
    a rename.
    """
    from openpyxl.utils import get_column_letter

    for c in range(1, ws.max_column + 1):
        v = ws.cell(1, c).value
        if v is None:
            continue
        ws.column_dimensions[get_column_letter(c)].width = max(len(str(v)) + 3, 12)
    ws.freeze_panes = "B2"


def write(xlsx_path: str, sources: dict) -> None:
    """Add or replace the Sources sheet, leaving the data sheet's values alone."""
    from openpyxl import load_workbook
    from openpyxl.styles import Alignment, Font

    wb = load_workbook(xlsx_path)
    _fit_data_sheet(wb.worksheets[0])
    if SHEET_NAME in wb.sheetnames:
        del wb[SHEET_NAME]
    ws = wb.create_sheet(SHEET_NAME)
    ws.append(HEADER)
    for c in ws[1]:
        c.font = Font(bold=True)
    for name in sorted(sources, key=str.lower):
        s = sources[name]
        ws.append([s.material, s.status, s.plain_reference(), s.doi,
                   s.matched_against, s.note, s.category, s.kk, s.sub_gap, s.native_step])
    for col, width in zip("ABCDEFGHIJ", (24, 12, 96, 34, 30, 60, 30, 22, 22, 18)):
        ws.column_dimensions[col].width = width
    for row in ws.iter_rows(min_row=2):
        for c in row:
            c.alignment = Alignment(vertical="top", wrap_text=True)
    wb.save(xlsx_path)


def lookup(sources: dict, material: str):
    """
    The source record for a material, following a rename.

    The database resolves legacy names on read, so a script or a saved project
    written against the old spelling keeps computing. It would then be a poor
    joke for the provenance lookup to come back empty for the same name, so the
    alias is honored here too.
    """
    s = sources.get(material)
    if s is not None:
        return s
    from .materials import MaterialDatabase

    new = MaterialDatabase.LEGACY_NAMES.get(material)
    return sources.get(new) if new else None


def citations_for(sources: dict, materials) -> list:
    """
    The distinct citable references for a set of materials, ready for an export
    header or a figure caption.

    Deduplicated by DOI, because a stack often uses two materials from one
    paper and nobody wants the same reference twice.
    """
    seen, out = set(), []
    for m in materials:
        s = lookup(sources, m)
        if s is None or not s.citable:
            continue
        key = s.doi or s.plain_reference()[:80]
        if key in seen:
            continue
        seen.add(key)
        out.append(s)
    return out


#: Where an ungraded material sorts among graded ones: after all of them. A
#: column that could not be graded is not a good column and not a bad one, and
#: putting it last keeps the top of each run of namesakes trustworthy.
_UNGRADED = 99


def stored_severity(source) -> int:
    """
    How bad the workbook already says this material is, without regrading it.

    The Sources sheet keeps both verdicts as the sentence they are shown as,
    "Consistent (1.09%)" or "n/a (k is zero across the window...)", so the grade
    is the leading word or two and an "n/a" row simply has none. Reading them
    back costs nothing, which is the point: grading the whole library from the
    numbers is a second of transforms, and a dropdown should not pay it.
    """
    from .nk_quality import SEVERITY

    if source is None:
        return _UNGRADED
    worst = _UNGRADED
    for text in (source.kk, source.sub_gap):
        for grade, rank in SEVERITY.items():
            if (text or "").startswith(grade):
                worst = rank if worst == _UNGRADED else max(worst, rank)
                break
    return worst


def menu_order(names, quality=None, sources: dict | None = None) -> list:
    """
    One shelf's materials, in the order a person reads them.

    Alphabetical by the material itself, so the eleven ITO datasets sit together
    instead of being scattered by whose name follows ITO, and then best data
    first within each run of namesakes, so the first ITO offered is the one with
    the least to apologize for. An ungraded column sorts after every graded one.

    The grade comes from the workbook when the workbook has one. `quality`, a
    callable returning a verdict with .grade and .graded, is the fallback for a
    material the sheet does not cover, which is any material added during the
    session. Without either, the order is plain alphabetical.
    """
    from .nk_quality import SEVERITY

    def rank(name):
        stored = stored_severity(lookup(sources, name) if sources else None)
        if stored != _UNGRADED or quality is None:
            return stored
        try:
            verdict = quality(name)
        except Exception:
            return _UNGRADED
        if verdict is None or not getattr(verdict, "graded", False):
            return _UNGRADED
        return SEVERITY.get(verdict.grade, _UNGRADED)

    return sorted(names, key=lambda n: (base_name(n), rank(n), n))


def supplier_order(names) -> list:
    """
    The commercial shelf, by material, then supplier, then sheet resistance.

    "ITO [MSE Supplies, 3 Ω/sq] (Palm 2022)" comes before "7–10", "12–15" and
    "30", which plain alphabetical order would put as 12–15, 3, 30, 7–10. The
    grade is not used here: someone choosing a slide has one in their hand.
    """
    def key(name):
        tag = re.search(r"\[([^\]]*)\]", name)
        supplier, _, rs = (tag.group(1) if tag else "").partition(",")
        first = re.search(r"\d+(?:\.\d+)?", rs)
        return (base_name(name), supplier.strip().casefold(),
                float(first.group()) if first else float("inf"), name)

    return sorted(names, key=key)


#: The shelf a material added during this session goes on. Not in CATEGORIES:
#: it is a provenance, not a kind of material, and it is shown first because the
#: reason to add one is to use it now.
SESSION_SHELF = "Added in this session"


def group_by_category(names, sources: dict, quality=None, session=None) -> list:
    """
    Materials arranged under their shelves, ready for a dropdown.

    Returns [(category, [names])] in CATEGORIES order, skipping shelves that
    would be empty and ordering the members with menu_order. A material with no
    category, or one whose category is not a known shelf, lands under "Other"
    rather than disappearing: a dropdown that silently omits a material is worse
    than an untidy one.

    No Qt here, so the grouping can be tested without a display.
    """
    session = set(session or ())
    known = {c: [] for c in CATEGORIES}
    fresh = []
    for name in names:
        if name in session:
            fresh.append(name)
            continue
        s = lookup(sources, name)
        cat = (s.category if s else "") or "Other"
        if cat not in known:
            cat = "Other"
        known[cat].append(name)
    shelves = [(c, supplier_order(known[c]) if c == COMMERCIAL_TCO_SHELF
                else menu_order(known[c], quality, sources))
               for c in CATEGORIES if known[c]]
    if fresh:
        shelves.insert(0, (SESSION_SHELF, menu_order(fresh, quality, sources)))
    return shelves


def summary(sources: dict, materials=None) -> str:
    """One line for a status bar or an export header."""
    if materials is None:
        materials = list(sources)
    total = len(list(materials))
    got = [lookup(sources, m) or MaterialSource("") for m in materials]
    ver = sum(1 for s in got if s.verified)
    dec = sum(1 for s in got if s.declared)
    sw = sum(1 for s in got if s.software)
    parts = [f"{ver} of {total} materials verified against published data"]
    if dec:
        parts.append(f"{dec} attributed by the author")
    if sw:
        parts.append(f"{sw} from a simulation package library, not citable")
    return ", ".join(parts)

"""
Materials n,k database loading, matching the notebook's LoadRefrIndex /
CreateVectors pipeline: a wavelength column plus paired "<Name>_n"/"<Name>_k"
columns per material, linearly interpolated onto an arbitrary wavelength grid.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pathlib

import bisect

import numpy as np
import openpyxl


def resolve_name(material: str, present, aliases: dict) -> str:
    """
    The spelling of `material` that `present` accepts, following renames.

    `present` answers whether a name is one this thing actually holds: a column
    in a workbook, an entry in a combo. Both directions are walked, because a
    saved project can be older than the workbook and a workbook can be older
    than the application, and both are walked as chains, because a material
    renamed twice has one alias per rename rather than one per pair of
    spellings. The hop limit exists only so that a mapping edited into a cycle
    cannot hang the application.

    Returns `material` unchanged when nothing resolves, which leaves the caller
    to report a name it does not have rather than a different material.
    """
    if present(material):
        return material
    for table in (aliases, {new: old for old, new in aliases.items()}):
        seen, name = {material}, material
        for _ in range(len(table)):
            name = table.get(name)
            if name is None or name in seen:
                break
            if present(name):
                return name
            seen.add(name)
    return material


#: Bumped whenever the cached layout changes, so an old cache is ignored rather
#: than misread. It is part of the cache's file name. 2 in 5.4.7, which added
#: the modeled stretches.
_CACHE_VERSION = 2

#: The workbook sheet that lists, per column, the stretches of k a tool wrote
#: rather than a source measured: a zero band bridged, a tail continued to the
#: floor, a trace replaced by a smooth fit (5.4.7). One row per stretch:
#: material, from (nm), to (nm), method, the tool that wrote it. The graders
#: read only the source's own values; the solver uses every value.
MODELLED_SHEET = "Modeled k"
MODELLED_SHEET_OLD = "Modelled k"   # name before 2026-12-05 (snapshots and old books)


def _cache_path(xlsx_path: str, fingerprint: str) -> "pathlib.Path":
    """Where a parsed copy of this exact workbook lives."""
    import pathlib
    import tempfile

    name = pathlib.Path(xlsx_path).stem
    return (pathlib.Path(tempfile.gettempdir()) / "optiqe-nk-cache"
            / f"{name}.{fingerprint}.v{_CACHE_VERSION}.npz")


def _file_fingerprint(xlsx_path: str) -> str:
    """A hash of the workbook's bytes. Only an identical file hits the cache."""
    import hashlib

    h = hashlib.sha256()
    with open(xlsx_path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def _read_sheet(xlsx_path: str):
    """(header, rows) of the workbook's first sheet; see _read_workbook."""
    header, rows, _modelled = _read_workbook(xlsx_path)
    return header, rows


def _read_workbook(xlsx_path: str):
    """
    (header, rows, modeled) of the workbook: its first sheet, and the
    (material, from_nm, to_nm) rows of its MODELLED_SHEET, empty when it has
    none. From a cache when there is one.

    The cache holds exactly what openpyxl returned, so a hit and a miss give the
    same arrays to the last bit; the test suite checks that against a fresh
    parse. Every failure here, a missing directory, a read-only disk, a
    truncated file, falls back to reading the workbook.
    """
    try:
        fingerprint = _file_fingerprint(xlsx_path)
        cache = _cache_path(xlsx_path, fingerprint)
    except OSError:
        fingerprint, cache = "", None

    if cache is not None and cache.exists():
        try:
            with np.load(cache, allow_pickle=False) as z:
                header = [str(h) if h else None for h in z["header"]]
                values = z["values"]
                names = [str(m) for m in z["modelled_names"]]
                spans = np.asarray(z["modelled_spans"], dtype=float).reshape(-1, 2)
            rows = [tuple(row) for row in values]
            modelled = [(m, float(a), float(b)) for m, (a, b) in zip(names, spans)]
            return header, rows, modelled
        except Exception:
            pass                                               # fall through

    # read_only streams the sheet rather than building openpyxl's object model:
    # 1.57 s to 0.71 s on the bundled workbook, with rows compared and identical.
    wb = openpyxl.load_workbook(xlsx_path, data_only=True, read_only=True)
    try:
        ws = wb.worksheets[0]
        raw = list(ws.iter_rows(values_only=True))
        modelled = []
        _ms = MODELLED_SHEET if MODELLED_SHEET in wb.sheetnames else MODELLED_SHEET_OLD
        if _ms in wb.sheetnames:
            for r in wb[_ms].iter_rows(min_row=2, values_only=True):
                if r and r[0] and r[1] is not None and r[2] is not None:
                    modelled.append((str(r[0]).strip(), float(r[1]), float(r[2])))
    finally:
        wb.close()
    header = list(raw[0])
    rows = [r for r in raw[1:] if r[0] is not None]

    if cache is not None:
        try:
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez(cache, header=np.array([h if h is not None else ""
                                             for h in header], dtype=object
                                            ).astype(str),
                     values=_as_float_block(rows),
                     modelled_names=np.array([m for m, _a, _b in modelled], dtype=str),
                     modelled_spans=np.array([[a, b] for _m, a, b in modelled],
                                             dtype=float).reshape(-1, 2))
        except Exception:
            pass                                               # a cache is optional
    return header, rows, modelled


def _as_float_block(rows) -> np.ndarray:
    """
    Every cell of `rows` as one float array, blanks as NaN.

    A workbook cell is None when empty and a float otherwise, and np.array on a
    list of tuples containing None refuses to make a float array, which is why
    this goes through an object array first.
    """
    if not rows:
        return np.zeros((0, 0), dtype=float)
    block = np.array(rows, dtype=object)
    out = np.full(block.shape, np.nan, dtype=float)
    filled = np.not_equal(block, None)
    out[filled] = block[filled].astype(float)
    return out


#: k of a material with a gap past the last wavelength its source reports
#: (2026-10-26); see MaterialDatabase.extends.
K_BEYOND = 1e-8


class MaterialDatabase:
    def __init__(self, xlsx_path: str):
        header, data, modelled = _read_workbook(xlsx_path)
        self.xlsx_path = xlsx_path
        #: material -> whether k may be continued past its data as K_BEYOND
        self._extends_cache: dict = {}
        self._categories = None

        self.wavelength = np.array([r[0] for r in data], dtype=float)

        self.names: list[str] = []
        self._n = {}
        self._k = {}
        # Materials added at runtime (e.g. a Kramers-Kronig result) may live on
        # their own wavelength grid rather than the workbook's shared one.
        self._wl: dict[str, np.ndarray] = {}
        # Kramers-Kronig verdicts, filled on first request. The transform is an
        # O(N^2) kernel, so grading all hundred at load would cost seconds of
        # startup for something most sessions never look at.
        self._kk_cache: dict = {}
        self._floor_cache: dict = {}
        self._hole_cache: dict = {}
        #: names registered with add_material rather than read from the workbook
        self.session_added: set[str] = set()
        self.gaps: dict[str, list[float]] = {}
        # One float block for the whole sheet, then a view per column. Building
        # each column with its own Python loop over 1391 rows cost 42 ms across
        # 376 columns; this is 33 ms for all of them and gives the same arrays,
        # blanks included, which land as NaN either way.
        block = _as_float_block(data)
        col = 1
        while col < len(header):
            n_col = header[col]
            k_col = header[col + 1]
            if not (isinstance(n_col, str) and n_col.endswith("_n")):
                raise ValueError(f"Unexpected column layout at index {col}: {n_col!r}")
            if not (isinstance(k_col, str) and k_col.endswith("_k")):
                raise ValueError(f"Expected _k column after {n_col!r}, got {k_col!r}")
            name = n_col[:-2]
            self.names.append(name)
            n_vals = block[:, col]
            k_vals = block[:, col + 1]
            self._n[name] = n_vals
            self._k[name] = k_vals
            missing = self.wavelength[np.isnan(n_vals) | np.isnan(k_vals)]
            if missing.size > 0:
                self.gaps[name] = missing.tolist()
            col += 2
        #: material -> [(from_nm, to_nm)] of k a tool wrote, not a source
        self.modelled: dict[str, list[tuple[float, float]]] = {}
        for name, lo, hi in modelled:
            self.modelled.setdefault(self.resolve(name), []).append((lo, hi))

    # Materials whose optical constants were traced to a publication were
    # renamed to say so: AgC became "Ag (A. Ciesielski 2017)". The old spellings
    # are kept as aliases because a name is a key, not a label. Saved projects
    # store it, scripts hard-code it, and this project's own test suite refers
    # to the old names in twelve files. Breaking those to gain a nicer label
    # would be a poor trade, and an alias costs one dictionary lookup.
    #
    # Aliases resolve on read only. A workbook still lists its own names, so a
    # file renamed by hand or assembled elsewhere is unaffected.
    # 4.64 removed nineteen columns that could not be attributed to anything,
    # and the aliases that pointed at them went with them: an alias to a name
    # the workbook no longer carries resolves to nothing, which is worse than
    # the original name failing, because the failure then names a material that
    # never existed.
    LEGACY_NAMES = {
        # 2026-12-06: Ndione FAPbI3 n,k figure trace, E04 1.50 eV.
        "FAPbI₃ [1.56] (Ndione 2016)": "FAPbI₃ [1.50] (Ndione 2016)",
        # 2026-11-26: Steger 2022 films retraced, E04 gaps 2.31 and 2.37 eV.
        "(PEA)₂PbI₄ film ordinary [2.65] (Steger 2022)": "(PEA)₂PbI₄ film ordinary [2.31] (Steger 2022)",
        "(PEA)₂PbI₄ film extraordinary [2.56] (Steger 2022)": "(PEA)₂PbI₄ film extraordinary [2.37] (Steger 2022)",
        'Triple-cation perovskite [1.70] (Raja 2022)': 'Triple-cation perovskite [1.69] (Raja 2022)',
        'MAPbI₃₋ₓClₓ [1.56] (Chen 2015)': 'MAPbI₃₋ₓClₓ [1.61] (Chen 2015)',
        'FAPbI₃ [1.52] (Ndione 2016)': 'FAPbI₃ [1.51] (Ndione 2016)',
        'Cs₀.₀₅FA₀.₇₉MA₀.₁₆Pb(I₀.₈₃Br₀.₁₇)₃ [1.60] (Pecoraro 2025)': 'Cs₀.₀₅FA₀.₇₉MA₀.₁₆Pb(I₀.₈₃Br₀.₁₇)₃ [1.65] (Pecoraro 2025)',
        # 4.43 gave the nine Song 2021 two-dimensional perovskites their
        # composition instead of a layer index. A project saved with the
        # old names still opens.
        '2D Ruddlesden-Popper n=1 [2.35] (Song 2021)': 'RP (BA)₂PbI₄ [2.35] (Song 2021)',
        '2D Ruddlesden-Popper n=2 [2.12] (Song 2021)': 'RP (BA)₂MAPb₂I₇ [2.12] (Song 2021)',
        '2D Ruddlesden-Popper n=3 [1.84] (Song 2021)': 'RP (BA)₂MA₂Pb₃I₁₀ [1.84] (Song 2021)',
        '2D Ruddlesden-Popper n=4 [1.86] (Song 2021)': 'RP (BA)₂MA₃Pb₄I₁₃ [1.86] (Song 2021)',
        '2D Ruddlesden-Popper n=5 [1.77] (Song 2021)': 'RP (BA)₂MA₄Pb₅I₁₆ [1.77] (Song 2021)',
        '2D Dion-Jacobson n=1 [2.31] (Song 2021)': 'DJ (4AMP)PbI₄ [2.31] (Song 2021)',
        '2D Dion-Jacobson n=2 [2.11] (Song 2021)': 'DJ (4AMP)MAPb₂I₇ [2.11] (Song 2021)',
        '2D Dion-Jacobson n=3 [1.96] (Song 2021)': 'DJ (4AMP)MA₂Pb₃I₁₀ [1.96] (Song 2021)',
        '2D Dion-Jacobson n=4 [1.84] (Song 2021)': 'DJ (4AMP)MA₃Pb₄I₁₃ [1.84] (Song 2021)',
        'AgC': 'Ag (Ciesielski 2017)',
        'ITOM': 'ITO (Minenkov 2024)',
        'ITOKö': 'ITO (König 2014)',
        'ITOKoe': 'ITO (König 2014)',
        # 4.67 named the glasses "Glass" first and their composition second, so
        # that they sit together in the shelf and so that the incoherent-slab
        # branch, which looks for the word glass, sees them. The 4.11 short
        # names are chained through the 4.43 spelling rather than pointed at
        # the new one, because resolve() follows a chain and one line per
        # rename is easier to audit than one line per pair of renames.
        'GlassSL10ppm': 'Soda-lime 10ppm Fe (Vogt 2016)',
        'GlassSL703ppm': 'Soda-lime 703ppm Fe (Vogt 2016)',
        'Soda-lime 10ppm Fe (Vogt 2016)': 'Glass [soda-lime, 10 ppm Fe] (Vogt 2016)',
        'Soda-lime 703ppm Fe (Vogt 2016)': 'Glass [soda-lime, 703 ppm Fe] (Vogt 2016)',
        'Soda-lime clear (Rubin 1985)': 'Glass [soda-lime, clear] (Rubin 1985)',
        'SiO₂-B (N-BK7, Schott)': 'Glass [borosilicate, N-BK7] (Schott)',
        # 4.68. Fluorine-doped tin oxide is called FTO everywhere including in
        # this library's three other columns of it, and the Manzoor absorber
        # carried the paper's shorthand label where its composition belongs.
        'SnO₂:F (Zhao 2018)': 'FTO (Zhao 2018)',
        'Perovskite Cs25/Br20 [1.72] (Manzoor 2018)':
            'FA₀.₇₅Cs₀.₂₅Pb(I₀.₈₀Br₀.₂₀)₃ [1.72] (Manzoor 2018)',
        'MoO3Stell': 'MoO₃ (Stelling 2017)',
        # 5.4.14 moved the nine to the Quasi-2D perovskites shelf with their
        # layer number in the name, "[n=2]", as the paper states it.
        'RP (BA)₂PbI₄ [2.35] (Song 2021)': 'RP (BA)₂PbI₄ [n=1] [2.35] (Song 2021)',
        'RP (BA)₂MAPb₂I₇ [2.12] (Song 2021)': 'RP (BA)₂MAPb₂I₇ [n=2] [2.12] (Song 2021)',
        'RP (BA)₂MA₂Pb₃I₁₀ [1.84] (Song 2021)': 'RP (BA)₂MA₂Pb₃I₁₀ [n=3] [1.84] (Song 2021)',
        'RP (BA)₂MA₃Pb₄I₁₃ [1.86] (Song 2021)': 'RP (BA)₂MA₃Pb₄I₁₃ [n=4] [1.86] (Song 2021)',
        'RP (BA)₂MA₄Pb₅I₁₆ [1.77] (Song 2021)': 'RP (BA)₂MA₄Pb₅I₁₆ [n=5] [1.77] (Song 2021)',
        'DJ (4AMP)PbI₄ [2.31] (Song 2021)': 'DJ (4AMP)PbI₄ [n=1] [2.31] (Song 2021)',
        'DJ (4AMP)MAPb₂I₇ [2.11] (Song 2021)': 'DJ (4AMP)MAPb₂I₇ [n=2] [2.11] (Song 2021)',
        'DJ (4AMP)MA₂Pb₃I₁₀ [1.96] (Song 2021)': 'DJ (4AMP)MA₂Pb₃I₁₀ [n=3] [1.96] (Song 2021)',
        'DJ (4AMP)MA₃Pb₄I₁₃ [1.84] (Song 2021)': 'DJ (4AMP)MA₃Pb₄I₁₃ [n=4] [1.84] (Song 2021)',
        'ZnOAguilar': 'ZnO (Aguilar 2019)',
        'CdSTreh': 'CdS (Treharne 2011)',
        'blend_Zhu': 'D18:L8-BO [1.42] (Zhu 2022)',
        'PM6Y12Kerr': 'PM6:Y6 ellipsometry [1.36] (Kerremans 2020)',
        'PM6Y12Will': 'PM6:Y12 [1.36] (Williams 2026)',
        'GlassC': 'Glass (Centurioni 2005)',
        'PEDOTCh': 'PEDOT:PSS (Chen 2015)',
        'MAPIK': 'MAPbI₃ [1.61] (Haddad 2020)',
        # Renamed in 4.61 when the author supplied the file it came from,
        # which carries the Raoult 2019 reference and 300 nm more range.
        'FTORao': 'FTO (Raoult 2019)',
        # Named for its journal for a few minutes on 2026-09-15, before
        # the author was known. A project saved in that window resolves.
        'FAPI_K': 'FAPbI₃ [1.56] (Ndione 2016)',
        'CsPbI3 Richards': 'CsPbI₃ [1.74] (Yan 2020)',
        'PCBM': 'PCBM (Gevaerts 2011)',
        'CsPbI3 (W. Yan 2020)': 'CsPbI₃ [1.74] (Yan 2020)',
        'FAPbI3 (P. Ndione 2016)': 'FAPbI₃ [1.56] (Ndione 2016)',
        'MAPbI3 (J. Haddad 2020)': 'MAPbI₃ [1.61] (Haddad 2020)',
        'MAPbI3-xClx (C. Chen 2015)': 'MAPbI₃₋ₓClₓ [1.56] (Chen 2015)',
        'Sb2S0.7Se2.3_San': 'Sb₂S₀.₇Se₂.₃_San [1.53]',
        'Sb2SSe2San': 'Sb₂SSe₂San [1.55]',
        'D18:L8-BO (L. Zhu 2022)': 'D18:L8-BO [1.42] (Zhu 2022)',
        'PM6:D18:L8-BO (L. Zhu 2022)': 'PM6:D18:L8-BO [1.42] (Zhu 2022)',
        'PM6:L8-BO (L. Zhu 2022)': 'PM6:L8-BO [1.42] (Zhu 2022)',
        'PM6:Y12 (C. Williams 2026)': 'PM6:Y12 [1.36] (Williams 2026)',
        'PM6:Y6 ellipsometry (R. Kerremans 2020)': 'PM6:Y6 ellipsometry [1.36] (Kerremans 2020)',
        'PM6:Y6 NKF (R. Kerremans 2020)': 'PM6:Y6 NKF [1.41] (Kerremans 2020)',
        'MAFACsPbSnI3 Sn 10% [1.39 eV] (A. Dasgupta 2026)': 'Cs₀.₁FA₀.₆₁MA₀.₃Sn₀.₁Pb₀.₉I₃ [1.39] (Dasgupta 2026)',
        'MAFACsPbSnI3 Sn 20% [1.36 eV] (A. Dasgupta 2026)': 'Cs₀.₁FA₀.₆₁MA₀.₃Sn₀.₂Pb₀.₈I₃ [1.36] (Dasgupta 2026)',
        'MAFACsPbSnI3 Sn 30% [1.32 eV] (A. Dasgupta 2026)': 'Cs₀.₁FA₀.₆₁MA₀.₃Sn₀.₃Pb₀.₇I₃ [1.32] (Dasgupta 2026)',
        'MAFACsPbSnI3 Sn 40% [1.29 eV] (A. Dasgupta 2026)': 'Cs₀.₁FA₀.₆₁MA₀.₃Sn₀.₄Pb₀.₆I₃ [1.29] (Dasgupta 2026)',
        'MAFACsPbSnI3 Sn 50% [1.27 eV] (A. Dasgupta 2026)': 'Cs₀.₁FA₀.₆₁MA₀.₃Sn₀.₅Pb₀.₅I₃ [1.27] (Dasgupta 2026)',
        'MAFACsPbSnI3 Sn 60% [1.26 eV] (A. Dasgupta 2026)': 'Cs₀.₁FA₀.₆₁MA₀.₃Sn₀.₆Pb₀.₄I₃ [1.26] (Dasgupta 2026)',
        'FACsPbBrI3 Br 000% [1.53 eV] (A. Dasgupta 2026)': 'Cs₀.₁₃FA₀.₈₇PbI₃ [1.53] (Dasgupta 2026)',
        'FACsPbBrI3 Br 100% [2.19 eV] (A. Dasgupta 2026)': 'Cs₀.₁₃FA₀.₈₇PbBr₃ [2.19] (Dasgupta 2026)',
        'FASnI3-MAPbI3 x=0.40 [1.33 eV] (K. Ghimire 2017)': 'MA₀.₆FA₀.₄Sn₀.₄Pb₀.₆I₃ [1.33] (Ghimire 2017)',
        'FASnI3-MAPbI3 x=0.60 [1.28 eV] (K. Ghimire 2017)': 'MA₀.₄FA₀.₆Sn₀.₆Pb₀.₄I₃ [1.28] (Ghimire 2017)',
        'FASnI3-MAPbI3 x=0.65 [1.32 eV] (K. Ghimire 2017)': 'MA₀.₃₅FA₀.₆₅Sn₀.₆₅Pb₀.₃₅I₃ [1.32] (Ghimire 2017)',
        'FASnI3-MAPbI3 x=0.80 [1.40 eV] (K. Ghimire 2017)': 'MA₀.₂FA₀.₈Sn₀.₈Pb₀.₂I₃ [1.40] (Ghimire 2017)',
        'SpiroOMeTAD': 'Spiro-OMeTAD (Filipic 2015)',
        'Cs0.05FA0.79MA0.16Pb(I0.83Br0.17)3 [1.60 eV] (A. Pecoraro 2025)': 'Cs₀.₀₅FA₀.₇₉MA₀.₁₆Pb(I₀.₈₃Br₀.₁₇)₃ [1.60] (Pecoraro 2025)',
        'CsPbI3 [1.74 eV] (W. Yan 2020)': 'CsPbI₃ [1.74] (Yan 2020)',
        'FACsPbBr3 Br 100% [2.19 eV] (A. Dasgupta 2026)': 'Cs₀.₁₃FA₀.₈₇PbBr₃ [2.19] (Dasgupta 2026)',
        'FACsPbBrI3 Br 025% [1.66 eV] (A. Dasgupta 2026)': 'Cs₀.₁₃FA₀.₈₇Pb(I₀.₇₅Br₀.₂₅)₃ [1.66] (Dasgupta 2026)',
        'FACsPbBrI3 Br 050% [1.80 eV] (A. Dasgupta 2026)': 'Cs₀.₁₃FA₀.₈₇Pb(I₀.₅Br₀.₅)₃ [1.80] (Dasgupta 2026)',
        'FACsPbBrI3 Br 075% [1.95 eV] (A. Dasgupta 2026)': 'Cs₀.₁₃FA₀.₈₇Pb(I₀.₂₅Br₀.₇₅)₃ [1.95] (Dasgupta 2026)',
        'FACsPbI3 Br 000% [1.53 eV] (A. Dasgupta 2026)': 'Cs₀.₁₃FA₀.₈₇PbI₃ [1.53] (Dasgupta 2026)',
        'FAPbI3 [1.56 eV] (P. Ndione 2016)': 'FAPbI₃ [1.56] (Ndione 2016)',
        'FASnI3 [1.43 eV] (K. Ghimire 2017)': 'FASnI₃ [1.43] (Ghimire 2017)',
        'MA0.2FA0.8Sn0.8Pb0.2I3 [1.40 eV] (K. Ghimire 2017)': 'MA₀.₂FA₀.₈Sn₀.₈Pb₀.₂I₃ [1.40] (Ghimire 2017)',
        'MA0.35FA0.65Sn0.65Pb0.35I3 [1.32 eV] (K. Ghimire 2017)': 'MA₀.₃₅FA₀.₆₅Sn₀.₆₅Pb₀.₃₅I₃ [1.32] (Ghimire 2017)',
        'MA0.4FA0.6Sn0.6Pb0.4I3 [1.28 eV] (K. Ghimire 2017)': 'MA₀.₄FA₀.₆Sn₀.₆Pb₀.₄I₃ [1.28] (Ghimire 2017)',
        'MA0.6FA0.4Sn0.4Pb0.6I3 [1.33 eV] (K. Ghimire 2017)': 'MA₀.₆FA₀.₄Sn₀.₄Pb₀.₆I₃ [1.33] (Ghimire 2017)',
        'MAFACsPbSnI3 Sn 010% [1.39 eV] (A. Dasgupta 2026)': 'Cs₀.₁FA₀.₆₁MA₀.₃Sn₀.₁Pb₀.₉I₃ [1.39] (Dasgupta 2026)',
        'MAFACsPbSnI3 Sn 020% [1.36 eV] (A. Dasgupta 2026)': 'Cs₀.₁FA₀.₆₁MA₀.₃Sn₀.₂Pb₀.₈I₃ [1.36] (Dasgupta 2026)',
        'MAFACsPbSnI3 Sn 030% [1.32 eV] (A. Dasgupta 2026)': 'Cs₀.₁FA₀.₆₁MA₀.₃Sn₀.₃Pb₀.₇I₃ [1.32] (Dasgupta 2026)',
        'MAFACsPbSnI3 Sn 040% [1.29 eV] (A. Dasgupta 2026)': 'Cs₀.₁FA₀.₆₁MA₀.₃Sn₀.₄Pb₀.₆I₃ [1.29] (Dasgupta 2026)',
        'MAFACsPbSnI3 Sn 050% [1.27 eV] (A. Dasgupta 2026)': 'Cs₀.₁FA₀.₆₁MA₀.₃Sn₀.₅Pb₀.₅I₃ [1.27] (Dasgupta 2026)',
        'MAFACsPbSnI3 Sn 060% [1.26 eV] (A. Dasgupta 2026)': 'Cs₀.₁FA₀.₆₁MA₀.₃Sn₀.₆Pb₀.₄I₃ [1.26] (Dasgupta 2026)',
        'MAPbI3 [1.61 eV] (J. Haddad 2020)': 'MAPbI₃ [1.61] (Haddad 2020)',
        'MAPbI3 [1.61 eV] (K. Ghimire 2017)': 'MAPbI₃ [1.61] (Ghimire 2017)',
        'MAPbI3-xClx [1.56 eV] (C. Chen 2015)': 'MAPbI₃₋ₓClₓ [1.56] (Chen 2015)',
        'MoO3 (C. Stelling 2017)': 'MoO₃ (Stelling 2017)',
        'PC70BM [1.83 eV] (F. Aboura 2015)': 'PC₇₀BM [1.83] (Aboura 2015)',
        'PC71BM [1.85 eV] (Y. Firdaus 2018)': 'PC₇₁BM [1.85] (Firdaus 2018)',
        'PCDTBT:PC70BM [1.80 eV] (SETFOS)': 'PCDTBT:PC₇₀BM [1.80] (Steirer 2011)',
        'PCE10:PC71BM [1.59 eV] (Z. Kan 2018)': 'PCE10:PC₇₁BM [1.59] (Kan 2018)',
        'PDPP5T:PC60BM [1.47 eV] (SETFOS)': 'PDPP5T:PC₆₀BM [1.47] (Gevaerts 2012)',
        'Sb2S0.7Se2.3_San [1.53 eV]': 'Sb₂S₀.₇Se₂.₃_San [1.53]',
        'Sb2SSe2San [1.55 eV]': 'Sb₂SSe₂San [1.55]',
        'FACsPbBrI₃ Br 025% [1.66 eV] (A. Dasgupta 2026)': 'Cs₀.₁₃FA₀.₈₇Pb(I₀.₇₅Br₀.₂₅)₃ [1.66] (Dasgupta 2026)',
        'FACsPbBrI₃ Br 050% [1.80 eV] (A. Dasgupta 2026)': 'Cs₀.₁₃FA₀.₈₇Pb(I₀.₅Br₀.₅)₃ [1.80] (Dasgupta 2026)',
        'FACsPbBrI₃ Br 075% [1.95 eV] (A. Dasgupta 2026)': 'Cs₀.₁₃FA₀.₈₇Pb(I₀.₂₅Br₀.₇₅)₃ [1.95] (Dasgupta 2026)',
        'FACsPbI₃ Br 000% [1.53 eV] (A. Dasgupta 2026)': 'Cs₀.₁₃FA₀.₈₇PbI₃ [1.53] (Dasgupta 2026)',
        'MAFACsPbSnI₃ Sn 010% [1.39 eV] (A. Dasgupta 2026)': 'Cs₀.₁FA₀.₆₁MA₀.₃Sn₀.₁Pb₀.₉I₃ [1.39] (Dasgupta 2026)',
        'MAFACsPbSnI₃ Sn 020% [1.36 eV] (A. Dasgupta 2026)': 'Cs₀.₁FA₀.₆₁MA₀.₃Sn₀.₂Pb₀.₈I₃ [1.36] (Dasgupta 2026)',
        'MAFACsPbSnI₃ Sn 030% [1.32 eV] (A. Dasgupta 2026)': 'Cs₀.₁FA₀.₆₁MA₀.₃Sn₀.₃Pb₀.₇I₃ [1.32] (Dasgupta 2026)',
        'MAFACsPbSnI₃ Sn 040% [1.29 eV] (A. Dasgupta 2026)': 'Cs₀.₁FA₀.₆₁MA₀.₃Sn₀.₄Pb₀.₆I₃ [1.29] (Dasgupta 2026)',
        'MAFACsPbSnI₃ Sn 050% [1.27 eV] (A. Dasgupta 2026)': 'Cs₀.₁FA₀.₆₁MA₀.₃Sn₀.₅Pb₀.₅I₃ [1.27] (Dasgupta 2026)',
        'MAFACsPbSnI₃ Sn 060% [1.26 eV] (A. Dasgupta 2026)': 'Cs₀.₁FA₀.₆₁MA₀.₃Sn₀.₆Pb₀.₄I₃ [1.26] (Dasgupta 2026)',
        'MAPbI₃-xClx [1.56 eV] (C. Chen 2015)': 'MAPbI₃₋ₓClₓ [1.56] (Chen 2015)',
        'ITO (SETFOS, Holman)': 'ITO (Holman 2013)',
        'IZO (SETFOS, Morales-Masis)': 'IZO (Morales-Masis 2015)',
        'PCDTBT:PC₇₀BM [1.80 eV] (SETFOS)': 'PCDTBT:PC₇₀BM [1.80] (Steirer 2011)',
        'PDPP5T:PC₆₀BM [1.47 eV] (SETFOS)': 'PDPP5T:PC₆₀BM [1.47] (Gevaerts 2012)',
        'P3HT (SETFOS)': 'P3HT (Ng 2008)',
        'P3HT:PCBM (SETFOS)': 'P3HT:PCBM [1.97] (Monestier 2007)',
        'P3HT:PCBM [1.97 eV] (SETFOS)': 'P3HT:PCBM [1.97] (Monestier 2007)',
        'Ag (A. Ciesielski 2017)': 'Ag (Ciesielski 2017)',
        'BCP (Z. Liu 2005)': 'BCP (Liu 2005)',
        'CdS (R. Treharne 2011)': 'CdS (Treharne 2011)',
        'CsFA mixed halide CsBr10%-1:2 [1.71 eV] (J. Werner 2018)': 'CsFAPbI₃₋ₓBrₓ [1.71] (Werner 2018)',
        'CsFA mixed halide CsCl17%-0:1 [1.84 eV] (J. Werner 2018)': 'CsFAPbI₃₋ₓBrₓ [1.84] (Werner 2018)',
        'CsFA mixed halide CsI15%-0:1 [1.75 eV] (J. Werner 2018)': 'CsFAPbI₃₋ₓBrₓ [1.75] (Werner 2018)',
        'CsFA mixed halide CsI15%-1:2 [1.68 eV] (J. Werner 2018)': 'CsFAPbI₃₋ₓBrₓ [1.68] (Werner 2018)',
        'CsPbI₃ [1.74 eV] (W. Yan 2020)': 'CsPbI₃ [1.74] (Yan 2020)',
        'Cs₀.₀₅FA₀.₇₉MA₀.₁₆Pb(I₀.₈₃Br₀.₁₇)₃ [1.60 eV] (A. Pecoraro 2025)': 'Cs₀.₀₅FA₀.₇₉MA₀.₁₆Pb(I₀.₈₃Br₀.₁₇)₃ [1.60] (Pecoraro 2025)',
        'CuSCN (B. Ezealigo 2020)': 'CuSCN (Ezealigo 2020)',
        'D18:L8-BO [1.42 eV] (L. Zhu 2022)': 'D18:L8-BO [1.42] (Zhu 2022)',
        'DR3TSBDT [1.71 eV] (T. Kumari 2017)': 'DR3TSBDT [1.71] (Kumari 2017)',
        'FACsPbBrI₃ Br 25% [1.66 eV] (A. Dasgupta 2026)': 'Cs₀.₁₃FA₀.₈₇Pb(I₀.₇₅Br₀.₂₅)₃ [1.66] (Dasgupta 2026)',
        'FACsPbBrI₃ Br 50% [1.80 eV] (A. Dasgupta 2026)': 'Cs₀.₁₃FA₀.₈₇Pb(I₀.₅Br₀.₅)₃ [1.80] (Dasgupta 2026)',
        'FACsPbBrI₃ Br 75% [1.95 eV] (A. Dasgupta 2026)': 'Cs₀.₁₃FA₀.₈₇Pb(I₀.₂₅Br₀.₇₅)₃ [1.95] (Dasgupta 2026)',
        'FACsPbBr₃ Br 100% [2.19 eV] (A. Dasgupta 2026)': 'Cs₀.₁₃FA₀.₈₇PbBr₃ [2.19] (Dasgupta 2026)',
        'FACsPbI₃ Br 0% [1.53 eV] (A. Dasgupta 2026)': 'Cs₀.₁₃FA₀.₈₇PbI₃ [1.53] (Dasgupta 2026)',
        'FAPbI₃ [1.56 eV] (P. Ndione 2016)': 'FAPbI₃ [1.56] (Ndione 2016)',
        'FASnI₃ [1.43 eV] (K. Ghimire 2017)': 'FASnI₃ [1.43] (Ghimire 2017)',
        'Glass (E. Centurioni 2005)': 'Glass (Centurioni 2005)',
        'ITO (A. Minenkov 2024)': 'ITO (Minenkov 2024)',
        'ITO (C. Chen 2015)': 'ITO (Chen 2015)',
        'ITO (T. König 2014)': 'ITO (König 2014)',
        'ITO (Z. Holman 2013)': 'ITO (Holman 2013)',
        # 5.4.17: the SETFOS column was Holman's lowest-density set (n to 0.004, k to 0.003)
        'ITO (Holman 2013)': 'ITO [1.7e19 cm⁻³] (Holman 2013)',
        # 5.5: the two Sb2(S,Se)3 columns named for their first author's surname cut to "San"
        'Sb₂SSe₂San [1.55]': 'Sb₂SSe₂ [1.55] (De Bray Sánchez 2018)',
        'Sb₂S₀.₇Se₂.₃_San [1.53]': 'Sb₂S₀.₇Se₂.₃ [1.53] (De Bray Sánchez 2018)',
        'IZO (M. Morales-Masis 2015)': 'IZO (Morales-Masis 2015)',
        'MAFACsPbSnI₃ Sn 10% [1.39 eV] (A. Dasgupta 2026)': 'Cs₀.₁FA₀.₆₁MA₀.₃Sn₀.₁Pb₀.₉I₃ [1.39] (Dasgupta 2026)',
        'MAFACsPbSnI₃ Sn 20% [1.36 eV] (A. Dasgupta 2026)': 'Cs₀.₁FA₀.₆₁MA₀.₃Sn₀.₂Pb₀.₈I₃ [1.36] (Dasgupta 2026)',
        'MAFACsPbSnI₃ Sn 30% [1.32 eV] (A. Dasgupta 2026)': 'Cs₀.₁FA₀.₆₁MA₀.₃Sn₀.₃Pb₀.₇I₃ [1.32] (Dasgupta 2026)',
        'MAFACsPbSnI₃ Sn 40% [1.29 eV] (A. Dasgupta 2026)': 'Cs₀.₁FA₀.₆₁MA₀.₃Sn₀.₄Pb₀.₆I₃ [1.29] (Dasgupta 2026)',
        'MAFACsPbSnI₃ Sn 50% [1.27 eV] (A. Dasgupta 2026)': 'Cs₀.₁FA₀.₆₁MA₀.₃Sn₀.₅Pb₀.₅I₃ [1.27] (Dasgupta 2026)',
        'MAFACsPbSnI₃ Sn 60% [1.26 eV] (A. Dasgupta 2026)': 'Cs₀.₁FA₀.₆₁MA₀.₃Sn₀.₆Pb₀.₄I₃ [1.26] (Dasgupta 2026)',
        'MAPbI₃ [1.61 eV] (J. Haddad 2020)': 'MAPbI₃ [1.61] (Haddad 2020)',
        'MAPbI₃ [1.61 eV] (K. Ghimire 2017)': 'MAPbI₃ [1.61] (Ghimire 2017)',
        'MAPbI₃₋ₓClₓ [1.56 eV] (C. Chen 2015)': 'MAPbI₃₋ₓClₓ [1.56] (Chen 2015)',
        'MA₀.₂FA₀.₈Sn₀.₈Pb₀.₂I₃ [1.40 eV] (K. Ghimire 2017)': 'MA₀.₂FA₀.₈Sn₀.₈Pb₀.₂I₃ [1.40] (Ghimire 2017)',
        'MA₀.₃₅FA₀.₆₅Sn₀.₆₅Pb₀.₃₅I₃ [1.32 eV] (K. Ghimire 2017)': 'MA₀.₃₅FA₀.₆₅Sn₀.₆₅Pb₀.₃₅I₃ [1.32] (Ghimire 2017)',
        'MA₀.₄FA₀.₆Sn₀.₆Pb₀.₄I₃ [1.28 eV] (K. Ghimire 2017)': 'MA₀.₄FA₀.₆Sn₀.₆Pb₀.₄I₃ [1.28] (Ghimire 2017)',
        'MA₀.₆FA₀.₄Sn₀.₄Pb₀.₆I₃ [1.33 eV] (K. Ghimire 2017)': 'MA₀.₆FA₀.₄Sn₀.₄Pb₀.₆I₃ [1.33] (Ghimire 2017)',
        'MoO₃ (C. Stelling 2017)': 'MoO₃ (Stelling 2017)',
        'NBPhen (A. Salehi 2017)': 'NBPhen (Salehi 2017)',
        'P3HT (A. Ng 2008)': 'P3HT (Ng 2008)',
        'P3HT:PCBM [1.97 eV] (F. Monestier 2007)': 'P3HT:PCBM [1.97] (Monestier 2007)',
        'PBDT(T)[2F]T:ITIC [1.60 eV] (Y. Firdaus 2017)': 'PBDT(T)[2F]T:ITIC [1.60] (Firdaus 2017)',
        'PBDT[2H]T:ITIC [1.62 eV] (Y. Firdaus 2017)': 'PBDT[2H]T:ITIC [1.62] (Firdaus 2017)',
        'PBDTTT [1.61 eV] (J. Kollender 2014)': 'PBDTTT [1.61] (Kollender 2014)',
        'PCBM (C. Chen 2015)': 'PCBM (Chen 2015)',
        'PCBM (V. Gevaerts 2011)': 'PCBM (Gevaerts 2011)',
        'PCDTBT:PC₇₀BM [1.80 eV] (K. Steirer 2011)': 'PCDTBT:PC₇₀BM [1.80] (Steirer 2011)',
        'PCE10:PC₇₁BM [1.59 eV] (Z. Kan 2018)': 'PCE10:PC₇₁BM [1.59] (Kan 2018)',
        'PC₇₀BM [1.83 eV] (F. Aboura 2015)': 'PC₇₀BM [1.83] (Aboura 2015)',
        'PC₇₁BM [1.85 eV] (Y. Firdaus 2018)': 'PC₇₁BM [1.85] (Firdaus 2018)',
        'PDPP5T:PC₆₀BM [1.47 eV] (V. Gevaerts 2012)': 'PDPP5T:PC₆₀BM [1.47] (Gevaerts 2012)',
        'PEDOT:PSS (C. Chen 2015)': 'PEDOT:PSS (Chen 2015)',
        'PM6:D18:L8-BO [1.42 eV] (L. Zhu 2022)': 'PM6:D18:L8-BO [1.42] (Zhu 2022)',
        'PM6:L8-BO [1.42 eV] (L. Zhu 2022)': 'PM6:L8-BO [1.42] (Zhu 2022)',
        'PM6:Y12 [1.36 eV] (C. Williams 2026)': 'PM6:Y12 [1.36] (Williams 2026)',
        'PM6:Y6 ellipsometry [1.36 eV] (R. Kerremans 2020)': 'PM6:Y6 ellipsometry [1.36] (Kerremans 2020)',
        'PM6:Y6 NKF [1.41 eV] (R. Kerremans 2020)': 'PM6:Y6 NKF [1.41] (Kerremans 2020)',
        'Sb₂SSe₂San [1.55 eV]': 'Sb₂SSe₂San [1.55]',
        'Sb₂S₀.₇Se₂.₃_San [1.53 eV]': 'Sb₂S₀.₇Se₂.₃_San [1.53]',
        'Soda-lime 10ppm Fe (M. Vogt 2016)': 'Soda-lime 10ppm Fe (Vogt 2016)',
        'Soda-lime 703ppm Fe (M. Vogt 2016)': 'Soda-lime 703ppm Fe (Vogt 2016)',
        'Spiro-OMeTAD (C. Chen 2015)': 'Spiro-OMeTAD (Chen 2015)',
        'Spiro-OMeTAD (M. Filipic 2015)': 'Spiro-OMeTAD (Filipic 2015)',
        'ZnO (C. Chen 2015)': 'ZnO (Chen 2015)',
        'ZnO (O. Aguilar 2019)': 'ZnO (Aguilar 2019)',
        'CsFA CsBr10%-1:2 [1.71] (Werner 2018)': 'CsFAPbI₃₋ₓBrₓ [1.71] (Werner 2018)',
        'CsFA CsCl17%-0:1 [1.84] (Werner 2018)': 'CsFAPbI₃₋ₓBrₓ [1.84] (Werner 2018)',
        'CsFA CsI15%-0:1 [1.75] (Werner 2018)': 'CsFAPbI₃₋ₓBrₓ [1.75] (Werner 2018)',
        'CsFA CsI15%-1:2 [1.68] (Werner 2018)': 'CsFAPbI₃₋ₓBrₓ [1.68] (Werner 2018)',
        # 4.31: the Dasgupta rows carry the paper's own formula, and the
        # library rows name whatever their file header names.
        'Ag (SETFOS)': 'Ag (Palik 1985)',
        'Al (SETFOS)': 'Al (Woollam)',
        'Au (SETFOS)': 'Au (Palik 1985)',
        'FACsPbBrI₃ Br 25% [1.66] (Dasgupta 2026)': 'Cs₀.₁₃FA₀.₈₇Pb(I₀.₇₅Br₀.₂₅)₃ [1.66] (Dasgupta 2026)',
        'FACsPbBrI₃ Br 50% [1.80] (Dasgupta 2026)': 'Cs₀.₁₃FA₀.₈₇Pb(I₀.₅Br₀.₅)₃ [1.80] (Dasgupta 2026)',
        'FACsPbBrI₃ Br 75% [1.95] (Dasgupta 2026)': 'Cs₀.₁₃FA₀.₈₇Pb(I₀.₂₅Br₀.₇₅)₃ [1.95] (Dasgupta 2026)',
        'FACsPbBr₃ Br 100% [2.19] (Dasgupta 2026)': 'Cs₀.₁₃FA₀.₈₇PbBr₃ [2.19] (Dasgupta 2026)',
        'FACsPbI₃ Br 0% [1.53] (Dasgupta 2026)': 'Cs₀.₁₃FA₀.₈₇PbI₃ [1.53] (Dasgupta 2026)',
        'LiF (SETFOS)': 'LiF (SOPRA)',
        'MAFACsPbSnI₃ Sn 10% [1.39] (Dasgupta 2026)': 'Cs₀.₁FA₀.₆₁MA₀.₃Sn₀.₁Pb₀.₉I₃ [1.39] (Dasgupta 2026)',
        'MAFACsPbSnI₃ Sn 20% [1.36] (Dasgupta 2026)': 'Cs₀.₁FA₀.₆₁MA₀.₃Sn₀.₂Pb₀.₈I₃ [1.36] (Dasgupta 2026)',
        'MAFACsPbSnI₃ Sn 30% [1.32] (Dasgupta 2026)': 'Cs₀.₁FA₀.₆₁MA₀.₃Sn₀.₃Pb₀.₇I₃ [1.32] (Dasgupta 2026)',
        'MAFACsPbSnI₃ Sn 40% [1.29] (Dasgupta 2026)': 'Cs₀.₁FA₀.₆₁MA₀.₃Sn₀.₄Pb₀.₆I₃ [1.29] (Dasgupta 2026)',
        'MAFACsPbSnI₃ Sn 50% [1.27] (Dasgupta 2026)': 'Cs₀.₁FA₀.₆₁MA₀.₃Sn₀.₅Pb₀.₅I₃ [1.27] (Dasgupta 2026)',
        'MAFACsPbSnI₃ Sn 60% [1.26] (Dasgupta 2026)': 'Cs₀.₁FA₀.₆₁MA₀.₃Sn₀.₆Pb₀.₄I₃ [1.26] (Dasgupta 2026)',
        'Si amorphous (SETFOS)': 'Si amorphous (Palik 1985)',
        # 2026-11-20 (amendments of 2026-11-19): columns from simulation
        # package libraries went. Al and LiF point at the Palik handbook
        # columns of the same material; Al2O3 (Lichtenstein), CdTe, C60
        # (Stuebinger) and TiO2 (Woollam VASE) were films with no handbook
        # equivalent and lost their aliases, so a project naming them reports
        # them unresolved. Meo2PACZ and WO3 were renamed to their sources.
        'Al (Woollam)': 'Al (Palik 1985)',
        'LiF (SOPRA)': 'LiF (Palik 1985)',
        'Meo2PACZ': 'Meo2PACZ (Phung 2022)',
        'WO₃ (J.A. Woollam 2018)': 'WO₃ (Nakane 2018)',
        'Si crystalline (SETFOS)': 'Si crystalline (100) (Jellison 1992)',
        # Renamed in 4.58 when the column was cut back to the 234-840 nm the
        # paper actually tabulates. The surface orientation is in the name
        # because it changes the constants and this is the only silicon here
        # that states one. The old spelling stays so saved projects resolve.
        'Si crystalline (Jellison 1992)': 'Si crystalline (100) (Jellison 1992)',
        # 5.4.6. The two Yan 2020 columns were two tracings of one figure, not
        # two films, and the re-trace that replaces both lands its E04 at 1.78.
        'CsPbI₃ [1.74] (Yan 2020)': 'CsPbI₃ [1.78] (Yan 2020)',
        'CsPbI₃ [1.79] (Yan 2020)': 'CsPbI₃ [1.78] (Yan 2020)',
        # 5.4.6. Nanocrystals, said in the name.
        'CsPbI₃ [1.87] (Aftenieva 2023)': 'CsPbI₃ quantum-dots [1.87] (Aftenieva 2023)',
        # 5.4.6. The sub-pixel re-trace moved each E04 across the tag's rounding
        # edge by under 0.002 eV.
        # (2026-11-26: the 5.4.6 alias 'Cs₀.₁FA₀.₉PbI₃ on glass [1.54] (Khan 2024)' removed; that name is the live column again since 2026-11-24)
        'RbCsFAPbI [1.55] (Tejada 2021)': 'RbCsFAPbI [1.54] (Tejada 2022)',
        # 5.4.6. A weakly absorbing film, said in the name.
        'FAPbI₃ [1.73] (Kato 2017)': 'FAPbI₃ weak edge [1.73] (Kato 2017)',
        # 5.4.6. Re-traced; E04 moved from 1.990 to 1.996 eV.
        # (2026-11-26: the 5.4.6 alias 'MAPbBr₂I [1.99] (Ndione 2016)' removed; that name is the live column again since 2026-11-24)
        # 5.4.15. One column per measurement: these figure traces gave way to
        # the same measurements as printed in the tables of Fujiwara and
        # Collins (2018), a table beating a trace. The aliases are not to
        # something else but to the same film's numbers, read from a table.
        'MAPbI₃ [1.65] (Shirayama 2016)': 'MAPbI₃ [Tauc-Lorentz] [1.65] (Shirayama 2016)',
        'PbI₂ (Shirayama 2016)': 'PbI₂ [Tauc-Lorentz] (Shirayama 2016)',
        'Spiro-OMeTAD (Shirayama 2016)': 'Spiro-OMeTAD [Tauc-Lorentz] (Shirayama 2016)',
        'FAPbI₃ weak edge [1.73] (Kato 2017)': 'FAPbI₃ [α phase] [1.72] (Kato 2017)',
        'FAPbI₃ δ-phase [2.60] (Kato 2017)': 'FAPbI₃ [δ phase] [2.59] (Kato 2017)',
        # 2026-11-24. One-digitizer retrace (tools/import_retrace_e_2026_11_24.py): the E04 of each new
        # trace moved the gap tag (Herman: rename, keep the old name as an alias). Two undo 5.4.6 renames.
        "MAPbBr₂I [2.00] (Ndione 2016)": "MAPbBr₂I [1.99] (Ndione 2016)",
        "MAPbBr₃ [2.28] (Ndione 2016)": "MAPbBr₃ [2.27] (Ndione 2016)",
        "FAPbBr₂I [1.94] (Ndione 2016)": "FAPbBr₂I [1.92] (Ndione 2016)",
        "FAPbBr₃ [2.25] (Ndione 2016)": "FAPbBr₃ [2.23] (Ndione 2016)",
        "FA₀.₈₅Cs₀.₁₅Pb(Br₀.₄I₀.₆)₃ [1.78] (Ndione 2016)": "FA₀.₈₅Cs₀.₁₅Pb(Br₀.₄I₀.₆)₃ [1.76] (Ndione 2016)",
        "MAPbI₃₋ₓClₓ [1.61] (Chen 2015)": "MAPbI₃₋ₓClₓ [1.60] (Chen 2015)",
        "PM6:L8-BO [1.42] (Zhu 2022)": "PM6:L8-BO [1.44] (Zhu 2022)",
        "Cs₀.₁FA₀.₉PbI₃ on glass [1.55] (Khan 2024)": "Cs₀.₁FA₀.₉PbI₃ on glass [1.54] (Khan 2024)",
        "Cs₀.₀₅(MA₀.₁₇FA₀.₈₃)₀.₉₅Pb(Br₀.₁₇I₀.₈₃)₃ [1.64] (Tejada 2021)": "Cs₀.₀₅(MA₀.₁₇FA₀.₈₃)₀.₉₅Pb(Br₀.₁₇I₀.₈₃)₃ [1.63] (Tejada 2022)",
        "RbCsMAFAPbBrI [1.61] (Tejada 2021)": "RbCsMAFAPbBrI [1.60] (Tejada 2022)",
        "MAPb₀.₆Sn₀.₄I₃ [1.32] (Wang 2020)": "MAPb₀.₆Sn₀.₄I₃ [1.31] (Wang 2020)",
        "MAPb₀.₂Sn₀.₈I₃ [1.35] (Wang 2020)": "MAPb₀.₂Sn₀.₈I₃ [1.36] (Wang 2020)",
        "CsPbBr₃ [2.30] (Yan 2020)": "CsPbBr₃ [2.31] (Yan 2020)",
        # 2026-11-24, last retrace batch (tools/import_retrace_f_2026_11_24.py)
        "PM6:Y6 ellipsometry [1.36] (Kerremans 2020)": "PM6:Y6 ellipsometry [1.37] (Kerremans 2020)",
        "PM6:Y6 NKF [1.41] (Kerremans 2020)": "PM6:Y6 NKF [1.42] (Kerremans 2020)",
        "Triple-cation perovskite [1.58] (Raja 2022)": "Triple-cation perovskite [1.57] (Raja 2022)",
        "Triple-cation perovskite [1.72] (Raja 2022)": "Triple-cation perovskite [1.71] (Raja 2022)",
        "Triple-cation perovskite [1.76] (Raja 2022)": "Triple-cation perovskite [1.75] (Raja 2022)",
        "Cs₀.₀₅FA₀.₇₉MA₀.₁₆Pb(I₀.₈₃Br₀.₁₇)₃ [1.65] (Pecoraro 2025)": "Cs₀.₀₅FA₀.₇₉MA₀.₁₆Pb(I₀.₈₃Br₀.₁₇)₃ [1.64] (Pecoraro 2025)",
        # 2026-12-07: names take the year of the volume, as the references do.
        "CsPbCl₃ [2.96] (Zhang 2023)": "CsPbCl₃ [2.96] (Zhang 2024)",
        "Cs₀.₀₅(MA₀.₁₇FA₀.₈₃)₀.₉₅Pb(Br₀.₁₇I₀.₈₃)₃ [1.63] (Tejada 2021)": "Cs₀.₀₅(MA₀.₁₇FA₀.₈₃)₀.₉₅Pb(Br₀.₁₇I₀.₈₃)₃ [1.63] (Tejada 2022)",
        "RbCsMAFAPbBrI [1.60] (Tejada 2021)": "RbCsMAFAPbBrI [1.60] (Tejada 2022)",
        "RbCsFAPbI [1.54] (Tejada 2021)": "RbCsFAPbI [1.54] (Tejada 2022)",
        "PTAA (Tejada 2021)": "PTAA (Tejada 2022)",
        "PBDB-TF:ASe-5 [1.41] (Xiao 2023)": "PBDB-TF:ASe-5 [1.41] (Xiao 2024)",
        "PBQx-TF:ASe-5 [1.40] (Xiao 2023)": "PBQx-TF:ASe-5 [1.40] (Xiao 2024)",
        "PBDB-T/ITIC ordinary [1.63] (Li 2023)": "PBDB-T/ITIC ordinary [1.63] (Li 2024)",
        "PBDB-T/IT-2F ordinary [1.56] (Li 2023)": "PBDB-T/IT-2F ordinary [1.56] (Li 2024)",
        "PBDB-T/IT-4F ordinary [1.57] (Li 2023)": "PBDB-T/IT-4F ordinary [1.57] (Li 2024)",
        "PBDB-TF/ITIC ordinary [1.62] (Li 2023)": "PBDB-TF/ITIC ordinary [1.62] (Li 2024)",
        "PBDB-TF/IT-2F ordinary [1.58] (Li 2023)": "PBDB-TF/IT-2F ordinary [1.58] (Li 2024)",
        "PBDB-TF/IT-4F ordinary [1.57] (Li 2023)": "PBDB-TF/IT-4F ordinary [1.57] (Li 2024)",
        "D18:Y6 ordinary (Corna 2025)": "D18:Y6 ordinary (Corna 2026)",
    }

    def resolve(self, material: str) -> str:
        """
        The current name for a material, following a rename in either direction.

        Both directions are needed. Old name against a new workbook is the
        obvious case: a saved project asks for ITOM and the file now calls it
        "ITO (A. Minenkov 2024)". New name against an OLD workbook is the case
        that is easy to forget and that broke a build: the application's own
        defaults were updated to the new spellings, and any workbook predating
        the rename, including one a user dropped in beside the executable, still
        carries only the old ones.

        The workbook always wins over the alias. Resolution happens only when
        the requested name is absent, so loading a file that genuinely contains
        the name asked for never redirects to a different dataset.

        Chains are followed. A material renamed twice, as the soda-lime glasses
        were in 4.11 and again in 4.67, leaves one alias per rename rather than
        one per pair of spellings, which is what keeps the table auditable: each
        line records a rename that actually happened.
        """
        return resolve_name(material, lambda n: n in self._n, self.LEGACY_NAMES)

    def range_nm(self, layers=None) -> tuple[float, float]:
        """The workbook's wavelength range, or, given the layers of a stack, the
        part of it every layer that must not be extended (a metal or a
        transparent conductor, see `extends`) actually has data for."""
        lo, hi = float(self.wavelength.min()), float(self.wavelength.max())
        for name in layers or ():
            if self.extends(name):
                continue
            c_lo, c_hi = self.coverage_nm(name)
            if np.isfinite(c_lo):
                lo, hi = max(lo, c_lo), min(hi, c_hi)
        return lo, hi

    def range_note(self, layers, lam_min: float, lam_max: float) -> str:
        """A sentence naming the layers that cut [lam_min, lam_max], or ""."""
        cut = []
        for name in dict.fromkeys(layers or ()):
            if self.extends(name):
                continue
            c_lo, c_hi = self.coverage_nm(name)
            if np.isfinite(c_lo) and (c_hi < lam_max or c_lo > lam_min):
                cut.append(f"{name} ({c_lo:.0f}-{c_hi:.0f} nm)")
        if not cut:
            return ""
        return ("Range limited to the data of " + ", ".join(cut) + ": metals, "
                "transparent conductors and other free-carrier absorbers are not "
                "extended past their data.")

    # -- k past the data (2026-10-26) ---------------------------------------

    #: Shelves whose k must not be invented past the data: a metal or a
    #: transparent conductor absorbs more, not less, further into the infrared.
    NO_EXTENSION_SHELVES = ("Metals", "Transparent conductors", "Commercial TCO glass")

    def _category(self, material: str) -> str:
        if self._categories is None:
            self._categories = {}
            try:
                from . import sources as _sources
                records = _sources.load(self.xlsx_path)
                for name in self.names:
                    rec = _sources.lookup(records, name)
                    if rec is not None and rec.category:
                        self._categories[name] = rec.category
            except Exception:
                pass
        return self._categories.get(material, "")

    def extends(self, material: str) -> bool:
        """
        Whether k may be continued past this column's last wavelength, at
        K_BEYOND.

        Until 2026-10-26 every column held its last k flat to 2500 nm, so a C60
        whose source stops at 999 nm with k = 0.011 absorbed like that across the
        whole infrared. A material with a gap is now continued at K_BEYOND (1e-8,
        the floor the sub-gap grade counts to), which is what its k does past the
        Urbach tail. A metal or a transparent conductor is not continued at all,
        since its free carriers absorb more further out, and the calculation
        range is cut to its data instead (range_nm). Decided by the Sources
        shelf, and from the data for a column the shelves miss or a material
        added at runtime: k above 0.05 and not falling over the last 15% of the
        range is free-carrier absorption (PEDOT:PSS, doped spiro-OMeTAD).
        """
        material = self.resolve(material)
        if material in self._extends_cache:
            return self._extends_cache[material]
        out = True
        if self._category(material) in self.NO_EXTENSION_SHELVES:
            out = False
        else:
            lo, hi = self.coverage_nm(material)
            if np.isfinite(hi) and hi > lo:
                x = np.linspace(lo + 0.85 * (hi - lo), hi, 20)
                k = np.imag(self._nk_raw(material, x))
                out = not (k.mean() > 0.05 and k[-1] >= k[0])
        self._extends_cache[material] = out
        return out

    def material_range_nm(self, material: str) -> tuple[float, float]:
        """Wavelength coverage of one material, which for a runtime-added
        material can be narrower than the workbook's shared range."""
        material = self.resolve(material)
        wl = self._wl.get(material, self.wavelength)
        return float(wl.min()), float(wl.max())

    def coverage_nm(self, material: str) -> tuple[float, float]:
        """
        The range over which this material actually has numbers.

        Different from material_range_nm, which reports the grid the column is
        written on. A column can sit on the workbook's 325-1000 nm grid and still
        be empty below 370 because its source figure started there. nk() then
        clamps to the edge value rather than failing, which is a silent
        extrapolation, so something has to be able to see where the data really
        stops. Interior gaps do not shrink the range: a missing cell in the middle
        is bridged by interpolation between real neighbors, which is a different
        and much smaller sin than inventing an edge.
        """
        material = self.resolve(material)
        if material not in self._n:
            raise KeyError(f"Unknown material {material!r}. Available: {self.names}")
        wl = self._wl.get(material, self.wavelength)
        good = ~(np.isnan(self._n[material]) | np.isnan(self._k[material]))
        if not good.any():
            return float("nan"), float("nan")
        return float(wl[good].min()), float(wl[good].max())

    def raw_columns(self, material: str):
        """
        (wavelength, n, k) exactly as stored, on this material's own grid.

        Not nk(): that interpolates onto a target grid and clamps outside the
        data, which is right for running a stack and wrong for judging the data,
        where an extrapolated edge would be graded as though it were measured.
        Gaps come back as NaN for the caller to drop.
        """
        material = self.resolve(material)
        if material not in self._n:
            raise KeyError(f"Unknown material {material!r}. Available: {self.names}")
        wl = self._wl.get(material, self.wavelength)
        return np.asarray(wl, dtype=float), self._n[material], self._k[material]

    def kk_quality(self, material: str):
        """
        This material's Kramers-Kronig verdict, computed once and remembered.

        Computed here rather than read from the workbook so that a material
        added at runtime, a Kramers-Kronig result or a bandgap-shifted copy, is
        graded on the same footing as one that shipped. The workbook's own
        column is a precomputed copy of this for the Sources table; this is the
        authority.
        """
        from .nk_quality import kk_consistency

        material = self.resolve(material)
        cached = self._kk_cache.get(material)
        if cached is None:
            cached = kk_consistency(*self.raw_columns(material))
            self._kk_cache[material] = cached
        return cached

    def sub_gap_quality(self, material: str):
        """
        How far this material's absorption falls below its own edge.

        The other half of the picture. Kramers-Kronig says whether n and k agree
        with each other and is close to blind to a baseline added to k, because
        such a baseline barely perturbs the dispersion of n. This catches what
        that misses.
        """
        from .nk_quality import sub_gap_floor

        material = self.resolve(material)
        cached = self._floor_cache.get(material)
        if cached is None:
            lam, _, k = self.raw_columns(material)
            cached = sub_gap_floor(lam, k, modelled=self.modelled.get(material, ()))
            self._floor_cache[material] = cached
        return cached

    def unresolved_k(self, material: str):
        """
        Where this material's k is zero with absorption on both sides of it.

        A third reading of the same column, and the one a plot makes obvious
        before any grade does: on a logarithmic axis the column falls to the
        floor and climbs back out. Neither of the other two catches it. The
        Kramers-Kronig transform is integrating k over the whole window and a
        band of zeros perturbs it little, and the sub-gap floor looks at the
        tail past the edge rather than at the middle of the range.
        """
        from .nk_quality import unresolved_k

        material = self.resolve(material)
        cached = self._hole_cache.get(material)
        if cached is None:
            lam, _, k = self.raw_columns(material)
            cached = unresolved_k(lam, k)
            self._hole_cache[material] = cached
        return cached

    def clear_quality_cache(self) -> None:
        """
        Forget every verdict computed so far.

        The grades are cached because the transform is an O(N^2) kernel, and the
        cache is keyed on the material alone. That is right while the rule is
        fixed and wrong the moment it is not: switching crossover grading on or
        off changes what the same numbers grade to, so the old answers have to
        go rather than be handed back under the new rule.
        """
        self._kk_cache.clear()
        self._floor_cache.clear()
        self._hole_cache.clear()

    def data_quality(self, material: str):
        """
        The verdict to show where there is room for only one.

        The worse of the two checks, so a cell can never report a pass that the
        other check contradicts: MAPbI3 (Ball 2015) is Consistent on
        Kramers-Kronig and Severe on its sub-gap floor, and Consistent is not
        what a reader should be told about it.
        """
        from .nk_quality import worst_of

        return worst_of(self.kk_quality(material), self.sub_gap_quality(material))

    def add_material(self, name: str, wavelength_nm, n, k, overwrite: bool = False) -> None:
        self._extends_cache.pop(name, None)
        self._add_material(name, wavelength_nm, n, k, overwrite)

    def _add_material(self, name: str, wavelength_nm, n, k, overwrite: bool = False) -> None:
        """
        Register a material at runtime, on its own wavelength grid.

        Used to feed a Kramers-Kronig result straight into the stack without a
        round trip through a spreadsheet. The grid does not have to match the
        workbook's: nk() interpolates per material. It does, however, get clamped
        to its edge values outside its own range, exactly as for loaded
        materials, so check material_range_nm() against the computation range
        before trusting a stack that uses it.
        """
        if not name:
            raise ValueError("Material name cannot be empty.")
        # Remembered so the interface can shelve it apart. A material added here
        # has no Sources row, so it used to land under "Other" at the end of a
        # 198-entry dropdown, which is indistinguishable from not being there:
        # the first report of this bug was "the new pair is not available".
        self.session_added.add(name)
        if name in self._n and not overwrite:
            raise ValueError(f"Material {name!r} already exists. Pass overwrite=True to replace it.")
        # a replaced material is different numbers under the same name, so its
        # Kramers-Kronig verdict is no longer about anything that exists
        self._kk_cache.pop(name, None)
        self._floor_cache.pop(name, None)
        self._hole_cache.pop(name, None)

        wl = np.asarray(wavelength_nm, dtype=float)
        n_vals = np.asarray(n, dtype=float)
        k_vals = np.asarray(k, dtype=float)
        if not (wl.shape == n_vals.shape == k_vals.shape):
            raise ValueError("wavelength_nm, n and k must have the same shape.")
        if wl.size < 2:
            raise ValueError("Need at least 2 wavelength points.")

        order = np.argsort(wl)
        wl, n_vals, k_vals = wl[order], n_vals[order], k_vals[order]
        _, unique_idx = np.unique(wl, return_index=True)
        wl, n_vals, k_vals = wl[unique_idx], n_vals[unique_idx], k_vals[unique_idx]

        finite = np.isfinite(wl) & np.isfinite(n_vals) & np.isfinite(k_vals)
        if not finite.all():
            wl, n_vals, k_vals = wl[finite], n_vals[finite], k_vals[finite]
        if wl.size < 2:
            raise ValueError("Fewer than 2 finite points remain after cleaning.")

        if name not in self._n:
            # The workbook is kept in alphabetical order and every material combo
            # in the application lists it in that order, so a material added at
            # runtime is put in its place rather than at the end. Only when the
            # loaded file is not sorted, which a workbook assembled elsewhere may
            # well not be, does it fall back to appending: reordering someone
            # else's file as a side effect of adding one material would be a
            # surprise, and a stack saved against it stores names, not positions.
            keys = [n.lower() for n in self.names]
            if keys == sorted(keys):
                self.names.insert(bisect.bisect_left(keys, name.lower()), name)
            else:
                self.names.append(name)
        self._n[name] = n_vals
        self._k[name] = k_vals
        self._wl[name] = wl
        self.gaps.pop(name, None)

    def remove_material(self, name: str) -> bool:
        """Take a material added at runtime back out. Returns whether it was.

        Only runtime materials, the ones add_material registered on their own
        grid. A workbook material is refused: it came from a file, a saved stack
        can name it, and quietly dropping it would turn that layer into a missing
        material the next time the stack is loaded.
        """
        if name not in self._wl:
            return False
        for store in (self._n, self._k, self._wl, self._kk_cache,
                      self._floor_cache, self._hole_cache, self.gaps):
            store.pop(name, None)
        self.session_added.discard(name)
        if name in self.names:
            self.names.remove(name)
        return True

    def nk(self, material: str, target_wavelengths_nm: np.ndarray) -> np.ndarray:
        """Complex n+ik for `material`, linearly interpolated onto target_wavelengths_nm.

        Matches Interpolation[..., InterpolationOrder->1]. Out-of-range wavelengths
        are clamped to the table's edge value (numpy default); the notebook's
        behavior for out-of-range points was not fully determined from source, so
        callers should keep lambdaMin/lambdaMax within self.range_nm().

        If the source table has isolated missing cells for this material (see
        `self.gaps`), those rows are excluded before interpolating rather than
        silently producing NaN, i.e. interpolation bridges the gap using the
        nearest valid points on either side.
        """
        material = self.resolve(material)
        out = self._nk_raw(material, target_wavelengths_nm)
        lo, hi = self.coverage_nm(material)
        target = np.asarray(target_wavelengths_nm, dtype=float)
        if np.isfinite(hi) and np.any(target > hi) and self.extends(material):
            # past the last reported wavelength k is the sub-gap floor, not the
            # last value held (2026-10-26); n is still held
            out = np.where(target > hi, out.real + 1j * K_BEYOND, out)
        return out

    def _nk_raw(self, material: str, target_wavelengths_nm) -> np.ndarray:
        """Linear interpolation, clamped to the edge values outside the data."""
        if material not in self._n:
            raise KeyError(f"Unknown material {material!r}. Available: {self.names}")
        n_vals = self._n[material]
        k_vals = self._k[material]
        base_wl = self._wl.get(material, self.wavelength)
        if material in self.gaps:
            valid = ~(np.isnan(n_vals) | np.isnan(k_vals))
            wl, n_vals, k_vals = base_wl[valid], n_vals[valid], k_vals[valid]
        else:
            wl = base_wl
        n_interp = np.interp(target_wavelengths_nm, wl, n_vals)
        k_interp = np.interp(target_wavelengths_nm, wl, k_vals)
        return n_interp + 1j * k_interp

    def stack_nk(self, materials: list[str], target_wavelengths_nm: np.ndarray) -> np.ndarray:
        """(nlambda, L) complex array, one column per material in `materials`."""
        return np.stack([self.nk(m, target_wavelengths_nm) for m in materials], axis=1)

    def save_xlsx(self, path: str, wavelength_nm=None) -> None:
        """
        Write the whole database, including runtime-added materials, in the same
        paired "<Name>_n"/"<Name>_k" layout this class reads, so the file can be
        loaded back with "Load materials file...".

        Every material is resampled onto one common grid (the workbook's own by
        default), since the format has a single wavelength column. A material
        that covers less than that grid is written clamped to its edge values,
        matching what nk() would return anyway.
        """
        wl = self.wavelength if wavelength_nm is None else np.asarray(wavelength_nm, dtype=float)

        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "nk"

        header = ["wavelength_nm"]
        for name in self.names:
            header += [f"{name}_n", f"{name}_k"]
        ws.append(header)

        columns = []
        for name in self.names:
            nk = self.nk(name, wl)
            columns.append((np.real(nk), np.imag(nk)))

        for i, lam in enumerate(wl):
            row = [float(lam)]
            for n_col, k_col in columns:
                row += [float(n_col[i]), float(k_col[i])]
            ws.append(row)

        wb.save(path)

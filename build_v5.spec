# PyInstaller spec for OptiQE, v4.
#
# Same as build.spec but writes dist/OptiQE-<version>.exe, so the previously
# built TMM-Optical-Tool.exe stays in place.
#
# v3 adds, over v2:
#   - generic cost-landscape scanning, from the reflectance fit and the fC fit
#   - project files: stack, embedded runtime materials, and every tab setting
#   - optical loss budget (photocurrent waterfall, itemised per layer)
#   - incoherent back slab, A_par-based IQE, R2-searched Tauc and Urbach windows
#   - midpoint integration of the per-layer absorptance (second order, not first)
#   - light and dark themes (3.5)
#   - Consistency tab and the fc(0) error bar (3.6)
#   - grid-aware fc fit windows and startup layout fixes (3.7)
#   - interface notation, subscripts and CSV quoting (3.8)
#   - stable repeat fits and readable export columns (3.9)
#   - role-named export columns, UTF-8 export, header notes (3.10)
#   - export against wavelength or energy, selectable step (3.11)
#   - rich-text tabs, buttons and labels for true subscripts (3.12)
#   - About tab with institution logos and an environment report (3.13)
#   - verified method citation, logos bundled (3.14)
#   - build stamping, data integrity, docstrings stripped (3.15)
#   - --selftest, verified by running the exe (3.16)
#   - tab bar background, integrity scoped to frozen builds (3.17)
#
# v4 is a redesign: IBM palette, consolidated tabs, application toolbar.
#   - fit windows selected on residual standard error, not R² (4.1)
#   - optical-constant uncertainty propagation, with fC'(0) reported (4.1)
#   - IQE against <x>, the generation-profile moment, beside alpha^-1 (4.2)
#   - .dat/.csv import with a column picker, separate R and T files (4.2)
#   - thicknesses fitted to R, to T, or to both (4.2)
#   - IQE tab reworked: two columns, info dots, plot toolbars (4.3)
#   - rich-text result tables, 3-decimal numbers, Qt palette (4.3)
#   - bandgap dialog crash fixed, exception hook, dialog tests (4.4)
#   - plots in two columns with a zoomed strong-absorption pair (4.4)
#   - optics cross-checked vs Byrnes' tmm; front-glass energy fixed (4.5)
#   - specular vs hemispherical reflectance kept apart (4.6)
#   - collection figure in six panels, full range beside zoom (4.7)
#   - n and k fitted to a measured R and T, KK-consistent by construction (4.8)
#   - fC(x) fit constrained by fC(0) and fC'(0) from the IQE tab (4.9)
#   - collection-model fits move to the IQE level, twenty interface
#     amendments from an external review of the whole application (4.45)
#
# Build with:  pyinstaller build_v4.spec
#
# Rebuild as part of shipping, not afterwards. Versions 4.39.1 through 4.42
# were released without one, and the executable on disk stayed three versions
# behind while every source change looked applied.

# Stamp this build before analysing it: build id, UTC time, optional licensee
# (set TMM_LICENSEE) and a SHA-256 of every data file. See tools/stamp_build.py.
import sys as _sys
_sys.path.insert(0, "tools")
import stamp_build as _stamp
_stamp.main()

# The executable's name carries the version, and the version has one home.
# Writing the name here as a literal is how the 5.x line came to ship as
# OptiQE-4.exe for four releases.
_sys.path.insert(0, "src")
from tmm.version import EXECUTABLE as _EXE_NAME
_EXE_STEM = _EXE_NAME[:-4] if _EXE_NAME.lower().endswith(".exe") else _EXE_NAME
print(f"building {_EXE_NAME}")

block_cipher = None

# python-docx (5.4.7, the publication report) builds every document from the
# default.docx and XML parts in its templates folder. pyinstaller-hooks-contrib
# has a hook for it; collecting them here as well means a build environment
# without that hook still ships a report that can be written.
from PyInstaller.utils.hooks import collect_data_files as _collect_data_files
_DOCX_TEMPLATES = _collect_data_files('docx')

a = Analysis(
    ['main.py'],
    pathex=['src'],
    binaries=[],
    datas=[
        ('data/nk_optical_constants.xlsx', 'data'),
        ('data/AM15.xls', 'data'),
        # AM1.5G, AM0 and the photopic V(lambda), added in 4.38 so the
        # incident light can be chosen rather than assumed.
        ('data/spectra.csv', 'data'),
        # the window icon, so the taskbar matches the executable's own
        ('optiqe.png', '.'),
        # The document icon for .oqe project files. Shipped beside the
        # executable so the shell has a file to point at: a registry
        # association needs a path, and pointing it at an icon inside the
        # one-file executable means the shell has to unpack 116 MB to draw a
        # folder listing.
        ('optiqe_project.ico', '.'),
        ('QUICKSTART.md', '.'),
        ('QUICKSTART.es.md', '.'),
        ('QUICKSTART.zh.md', '.'),
        ('DOCUMENTATION.md', '.'),
        ('DOCUMENTATION.es.md', '.'),
        ('DOCUMENTATION.zh.md', '.'),
        ('CHANGELOG.md', '.'),
        ('data/logos', 'data/logos'),
        ('LICENSE.txt', '.'),
        # The interface catalogs. They are JSON, not Python, so nothing
        # collects them by itself and a frozen build would offer English only.
        ('src/gui/locale', 'gui/locale'),
    ] + _DOCX_TEMPLATES,
    hiddenimports=[
        'matplotlib.backends.backend_qtagg',
        'mpl_toolkits.mplot3d',   # 3D surface view on the Thickness Sweep tab
        # The Documentation tab imports these inside functions, so that the tab
        # still opens if a figure fails to build. A deferred import is exactly
        # the kind PyInstaller's static analysis can miss, and the failure would
        # be an empty manual in the frozen build and nowhere else.
        'gui.markdown_render',
        'gui.doc_figures',
        # the publication report is opened from the toolbar on demand (5.4.7)
        'gui.publication_dialog',
        'tmm.publication',
        'docx',
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        # Every Qt binding except the one actually used. This list named PySide6
        # until 4.52, when PySide6 became the binding: leaving it here would have
        # excluded the toolkit the application is built on. The others stay,
        # because matplotlib probes for all of them and a stray PyQt6 in the
        # build environment otherwise gets collected and doubles the Qt payload.
        'numba', 'llvmlite', 'tkinter', 'PyQt5', 'PyQt6', 'PySide2',
        'scipy.optimize.tests', 'scipy.stats.tests', 'numpy.tests',
        'matplotlib.tests', 'pytest',
    ],
    noarchive=False,
    # optimize=2 is NOT usable here. It strips docstrings from every collected
    # module, including the dependencies, and NumPy calls np.add_docstring() at
    # import time with docstrings that then arrive as None:
    #     argument docstring of add_docstring should be a str
    # The executable fails before the first window appears. Stripping docstrings
    # would have to be done to this project's own modules only, before the build,
    # not through PyInstaller's global switch.
)

# Binaries nothing in the application loads (Herman 2026-11-26, "drop what is unused"): the
# software OpenGL fallback (matplotlib's QtAgg canvas draws in software and no QOpenGL widget is
# used), Qt Quick/QML/PDF (no import in src), and Pillow's AVIF codec. The one-file exe unpacks
# everything on every start, so each MB here is start time. libcrypto stays: hashlib loads it.
_UNUSED = ('opengl32sw', 'qt6quick', 'qt6qml', 'qt6pdf', '_avif')
_before = len(a.binaries)
a.binaries = [b for b in a.binaries
              if not any(u in b[0].replace(chr(92), '/').split('/')[-1].lower() for u in _UNUSED)]
print(f"dropped {_before - len(a.binaries)} unused binaries")

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.zipfiles,
    a.datas,
    [],
    name=_EXE_STEM,
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    # Drawn by tools/make_icon.py: the cell under a neon quantum efficiency
    # curve, at six sizes so Windows has one for the taskbar and one for the
    # file listing. Without this the executable showed the default icon.
    icon='optiqe.ico',
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

# Refresh the loose copies of the documents that sit beside the executable.
#
# help_tab._find_markdown deliberately prefers an external copy over the bundled
# one, so a documentation correction can be shipped without a rebuild. The cost of
# that is a copy which goes stale silently: the 4.1 build carried the correct
# CHANGELOG.md and DOCUMENTATION.md inside it, and the 4.0 copies left in dist/
# from the previous build overrode both, so the application showed the old text
# while the repository showed the new. Nothing failed and nothing warned.
#
# Rewriting them here means the external copy can only ever be the same age as
# the executable or newer, which is the only direction that makes sense. The
# selftest checks the same thing from the other side.
#
# CITATION.cff joined this loop in 4.53. It is not bundled, so the integrity
# check never looked at it, and it went stale without a sound: the copy in
# dist/ still said version 4.0 while the executable beside it was 4.53.
# Anyone citing the software from the folder they were given would have cited
# the wrong version.
import shutil as _shutil
from pathlib import Path as _Path

_dist = _Path(DISTPATH)
_dist.mkdir(parents=True, exist_ok=True)
for _doc in ("QUICKSTART.md", "QUICKSTART.es.md", "QUICKSTART.zh.md",
             "DOCUMENTATION.md", "DOCUMENTATION.es.md", "DOCUMENTATION.zh.md",
             "CHANGELOG.md", "CITATION.cff"):
    _src = _Path(SPECPATH) / _doc
    if _src.exists():
        _shutil.copy2(_src, _dist / _doc)
        print(f"refreshed external copy: {_dist / _doc}")

# The workbook beside the executable overrides the bundled one, for the same
# reason and with the same hazard: dist/nk_data.xlsx was a 205-material copy
# while the build carried 186, and the selftest reported the old count without
# anything looking wrong. It is refreshed here so the loose copy can only ever
# be the same age as the executable.
_book = _Path(SPECPATH) / "data" / "nk_optical_constants.xlsx"
if _book.exists():
    _shutil.copy2(_book, _dist / "nk_data.xlsx")
    print(f"refreshed external copy: {_dist / 'nk_data.xlsx'}")

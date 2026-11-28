# PyInstaller spec for the macOS and Linux builds of OptiQE.
#
# The Windows release is built from build_v5.spec and is not touched by this file.
# PyInstaller cannot cross-compile: this spec runs on a Mac or a Linux machine (in
# practice the GitHub Actions workflow .github/workflows/build-unix.yml), never on
# the Windows build machine.
#
# Differences from build_v5.spec, and why:
#   - onedir, not onefile. A one-file windowed app on macOS unpacks itself on every
#     start and PyInstaller discourages it; a folder starts faster on Linux too.
#   - macOS: the folder is wrapped in OptiQE-<version>.app (BUNDLE).
#   - no filter of "unused" Qt binaries. That list was tuned on the Windows DLL
#     names only; on Linux a dropped libQt6* that a plugin links would fail at
#     start. Size matters less in a folder build.
#   - no loose copies of the manuals beside the executable: the bundled copies are
#     used, which is what the selftest expects when no external copy exists.
#
# Build with:  pyinstaller --noconfirm build_unix.spec
# Gate:        <executable> --selftest   (exit code 0 and "SELFTEST PASSED")
import sys as _sys

_sys.path.insert(0, "tools")
import stamp_build as _stamp
_stamp.main()

_sys.path.insert(0, "src")
from tmm.version import EXECUTABLE as _EXE_NAME, __version__ as _VERSION
_NAME = _EXE_NAME[:-4] if _EXE_NAME.lower().endswith(".exe") else _EXE_NAME
_MAC = _sys.platform == "darwin"
print(f"building {_NAME} for {_sys.platform}")

from PyInstaller.utils.hooks import collect_data_files as _collect_data_files
_DOCX_TEMPLATES = _collect_data_files('docx')

a = Analysis(
    ['main.py'],
    pathex=['src'],
    binaries=[],
    datas=[
        ('data/nk_optical_constants.xlsx', 'data'),
        ('data/AM15.xls', 'data'),
        ('data/spectra.csv', 'data'),
        ('optiqe.png', '.'),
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
        ('src/gui/locale', 'gui/locale'),
    ] + _DOCX_TEMPLATES,
    hiddenimports=[
        'matplotlib.backends.backend_qtagg',
        'mpl_toolkits.mplot3d',
        'gui.markdown_render',
        'gui.doc_figures',
        'gui.publication_dialog',
        'tmm.publication',
        'docx',
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        'numba', 'llvmlite', 'tkinter', 'PyQt5', 'PyQt6', 'PySide2',
        'scipy.optimize.tests', 'scipy.stats.tests', 'numpy.tests',
        'matplotlib.tests', 'pytest',
    ],
    noarchive=False,
    # optimize=2 breaks NumPy at import (see build_v5.spec)
)

pyz = PYZ(a.pure, a.zipped_data)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name=_NAME,
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    # macOS converts the .ico with Pillow; Linux ignores the executable icon and
    # the window icon comes from optiqe.png at run time.
    icon='optiqe.ico',
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name=_NAME,
)

if _MAC:
    app = BUNDLE(
        coll,
        name=f"{_NAME}.app",
        icon='optiqe.ico',
        bundle_identifier=None,
        version=_VERSION,
        info_plist={
            'NSHighResolutionCapable': True,
            'CFBundleShortVersionString': _VERSION,
        },
    )

"""
One place for the application's identity and version.

Bump this together with the top entry of CHANGELOG.md. It names the window, the
About tab and the environment report, so a screenshot or a bug report says which
build produced it without anyone having to check a file date.
"""

APP_NAME = "OptiQE"
APP_TAGLINE = "Optical and charge-collection analysis of thin-film solar cells"
__version__ = "0.9"
RELEASE_DATE = "2026-11-28"

# The executable carries its own version in its name, and the name is derived
# from it here rather than written twice.
#
# It used to be a literal, and it drifted: the 5.x line shipped as OptiQE-4.exe
# through 5.0.3, and after it was corrected to OptiQE-5.exe the name still only
# named the major version while the application was on 5.2.5. A file called
# OptiQE-5.exe says nothing about which 5 it is, which matters because the
# whole point of the Drive folder is that somebody else is running the file.
#
# Deriving it means the two cannot disagree. It also means the file name
# changes on every release, so nothing may hardcode it: the documentation says
# OptiQE-<version>.exe, the spec asks for it here, and the publisher reads it
# from here and reports any older one it finds beside it.
EXECUTABLE = f"OptiQE-{__version__}.exe"

# Where Qt keeps the user's preferences: theme, text size, language, and the
# grading rule. The pair is the one the 3.x line registered and it is kept
# rather than renamed, because renaming it would silently reset every
# preference on every machine that has ever run this tool.
SETTINGS_ORG = "tmm-tool"
_SETTINGS_APP_USER = "TMM Optical Modeling Tool"


def _settings_app() -> str:
    """The user's own store, unless this process is a test.

    The validation scripts drive the real main window through theme and
    text-size changes, and the window saves every change, as it should. Run
    against the user's own store, one pass of the suite turned a dark theme
    light and a normal text size large, and the next launch of the program
    opened with preferences nobody had chosen.

    A test gets a store of its own, beside the user's and never the same one.
    It is recognized by the offscreen platform, which every GUI test selects
    and the program itself never does, or by OPTIQE_SETTINGS_SCOPE for any
    script that wants a scope of its own explicitly. Either has to be set before
    this module is imported, which the tests do on their first line.
    """
    import os
    scope = os.environ.get("OPTIQE_SETTINGS_SCOPE", "").strip()
    if not scope and os.environ.get("QT_QPA_PLATFORM", "").strip().lower() == "offscreen":
        scope = "test"
    return f"{_SETTINGS_APP_USER} ({scope})" if scope else _SETTINGS_APP_USER


SETTINGS_APP = _settings_app()

# The publisher deletes the superseded executable from dist/ and from the shared
# folder when it publishes a new one, so there is only ever one build to run.
# The 1.x, 2.x and 3.x lines were released as TMM-Optical-Tool*.exe under the
# previous name and are not touched by that sweep, which matches OptiQE-*.exe.
PREVIOUS_NAMES = ("TMM Optical Modeling Tool",)

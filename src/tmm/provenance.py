"""
Build identity and integrity of the data the application ships.

Read this before relying on any of it.

**This is not copy protection and cannot be made into copy protection.** Every
check here runs on the user's machine, from code and constants that also live on
the user's machine. Anyone willing to edit the binary can change the expected
hashes, the build id and the licensee name, in about the same time it takes to
find them. That is not a weakness of this particular implementation; it is what
"the verifier and the secret are both in the attacker's hands" means, and it
applies to every license check that ships inside a program.

What it does achieve, which is worth having:

  Attribution    a build carries an id and, when one was supplied at build time,
                 the name of the person it was made for. Both appear in the About
                 tab and in the header of every exported file, so a result or a
                 copy can be traced back to the build that produced it.

  Tamper evidence
                 the data files are hashed at build time and checked here. A
                 swapped optical-constants workbook is then a visible fact rather
                 than a silent change in every number the tool reports. That is a
                 scientific safeguard as much as a licensing one: it is the same
                 class of problem as the corrupt GlassC column that went unnoticed
                 for months.

  Reproducibility
                 "which build, with which data" stops being something anyone has
                 to remember.

Running from source, nothing is stamped and every function here says so rather
than pretending to verify something.
"""

from __future__ import annotations

import hashlib
import sys
from dataclasses import dataclass
from pathlib import Path

try:                                  # written by tools/stamp_build.py
    from .build_info import BUILD_ID, BUILD_UTC, DATA_HASHES, LICENSEE, STAMPED
except Exception:                     # running from a source tree, never stamped
    BUILD_ID = "unstamped"
    BUILD_UTC = ""
    LICENSEE = "Development build"
    DATA_HASHES: dict = {}
    STAMPED = False

COPYRIGHT_YEAR = "2026"
COPYRIGHT_HOLDERS = "Herman Heffner and Kurt Taretto"
COPYRIGHT = f"© {COPYRIGHT_YEAR} {COPYRIGHT_HOLDERS}. All rights reserved."


@dataclass
class FileCheck:
    relative: str
    status: str          # "ok" | "modified" | "missing" | "unknown"
    expected: str = ""
    actual: str = ""


def _base_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys._MEIPASS)
    return Path(__file__).resolve().parent.parent.parent


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def check_data_files() -> list:
    """Compare every bundled data file against the hash recorded at build time."""
    base = _base_dir()
    results = []
    for relative, expected in sorted(DATA_HASHES.items()):
        path = base / relative
        if not path.exists():
            results.append(FileCheck(relative, "missing", expected))
            continue
        try:
            actual = sha256(path)
        except Exception:
            results.append(FileCheck(relative, "unknown", expected))
            continue
        results.append(FileCheck(relative, "ok" if actual == expected else "modified",
                                 expected, actual))
    return results


def integrity_summary() -> tuple:
    """
    (status, sentence) for the About tab and the consistency panel.

    Only meaningful for a frozen executable. `build_info.py` is generated into the
    source tree by the build, so a source checkout also carries a stamp, but there
    the data files are working files: editing the changelog or correcting the
    optical constants immediately makes them disagree with the last build. Checking
    them there reports a fault that is really just ordinary development, which is
    both useless and, worse, teaches the reader to ignore the check. The question
    "does this executable still carry the data it was built with" only has meaning
    once there is an executable.
    """
    if not getattr(sys, "frozen", False):
        return ("skip", "Running from source, where the data files are working "
                        "copies. Integrity verification applies to built executables.")
    if not STAMPED:
        return ("skip", "This executable carries no build stamp, so there is "
                        "nothing to verify against.")
    results = check_data_files()
    if not results:
        return ("skip", "This build recorded no data hashes.")
    bad = [r for r in results if r.status != "ok"]
    if not bad:
        return ("ok", f"All {len(results)} bundled data files match the hashes "
                      f"recorded when build {BUILD_ID} was made.")
    names = ", ".join(f"{r.relative} ({r.status})" for r in bad)
    return ("fail", f"{len(bad)} of {len(results)} bundled data files do not match "
                    f"this build: {names}. Every number computed from them is "
                    f"suspect until this is explained.")


def build_line() -> str:
    """One line naming the build, for an exported file header."""
    if not STAMPED:
        return "Build: development, run from source (unstamped)"
    who = f", licensed to {LICENSEE}" if LICENSEE != "Unregistered copy" else ""
    return f"Build: {BUILD_ID} ({BUILD_UTC}){who}"

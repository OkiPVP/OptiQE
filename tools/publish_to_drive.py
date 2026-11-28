"""
Copy the release artifacts into the shared Google Drive folder.

The four things that have to reach Kurt after a release are the executable, the
optical constant workbook and the SoftwareX manuscript. Three of them are small; the
executable is about 100 MB, which is what ruled out every route that pushes the
bytes through an automation tool or a browser upload field.

Google Drive for Desktop mounts the account as an ordinary filesystem, so the
upload becomes a file copy. Nothing here holds a credential, talks to an API or
drives a browser, and the size of the file stops mattering. Drive keeps the
previous contents as a version when a file is overwritten in place, which is
what "overwrite" was asked to mean: same file, same link, previous copy still
recoverable from Manage versions.

    python tools/publish_to_drive.py                 # copy what has changed
    python tools/publish_to_drive.py --all           # copy everything
    python tools/publish_to_drive.py --dry-run       # say what would happen
    python tools/publish_to_drive.py --with-papers   # also copy the manuscripts
    python tools/publish_to_drive.py --target "G:/My Drive/paper fc/OptiQE"

The manuscript is copied only with --with-papers (Herman, 2026-11-15:
papers go to Drive only when he says "update the papers"). Without the flag
each one is held, with one line saying whether it differs from the Drive copy.

With no --target the mounted drives are searched for a folder that already holds
the artifacts, and the answer is remembered in tools/.drive_target so the search
happens once. A file is copied only when its size or its hash differs from the
copy already there, so re-running after a partial failure resumes rather than
re-sending 100 MB for nothing.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import string
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "tools" / ".drive_target"

sys.path.insert(0, str(ROOT / "src"))
from tmm.version import EXECUTABLE     # noqa: E402  the one home of the name

#: (source, name it must have in Drive). The workbook goes as nk_data.xlsx
#: because that is the name the application looks for beside the executable, and
#: the name the folder already uses.
ARTIFACTS = [
    (ROOT / "dist" / EXECUTABLE, EXECUTABLE),
    (ROOT / "dist" / "nk_data.xlsx", "nk_data.xlsx"),
    # moved to writing/papers/optiqe_softwarex on 2026-11-25 (Herman)
    (ROOT.parent / "writing" / "papers" / "optiqe_softwarex" / "SoftwareX_manuscript.docx",
     "SoftwareX_manuscript.docx"),
    # Solar RRL dropped 2026-11-26 (Herman): it became the Scientific Data descriptor
]

#: Names in ARTIFACTS that are manuscripts: copied only with --with-papers.
PAPERS = {"SoftwareX_manuscript.docx"}


def selected_artifacts(with_papers: bool) -> tuple[list, list]:
    """(artifacts to publish, manuscripts held back) for this run."""
    if with_papers:
        return list(ARTIFACTS), []
    keep = [(s, n) for s, n in ARTIFACTS if n not in PAPERS]
    held = [(s, n) for s, n in ARTIFACTS if n in PAPERS]
    return keep, held


def paper_status(src: Path, dst: Path) -> str:
    """One line on a held manuscript: does it differ from the Drive copy?"""
    if not src.is_file():
        return "no local file"
    if not dst.exists():
        return "not in Drive yet (differs)"
    if sha256(src) != sha256(dst):
        return "hash DIFFERS from the Drive copy"
    return "hash equal to the Drive copy"

#: A folder is the right one if it already contains at least this many of the
#: names above. Two is enough to be sure and tolerant of a folder mid-setup.
MIN_MATCHES = 2


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def mounted_drives() -> list[Path]:
    """Drive letters that exist, most likely candidates first."""
    letters = [f"{c}:\\" for c in string.ascii_uppercase]
    found = [Path(d) for d in letters if os.path.isdir(d)]
    # G is the Drive for Desktop default, and the system drive is never it
    return sorted(found, key=lambda p: (p.drive.upper() != "G:",
                                        p.drive.upper() == "C:"))


def find_target(verbose: bool = True) -> Path | None:
    """A folder on a mounted drive that already holds these artifacts."""
    wanted = {name for _, name in ARTIFACTS}
    for drive in mounted_drives():
        if drive.drive.upper() == "C:":
            continue                      # the local disk is not the Drive mount
        if verbose:
            print(f"  searching {drive}", flush=True)
        try:
            for dirpath, dirnames, filenames in os.walk(drive, topdown=True):
                # Drive mounts are wide and shallow; do not descend forever
                depth = Path(dirpath).relative_to(drive).parts
                if len(depth) > 6:
                    dirnames[:] = []
                    continue
                dirnames[:] = [d for d in dirnames if not d.startswith(".")]
                if len(wanted & set(filenames)) >= MIN_MATCHES:
                    return Path(dirpath)
        except (PermissionError, OSError):
            continue
    return None


def resolve_target(explicit: str | None, verbose: bool = True) -> Path:
    if explicit:
        p = Path(explicit)
        if not p.is_dir():
            raise SystemExit(f"--target {p} is not a directory")
        CONFIG.write_text(str(p), encoding="utf-8")
        return p
    if CONFIG.exists():
        p = Path(CONFIG.read_text(encoding="utf-8").strip())
        if p.is_dir():
            return p
        print(f"  remembered target {p} is not there any more, searching again")
    if verbose:
        print("looking for the Drive folder")
    found = find_target(verbose)
    if found is None:
        raise SystemExit(
            "could not find the shared folder on any mounted drive.\n"
            "\n"
            "Google Drive for Desktop mounts My Drive, but a folder that was\n"
            "shared with you is not in My Drive until you put it there. In the\n"
            "Drive web interface, open the OptiQE folder, and from the folder\n"
            "name menu choose Organise then Add shortcut, and put the shortcut\n"
            "in My Drive. It then appears under the mounted drive and this\n"
            "script will find it.\n"
            "\n"
            "Or pass the path directly with --target.")
    CONFIG.write_text(str(found), encoding="utf-8")
    print(f"  found {found}")
    return found


def needs_copy(src: Path, dst: Path) -> tuple[bool, str]:
    if not dst.exists():
        return True, "not there yet"
    if src.stat().st_size != dst.stat().st_size:
        return True, (f"size differs, {src.stat().st_size/1e6:.1f} MB here "
                      f"against {dst.stat().st_size/1e6:.1f} MB there")
    if sha256(src) != sha256(dst):
        return True, "same size, different contents"
    return False, "already identical"


def sweep_old(folder: Path, label: str, dry_run: bool, keep: bool) -> int:
    """
    Delete every OptiQE executable in `folder` that is not the current build.

    The name carries its version, so a release no longer overwrites the previous
    one: it lands beside it. This used to report the leftovers and leave them,
    on the reasoning that the shared folder holds somebody else's copy. Asked
    for the opposite, as a standing rule: a new version erases the one before
    it, in dist and in Drive both, so there is never a question of which file to
    run. Drive moves a deleted file to its own trash rather than destroying it,
    and the previous contents of an overwritten file stay under Manage versions,
    so a build stays recoverable for as long as Drive keeps it.

    --keep-old suspends this for one run.
    """
    stale = sorted(f for f in folder.glob("OptiQE-*.exe") if f.name != EXECUTABLE)
    if not stale:
        return 0
    verb = "would delete" if (dry_run or keep) else "deleted"
    print('\n' + f"{len(stale)} superseded executable(s) in {label}:")
    for f in stale:
        size = f.stat().st_size / 1e6
        when = time.strftime("%Y-%m-%d", time.localtime(f.stat().st_mtime))
        if not (dry_run or keep):
            f.unlink()
        print(f"   {verb}  {f.name}  ({size:.0f} MB, {when})")
    if keep:
        print("   kept: --keep-old was given")
    return 0 if (dry_run or keep) else len(stale)


def newest_source(root: Path):
    """The most recently touched file the executable is built from."""
    newest, when = None, 0.0
    groups = [root.glob("*.md"), (root / "src").rglob("*.py"),
              (root / "src" / "gui" / "locale").rglob("*.json"),
              [root / "data" / "nk_optical_constants.xlsx",
               root / "data" / "spectra.csv", root / "build_v5.spec"]]
    for group in groups:
        for f in group:
            if not f.is_file():
                continue
            t = f.stat().st_mtime
            if t > when:
                newest, when = f, t
    return newest, when


def check_fresh(force: bool) -> None:
    """
    Refuse to publish an executable older than the sources it was built from.

    PyInstaller cannot replace a running executable, and on the build that
    prompted this it printed a PermissionError, exited 0 and left the previous
    file in place. The publisher then uploaded it and reported success, so a
    build that never happened was published as if it had. The mtimes say so in
    one comparison, which is cheaper than noticing afterwards.
    """
    exe = ROOT / "dist" / EXECUTABLE
    newest, when = newest_source(ROOT)
    if newest is None or exe.stat().st_mtime >= when:
        return
    stamp = time.strftime("%Y-%m-%d %H:%M", time.localtime(when))
    built = time.strftime("%Y-%m-%d %H:%M", time.localtime(exe.stat().st_mtime))
    msg = (f"{EXECUTABLE} was built {built} but "
           f"{newest.relative_to(ROOT)} changed {stamp}." + chr(10)
           + "   The build did not pick that up. Close OptiQE if it is running, "
             "rebuild, then publish." + chr(10)
           + "   --stale-ok publishes it anyway.")
    if force:
        print("WARNING  " + msg)
        return
    raise SystemExit("stale build:" + chr(10) + "   " + msg)


def main(argv=None) -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--target", default=None)
    ap.add_argument("--all", action="store_true",
                    help="copy every artifact, even one that is already identical")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--stale-ok", action="store_true",
                    help="publish even when the executable is older than the "
                         "sources it was built from")
    ap.add_argument("--keep-old", action="store_true",
                    help="leave superseded executables in place instead of "
                         "deleting them")
    ap.add_argument("--with-papers", action="store_true",
                    help="also copy the SoftwareX manuscript (only when Herman "
                         "says 'update the papers')")
    args = ap.parse_args(argv)

    artifacts, held = selected_artifacts(args.with_papers)

    missing = [str(s) for s, _ in artifacts if not s.is_file()]
    if missing:
        raise SystemExit("build these first:\n  " + "\n  ".join(missing))

    check_fresh(args.stale_ok)

    target = resolve_target(args.target)
    print(f"target {target}\n")

    copied = skipped = 0
    for src, name in artifacts:
        dst = target / name
        do_it, why = needs_copy(src, dst)
        if args.all:
            do_it, why = True, "--all"
        size = src.stat().st_size / 1e6
        if not do_it:
            print(f"  skip  {name:28s} {size:7.1f} MB  {why}")
            skipped += 1
            continue
        if args.dry_run:
            print(f"  would copy {name:23s} {size:7.1f} MB  {why}")
            copied += 1
            continue
        print(f"  copy  {name:28s} {size:7.1f} MB  {why} ... ", end="", flush=True)
        t0 = time.time()
        # copy beside the target then replace, so a copy interrupted halfway
        # never leaves a truncated file where the good one was
        tmp = target / (name + ".part")
        try:
            shutil.copyfile(src, tmp)
            os.replace(tmp, dst)
        except Exception:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            raise
        dt = time.time() - t0
        print(f"done in {dt:5.1f}s ({size/max(dt, 1e-6):.0f} MB/s)")
        copied += 1

    for src, name in held:
        print(f"  held  {name:28s} not copied (no --with-papers); "
              f"{paper_status(src, target / name)}")

    print(f"\n{copied} copied, {skipped} already current")

    removed = sweep_old(target, 'the shared folder', args.dry_run, args.keep_old)
    removed += sweep_old(ROOT / 'dist', 'dist', args.dry_run, args.keep_old)
    if not args.dry_run and copied:
        print("Drive keeps the previous contents as a version, so the links are "
              "unchanged and the old build is still in Manage versions.")
        print("Give the sync icon a moment to finish before closing the laptop.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

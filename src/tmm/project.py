"""
Project files: save and restore everything a result depended on, not just the stack.

Saving the layer stack alone stopped being enough some time ago. A number coming
out of the IQE tab now also depends on which absorbed-fraction method was chosen,
where the transmittance came from, which interface was declared rough and with
what sigma, whether the exit layer is an incoherent slab, which layers the
reflectance fit was allowed to move and between what bounds, and which collection
model and parameters the fC tab was holding. None of that lived in the .json the
stack editor wrote, so a saved stack could not reproduce a saved figure.

A project bundles all of it into one file. Runtime-added materials are embedded
outright, n and k arrays included, rather than referenced: a Kramers-Kronig result
or a bandgap-shifted absorber exists only in memory, so a project that merely
named it would not reopen anywhere else.

The format is plain JSON with a version field. Loading tolerates missing sections,
so a project written by an older build still opens, and unknown keys are preserved
rather than dropped.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np

FORMAT = "tmm-tool-project"
VERSION = 1

#: What a project is called on disk. The tool wrote `.tmmproj` up to 4.63, from
#: a time when it was called the TMM tool, and those files still open: the name
#: on the outside is not what identifies a project, the `format` field inside it
#: is. Only the default for new saves changed.
EXTENSION = ".oqe"
LEGACY_EXTENSIONS = (".tmmproj",)
SAVE_FILTER = "OptiQE project (*.oqe);;JSON (*.json)"
OPEN_FILTER = ("OptiQE project (*.oqe *.tmmproj *.json);;"
               "All files (*)")


#: Suffixes the save dialog leaves alone. Everything else gets the extension
#: appended rather than substituted: `with_suffix` on "MAPI 1.5 um" would read
#: ".5 um" as the suffix and save "MAPI 1.oqe", losing half the name.
KNOWN_SUFFIXES = (EXTENSION, *LEGACY_EXTENSIONS, ".json")


def with_extension(path: str) -> str:
    """The path a name typed into the save dialog should be written to.

    A file dialog appends the filter's suffix on most platforms and not on all
    of them, and a project saved as `run3` with no extension is one the open
    dialog will not show by default. A name that already ends in a suffix this
    tool reads is left exactly as it is, including `.json` and an older
    `.tmmproj`.
    """
    return path if Path(path).suffix.lower() in KNOWN_SUFFIXES else path + EXTENSION


def _to_list(a):
    return np.asarray(a, dtype=float).tolist()


def collect_materials(db, embed_runtime: bool = True) -> dict:
    """
    Materials section: where the database came from, plus any material added at
    runtime, with its data.

    Runtime materials carry their own wavelength grid, so each is stored with its
    own axis rather than assuming the workbook's.
    """
    out = {"path": str(getattr(db, "materials_path", "")) or None, "runtime": {}}
    if not embed_runtime:
        return out
    for name in getattr(db, "_wl", {}):
        lam = db._wl[name]
        out["runtime"][name] = {
            "wavelength_nm": _to_list(lam),
            "n": _to_list(db._n[name]),
            "k": _to_list(db._k[name]),
        }
    return out


def restore_materials(db, materials: dict) -> list:
    """Re-register embedded runtime materials. Returns the names restored."""
    restored = []
    for name, entry in (materials or {}).get("runtime", {}).items():
        try:
            db.add_material(name,
                            np.array(entry["wavelength_nm"], dtype=float),
                            np.array(entry["n"], dtype=float),
                            np.array(entry["k"], dtype=float),
                            overwrite=True)
            restored.append(name)
        except Exception:
            continue
    return restored


def spectrum_to_dict(spec) -> dict | None:
    """One measured column, arrays and all, for embedding in a project.

    Measurements used to be referenced by path, which meant a project
    reopened on another machine, or after the EQE files were tidied into
    another folder, came back empty. They are small next to the material
    arrays already embedded here, a hundred points each, and unlike a path
    they cannot go stale or come back as a different spectrum: what is
    restored is exactly what produced the saved numbers, column choice
    included.
    """
    if spec is None:
        return None
    return {
        "x": _to_list(spec.x),
        "y": _to_list(spec.y),
        "x_was_energy": bool(getattr(spec, "x_was_energy", False)),
        "y_was_percent": bool(getattr(spec, "y_was_percent", False)),
        "column_name": str(getattr(spec, "column_name", "")),
        "source": str(getattr(spec, "source", "")),
    }


def spectrum_from_dict(entry):
    """Rebuild a Spectrum from what spectrum_to_dict wrote, or None."""
    if not entry:
        return None
    from .io_utils import Spectrum
    return Spectrum(
        x=np.array(entry.get("x", []), dtype=float),
        y=np.array(entry.get("y", []), dtype=float),
        x_was_energy=bool(entry.get("x_was_energy", False)),
        y_was_percent=bool(entry.get("y_was_percent", False)),
        column_name=str(entry.get("column_name", "")),
        source=str(entry.get("source", "")),
    )


def save_project(path: str, *, stack: dict, materials: dict,
                 collection: dict | None = None, fc: dict | None = None,
                 sem: dict | None = None, notes: str = "") -> None:
    data = {
        "format": FORMAT,
        "version": VERSION,
        "saved": datetime.now().isoformat(timespec="seconds"),
        "notes": notes,
        "stack": stack,
        "materials": materials,
        "collection": collection or {},
        "fc": fc or {},
    }
    # The SEM window's image and settings (5.4.7), the image as a PNG inside the
    # file, so the project is self-contained. Absent when no image was loaded;
    # an older build ignores the key.
    if sem:
        data["sem"] = sem
    Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")


def load_project(path: str) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("format") != FORMAT:
        raise ValueError(
            f"{Path(path).name} is not a TMM tool project "
            f"(format field says {data.get('format')!r}).")
    if data.get("version", 0) > VERSION:
        raise ValueError(
            f"{Path(path).name} was written by a newer version of the tool "
            f"(file version {data.get('version')}, this build reads {VERSION}).")
    data.setdefault("stack", {})
    data.setdefault("materials", {})
    data.setdefault("collection", {})
    data.setdefault("fc", {})
    data.setdefault("sem", None)
    return data


def describe(data: dict) -> str:
    """One-line summary for a status bar."""
    stack = data.get("stack", {})
    layers = stack.get("layers", [])
    runtime = len(data.get("materials", {}).get("runtime", {}))
    logs = len(data.get("collection", {}).get("logs", []))
    bits = [f"{len(layers)} layers"]
    if runtime:
        bits.append(f"{runtime} embedded material(s)")
    if logs:
        bits.append(f"{logs} EQE file(s)")
    if data.get("sem"):
        bits.append("an SEM image")
    saved = data.get("saved", "")
    return ", ".join(bits) + (f", saved {saved}" if saved else "")

"""
Experimental R/T data import and stack-configuration persistence.

Replaces the notebook's Import[SystemDialogInput["FileOpen"]] calls (which
relied on Mathematica's format auto-detection) with two explicit parsers:
  - a plain two-column {wavelength, value} file (csv/tsv/whitespace),
  - the multi-column IQE/EQE instrument .log format (header block + a
    'wavelength ... RS ...' tab-separated table), picking a named column.

Also replaces Export/Import of "stackSettings.wl" with a JSON equivalent.
"""

from __future__ import annotations

import codecs
import csv
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# general spectrum files
# ---------------------------------------------------------------------------

# Anything on a line from here on is a comment. Instruments and export scripts
# disagree about which of these they use, so all of them are accepted.
COMMENT_PREFIXES = ("#", "%", "//", ";", "!", "'")

# Column-name fragments that identify a quantity, longest and most specific
# first, because "reflectance" must not be matched by a rule for "r".
COLUMN_HINTS = {
    "wavelength": ("wavelength", "wavelen", "lambda", "wl", "nm", "w/l"),
    "energy": ("photon energy", "energy", "ev", "e (ev)", "hv"),
    "eqe": ("eqe", "external quantum", "qe", "ipce", "quantum efficiency"),
    "reflectance": ("reflectance", "reflection", "refl", "total r", "%r", "rs", "rd", "r"),
    "transmittance": ("transmittance", "transmission", "trans", "total t", "%t", "ts", "t"),
}


@dataclass
class Spectrum:
    """One column of a data file, with what could be worked out about it."""
    x: np.ndarray                  # wavelength in nm, always
    y: np.ndarray
    x_was_energy: bool = False     # the file gave eV and it was converted
    y_was_percent: bool = False    # the file gave 0-100 and it was divided by 100
    column_name: str = ""
    source: str = ""


@dataclass
class SpectrumFile:
    """
    Everything readable in a delimited text file, before choosing what to use.

    The point of reading a file this way rather than assuming two columns is that
    real EQE exports are not two columns. They carry a wavelength, the EQE, often
    a reflectance and a current, sometimes a standard-deviation column, under
    headers that no two instruments spell the same way. Read everything, guess,
    and let the caller correct the guess.
    """
    path: str
    columns: list[str]                        # header names, or "column 1", ...
    data: np.ndarray                          # (nrows, ncols)
    had_header: bool = False
    delimiter: str = ""
    guesses: dict = field(default_factory=dict)   # role -> column index

    def column(self, index: int) -> np.ndarray:
        return self.data[:, index]

    def name(self, index: int) -> str:
        return self.columns[index] if 0 <= index < len(self.columns) else f"column {index + 1}"


def _read_text(path) -> str:
    """
    The text of a data file, whatever program wrote it (5.5).

    Excel's "CSV UTF-8" starts with a byte-order mark, and until 5.5 that mark
    stayed on the first field: a file with no header lost its first data point
    without a word, because "\ufeff400" is not a number. Excel's "Unicode text" is
    UTF-16, which read as UTF-8 is a run of NULs and no numbers at all, and an
    instrument on a Windows code page writes a degree sign that is not valid UTF-8.
    So: a UTF-8 mark is dropped, a UTF-16 mark (or NULs between ASCII characters,
    which is UTF-16 without one) selects UTF-16, and anything that is not valid
    UTF-8 is read as Windows-1252 rather than rejected.
    """
    raw = Path(path).read_bytes()
    if raw.startswith(codecs.BOM_UTF8):
        return raw[len(codecs.BOM_UTF8):].decode("utf-8", errors="replace")
    if raw.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return raw.decode("utf-16", errors="replace")
    if len(raw) >= 4 and raw[1] == 0 and raw[3] == 0 and raw[0] != 0:
        return raw.decode("utf-16-le", errors="replace")
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("cp1252", errors="replace")


_DECIMAL_COMMA = re.compile(r"[+-]?\d+,\d+(?:[eE][+-]?\d+)?")


def _to_float(text: str) -> float:
    """
    float(), also for a decimal comma ("0,85", "1,5e-3").

    A Spanish or German Excel saves "CSV" with semicolons and decimal commas, and a
    tab-separated export keeps the comma too; both were refused as having no numeric
    rows (5.5). A field that float() accepts is read exactly as before, so a file
    with decimal points is unchanged. "1,000.5" matches nothing here and stays text.
    """
    try:
        return float(text)
    except ValueError:
        text = text.strip()
        if _DECIMAL_COMMA.fullmatch(text):
            return float(text.replace(",", "."))
        raise


def _looks_numeric(row: list[str]) -> bool:
    """A row is data if at least two of its fields parse as numbers."""
    parsed = 0
    for field_text in row:
        try:
            _to_float(field_text)
            parsed += 1
        except ValueError:
            pass
    return parsed >= 2


def _strip_comment(line: str) -> str:
    for prefix in COMMENT_PREFIXES:
        if line.lstrip().startswith(prefix):
            return ""
    return line


def _sniff_delimiter(sample: str) -> str | None:
    """
    Which delimiter, decided by counting rather than by csv.Sniffer alone.

    Sniffer is unreliable on numeric files whose decimal separator is a comma or
    whose columns are aligned with runs of spaces, and it raises rather than
    guessing badly, so it is tried first and then backed up by counting how often
    each candidate appears on the numeric-looking lines.
    """
    lines = [_strip_comment(l) for l in sample.splitlines()]
    lines = [l for l in lines if l.strip()]
    if not lines:
        return None
    # Tab and semicolon first, by counting: Sniffer reads the decimal comma of a
    # Spanish or German export as the delimiter and splits every number in two (5.5).
    for candidate in ("\t", ";"):
        counts = [l.count(candidate) for l in lines[-10:]]
        if counts and min(counts) >= 1 and len(set(counts)) == 1:
            return candidate
    try:
        return csv.Sniffer().sniff(sample, delimiters=",\t;").delimiter
    except csv.Error:
        pass
    for candidate in ("\t", ";", ","):
        counts = [l.count(candidate) for l in lines[-10:]]
        if counts and min(counts) >= 1 and len(set(counts)) == 1:
            return candidate
    return None      # whitespace-separated


def _exact_role(name: str) -> str | None:
    """Role when the whole column name is one of the known short forms."""
    compact = re.sub(r"[^a-z%/]", "", name.strip().lower())
    if not compact:
        return None
    for role, hints in COLUMN_HINTS.items():
        if compact in {h.replace(" ", "") for h in hints}:
            return role
    return None


def _loose_role(name: str) -> str | None:
    """Role when a known word appears anywhere in the column name."""
    text = name.strip().lower()
    if not text:
        return None
    for role, hints in COLUMN_HINTS.items():
        for hint in hints:
            if len(hint) > 2 and hint in text:
                return role
    return None


def _guess_role(name: str) -> str | None:
    """Which quantity a column header names, or None. Exact forms win."""
    return _exact_role(name) or _loose_role(name)


def read_spectrum_file(path: str, max_columns: int = 40) -> SpectrumFile:
    """
    Read any delimited text file of columns into memory, with a header if present.

    Handles the .log format's metadata block for free: those lines do not parse
    as numbers, so they are skipped, and the last non-numeric line before the data
    is taken as the header, which is exactly the 'wavelength ...' row.

    Rows that do not parse are dropped rather than raising, because instrument
    exports routinely end with a blank line, a footer, or a row of NaN.
    """
    raw = _read_text(path)
    delimiter = _sniff_delimiter(raw[:8192])

    # Classify every line first, then pick the data block, rather than treating
    # the first numeric-looking line as the start of the data. Instrument
    # preambles contain numbers: the .log format has a "Zero Offset:" row of four
    # values twenty lines above the real table. Starting at the first numeric line
    # swallows that row as data and skips past the header underneath it.
    parsed: list[tuple[str, list]] = []
    for line in raw.splitlines():
        line = _strip_comment(line)
        if not line.strip():
            continue
        fields = (line.split(delimiter) if delimiter else line.split())
        fields = [f.strip().strip('"') for f in fields][:max_columns]
        if not fields:
            continue
        if _looks_numeric(fields):
            values = []
            for f in fields:
                try:
                    values.append(_to_float(f))
                except ValueError:
                    values.append(np.nan)
            parsed.append(("num", values))
        else:
            parsed.append(("text", fields))

    # the longest run of numeric lines that all have the same number of fields
    best_start = best_len = best_width = 0
    i = 0
    while i < len(parsed):
        if parsed[i][0] != "num":
            i += 1
            continue
        width = len(parsed[i][1])
        j = i
        while j < len(parsed) and parsed[j][0] == "num" and len(parsed[j][1]) == width:
            j += 1
        if (j - i) > best_len:
            best_start, best_len, best_width = i, j - i, width
        i = j

    if best_len == 0:
        raise ValueError(f"No numeric data rows found in {path}")

    rows = [parsed[k][1] for k in range(best_start, best_start + best_len)]
    ncols = best_width
    data = np.array(rows, dtype=float)

    # the header is the last text line before the block, when it has enough
    # fields to name the columns
    last_text_row: list[str] = []
    for k in range(best_start - 1, -1, -1):
        if parsed[k][0] == "text":
            last_text_row = parsed[k][1]
            break

    if len(last_text_row) >= 2:
        header = list(last_text_row)
        header += [f"column {i + 1}" for i in range(len(header), ncols)]
        header = header[:ncols]
    else:
        header = [f"column {i + 1}" for i in range(ncols)]

    out = SpectrumFile(path=str(path), columns=header, data=data,
                       had_header=bool(last_text_row), delimiter=delimiter or " ")
    out.guesses = _guess_columns(out)
    return out


def _guess_columns(sf: SpectrumFile) -> dict:
    """
    Best guess at which column holds which quantity.

    Names first. When the header is uninformative, the first column is taken as
    the abscissa, decided by range rather than by name: values that all sit
    between 0.3 and 10 are electron volts and values in the hundreds are
    nanometers. The first remaining column becomes the ordinate, which is right
    for a two-column file and is the caller's to correct otherwise.
    """
    # Exact names across every column first, then loose ones. Per-column order
    # would let a raw detector channel win on position: the .log format carries
    # "CH3-Reflectance" at index 3 and the calibrated "RS" at index 8, and
    # scanning left to right picks the channel, which is not a reflectance in any
    # useful sense.
    guesses: dict[str, int] = {}
    for match in (_exact_role, _loose_role):
        for i, name in enumerate(sf.columns):
            role = match(name)
            if role and role not in guesses:
                guesses[role] = i

    if "wavelength" not in guesses and "energy" not in guesses:
        first = sf.column(0)
        finite = first[np.isfinite(first)]
        if finite.size:
            role = "energy" if (finite.min() > 0.3 and finite.max() < 10.0) else "wavelength"
            guesses[role] = 0

    x_index = guesses.get("wavelength", guesses.get("energy"))
    if not any(r in guesses for r in ("eqe", "reflectance", "transmittance")):
        for i in range(sf.data.shape[1]):
            if i != x_index:
                guesses["value"] = i
                break
    return guesses


def to_nm(x: np.ndarray, is_energy: bool) -> np.ndarray:
    """Photon energy in eV to wavelength in nm, or pass wavelength through."""
    x = np.asarray(x, dtype=float)
    if not is_energy:
        return x
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(x > 0, 1239.841984 / np.where(x > 0, x, 1.0), np.nan)


def extract_spectrum(sf: SpectrumFile, x_index: int, y_index: int,
                     x_is_energy: bool | None = None,
                     y_is_percent: bool | None = None) -> Spectrum:
    """
    One (x, y) pair out of a read file, converted to nm and to a fraction.

    `x_is_energy` and `y_is_percent` default to None, meaning decide from the
    values: an abscissa entirely between 0.3 and 10 is eV, and an ordinate whose
    maximum exceeds 1 is a percentage. Pass a bool to override, which is what the
    import dialog does when the user disagrees.

    The detection thresholds are the failure mode worth knowing about. An EQE
    that never rises above 1% would be read as a fraction, and a measurement
    confined to the infrared beyond 1240 nm has an abscissa in eV below 1 that
    still reads as a wavelength. Both are visible in the preview.
    """
    x_raw = sf.column(x_index)
    y_raw = sf.column(y_index)

    if x_is_energy is None:
        finite = x_raw[np.isfinite(x_raw)]
        x_is_energy = bool(finite.size and finite.min() > 0.3 and finite.max() < 10.0)
    if y_is_percent is None:
        finite = y_raw[np.isfinite(y_raw)]
        y_is_percent = bool(finite.size and np.nanmax(finite) > 1.0)

    x = to_nm(x_raw, x_is_energy)
    y = y_raw / 100.0 if y_is_percent else y_raw

    good = np.isfinite(x) & np.isfinite(y)
    x, y = x[good], y[good]
    order = np.argsort(x)
    return Spectrum(x=x[order], y=y[order], x_was_energy=x_is_energy,
                    y_was_percent=y_is_percent, column_name=sf.name(y_index),
                    source=sf.path)


def import_xy_file(path: str) -> tuple[np.ndarray, np.ndarray]:
    """Two-column {wavelength, value} file, comma/tab/semicolon/whitespace-delimited, optional header."""
    text = _read_text(path)
    delimiter = _sniff_delimiter(text[:4096])
    wavelengths, values = [], []
    for line in text.splitlines():
        row = (line.split(delimiter) if delimiter else line.split())
        row = [r.strip().strip('"') for r in row]
        if len(row) < 2:
            continue
        try:
            wl = _to_float(row[0])
            val = _to_float(row[1])
        except ValueError:
            continue
        wavelengths.append(wl)
        values.append(val)
    if not wavelengths:
        raise ValueError(f"No numeric {{wavelength, value}} rows found in {path}")
    return np.array(wavelengths), np.array(values)


IQE_LOG_COLUMNS = [
    "wavelength", "CH1-Diffuse", "CH2-Monitor", "CH3-Reflectance", "CH4-Sample",
    "SR", "EQE", "IQE", "RS", "RD", "Temperature", "Bias",
]


def import_iqe_log(path: str, column: str = "RS") -> tuple[np.ndarray, np.ndarray]:
    """
    IQE/EQE instrument .log format: metadata header lines, then a tab-separated
    table whose header row starts with 'wavelength'. Returns (wavelength_nm, values)
    for the requested column (default "RS", specular reflectance fraction).
    """
    lines = _read_text(path).splitlines()

    header_idx = next((i for i, l in enumerate(lines) if l.strip().lower().startswith("wavelength")), None)
    if header_idx is None:
        raise ValueError(f"No 'wavelength' header row found in {path}")

    cols = [c.strip() for c in lines[header_idx].rstrip("\n").split("\t")]
    if column not in cols:
        raise ValueError(f"Column {column!r} not found in {path}. Available: {cols}")
    col_idx = cols.index(column)

    wavelengths, values = [], []
    for line in lines[header_idx + 1 :]:
        parts = line.rstrip("\n").split("\t")
        if len(parts) <= col_idx:
            continue
        try:
            wl = _to_float(parts[0])
            val = _to_float(parts[col_idx])
        except ValueError:
            continue
        if np.isnan(val):
            continue
        wavelengths.append(wl)
        values.append(val)

    if not wavelengths:
        raise ValueError(f"No numeric rows found for column {column!r} in {path}")
    return np.array(wavelengths), np.array(values)


def import_iqe_log_columns(path: str, columns: list[str]) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """
    Several columns of an IQE/EQE .log at once, on one common wavelength grid.

    Unlike calling import_iqe_log() repeatedly, a row is kept only if *every*
    requested column is numeric there, so the returned arrays stay aligned. That
    matters when EQE and RS are used together (EQE as the numerator of IQE, RS as
    the target of the TMM reflectance fit) and one of them has isolated NaNs.
    """
    lines = _read_text(path).splitlines()

    header_idx = next((i for i, l in enumerate(lines) if l.strip().lower().startswith("wavelength")), None)
    if header_idx is None:
        raise ValueError(f"No 'wavelength' header row found in {path}")

    cols = [c.strip() for c in lines[header_idx].rstrip("\n").split("\t")]
    missing = [c for c in columns if c not in cols]
    if missing:
        raise ValueError(f"Column(s) {missing} not found in {path}. Available: {cols}")
    indices = {c: cols.index(c) for c in columns}

    wavelengths: list[float] = []
    collected: dict[str, list[float]] = {c: [] for c in columns}
    for line in lines[header_idx + 1 :]:
        parts = line.rstrip("\n").split("\t")
        if len(parts) <= max(indices.values()):
            continue
        try:
            wl = _to_float(parts[0])
            row = {c: _to_float(parts[i]) for c, i in indices.items()}
        except ValueError:
            continue
        if not np.isfinite(wl) or any(not np.isfinite(v) for v in row.values()):
            continue
        wavelengths.append(wl)
        for c, v in row.items():
            collected[c].append(v)

    if not wavelengths:
        raise ValueError(f"No rows in {path} where all of {columns} are numeric")
    return np.array(wavelengths), {c: np.array(v) for c, v in collected.items()}


def trim_dataset(lam: np.ndarray, values: np.ndarray, lam_min: float, lam_max: float):
    """Matches trimDataset[] (notebook line 4473): keep points within [lambdaMin, lambdaMax]."""
    mask = (lam >= lam_min) & (lam <= lam_max)
    return lam[mask], values[mask]


def save_stack_settings(path: str, layers: list[str], thicknesses: list[float],
                         lambda_min: float, lambda_max: float, lambda_step: float,
                         active_layer: int, d_glass_mm: float,
                         rough_interface=None, rough_sigma: float = 0.0,
                         rough_lc: float = 50.0, incoherent_layers=None) -> None:
    data = {
        "layers": layers,
        "thicknesses": thicknesses,
        "lambdaMin": lambda_min,
        "lambdaMax": lambda_max,
        "lambdastep": lambda_step,
        "activeLayer": active_layer,
        "dGlassmm": d_glass_mm,
        "roughInterface": rough_interface,
        "roughSigma": rough_sigma,
        "roughLc": rough_lc,
    }
    if incoherent_layers is not None:
        data["incoherentLayers"] = [bool(f) for f in incoherent_layers]
    Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")


def load_stack_settings(path: str) -> dict:
    return json.loads(_read_text(path))

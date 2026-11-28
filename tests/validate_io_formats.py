"""
The data-file readers on what Excel and instruments actually write (5.5).

Before 5.5 a UTF-8 byte-order mark stayed on the first field, so a file with no
header lost its first data point without a word; a semicolon or tab file with decimal
commas (the Spanish and German default) and a UTF-16 "Unicode text" file were refused
as having no numeric rows. Every case below is the same six points, 400 to 425 nm in
steps of 5, written the way one program writes them; each must read back as exactly
those points, and a plain file must read exactly as it always did.
"""

import os
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tmm.io_utils import (import_iqe_log, import_iqe_log_columns, import_xy_file,  # noqa: E402
                          read_spectrum_file)

PASS, FAIL = [], []


def check(name, ok, detail=""):
    (PASS if ok else FAIL).append(name)
    line = f"  {'PASS' if ok else 'FAIL'}  {name:<66}"
    print(line if not detail else line + "  " + detail)


X = np.array([400.0, 405.0, 410.0, 415.0, 420.0, 425.0])
Y = np.array([0.500, 0.501, 0.502, 0.503, 0.504, 0.505])
DIR = tempfile.mkdtemp()


def write(name, text, encoding):
    path = os.path.join(DIR, name)
    with open(path, "wb") as fh:
        fh.write(text.encode(encoding))
    return path


def table(sep, comma=False, header=None, eol="\n"):
    def num(v):
        t = repr(float(v)) if v != int(v) else str(int(v))
        return t.replace(".", ",") if comma else t
    rows = [sep.join((num(a), num(b))) for a, b in zip(X, Y)]
    return eol.join(([header] if header else []) + rows) + eol


CASES = {
    "plain comma, header": (table(",", header="Wavelength (nm),EQE"), "utf-8", True),
    "plain comma, no header": (table(","), "utf-8", False),
    "tab, header": (table("\t", header="wl\tEQE"), "utf-8", True),
    "whitespace, no header": ("\n".join(f"{a:8.1f}  {b:8.4f}" for a, b in zip(X, Y)) + "\n", "utf-8", False),
    "CRLF line ends": (table(",", header="wl,EQE", eol="\r\n"), "utf-8", True),
    "UTF-8 BOM, header": (table(",", header="Wavelength (nm),EQE"), "utf-8-sig", True),
    "UTF-8 BOM, NO header": (table(","), "utf-8-sig", False),
    "semicolon, decimal comma": (table(";", comma=True, header="Longitud de onda (nm);EQE"), "utf-8", True),
    "semicolon, decimal comma, BOM": (table(";", comma=True, header="Longitud de onda (nm);EQE"), "utf-8-sig", True),
    "tab, decimal comma": (table("\t", comma=True, header="wl\tEQE"), "utf-8", True),
    "UTF-16 tab (Excel Unicode text)": (table("\t", header="wl\tEQE"), "utf-16", True),
    "UTF-16 LE, no mark": (table("\t", header="wl\tEQE"), "utf-16-le", True),
    "Windows-1252 header with a degree sign": (table(";", header="Wavelength (nm);EQE (°)"), "cp1252", True),
}

for name, (text, enc, header) in CASES.items():
    path = write(name.replace(" ", "_").replace(",", "") + ".txt", text, enc)
    try:
        sf = read_spectrum_file(path)
        x, y = sf.data[:, 0], sf.data[:, 1]
        ok = x.shape == X.shape and np.allclose(x, X) and np.allclose(y, Y)
        check(f"read_spectrum_file: {name}", ok, f"{sf.data.shape[0]} rows, first {x[0]:g}" if x.size else "no rows")
        check(f"  header found where there is one: {name}", sf.had_header == header)
    except Exception as exc:                          # noqa: BLE001
        check(f"read_spectrum_file: {name}", False, f"{type(exc).__name__}: {exc}"[:70])
    try:
        x, y = import_xy_file(path)
        check(f"import_xy_file: {name}", np.allclose(x, X) and np.allclose(y, Y), f"{x.size} rows")
    except Exception as exc:                          # noqa: BLE001
        check(f"import_xy_file: {name}", False, f"{type(exc).__name__}: {exc}"[:70])

# the instrument .log: a preamble, then a tab-separated table headed "wavelength"
log = ("Instrument\tQuantX-300\nZero Offset:\t0.1\t0.2\t0.3\t0.4\n\n"
       "wavelength\tEQE\tRS\n" + "\n".join(f"{a:g}\t{b:g}\t{b / 5:g}" for a, b in zip(X, Y)) + "\n")
for enc in ("utf-8", "utf-8-sig", "cp1252"):
    path = write(f"instrument_{enc}.log", log, enc)
    x, y = import_iqe_log(path, "EQE")
    check(f"import_iqe_log, {enc}", np.allclose(x, X) and np.allclose(y, Y), f"{x.size} rows")
    x, d = import_iqe_log_columns(path, ["EQE", "RS"])
    check(f"import_iqe_log_columns, {enc}", np.allclose(x, X) and np.allclose(d["RS"], Y / 5))
path = write("instrument_comma.log", log.replace(".", ","), "utf-8")
x, y = import_iqe_log(path, "EQE")
check("import_iqe_log, decimal commas", np.allclose(x, X) and np.allclose(y, Y), f"{x.size} rows")

# the measured lamp spectrum (tmm.spectrum.from_file): decimal commas used to be read as (400, 5)
from tmm import spectrum  # noqa: E402

lam_l = np.arange(400.0, 420.0, 2.0)
val_l = 1.0 + 0.01 * np.arange(lam_l.size)
NL = "\n"
for name, text, enc in (
        ("decimal comma, semicolon",
         NL.join(f"{a:g};{str(b).replace('.', ',')}" for a, b in zip(lam_l, val_l)), "utf-8"),
        ("UTF-8 BOM, tab",
         "wl\tirr" + NL + NL.join(f"{a:g}\t{b}" for a, b in zip(lam_l, val_l)), "utf-8-sig"),
        ("plain comma", NL.join(f"{a:g},{b}" for a, b in zip(lam_l, val_l)), "utf-8")):
    sp = spectrum.from_file(write("lamp_" + name.replace(" ", "_").replace(",", "") + ".txt", text, enc))
    check(f"lamp spectrum: {name}",
          np.allclose(sp.wavelength_nm, lam_l) and np.allclose(sp.irradiance_W_m2_nm, val_l),
          f"{len(sp.wavelength_nm)} rows")

# what must not change
path = write("thousands.txt", "wl,EQE\n400,0.5\n405,0.6\n410,0.7\n", "utf-8")
sf = read_spectrum_file(path)
check("a comma-delimited file with decimal points is not read as decimal commas",
      sf.data.shape == (3, 2) and np.allclose(sf.data[:, 0], [400, 405, 410]))
path = write("junk.txt", "no numbers here\nat all\n", "utf-8")
try:
    read_spectrum_file(path)
    check("a file with no numbers is still refused", False)
except ValueError:
    check("a file with no numbers is still refused", True)

print()
print(f"{len(PASS)} passed, {len(FAIL)} failed")
if FAIL:
    for name in FAIL:
        print("   failed:", name)
    sys.exit(1)
print()
print("all checks passed")

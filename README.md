# OptiQE

Optical modeling and charge collection analysis of thin film solar cells.

OptiQE separates optical from electronic losses in a thin film solar cell. It models the
full layer stack with the transfer matrix method, fits layer thicknesses to the measured
reflectance or transmittance, corrects the internal quantum efficiency for parasitic
absorption, and extracts the charge collection efficiency at the illuminated face,
*f*<sub>C</sub>(0), its depth derivative and its spatial mean with the method of
Taretto et al. (Adv. Energy Mater. 15 (2025) e04734,
https://doi.org/10.1002/aenm.202504734). Each intercept is reported with a statistical error
and a systematic error from the choice of fit window, and a consistency panel tests the
optical model against the measurement.

Version 0.9, released 2026-12-07. MIT license (see `LICENSE.txt`; the interface uses Qt
through PySide6 under LGPL v3, see `THIRD_PARTY_LICENSES.md`).

## What it does

| Tab | Purpose |
|---|---|
| Optical stack | Layer table with a data quality grade per material; reflectance, transmittance, absorptance of each layer, field and generation profile; thickness fits to measured R and/or T |
| Solar operation | Incident spectrum (AM1.5G, AM0 or a measured lamp, in W/m² or lux), photocurrents, loss budget, thickness sweep |
| IQE and collection | Strong absorption, weak absorption and Urbach fits with searched windows; *f*<sub>C</sub>(0) with statistical and systematic errors; several devices on one shared window |
| *f*<sub>C</sub>(*x*) models | Closed-form diffusion and drift-diffusion collection profiles fitted at the IQE level |
| Consistency | Up to 26 tests in six groups (conservation, measurement against model, collection fits, optical constants, photocurrent budget, build integrity), failures first |
| Help | Quick start and the full manual, in English, Spanish and Mandarin Chinese |

The toolbar holds sessions (open, save, undo), the publication report (Word, BibTeX, RIS)
and the optical constant tools: Kramers-Kronig transforms, and fitting *n*, *k* and thickness
of a bare film to its measured reflectance and transmittance with Drude and Tauc-Lorentz terms.

## Optical constant library

`data/nk_optical_constants.xlsx` holds 685 columns of *n* and *k* on a 210 to 2500 nm grid.
The `Sources` sheet gives, for every column, its reference and DOI, how the numbers were
obtained and checked, its Kramers-Kronig grade and its sub-gap grade; the `Modeled k`
sheet lists every stretch that was filled and how. The numbers come from the publications
listed there; cite the original source of any dataset you use.

The workbook is not covered by the MIT license of the code. Its numbers belong to the
publications they come from; they are included so that the application runs and its
results can be traced, and no further license is granted for them.

## Install and run from source

Python 3.11 or later.

```
pip install -r requirements.txt
python main.py
```

On Windows a standalone executable needs no installation; it is attached to each release.
To build it yourself:

```
pip install -r requirements-dev.txt
python -m PyInstaller build_v5.spec --noconfirm
dist/OptiQE-0.9.exe --selftest
```

macOS (Apple silicon and Intel) and Linux (x86-64, glibc 2.35 or newer) builds are attached
to each release as well. They are made by the `build-unix` workflow (run by hand) from `build_unix.spec` and
each one passed its `--selftest` before packaging. They are not code-signed: on first start
macOS reports that the developer cannot be verified, and the app is allowed in System
Settings > Privacy & Security. The interface has been checked on Windows 10 and 11, Ubuntu 24.04 and macOS 27. To build on a
Mac or a Linux machine yourself:

```
pip install -r requirements-dev.txt
python -m PyInstaller build_unix.spec --noconfirm
dist/OptiQE-0.9/OptiQE-0.9 --selftest                        # Linux
dist/OptiQE-0.9.app/Contents/MacOS/OptiQE-0.9 --selftest     # macOS
```

## Tests

Each `tests/validate_*.py` script computes quantities whose values are known independently
of the code (closed forms, an independent transfer matrix code, conservation laws, planted
faults) and ends in pass or fail. Run them one at a time, without the interface:

```
pip install -r requirements-dev.txt
# bash
export QT_QPA_PLATFORM=offscreen OPTIQE_SETTINGS_SCOPE=suite PYTHONIOENCODING=utf-8
for t in tests/validate_*.py; do python "$t" >/dev/null 2>&1 && echo "ok $t" || echo "FAIL $t"; done
```

`OPTIQE_SETTINGS_SCOPE=suite` keeps the tests from writing to your saved preferences.

Some checks use the measured devices of the SoftwareX manuscript, which are not
distributed (`validate_checks`, `validate_collection`, `validate_dialogs`, `validate_fit`,
`validate_moment_import`, `validate_stack`, `validate_uncertainty`,
`validate_uncertainty_gui`); others use a frozen survey workbook that is not distributed
either (`validate_dataset_choice`, `validate_kk`, `validate_zero_bands`). Without those
files the checks that need them are skipped and the script says so; everything else
runs. With the device data, set `OPTIQE_DEVICE_DATA` to the folder that holds them.

## Layout

```
src/tmm/     physics, no Qt imports: callable from a script or notebook
src/gui/     PySide6 interface, no physics
tests/       validation scripts; tests/reference/ holds an independent transcription of the optics
tools/       build stamping and the library tools the tests call
data/        optical constant workbook, solar spectra, logos
```

## Documentation

`QUICKSTART.md` (ten minutes to a first result) and `DOCUMENTATION.md` (the full manual),
also shown in the application. Changes per version: `CHANGELOG.md`.

## Citing

Version 0.9 is archived on Zenodo, https://doi.org/10.5281/zenodo.24965588
(all versions: https://doi.org/10.5281/zenodo.24965587).

Please cite the software (see `CITATION.cff`) and, for any result obtained with
*f*<sub>C</sub>(0), *f*<sub>C</sub>'(0), the Urbach extraction or the *f*<sub>C</sub>(*x*)
models, the method paper above.

## Contact

Herman Heffner, IFW Dresden (h.heffner@ifw-dresden.de); Kurt Taretto, Universidad Nacional
del Comahue (kurt.taretto@fain.uncoma.edu.ar).

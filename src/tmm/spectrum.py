"""
The light falling on the cell, and how much of it.

Why this exists
---------------
Every photocurrent in this tool was computed against AM1.5G at one sun, because
that was the only spectrum it had. That is the right default and the wrong
assumption: an indoor photovoltaic device sees a white LED at a few hundred lux,
and a space cell sees AM0 with no atmosphere in the way. A Jsc quoted under the
wrong illuminant is not a small error, it is a different measurement.

What is bundled, and where it came from
---------------------------------------
  AM1.5G  ASTM G173-03 global tilt, 280-4000 nm. Integrates to 1000.371 W/m2,
          which is the standard's own value and the check that the file is the
          real one.
  AM0     ASTM E-490 extraterrestrial, truncated at 4000 nm. The full standard
          runs to 1 mm and integrates to 1366.09 W/m2, the solar constant; the
          truncation keeps 1354.35 and drops 11.7 W/m2, 0.86%, all of it beyond
          4 um where no photovoltaic absorber responds.
  V(lambda)  CIE 1924 photopic luminous efficiency, 360-830 nm at 1 nm, from
          cvrl.org. Peaks at exactly 1.000000 at 555 nm, which is the property
          that identifies it, and is asserted when the file is built.

Indoor light is deliberately not bundled
----------------------------------------
The CIE defines five reference white LED illuminants, LED-B1 through B5 at
2700 K to 6500 K, and the 2026 consensus on indoor photovoltaic measurement
(doi:10.1038/s41560-026-02101-x) recommends LED-B3 or LED-B4 as the reference
with LED-B1 for warm residential work, measured at 50, 200 and 1000 lx. Those
spectra are published in CIE 15 and are not freely redistributable, and inventing
them from a color temperature would produce a blackbody, which is not what a
phosphor-converted LED emits.

That is no loss, because the same consensus tells you to measure your own lamp:
a bare color temperature does not determine the spectrum, and two lamps of the
same CCT can differ by several percent in the photocurrent they produce. Load
the measured spectral power distribution and set the illuminance, which is what
`from_file` and `scaled_to_lux` are for. The lux figure carries the level; the
file carries the shape.

Scaling
-------
A spectrum can be set to a total irradiance in W/m2, which is what outdoor and
space work uses, or to an illuminance in lux, which is what a light meter in a
room reads. The two are related through V(lambda):

    lux = 683 * Integral E(lambda) V(lambda) d lambda

683 lm/W is the defined luminous efficacy at 555 nm. The conversion is a property
of the spectrum's shape: the same 200 lx is about 0.35 W/m2 for a white LED and
about 0.75 W/m2 for AM1.5G, because sunlight puts most of its power where the eye
cannot see it.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

# The defined luminous efficacy of radiation at 555 nm, lm/W. Exact by
# definition of the candela.
K_MAX_LM_W = 683.0

# What the bundled file is called and what each row of it means.
DATA_FILE = "spectra.csv"
PHOTOPIC = "Vlambda"

REFERENCES = {
    "AM1.5G": ("ASTM G173-03 global tilt on a 37 degree sun-facing surface, "
               "1000.371 W/m2 over 280-4000 nm. The terrestrial standard, and "
               "the default here."),
    "AM0": ("ASTM E-490 extraterrestrial (air mass zero), truncated at 4000 nm. "
            "1354.35 W/m2 of the standard's 1366.09 solar constant; the missing "
            "0.86% is beyond 4 um. Use it for space and for anything above the "
            "atmosphere."),
}


@dataclass(frozen=True)
class Spectrum:
    """One incident spectrum, in W m-2 nm-1."""
    name: str
    wavelength_nm: np.ndarray
    irradiance_W_m2_nm: np.ndarray
    note: str = ""

    @property
    def irradiance_mW_cm2_nm(self) -> np.ndarray:
        """The unit the photocurrent module works in. 1 mW/cm2/nm = 10 W/m2/nm."""
        return self.irradiance_W_m2_nm / 10.0

    def total_W_m2(self) -> float:
        """Integrated irradiance."""
        return float(np.trapezoid(self.irradiance_W_m2_nm, self.wavelength_nm))

    def lux(self, photopic: "Spectrum | None" = None) -> float:
        """
        Illuminance, from the photopic weighting.

        Returns nan without V(lambda) to hand rather than a number that would
        look like an answer.
        """
        if photopic is None:
            return float("nan")
        weight = np.interp(self.wavelength_nm, photopic.wavelength_nm,
                           photopic.irradiance_W_m2_nm, left=0.0, right=0.0)
        return K_MAX_LM_W * float(
            np.trapezoid(self.irradiance_W_m2_nm * weight, self.wavelength_nm))

    def scaled_to_W_m2(self, target: float) -> "Spectrum":
        """The same shape at a given total irradiance."""
        total = self.total_W_m2()
        if not np.isfinite(total) or total <= 0:
            raise ValueError(f"{self.name} carries no power to scale")
        return replace(self, irradiance_W_m2_nm=
                       self.irradiance_W_m2_nm * (float(target) / total))

    def scaled_to_lux(self, target: float, photopic: "Spectrum") -> "Spectrum":
        """
        The same shape at a given illuminance.

        A spectrum with no visible content cannot be set by a light meter, and
        saying so is better than dividing by something near zero.
        """
        now = self.lux(photopic)
        if not np.isfinite(now) or now <= 0:
            raise ValueError(
                f"{self.name} has no light in the visible band, so an "
                f"illuminance cannot be set for it")
        return replace(self, irradiance_W_m2_nm=
                       self.irradiance_W_m2_nm * (float(target) / now))


def load(data_dir) -> dict:
    """
    Everything in the bundled spectra file, by name.

    A missing file is not fatal: the caller falls back to the AM1.5 workbook
    that shipped before this existed, so an old install keeps working.
    """
    path = Path(data_dir) / DATA_FILE
    if not path.exists():
        return {}
    columns: dict = {}
    with open(path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            columns.setdefault(row["spectrum"], ([], []))
            columns[row["spectrum"]][0].append(float(row["wavelength_nm"]))
            columns[row["spectrum"]][1].append(float(row["value"]))
    out = {}
    for name, (lam, val) in columns.items():
        order = np.argsort(np.asarray(lam, dtype=float))
        out[name] = Spectrum(name, np.asarray(lam, dtype=float)[order],
                             np.asarray(val, dtype=float)[order],
                             note=REFERENCES.get(name, ""))
    return out


def from_file(path) -> Spectrum:
    """
    A measured spectrum from a two-column text file: wavelength then irradiance.

    Deliberately forgiving about the separator and about header lines, because
    what comes off a spectroradiometer is whatever its software felt like
    writing, and deliberately strict about the result: two columns of finite
    numbers, wavelengths ascending, at least ten of them.

    The unit of the second column does not matter when the spectrum is going to
    be scaled to a lux or an irradiance, which for a measured lamp it always is.
    Only the shape survives that.
    """
    path = Path(path)
    # The shared reader (5.5). This used to turn every comma and semicolon into a
    # space and split, which reads the decimal-comma line "400,5;0,85" as (400, 5):
    # a Spanish or German export gave a spectrum of the wrong numbers that still
    # passed the ten-row check below.
    from .io_utils import import_xy_file
    try:
        raw_lam, raw_val = import_xy_file(str(path))
    except ValueError:
        raw_lam, raw_val = np.array([]), np.array([])
    ok = np.isfinite(raw_lam) & np.isfinite(raw_val)
    lam, val = raw_lam[ok].tolist(), raw_val[ok].tolist()
    if len(lam) < 10:
        raise ValueError(
            f"{path.name} gave only {len(lam)} usable rows. Two columns are "
            f"needed, wavelength in nm and spectral irradiance.")
    lam_a, val_a = np.asarray(lam, dtype=float), np.asarray(val, dtype=float)
    order = np.argsort(lam_a)
    lam_a, val_a = lam_a[order], val_a[order]
    keep = np.concatenate([[True], np.diff(lam_a) > 0])
    return Spectrum(path.stem, lam_a[keep], val_a[keep],
                    note=f"measured spectrum loaded from {path.name}, "
                         f"{int(keep.sum())} points over "
                         f"{lam_a[0]:.0f}-{lam_a[-1]:.0f} nm")


# The illuminances the 2026 indoor consensus asks for, and the one-sun value.
INDOOR_LUX = (50.0, 200.0, 1000.0)
ONE_SUN_W_M2 = 1000.0

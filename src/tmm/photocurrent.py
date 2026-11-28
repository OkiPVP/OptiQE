"""
AM1.5 solar spectrum loading and photocurrent (Jsc) integration.

Standard Jsc = q * integral( absorptance(lambda) * photon_flux(lambda) ) dlambda,
using the same physical constants defined in the notebook's Init section.
"""

from __future__ import annotations

import numpy as np
import xlrd

H_PLANCK = 6.62607015e-34   # J*s
C_LIGHT = 2.99792458e8      # m/s
Q_ELECTRON = 1.602176634e-19  # C


def load_am15(xls_path: str) -> tuple[np.ndarray, np.ndarray]:
    """Returns (wavelength_nm, irradiance_mW_cm2_nm) from a standard 2-column AM1.5 file."""
    wb = xlrd.open_workbook(xls_path)
    ws = wb.sheet_by_index(0)
    rows = [ws.row_values(r) for r in range(1, ws.nrows) if ws.row_values(r)[0] not in ("", None)]
    wavelength = np.array([r[0] for r in rows], dtype=float)
    irradiance = np.array([r[1] for r in rows], dtype=float)
    return wavelength, irradiance


def photon_flux(wavelength_nm: np.ndarray, irradiance_mW_cm2_nm: np.ndarray) -> np.ndarray:
    """Photon flux, photons / (s * cm^2 * nm), from spectral irradiance."""
    irradiance_W_cm2_nm = irradiance_mW_cm2_nm * 1e-3
    photon_energy_J = H_PLANCK * C_LIGHT / (wavelength_nm * 1e-9)
    return irradiance_W_cm2_nm / photon_energy_J


def flux_on_grid(source_wavelength_nm, source_irradiance, target_wavelengths_nm) -> np.ndarray:
    """
    Photon flux interpolated onto an arbitrary wavelength grid (nm).

    Zero outside the source's own range rather than held at its edge value,
    which is what np.interp does by default. It matters as soon as the spectrum
    can be something other than AM1.5G: that one runs 280 to 4000 nm and no
    analysis here reaches past it, but a lamp measured over 380 to 780 nm is
    routinely narrower than the computation range, and clamping would carry its
    last measured value flat across every wavelength beyond it and invent a
    photocurrent out of light nobody measured.

    Zero is the right answer for a lamp, which emits nothing outside its band.
    Where it is not the right answer, because the spectrum was simply truncated,
    the Consistency tab says so instead of the number quietly changing.
    """
    flux_native = photon_flux(source_wavelength_nm, source_irradiance)
    return np.interp(target_wavelengths_nm, source_wavelength_nm, flux_native,
                     left=0.0, right=0.0)


def jsc_mA_cm2(absorbance: np.ndarray, flux: np.ndarray, lam_nm: np.ndarray) -> float:
    """Integrated photocurrent, mA/cm^2, via trapezoidal integration over lam_nm."""
    integrand = absorbance * flux
    charge_A_cm2 = Q_ELECTRON * np.trapz(integrand, lam_nm)
    return charge_A_cm2 * 1e3

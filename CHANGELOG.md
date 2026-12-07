# Changelog

Changes per version, newest first.

## 0.9 - 2026-12-07  ·  first public version

First public release of OptiQE, published with the SoftwareX manuscript that
describes it. Earlier builds were shared only among the authors and are not
listed here.

- Transfer matrix optics of the full layer stack (coherent, incoherent and rough
  layers), thickness fits to measured reflectance and transmittance, and the
  absorbed fraction of the active layer.
- Charge collection analysis after Taretto et al. (Adv. Energy Mater. 15 (2025)
  e04734): f_C(0) with its statistical and window (systematic) uncertainty,
  f_C'(0), the Urbach energy and analytical f_C(x) models.
- A consistency panel of up to 26 tests that reports where the optical model
  contradicts the measurement.
- A library of 685 optical constant datasets, each with its source and DOI, a
  Kramers-Kronig grade and a sub-gap grade.
- Photocurrents under AM1.5G, AM0 or a measured lamp spectrum, set in W/m² or lux.
- Manuals and interface in English, Spanish and Mandarin Chinese.

The validation scripts that need the measured devices of the manuscript, which
are not distributed, read them from the folder named by the environment variable
`OPTIQE_DEVICE_DATA` and skip those checks, saying so, when it is not set. The
checks that need the frozen survey workbook (`paper/survey_workbook_5.4.6.xlsx`,
not distributed) skip the same way.

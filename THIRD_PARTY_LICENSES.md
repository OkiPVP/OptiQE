# Third party components

OptiQE itself is MIT licensed. See `LICENSE.txt`. The distributed executable
bundles the libraries below, each under its own terms. Versions are those of the
build this file ships with; `tools/stamp_build.py` records the exact build.

| Component | Version | Licence | Notes |
|---|---|---|---|
| PySide6 (Qt for Python) | 6.11.2 | LGPL v3, or GPL v2/v3 | The user interface. See the section below. |
| shiboken6 | 6.11.2 | LGPL v3, or GPL v2/v3 | Binding generator runtime, part of PySide6. |
| NumPy | 2.3.3 | BSD 3-Clause | |
| SciPy | 1.16.3 | BSD 3-Clause | |
| Matplotlib | 3.10.7 | Matplotlib licence, a BSD-style PSF-derived licence | |
| openpyxl | 3.1.5 | MIT | |
| xlrd | 2.0.2 | BSD | Reads the older `.xls` workbooks. |
| PyInstaller | 6.21.0 | GPL v2 or later, with the bootloader exception | Build tool only. The exception exists precisely so that a program packaged with it is not forced to be GPL, and PyInstaller is not part of the running program. |

## Qt and the LGPL, which is the one with conditions

The interface is built on Qt, reached through PySide6, The Qt Company's own
Python binding. Both are used under the **LGPL v3**.

The LGPL asks two things of anyone who ships a program containing it, and both
are met here.

**Say that you used it, and say under what terms.** That is this file, and the
notice on the About tab inside the application.

**Let the user replace it.** Someone who wants to run OptiQE against their own
build of Qt has to be able to. The complete source of OptiQE is published under
the MIT licence, which permits recombination and relinking without restriction,
so anyone can install a different PySide6 and rebuild with `build_v5.spec`. The
source of Qt and PySide6 is published by The Qt Company at
<https://download.qt.io/> and <https://code.qt.io/>.

This is the reason OptiQE moved from PyQt6 to PySide6 in version 4.52. They are
two bindings to the same Qt. Qt was always LGPL; PyQt6 is published by Riverbank
Computing under GPL v3 only, and a GPL v3 component pulls the whole distributed
program under GPL v3 with it, which would have prevented an MIT licence on this
code. Nothing about the interface changed, because it is the same Qt underneath.

The authors are not lawyers, and this file records the reasoning rather than
legal advice. If your institution needs a formal opinion before redistributing
the binary, this is the section to hand over.

## The optical constant workbook is not covered here

`nk_data.xlsx` is data rather than code and travels under its own terms, which
differ column by column. Some columns are public domain, some are digitised from
published figures, and some came from sources that do not permit redistribution
at all. Every column carries its provenance, visible in the Sources dialog inside
the application. Check a column's terms before passing it on.

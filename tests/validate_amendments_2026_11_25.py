"""
Herman's amendments of 2026-11-25:
  1. IQE tab: no "Interpolate x2" button; long tooltips render as rich text (no
     literal "&#x27;"); the Align button says why it is off; A_act a subscript;
  2. combo boxes draw fC and Tf with real subscripts, the item text stays plain;
  4. About: authors, affiliations, Williams Foundation, a trimmed report; the
     manual shown a section at a time with a contents list;
  5. the toolbar shows only the material count; group-box titles get room at
     the Large text size;
  6. Basic and Advanced modes.

    python tests/validate_amendments_2026_11_25.py
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("OPTIQE_SETTINGS_SCOPE", "suite")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

_fail = []


def check(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name:<72s} {detail}")
    if not ok:
        _fail.append(name)


from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

app = QApplication.instance() or QApplication(sys.argv)
for _name in ("information", "warning", "critical"):
    setattr(QMessageBox, _name, staticmethod(lambda *a, **k: None))
QMessageBox.question = staticmethod(lambda *a, **k: QMessageBox.StandardButton.No)

from gui import notation  # noqa: E402
from gui.main_window import MainWindow  # noqa: E402

w = MainWindow()
w.resize(1600, 950)
w.show()
app.processEvents()

print("\n=== 1. IQE tab ===\n")
ct = w.collection_tab
from PySide6.QtWidgets import QPushButton  # noqa: E402
labels = [b.text() for b in ct.findChildren(QPushButton)]
check("no Interpolate x2 button", not any("Interpolate" in t for t in labels))
check("the refine logic stays for old sessions", hasattr(ct, "toggle_refine"))
html = notation.tip_html("the model's own value")
check("a tooltip with an apostrophe is rich text, so the entity renders",
      html.startswith("<qt>") and "&#x27;" in html, html)
check("A_act is a subscript in rich text",
      "A<sub>act</sub>" in notation.richify_markup("A_act"))
check("and in matplotlib text", "$A_{act}$" in notation.mathify("A_act"))
w.open_example()
app.processEvents()
tip = ct.align_btn.toolTip()
check("the Align button carries a tooltip", bool(tip.strip()), tip[:70])

print("\n=== 2. Rich combo boxes keep plain item text ===\n")
from gui.rich_combo import RichComboBox, needs_rich  # noqa: E402
check("the IQE method combo is rich", isinstance(ct.method_combo, RichComboBox))
check("its text stays plain for sessions and tests",
      "<" not in ct.method_combo.currentText(), ct.method_combo.currentText())
check("Tf is recognized as needing a subscript", needs_rich("EQE / Tf"))
fc = w.fc_tab
check("the fC(x) model combo is rich", isinstance(fc.model_combo, RichComboBox))

print("\n=== 4. About and Help ===\n")
from gui.about_tab import FUNDING_ACKNOWLEDGMENT, INSTITUTIONS  # noqa: E402
check("Williams Foundation in the acknowledgment",
      FUNDING_ACKNOWLEDGMENT.endswith(
          "supported by the Williams Foundation through the Argentinian fellowship 2026."))
check("and among the institutions", any(base == "fundacion_williams"
                                         for _, base, _, _ in INSTITUTIONS))
check("its logo is bundled", (ROOT / "data" / "logos" / "fundacion_williams.png").exists())
from PySide6.QtWidgets import QLabel  # noqa: E402
about_text = " ".join(lbl.text() for lbl in w.about_tab.findChildren(QLabel))
check("Herman as Dr. Dr.-Ing.", "Dr. Dr.-Ing. Herman Heffner" in about_text)
check("with TU Dresden and IFW Dresden",
      "(TU Dresden)" in about_text and "(IFW Dresden)" in about_text)
check("Kurt with PROBIEN-CONICET", "PROBIEN-CONICET" in about_text)
report = "\n".join(w.about_tab.report_lines())
for gone in ("Qt:", "Running from source:", "Running frozen from:", " logo:", "Executable:", "Theme:"):
    check(f"the report has no {gone!r} line", gone not in report)
for kept in ("NumPy", "SciPy", "Matplotlib", "Build"):
    check(f"the report keeps {kept}", kept in report)

from gui.help_tab import split_sections  # noqa: E402
for name in ("DOCUMENTATION.md", "DOCUMENTATION.es.md", "DOCUMENTATION.zh.md"):
    text = (ROOT / name).read_text(encoding="utf-8")
    parts = split_sections(text)
    check(f"{name}: sections rejoin to the whole manual",
          "".join(b for _, b, _ in parts) == text, f"{len(parts)} sections")
counts = [len(split_sections((ROOT / n).read_text(encoding="utf-8")))
          for n in ("DOCUMENTATION.md", "DOCUMENTATION.es.md", "DOCUMENTATION.zh.md")]
check("the three manuals have the same number of sections", len(set(counts)) == 1, str(counts))
h = w.help_tab
h.ensure_rendered()
check("the manual has a contents list", h.contents is not None
      and h.contents.topLevelItemCount() == len(h._sections))
check("one section on screen, not the whole manual",
      len(h.view.toPlainText()) < 0.5 * len(h._text))
h.show_section(2)
app.processEvents()
check("a section can be picked", h._current == 2
      and h.contents.currentItem() is h.contents.topLevelItem(2))
check("the Previous button is live there", h.prev_btn.isEnabled())

print("\n=== 5. Toolbar and Large text ===\n")
label = w.materials_label.text()
check("the database label is the count only",
      label.startswith(f"{len(w.db.names)} ") and "/" not in label, label)
from gui.theme import build_stylesheet  # noqa: E402
import inspect  # noqa: E402
src = inspect.getsource(build_stylesheet)
check("the group-box title band scales with text size", "box_top" in src)
from gui.sweep_tab import LayerRangeBox  # noqa: E402
_rb = LayerRangeBox("x")
_rb._apply_range_for_value(10.0)
check("a 10 nm layer's default sweep step is a round 0.5 nm, not 0.417",
      _rb.step_spin.text() == "0.5", _rb.step_spin.text())

print("\n=== 6. Basic and Advanced modes ===\n")
check("a test run starts in Advanced", not w.is_basic_mode())
check("the switch shows it", w.advanced_btn.isChecked() and not w.basic_btn.isChecked())
check("nothing advanced in use on the example", w.advanced_in_use() == [],
      str(w.advanced_in_use()))
w.set_basic_mode(True, ask=False)
app.processEvents()
visible = [w.tabs.tabText(i) or "fC" for i in range(w.tabs.count()) if w.tabs.isTabVisible(i)]
check("Basic hides the fC(x) and Consistency tabs",
      not w.tabs.isTabVisible(w.tabs.indexOf(w.fc_tab))
      and not w.tabs.isTabVisible(w.tabs.indexOf(w.checks_tab)), str(visible))
check("and the Fit R / T sub-tab and Changelog",
      not w.stack_tabs.isTabVisible(w.stack_tabs.indexOf(w.fit_page))
      and not w.help_tabs.isTabVisible(w.help_tabs.indexOf(w.changelog_tab)))
check("and the toolbar's expert actions",
      not any(a.isVisible() for a in (w.act_publication, w.act_materials, w.act_nk)))
from gui.stack_editor import COL_INCOH, COL_ROUGH, COL_SPREAD  # noqa: E402
check("the stack table drops its advanced columns",
      all(w.editor.table.isColumnHidden(c) for c in (COL_INCOH, COL_ROUGH, COL_SPREAD)))
check("the IQE tab drops errors, method and fit windows",
      not ct.fit_box.isVisible() and not ct._method_holder.isVisible()
      and not ct._error_row_holder.isVisible())
check("Run analysis stays", ct.findChild(QPushButton) is not None)
hidden_cols = sum(ct.table.isColumnHidden(i) for i in range(ct.table.columnCount()))
check("the results table keeps the first-reading columns",
      0 < hidden_cols < ct.table.columnCount(), f"{hidden_cols} hidden")
check("no value was changed by hiding", w.advanced_in_use() == [])

# a hidden setting in use: opening work that needs it goes back to Advanced
ct.shade_spin.setValue(20.0)
check("a changed hidden setting is reported", any("A_par/A_act" in s for s in w.advanced_in_use()))
w._leave_basic_if_needed("The test")
check("and the window returns to Advanced to show it", not w.is_basic_mode())
ct.reset_advanced()
check("reset puts it back", abs(ct.shade_spin.value() - 10.0) < 1e-9
      and w.advanced_in_use() == [])

w.set_basic_mode(True, ask=False)
w.tabs.setCurrentWidget(w.collection_tab)
w.set_basic_mode(False, ask=False)
check("Advanced brings every tab back",
      all(w.tabs.isTabVisible(i) for i in range(w.tabs.count())))
check("and the columns", not w.editor.table.isColumnHidden(COL_INCOH))
check("the mode is remembered", w.settings.value(w.MODE_KEY) == "advanced")
w.set_basic_mode(True, ask=False)
w.tabs.setCurrentIndex(w.tabs.indexOf(w.collection_tab))
check("the IQE tab is reachable in Basic", w.tabs.currentWidget() is w.collection_tab)
w.set_basic_mode(False, ask=False)

print()
if _fail:
    print(f"{len(_fail)} FAILED:")
    for name in _fail:
        print("   ", name)
    sys.exit(1)
print("all passed")

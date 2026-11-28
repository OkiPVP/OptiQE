"""
Validation of the interaction fixes on the IQE tab.

These are the defects a test suite normally never sees, because they are about
what a widget does with an event rather than about what a function returns. They
were all reported from actually using the application, so each one gets a check
that reproduces the gesture.

  Scrolling the page must not edit anything it passes over, and must not stop
  when the cursor happens to be over a spin box, a combo or a plot.

  The result table must render its symbols with real subscripts and its numbers
  to a fixed number of decimals.

  The plots must carry a zoom tool, and the run action must be visually distinct
  from the half-dozen buttons around it.

Usage:
    python tests/validate_interaction.py
"""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QWheelEvent
from PySide6.QtWidgets import (QApplication, QLabel, QScrollArea, QVBoxLayout,
                             QWidget)

from gui.notation import fmt_value
from gui.scroll_guard import install_scroll_guard, install_spin_symbols
from gui.theme import apply_theme

_passes = 0
_failures = []


def check(label, ok, detail=""):
    global _passes
    if ok:
        _passes += 1
        print(f"  PASS  {label:<58s} {detail}")
    else:
        _failures.append(label)
        print(f"  FAIL  {label:<58s} {detail}")


def wheel_over(widget, dy=-120):
    """A wheel event as the window system would deliver it over `widget`."""
    return QWheelEvent(
        QPointF(5, 5), widget.mapToGlobal(QPoint(5, 5)).toPointF(),
        QPoint(0, dy), QPoint(0, dy), Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False)


def main():
    app = QApplication.instance() or QApplication(sys.argv)
    install_scroll_guard(app)
    install_spin_symbols(app)
    apply_theme(app, "light")

    from gui.main_window import MainWindow

    window = MainWindow(screen_scale=0.85, screen_w=1700, screen_h=1000)

    window.editor.load_reference_stack()  # new windows start with Air alone (2026-11-20)
    window.show()
    app.processEvents()
    tab = window.collection_tab
    window.tabs.setCurrentWidget(tab)
    app.processEvents()

    area = tab.findChild(QScrollArea)
    bar = area.verticalScrollBar()

    print("\n=== 1. The wheel scrolls the page, whatever it is over ===\n")
    check("the page is long enough to scroll at all", bar.maximum() > 0,
          f"range 0 to {bar.maximum()}")

    # Every kind of widget that eats a wheel event by default, including one that
    # already has focus, which used to be exempt and was the reported symptom.
    targets = [
        ("a fit-bound spin box", tab.layer_rows[0].min_spin),
        ("a roughness spin box", tab.sigma_spin),
        ("a combo box", tab.method_combo),
        ("the plot canvas", tab.plot.canvas),
    ]
    for label, widget in targets:
        before_value = widget.value() if hasattr(widget, "value") else None
        before_index = widget.currentIndex() if hasattr(widget, "currentIndex") else None
        bar.setValue(0)
        app.processEvents()
        app.sendEvent(widget, wheel_over(widget))
        app.processEvents()
        scrolled = bar.value() > 0
        unchanged = True
        if before_value is not None:
            unchanged = widget.value() == before_value
        if before_index is not None:
            unchanged = widget.currentIndex() == before_index
        check(f"the wheel over {label} scrolls the page", scrolled,
              f"scrollbar 0 -> {bar.value()}")
        if before_value is not None or before_index is not None:
            check(f"the wheel over {label} changes nothing", unchanged)

    # The exemption that used to exist: a widget the user had clicked kept normal
    # wheel behavior, so the page stopped dead there.
    spin = tab.layer_rows[0].min_spin
    spin.setFocus()
    app.processEvents()
    before = spin.value()
    bar.setValue(0)
    app.sendEvent(spin, wheel_over(spin))
    app.processEvents()
    check("a focused spin box is no longer an exception",
          bar.value() > 0 and spin.value() == before,
          f"scrollbar {bar.value()}, value unchanged {spin.value() == before}")

    # Rows rebuilt after the stack changes are created long after the tab ran
    # harden_focus on itself, so they have to be hardened as they are made.
    tab.refresh_stack()
    app.processEvents()
    policies = {row.min_spin.focusPolicy() for row in tab.layer_rows}
    check("rebuilt layer rows are hardened too",
          policies == {Qt.FocusPolicy.StrongFocus}, str(policies))

    print("\n=== 2. Numbers are written one way ===\n")
    cases = [
        (0.9110783, "0.911"), (635.8492, "635.849"), (-7.3650e-05, "-7.365e-05"),
        (0.0, "0"), (float("nan"), "-"), (1.5e7, "1.500e+07"), (600.0, "600"),
        ("GREEN", "GREEN"),
    ]
    for value, expected in cases:
        got = fmt_value(value)
        check(f"{value!r} renders as {expected!r}", got == expected, f"got {got!r}")

    print("\n=== 3. The result table reads like the rest of the interface ===\n")
    header = tab.table.horizontalHeader()
    check("the summary table has a rich-text header",
          type(header).__name__.endswith("RichHeaderView"), type(header).__name__)
    check("its cells go through the rich-text delegate",
          hasattr(tab.table, "_rich_delegate"))
    from gui.collection_tab import SUMMARY_COLUMNS, SUMMARY_HEADERS
    labels = [tab.table.horizontalHeaderItem(i).text()
              for i in range(tab.table.columnCount())]
    check("the visible header is the abbreviated form",
          labels == [SUMMARY_HEADERS[k][0] for k in SUMMARY_COLUMNS])
    check("every column explains itself in a tooltip",
          all(tab.table.horizontalHeaderItem(i).toolTip()
              for i in range(tab.table.columnCount())))
    # The export keys are what a saved CSV is headed with, so they must not follow
    # the abbreviation.
    check("the export keys still carry the full names",
          "fC(0) vs α⁻¹" in SUMMARY_COLUMNS
          and "fC'(0) vs α⁻¹ (nm⁻¹)" in SUMMARY_COLUMNS)

    # Both abscissae are reported, and adjacent, so the comparison is one glance
    check("fC(0) is reported against both abscissae",
          "fC(0) vs α⁻¹" in SUMMARY_COLUMNS and "fC(0) vs ⟨x⟩" in SUMMARY_COLUMNS)
    check("so is fC'(0)",
          "fC'(0) vs α⁻¹ (nm⁻¹)" in SUMMARY_COLUMNS
          and "fC'(0) vs ⟨x⟩ (nm⁻¹)" in SUMMARY_COLUMNS)
    check("the two fC(0) columns are next to each other",
          SUMMARY_COLUMNS.index("fC(0) vs ⟨x⟩")
          == SUMMARY_COLUMNS.index("fC(0) vs α⁻¹") + 1)

    # Values are centered, which is done once in the delegate rather than at every
    # site that fills a table
    from PySide6.QtWidgets import QStyleOptionViewItem
    opt = QStyleOptionViewItem()
    tab.table._rich_delegate.initStyleOption(opt, tab.table.model().index(0, 0))
    check("cells are centered by the delegate",
          bool(opt.displayAlignment & Qt.AlignmentFlag.AlignHCenter))

    # Every symbol in a header has to survive the rich-text pass. A_par was the
    # one still rendering flat after two earlier rounds of subscript fixes.
    from gui.notation import richify
    for plain, expected in (("mean A_par", "A<sub>par</sub>"),
                            ("fC(0) vs α⁻¹", "f<sub>C</sub>"),
                            ("Eg,PV (eV)", "E<sub>g,PV</sub>")):
        check(f"{plain!r} renders its subscript", expected in richify(plain),
              richify(plain))
    check("a column with no symbol is left alone",
          richify("Thickness (nm)") == "Thickness (nm)")

    print("\n=== 4. The controls the report asked for ===\n")
    check("the run button is styled as the run action",
          tab.run_btn.property("run") == "true")
    check("nothing else on the tab claims that style",
          sum(1 for b in tab.findChildren(type(tab.run_btn))
              if b.property("run") == "true") == 1)

    tools = [a.text() for a in tab.plot.toolbar.actions() if a.isVisible() and a.text()]
    check("the plot carries a zoom tool", "Zoom" in tools, ", ".join(tools))
    check("and pan, home and save alongside it",
          {"Pan", "Home", "Save"} <= set(tools))
    check("matplotlib's own configuration dialogs are not offered",
          not ({"Subplots", "Customize"} & set(tools)))

    # The palette has to agree with the stylesheet or matplotlib draws its icons
    # in the wrong color. Checked by value rather than by looking at an icon.
    from PySide6.QtGui import QPalette
    bg = app.palette().color(QPalette.ColorRole.Window).value()
    check("the Qt palette matches the light stylesheet, so icons stay visible",
          bg >= 128, f"window color value {bg}")

    print("\n=== 4b. The wheel reaches the bottom of a tall page ===\n")
    #
    # A QTableWidget is itself a scroll area: it accepts a wheel event whether
    # or not it has anywhere to scroll, and it does not pass an unused one to
    # its parent. Every tall tab here has a table across the middle of it, so
    # the page stopped dead the moment the cursor crossed one and the plots
    # below stayed unreachable. Reported twice before it was found, because the
    # scroll RANGE was correct all along and only the delivery was not.
    from PySide6.QtWidgets import QTableWidget, QTableWidgetItem

    # already installed at the top of main(); this returns the same instance
    guard = install_scroll_guard(app)

    def _page_of(widget):
        parent = widget.parentWidget()
        while parent is not None:
            if isinstance(parent, QScrollArea):
                return parent
            parent = parent.parentWidget()
        return None

    def _spin(widget, ticks=6, dy=-120, fallback=False):
        """Send `ticks` wheel notches at `widget` through the guard."""
        for _ in range(ticks):
            centre = widget.rect().center()
            ev = QWheelEvent(QPointF(centre), QPointF(widget.mapToGlobal(centre)),
                             QPoint(0, 0), QPoint(0, dy), Qt.MouseButton.NoButton,
                             Qt.KeyboardModifier.NoModifier,
                             Qt.ScrollPhase.NoScrollPhase, False)
            if not guard.eventFilter(widget, ev) and fallback:
                QApplication.sendEvent(widget, ev)
            app.processEvents()

    window.tabs.setCurrentWidget(tab)
    app.processEvents()
    page = _page_of(tab.file_table)
    if page is not None:
        for name, widget in (("the measurements table", tab.file_table.viewport()),
                             ("the results table", tab.table.viewport()),
                             ("a plot canvas", tab.plot.canvas),
                             ("a combo box", tab.method_combo)):
            bar = page.verticalScrollBar()
            bar.setValue(0)
            _spin(widget)
            check(f"the wheel scrolls the page over {name}",
                  bar.value() > 0, f"page reached {bar.value()}")

    # The other half of the rule: a table with more rows than it can show still
    # scrolls itself first, and only hands over at its own end. Built here
    # rather than found on a tab, because none of the bundled tables overflow.
    holder = QScrollArea()
    holder.setWidgetResizable(True)
    body = QWidget()
    body_layout = QVBoxLayout(body)
    deep = QTableWidget(60, 2)
    for row in range(60):
        deep.setItem(row, 0, QTableWidgetItem(f"row {row}"))
    deep.setFixedHeight(120)
    body_layout.addWidget(deep)
    for i in range(40):
        body_layout.addWidget(QLabel(f"filler {i}"))
    holder.setWidget(body)
    holder.resize(400, 300)
    holder.show()
    app.processEvents()

    inner_bar, outer_bar = deep.verticalScrollBar(), holder.verticalScrollBar()
    _spin(deep.viewport(), ticks=5, fallback=True)
    check("a table with rows left scrolls itself, not the page",
          inner_bar.value() > 0 and outer_bar.value() == 0,
          f"table {inner_bar.value()}/{inner_bar.maximum()}, page {outer_bar.value()}")
    inner_bar.setValue(inner_bar.maximum())
    app.processEvents()
    _spin(deep.viewport(), ticks=5, fallback=True)
    check("and hands the wheel to the page once it reaches its end",
          outer_bar.value() > 0,
          f"table {inner_bar.value()}/{inner_bar.maximum()}, page {outer_bar.value()}")
    holder.close()
    holder.deleteLater()
    app.processEvents()

    print("\n=== 5. Where the settings sit ===\n")
    boxes = {}
    from PySide6.QtWidgets import QGroupBox
    for box in tab.findChildren(QGroupBox):
        if box.title():
            boxes[box.title()] = box
    for title in ("Measurements", "Optical model", "Bandgap"):
        check(f"{title!r} is present", title in boxes)
    check("'Measured transmittance' is gone, folded into the optical model",
          "Measured transmittance" not in boxes,
          ", ".join(sorted(boxes)))
    check("and the choice it carried survives as a source selector, "
          "opaque still first so the default did not move",
          [tab.t_mode_combo.itemData(i) for i in range(tab.t_mode_combo.count())]
          == ["opaque", "model"],
          [tab.t_mode_combo.itemText(i) for i in range(tab.t_mode_combo.count())])

    # Roughness and layer thickness are degenerate against a reflectance, so
    # they belong on one reading path: since 5.8 the roughness section sits in
    # the same box as the layer checklist, under its rows, with sigma and Lc on
    # one line and the interface drop-down wide enough for its longest label.
    box = tab.layers_box
    inside = all(box.isAncestorOf(w) for w in (
        tab.rough_check, tab.interface_combo, tab.sigma_spin, tab.lc_spin))
    check("the roughness controls are inside the layers-to-fit box", inside)
    first_row = tab.layer_rows[0] if tab.layer_rows else None
    if first_row is not None:
        check("the roughness section sits under the layer rows",
              tab.rough_check.mapTo(box, tab.rough_check.rect().topLeft()).y()
              > first_row.mapTo(box, first_row.rect().topLeft()).y())
    check("sigma and Lc share one line",
          abs(tab.sigma_spin.mapTo(box, tab.sigma_spin.rect().center()).y()
              - tab.lc_spin.mapTo(box, tab.lc_spin.rect().center()).y()) <= 2)
    longest = max((tab.interface_combo.fontMetrics().horizontalAdvance(
        tab.interface_combo.itemText(i)) for i in range(tab.interface_combo.count())),
        default=0)
    check("the interface drop-down is wide enough for its longest label",
          tab.interface_combo.width() >= min(longest, 520) * 0.9 or longest == 0,
          f"width {tab.interface_combo.width()}, longest label {longest}")
    check("the wavelength range fields come before the layers to fit",
          tab.lam_min_spin.mapTo(tab, tab.lam_min_spin.rect().topLeft()).y()
          < box.mapTo(tab, box.rect().topLeft()).y())

    # The reflectance-column picker governs .log files only, and nothing is
    # loaded here, so it must not be live.
    check("the reflectance-column picker is off with no .log loaded",
          not tab.r_column_combo.isEnabled(),
          "enabled" if tab.r_column_combo.isEnabled() else "disabled, as it should be")

    # One geometry selector per measured quantity, both beside the buttons that
    # load them rather than under the column picker.
    check("R and T each declare how they were measured",
          bool(tab.r_geometry_combo.currentData()) and bool(tab.t_geometry_combo.currentData()),
          "both default to hemispherical")
    files_box = boxes.get("Measurements")
    if files_box is not None:
        check("the geometry selectors live with the measurements",
              files_box.isAncestorOf(tab.r_geometry_combo)
              and files_box.isAncestorOf(tab.t_geometry_combo))
        check("and the measurements panel carries a preview of what was loaded",
              files_box.isAncestorOf(tab.preview_plot)
              and tab.preview_plot.x() > tab.file_table.x(),
              f"table at x{tab.file_table.x()}, preview at x{tab.preview_plot.x()}")

    # The two headers that were wrong in opposite directions.
    from gui.collection_tab import SUMMARY_COLUMNS, SUMMARY_HEADERS
    slope_headers = [SUMMARY_HEADERS[k][0] for k in SUMMARY_COLUMNS if k.startswith("fC'(0)")]
    check("the slope columns carry their unit",
          all("nm\u207b\u00b9" in h for h in slope_headers), " / ".join(slope_headers))
    mean_header = SUMMARY_HEADERS["Average fC"][0]
    check("and the average collection efficiency carries none",
          "nm" not in mean_header, mean_header)
    # The header alone was checked here until 5.2, and it passed throughout the
    # period when the column under it held the weak-absorption slope, which is a
    # length. A label test that does not look at the value cannot see that, so
    # the value is checked here too, against a case where the two differ.
    from tmm.collection import DeviceResult, WeakFit
    import numpy as _np
    probe = DeviceResult(label="probe", wavelength_nm=_np.array([600.0]),
                         eqe=_np.array([0.8]), Tf=_np.array([0.9]),
                         iqe=_np.array([0.9]), alpha_cm1=_np.array([1e4]),
                         thickness_nm=500.0)
    probe.weak = WeakFit(slope_nm=450.0, mean_fc=0.9)
    row = probe.summary_row()
    check("and the value under it is dimensionless, not the slope",
          row["Average fC"] == 0.9 and row["Weak-fit slope (nm)"] == 450.0,
          f"⟨fC⟩ {row['Average fC']}, slope {row['Weak-fit slope (nm)']} nm")

    window.close()
    window.deleteLater()
    app.processEvents()

    print()
    if _failures:
        print(f"{len(_failures)} CHECK(S) FAILED: " + ", ".join(_failures))
        return 1
    print(f"ALL {_passes} CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

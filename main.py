import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication

from gui.main_window import MainWindow
from gui.scroll_guard import install_scroll_guard, install_spin_symbols
from gui.theme import apply_theme

# The QApplication is held here rather than in a local. A local is destroyed when
# its frame unwinds, which for sys.exit() means the application object can be
# freed while widgets still reference it, and Qt then faults during teardown. It
# showed up as an access violation on exit from --selftest when launched with no
# console, after all the work had completed and the report had been written.
_APP = None


def selftest() -> int:
    """
    Start the application, exercise it, and exit with a status. No dialogs.

    Run as `OptiQE-<version>.exe --selftest`. This exists because testing the
    source tree does not test the executable, and the difference is where the
    interesting failures live: a missing hidden import, a data file that was not
    bundled, a Qt plugin left out, or a build flag that breaks a dependency. One
    such flag shipped a build that died on `import numpy` before the first window
    appeared, and every test at the time passed, because every test ran against
    the source.

    The window is built, a stack is computed, every tab is realized and the
    consistency checks are run. Because the packaged application has no console,
    the result is written to selftest_report.txt beside the executable as well as
    returned as the exit status, so it can be read either way.
    """
    global _APP
    lines = []
    ok = True
    try:
        app = _APP = QApplication(sys.argv)
        install_scroll_guard(app)
        install_spin_symbols(app)
        apply_theme(app, "light")

        from tmm.provenance import build_line, integrity_summary
        from tmm.version import __version__

        lines.append(f"version {__version__}")
        lines.append(build_line())
        lines.append(f"integrity: {integrity_summary()[1]}")

        window = MainWindow(screen_scale=0.8, screen_w=1600, screen_h=900)
        window.show()
        app.processEvents()

        # A new window holds Air alone since 5.16 and Compute refuses it, so the
        # check loads the former default stack, as the test suite does.
        window.editor.load_reference_stack()
        app.processEvents()
        window.compute()
        app.processEvents()
        result = window.last_result
        if result is None:
            raise RuntimeError("Compute returned no result on the reference stack")
        lines.append(f"computed {len(result.lam)} wavelengths, "
                     f"worst energy error {abs(result.echeck - 1).max() * 100:.3f}%")

        for index in range(window.tabs.count()):
            window.tabs.setCurrentIndex(index)
            app.processEvents()
        lines.append(f"{window.tabs.count()} tabs realized")

        # The interface catalogs are JSON, so nothing collects them on their
        # own and a frozen build with the spec entry missing would offer English
        # and say nothing about it. Switching into each language here is the
        # only place that failure becomes visible before a user finds it.
        from gui import i18n

        offered = i18n.available()
        translated = []
        for code in offered:
            if code == "en":
                continue
            window.language_combo.setCurrentIndex(
                window.language_combo.findData(code))
            app.processEvents()
            title = window.tabs.tabText(0)
            translated.append(f"{code}:{title}")
        window.language_combo.setCurrentIndex(window.language_combo.findData("en"))
        app.processEvents()
        lines.append(f"languages: {', '.join(offered)}"
                     + (f" ({', '.join(translated)})" if translated else ""))
        if len(offered) < 2:
            ok = False
            lines.append("FAIL: no interface catalog was bundled, so the "
                         "language menu offers English only")

        # The manual is a separate file per language and is resolved by name, so
        # a missing one is silent: the tab falls back to English and says so.
        # That is the intended behaviour, but a bundled manual that no longer
        # renders is not, and only rendering each one finds it.
        from gui import help_tab, markdown_render
        manuals = []
        for code in offered:
            i18n.set_language(code)
            names = help_tab._language_names(help_tab.DOC_FILENAME)
            found = next((q for q in (help_tab._find_markdown(n) for n in names)
                          if q is not None), None)
            if found is None:
                ok = False
                manuals.append(f"{code}: MISSING")
                continue
            text = found.read_text(encoding="utf-8")
            state = "translated" if found.name != help_tab.DOC_FILENAME else "English"
            try:
                markdown_render.to_html(text)
            except Exception as exc:
                ok = False
                manuals.append(f"{code}: FAILED to render ({exc})")
                continue
            manuals.append(f"{code} {state} {len(text.split())} words")
        i18n.set_language("en")
        lines.append("manuals: " + "; ".join(manuals))
        quick = []
        for code in offered:
            i18n.set_language(code)
            names = help_tab._language_names(help_tab.QUICKSTART_FILENAME)
            found = next((q for q in (help_tab._find_markdown(n) for n in names)
                          if q is not None), None)
            if found is None:
                ok = False
                quick.append(f"{code}: MISSING")
                continue
            text = found.read_text(encoding="utf-8")
            state = ("translated" if found.name != help_tab.QUICKSTART_FILENAME
                     else "English")
            try:
                markdown_render.to_html(text)
            except Exception as exc:
                ok = False
                quick.append(f"{code}: FAILED to render ({exc})")
                continue
            quick.append(f"{code} {state} {len(text.split())} words")
        i18n.set_language("en")
        lines.append("quick start: " + "; ".join(quick))

        # The publication report (5.4.7) needs python-docx and its template
        # files, which only a frozen build can leave out. Writing one is the
        # only way to find out before a user does.
        import tempfile
        from pathlib import Path as _Path
        from gui.publication_dialog import PublicationDialog
        try:
            with tempfile.TemporaryDirectory() as tmp:
                dialog = PublicationDialog(window)
                written = dialog.write(str(_Path(tmp) / "selftest_report.docx"))
                dialog.close()
                sizes = ", ".join(f"{p.suffix} {p.stat().st_size // 1024} kB"
                                  for p in written)
            lines.append(f"publication report: {sizes}")
        except Exception as exc:
            ok = False
            lines.append(f"FAIL: publication report could not be written ({exc})")


        window.checks_tab.run_checks()
        app.processEvents()
        counts = window.checks_tab.report.counts()
        lines.append(f"consistency checks: {counts}")
        # A failing check here is the build telling on itself. The 4.62 build
        # shipped a CHANGELOG.md edited after its hash was taken, the integrity
        # check said so, and the selftest still passed because it only printed
        # the counts. Anything that fails on the bundled example is a build
        # fault, since the example is the one input known to be clean.
        if counts.get("fail"):
            ok = False
            for check in window.checks_tab.report.problems():
                if check.status == "fail":
                    lines.append(f"FAIL: {check.name}: {check.detail}")

        # the About tab is where the bundled logos and the environment report meet
        report = window.about_tab.report_lines()
        lines.append(f"about report: {len(report)} lines")
        for line in report:
            if "logo:" in line:
                lines.append(f"  {line}")
                if "not supplied" in line:
                    ok = False
                    lines.append("  FAIL: a bundled logo was not found")

        if not window.last_export_columns:
            ok = False
            lines.append("FAIL: no export columns were produced")
        else:
            lines.append(f"export columns: {len(window.last_export_columns)}")

        # Which optical constants the application is actually using.
        #
        # An nk_data.xlsx sitting beside the executable overrides the bundled
        # workbook, on purpose, so materials can be updated without a rebuild.
        # The cost is the same one the documentation files already had: a copy
        # left over from an earlier session keeps being used, silently, and
        # every number the application produces comes from it. A build shipping
        # 42 materials was found running on a 31-material file from three weeks
        # earlier, with none of the new materials and none of the provenance.
        #
        # Reported either way, and failed when the external file has FEWER
        # materials than the bundled one, which is the signature of a leftover
        # rather than a deliberate replacement.
        from gui.main_window import DATA_DIR as _DD, EXTERNAL_MATERIALS_FILENAME
        from gui.main_window import EXTERNAL_DIR as _ED

        _ext = _ED / EXTERNAL_MATERIALS_FILENAME
        lines.append(f"materials in use: {window.materials_path.name}, "
                     f"{len(window.db.names)} materials, "
                     f"{len(window.sources)} with provenance")
        if _ext.exists():
            try:
                from tmm.materials import MaterialDatabase as _MDB

                _bundled = _MDB(str(_DD / "nk_optical_constants.xlsx"))
                if len(window.db.names) < len(_bundled.names):
                    ok = False
                    lines.append(
                        f"FAIL: {_ext} overrides the bundled workbook and has "
                        f"fewer materials ({len(window.db.names)} against "
                        f"{len(_bundled.names)}). That is a leftover, not an "
                        f"update. Remove or refresh it.")
                else:
                    lines.append(f"external workbook in use, "
                                 f"{len(window.db.names)} materials")
            except Exception as _exc:
                lines.append(f"could not compare against the bundled workbook: {_exc}")

        # The n,k extraction, round tripped inside the packaged build.
        #
        # Realising the tab only proves it constructs. This builds R and T from a
        # known dielectric model at a known thickness and checks both come back,
        # which exercises the oscillator algebra, the transfer-matrix forward
        # model and scipy's least_squares together. The Tauc-Lorentz closed form
        # in particular is pure arithmetic over a wide dynamic range, and it is
        # the sort of thing a build flag or a stripped dependency can change
        # without anything failing to import.
        try:
            import numpy as _np

            from tmm.nk_extract import ExtractionConfig, extract_nk, forward
            from tmm.oscillator import DrudeTerm, OscillatorModel, TaucLorentzTerm

            _lam = _np.arange(340.0, 1001.0, 4.0)
            _truth = OscillatorModel(
                eps_inf=3.1,
                tauc_lorentz=[TaucLorentzTerm(95.0, 4.55, 1.05, 3.52)],
                drude=DrudeTerm(1.62, 0.16))
            _cfg = ExtractionConfig(thickness_nm=120.0,
                                    thickness_bounds=(90.0, 170.0),
                                    fit_range_nm=(340.0, 1000.0), n_draws=0)
            _R, _T = forward(_truth, 127.0, window.db, _cfg, _lam)
            _res = extract_nk(_lam, _R, _T, window.db, _cfg)
            _err = abs(_res.thickness_nm - 127.0)
            lines.append(f"n,k extraction round trip: d = {_res.thickness_nm:.3f} nm "
                         f"(true 127.000), R RMSE {100 * _res.r_rmse:.4f} pp")
            if _err > 0.5 or _res.r_rmse > 1e-3:
                ok = False
                lines.append("FAIL: the n,k extraction did not recover its own input")
        except Exception as _exc:
            ok = False
            lines.append(f"FAIL: n,k extraction round trip raised {_exc!r}")

        # Which documentation the application will actually show.
        #
        # A copy next to the executable overrides the bundled one, on purpose, so
        # a correction can ship without a rebuild. That override is also a way to
        # display the wrong document forever: the 4.1 build bundled the right
        # CHANGELOG.md and DOCUMENTATION.md, and the copies left in dist/ by the
        # 4.0 build overrode both. The repository was correct and the application
        # was not, with nothing to say so. Report the resolved path and its
        # version marker, and fail if an external copy is older than the build it
        # sits beside, which can only be a leftover.
        from gui.help_tab import CHANGELOG_FILENAME, DOC_FILENAME, _find_markdown

        for _name in (DOC_FILENAME, CHANGELOG_FILENAME):
            _path = _find_markdown(_name)
            if _path is None:
                ok = False
                lines.append(f"FAIL: {_name} not found by any route")
                continue
            _text = _path.read_text(encoding="utf-8", errors="replace")

            if not getattr(sys, "frozen", False):
                lines.append(f"{_name}: source tree, {len(_text)} chars")
                continue

            _beside = Path(sys.executable).resolve().parent / _name
            _bundled = Path(sys._MEIPASS) / _name
            if _path != _beside or not _bundled.exists():
                lines.append(f"{_name}: bundled copy, {len(_text)} chars")
                continue

            # An external copy is in use. Identical to the bundled one is the
            # normal case. Different is either a deliberate correction or a
            # leftover from an earlier build, and the modification time is what
            # separates the two: nothing written before the executable it sits
            # beside can be a correction to it.
            if _text == _bundled.read_text(encoding="utf-8", errors="replace"):
                lines.append(f"{_name}: external copy, identical to bundled")
            elif _beside.stat().st_mtime < Path(sys.executable).stat().st_mtime:
                ok = False
                lines.append(
                    f"FAIL: {_name} beside the executable is older than the build "
                    f"and differs from the bundled copy, so it is a leftover and "
                    f"the application is showing it instead. Delete or replace it.")
            else:
                lines.append(f"{_name}: external copy overriding the bundled one, "
                             f"newer than the build, treated as a correction")

        # Two code paths a user reaches only after loading their own EQE files,
        # which the selftest has none of, so they are driven here on synthetic
        # data instead. Both pull in machinery that a frozen build can silently
        # fail to carry: the window search needs scipy.stats for its F test, and
        # the propagation is a module the GUI imports but never calls until the
        # dialog is opened. A missing piece would otherwise surface for the user
        # in the middle of an analysis rather than here.
        import numpy as _np

        from tmm.fitutils import best_linear_window
        from tmm.uncertainty import OpticalUncertainty, propagate

        x = _np.linspace(120.0, 320.0, 40)
        win = best_linear_window(x, 0.95 - 2.5e-4 * x, min_points=8, slope_sign=-1)
        if win is None or not _np.isclose(win.intercept, 0.95, atol=1e-6):
            ok = False
            lines.append("FAIL: the fit-window search did not recover a known line")
        else:
            lines.append(f"window search: intercept {win.intercept:.6f} on a known "
                         f"line, resid_se {win.resid_se:.2e}")

        class _Fit:
            def __init__(self, scale):
                self.strong = type("S", (), {"fc0": 0.95, "fc_prime": -2.5e-4 * scale,
                                             "fc0_syst": 0.01})()
                self.thickness_nm = 600.0
                self.urbach = type("U", (), {"EU_eV": 0.021})()

        prop = propagate(lambda n, k, d: _Fit(float(_np.mean(k)) / 0.05),
                         _np.array([500.0, 600.0]),
                         (_np.array([500.0, 600.0]), _np.array([0.05, 0.05])),
                         _np.full((2, 3), 1.0 + 0.05j), 1,
                         OpticalUncertainty(k_scale_sigma=0.05, shift_sigma_nm=0.0),
                         n_draws=20, seed=0)
        if prop.n_usable != 20 or not _np.isfinite(prop.fc_prime_sigma):
            ok = False
            lines.append("FAIL: the uncertainty propagation did not run")
        else:
            lines.append(f"uncertainty propagation: {prop.n_usable} realizations, "
                         f"fC'(0) sigma {prop.fc_prime_sigma:.2e}")

        # tear the window down before the function returns, so nothing outlives
        # the event loop it belongs to
        window.close()
        window.deleteLater()
        app.processEvents()
    except Exception:
        import traceback
        ok = False
        lines.append("FAIL: unhandled exception")
        lines.append(traceback.format_exc())

    lines.append("SELFTEST PASSED" if ok else "SELFTEST FAILED")
    text = "\n".join(lines)
    try:
        base = (Path(sys.executable).resolve().parent if getattr(sys, "frozen", False)
                else Path(__file__).resolve().parent)
        (base / "selftest_report.txt").write_text(text, encoding="utf-8")
    except Exception:
        pass
    # A windowed build launched without a console has sys.stdout set to None, so
    # printing is not guaranteed to work. The report file above is the reliable
    # channel; this is the convenient one.
    try:
        if sys.stdout is not None:
            print(text)
    except Exception:
        pass
    return 0 if ok else 1


def install_error_reporter(app=None):
    """
    Turn a Python error inside a Qt callback into a message instead of a death.

    PyQt does not let an exception propagate out of a slot. It hands it to
    sys.excepthook and then calls qFatal, so the application vanishes with no
    window, no message and nothing written anywhere. Two ordinary mistakes were
    shipped behind that behaviour: a call to a function whose signature had
    changed, and a mathtext label whose backslash had been eaten so matplotlib
    refused to draw it. Both were one-line fixes presenting as "the program
    suddenly closed".

    Installing a hook of our own stops the qFatal, so the error is reported and
    the window survives. The traceback also goes to `error_log.txt` beside the
    executable, because a packaged build has no console to print to.
    """
    import traceback

    def report(exc_type, exc, tb):
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc, tb)
            return
        text = "".join(traceback.format_exception(exc_type, exc, tb))
        try:
            base = (Path(sys.executable).resolve().parent if getattr(sys, "frozen", False)
                    else Path(__file__).resolve().parent)
            with open(base / "error_log.txt", "a", encoding="utf-8") as f:
                f.write(text + "\n")
        except Exception:
            pass
        try:
            if sys.stderr is not None:
                sys.stderr.write(text)
        except Exception:
            pass
        try:
            from PySide6.QtWidgets import QApplication as _QA, QMessageBox
            if _QA.instance() is not None:
                box = QMessageBox()
                box.setIcon(QMessageBox.Icon.Critical)
                box.setWindowTitle("Something went wrong")
                box.setText(f"{exc_type.__name__}: {exc}")
                box.setInformativeText(
                    "The application is still running and your work is intact. The "
                    "full traceback has been written to error_log.txt beside the "
                    "executable.")
                box.setDetailedText(text)
                box.exec()
        except Exception:
            pass

    sys.excepthook = report


def _app_icon():
    """The window icon, from beside the executable or from the source tree."""
    from PySide6.QtGui import QIcon

    here = Path(sys._MEIPASS) if getattr(sys, "frozen", False) else Path(__file__).resolve().parent
    for candidate in (here / "optiqe.png", here / "optiqe.ico"):
        if candidate.exists():
            return QIcon(str(candidate))
    return QIcon()


def main():
    if "--selftest" in sys.argv:
        sys.exit(selftest())

    global _APP
    app = _APP = QApplication(sys.argv)
    # Before any window is built, so the first one painted already carries it
    # and Windows groups the taskbar button under the right icon.
    app.setWindowIcon(_app_icon())
    install_error_reporter(app)
    # Keep the wheel scrolling the page rather than editing whatever dropdown or
    # spin box the cursor happens to cross. Application-wide, so it also covers
    # rows and dialogs created later.
    install_scroll_guard(app)
    install_spin_symbols(app)
    # the remembered choice, so the first window painted is already right
    # The settings key deliberately keeps the pre-4.0 name. Changing it would
    # orphan every saved preference at the rename, so a user who had chosen the
    # dark theme would silently get the light one back.
    from tmm.version import SETTINGS_APP, SETTINGS_ORG

    settings = QSettings(SETTINGS_ORG, SETTINGS_APP)
    # The grading rule is a preference like the theme, and it has to be in force
    # before the first window is built: the stack table grades its materials as
    # it fills, and a rule applied afterwards would leave the first paint
    # disagreeing with every later one.
    from tmm.nk_quality import set_crossover_grading

    set_crossover_grading(settings.value("crossover_grading", False, type=bool))

    from gui.theme import point_size_for
    apply_theme(app, settings.value("theme", "light", type=str),
                point_size=point_size_for(
                    settings.value("font_size", "normal", type=str)))
    # No size dialog. It asked a question the screen already answers, and the
    # answer it produced was a fraction of the display that then had to be
    # maximized by hand anyway. The window opens maximized on whatever screen it
    # lands on; availableGeometry excludes the taskbar, so nothing is pushed off.
    screen = app.primaryScreen()
    geo = screen.availableGeometry() if screen is not None else None
    if geo is not None:
        window = MainWindow(screen_scale=1.0, screen_w=geo.width(),
                            screen_h=geo.height())
    else:
        window = MainWindow()
    window.showMaximized()
    # A session double-clicked in Explorer arrives as the first argument. It was
    # ignored until 2026-10-26, so the program opened on an empty stack.
    from tmm import project as project_io
    projects = [a for a in sys.argv[1:] if not a.startswith("--")
                and a.lower().endswith(project_io.EXTENSION.lower()) and Path(a).exists()]
    if projects:
        from PySide6.QtCore import QTimer
        QTimer.singleShot(0, lambda: window.open_project_path(projects[0]))
    sys.exit(app.exec())


if __name__ == "__main__":
    main()

"""
Herman's amendments of 2026-10-26: general (double-clicked session, remembered folder,
open recent), Sources, Fit R/T, IQE scrolling, screen resolution, library tails.

    python tests/validate_amendments_2026_10_26.py
"""
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("OPTIQE_SETTINGS_SCOPE", "suite")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

_fail = []


def check(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name:<72s} {detail}")
    if not ok:
        _fail.append(name)


from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox  # noqa: E402

app = QApplication.instance() or QApplication(sys.argv)
for _name in ("information", "warning", "critical"):
    setattr(QMessageBox, _name, staticmethod(lambda *a, **k: None))
# opening the example over a session with work in it asks to save (2026-11-01)
QMessageBox.question = staticmethod(lambda *a, **k: QMessageBox.StandardButton.Discard)

print("\n=== General 2: one remembered folder for every file dialog ===\n")
from gui import file_dialogs as fd  # noqa: E402

tmp = Path(tempfile.mkdtemp())
seen = []


def fake_open(parent=None, caption="", dir="", filter="", *a, **k):
    seen.append(dir)
    return (str(tmp / "picked.oqe"), "")


fd._installed = False
_orig = (QFileDialog.getOpenFileName, QFileDialog.getSaveFileName,
         QFileDialog.getOpenFileNames, QFileDialog.getExistingDirectory)
QFileDialog.getOpenFileName = staticmethod(fake_open)
QFileDialog.getSaveFileName = staticmethod(fake_open)
fd._last_dir = ""
fd.install()
QFileDialog.getOpenFileName(None, "Open", "", "x")
check("the first dialog opens where its caller asked", seen[-1] == "")
QFileDialog.getSaveFileName(None, "Save", "summary.csv", "x")
check("the next dialog starts in the folder just used", seen[-1] == str(tmp / "summary.csv"), seen[-1])
QFileDialog.getOpenFileName(None, "Open", "", "x")
check("an open dialog with no folder starts there too", seen[-1] == str(tmp), seen[-1])
QFileDialog.getOpenFileName(None, "Open", "C:/elsewhere/file.txt", "x")
check("a full path from the caller is kept", seen[-1] == "C:/elsewhere/file.txt")
(QFileDialog.getOpenFileName, QFileDialog.getSaveFileName,
 QFileDialog.getOpenFileNames, QFileDialog.getExistingDirectory) = _orig
fd._installed = False

print("\n=== General 1 and 3: open a session by path, open recent ===\n")
from gui.main_window import MainWindow  # noqa: E402
from tmm import project as project_io  # noqa: E402

w = MainWindow(screen_scale=0.85, screen_w=1700, screen_h=1000)

w.editor.load_reference_stack()  # new windows start with Air alone (2026-11-20)
w.show(); app.processEvents()
w.settings.setValue(w.RECENT_KEY, [])
w.open_example(); app.processEvents()
st = w.editor.get_stack()
st["thicknesses"][st["activeLayer"]] = 437.0
w.editor.set_stack(st)
session = tmp / "demo.oqe"
materials = project_io.collect_materials(w.db)
project_io.save_project(str(session), stack=w.editor.get_stack(), materials=materials,
                        collection=w.collection_tab.settings(), fc=w.fc_tab.settings(),
                        sem=w.editor.sem_state())
w2 = MainWindow(screen_scale=0.85, screen_w=1700, screen_h=1000)
w2.editor.load_reference_stack()  # new windows start with Air alone (2026-11-20)
w2.show(); app.processEvents()
w2.open_project_path(str(session)); app.processEvents()
st2 = w2.editor.get_stack()
check("a session opened by path restores its stack",
      round(st2["thicknesses"][st2["activeLayer"]]) == 437, str(st2["thicknesses"]))
check("it is listed under Open recent", w2.recent_projects()[:1] == [str(session.resolve())],
      str(w2.recent_projects()))
w2._fill_recent_menu()
names = [a.text() for a in w2.recent_menu.actions()]
check("the menu shows the file name and a way to clear it", "demo.oqe" in names and "Clear list" in names, str(names))
main_src = (ROOT / "main.py").read_text(encoding="utf-8")
check("main.py opens a .oqe passed on the command line", "open_project_path(projects[0])" in main_src)
w2.settings.setValue(w2.RECENT_KEY, [])

print("\n=== Sources 1, 3, 5: ticks across searches, stack box off, hover readout ===\n")
from PySide6.QtCore import Qt  # noqa: E402
from gui.sources_dialog import SourcesDialog, COL_PICK  # noqa: E402
from gui.nk_plot_dialog import NkPlotDialog  # noqa: E402

dlg = SourcesDialog(w.sources, w.editor.get_stack()["layers"], parent=w, db=w.db)
check("'Materials in stack' starts unticked", not dlg.stack_only.isChecked())


def tick_first(query):
    dlg.search.setText(query); app.processEvents()
    item = dlg.table.item(0, COL_PICK)
    name = dlg.table.item(0, COL_PICK + 1).text()
    item.setCheckState(Qt.CheckState.Checked)
    return name


a = tick_first("PCBM")
b = tick_first("MAPbI3")
sel = dlg.selected_materials()
check("a tick from an earlier search is still plotted", a in sel and b in sel, str(sel))
plot = NkPlotDialog(w.db, sel, parent=dlg)
text = plot.readout_text(600.0, "n")
check("the readout gives λ and n of every material", text.startswith("λ = 600 nm   n:") and a in text and b in text, text[:120])
check("and k on the lower panel", "k:" in plot.readout_text(600.0, "k"))

print("\n=== Fit R/T: plot on load, absorbance, fit history and Back, Try other ===\n")
from tmm.fitting import ExperimentalData, FitConfig, run_fit, solve_trial, absorbance_model  # noqa: E402

w.open_example(); app.processEvents()
w.compute(); app.processEvents()
w.fit_page.sync(); app.processEvents()
fd_ = w.fit_page.dialog
act = w.editor.get_stack()["activeLayer"]
true_d = float(fd_.base_thicknesses[act])
truth = solve_trial(np.zeros(0), fd_.base_thicknesses, [], fd_.n, fd_.lam,
                    FitConfig(fit_layer_indices=[], bounds=[]), fd_.n0,
                    fd_.is_front_glass, fd_.d_front_nm)
lam = fd_.lam[::5]
fd_.Rexp = ExperimentalData(lam=lam, values=np.interp(lam, fd_.lam, truth.R))
fd_.use_r_check.setChecked(True)
fd_._plot_current()
check("a loaded R is drawn before any fit", fd_.plot.ax_r is not None and len(fd_.plot.ax_r.lines) >= 1
      and fd_.plot.ax_t is None)
for row in fd_.layer_rows:
    row.checkbox.setChecked(row.index == act)
    if row.index == act:
        row.min_spin.setValue(true_d - 40); row.max_spin.setValue(true_d + 40)
fd_.auto_apply_check.setChecked(True)
QMessageBox.question = staticmethod(lambda *a, **k: QMessageBox.StandardButton.No)
st = w.editor.get_stack(); st["thicknesses"][act] = true_d - 25; w.editor.set_stack(st); w.compute()
w.fit_page.sync(); app.processEvents(); fd_ = w.fit_page.dialog
fd_._run_fit(); app.processEvents()
d1 = w.editor.get_stack()["thicknesses"][act]
fd_ = w.fit_page.dialog
check("the first fit finds the thickness and writes it", abs(d1 - true_d) <= 1, f"{d1} vs {true_d}")
fd_.sigma_spin.setValue(0.0)
row = next(r for r in fd_.layer_rows if r.index == act)
row.min_spin.setValue(true_d - 60); row.max_spin.setValue(true_d - 50)
fd_._run_fit(); app.processEvents()
fd_ = w.fit_page.dialog
d2 = w.editor.get_stack()["thicknesses"][act]
check("a second fit (bracket below the truth) moves the stack", abs(d2 - (true_d - 50)) <= 1, f"{d2}")
check("two fits in the history, the older drawn too",
      len(fd_.history) == 2 and any("fit 1" in l.get_label() for l in fd_.plot.ax_r.lines),
      str([l.get_label() for l in fd_.plot.ax_r.lines]))
fd_.go_back(); app.processEvents()
fd_ = w.fit_page.dialog
d3 = w.editor.get_stack()["thicknesses"][act]
row = next(r for r in fd_.layer_rows if r.index == act)
check("Back puts the stack where the first fit left it", abs(d3 - d1) <= 1, f"{d3} vs {d1}")
check("and the settings that first fit was run with",
      abs(row.min_spin.value() - (true_d - 40)) < 1e-6, f"{row.min_spin.value()}")
check("one fit left, Back still possible", len(fd_.history) == 1 and fd_.back_btn.isEnabled())

# absorbance, both kinds, fitted alone
for kind in ("absorptance", "od"):
    A_true = absorbance_model(truth, kind)
    cfg = FitConfig(fit_layer_indices=[act], bounds=[(true_d - 40, true_d + 40)],
                    use_R=False, use_A=True, a_kind=kind,
                    Aexp=ExperimentalData(lam=lam, values=np.interp(lam, fd_.lam, A_true)))
    base = fd_.base_thicknesses.copy(); base[act] = true_d - 20
    res = run_fit(base, fd_.n, fd_.lam, cfg, n0=fd_.n0, is_front_glass=fd_.is_front_glass,
                  d_front_nm=fd_.d_front_nm)
    check(f"an {kind} spectrum alone fits the thickness", abs(res.fitted_thicknesses[act] - true_d) < 1.0,
          f"{res.fitted_thicknesses[act]:.2f} vs {true_d}")
fd_.Aexp = ExperimentalData(lam=lam, values=np.interp(lam, fd_.lam, absorbance_model(truth, "od")))
fd_.a_kind_combo.setCurrentIndex(fd_.a_kind_combo.findData("od"))
fd_._plot_current()
check("an OD panel is drawn and labeled OD", fd_.plot.ax_a is not None and fd_.plot.ax_a.get_ylabel() == "OD")
n_before = len(fd_.history)
fd_.show_model_fit("test material (Try other materials)")
check("Try other materials: the stack's fit is drawn as the newest entry",
      len(fd_.history) == n_before + 1 and "Try other" in fd_.history[-1]["label"])
# (2026-11-28) "Use this material" writes to the stack, which rebuilds this page and
# deletes the dialog that asked; it raised "libshiboken: ... QLabel already deleted".
_stack = w.editor.get_stack()
_mat, _d = _stack["layers"][act], round(float(_stack["thicknesses"][act])) + 7
w.stack_tabs.setCurrentWidget(w.fit_page); w.fit_page.sync(); app.processEvents()
fd_ = w.fit_page.dialog
try:
    # twice, as from the open Try other materials window: the second call goes to
    # the dialog the first one's rebuild deleted
    fd_._apply_screened_material(act, _mat, float(_d - 3)); app.processEvents(); app.processEvents()
    fd_._apply_screened_material(act, _mat, float(_d)); app.processEvents(); app.processEvents()
    _err = ""
except RuntimeError as exc:
    _err = str(exc)
check("Use this material: no 'already deleted' error, the stack takes the choice",
      not _err and round(w.editor.get_stack()["thicknesses"][act]) == _d, _err[:60])

print("\n=== k past a column's data: 1e-8 with a gap, not extended for free carriers ===\n")
from tmm.materials import K_BEYOND, MaterialDatabase  # noqa: E402

db = MaterialDatabase(str(ROOT / "data" / "nk_optical_constants.xlsx"))
sb = "Sb₂S₀.₇Se₂.₃ [1.53] (De Bray Sánchez 2018)"
lo, hi = db.coverage_nm(sb)
k_in, k_out = db.nk(sb, np.array([hi - 1.0, hi + 50.0])).imag
check("an absorber keeps its last measured k and drops to 1e-8 past it",
      k_in > 1e-3 and k_out == K_BEYOND, f"k {k_in:.2e} at {hi - 1:.0f} nm, {k_out:.0e} beyond")
for name in ("ITO (Raja 2022)", "Ag (Ciesielski 2017)", "PEDOT:PSS (Chen 2015)"):
    check(f"{name} is not extended (shelf or free-carrier k)", not db.extends(name))
check("a perovskite is", db.extends("MAPbI₃ [1.61] (Haddad 2020)"))
r_lo, r_hi = db.range_nm(["Air", "ITO (Raja 2022)", sb])
check("a stack with a short TCO is computed only where the TCO has data",
      r_hi == db.coverage_nm("ITO (Raja 2022)")[1], f"{r_lo:.0f}-{r_hi:.0f} nm")
check("and says why", "ITO (Raja 2022)" in db.range_note(["ITO (Raja 2022)"], 300, 1200))

print("\n=== Library repairs: C60 (Raja) cut, FTO (Yuan) de-staired, Ossila 12-14 spike ===\n")
c60 = "C₆₀ (Raja 2022)"
check("C60 (Raja) ends where its trace leaves the other curves", db.coverage_nm(c60)[1] <= 800.5,
      f"{db.coverage_nm(c60)}")
lam_y = np.arange(450.0, 1200.0, 1.0)
k_y = db.nk("FTO (Yuan 2020)", lam_y).imag
wiggle = np.abs(np.diff(np.sign(np.diff(k_y)))).sum() / 2
check("FTO (Yuan) k rises without zig-zag over 450-1200 nm", wiggle <= 6, f"{wiggle:.0f} turns")
lam_o = np.arange(385.0, 416.0, 1.0)
nk_o = db.nk("FTO [Ossila, 12–14 Ω/sq] (Palm 2022)", lam_o)
check("FTO Ossila 12-14 has no spike at 400 nm",
      np.ptp(nk_o.real) < 0.05 and nk_o.imag.max() < 0.01,
      f"n {nk_o.real.min():.3f}-{nk_o.real.max():.3f}, k max {nk_o.imag.max():.4f}")

print("\n=== IQE tab scrolling and narrow screens ===\n")
import time  # noqa: E402
from PySide6.QtWidgets import QScrollArea  # noqa: E402

w3 = MainWindow(screen_scale=1.0, screen_w=1400, screen_h=800)

w3.editor.load_reference_stack()  # new windows start with Air alone (2026-11-20)
w3.show(); w3.resize(1400, 800); app.processEvents()
w3.tabs.setCurrentWidget(w3.collection_tab); app.processEvents()
area = w3.collection_tab.findChild(QScrollArea)
bar = area.verticalScrollBar()
t0 = time.perf_counter()
for i in range(40):
    bar.setValue(int(bar.maximum() * ((i % 20) + 1) / 20))
    area.viewport().repaint(); app.processEvents()
ms = (time.perf_counter() - t0) / 40 * 1000
check("a scroll step on the IQE tab costs a few milliseconds, not 80", ms < 25, f"{ms:.1f} ms")
need = area.widget().minimumSizeHint().width()
check("the IQE tab needs no sideways scrolling at 1400 px (test font 1.7x Segoe UI)",
      need <= area.viewport().width(), f"needs {need}, has {area.viewport().width()}")

print()
if _fail:
    print(f"{len(_fail)} CHECK(S) FAILED: " + "; ".join(_fail))
    sys.exit(1)
print("ALL CHECKS PASSED")

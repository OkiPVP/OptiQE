"""
The eight repairs of 5.2, each checked where it can be checked.

Several of these were a value and a label disagreeing rather than a calculation
being wrong, which is the kind of defect that survives every test that only
looks at numbers. So each section asserts the thing a user would have seen.

Usage:
    python tests/validate_repairs_5_2.py
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

_failures = []


def check(label, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {label:60} {detail}")
    if not ok:
        _failures.append(label)


# --- 1. the PbI2 excursion --------------------------------------------------
print("\n1. PbI2 (Frisenda 2017): the 508 nm excursion")

from tmm.materials import MaterialDatabase
from tmm import sources as S
from tmm.nk_quality import kk_consistency

BOOK = str(ROOT / "data" / "nk_optical_constants.xlsx")
db = MaterialDatabase(BOOK)
NAME = "PbI₂ (Frisenda 2017)"
lam = np.asarray(db.wavelength, float)
nk = db.nk(NAME, lam)
lo, hi = db.coverage_nm(NAME)
inside = (lam >= lo) & (lam <= hi)
L, n, k = lam[inside], nk.real[inside], nk.imag[inside]

win = (L >= 500) & (L <= 515)
dk = np.diff(k[win])
check("k decays monotonically across the edge now", np.all(dk <= 1e-9),
      f"largest rise {dk.max():+.4f}")
peak_496 = float(k[int(np.argmin(abs(L - 496)))])
check("no point exceeds the real excitonic peak",
      float(k[win].max()) < peak_496,
      f"{float(k[win].max()):.4f} against {peak_496:.4f} at 496 nm")
q = kk_consistency(L, n, k)
check("and the pair is more self-consistent than before", q.error_pct < 3.50,
      f"{q.error_pct:.3f}% (was 3.614%)")

row = S.load(BOOK)[NAME]
check("the status no longer claims to be the published values",
      row.status == "close", row.status)
check("and the note says what was changed", "Repaired 2026-09-21" in (row.note or ""))


# --- 2. <fC> is dimensionless ----------------------------------------------
print("\n2. The IQE summary table")

from gui.collection_tab import SUMMARY_COLUMNS, SUMMARY_HEADERS

check("no column claims <fC> is a length",
      "Average fC (nm)" not in SUMMARY_COLUMNS and "Average fC" in SUMMARY_COLUMNS)
check("the slope it used to report is still available, correctly named",
      "Weak-fit slope (nm)" in SUMMARY_COLUMNS)
check("every column has a header and a tooltip",
      all(k in SUMMARY_HEADERS for k in SUMMARY_COLUMNS))

from tmm.collection import DeviceResult, WeakFit

res = DeviceResult(label="x", wavelength_nm=np.array([600.0]), eqe=np.array([0.8]),
                   Tf=np.array([0.9]), iqe=np.array([0.9]),
                   alpha_cm1=np.array([1e4]), thickness_nm=500.0)
res.weak = WeakFit(slope_nm=450.0, mean_fc=0.9)
row = res.summary_row()
check("the value under <fC> is the dimensionless one", row["Average fC"] == 0.9,
      f"{row['Average fC']}")
check("and the length sits under the column that says nm",
      row["Weak-fit slope (nm)"] == 450.0)

# --- 3. the fitted thicknesses are visible ---------------------------------
res.fitted_thicknesses = {1: 118.4, 3: 502.7}
row = res.summary_row()
check("every fitted layer appears, not only the absorber",
      row["Fitted thicknesses (nm)"] == "[1] 118, [3] 503",
      row["Fitted thicknesses (nm)"])
res.fitted_thicknesses = {}
check("and the cell is empty when nothing was fitted",
      res.summary_row()["Fitted thicknesses (nm)"] == "")


# --- 4. the velocity cap ----------------------------------------------------
print("\n3. Surface velocities")

from tmm.fc_models import MAX_VELOCITY, MODELS

check("the cap is 1e6 cm/s", MAX_VELOCITY == 1e6)
over = [(m.key, p.key, p.hi) for m in MODELS.values() for p in m.params
        if p.unit == "cm s⁻¹" and p.hi > MAX_VELOCITY]
check("no velocity in any model is offered above it", not over, str(over[:3]))
check("every default still sits inside its own bracket",
      all(p.lo <= p.default <= p.hi for m in MODELS.values() for p in m.params))


# --- 5. the whole-device IQE is a choice, not only an export column ---------
print("\n4. EQE / (1 - R - T) as an analysis mode")

from tmm.collection import ABSORBED_FRACTION_MODES, absorbed_fraction

check("'rt' is one of the modes", "rt" in ABSORBED_FRACTION_MODES)
Tf = np.array([0.9, 0.9]); R = np.array([0.1, 0.1])
T = np.array([0.05, 0.05]); A = np.array([0.2, 0.2])
got = {m: absorbed_fraction(Tf, R, T, mode=m, A_par=A)[0]
       for m in ABSORBED_FRACTION_MODES}
check("and it is 1 - R - T, nothing else", abs(got["rt"] - 0.85) < 1e-12,
      f"{got['rt']:.4f}")
check("distinct from all three that were there before",
      len({round(v, 6) for v in got.values()}) == len(got), str(got))
check("it needs no A_par, which is the point",
      abs(absorbed_fraction(Tf, R, T, mode="rt")[0] - 0.85) < 1e-12)

import gui.collection_tab as ct
src = Path(ct.__file__).read_text(encoding="utf-8")
check("the selector offers it", '"rt")' in src and "Whole device" in src)


# --- 6. the zoom follows the data ------------------------------------------
print("\n5. The zoomed strong-absorption panels")

from gui.plot_canvas import _strong_zoom


class FakeFit:
    def __init__(self, fc0):
        self.fc0 = fc0
        self.fc0_total = 0.005


class FakeRes:
    def __init__(self, iqe, depth, d=600.0, fc0=0.97):
        self.iqe = np.asarray(iqe, float)
        self._depth = np.asarray(depth, float)
        self.thickness_nm = d
        self.strong = FakeFit(fc0)
        self.strong_moment = None


# data sitting between 0.90 and 1.00, with a handful of deep-UV points far below
depth = np.linspace(1.0, 55.0, 60)
iqe = np.linspace(0.90, 0.99, 60)
iqe[:3] = [0.35, 0.42, 0.55]                      # the ultraviolet dip
res = FakeRes(iqe, depth)
(x0, x1), (y0, y1) = _strong_zoom([res], lambda r: r._depth)
check("the body of the data is inside the panel", y0 <= 0.90 and y1 >= 0.99,
      f"y {y0:.3f} to {y1:.3f}")
check("and a few outliers do not drag the floor down to them", y0 > 0.60,
      f"floor {y0:.3f} against outliers at 0.35")
check("fC is still never drawn above 1.02", y1 <= 1.02, f"{y1:.4f}")

# a device with no outliers lets its own data set the floor
clean = FakeRes(np.linspace(0.90, 0.99, 60), depth)
_, (c0, c1) = _strong_zoom([clean], lambda r: r._depth)
check("with no outliers the data itself sets the floor", 0.85 <= c0 <= 0.90,
      f"floor {c0:.3f} for data starting at 0.90")

# a tight cluster must not be magnified until its scatter looks like structure
tight = FakeRes(np.full(60, 0.985), depth, fc0=0.985)
_, (t0, t1) = _strong_zoom([tight], lambda r: r._depth)
check("a flat device still gets a sane range", t1 - t0 >= 0.0999, f"{t1-t0:.4f}")


# --- 7. the fC tab's level selector -----------------------------------------
print("\n6. The collection model's 'Fit against'")

import inspect
import gui.fc_tab as ft

calc = inspect.getsource(ft.FCTab.calculate)
check("Calculate asks for the curve at the chosen level",
      "_model_curve_at_level" in calc)
check("and no longer hardwires the active-layer one",
      "model_iqe(self.model, values, self.ctx)" not in calc)
helper = inspect.getsource(ft.FCTab._model_curve_at_level)
# since 2026-10-22 the share and the names live in fc_fit.absorber_share and
# FCTab._level_name, shared with the fit and the export
names = inspect.getsource(ft.FCTab._level_name)
check("the device level rescales by the absorber's share",
      "absorber_share" in helper)
check("the series is labeled with the level it is at",
      "_level_name" in helper and "whole device" in names and "active layer" in names)
check("changing the selector redraws", hasattr(ft.FCTab, "_on_level_changed"))


# --- 8. the percent-or-fraction rule, and the third column ------------------
print()
print("7. Measured R read at the right scale")

from tmm.collection import (PERCENT_FRACTION_ABOVE_ONE, as_fraction,
                            looks_like_percent)

# The file that brought this up: 116 points between 0.067 and 0.36, and one at
# 825 nm reading 1.047 where the instrument has run out of signal.
real = np.full(116, 0.213)
real[80] = 1.047
check("one bad point does not turn a fraction into a percentage",
      not looks_like_percent(real), f"{100*(real > 1).mean():.1f}% above 1")
check("and the column survives unscaled",
      abs(float(np.median(as_fraction(real))) - 0.213) < 1e-12,
      f"median {float(np.median(as_fraction(real))):.5f}")
check("the old rule would have divided it by a hundred", float(np.nanmax(real)) > 1)

check("a genuine percentage is still detected",
      looks_like_percent(np.linspace(5.0, 60.0, 50)))
check("including one whose tail goes to zero",
      looks_like_percent(np.r_[np.linspace(40.0, 2.0, 40), np.zeros(10)]))
check("a fraction that touches 1.0 exactly stays a fraction",
      not looks_like_percent(np.linspace(0.05, 1.0, 40)))
check("an all-NaN column does not raise", not looks_like_percent(np.full(5, np.nan)))
check("the threshold is a documented tenth", PERCENT_FRACTION_ABOVE_ONE == 0.10)

print()
print("8. The fitted thickness on each checklist row")

from gui.fit_dialog import LayerCheckRow
from PySide6.QtWidgets import QApplication

app = QApplication.instance() or QApplication([])
r = LayerCheckRow(3, "Absorber", 200.0)
check("a row starts with no fitted value", r.fitted_label.text() == "")
r.set_fitted("204.8 nm")
check("and shows one when the fit has run", r.fitted_label.text() == "204.8 nm")
check("in the ordinary color when it converged", "c0392b" not in r.fitted_label.styleSheet())
r.set_fitted("300.0 nm", at_bound=True)
check("and in red when a bracket set it", "c0392b" in r.fitted_label.styleSheet())
r.set_fitted("")
check("clearing it also clears the color", r.fitted_label.text() == ""
      and "c0392b" not in r.fitted_label.styleSheet())

import gui.collection_tab as _ct
check("the IQE tab fills those rows after an analysis",
      hasattr(_ct.CollectionTab, "_show_fitted_on_rows"))


print()
print("9. The three collection panels")

import PySide6.QtWidgets                              # before matplotlib picks a binding
from gui.plot_canvas import (MAX_WEAK_IQE, WEAK_ALPHA_D, _depth_xmax,
                             _strong_zoom, _weak_xmax, _weak_ylim)


class _R:
    def __init__(self, d=200.0, iqe=None, alpha=None):
        self.thickness_nm = d
        self.iqe = np.asarray(iqe if iqe is not None else [0.9], float)
        self.alpha_cm1 = np.asarray(alpha if alpha is not None else [1e4], float)
        self.strong = None
        self.strong_moment = None


# 2. the depth panels stop at the absorber, not at a constant
check("the depth axis is the absorber thickness", _depth_xmax([_R(200.0)]) == 200.0,
      f"{_depth_xmax([_R(200.0)])} nm")
check("and follows a different absorber", _depth_xmax([_R(650.0)]) == 650.0)
check("the largest of several devices wins",
      _depth_xmax([_R(200.0), _R(480.0)]) == 480.0)
check("with no devices it falls back rather than raising",
      _depth_xmax([]) == 300.0)

# 3. the zoom shares that axis
class _F:
    fc0 = 0.95
    fc0_total = 0.01


r = _R(200.0, iqe=np.linspace(0.88, 0.99, 40),
       alpha=np.linspace(4e5, 5e4, 40))
r.strong = _F()
depth = lambda x: 1e7 / x.alpha_cm1
(zx0, zx1), (zy0, zy1) = _strong_zoom([r], depth, x_max=200.0)
check("the zoom takes the x it is given", (zx0, zx1) == (0.0, 200.0), f"{zx0}-{zx1}")
check("and still zooms in y", zy1 - zy0 < 0.6, f"{zy0:.3f} to {zy1:.3f}")
check("computing its own x when none is given",
      _strong_zoom([r], depth)[0][1] < 200.0)

# 1. the weak panel
check("the weak axis ends where the weak regime does",
      _weak_xmax([_R(200.0)]) == WEAK_ALPHA_D / (200.0 * 1e-7),
      f"{_weak_xmax([_R(200.0)]):.0f} cm-1 for a 200 nm film")
check("and scales with the absorber", _weak_xmax([_R(600.0)]) < _weak_xmax([_R(200.0)]))

above_one = _R(200.0, iqe=np.full(10, 1.19), alpha=np.linspace(100.0, 1e4, 10))
top = _weak_ylim([above_one], (0.0, 15000.0))
check("an IQE above 1 is shown rather than clipped at 1.1", top > 1.19,
      f"axis top {top:.3f} for data at 1.19")
check("but a runaway sub-gap IQE is still capped",
      _weak_ylim([_R(200.0, iqe=np.full(10, 40.0),
                     alpha=np.linspace(100.0, 1e4, 10))], (0.0, 15000.0))
      == MAX_WEAK_IQE, f"cap {MAX_WEAK_IQE}")

from gui.plot_canvas import CollectionPlot
check("the panel can say why there is no fit",
      hasattr(CollectionPlot, "_explain_no_weak_fit"))

# and the reason it gives for this measurement
from tmm.collection import weak_fit
# falling, as the real tail does, so no rising window exists and the branch
# under test is the one that runs
msg = weak_fit(np.linspace(100.0, 1e4, 12), np.linspace(1.24, 1.14, 12),
               np.full(12, 1.0), thickness_nm=200.0).message
check("which names the EQE above 1 - R - T rather than the search",
      "above 1 - R - T" in msg and "weak tail" in msg, msg[:70] + "...")


print()
print("10. Whole nanometers, and fitted values that survive a tab switch")

from gui.collection_tab import CollectionTab

for key, value, want in (
        ("Thickness (nm)", 698.654, "699"),
        ("Weak-fit slope (nm)", 451.27, "451"),
        ("Thickness (nm)", float("nan"), ""),
):
    got = CollectionTab._cell_text(key, value)
    check(f"{key} shows {value!r} as {want!r}", got == want, repr(got))

slope_key = "fC'(0) vs " + chr(945) + chr(0x207B) + chr(0x00B9) + " (nm" + chr(0x207B) + chr(0x00B9) + ")"
got = CollectionTab._cell_text(slope_key, -7.3e-5)
check("but a per-nm slope keeps its digits", got not in ("0", "-0", ""), repr(got))

# the per-device string in the table and the export
r2 = DeviceResult(label="x", wavelength_nm=np.array([600.0]), eqe=np.array([0.8]),
                  Tf=np.array([0.9]), iqe=np.array([0.9]),
                  alpha_cm1=np.array([1e4]), thickness_nm=500.0)
r2.fitted_thicknesses = {1: 119.23, 3: 698.654}
check("and the fitted list has no decimals either",
      r2.summary_row()["Fitted thicknesses (nm)"] == "[1] 119, [3] 699",
      r2.summary_row()["Fitted thicknesses (nm)"])

check("the tab can put the values back after a rebuild",
      hasattr(CollectionTab, "_restore_fitted_on_rows"))
src_ct = Path(_ct.__file__).read_text(encoding="utf-8")
check("and refresh_stack does exactly that",
      "self._restore_fitted_on_rows()" in src_ct.split("def refresh_stack")[1][:4000])
check("keyed on the material, not the row number",
      "_fitted_by_material" in src_ct and "_row_material" in src_ct)


print()
print("11. Removing a stack row with a spread active (reported by K. Taretto)")

from gui.stack_editor import StackEditor
from PySide6.QtWidgets import QApplication as _QA

_app = _QA.instance() or _QA([])
db_names = list(db.names)
ed = StackEditor(db_names, db=db)
ed.load_reference_stack()  # a new editor holds Air alone (2026-11-20)
from PySide6.QtWidgets import QMessageBox as _QMB  # noqa: E402
_QMB.warning = staticmethod(lambda *a, **k: None)  # never block an offscreen run
start_rows = ed.table.rowCount()

# tick a spread, then delete a row above it: the sequence in the traceback
sbox = ed._spread_box(2)
if sbox is not None:
    sbox.setChecked(True)
    _app.processEvents()
check("a spread can be switched on", sbox is not None and sbox.isChecked())

ed.table.selectRow(1)
raised = None
try:
    ed._remove_selected()
    _app.processEvents()
except RuntimeError as exc:
    raised = str(exc)
check("removing a row above it does not touch a deleted widget", raised is None,
      raised or f"{start_rows} -> {ed.table.rowCount()} rows")

# everything the two tracebacks passed through, after the removal
for label, call in (
        ("_refresh_row_constraints", lambda: ed._refresh_row_constraints()),
        ("_sync_spread_columns", lambda: ed._sync_spread_columns()),
        ("set_spread_samples", lambda: ed.set_spread_samples(21)),
        ("_on_samples_changed", lambda: ed._on_samples_changed(31)),
):
    raised = None
    try:
        call(); _app.processEvents()
    except RuntimeError as exc:
        raised = str(exc)
    check(f"{label} survives the removal", raised is None, raised or "")

# the registry that caused it is gone, and the lookup is live
check("the quadrature boxes are found through the table, not remembered",
      hasattr(ed, "_sample_box") and not hasattr(ed, "_sample_boxes"))
check("and one is found for every row that has a holder",
      len(ed._sample_boxes_now()) == ed.table.rowCount(),
      f"{len(ed._sample_boxes_now())} of {ed.table.rowCount()}")

# several removals in one go, which also shifts every index below
raised = None
try:
    while ed.table.rowCount() > 3:
        ed.table.selectRow(1)
        ed._remove_selected()
    _app.processEvents()
except RuntimeError as exc:
    raised = str(exc)
check("repeated removals stay consistent", raised is None,
      raised or f"down to {ed.table.rowCount()} rows")


print()
print("12. A narrowed combo still shows its full entries")

from PySide6.QtWidgets import QComboBox
from gui.theme import compact_combo

_app2 = _QA.instance() or _QA([])
combo = QComboBox()
compact_combo(combo, chars=20)          # narrowed before any item is added
entries = ["Glass [soda-lime, 10 ppm Fe] (Vogt 2016) - ITO (Minenkov 2024)",
           "ITO (Minenkov 2024) - Meo2PACZ",
           "FA" + chr(0x2080) + ".85 PbI3 [1.57] (Ndione 2016) - PCBM (Chen 2015)"]
for t in entries:
    combo.addItem(t)
_app2.processEvents()

check("the closed control stays narrow", combo.sizeHint().width() < 420,
      f"{combo.sizeHint().width()} px")
check("but the dropdown is wider than it",
      combo.view().minimumWidth() > combo.sizeHint().width(),
      f"popup {combo.view().minimumWidth()} px against {combo.sizeHint().width()} px")
check("wide enough for the longest entry",
      combo.view().minimumWidth() >= 300, f"{combo.view().minimumWidth()} px")
check("and the closed control names its selection on hover",
      combo.toolTip() == entries[0], combo.toolTip()[:40])
combo.setCurrentIndex(2)
_app2.processEvents()
check("which follows the selection", combo.toolTip() == entries[2])

# items added after the call are what every caller actually does
combo.addItem("a much much much much much much longer interface name than any other")
_app2.processEvents()
check("a later entry widens the popup again", combo.view().minimumWidth() > 300)


print()
print("13. A dialog opened after a material change describes the new stack")

from gui.main_window import MainWindow

win = MainWindow()

win.editor.load_reference_stack()  # new windows start with Air alone (2026-11-20)
_QA.instance().processEvents()
win.compute()
_QA.instance().processEvents()
check("a first Compute produces a result", win.last_result is not None)

row = 1
combo = win.editor.table.cellWidget(row, 0)
# the dropdown carries category headers as well as materials, so pick a
# sibling of what is already selected rather than the next row along
was = combo.currentText()
names = [combo.itemText(i) for i in range(combo.count())]
alt = next((n for n in names
            if n.startswith(was.split(" (")[0]) and n != was), None)
if alt is None:
    alt = next(n for n in names if n != was and "(" in n)
combo.setCurrentText(alt)
_QA.instance().processEvents()

check("changing a material leaves the cached stack behind",
      win.last_stack["layers"][row] == was
      and win.editor.get_stack()["layers"][row] == alt,
      f"cached {win.last_stack['layers'][row][:22]!r}, live {alt[:22]!r}")
check("and the guard notices",
      win._stack_identity(win.editor.get_stack())
      != win._stack_identity(win.last_stack))

check("running it brings the cache up to date", win._ensure_current_result("the fit"))
_QA.instance().processEvents()
check("so the dialog would be built from the material on screen",
      win.last_stack["layers"][row] == alt, win.last_stack["layers"][row][:30])
check("and a stack that has not changed is left alone",
      win._stack_identity(win.editor.get_stack())
      == win._stack_identity(win.last_stack))

# a thickness change counts too, since the fit writes thicknesses back
spin = win.editor.table.cellWidget(2, 2)
if spin is not None and hasattr(spin, "setValue"):
    spin.setValue(float(spin.value()) + 7.0)
    _QA.instance().processEvents()
    check("a thickness change also makes the cache stale",
          win._stack_identity(win.editor.get_stack())
          != win._stack_identity(win.last_stack))

# the roughness is read live by the dialog, so it must NOT force a recompute
win.compute()
_QA.instance().processEvents()
same = win._stack_identity(win.editor.get_stack()) == win._stack_identity(win.last_stack)
check("but roughness and spread are not part of the identity",
      same and "roughSigma" not in str(win._stack_identity(win.last_stack)))

win.close()


print()
print("14. The parasitic-absorptance band is actually visible")

import io as _io
import matplotlib.image as _mpimg
import gui.plot_canvas as _pc

check("the opacity has a floor under it", _pc.PARASITIC_ALPHA >= 0.20,
      f"{_pc.PARASITIC_ALPHA}")

class _Res2:
    def __init__(self):
        n = 120
        self.wavelength_nm = np.linspace(330.0, 900.0, n)
        self.alpha_cm1 = np.linspace(4e5, 1e2, n)
        self.iqe = np.linspace(0.95, 0.10, n)
        self.A_par = np.linspace(0.02, 0.30, n)
        self.absorbed_fraction = np.linspace(0.80, 0.40, n)  # A_act; 5.16 shades on A_par/A_act
        self.mean_depth_nm = np.linspace(5.0, 400.0, n)
        self.thickness_nm = 500.0
        self.label = "probe"
        self.eqe = self.iqe * 0.8
        self.R_used = np.full(n, 0.1)
        self.T_used = np.zeros(n)
        self.Tf = np.full(n, 0.9)
        self.iqe_overall = self.iqe
        self.mode = "rt_apar"
        self.eg_pv_ev = 1.6
        self.scattered_fraction = None
        self.strong = None
        self.strong_moment = None
        self.weak = type("W", (), {"slope_nm": float("nan"), "message": "",
                                   "abs_slope_nm": float("nan"), "a_par": float("nan"),
                                   "window_cm1": None, "warnings": []})()
        self.urbach = type("U", (), {"EU_eV": float("nan")})()

def _render(threshold):
    c = _pc.CollectionPlot()
    c.plot([_Res2()], parasitic_threshold=threshold)
    c.fig.set_size_inches(6, 4)
    buf = _io.BytesIO()
    c.fig.savefig(buf, format="png", dpi=70)
    buf.seek(0)
    return _mpimg.imread(buf)

try:
    off, on = _render(None), _render(0.10)
    spans = 0
    c = _pc.CollectionPlot(); c.plot([_Res2()], parasitic_threshold=0.10)
    for ax in c._all_axes:
        spans += sum(1 for pch in ax.patches
                     if getattr(pch, "get_gid", lambda: None)() == "parasitic")
    check("switching it on draws bands", spans > 0, f"{spans} spans")
    delta = np.abs(off[..., :3] - on[..., :3])
    worst = float(delta.max()) * 255
    check("and they change the picture enough to be seen", worst >= 40.0,
          f"largest pixel change {worst:.0f} of 255")
    # 5.6: the weak absorption is two panels on the alpha axis the band covers, and
    # this fake device has A_par above the threshold over most of its spectrum. The
    # fraction measured 32.9% with six panels and 54.5% with seven, the whole
    # difference being the new 1 - R - T panel; the bound still fails a band that
    # blankets the figure.
    check("without drowning the panel",
          float((delta.max(axis=2) > 0.004).mean()) < 0.60,
          f"{100*float((delta.max(axis=2) > 0.004).mean()):.1f}% of pixels touched")
except Exception as exc:
    check("the shading renders", False, f"{type(exc).__name__}: {exc}")


print()
print("15. The executable's name carries its version")

import re as _re
from tmm.version import EXECUTABLE, RELEASE_DATE, __version__

check("the name is derived from the version",
      EXECUTABLE == f"OptiQE-{__version__}.exe", EXECUTABLE)
check("so it cannot name a different release than it is",
      __version__ in EXECUTABLE)

spec = (ROOT / "build_v5.spec").read_text(encoding="utf-8")
check("the spec asks version.py rather than repeating the name",
      "_EXE_STEM" in spec and "from tmm.version import EXECUTABLE" in spec)
check("and no longer hardcodes one", "name='OptiQE-5'," not in spec)

pub = (ROOT / "tools" / "publish_to_drive.py").read_text(encoding="utf-8")
check("the publisher reads it from the same place",
      "from tmm.version import EXECUTABLE" in pub)
# 5.3 reverses this on request: a new version erases the one before it, in
# dist and in the shared folder both, so there is never a question of which
# file to run. Drive keeps a deleted file in its own trash.
check("the publisher deletes superseded executables",
      "def sweep_old" in pub and "keep-old" in pub)
check("and refuses to publish a build older than its sources",
      "def check_fresh" in pub and "stale build" in pub)

for doc in ("README.md", "QUICKSTART.md", "main.py"):
    body = (ROOT / doc).read_text(encoding="utf-8")
    check(f"{doc} does not pin a version in the file name",
          "OptiQE-5.exe" not in body)

cff = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
m = _re.search(r'^version:\s*"([^"]+)"', cff, _re.M)
check("CITATION.cff carries this version", m and m.group(1) == __version__,
      m.group(1) if m else "no version line")
d = _re.search(r'^date-released:\s*"([^"]+)"', cff, _re.M)
check("and this release date", d and d.group(1) == RELEASE_DATE,
      d.group(1) if d else "none")

import importlib
_sb = importlib.import_module("stamp_build") if "tools" in sys.path else None
check("the build keeps it that way",
      "sync_citation" in (ROOT / "tools" / "stamp_build.py").read_text(encoding="utf-8"))


print()
print("16. Hand-set fit ranges take effect, and say so")

from tmm.collection import HAND_SET_PREFIX, strong_fit

# the library honors an override and never silently reverts to the search
rng2 = np.random.default_rng(5)
a_cm = np.linspace(4e5, 5e3, 90)
iqe2 = 0.95 - 4e-4 * (1e7 / a_cm) + rng2.normal(0, 0.002, 90)
auto = strong_fit(a_cm, iqe2, 500.0)
hand = strong_fit(a_cm, iqe2, 500.0, window=(30.0, 90.0))
check("a hand-set window changes the answer",
      np.isfinite(hand.fc0) and abs(hand.fc0 - auto.fc0) > 1e-9,
      f"auto {auto.fc0:.4f} -> hand {hand.fc0:.4f}")
check("and the window it used is the one asked for",
      30.0 <= hand.window_nm[0] and hand.window_nm[1] <= 90.0,
      f"{hand.window_nm[0]:.1f}-{hand.window_nm[1]:.1f} nm")
check("and it says the window was supplied",
      hand.message.startswith(HAND_SET_PREFIX), hand.message[:40])

empty = strong_fit(a_cm, iqe2, 500.0, window=(1.0, 3.0))
check("an unusable window refuses rather than falling back to the search",
      not np.isfinite(empty.fc0), f"fc0 {empty.fc0}")
check("and says how many points it found",
      "point" in empty.message, empty.message[:50])

# the interface separates the confirmation from the warnings
ct_src = Path(_ct.__file__).read_text(encoding="utf-8")
check("the status line has a heading of its own for it",
      "Hand-set fit windows in force" in ct_src)
check("and no longer files it under warnings",
      "HAND_SET_PREFIX" in ct_src)
check("the tab says which analyses are armed before the run",
      "_sync_range_summary" in ct_src and "Set by hand: " in ct_src)


print()
print("17. Landscape in whole nanometers, and one gap per number")

from tmm.landscape import Axis, LandscapeResult, summarize

ax1 = Axis("d1", np.linspace(110.0, 130.0, 5), "d[1] ITO (nm)")
ax2 = Axis("d3", np.linspace(223.542, 235.0, 5), "d[3] absorber (nm)")
cost = np.full((5, 5), 0.09)
cost[2, 3] = 0.0835432
lr = LandscapeResult(axes=[ax1, ax2], cost=cost,
                     extras={"mean R": np.full((5, 5), 0.248582)})
text = " ".join(summarize(lr))
check("no thickness carries decimals", "232.708" not in text and "223.542" not in text,
      text.split(".")[0][:60])
import re as _re3
for m in _re3.finditer(r"\(nm\)[^=:]*[=:]\s*([0-9]+(?:\.[0-9]+)?)", text):
    check(f"the value {m.group(1)} is whole", "." not in m.group(1), m.group(1))
check("a non-nm extra keeps its digits", "0.2486" in text, text[-90:])

from gui.collection_tab import _named_gap_ev
check("a gap in a material name is read back",
      _named_gap_ev("FA [1.58] (Subedi 2018)") == 1.58)
check("and a bracket holding something else is not",
      _named_gap_ev("Glass [soda-lime, 10 ppm Fe] (Vogt 2016)") is None)
check("nor a thickness in the name",
      _named_gap_ev("MoO evaporated 20 nm (Nasser 2021)") is None)
ct2 = Path(_ct.__file__).read_text(encoding="utf-8")
check("the gap line explains the bracket when the two differ",
      "is its E04, a" in ct2)


print()
if _failures:
    print(f"{len(_failures)} FAILED: " + ", ".join(_failures))
    sys.exit(1)
print("all checks passed")

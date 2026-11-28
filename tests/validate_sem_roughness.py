"""
Roughness from SEM (5.4.4): Kurt Taretto's cross-section analysis, and the
window that drives it from the Fit R / T tab.

The analysis is checked on a synthetic micrograph whose three interfaces are
drawn with a known rms roughness and correlation length, blurred and given
noise the way a real image is. The trace has to give back what was drawn; the
window has to get there from clicks and pickers, and hand one interface's sigma
and Lc to the fit.
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d

from tmm import sem_roughness as sem

_failures = []


def check(label, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {label:62} {detail}")
    if not ok:
        _failures.append(label)


rng = np.random.default_rng(5)
W, H, NM = 1200, 320, 4.0
TRUTH = [(80, 3.0, 25.0), (170, 6.0, 40.0), (250, 2.0, 15.0)]   # row, sigma px, Lc px
LEVELS = [60, 180, 95, 210]


def profile(sigma_px, lc_px):
    z = gaussian_filter1d(rng.normal(size=W * 3), lc_px / np.sqrt(2))[W:2 * W]
    return z / z.std() * sigma_px


rows = np.arange(H)[:, None]
img = np.full((H, W), float(LEVELS[0]))
drawn = []
for j, (y0, s, lc) in enumerate(TRUTH):
    p = y0 + profile(s, lc)
    drawn.append(p)
    img = np.where(rows >= p[None, :], LEVELS[j + 1], img)
img = gaussian_filter(img, 1.2) + rng.normal(0, 6, img.shape)

print("the analysis, on a micrograph with known interfaces")
bands = [[y0 - 25, y0 + 25] for y0, _, _ in TRUTH]
pols = [sem.suggest_polarity(img, b) for b in bands]
check("the polarity is read off each band correctly",
      pols == ["dark_to_bright", "bright_to_dark", "dark_to_bright"], str(pols))
cfg = {"nm_per_px": NM, "interfaces": [
    {"name": f"L{j}/L{j + 1}", "band": b, "polarity": p}
    for j, (b, p) in enumerate(zip(bands, pols))]}
res = sem.analyse(img, cfg)
for (y0, s, lc), iface, p in zip(TRUTH, res["interfaces"], drawn):
    ref = sem.roughness_stats(p, NM)
    check(f"{iface['name']}: sigma within 5 % of what was drawn",
          abs(iface["sigma_nm"] / ref["sigma_nm"] - 1) < 0.05,
          f"{iface['sigma_nm']:.1f} against {ref['sigma_nm']:.1f} nm")
    check(f"{iface['name']}: Lc within 10 %",
          abs(iface["Lc_nm"] / ref["Lc_nm"] - 1) < 0.10,
          f"{iface['Lc_nm']:.0f} against {ref['Lc_nm']:.0f} nm")
check("the roughest interface is flagged", res["interfaces"][1]["is_roughest"])
mean_1 = float(np.mean(drawn[1] - drawn[0])) * NM
check("a layer's mean thickness comes back",
      abs(res["layers"][0]["thickness_mean_nm"] - mean_1) < 2.0,
      f"{res['layers'][0]['thickness_mean_nm']:.1f} against {mean_1:.1f} nm")
check("interfaces named without a slash still name their layers",
      sem.analyse(img, {"nm_per_px": NM, "interfaces": [
          {"name": "a", "band": bands[0], "polarity": pols[0]},
          {"name": "b", "band": bands[1], "polarity": pols[1]}]})["layers"][0]["name"]
      == "below a")

print()
print("a guide against two edges close together (5.4.5)")
# The case that went wrong on a real micrograph: an undulating film top, and a
# dim region just above part of it, the tops of grains behind the cleave. A band
# narrow enough to hold one edge cannot follow the undulation; a guide can.
W2, H2 = 1200, 260
top = 150 + 12 * np.sin(np.arange(W2) / 90.0) + profile(1.5, 12.0)[:W2]
img2 = np.zeros((H2, W2))
rows2 = np.arange(H2)[:, None]
dome = (np.arange(W2) > 500) & (np.arange(W2) < 800)
img2 = np.where(rows2 >= (top - 22)[None, :], np.where(dome[None, :], 35.0, 0.0), img2)
img2 = np.where(rows2 >= top[None, :], 160.0, img2)
img2 = gaussian_filter(img2, 1.2) + rng.normal(0, 4, img2.shape)
gx = list(range(0, W2, 100)) + [W2 - 1]
gy = [float(top[x]) + rng.normal(0, 3) for x in gx]       # clicks a few rows off
guided = sem.analyse(img2, {"nm_per_px": NM, "interfaces": [
    {"name": "top", "polarity": "dark_to_bright",
     "guide": {"x": gx, "y": gy, "half_width": 12}}]})["interfaces"][0]
dev = np.abs(guided["rows_px"] - top)
check("a guide keeps the trace on the edge it was drawn along",
      float(np.percentile(dev, 99)) < 2.0 and not guided["band_touched"],
      f"99th percentile {np.percentile(dev, 99):.2f} px off")
narrow = sem.analyse(img2, {"nm_per_px": NM, "interfaces": [
    {"name": "top", "polarity": "dark_to_bright", "band": [145, 155]}]})["interfaces"][0]
check("a band too narrow for the undulation is caught, column by column",
      narrow["band_touched"] and len(narrow["touch_columns"]) > 100,
      f"{len(narrow['touch_columns'])} columns")

print()
print("the window")
from PySide6.QtWidgets import QApplication, QMessageBox

app = QApplication.instance() or QApplication([])
QMessageBox.warning = staticmethod(lambda *a, **k: None)
from gui.main_window import MainWindow

win = MainWindow()

win.editor.load_reference_stack()  # new windows start with Air alone (2026-11-20)
app.processEvents()
win.compute()
app.processEvents()
panel = win.editor
# 5.4.7: the button moved to the Stack definition tab, beside Load
check("the Stack definition tab carries the button", hasattr(panel, "sem_btn")
      and panel.sem_btn.text() == "Analyze SEM x-section"
      and panel.sem_btn.property("tool") is True)
panel.sem_btn.click()
app.processEvents()
dlg = panel._sem_window
check("one click opens the window", dlg is not None and dlg.isVisible())
dlg.load_array(img, "synthetic")
dlg.bar_nm.setValue(1000.0)
dlg.bar_px.setValue(250.0)
check("the scale is the bar's nm over its pixels", abs(dlg.nm_per_px() - 4.0) < 1e-12)


class _Click:
    def __init__(self, ax, x, y, button=1):
        self.inaxes, self.xdata, self.ydata = ax, x, y
        self.button, self.dblclick = button, False


ax = dlg.img_canvas.axes[0]
dlg._start_mode("scale")
dlg._on_click(_Click(ax, 100.0, 300.0))
dlg._on_click(_Click(ax, 350.0, 301.0))
check("two clicks on the scale bar measure it", abs(dlg.bar_px.value() - 250.0) < 1e-9,
      f"{dlg.bar_px.value():.1f} px")
for (y0, _, _) in TRUTH:
    dlg._start_mode("guide")
    for x in (900.0, 100.0, 500.0):                 # in any order
        dlg._on_click(_Click(ax, x, float(y0)))
    dlg._on_click(_Click(ax, 500.0, float(y0), button=3))    # right-click ends it
check("clicks along an interface add it, a right-click ends it",
      dlg.table.rowCount() == 3
      and [r["guide"]["x"] for r in dlg._rows()] == [[100.0, 500.0, 900.0]] * 3)
check("each starts with a corridor of the default width",
      all(r["guide"]["half_width"] == 20 for r in dlg._rows()))
above, below = dlg.table.cellWidget(0, 4), dlg.table.cellWidget(0, 5)
above.setCurrentIndex(above.findText("Spiro-OMeTAD (Chen 2015)"))
mapi = next(n for n in win.db.names if n.startswith("MAPbI₃ ["))
below.setCurrentIndex(below.findText(mapi))
dlg._run()
app.processEvents()
r = dlg.result
check("the window's guided run finds the interfaces the band run found",
      r is not None and all(abs(a["sigma_nm"] / b["sigma_nm"] - 1) < 0.02
                            for a, b in zip(r["interfaces"], res["interfaces"])),
      ", ".join(f"{a['sigma_nm']:.1f}/{b['sigma_nm']:.1f}"
                for a, b in zip(r["interfaces"], res["interfaces"])) if r else "")
sc = r["interfaces"][0]["scatter"] if r else None
check("materials picked from the library give a scattering estimate",
      sc is not None and "error" not in sc and sc["n_pairs"] > 1,
      f"{sc['n_pairs']} dataset pairs" if sc and "error" not in sc else str(sc))
check("and the report is shown", "INTERFACES" in dlg.report_box.toPlainText())
table = dlg.clipboard_text().split("\n")
check("the copy is a table of the interfaces and layers",
      table[0].startswith("interface\tsigma (nm)") and len(table) == 1 + 3 + 1 + 1 + 2,
      f"{len(table)} lines")
import tempfile

import matplotlib

backend_before = matplotlib.get_backend()
with tempfile.TemporaryDirectory() as out:
    sem.write_outputs(r, out, img, plot=True)
    written = sorted(os.listdir(out))
check("the export writes Kurt's files and the overview figure",
      {"profiles.csv", "summary.csv", "report.txt", "overview.png",
       "scattering_by_nk_pair.csv"} <= set(written), ", ".join(written))
check("without switching the program's plotting backend",
      matplotlib.get_backend() == backend_before, matplotlib.get_backend())
dlg.apply_combo.setCurrentIndex(1)
# No interface of the stack is rough yet, so Apply asks which one it is; the
# answer here is the second.
from PySide6.QtWidgets import QInputDialog
QInputDialog.getItem = staticmethod(lambda *a, **k: (a[3][1], True))
dlg._apply()
idx, s_val, l_val = panel.rough_interface()
check("one interface's sigma and Lc go to the stack's rough interface",
      idx is not None and panel.layer_of_row(idx) == 1
      and abs(s_val - round(r["interfaces"][1]["sigma_nm"])) < 1e-9
      and abs(l_val - round(r["interfaces"][1]["Lc_nm"])) < 1e-9,
      f"interface {idx}, σ {s_val} nm, Lc {l_val} nm")

# a corridor too narrow is caught, shown, and widened on request
asked = []
QMessageBox.question = staticmethod(
    lambda *a, **k: asked.append(a[1]) or QMessageBox.StandardButton.Yes)
dlg.table.cellWidget(1, 2).setValue(3)       # interface 2 undulates by 6 px
dlg._run()
app.processEvents()
check("a trace running along its corridor raises a question, not a report line",
      asked and asked[0] == "Trace touches its search corridor", str(asked[:1]))
check("and widening until it fits clears it",
      dlg.table.cellWidget(1, 2).value() > 3
      and not dlg.result["interfaces"][1]["band_touched"],
      f"corridor ± {dlg.table.cellWidget(1, 2).value()} rows")

# 5.4.7: the image and its traces are saved with the project and come back
import json
import tempfile
from tmm import project as project_io
st = dlg.state()
check("the window's state carries the image and every interface",
      st is not None and st["image_png"] and len(st["interfaces"]) == dlg.table.rowCount(),
      f"{len(st['image_png']) // 1024 if st else 0} kB of PNG, "
      f"{len(st['interfaces']) if st else 0} interfaces")
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "p.oqe"
    project_io.save_project(str(path), stack=panel.get_stack(), materials={}, sem=st)
    back = project_io.load_project(str(path))
check("and survives a project round trip", back.get("sem") == json.loads(json.dumps(st)))
from gui.sem_roughness_dialog import SemRoughnessDialog
fresh = SemRoughnessDialog(panel.db, panel.sources, on_apply=lambda *a: None)
fresh.apply_state(back["sem"])
check("reopened, the image is the same, pixel for pixel",
      fresh.image is not None and np.array_equal(fresh.image,
                                                 np.clip(np.rint(dlg.image), 0, 255)))
check("with the scale and every guide",
      fresh.bar_px.value() == dlg.bar_px.value()
      and [r["guide"] for r in fresh._rows()] == [r["guide"] for r in dlg._rows()],
      f"{fresh.table.rowCount()} interfaces")
fresh.apply_state(None)
check("and a project without one clears the window", fresh.image is None
      and fresh.table.rowCount() == 0)
panel.set_sem_state(st)
check("the stack editor hands a project's state to its open window",
      panel.sem_state() == st)
fresh.close()
dlg.close()

print()
if _failures:
    print(f"{len(_failures)} FAILED: " + ", ".join(_failures))
    sys.exit(1)
print("all checks passed")

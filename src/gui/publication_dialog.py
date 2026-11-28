"""
Publication report (5.4.7): pick what was used, write it as a Word document.

The dialog lists every part of the program that can contribute, ticks the ones
that hold a result, and grays out the ones that have nothing to report yet,
saying why. What it writes is tmm.publication's Report: one section per ticked
part, a numbered reference list with DOIs as links, the figures as they are on
screen (redrawn in the light theme for print), and a draft methods paragraph.
Beside the .docx it can write the references as BibTeX, RIS and a list of DOIs
for a citation manager.

Each section is gathered on its own, so one that cannot be read says so in the
report rather than stopping it.
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from PySide6.QtWidgets import (
    QCheckBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QGroupBox,
    QLabel, QLineEdit, QMessageBox, QVBoxLayout,
)

from tmm import publication as pub
from tmm.photocurrent import jsc_mA_cm2
from tmm.version import APP_NAME, __version__


def _num(v, fmt="{:.4g}"):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return "-"
    return fmt.format(v) if np.isfinite(v) else "-"


def _pm(value, err, fmt="{:.4g}"):
    s = _num(value, fmt)
    if s == "-":
        return s
    e = _num(err, fmt)
    return s if e == "-" else f"{s} ± {e}"


def _material(name: str) -> str:
    """A dataset key as a material: "MAPbI₃ [1.61] (Haddad 2020)" is MAPbI₃."""
    import re
    name = re.sub(r"\s*\([^)]*\)\s*$", "", name or "")
    return re.sub(r"\s*\[[^\]]*\]", "", name).strip()


#: Print width of a report figure, in inches: the 16.5 cm the page gives it.
PRINT_WIDTH_IN = 6.5


def _print_size(figure) -> tuple:
    """(width, height) in inches for print, from the figure's panel grid.

    Not from the screen: an on-screen canvas is whatever shape its splitter
    left it, and a narrow one with its legend across the top collapsed to a
    sliver in the first reports (5.4.7, found by the executable's self-test).
    Three or more panels across are drawn wider than the page and scaled down
    to it, so their titles do not run into each other.
    """
    rows = cols = 1
    for ax in figure.axes:
        spec = ax.get_subplotspec() if hasattr(ax, "get_subplotspec") else None
        if spec is None:
            continue
        grid = spec.get_gridspec()
        rows, cols = max(rows, grid.nrows), max(cols, grid.ncols)
    width = PRINT_WIDTH_IN if cols <= 2 else 3.0 * cols
    panel = width / cols
    if cols == 1:
        per_row = 0.62 * width if rows == 1 else 0.42 * width
    else:
        per_row = 0.9 * panel if rows == 1 else 0.8 * panel
    return width, min(rows * per_row, 9.0)


def _png(figure) -> bytes:
    """The figure at print size and 200 dpi; its on-screen size is restored."""
    w0, h0 = figure.get_size_inches()
    figure.set_size_inches(*_print_size(figure), forward=False)
    buf = io.BytesIO()
    try:
        figure.savefig(buf, format="png", dpi=200, facecolor="white", bbox_inches="tight")
    finally:
        figure.set_size_inches(w0, h0, forward=False)
        figure.canvas.draw_idle()
    return buf.getvalue()


def _figure_of(obj):
    if obj is None:
        return None
    fig = getattr(obj, "figure", None)
    if fig is None and hasattr(obj, "canvas"):
        fig = getattr(obj.canvas, "figure", None)
    if fig is None or not fig.axes or not any(ax.has_data() for ax in fig.axes):
        return None
    return fig


class PublicationDialog(QDialog):
    """Checkboxes for what to include, then a .docx."""

    #: (key, label, tooltip)
    PARTS = [
        ("software", "Software and method",
         "The program, its version and the method paper it implements, cited."),
        ("stack", "Optical stack",
         "Every layer with its dataset, thickness and optical treatment, the "
         "wavelength grid, the illumination, roughness and thickness spread."),
        ("nk", "Optical constants and their sources",
         "Each layer's n,k dataset: the publication it comes from with its DOI, "
         "how its provenance was checked, its Kramers-Kronig and sub-gap grades "
         "and the range it covers."),
        ("operation", "Solar operation results",
         "The photocurrents (including Jsc,EQE when fC(x) is calculated), the "
         "front-stack transmittances and the photocurrent absorbed in each layer."),
        ("fit", "Fit R / T",
         "The thicknesses fitted to measured R and T, with the fit's cost and "
         "any parameter that stopped on its bracket."),
        ("iqe", "IQE analysis",
         "Per device: fC(0) with its statistical and systematic errors, fC'(0), "
         "the average collection efficiency, the Urbach energy, the fit windows "
         "and whether they were shared by all devices."),
        ("fc", "Collection model fC(x)",
         "The model and its equation, every parameter with its error and whether "
         "it was fitted, the wavelength window of the fit and its quality."),
        ("nkfit", "n,k extraction from R and T",
         "The oscillator fit of a film's n and k: sample, model, thickness and "
         "fit quality."),
        ("kk", "Kramers-Kronig transform",
         "The transform that produced an n from a k, or the reverse."),
        ("sem", "Roughness from SEM",
         "Each traced interface's rms roughness and correlation length, and the "
         "image scale."),
        ("checks", "Consistency checks",
         "The checks of the Consistency tab, run when the report is written: the "
         "headline and every warning and failure with what it found and what to "
         "change, and how many passed."),
    ]

    def __init__(self, window):
        super().__init__(window)
        self.window_ = window
        from . import i18n
        self.setWindowTitle(i18n.tr("Publication report"))
        self.resize(640, 640)
        layout = QVBoxLayout(self)
        intro = QLabel(
            "Writes a Word document with everything needed to report this work: "
            "the model, the stack, where every n and k came from with its DOI, "
            "the fit windows and parameters with their errors. Tick what you used; "
            "parts with nothing to report yet are grayed out and say why.")
        intro.setWordWrap(True)
        layout.addWidget(intro)

        form = QFormLayout()
        self.title_edit = QLineEdit(f"{APP_NAME} modeling details")
        form.addRow("Title", self.title_edit)
        layout.addLayout(form)

        box = QGroupBox("Include")
        col = QVBoxLayout(box)
        self.checks = {}
        for key, label, tip in self.PARTS:
            cb = QCheckBox(label)
            reason = self._unavailable(key)
            cb.setEnabled(reason is None)
            cb.setChecked(reason is None)
            # a grayed-out part's tooltip is put together here, so it is
            # translated here, piece by piece, and the walk below leaves it be
            cb.setToolTip(tip if reason is None else
                          f"{i18n.tr(tip)}<br><br><b>{i18n.tr('Nothing to report yet:')}"
                          f"</b> {i18n.tr(reason)}")
            col.addWidget(cb)
            self.checks[key] = cb
        layout.addWidget(box)

        opts = QGroupBox("Options")
        ocol = QVBoxLayout(opts)
        self.figures_check = QCheckBox("Figures of the included parts, as on screen")
        self.figures_check.setChecked(True)
        self.notes_check = QCheckBox("Each dataset's full provenance note")
        self.notes_check.setToolTip(
            "The note the Sources window shows for each dataset: how it was "
            "digitized or imported and what to know before using it. Long, but "
            "it is the supporting information a referee may ask for.")
        self.methods_check = QCheckBox("A draft methods paragraph")
        self.methods_check.setChecked(True)
        self.methods_check.setToolTip(
            "A paragraph built from the choices above, with the reference numbers "
            "in place, to edit into a manuscript. It is a draft: read it.")
        self.bib_check = QCheckBox("Also write the references for a citation manager "
                                   "(.bib, .ris and a list of DOIs)")
        self.bib_check.setChecked(True)
        for cb in (self.figures_check, self.notes_check, self.methods_check, self.bib_check):
            ocol.addWidget(cb)
        layout.addWidget(opts)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        self.write_btn = buttons.addButton("Write Word document...",
                                           QDialogButtonBox.ButtonRole.AcceptRole)
        buttons.accepted.connect(self._write)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        # built after the main window's language walk, so it walks itself
        i18n.retranslate(self)

    # -- availability -------------------------------------------------------
    def _unavailable(self, key):
        w = self.window_
        if key == "software":
            return None
        if key in ("stack", "nk"):
            return None if w.last_stack is not None else "compute the stack first"
        if key == "operation":
            return None if w.last_result is not None else "compute the stack first"
        if key == "fit":
            fp = getattr(w, "fit_page", None)
            return None if getattr(fp, "fit_result", None) is not None else \
                "no thickness fit has been run on Fit R / T"
        if key == "iqe":
            return None if getattr(w.collection_tab, "results", None) else \
                "no IQE analysis has been run"
        if key == "fc":
            fc = w.fc_tab
            return None if (getattr(fc, "last_fit", None) is not None
                            or getattr(fc, "calculated_fc", None) is not None) else \
                "neither Calculate nor Fit has been run on the Collection Model tab"
        if key == "nkfit":
            return None if getattr(w.nk_extract_tab, "result", None) is not None else \
                "no n,k fit has been run"
        if key == "kk":
            return None if getattr(w.kk_tab, "result", None) is not None else \
                "no Kramers-Kronig transform has been run"
        if key == "sem":
            win = getattr(w.editor, "_sem_window", None)
            return None if getattr(win, "result", None) else "no SEM analysis has been run"
        if key == "checks":
            return None if w.last_result is not None else "compute the stack first"
        return None

    def selected(self) -> list:
        return [k for k, cb in self.checks.items() if cb.isChecked() and cb.isEnabled()]

    # -- the report ---------------------------------------------------------
    def build(self) -> pub.Report:
        report = pub.Report(title=self.title_edit.text().strip() or f"{APP_NAME} report")
        self.refs = report.references
        self.figs = self.figures_check.isChecked()
        self.facts = {}
        # the software first, so it is reference 1 and the method paper 2
        self.refs.cite(pub.SOFTWARE_REFERENCE)
        self.refs.cite(pub.METHOD_REFERENCE, pub.METHOD_DOI)
        builders = {"software": self._software, "stack": self._stack, "nk": self._nk,
                    "operation": self._operation, "fit": self._fit, "iqe": self._iqe,
                    "fc": self._fc, "nkfit": self._nkfit, "kk": self._kk, "sem": self._sem,
                    "checks": self._checks}
        restyled = False
        theme = getattr(self.window_, "theme_mode", "light")
        if self.figs and theme != "light":
            from .theme import restyle_figures
            restyle_figures(self.window_, "light")
            restyled = True
        try:
            for key in self.selected():
                label = next(lbl for k, lbl, _ in self.PARTS if k == key)
                section = pub.Section(label)
                try:
                    builders[key](section)
                except Exception as exc:  # noqa: BLE001
                    section.p(f"This part could not be read: {exc}")
                report.sections.append(section)
        finally:
            if restyled:
                from .theme import restyle_figures
                restyle_figures(self.window_, theme)
        if self.methods_check.isChecked():
            section = pub.Section("Draft methods paragraph")
            section.p(self._methods_text())
            report.sections.insert(0, section)
        return report

    def _add_figure(self, section, obj, caption):
        if not self.figs:
            return
        fig = _figure_of(obj)
        if fig is not None:
            section.figure(pub.Figure(_png(fig), caption))

    def _software(self, s):
        s.p(f"Optical modeling and charge-collection analysis were performed with "
            f"{APP_NAME} version {__version__} [1], which implements the method of "
            f"Taretto et al. [2]. The optical response of the layer stack is solved "
            f"with the transfer-matrix method at normal incidence. Layers flagged "
            f"incoherent, and thick windows at either end, are solved as intensity "
            f"(incoherent) layers, which is what a layer much thicker than the "
            f"coherence length of the light does; the absorber is always solved "
            f"coherently, because its generation profile is its optical field.")

    def _layer_rows(self):
        st = self.window_.last_stack
        ed = self.window_.editor
        layers, th = st["layers"], st["thicknesses"]
        inc = st.get("incoherentLayers") or [False] * len(layers)
        rows = []
        for i, (m, d) in enumerate(zip(layers, th)):
            last = i == len(layers) - 1
            if i == 0 and ed.is_front_glass():
                thick, treat = f"{st['dGlassmm']:g} mm", "incoherent slab (front)"
            elif last and st.get("isBackGlass"):
                thick, treat = f"{st['dBackmm']:g} mm", "incoherent slab (back)"
            elif i == 0 or last:
                thick, treat = "semi-infinite", "ambient"
            else:
                thick = f"{d:.0f} nm" if d >= 1 else f"{d:g} nm"
                treat = "incoherent" if inc[i] else "coherent"
            role = "absorber" if i == st["activeLayer"] else ""
            rows.append([str(i), m, thick, treat, role])
        return rows

    def _stack(self, s):
        w, st = self.window_, self.window_.last_stack
        rows = self._layer_rows()
        # in prose the material, not the dataset key: the datasets are cited
        self.facts["stack"] = " / ".join(
            f"{_material(r[1])} ({r[2]})" for r in rows if r[2] not in ("semi-infinite",))
        s.table(pub.Table(["#", "Layer (dataset)", "Thickness", "Optics", "Role"], rows,
                          "The optical stack, from the illuminated side."))
        light = w.spectrum_combo.currentText()
        items = [f"Wavelength grid: {st['lambdaMin']:.0f} to {st['lambdaMax']:.0f} nm "
                 f"in steps of {st['lambdastep']:g} nm.",
                 f"Illumination: {light}, {w.intensity_spin.value():g} "
                 f"{getattr(w, 'unit_combo', None).currentText() if getattr(w, 'unit_combo', None) else ''}".rstrip() + "."]
        if st.get("roughInterface") is not None and st.get("roughSigma", 0) > 0:
            k = st["roughInterface"]
            items.append(f"Rough interface between {st['layers'][k]} and "
                         f"{st['layers'][k + 1]}: rms roughness {st['roughSigma']:.0f} nm, "
                         f"correlation length {st['roughLc']:.0f} nm (scalar scattering "
                         f"correction).")
        if st.get("spreadLayer") is not None and st.get("spreadSigma", 0) > 0:
            items.append(f"Gaussian thickness spread on {st['layers'][st['spreadLayer']]}: "
                         f"σ = {st['spreadSigma']:.0f} nm; R, T and A are averaged over it.")
        s.bullets(items)

    def _nk(self, s):
        w = self.window_
        st = w.last_stack
        seen, rows, notes = set(), [], []
        cited = []
        for m in st["layers"]:
            if m in seen:
                continue
            seen.add(m)
            src = w.sources.get(m)
            if src is None:
                rows.append([m, "-", "-", "not in the Sources sheet", "-", "-", "-"])
                continue
            n = self.refs.cite(src.reference, src.doi) if (src.reference or src.doi) else 0
            if n:
                cited.append(n)
            doi = pub.clean_doi(src.doi)
            try:
                lo, hi = w.db.coverage_nm(m)
                rng = f"{lo:.0f}-{hi:.0f}"
            except Exception:  # noqa: BLE001
                rng = "-"
            rows.append([m, f"[{n}]" if n else "-",
                         pub.Link(doi, f"https://doi.org/{doi}") if doi else "-",
                         src.status, src.kk or "-", (src.sub_gap or "-").split(" (")[0], rng])
            if self.notes_check.isChecked() and src.note:
                notes.append(f"{m}: {src.note}")
        self.facts["nk_refs"] = sorted(set(cited))
        s.p("Each layer's refractive index n and extinction coefficient k were taken "
            "from the datasets below. The provenance status says how the dataset was "
            "checked against its source (exact: the published numbers; close: a "
            "digitized figure; declared: as supplied by the source). KK is the "
            "Kramers-Kronig self-consistency of n and k; the sub-gap grade is how far "
            "absorption falls below the material's edge.")
        s.table(pub.Table(["Dataset", "Ref.", "DOI", "Provenance", "KK", "Sub-gap",
                           "Data range (nm)"], rows,
                          "Optical constants used for each layer, and their sources."))
        s.bullets(notes)

    def _operation(self, s):
        w = self.window_
        res, st, lam = w.last_result, w.last_stack, w.last_lam
        flux = w.last_flux if getattr(w, "last_flux", None) is not None else w.flux_for(lam)
        jl = [jsc_mA_cm2(res.layer_absorbance[i], flux, lam) for i in range(len(st["layers"]))]
        active = st["activeLayer"]
        total = sum(jl)
        eqe_val, eqe_note = w.jsc_eqe()
        rows = [["Jsc,max total (all layers)", _num(total, "{:.2f}")],
                ["Jsc,max absorber (ceiling)", _num(jl[active], "{:.2f}")],
                ["Parasitic (all other layers)", _num(total - jl[active], "{:.2f}")],
                ["Front layer", _num(jl[0], "{:.2f}")],
                ["Jsc,EQE (from fC(x))", _num(eqe_val, "{:.2f}") if eqe_val is not None
                 else f"- ({eqe_note})"]]
        self.facts["jsc_abs"] = jl[active]
        self.facts["jsc_eqe"] = eqe_val
        s.table(pub.Table(["Quantity", "mA/cm²"], rows,
                          f"Photocurrents under {w.spectrum_combo.currentText()}."))
        per = [[str(i), m, _num(v, "{:.3f}"), _num(100 * v / total if total else np.nan, "{:.1f}")]
               for i, (m, v) in enumerate(zip(st["layers"], jl)) if v > 0]
        s.table(pub.Table(["#", "Layer", "Absorbed, mA/cm²", "Share, %"], per,
                          "Photocurrent absorbed in each layer (the loss budget)."))
        self._add_figure(s, w.rta_plot, "Reflectance, transmittance and absorptance of the stack.")
        self._add_figure(s, w.parasitic_plot, "Absorptance of each layer.")
        self._add_figure(s, w.profile_plot, "Generation profile across the stack.")

    def _fit(self, s):
        fp = self.window_.fit_page
        r = fp.fit_result
        mats = getattr(fp, "materials", None) or self.window_.last_stack["layers"]
        rows = []
        for i, v in r.fitted_thicknesses.items():
            start = r.x0.get(i) if getattr(r, "x0", None) else None
            flag = f"on its {r.at_bound[i]}imum bracket" if i in r.at_bound else ""
            rows.append([str(i), mats[i] if i < len(mats) else "?",
                         _num(start, "{:.1f}"), _num(v, "{:.1f}"), flag])
        s.table(pub.Table(["#", "Layer", "Start, nm", "Fitted, nm", "Note"], rows,
                          "Thicknesses fitted to the measured reflectance and transmittance."))
        items = [f"Fit window: {float(np.min(r.lam)):.0f} to {float(np.max(r.lam)):.0f} nm.",
                 f"Converged: {'yes' if r.success else 'no'}; final cost (sum of squared "
                 f"residuals) {r.cost:.4g}."]
        if r.fitted_sigma is not None:
            items.append(f"Interface roughness fitted: σ = {r.fitted_sigma:.1f} nm.")
        if r.fitted_spread_nm is not None:
            items.append(f"Thickness spread fitted: σ = {r.fitted_spread_nm:.1f} nm.")
        if getattr(r, "alternatives", None):
            best = r.cost if r.cost > 0 else np.nan
            ratio = r.alternatives[0][1] / best if np.isfinite(best) else np.nan
            items.append(f"Other fringe orders the global search found: "
                         f"{len(r.alternatives)}; the next best costs {_num(ratio, '{:.2f}')} "
                         f"times the one reported.")
        s.bullets(items)
        self._add_figure(s, getattr(fp, "plot", None), "Measured and fitted R and T.")

    def _iqe(self, s):
        ct = self.window_.collection_tab
        results = ct.results
        rows = []
        for r in results:
            st = r.strong
            syst = (f"{_num(st.fc0_lo, '{:.3f}')}-{_num(st.fc0_hi, '{:.3f}')}"
                    if np.isfinite(st.fc0_lo) else "-")
            win = (f"{st.window_nm[0]:.0f}-{st.window_nm[1]:.0f}" if st.window_nm else "-")
            eu = r.urbach.EU_eV * 1000 if np.isfinite(r.urbach.EU_eV) else np.nan
            fitted = ", ".join(f"[{i}] {v:.1f} nm" for i, v in r.fitted_thicknesses.items())
            rows.append([r.label, _pm(st.fc0, st.fc0_se, "{:.3f}"), syst, win,
                         _num(st.fc_prime, "{:.3g}"), _num(r.weak.mean_fc, "{:.3f}"),
                         _num(eu, "{:.1f}"), fitted or "-"])
        s.p("The internal quantum efficiency is the EQE divided by the fraction of "
            "light the absorber takes, 1 - R - T - A_par, with R and T measured and "
            "the parasitic absorptance A_par from the optical model. fC(0) is the "
            "intercept of IQE against α⁻¹ in the strongly absorbed range, following "
            "Taretto et al. [2]; its first error is statistical within the window, the "
            "range beside it the spread over every window that fits as well.")
        s.table(pub.Table(["Device", "fC(0) ± stat", "fC(0) syst range", "α⁻¹ window, nm",
                           "fC'(0), 1/nm", "Mean fC (weak)", "E_U, meV", "Fitted thicknesses"],
                          rows, "IQE analysis, one row per device."))
        items = [f"Denominator: {ct.method_combo.currentText()}; thickness fit against "
                 f"{ct.fit_target_combo.currentText()}; transmittance: "
                 f"{ct.t_mode_combo.currentText()}."]
        hand = ct.fit_windows()
        if hand:
            items.append("Fit windows set by hand, common to every device: "
                         + ", ".join(f"{k} {v[0]:.4g}-{v[1]:.4g}" for k, v in hand.items()) + ".")
        if getattr(ct, "_common_windows", None):
            items.append(f"One window per analysis for all {len(results)} devices, the one "
                         f"of their own windows that fits all of them best: "
                         f"{ct.describe_common_windows()}.")
        elif len(results) > 1 and ct.separate_windows_check.isChecked():
            items.append("Each device was fitted in its own window.")
        if ct.rough_check.isChecked() and ct.sigma_spin.value() > 0:
            items.append(f"Interface roughness: σ = {ct.sigma_spin.value():.0f} nm, "
                         f"Lc = {ct.lc_spin.value():.0f} nm.")
        s.bullets(items)
        self.facts["iqe_n"] = len(results)
        self._add_figure(s, ct.plot, "IQE analysis.")

    def _fc(self, s):
        fc = self.window_.fc_tab
        model = fc.model
        fit = getattr(fc, "last_fit", None)
        s.p(f"Collection model: {model.name}. {model.description}".strip())
        if model.equation:
            s.p(f"Closed-form expression: {model.equation}, as numbered in the "
                f"{APP_NAME} documentation's collection-model section.")
        rows = []
        for key, row in fc.rows.items():
            p = row.param
            unit = "nm" if p.unit == "cm" else p.unit
            value = fit.values.get(key, row.value_cgs()) if fit is not None else row.value_cgs()
            err = (fit.stderr_scaled or fit.stderr).get(key) if fit is not None else None
            fitted = fit is not None and key in fit.free_keys
            lo, hi = row.bounds_cgs()
            rows.append([p.symbol, _pm(value * row.factor,
                                       None if err is None else err * row.factor),
                         unit, "fitted" if fitted else "fixed",
                         f"{_num(lo * row.factor)} to {_num(hi * row.factor)}" if fitted else "-"])
        s.table(pub.Table(["Parameter", "Value", "Unit", "", "Bracket"], rows,
                          f"Parameters of the {model.name} model."))
        items = [f"Fit window: {fc.lam_min.value():.0f} to {fc.lam_max.value():.0f} nm, "
                 f"the same for every device fitted.",
                 f"Fitted against: {fc.level_combo.currentText()}."]
        if fit is not None:
            items.append(f"Device: {fc.device_combo.currentText()}; converged: "
                         f"{'yes' if fit.success else 'no'}; RMSE {fit.rmse:.4g}.")
            if np.isfinite(getattr(fit, "fc0_model", np.nan)):
                items.append(f"fC(0) of the fitted model: {fit.fc0_model:.4f}.")
            if fit.at_bound:
                items.append("On its bracket: " + ", ".join(map(str, fit.at_bound)) + ".")
            if getattr(fit, "stderr_basis", ""):
                items.append(f"Errors: {fit.stderr_basis}.")
            self.facts["fc_model"] = model.name
            self.facts["fc_window"] = (fc.lam_min.value(), fc.lam_max.value())
        calc = getattr(fc, "calculated_fc", None)
        if calc is not None:
            f = np.asarray(calc["fc"], float)
            items.append(f"Calculated fC(x): fC(0) = {f[0]:.4f}, fC(d) = {f[-1]:.4f}, "
                         f"mean {f.mean():.4f}, over d = {calc['d_cm'] * 1e7:.0f} nm.")
        s.bullets(items)
        self._add_figure(s, fc.plot, "Collection efficiency fC(x) and the IQE it implies.")

    def _nkfit(self, s):
        t = self.window_.nk_extract_tab
        r = t.result
        items = [f"Substrate: {t.substrate_combo.currentText()}, {t.substrate_mm.value():g} mm, "
                 f"solved incoherently.",
                 f"Reflectance geometry: {t.r_geometry.currentText()}; transmittance "
                 f"reference: {t.t_reference.currentText()}; illuminated from the "
                 f"{t.illumination.currentText()}.",
                 f"Film thickness: {_pm(r.thickness_nm, r.thickness_sigma, '{:.1f}')} nm "
                 f"({'fitted' if t.d_free.isChecked() else 'fixed'})."]
        if t.d_spread_check.isChecked():
            items.append(f"Gaussian thickness spread: {t.d_spread.value():.0f} nm (set).")
        if t.coherence_check.isChecked():
            items.append(f"Coherence length of the measuring light: "
                         f"{t.coherence_um.value():.0f} µm (set).")
        items.append(f"Fit quality: R RMSE {100 * r.r_rmse:.2f} pp, T RMSE "
                     f"{100 * r.t_rmse:.2f} pp; reflectance scale {r.r_scale:.3f}.")
        s.p("n and k of the film were obtained by fitting a Kramers-Kronig consistent "
            "oscillator model (Tauc-Lorentz terms"
            + (" and a Drude term" if t.use_drude.isChecked() else "")
            + ") to its measured reflectance and transmittance.")
        s.bullets(items)
        if r.parameter_names and r.parameters is not None:
            sig = r.parameter_sigma if r.parameter_sigma is not None else [None] * len(r.parameters)
            s.table(pub.Table(["Parameter", "Value"],
                              [[n, _pm(v, e)] for n, v, e in zip(r.parameter_names,
                                                                 r.parameters, sig)],
                              "Fitted oscillator parameters."))
        self._add_figure(s, getattr(t, "plot", None), "n and k from the fit to R and T.")

    def _kk(self, s):
        t = self.window_.kk_tab
        s.p(f"A Kramers-Kronig transform produced {getattr(t, 'result_label', '') or 'a new dataset'} "
            f"from the other constant of the same material.")
        self._add_figure(s, getattr(t, "plot", None), "Kramers-Kronig transform.")

    def _sem(self, s):
        win = self.window_.editor._sem_window
        res = win.result
        rows = []
        for i in res.get("interfaces", []):
            rows.append([i.get("name", "?"), _num(i.get("sigma_nm"), "{:.1f}"),
                         _num(i.get("Lc_nm"), "{:.0f}")])
        s.p(f"Interface roughness was measured on a cross-sectional SEM image "
            f"({win.file_label.text()}), at {win.nm_per_px():.3g} nm per pixel.")
        s.table(pub.Table(["Interface", "rms roughness σ, nm", "Correlation length Lc, nm"],
                          rows, "Roughness of each traced interface."))

    def _checks(self, s):
        """Kurt, 2026-11-01: what the Consistency tab says, in the report. Run
        afresh so it describes the results the report holds."""
        tab = self.window_.checks_tab
        tab.run_checks()
        report = getattr(tab, "report", None)
        if report is None:
            s.p("The checks could not be run.")
            return
        s.p(report.headline())
        problems = report.problems()
        rows = [[c.status.upper(), c.name + (f" ({c.subject})" if c.subject else ""),
                 c.detail, c.meaning] for c in problems]
        s.table(pub.Table(["Result", "Check", "Found", "What it means and what to change"],
                          rows, "Warnings and failures of the consistency checks."))
        counts = report.counts()
        s.p(f"{counts.get('ok', 0)} check(s) passed and {counts.get('skip', 0)} could not be "
            f"run on these results." if problems else
            f"All {counts.get('ok', 0)} checks that could be run passed.")

    def _methods_text(self) -> str:
        f = self.facts
        parts = [f"Optical simulations were carried out with the transfer-matrix method at "
                 f"normal incidence, as implemented in {APP_NAME} (version {__version__}) [1]."]
        if f.get("stack"):
            parts.append(f"The device was modeled as {f['stack']}.")
        if f.get("nk_refs"):
            refs = ", ".join(str(n) for n in f["nk_refs"])
            parts.append(f"The complex refractive index of each layer was taken from "
                         f"the literature [{refs}].")
        parts.append("Layers much thicker than the coherence length of light were "
                     "treated incoherently.")
        if f.get("jsc_abs") is not None:
            parts.append(f"The photocurrent ceiling of the absorber under the chosen "
                         f"illumination is {f['jsc_abs']:.2f} mA cm⁻².")
        if f.get("iqe_n"):
            parts.append(f"The internal quantum efficiency of {f['iqe_n']} device(s) was "
                         f"obtained from the measured EQE and reflectance and analyzed "
                         f"following Taretto et al. [2].")
        if f.get("fc_model"):
            lo, hi = f["fc_window"]
            parts.append(f"The charge-collection efficiency profile fC(x) was described "
                         f"by the {f['fc_model']} model, fitted between {lo:.0f} and "
                         f"{hi:.0f} nm.")
        if f.get("jsc_eqe") is not None:
            parts.append(f"The photocurrent implied by fC(x) is {f['jsc_eqe']:.2f} mA cm⁻².")
        return "Draft, to be edited: " + " ".join(parts)

    # -- writing ------------------------------------------------------------
    def _write(self):
        from . import i18n
        path, _ = QFileDialog.getSaveFileName(
            self, i18n.tr("Write publication report"), "OptiQE_report.docx",
            i18n.tr("Word document") + " (*.docx)")
        if not path:
            return
        if not path.lower().endswith(".docx"):
            path += ".docx"
        try:
            written = self.write(path)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, i18n.tr("Could not write the report"), str(exc))
            return
        QMessageBox.information(self, i18n.tr("Report written"),
                                i18n.tr("Written:") + "\n"
                                + "\n".join(str(p) for p in written))
        self.accept()

    def write(self, path: str) -> list:
        """Build and write; returns the files written. Also what the tests call."""
        report = self.build()
        pub.write_docx(report, path)
        written = [Path(path)]
        if self.bib_check.isChecked() and report.references.items:
            stem = Path(path).with_suffix("")
            pub.write_bibtex(report.references, f"{stem}.bib")
            pub.write_ris(report.references, f"{stem}.ris")
            pub.write_doi_list(report.references, f"{stem}_DOIs.txt")
            written += [Path(f"{stem}.bib"), Path(f"{stem}.ris"), Path(f"{stem}_DOIs.txt")]
        return written

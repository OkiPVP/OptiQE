"""
The Fit R / T sub-tab of Optical stack.

The thickness fit used to be a dialog built from the last computed stack each
time it opened, and closing it threw away everything set up in it: the R and T
files, how they were read, their errors, the brackets. Going back to the stack
to change a layer and returning meant importing the measurements again. As a
sub-tab it stays put (5.4.3).

The fit still has to describe the stack as last computed, and that stack can
change while the tab is out of sight. So when the tab is shown and the stack is
no longer the one the fit was built for, the fit panel is built again for the
new stack, and what the user set up in the old one is carried across: the
measurements, re-trimmed to the new wavelength range, their errors and
geometry, the options, and the layers ticked for fitting with their brackets,
wherever the same material still sits at the same place in the stack.
"""

from __future__ import annotations

import hashlib

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

from .fit_dialog import FitDialog


def _digest(array) -> str:
    return hashlib.md5(np.ascontiguousarray(array).tobytes()).hexdigest()


class FitPage(QWidget):
    def __init__(self, window, parent=None):
        super().__init__(parent)
        self._window = window
        self.dialog: FitDialog | None = None
        self._signature = None
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self.placeholder = QLabel(
            "Compute the stack on the Stack definition tab, then fit it here. "
            "The fit works on the stack as it was last computed.")
        self.placeholder.setWordWrap(True)
        self.placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._layout.addWidget(self.placeholder)

    def _stack_signature(self):
        """Everything the fit panel is built from, apart from the thicknesses,
        which the panel itself moves when it applies a fit."""
        w = self._window
        stack = w.last_stack
        spread = w._current_spread(stack)
        return (tuple(stack["layers"]), float(stack["dGlassmm"]),
                bool(w.editor.is_front_glass()), stack.get("roughInterface"),
                float(stack.get("roughSigma", 0.0)), float(stack.get("roughLc", 50.0)),
                None if spread is None else (spread.layer, round(spread.sigma_nm, 6)),
                tuple(stack.get("incoherentLayers") or ()),
                _digest(w.last_n), _digest(w.last_lam))

    def sync(self) -> None:
        """Bring the fit panel up to the stack as last computed."""
        w = self._window
        if w.last_result is None:
            self.placeholder.setVisible(self.dialog is None)
            return
        if not w._ensure_current_result("the fit"):
            return
        stack = w.last_stack
        signature = self._stack_signature()
        thicknesses = np.asarray(stack["thicknesses"], dtype=float)
        if (self.dialog is not None and signature == self._signature
                and self.dialog.base_thicknesses.shape == thicknesses.shape
                and np.allclose(self.dialog.base_thicknesses, thicknesses)):
            return
        state = self.dialog.capture_state() if self.dialog is not None else None
        fresh = FitDialog(
            materials=stack["layers"],
            thicknesses=stack["thicknesses"],
            n=w.last_n,
            lam=w.last_lam,
            n0=1.0,
            is_front_glass=w.editor.is_front_glass(),
            d_front_nm=stack["dGlassmm"] * 1e6,
            rough_interface=stack.get("roughInterface"),
            rough_sigma=float(stack.get("roughSigma", 0.0)),
            rough_lc=float(stack.get("roughLc", 50.0)),
            spread=w._current_spread(stack),
            incoherent=stack.get("incoherentLayers"),
            parent=None, host=w, embedded=True)
        if state:
            fresh.restore_state(state)
        # built after the main window's language walk, so it walks itself
        from . import i18n
        i18n.retranslate(fresh)
        if self.dialog is not None:
            self._layout.removeWidget(self.dialog)
            self.dialog.deleteLater()
        self.placeholder.setVisible(False)
        self._layout.addWidget(fresh)
        self.dialog = fresh
        self._signature = signature

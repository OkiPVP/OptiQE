# Quick start

Ten minutes from opening OptiQE to a collection efficiency with an error bar on
it. Everything here is in the Documentation tab in full; this page is the path
through it.

**Basic or Advanced.** The switch at the right of the toolbar starts in Basic
on a first run: the tabs and controls this page uses, with the documented
defaults for the rest. Advanced shows everything; the Documentation tab says
what each mode holds.

There is nothing to install. `OptiQE-<version>.exe` runs on its own, and it writes
nothing outside the folder you keep it in.

---

## 1. Build the stack

**Optical stack → Stack definition.** The table is the device, front layer first.

- **Add layer** puts a row below the selected one, **Remove** takes it out.
- Pick a material in each row. The `Data` column grades the optical constants of
  that material: `Excellent` through `Bad` on Kramers-Kronig consistency, and a
  warning if the dataset floors below its own absorption edge. A layer marked
  `held` is being used past the range it was measured over.
- Type a thickness in nm, as a whole number. The two ends of the stack are
  semi-infinite, so their thickness cells are disabled.
- Mark the absorber with the **Active** radio button. Everything downstream, the
  photocurrent, T_f and the whole IQE analysis, is computed for that layer.
- A front or back layer whose material is on the **Ambient, glass and
  substrates** shelf is treated as an incoherent slab, and its row asks for a
  thickness in mm rather than nm. Air is the exception: the ambient has no far
  side. A window in the middle of the stack is still solved coherently, and its
  row says so.
- A stack may name its own ambient, as Air / Glass / ... / Air. The leading air
  is the medium the calculation already sits in, so the solve starts at the
  glass and steps over that row. The line under the table says which rows those
  are, and **Tidy up** removes them without changing the result.

Press **Compute R / T / A**. R, T and the per-layer absorptance appear on the right.

**If you have nothing of your own yet**, press **Open example** in the toolbar.
It loads a synthetic perovskite cell on glass together with its EQE and
reflectance. Its collection efficiency was imposed, so the number the analysis
returns in section 4 can be compared with the number that went in.

---

## 2. Read what the optics cost

**Solar operation.** The same solve, priced in current.

- **J_SC,max** per layer, against the spectrum chosen in the toolbar. It is an
  optical ceiling: it assumes every absorbed photon is collected.
- **Loss budget...** itemizes where the incident current went, as a waterfall:
  reflected, parasitically absorbed layer by layer, transmitted, and what is
  left in the absorber.
- **Thickness sweep** at the bottom sweeps one or two layer thicknesses and
  marks the maximum.

---

## 3. Load measurements

**IQE analysis → Add EQE files...**

- An instrument `.log` carries the EQE and the measured reflectance together,
  which is the case to prefer: both halves then describe the same measurement.
- Any other delimited file (`.csv`, `.dat`, `.txt`, `.tsv`, `.asc`) opens a
  column picker. Units are detected and shown as checkboxes rather than assumed:
  check the preview, which shows the **converted** numbers.
- **Attach R to selected...** and **Attach T to selected...** give a device a
  reflectance or transmittance measured on a different instrument.
- Say how each spectrum was measured, hemispherical or specular, in the two
  selectors under the buttons. It changes the answer as soon as a rough
  interface scatters light.

The plot beside the list shows everything loaded, as fractions. If a curve is
not where you expect it, the file was not read the way you think.

---

## 4. Run the analysis

Press **Run analysis**, in the bar under the page. The page scrolls to the
results.

For each device the tool fits the absorber thickness to that device's own
reflectance, forms the IQE, and searches for the fit windows. The results table
gives, per device:

| Column | What it is |
|---|---|
| fC(0) α⁻¹ | collection efficiency at the illuminated face, extrapolated against α⁻¹: the headline number |
| fC(0) ⟨x⟩ | the same quantity, extrapolated against the generation depth ⟨x⟩ |
| stat | the regression error of the α⁻¹ extrapolation |
| syst α⁻¹, syst ⟨x⟩ | the spread of fC(0) over every statistically indistinguishable window, for each of the two |
| fC'(0) α⁻¹, fC'(0) ⟨x⟩ | how fast collection falls with depth, from each of the two |
| EU (meV) | Urbach energy from the sub-gap tail |

The other columns are diagnostics of the fits; the manual explains each. The
lines above the table say how many points the shortest window had and how the
windows were chosen.

**Read `syst` before `stat`.** It is usually the larger of the two, and it
is the part that better measurements do not fix.

The panels show the fits. Each shades the window it used in the device's color
and draws that stretch of the line solid, so you can see which points produced
the number. Untick **Auto ranges** to set a window by hand, in the unit each
panel is drawn in.

---

## 5. Check it before you believe it

**Consistency → Run all checks.** Every test in one table, failures first.

The one that matters most is **EQE ≤ the modeled absorptance of the absorber**.
A device cannot collect more electrons than the absorber absorbed photons, so if
that fails, the optical model is wrong and every number downstream inherits it.
Fix the stack before quoting anything.

Each row states the threshold it was graded against and what to change.

---

## 6. When a check fails

The usual cause is a layer whose tabulated n and k do not describe the film in
front of you. **n,k tools → From measured R and T**, a menu in the toolbar,
fits both
constants to a measurement of that bare film on its substrate, with a
Kramers-Kronig consistent oscillator model, and **Add to stack materials** puts
the result back into the stack.

---

## 7. Keep the result

- **Save session** writes the stack, every runtime material with its n and k,
  and the settings of both analysis tabs into one `.oqe` file.
- Every export button (**Export spectra...**, **Export summary CSV...** and the
  others) writes a header naming the stack, the absorber, the
  spectrum, the materials workbook and the build that produced it. Keep it with
  the numbers.
- **Help → About → Copy this report** gives you the versions of everything, which
  is what makes a result reproducible a year later.

---

## Where to read more

The **Documentation** tab is the full manual: the equations, what each fit
assumes, where it breaks, and what every warning means. Section 6, Consistency,
is the one to read first if you read only one.

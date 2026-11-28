# OptiQE

*Optical and charge-collection analysis of thin-film solar cells.*

Six tabs and a toolbar, documented below with what each computes, the
equations behind it, and where the assumptions break.

| Tab | Contains |
|---|---|
| Optical stack | Optical stack definition and optical response, photocurrent implications, photocurrent against thickness sweeps |
| Solar operation | The photocurrent under the chosen light: J_SC,max per layer and Jsc,EQE, the optical loss budget, and the impact of dataset choice |
| IQE analysis | Multi-cell EQE to IQE, then fC(0), fC'(0), bandgap from EQE against Tauc, and the Urbach tail |
| Collection Model fC(x) | IQE fits with analytical minority-carrier and ambipolar models |
| Consistency | Self-tests for consistency, reports failures first |
| Help | Documentation, Changelog, About |

Session-wide actions live in the toolbar: start a new session, open and save one,
undo and redo edits to a field, write a
publication report, swap the optical constants workbook, obtain n and k from a
measurement (the **n,k tools** menu, section 5), and set the theme and the
interface language.

If you read only one section, read **6. Consistency**. It runs every self-test in
the tool at once and says, in order of severity, whether anything about the
current analysis is inconsistent. Most wrong numbers this tool can produce come
from wrong inputs rather than wrong fits, and wrong inputs do not make a fit fail:
they make it succeed and return something plausible.

Conventions used throughout:

- **Notation.** Superscripts are written as superscripts (mA/cm², cm⁻¹, R²),
  Greek letters as Greek letters (α, σ, λ), and subscripts as subscripts: E_g,
  T_f, f_C, J_SC,max. That holds in labels, notes, tooltips, tab titles, buttons,
  result tables and every figure.

  **Combo box entries and group box titles are the exception** and read flat,
  as `fC`, `Tf` and `Eg`. The quantity is the same one.

  `src/gui/notation.py` is the single source for all of it, including the escaping
  that lets a material name containing `<` pass safely into a rich-text label.
- Wavelengths in nm in the interface. The collection models work internally in
  CGS (cm, cm²/s, cm/s) and convert at the boundary.
- Layer 0 is the front (illuminated) layer, the last layer is the exit medium.
- Inside the absorber, x = 0 is the illuminated face.
- α = 4πk/λ, in cm⁻¹, with λ in cm.
- E = hc/λ with hc = 1239.84 eV·nm.

### Basic and Advanced modes

The switch at the right of the toolbar chooses between two views of the same
program. **Advanced** shows every tab and control in this manual. **Basic** keeps
the path a first analysis follows, from a stack to its photocurrent and from a
measured EQE to fC(0), and hides what diagnoses, refines or extends that path:

| Hidden in Basic | Where |
|---|---|
| Collection Model fC(x), Consistency, Fit R / T, Changelog | tabs |
| Publication, Materials (another workbook), n,k tools | toolbar |
| Incoh. (middle layers), Rough below, Spread, Analyze SEM x-section, Reverse stack order | stack table |
| Fit R / T, Impact of dataset choice, the Jsc,EQE column | Optical stack and Solar operation |
| Measurement errors, R and T geometry, IQE method, Fit to, reflectance column, Try other materials, roughness, Fit windows, the A_par/A_act shading limit, Optical-constant uncertainty, the less-read result columns | IQE analysis |

Hiding a control changes no value, so a result in Basic is the number Advanced
gives with the defaults. A hidden setting that is not at its default would still
change a result, out of sight. Switching to Basic while one is set therefore asks
whether to reset it, keep it, or stay in Advanced, and opening a session or the
example that uses one switches the window to Advanced and lists what it found.
The mode is remembered. A first start opens in Basic; an installation that has
been used before keeps Advanced.

**Reading this manual.** The Help tab shows one section at a time. The contents
list on the left holds the sections and their subsections; a click on either
opens it, and Previous section and Next section step through in order. The search
box looks through the whole manual and moves to the next section that holds the
term.

---

## 1. Single Stack

Computes reflectance, transmittance, per-layer absorptance, the internal field
and generation profile, and the photocurrent budget for one layer stack.

### The transfer matrix method

Each interface between media with complex indices ñ₁ and ñ₂ contributes a
characteristic matrix built from the Fresnel coefficients at normal incidence,

```fixed
r = (ñ₁ − ñ₂)/(ñ₁ + ñ₂)        t = 2ñ₁/(ñ₁ + ñ₂)

I₁₂ = (1/t) · [ 1  r ]
                [ r  1 ]
```

and propagation across a layer of thickness d contributes

```fixed
L = [ exp(−iξd)      0      ]        ξ = 2πñ/λ
    [    0       exp(+iξd)  ]
```

The system matrix is the ordered product

```
S = I₀₁ · L₁ · I₁₂ · L₂ · … · I_{L−2,L−1}
```

from which

```
R     = |S₁₀/S₀₀|²
t_amp = 1/S₀₀
T     = |t_amp|² · Re(ñ_exit)/Re(ñ_entry)        amplitude ratio to power ratio
```

The Re(ñ_exit)/Re(ñ_entry) factor converts an amplitude ratio into a power ratio
between media of different index. Implementation: `src/tmm/physics.py`.

### Incoherent back slab

A thick slab on the exit side (a glass substrate in an n-i-p cell, or any stack
after "Reverse stack order") is treated incoherently, exactly as the front
superstrate is. It is detected from the last layer's material name, the same
slab test used at the front, and its thickness is set in its own row, in
millimeters. Reversing the stack therefore converts a front slab into a
back slab automatically, and swaps the two thickness fields with it.

The bookkeeping is a geometric series over round trips between the film and the
slab's outer face:

```
x           = R_b · R_ga · τ²                  one round trip
F           = T_f / (1 − x)                    total flux entering the slab
T_out       = F · τ · (1 − R_ga)               out the back
A_slab      = F · (1 − τ) · (1 + R_ga · τ)     both passes
B           = F · τ² · R_ga                    returned to the film
R_total     = R_f + T_b · B
A_film_2nd  = (1 − R_b − T_b) · B              second pass through the film
```

τ is the slab's single-pass intensity transmittance and R_ga its outer-face
reflectance. R_b and T_b, the film's response seen from the slab side, come from
a second coherent solve on the reversed index and thickness arrays: reflectance
is direction dependent, so reciprocity shortcuts do not apply.

The returning beam is absorbed in the film as well as reflected, and A_film_2nd is
distributed over the layers using the back-illuminated field profile. Skipping
that would break energy conservation and understate the absorber.

Verified in `tests/validate_back_slab.py`: energy conserves to the same 1e-4 as
the smooth stack (the slab adds no error at all), an index-matched transparent
slab reproduces the coherent solve exactly, T and A_slab move monotonically with
thickness, and a 20 µm slab shows 1465× less fringe curvature than the coherent
solve of the same stack while agreeing on the mean level to 0.002.

### Semi-infinite layers

The first and last layers are semi-infinite: their thickness never enters a phase
factor. The stack editor disables those two thickness cells for that reason.

The exit medium has one extra subtlety. If the last layer's thickness is entered
as 0, it is treated as a real semi-infinite substrate and T is normalized against
its index. Otherwise the exit is taken as air. This reproduces the convention of
the original Mathematica notebook.

### Coherent and incoherent layers, and why a stack needs both

Every layer in the stack is treated one of two ways, and the difference is not a
numerical convenience. It is a statement about whether the light in that layer
still remembers its phase.

**Coherent.** Amplitudes are added, complex, with phase tracked across the layer:

```fixed
L = [ exp(−iξd)  0        ]        ξ = 2πñ/λ
    [ 0          exp(+iξd) ]
```

Forward and backward waves interfere. Reflectance oscillates with thickness and
with wavelength, and the field inside the layer has standing-wave structure that
sets where carriers are generated. This is the correct treatment for a thin film,
and the interference is real and measurable.

**Incoherent.** Intensities are added, phases discarded, and multiple reflections
are summed as a geometric series over round trips:

```
R = R₁ + T₁² R₂ τ² / (1 − R₁ R₂ τ²)          τ = single-pass intensity transmittance
```

No fringes appear, because there is no phase left to interfere.

#### Which treatment a layer gets, and why

The deciding quantity is the **coherence length** of the illumination compared
with the optical path through the layer. A monochromator with finite bandwidth Δλ
produces light whose coherence length is roughly

```
L_c ≈ λ² / Δλ
```

For λ = 600 nm and a typical Δλ of 5 nm, L_c is about 70 µm. A 300 nm film is far
shorter than that, so the forward and returning waves are still correlated and
they interfere: coherent. A 1.1 mm glass substrate is roughly fifteen times
longer, so by the time light returns it has lost any fixed phase relationship to
the wave that entered: incoherent.

There is a second, independent reason, and it applies even with a perfectly
coherent source. A 1 mm glass slab is about 10⁴ wavelengths thick, so its fringes
are spaced by roughly Δλ = λ²/2nd ≈ 0.1 nm. No instrument in this workflow
resolves that, and the slab is not flat or uniform to a fraction of a wavelength
across the beam anyway. Both the measurement and the sample average the fringes
away. Computing them coherently would produce structure in the model that cannot
exist in the data, and a thickness fit would then chase it.

#### How the choice is made here

Automatically, from the material name: a front or exit layer whose material is
glass, soda-lime, fused silica, quartz, N-BK7 or SiO2 is treated incoherently,
and its thickness comes from the separate slab field in millimeters rather than
from its row in the table.

The test is on the material itself, not on the whole name. A name carries its
source in parentheses and often a qualifier in brackets, and both are stripped
before the comparison, which is also anchored at the start: "Glass [soda-lime,
clear] (Rubin 1985)" is a sheet of glass and is treated as a slab, while
"FAPbI3 on glass [1.43] (Khan 2024)" is a perovskite film measured on one and is
not.
Everything else is coherent. Renaming a material therefore changes its treatment,
which is deliberate and is why material naming is functional rather than
cosmetic.

The practical rule: **thin films coherent, substrates and superstrates
incoherent.** If a layer is thicker than a few micrometers, incoherent is almost
certainly right. If it is thinner than about a micrometer, coherent is.

#### What it costs

The two treatments meet at an interface, and that junction is where the model is
weakest. The incoherent front slab currently accounts for its own absorption on a
single forward pass, while light reflected back by the film crosses it again, and
that asymmetry leaks about 1% of the energy at short wavelengths. The same stack
without the glass conserves energy to 7×10⁻⁵. The energy-check curve on the
Single Stack tab shows this directly, and the Consistency tab reports it. The back
slab does account for both passes, so the two are not yet symmetric.

### Incoherent front layer (glass)

A 1 mm glass superstrate is roughly 10⁴ wavelengths thick. Its interference
fringes are spaced far below any realistic measurement resolution, and treating
it coherently produces fringes that are an artifact. It is therefore handled
incoherently: intensities add, phases do not.

The front slab contributes

```
R_glass = |(n₀ − ñ_f)/(n₀ + ñ_f)|²
t_glass = exp(−2π·Im(ñ_f)·d_f/λ)              single-pass amplitude attenuation
T_glass = |2n₀/(n₀ + ñ_f)|² · Re(ñ_f)/Re(n₀) · t_glass²
```

and the coherent stack behind it is coupled through an incoherent multiple-
reflection sum between the glass back face and the film stack:

```
Transmission = T_glass · T_stack
Reflection   = R_glass + T_glass² · R_stack /(1 − R_glass·R_stack)
T_inc_amp    = t_glass · t_interface / sqrt(1 − R_glass·R_stack)
```

The 1/(1 − R_glass·R_stack) is the geometric series over light bouncing between
the glass and the stack.

The incoherent branch is selected automatically when the front layer's material
is one of the window materials listed above, matched at the start of the name
with its source and any bracketed qualifier stripped. A front layer named
otherwise is treated as a plain coherent interface. Rename a material to control
this.


#### Which layers are thick, and where their thickness is set

The shelf decides it. Every material on **Ambient, glass and substrates** is a
window, a substrate or an encapsulant, and one of those at either end of the
stack is solved as an incoherent slab. Air is the exception: it is what the
stack sits in rather than something the stack is built on, and the ambient has
no far side.

That replaces a test on the spelling of the name. Reading the shelf is more
reliable for the reason the whole provenance layer exists, that somebody has
already looked at each material and recorded what kind of thing it is, and it
picks up members a name test misses, the silicone encapsulant among them.

**The thickness is set in the layer's own row, in millimeters.** The heading
keeps the unit of the ordinary case and the exception marks itself: a film reads
`130` under a heading that says nm, and a window reads `1.1 mm`. A millimeter typed into a nanometer box is 1100000,
six zeroes to get wrong.

**A thickness in nanometers is a whole number**, as are a roughness and its
correlation length. Two decimals on a layer thickness were spending the width of
the column on digits nobody can measure, and the store follows the display here
as it does for millimeters: a box reading 486 over a model computing 486.4 is
worse than either figure, so the cell rounds and the solver is given what the
cell shows. A fit that lands on 486.4 nm applies 486, and says so.

Half a nanometer, which is the worst a rounded cell can be, is worth at most
4.5 µA/cm² on the bundled example device, 0.02% of its photocurrent. Every layer
rounded the same way at once, a bound rather than a case, is 20 µA/cm² or 0.09%.

Roughness is less inert than thickness and worth knowing about: moving σ from
12.5 to 13 nm on that device moves the modeled reflectance by 1.0 percentage
point at 800 nm and 0.44 pp across the spectrum, against the 2 pp that earns a
warning from the consistency check. A project written by an earlier version
keeps its fractional σ in the file and is rounded when it is loaded.

The thickness spread is the exception, at one decimal. It is capped at a tenth
of its own layer, so whole numbers would round the cap of anything under five
nanometers down to zero and take the feature away from thin layers entirely.

It is a default rather than a verdict, because some materials on that shelf are
thin in some devices: magnesium fluoride is a hundred nanometers of
antireflection coat as often as it is a window. Untick the layer's **Incoh.**
box and its row goes back to nanometers and it is solved as one more coherent
film.

#### Incoherent layers inside the stack

Any layer can be incoherent, not only the two ends. The **Incoh.**
column, just before **Active**, says which. At the first and last rows the tick
is the slab choice above. Anywhere else it makes that layer incoherent where it
sits: a glass/glass laminate, an encapsulant between two cells, a thick
substrate between a front coating and the device. Glasses, foils and
encapsulants start ticked when they are added. Magnesium fluoride and silica do
not, for the reason above. The absorber cannot be ticked, because its generation
profile is its coherent field. An interior layer keeps its thickness in
nanometers, so a millimeter of glass reads 1000000.

The solver cuts the stack at each incoherent layer into coherent blocks, solves
each block from both sides, and chains blocks and slabs as intensity two-ports.
This is the method of Kurt Taretto's notebook, kept as
`tests/reference/tmm_core.py`. A coherent block's absorption is split between
the light entering from its front and from its back. An incoherent layer absorbs
(f + b)(1 − e<sup>−αd</sup>) of the two fluxes f and b that reach it, and its
generation profile is the two Beer–Lambert decays. With nothing ticked inside,
the solve is the one with only the end layers incoherent, to the bit.

`tests/validate_incoherent_layers.py` checks it three ways. Against Kurt's code,
R and T agree to 7×10⁻¹⁶. Against the coherent solve averaged over the layer's
phase, they agree to 2×10⁻¹⁶ with an index-matched front. Energy is conserved to
the same integration error as the coherent solve. The fit, the sweep, the
collection analysis and the collection model all use the same flags.


**A stack may name its own ambient.** Writing a device as Air / Glass / ... / Air
is ordinary, and the leading air is not a layer: it is the medium the whole
calculation already sits in. The solve therefore starts at the glass, which keeps
its millimeters and its incoherent treatment, and the rows that name the ambient
are stepped over. A line under the layer table says which rows those are, their
thickness cells are emptied and disabled, and a button removes them if you would
rather tidy the table.

Stepping over them is exact rather than a convenience. An ambient layer carries
the same index as the ambient, so the interface between the two reflects nothing
and the layer absorbs nothing over any thickness. On a glass / ITO /
MeO-2PACz / MAPbI₃ stack over 330 to 850 nm the two spellings agree to every
digit the tool prints, 20.5567 mA/cm² of absorber photocurrent either way, with
a difference of exactly zero. Everything that
points into the layer list is renumbered with it, so the active layer, the rough
interface and the thickness spread stay on the layers you chose.

It is only done when a slab lies behind the ambient, and that condition is not
cosmetic. A layer at the front of the stack is the semi-infinite entry medium and
its tabulated thickness is never read, so promoting an ordinary film to that
position would throw its thickness away without saying so. A slab does not have
that problem, because its thickness travels separately in millimeters.

### Field and generation profile

Inside coherent layer j the field is reconstructed from partial system matrices
S′ (everything in front of the layer) and S″ (everything behind it):

```fixed
E(x) = T_inc_amp · [ S″₀₀ exp(−iξ(d−x)) + S″₁₀ exp(+iξ(d−x)) ]
       ------------------------------------------------------------
       S′₀₀ S″₀₀ exp(−iξd) + S′₀₁ S″₁₀ exp(+iξd)
```

The local absorption rate, i.e. the generation profile up to a constant, is

```
G(x, λ) = Re(ñ) · α · |E(x)|²
```

and the layer's absorptance is its integral over the layer. This G is what the
IQE and collection-model tabs use, and it is why those tabs do not need a
Beer-Lambert approximation.

### Energy check

`R + T + ΣA` is computed at every wavelength and reported as a percentage error.

It is reported in the status line under the stack, as a mean and a maximum, and
again on the Consistency tab. It has no figure of its own:
on a converged stack the error sits at a hundredth of a percent and never moves.
The plot column carries the
per-layer loss budget described below.

The per-layer absorptance integral samples each cell at its **midpoint**. It used
to sample the left edge, which made the layer integral a first-order left Riemann
sum: the energy error then fell only linearly with the integration step instead of
converging, and read 0.5 to 2% on a normal stack. Midpoint sampling is second
order for the same number of samples, and the error now falls 4× for every 2×
refinement, reaching about 1e-4 at a 2 nm step. Earlier versions of this document
blamed those percent-level residuals on inconsistent n,k data; that was wrong,
they were the integrator.

**The leak in the incoherent front glass is fixed.** It was as this section
previously described: the front slab's absorptance was charged for a single
forward pass, so light reflected back by the film crossed the glass again without
being absorbed. The multiple-reflection series also omitted the two bulk passes,
using a ratio of `R_glass·R` where it should have been `R_glass·R·τ²` with τ the
single-pass bulk transmission.

Both are summed properly. The energy check therefore closes with a front glass
present, and A_par includes the light the glass itself absorbs on both passes.

fC(0) is unaffected by this. It is read from the coherent generation profile, and
its fit window sits in the visible where the glass barely absorbs.

### The per-layer loss budget panel

The second figure in the plot column draws the absorptance of every layer against
wavelength, each curve named after its material and prefixed with its layer
index, plus the parasitic total as a dashed line. The absorber is drawn heavy.

It answers the question that follows R and T. A cell that reflects 12% and
transmits 8% has 80% left, and the only thing worth knowing next is how that 80%
divides between the absorber and everything else. A curve peaking in the blue is
a window layer to thin; a flat one under everything is an electrode to change.
The layer index is on every key because a semitransparent cell has two ITO
electrodes and two keys reading `ITO (Minenkov 2024)` would be
indistinguishable in exactly the case the panel exists for.

Layers whose peak absorptance is below 0.05% are drawn but left out of the
legend, so an air exit medium does not take a key for a line at zero. The panel
has its own Show strip: with eight layers the interesting comparison is usually
two of them against the absorber.

The legend sits inside the axes rather than in the margin, and no plot in this
column declares a minimum height. Both are the same lesson. A legend outside the
axes is laid out by taking width from them, and eight material names collapsed a
short panel to nothing; a minimum height on one panel of a stretch layout is not
a floor under that panel but a fixed slice taken out of its neighbors, which is
how the energy check's 160 px left the R/T/A figure 71 px tall on a 1366 by 768
screen.

The same numbers, integrated against the spectrum, are what the Optical loss
budget dialog reports as currents.

### Evidence that the optics are right

The solver is checked against three standards that do not depend on it, in
`tests/validate_reference.py`:

* **Closed form**, where one exists: bare Fresnel interfaces, a half-wave film
  being optically absent, the quarter-wave formula, Beer-Lambert attenuation.
* **Steven Byrnes' `tmm`**, an independently written package. On a real device
  stack over 400 to 800 nm the reflectance agrees to 4e-16, the transmittance to
  3e-19 and the per-layer absorptance to 3e-06. The incoherent glass path is
  checked the same way against `inc_tmm`. It is a test-only dependency, absent
  from the executable; its name collides with this package's, so the test loads
  it first and stashes it under another name.
* **Conservation**, asserted rather than printed, on three stacks.

Plus a round trip: an EQE is built from a collection function that is known
exactly, pushed through the whole chain, and fC(0) comes back to better than
0.015.

This matters for what it rules out. The tool disagrees with measurement in the
near ultraviolet, and the cross-check establishes that the disagreement is not in
the solver: given identical inputs it reproduces an independent implementation to
thirteen decimal places. See the note on the near-UV reflectance below.

### The near-UV disagreement

A measured EQE that exceeds the modeled absorber absorptance says more electrons
were collected than photons were absorbed, which cannot happen. Where this occurs
it is worth checking whether the violations fall in one band rather than being
spread across the spectrum, because a band points at one layer's optical
constants. In perovskite cells on a transparent conducting oxide the band to look
at is the near UV, roughly **330 to 400 nm**.

The cause is the modeled reflectance, which is **12 to 16 percentage points too
high** between 330 and 370 nm while agreeing to 2 to 3 points at 500 nm. The model
therefore throws away about 15% of the incident near-UV at the front surface that
the devices actually admit. Rescaling the modeled absorptance by the light that
really entered, `(1−R_meas)/(1−R_model)`, drops the worst ratio from 1.15–1.26 to
0.999–1.044, which accounts for essentially all of it.

Since the solver is verified, this is an input problem: the near-UV optical
constants of the front stack, most likely the ITO, whose modeled absorptance
rises from 0.029 at 450 nm to 0.162 at 330 nm. Note that the nk table begins at
325 nm and the failure begins at 330: the data is unreliable at the edge of its
own range, which is a different problem from being extrapolated beyond it.

**What this affects.** The strong-absorption fit window lies below 0.5d in α⁻¹,
318 nm for a 636 nm absorber, on points where A_par/A_act is below 10%, which
puts it at wavelengths clear of the damaged band. The Urbach and weak-absorption windows are clear of it
too. So fC(0), fC'(0) and E_U do not rest on it. The optical loss budget, the
photocurrent and any statement about A_par do.

### Thickness spread

A film is not one thickness across the illuminated spot. Where it varies, the
fringes a single-thickness solve predicts are washed out, and no single
thickness reproduces a reflectance the variation has already smoothed. Tick
**Thickness spread** on the Single Stack tab, choose a layer, and give it a
standard deviation in nm.

It is not the rough-interface correction below, and both may be on at once.
Roughness takes light out of the specular direction at one boundary; a spread
keeps every ray specular and varies the optical path. A film can be both.

The solve is repeated at each sampled thickness and the **intensities** are
averaged: R, T, every layer's absorptance and the generation profile. Amplitudes
and characteristic matrices are never averaged, because that is coherent
averaging and it preserves the fringes the exercise exists to remove.

Where the varying layer is the absorber its profile needs care, since each
sample's profile lives on its own interval and they cannot be added point by
point in absolute depth. The averaging happens on ξ = x/d and is reported on
x = ξ·d̄, and what is averaged there is g = G·d rather than G. That factor makes
each sample's integral over ξ equal its own absorptance, so the mean integrates
to the mean absorptance exactly; without it the result is d̄·⟨A/d⟩, low by about
1% of the absorptance at a 10% spread.

The distribution is Gaussian cut at three standard deviations and sampled at
Gauss-Legendre nodes on that interval, weighted by the Gaussian. Fifteen
reproduce its mean and variance to better than one part in a million. Gauss-
Hermite would be the natural rule for a Gaussian over the whole line, but at
fifteen points its nodes reach six standard deviations and sample thicknesses
the film cannot have; truncating a Gauss rule invalidates its weights, which is
why this one is Legendre.

N samples cost N solves, 0.58 s at N = 15 with the profile on. The optimization
that would make it 1.2 times instead of fifteen, reusing the partial matrix
products above and below the varying layer, is described in
`paper/thickness_averaging_design.md` and is not implemented, because behind a
Compute button the brute force is fast enough.

**It applies to the Single Stack solve only.** The thickness fit, the IQE tab,
the thickness sweep and the cost landscapes run at a single thickness.

### Roughness

**What the rough interface is, and how large σ can be.** One interface is
rough. Every other interface is flat and each layer keeps the thickness typed for
it, so the roughness is not carried to the layers above. The model therefore
describes a layer that levels the rough surface under it, and it can only do so
while it is thicker than the roughness: σ is capped at the thinner of the two
layers at the interface. Tick **Conformal layer at the rough interface** (it
appears under the table while an interface is rough) when the thinner layer is a
coating that follows the surface, as a self-assembled monolayer does on rough ITO.
Its thickness then no longer bounds σ; the roughness reaches its far side, and the
cap is the thinner of the coated layer and the layer beyond the coating. For ITO
(115 nm) / HTL (10 nm) / perovskite (40 nm) the cap at the ITO-HTL interface is
10 nm unticked and 40 nm ticked. The tick changes the cap and not the scattering
calculation. The same tick is in Fit R / T and on the IQE tab.

A single rough interface can be included. The model is a scalar scattering
correction, not a rigorous vector treatment.

Specular reflectance and transmittance are attenuated by

```
f_R = exp(−4 n_i² · A)        f_T = exp(−(n_t − n_i)² · A)

A = (2πσ/λ)² / (1 + (2πL_c/λ)²)
```

with σ the RMS roughness and L_c the lateral correlation length. The light
removed from the specular beams is not discarded: it is redistributed as diffuse
flux, coupled forward with an efficiency interpolating between the specular
Fresnel transmittance and the diffuse (45°) value, then absorbed in the layers
behind the rough interface with a path-length enhancement 1/cos θ_t.

**Validity limits.** This is a scalar (Kirchhoff) treatment and it degrades as
σ grows:

| σ/λ | Status |
|---|---|
| below ~0.02 (σ ≲ 10 nm in the visible) | reliable; the attenuation is close to the exact scalar result |
| 0.02 to ~0.1 (σ ≈ 10 to 50 nm) | usable as a correction, treat extracted σ as effective |
| above ~0.1 (σ ≳ 50 nm) | not trustworthy; multiple scattering and shadowing dominate |

Also note σ must stay well below the layer thicknesses on either side, since a
rough interface comparable to the layer is a graded layer, not an interface.

**Roughness is degenerate with layer thickness** against specular reflectance
alone, and with errors in n,k. It is deliberately not a fitted parameter. Use
the sigma scan (IQE tab) to see the trade-off explicitly.

**Declaring it.** The stack table carries a "Rough below" checkbox on each layer,
meaning the boundary between that layer and the next one down. Ticking it reveals
the σ and Lc fields beside it. Only one rough interface is supported, so ticking
one clears any other, and the last layer cannot carry one since nothing lies
beneath it. The setting is saved with the stack, is used by the Single Stack
compute and by Tf, and is shared both ways with the thickness-fit dialog: a fit
started from here inherits it, and a fit that changes it publishes the change
back, so the two views cannot silently disagree.

### Reversing the stack

"Reverse stack order" flips the layer list in place, which is how to model
illumination from the other side. The active layer, the rough interface and every
thickness follow the flip: an interface between layers k and k+1 becomes the
interface between n-2-k and n-1-k. Ticking it twice restores the original.

### Moving one layer

Drag a row by its number, in the strip down the left of the table. The layer
moves as the pointer crosses each boundary, so the stack under the cursor is
always the stack that would be left if the button were released now.

Everything the row carries moves with it: the material, the thickness, the
Active mark, a rough interface, a thickness spread and the two roughness
parameters. A thickness survives the trip through the front and exit positions,
where it is disabled and reported as zero, so dragging a layer past the front
and back again leaves it as it was rather than emptying it. What does not
survive is what cannot apply where the layer landed: the exit layer has nothing
below it, so a rough interface dropped there is cleared, and the two end layers
are semi-infinite, so a thickness spread dropped on one is cleared as well.

The alternative was to remove the layer and insert it again, which loses its
thickness and, if it was the absorber or carried the rough interface, loses
that too.

### Roughness from an SEM cross-section

**Stack definition → Analyze SEM x-section**, beside Load stack, opens Kurt
Taretto's cross-section analysis. Open the micrograph, give the scale (type the scale bar's length in
nm and either type its length in pixels or click its two ends), and add each
interface by clicking on it a few times, left to right, wherever it bends;
right-click or press Finish to end. The tracker searches a corridor that
follows the line through your clicks, 20 rows above and below it to start
with, which the table lets you change per interface. A corridor that follows
the interface can be narrow enough to keep a neighboring edge out, which a
band of rows across the whole image cannot be when the surface undulates. The
contrast polarity is suggested from the corridor; check it.

Each interface is traced column by column on the vertical intensity gradient,
to sub-pixel accuracy. After a linear detrend the window reports its rms
roughness σ, the correlation length Lc (the 1/e point of the autocorrelation,
with Gaussian, exponential and self-affine fits), the statistical error that
the finite field of view allows, and whether σ has converged in that field. For
each layer between two interfaces it reports the mean thickness and its rms.
With the materials on both sides picked from the library, it also estimates
how much light each interface sends out of the specular beam, over every pair
of datasets for the two materials, and flags the worst interface.

**Use its σ and Lc in the stack** puts one interface's pair, in whole
nanometers, on the stack's rough interface. If no interface is ticked rough yet,
it asks which interface of the stack the trace is. **Export results...** writes the profiles, the summary, the
per-dataset scattering and the report, with an overview figure.

Look at the traces on the image before trusting any number. Where a trace
runs along the edge of its corridor, the corridor and not the image decided
where the interface is: those columns are marked red on the image, and the
window says so and offers to widen the corridor and run again. An interface
with a contrast below about 0.15 is only weakly constrained, and the report
says that too.

### Fitting thicknesses to measured R or T

**Optical stack → Fit R / T** adjusts up to three thicknesses to minimize the
sum of squared residuals against imported R and/or T, with L-BFGS-B inside the
min/max brackets on each row. It is a sub-tab beside Stack definition,
and it keeps its imported files, errors and brackets while you go back to
change the stack; it rebuilds against the stack as last computed when you
return.

**Why three.** There is no numerical reason for a cap: the objective takes any
number of free thicknesses. The reason is physical, and it is a warning rather
than a wall. R and T are two smooth curves, and every extra thickness buys
another way to reproduce them, so past two or three the answer is set by the
starting point rather than by the data. Three is the cap because a device with a
window, an absorber and a back contact of unknown thickness is a real case, and
beyond that the answer stops being reproducible. Look at the cost landscape
before believing a three-layer fit. The checklist disables the
remaining boxes once three are ticked, rather than accepting a fourth and
refusing when the fit is run.

The cap counts every free parameter rather than only the layers,
because the roughness and the thickness spread can be floated too and all three
move the same fringes.

**The roughness and the thickness spread can be fitted.** Each has a "Fit σ" box
with its own bracket, and the answer is written back to the Stack definition tab
along with the thicknesses, so the two views cannot disagree about the film.
Three things are worth knowing before using either.

The bracket defaults to what the model can actually describe. Three separate
things bound an interface roughness, and they bind at very different values: the
surface has to stay optically smooth, σ ≤ λ_min / (4π n); the facets have to stay
shallow enough for the tangent-plane treatment behind the scattering correction,
σ ≤ 0.14 L_c, which is usually the binding one at the default 50 nm correlation
length; and the roughness has to fit inside the film, sharing that budget with
any spread on the same layer. The note under the box says which one is binding
and recomputes when the interface, the correlation length or the spread changes.
At 300 nm into n = 2.5 with L_c = 50 nm the limit is 7.1 nm. Where a σ is set
above what the window can describe, the note also says the wavelength above which
it is describable, since the correction stays usable in the red after it has
stopped being usable in the blue.

The fit runs in two stages when either is floated. The cost surface in
(thickness, σ) has one minimum per interference order, and releasing σ opens a
path between them, so the thicknesses are fitted alone first and the joint fit
starts from that answer. This is deterministic rather than a multi-start: the
same inputs give the same answer twice, for the same reason the brackets are not
recentred after a fit.

And a fitted σ is a statement about the optical constants as much as about the
film. On a synthetic stack, 2% noise on the measured R moved it by 0.15 nm and a
2% error in n moved it by 0.65 nm. The result panel says so. Treat a fitted
roughness as a number to check against the cost landscape, not as a measurement
of the surface.

**How each spectrum was measured is part of the fit.** Each of R and T carries a
selector reading hemispherical or specular. With a smooth stack the two are
identical and the setting changes nothing. As soon as a rough interface scatters
light they differ: the model's total includes the diffuse part and a detector at
the mirror angle does not, so fitting one against the other biases sigma and
every thickness that trades against it. The two are asked separately because an
integrating-sphere R beside a specular T is an ordinary combination.

**One rough interface, and it reaches the stack only with the thicknesses.** The
scattering correction is derived for a single boundary, so the model has no way
to represent two, and the stack table enforces the same limit. The roughness
fields in this dialog start from whatever the Single Stack tab declares and are
written back to it only if the fitted thicknesses are: with auto-apply off,
nothing set in the dialog escapes it.

**A converged fit run with auto-apply off offers to be applied.** The offer comes
after the plot is drawn, names every thickness it would change, and defaults to
No.

**The whole measured spectrum is drawn, the fit uses part of it.** The stack is
solved over the wavelength range of the Stack definition tab, narrowed to the data
of every layer that is not extended past it (metals and transparent conductors).
A measured R, T or absorbance is drawn over its whole file; the part outside the
solved range is shaded, and a line above the plot names what stops the fit there:
that range, or the layer whose n,k ends. The RMSE is taken inside the fitted
range only.

**Each fitted thickness appears in its own row**, beside the layer's brackets, in
the "Fit value" column, as on the IQE tab: with its statistical error for one
file, as the range across files for several, and in red when it stopped on a
bracket.

**The bracket and the starting point are different statements.** The bracket says
where the answer is allowed to be; the layer's current thickness says where the
search starts. Earlier versions started from the midpoint of the bracket, which
meant the answer depended on how wide you drew the bracket and ignored the one
number you had actually chosen.

**The brackets are inputs, and the fit keeps them.** Together with the
above this makes "Auto-apply fitted thickness(es)" a fixed point: it writes the
result into the stack, the next fit starts there, and the answer does not move.

That was not true before. Auto-apply used to re-center each bracket on the fitted
value, on the reasoning that a repeat fit should start where the last one landed.
For a layer sitting on a bound it would do the opposite: reopen the bracket wider
on exactly the side the optimizer was pushing toward, so that each repeat fit
runs further out than the last while the cost falls at every step and nothing
looks wrong. A layer on a bound therefore keeps its bracket.

Use **"Reset brackets to current thickness ±50%"** to recentre deliberately.

**A fit that stops on a bracket is reported.** The value came from the bracket,
not from the reflectance, and it appears in the result panel, in the exported
file header, and as a warning on the Consistency tab. It usually means either the
bracket is too narrow or that layer is not determined by reflectance at all,
which is common for thin transport layers. Note that Tf and A_par are computed at
whatever thickness the fit returned, pinned or not.

A third measurement can be imported beside R and T: an absorbance, with "holds" saying what the file is, A = 1 - R - T (integrating sphere), OD = -log10 T or OD = -log10[T / (1 - R)]. The model is put in the same form before it is compared. Every file is drawn as soon as it is loaded. Each fit keeps its curve: the newest is drawn thick and the three before it thinner, each in its own color. **◀ Back** deletes the newest fit, gives the stack back the thicknesses and roughness it had before that fit (when the fit had been written to it) and restores the settings the previous fit was run with. A material chosen in "Try other materials" is drawn here against the measurement as soon as it is in the stack.

"Try other materials" ranks n,k sets against an absorbance as well, alone or with R and T; the table has an A RMSE column (for an optical density, in hundredths of an OD unit).

### Photocurrent

```
Φ(λ)     = I(λ)/(hc/λ)                  photon flux from AM1.5G irradiance
J_SC,max = q ∫ A(λ) Φ(λ) dλ             per layer
```

Reported per layer, so "parasitic losses" is the sum over everything that is not
the active layer.

It is written J_SC,max, not J_SC, throughout this manual and throughout the
interface. It is computed from a modeled absorptance with no transport in it, so
it is the current the layer would deliver if every absorbed photon were
collected: a ceiling, not a device current.

### Optical loss budget

"Optical loss budget..." itemizes where the photocurrent goes, as a waterfall and
a table. Every row is a current in mA/cm², so the terms partition exactly the
current the incident spectrum carries over the modeled range:

```
J_incident
  − J_reflected            R
  − J_parasitic            each non-absorber layer, itemised
  − J_transmitted          T
  = J_absorber             J_SC,max of the absorber
```

Layers worth less than 0.1% are merged into one "other layers" row so the chart
stays readable. The parasitic rows sum to exactly the A_par the IQE tab divides
by, which is what keeps the two views consistent.

The last row is the unaccounted residual. The budget is exact arithmetic on the
TMM output, so anything left there is the model's own energy leak weighted by the
photon flux, not a bookkeeping error. Expect a few hundredths of a percent of the
incident current, and rather more with a front glass present.

The gap between J_SC,max and a measured J_SC is what the collection tabs are
for.

**Impact of dataset choice...**, beside the loss budget button, answers the
question the library raises: most common materials have several published
datasets, and choosing one has usually meant picking a citation. Pick a layer and
the dialog recomputes the absorber photocurrent with each dataset of that
material in turn, everything else held as it is, and lists each against the one
selected, beside its Kramers-Kronig and sub-gap grades. Read the grades with the
numbers: a dataset with an absorption floor collects photocurrent the real film
does not.

**Jsc,EQE**, the last column of the photocurrent table, is the current
the collection model predicts rather than the optical ceiling. The external
quantum efficiency is the absorber's generation profile, normalized to the
incident photon flux, integrated against fC(x) across the absorber:

```
EQE(λ)  = ∫₀ᵈ G(x, λ) f_C(x) dx / Φ(λ)
J_SC,EQE = q ∫ EQE(λ) Φ(λ) dλ
```

It needs an fC(x), so it shows a dash until **Calculate fC(x) and IQE** has
been clicked on the Collection Model tab; the fC(x) used is the one that click produced. With
fC = 1 everywhere it equals J_SC,max absorber exactly. If the stack has been
reversed since, fC(x) is reversed with it, so the contact it describes stays
the same contact.

### Sessions

**New** clears every input and starts a fresh session, after offering to save the
current one. **Undo** and **Redo** (Ctrl+Z, Ctrl+Y) step back and forth through
the last five edits to a field (a number, a choice from a list, a tick box), and
each first brings the field on screen, switching to its tab. Loading or saving
files is not a step, and it clears the history.

"Save session..." writes the stack, every material added at runtime with its n and
k arrays embedded, and the settings of the IQE and collection-model tabs, into one
`.oqe` file. Saving the stack alone stopped being enough: a number now also
depends on the absorbed-fraction method, the transmittance source, the rough
interface and its σ, whether the exit layer is an incoherent slab, which layers
the reflectance fit could move and between what bounds, and which collection model
was loaded with which parameters.

Runtime materials are embedded rather than referenced, because a Kramers-Kronig
result or a bandgap-shifted absorber exists only in memory and a project that
merely named it would not reopen elsewhere.

Older project files with the extension `.tmmproj` still open, since what
identifies a project is the format field inside it rather than its name. A name
typed without an extension is saved as `.oqe`, rather than as a file the open
dialog will not show. Loading tolerates missing sections, so
projects from an older build still open, and it reports any EQE files that have
since moved rather than failing.

A project also carries the SEM roughness analysis: the image itself,
embedded, with its scale bar calibration, the traced interfaces and every
setting of that window, so the roughness a stack was given can be traced back to
the micrograph it came from.

A .oqe file double-clicked in Explorer opens with its stack. "Open recent" lists the last eight sessions opened or saved. Every open and save dialog starts in the folder used last in the session.

Opening the example over a session with work in it (a stack changed since the window opened, or measurements loaded) asks first whether to save it. Opening the example or a saved session also refreshes the IQE tab's layer list, even when that tab is the one in front; before, it kept the previous stack's layers until another tab had been visited. A new session starts a fresh window, so it never had this problem.

### Tf, the front-stack transmittance

The optics table reports two AM1.5-weighted averages:

```
T_front   fraction of incident light reaching the absorber
Tf        = T/(1 − R) of the front stack, i.e. the fraction of the non-reflected
            light that reaches the absorber
```

Both come from a truncated stack: layers 0 up to the absorber, with the absorber
made the semi-infinite exit medium.

#### Why the absorber is semi-infinite, and not the full stack

This is the single most misunderstood choice in the tool, so it is worth setting
out fully.

Tf answers one question: **of the light that is not reflected away, what fraction
crosses the last front interface and enters the absorber?** That is a property of
the front stack alone. It is fixed once the light has entered the absorber, and
nothing that happens afterwards can change it.

Computing it on the full stack would answer a different question. The full stack
contains the back contact, which is usually a metal mirror. Light that crosses
into the absorber, travels through it, reflects off the back and returns is
counted again on the way out. The resulting number mixes two independent physical
facts: how well the front stack couples light in, and how well the back contact
sends it back. Dividing EQE by that mixture would attribute part of the back
reflector's behavior to the front stack, and it would make Tf depend on the
absorber's thickness, its absorption coefficient and the reflectivity of a layer
the light has not yet reached.

Making the absorber semi-infinite removes exactly that contamination. A
semi-infinite medium has no far boundary, so nothing returns:

- every photon transmitted across the last front interface is counted once,
- the absorber's own thickness cannot enter, since there is no second interface
  to set a phase,
- the layers behind it cannot enter, since they are not in the truncated stack.

The absorber's optical constants still matter, and must. The Fresnel coefficients
at the final interface depend on the complex index on both sides, so the fraction
that couples in depends on the absorber's n and k. What is excluded is only what
happens *after* coupling in.

There is a real cost to this choice, and the tool is explicit about it. Because
the layers behind the absorber are excluded, Tf ignores parasitic absorption in
the back contact, which for a metal-backed cell can be substantial. That is why
the IQE tab offers a second construction, `(1 − R − T) − A_par`, where A_par is
the modeled absorptance of every non-absorber layer taken from the full solve.
That form does account for the back, at the price of depending on the whole
model rather than on the front alone. Neither is universally right:

| Construction | Accounts for the back | Depends on absorber thickness | Use when |
|---|---|---|---|
| `(1 − R − T)·Tf` | no | no | the front stack is the uncertain part, or you want one Tf shared across devices |
| `(1 − R − T) − A_par` | yes | yes | the back contact absorbs significantly, and the full stack is trusted |

Two consequences worth remembering. **Tf cannot depend on the absorber's own
thickness**, so fitting only the absorber gives a per-device thickness but one Tf
for the whole set. And **a rough interface behind the absorber changes the
measured R but not Tf**, because that interface does not exist in the truncated
stack; the tool says so on the IQE tab rather than silently dropping it.

---

## 2. Thickness sweep

The controls sit in a column on the left, a third of the width, and the result
plot fills the rest.

Sweeps one or two layer thicknesses and reports J_SC,max of the active layer.
Both range boxes are checkable. With one ticked the result is a curve of J_SC,max
against that layer's thickness, with the maximum marked; with both, a surface
over the two, drawn as a heatmap or in 3D.

Each box opens at half the layer's own thickness either side of it, with the step
set to give 25 points, and the stack comes from the Stack definition tab without
being loaded by hand. One full TMM per grid point, so a two-layer sweep of 25 by
25 costs 625 solves. Exports the grid as a table.

Optimizing an absorber thickness here reflects optics only. It assumes every
absorbed photon is collected, which is exactly the assumption the fC(x) tab
exists to relax.

---

## 3. IQE / Collection Efficiency

Takes measured EQE spectra and extracts charge-collection parameters, following
Taretto's IQE analysis.

### Where the controls are

There is no separate Thickness fit panel. The fitted R, and
T when it was fitted, is drawn on the measurement plot at the top right as a wide
pale band under the measured curve, with its RMSE in the legend. The right-hand
column holds the bandgap box and the **Fit windows** box. Auto ranges
sits at the top of that box, then one group per region: sub-gap (Urbach), weak
absorption and strong absorption. The bounds of each group appear only when Auto
ranges is unticked. **Do not use the same window for every device** can be ticked
only while Auto ranges is ticked, because a window typed by hand applies to every
device. Fields in nm take whole numbers.

**Run analysis** and the buttons that act on its results (Apply fitted d to stack,
Optical-constant uncertainty..., the exports) sit in a bar under the page, so they
stay in view while the page scrolls. After a run the page scrolls to the results.

The results table sets fC(0) from the α⁻¹ extrapolation, ⟨fC⟩ and f_path in bold.
The notes of the analysis and the fit warnings are printed under the table.

The measurements panel is two columns: the buttons and the device list on the
left, a plot of every EQE, R and T loaded so far on the right, drawn as fractions
through the same percent-or-unity test the analysis applies. A file name in a
table is not evidence that the file was read as intended, and the three failures
this catches, a reflectance column picked wrong, a spectrum in percent beside one
in fractions, and an attached file that does not span the EQE, all used to
surface much later as an IQE that made no sense.

Under those buttons sit two selectors, one saying how R was measured and one how
T was. They replace the single selector that used to sit under the
reflectance-column picker, where it read as a property of that column rather than
of the measurement. A specular spectrum cannot supply the total the IQE
denominator needs, so the modeled diffuse part is added back to it and the
analysis says so in its notes; that add-back is skipped when the spectrum came
from the model rather than from an instrument.

The reflectance-column picker is switched off unless something loaded is an
instrument `.log` read by column name, since that is the only case it governs. A
device that is not one shows the name of the file its R was attached from, or
says there is none and that the model will supply it.

The interface roughness section is part of the layers-to-fit box, under the
layer rows: the interface drop-down on a line of its own, wide enough for its labels,
then σ and Lc side by side. The wavelength range of the analysis has its own pair of
fields just above the layers; they follow the range of the Stack definition tab until
they are edited here, and are then saved with the project. Roughness and layer thickness are degenerate against a reflectance, so
whichever is set first decides what the other comes out as, and the two belong on
one reading path.

The fitted R, and T when it is fitted, is drawn on the measurement plot at the top
right over the curve it was fitted to, with its RMSE in the legend. Every number
this tab reports rests on that thickness, so read the band before reading fC: a
constant offset, a band that misses and a fringe shifted in wavelength all show
there. The fit cost in the results table is one number for a whole spectrum, and
the Optical stack tab draws a different stack: the one in the editor at the
thickness typed into it, not the one this analysis fitted for this device.

Where T comes from when no file supplies one is a `Transmittance source`
selector inside the Optical model box: an opaque device, T = 0, or T modeled
from the stack. Opaque is the default. The separate "Measured transmittance" box
that used to carry this also loaded one shared T file; selecting every row in the
table and attaching a file does the same job and records which file it was. An older
project that names a shared file still uses it.

### Loading measurements

**One file, both halves.** An EQE `.log` carries both the EQE and the measured
specular reflectance (RS). The reflectance is what the optical model is fitted to
and the EQE is what the collection analysis consumes, so the optical and
electrical halves are guaranteed to describe the same measurement. This remains
the default, and it is the reason the reflectance column of the EQE file is
preferred over anything attached separately.

**Any other delimited file.** "Add EQE files..." also accepts `.dat`, `.csv`,
`.txt`, `.tsv` and `.asc`. Those carry no agreed conventions, so they open a
column picker rather than being guessed at silently. The reader:

* finds the data block as the longest run of numeric rows with a consistent
  column count, so a preamble containing numbers does not become data. The `.log`
  format needs exactly this: it has a `Zero Offset:` row of four values twenty
  lines above the real table.
* takes the last text line before that block as the header, if it has one, and
  numbers the columns if it does not.
* accepts comma, tab, semicolon or whitespace separation, and treats `#`, `%`,
  `//`, `;`, `!` and `'` as comment markers.
* reads the file whatever program wrote it: UTF-8 with or without a
  byte-order mark, which is what Excel's "CSV UTF-8" and this tool's own CSV
  export write; UTF-16, which is Excel's "Unicode text"; and Windows-1252. A
  decimal comma is read as a decimal point in a semicolon- or tab-separated file
  (`0,85`), which is how a Spanish or German Excel saves one.
* guesses which column is which by name, exact matches first. That ordering
  matters: the `.log` format has `CH3-Reflectance` at column 3 and the calibrated
  `RS` at column 8, and scanning left to right picks the raw detector channel.

**Units are detected and shown.** An abscissa lying entirely between
0.3 and 10 is read as photon energy in eV and converted to nm; an ordinate whose
maximum exceeds 1 is read as a percentage and divided by 100. Both guesses are
displayed as checkboxes you can override, and the preview table shows the
**converted** numbers, because an EQE of 0.62 and an EQE of 62 both look
reasonable on an axis that autoscales. Two cases where the guess is wrong and the
preview is the only warning: a spectrum that never rises above 1%, and a
measurement confined beyond 1240 nm whose eV values look like wavelengths.

**Separate R and T files.** "Attach R to selected..." and "Attach T to
selected..." give individual devices a reflectance or transmittance measured
elsewhere, which is what you need when R and EQE come off different instruments.
Selecting several devices and attaching one file applies it to all of them. The
Measurements table names the source for every device, so which reflectance a
device used is visible rather than inferred, and "Detach R and T" returns the
selection to the tab-wide settings.

**The EQE grid is the grid.** Everything attached is interpolated onto the EQE
wavelengths, since the IQE is formed per EQE point and has nowhere else to live.
If an attached file was measured on a coarser grid, the extra resolution in the
result is interpolation and not measurement. Where an attached file does not span
the EQE, those points are **dropped** rather than filled by holding the end value
flat: losing points is visible in the status line, an invented reflectance is not.


There is no **Interpolate x2** button: every automatic window
already spans 50 nm, and interpolation helped only hand-set windows. A session saved
with interpolated devices still opens on that grid and says so in the device
table. What follows explains how those points were made.

It is worth knowing which fits this can help, because the obvious expectation is
wrong. Every automatic window in this tool must cover 50 nm of spectrum rather
than a fixed number of points, so its minimum is computed from the grid and
doubles when the grid halves: a sub-gap tail 40 nm wide is 40 nm wide at any
step, and a fit that failed for want of span still fails. What interpolation
helps is a window set by hand, which asks only for three points inside the range
you typed and can hold too few of them on a coarse grid. A window 21 nm wide
holds two points at a 10 nm step and four after interpolation.

The EQE is interpolated between the logarithms of the measured values rather
than between the values. In the sub-gap tail the EQE is an exponential in photon
energy, which is the whole content of an Urbach fit, and a straight line drawn
between two points of an exponential lies above it: interpolating linearly would
bend the tail and bias the energy read off its slope. On a synthetic tail the
log rule is exact where a linear one is 8.8% out. R and T are interpolated
linearly, since neither is an exponential, and the measured points come back
unchanged rather than round-tripped.

Interpolated points are not independent measurements. A regression through them
keeps the same slope and reports a smaller standard error than the data
supports, so every device carrying them says so in the table, in the analysis
notes and in the header of every export.

### What the thicknesses are fitted to

The "Fit to" selector chooses which measured spectra the thickness fit uses:
reflectance, transmittance, or both. Whatever is not fitted is still modeled, so
a device measured only in transmission is fitted on T and its R comes from the
TMM. Asking to fit against a spectrum that was never supplied is an error rather
than a silent fallback, because the fit would otherwise run against nothing,
return the starting thickness and report a cost of zero, which reads as a perfect
fit.

**When both are used, each carries the same total weight** regardless of how
densely it was sampled. Without that, a 120-point R and a 20-point T would be
combined six to one and the result would be an R fit with a rumor of T in it. A
single-dataset fit is left as the plain sum of squares it always was: rescaling it
would be harmless in principle, since the minimum does not move, but L-BFGS-B
stops on absolute changes in the objective and rescaling would quietly shift
thicknesses that are already reported.

**Why the choice matters more than it looks.** On a semi-transparent test stack,
the reflectance cost as a function of absorber thickness has **four** local minima
(210, 298, 420 and 616 nm) while the transmittance cost has **one**. Both have
their global minimum at the true 420 nm, so neither is wrong, but a local
optimizer started 90 nm away converges to 298 nm on R and to 420 nm on T or on
R and T together. Reflectance is oscillatory in thickness; transmittance is
governed by αd and is not. If only R is available, use the cost-landscape scan
before trusting a fitted thickness, and start the fit near the answer.

### Trying other materials

The Fit R / T window has the same button: it ranks the n,k sets of one layer by
the match to the R or T imported there, and a fit window with a single fittable layer
has that layer ticked from the start.

**Try other materials...**, beside the layers to fit, swaps one layer's n,k for
each of a set and ranks them by the reflectance or transmittance match, without
a trip to the Stack tab per candidate. Pick the layer and the thickness
range to fit it in. The sets of the layer's own material are ticked to start
with, also when the stack names the layer by a short name such as ITOM,
and the list can be filtered and ticked by hand. For every set the layer's
thickness is fitted to each loaded device with this tab's settings (fit target,
roughness, measurement errors), together with the other layers ticked for
fitting, starting from the Stack tab's thicknesses. The table ranks the sets by
the RMSE between modeled and measured spectra in percentage points, averaged
over the devices, with the fitted thickness beside it. **Use this material**
writes the chosen set and its thickness into the Stack tab; run the analysis
again to recompute the IQE with it.

Read the ranking as a screen, not a verdict. A free thickness absorbs part of a
wrong n,k, sets a few tenths of a point apart are not told apart by the
measurement, and a set that stops at the edge of its range may be winning only
because the range ends there; the table says when it does. Searching every
fitted layer's whole range is available but off by default: with the absorber
refitted too, it moved a 630 nm perovskite to its 830 nm fringe order for every
ITO tried, which ranks the fringe order rather than the material.

### What EQE is divided by

Two IQE curves are reported for every device.

**Whole device**, needing no optical model at all:

```
IQE(λ) = EQE(λ) / (1 − R − T)
```

**Active layer**, by one of three methods, chosen with the "IQE method" selector:

```
`rt_apar`   IQE_al = EQE / (1 − R − T − A_par)      recommended
`rt_tf`     IQE_al = EQE / [(1 − R − T) · Tf]
`tf`        IQE_al = EQE / Tf                       kept for reproducing old results
```

A_par is the modeled absorptance of every layer other than the absorber,
summed. Subtracting it from the measured (1 − R − T) leaves the photons absorbed
in the absorber itself. This is the most direct of the three: it needs no
semi-infinite approximation, and unlike Tf it also counts the layers *behind* the
absorber, which for a metal-backed cell is where much of the parasitic loss sits.

**A_par carries the scattered component automatically.** When a rough interface is
enabled, the roughness model has already redistributed the non-specular flux into
the per-layer absorptances before they are summed, so diffusely coupled light is
counted where it is absorbed rather than dropped.

The three methods do not give the same answer, and the difference is not small
enough to ignore. `rt_apar` is the one to prefer: it is the only one that
subtracts the parasitic absorption explicitly, so it is the only one whose
active-layer IQE cannot be inflated by light the other layers took.

The denominator of the active-layer forms is the **absorbed fraction**: of every
incident photon, the fraction that ends up absorbed in the absorber itself.

The two factors compose without double-counting reflection:

- (1 − R − T) uses the device's own measured R and T, converting EQE from "per
  incident photon" to "per photon absorbed anywhere in the device".
- Tf, normalized as T/(1−R) of the front stack, converts that to "per photon
  absorbed in the absorber", which is what the slab derivation requires.

The older convention EQE/(1−R−T) alone attributes all absorbed light to the
absorber, so parasitic absorption in the electrodes and transport layers inflates
that fraction and depresses IQE, wavelength-dependently.

**Transmittance source.** T can come from three places: `Opaque device (T = 0)`,
a `Measured T file`, or `Model T from the stack`. The last runs the full TMM with
that device's own fitted thicknesses and roughness, so the modeled T is
consistent with the modeled Tf rather than an independent guess. Use it for a
semi-transparent device with no measured spectrum, where assuming T = 0 would be
worse than trusting the optical model you have already fitted.

### What is extracted

With α from the absorber's own tabulated k:

| Regime | Relation | Yields |
|---|---|---|
| Strong absorption, α⁻¹ ≪ d | IQE ≈ fc(0) + fc′(0)·α⁻¹ | fc(0), fc′(0) |
| Weak absorption, αd ≪ 1, step 1 | 1 − R − T ≈ A_par + f_path·α·d | f_path, A_par |
| Weak absorption, αd ≪ 1, step 2 | EQE ≈ f_path·⟨fc⟩·α·d | ⟨fc⟩, the average collection efficiency |
| Sub-gap tail | ln(IQE) linear in E, slope 1/E_U | Urbach energy |

**Each window is found by a search.** Every contiguous run of at least the
minimum length is fitted and the one with the smallest residual standard error
wins. R² is not used to select, because it cannot be compared between windows of
different width: see "The error bar on fc(0)" below. Each search has its own
physical limits. The strong-absorption window lies below α⁻¹ = d/2, where the
first-order expansion holds, and uses only points where A_par/A_act is below the
limit set beside the plots (10% by default). Its slope may have either sign. The
weak-absorption window stops at α·d = 0.3, a limit that follows the absorber
thickness. The Urbach window lies below the measured Eg,PV, with the soft
shoulder under the edge left out.

**The shortest window follows the measurement grid, for both fc quantities.** A
five-point window means something different on every grid: at a 10 nm step it
covers 40 nm of spectrum and is a real feature, at 1 nm it covers 4 nm, which is
narrower than any structure an EQE curve contains and is fitted with R² above 0.99
by noise alone. Since the search keeps whichever window fits best, the shortest
allowed window is where a spurious answer enters, so it is set from the step
instead of being a constant:

```
min points = ceil(50 nm / step), never below 5
```

| measurement step | shortest window |
|---|---|
| 10 nm | 5 points |
| 5 nm | 10 points |
| 2 nm | 25 points |
| 1 nm | 50 points |

A window therefore always covers at least 50 nm of spectrum. The step is the
median spacing of the measured wavelengths, so an instrument grid that drifts (the
bundled logs vary between 4.92 and 5.08 nm) still reads as 5 nm. The count that
was used is reported in the status line after every run.

If a band holds fewer points than the rule asks for, the minimum is relaxed to
what fits and the fit says so rather than returning nothing. The weak-absorption
band is the one this usually applies to, because it is narrow and a 5 nm
measurement grid puts few points in it. The relaxation appears as a fit warning.

This applies to the strong-absorption and weak-absorption fits, the two that
produce an fc. The strong-absorption window needs at least 75 nm of spectrum,
which is 15 points at a 5 nm step. The Urbach and Tauc window
searches use a fixed five-point minimum.

**Several devices share one window**. With two or more devices loaded,
each analysis fits all of them over the same window, so their fC(0), collection
length and Urbach energy are compared over the same part of the spectrum. The window is chosen from those the devices find for themselves: each
candidate is applied to every device, and the one with the least total relative
scatter wins, where a device's scatter in a candidate is compared with its scatter
in its own window (the regression's standard error for the strong-absorption and
moment fits, 1 − R² for the weak-absorption and Urbach fits). A candidate that
gives any device an unphysical answer, an fC(0) outside [0, 1] or a negative
Urbach energy, is skipped. The fit notes say "common window, shared by all N
devices". Tick **Do not use the same window for every device** to fit each device
in its own window.

**A window can also be set by hand.** Untick **Auto ranges** in the Fit windows
box and the bounds of each region appear, each in the unit of the axis its panel
is drawn on: the Urbach window in eV, the weak-absorption window in cm⁻¹ of α,
and the two strong-absorption windows in nm, of α⁻¹ and of ⟨x⟩. A pair of bounds
counts once its upper bound is above its lower bound. The typed values are kept
when Auto ranges is ticked again, so the two results can be compared.

A hand-set window replaces the search. All points inside it are fitted, with the
sign, quality and A_par/A_act filters off. A window holding fewer than three
points is reported with the number of points it holds, and no line is fitted.

**Every panel shows the window its fit used**, shaded in the device's color, with
that stretch of the line drawn solid and the extrapolation dashed, whether the
window was searched or typed.

**The weak-absorption fit is read in two steps over one window.** The
absorber takes f_path·α·d of the incident light, f_path being the light-path
enhancement of the stack, so 1 − R − T plotted against α is a line, A_par +
f_path·α·d: its slope divided by d is f_path and its intercept is the mean
parasitic absorptance A_par, which has to be positive. The EQE is that absorbed
light times the average collection, so EQE against α is a line through the
origin, f_path·⟨fc⟩·α·d, and ⟨fc⟩ is the ratio of the two slopes. Dividing the
slope of the IQE by d alone would put f_path (1.6 to
2.1 on the bundled device) inside ⟨fc⟩. The EQE is fitted rather than an IQE
because every IQE divides it by an absorptance that itself rises with α. Both
slopes and A_par have to be positive. When one is not, the panel and the fit
warnings say so: change the fit window by hand, and if no window helps, the
optical constants or the model do not apply to the sample under study.

The fit needs two further guards. Points below an EQE noise floor are dropped,
and a window must span at least a factor of two in α. Below the gap the tabulated
k flatlines, so α stops changing while the EQE keeps falling, and a handful of
points spanning almost no range in α will fit a straight line with a high R² and
return an implausibly large ⟨fc⟩. The fit also flags a ⟨fc⟩ above 1.

**The Urbach window.** Every contiguous run of at least 5 points below the
measured Eg,PV is fitted and the one whose R is closest to 1 wins. A fixed
offset below the gap is left out first: the tail is exponential only well below
the edge, and the rounded shoulder just below it would bias E_U high.

fc(0) is the collection efficiency of carriers generated at the front face;
fc′(0) is how fast it degrades with depth. The traffic light scores three sanity
conditions: 0 ≤ fc(0) ≤ 1, fc′(0) < 0, and 10 meV < E_U < 40 meV.

**The strong-absorption window**. It lies below α⁻¹ = d/2, and
among windows that fit statistically as well as the best, the one centered
nearest α⁻¹ = d/4 wins. Past d/2 the first-order expansion no longer holds and
the curve bends.

There is no fixed lower bound in α⁻¹. The
points close to α⁻¹ = 0 are usually unusable for another reason: at short
wavelengths the front contact and the transport layers absorb, and the IQE there
is the measured EQE divided by an absorptance that the optical model had to
apportion between the layers. So the search uses only points where A_par/A_act,
the light absorbed outside the absorber over the light absorbed in it, is below
the limit set by **Shade red where A_par/A_act >** (10% by default). Unticked,
every point may enter the window. A change of the limit applies from the next
Run analysis. On the bundled example the window moves from 100-140 nm (10
points) to 65-176 nm (25 points), and fC(0) from 0.946 to 0.933 against a true
0.940.

The slope may be positive or negative. A rising IQE near the front face is
possible (for example with a dead layer at the back contact), and the fit
reports its sign as found.

**The fit bounds the intercept at 1.** Windows whose line extrapolates past 1 are
rejected before R² is considered at all. Within the transport models this tool
implements, one absorbed photon can deliver at most one collected carrier, so an
intercept above 1 is outside what any of them can describe and the window that
produced it is not a useful answer. That is applied as a rejection rather than as
a rule to move the window further out, because the direction that fixes a
violation depends on the curvature of the particular IQE curve.

If nothing in the allowed range satisfies the bound, the least-violating window
is returned with a message. That case points at the optical model rather than at
the fit, and the stack definition is the thing to revise.

The window used is reported for each device.

### The generation-depth axis: α⁻¹ and ⟨x⟩

The strong-absorption fit extrapolates IQE to zero along an axis of length. Which
length is not arbitrary, and α⁻¹ is not the exact answer.

![Generation through the bundled example absorber, summed over 350 to 800 nm, with the mean depth ⟨x⟩ marked. This is computed by the same solver the analysis uses.](figure:generation)

What the IQE is, for a collection function varying with depth, is the
generation-weighted average of fc over the absorber:

```
IQE(λ) = ∫ fc(x)·G(x,λ) dx  /  ∫ G(x,λ) dx
```

Expand fc about the front face, fc(x) ≈ fc(0) + fc′(0)·x, and the integral
collapses:

```
IQE(λ) ≈ fc(0) + fc′(0)·⟨x⟩(λ),      ⟨x⟩ = ∫ x·G dx / ∫ G dx
```

So the variable the IQE is linear in, to first order, is the **first moment of the
generation profile**. Nothing in that derivation mentions α.

α⁻¹ enters as a special case. For a semi-infinite absorber with no interference
and no rear mirror, G ∝ α·e^{−αx} and ⟨x⟩ = 1/α exactly. Plotting against α⁻¹ is
therefore plotting against ⟨x⟩ for a slab that does not resemble a thin-film solar
cell. The tool computes ⟨x⟩ from the TMM's own generation profile and draws both
series on one length axis, filled circles for α⁻¹ with a dashed fit, open squares
for ⟨x⟩ with a dotted fit.

**Where they agree and where they do not.** The two agree closely wherever
α⁻¹ is small against the thickness, which covers the strongly absorbed half of
the spectrum. They separate in the tail: ⟨x⟩ is bounded by the absorber and
settles near d/2 because generation spreads over the whole layer and the mean
depth stops moving, while α⁻¹ is unbounded and runs to hundreds of micrometers
below the gap. That number is a statement about an infinitely thick slab, not about
the device.

**What it does to the answer.** Both extrapolate to the same place, so fc(0) is
robust: refitting against ⟨x⟩ moves it by +0.0001 to +0.0063 across the five
devices, well inside the window systematic. fc′(0) is not: it changes by 10 to
45%, because ⟨x⟩ compresses the axis relative to α⁻¹ and the slope must steepen to
compensate. The same pattern as the optical-constant uncertainty, and for the same
reason: an intercept read at zero is insensitive to how the abscissa is scaled and
a slope is not.

**The fit still uses α⁻¹.** ⟨x⟩ is reported alongside so the size of the
approximation is visible, and nothing already published moves. The ⟨x⟩ answer is
fitted by exactly the same window search, so a difference between the two is a
difference of abscissa and not of method.

Both appear in adjacent columns of the summary table, `fc(0) vs α⁻¹` beside
`fc(0) vs ⟨x⟩` and the same for the slope, each with its own systematic term. The
plot shows the same thing as two stacked panels sharing an x axis, α⁻¹ above and
⟨x⟩ below.

**Scattering.** With a rough interface enabled, some flux is scattered and the
scattering model folds what it absorbs into per-layer totals, which carry no depth
information. Left out, that light would be missing from ⟨x⟩ entirely and bias it
towards the specular profile. It is put back under the same assumption the
scattering model itself makes, a single effective propagation angle, so inside the
layer it attenuates as exp(−α·pathF·x) with its integral fixed to the absorptance
the model assigned. This is an approximation on top of an approximation: a real
diffuse field is a distribution over angles, and light entering from the rear is
treated like light entering from the front. Where the scattered fraction is small
it hardly matters; where it is large, ⟨x⟩ inherits the crudeness of the roughness
model.

**Numerical accuracy.** The moment is a midpoint-rule integral on the TMM's own
depth grid, so its error falls as the square of the step and is one-signed. On the
default 1 nm grid ⟨x⟩ exceeds the exact 1/α of a Beer-Lambert slab by 2 parts in
10⁴ at the strongly absorbed end, where the attenuation length is around 19 nm.
Measured against the analytic answer: 0.36% at a 4 nm step, 0.089% at 2 nm, 0.022%
at 1 nm, 0.006% at 0.5 nm. A ⟨x⟩ very slightly above α⁻¹ is arithmetic, not
physics.

**One inconsistency to know about.** The fC(x) tab models EQE by integrating a
collection function against the generation profile, and that integration still
uses the coherent profile alone, without the diffuse channel added here. The two
therefore disagree slightly when roughness is on. Adding it there would change
numbers on that tab, so it is deliberately left for a version that says so.

### The error bar on fc(0)

fc(0) is usually the number that leaves this tool and goes into a paper, so it is
reported with an uncertainty. Two independent contributions are computed and kept
separate, because they say different things and have different remedies.

**Statistical, `fc(0) stat`.** The ordinary least-squares standard error of the
intercept inside the window that was used:

```
se(intercept) = sqrt( s² · (1/N + x̄²/Sxx) )
s² = SSres/(N-2),   Sxx = Σ(x - x̄)²,   x = α⁻¹
```

This is how far the scatter of the points allows the extrapolated intercept to
move. Note the x̄² term: the window sits below 0.5·d while fc(0) is
read at α⁻¹ = 0, so the error grows with the distance from the window to the
origin. That is correct behavior and it is the price of an extrapolation. It
shrinks by measuring more points or less noisily.

**Systematic, `fc(0) syst`.** Half the range of the intercept over *every* window
whose residual standard error is not significantly worse than the best one, judged
by an F test on the ratio of their variances at the 5% level. Those windows fit
the data equally well by the criterion used to choose between them, so the search
cannot claim to know which is right, and their spread is the part of fc(0) that
the measurement does not determine. It does not shrink by measuring more points.
It shrinks by knowing the absorber thickness well enough to place the window, or
by fixing whatever curvature is making distant windows disagree.

The comparison is on the residual standard error and never on R². R² depends on
how far the x values are spread, because the total sum of squares it is measured
against grows with that spread, so a wide window scores better than a narrow one
on identical data. Selecting on R² therefore selects the widest window available
rather than the best-fitting one, which is exactly what it did before this was
corrected. The residual standard error, `s = sqrt(SSres/(N-2))`, is in the units
of the data and is comparable between windows of different width. R² is still
reported, because it is familiar, but nothing is decided by it.

The two are added in quadrature for the single ± figure in the status line. The
systematic term is routinely the larger of the two, which is the argument for
reporting it at all: quoting only the regression error understates the
uncertainty on fc(0), often by a large factor.

The strong-absorption panel shows the total as the error bar at the intercept. The envelope of
the admissible windows is not shaded, since it would read as a confidence band;
its two edges are in the results table as fc0_lo and fc0_hi.

The same machinery reports a range for the Urbach energy and for ⟨fc⟩, since all
three fits share the window search. Those appear in the Consistency tab rather
than in the summary table.

Neither of these two covers the x axis. Both assume α is exact. It is not, and
that is what the next section is for.

**A window far from the origin.** When the near edge of the strong-absorption
window lies more than three window widths from α⁻¹ = 0, fc(0) is a long
extrapolation. The note says how far and quotes the fc(0) range
over the windows the search could not tell apart, for example "extrapolated 3x
past a 43 nm window; the 149 tied windows give fC(0) 0.872 to 0.949". When that
range is within ±0.05 the note is gray and fc(0) is used as it is. Wider, or
with no tied windows to compare (a window typed by hand), fc(0) is marked
unsupported in red, its line is faded and the fC(x) tab uses it as a weighted, not a hard,
constraint. The window search centers on α⁻¹ = d/4, so on a perovskite most
devices sit about three widths out, and the range of the tied windows decides.

### Optical-constant uncertainty

α is computed from a tabulated extinction coefficient, so the horizontal axis of
the strong-absorption fit carries the error of that table, and least squares
assumes the horizontal axis is exact. "Optical-constant uncertainty..." on the IQE
tab propagates it.

**How.** Nothing is corrected analytically, because k does not enter the answer
through one path. It sets α on the x axis, and it also enters the transfer matrix,
so it changes Tf, the parasitic absorptance, the modeled reflectance and
therefore the fitted thickness. Each realization perturbs the optical constants
and then re-runs the whole chain: refit the thickness against this device's
measured reflectance, recompute Tf and the absorbed fraction, form the IQE, and
search for the fit window again. The spread of the answers is the uncertainty.

Three perturbations, chosen for what they represent physically:

| Perturbation | What it stands for |
|---|---|
| Scale error on k | Calibration of the measurement that produced the table. One factor per realization, since it is correlated across wavelength. |
| Band-edge mismatch | A rigid shift of the wavelength axis: the tabulated material is not quite the film. The tab measures this mismatch against Eg,PV, so set it from that. |
| Point-to-point noise | Reading error of the table. Partly averages out along a window. |

**fc(0) and fc'(0) do not carry the same error, and this is the main thing to take
from the dialog.** α is proportional to k, so scaling k by (1+ε) compresses the x
axis, α⁻¹ → α⁻¹/(1+ε). Fitting a straight line to the same y values then leaves
the intercept exactly where it was, because the intercept is read at α⁻¹ = 0 and
that point does not move, and multiplies the slope by (1+ε). So:

* **fc(0) is invariant** under a calibration error in k. It is disturbed only by
  what is not a pure rescaling: the band-edge shift, which changes the shape of
  α(λ), and the refitted thickness, which moves the window bounds.
* **fc'(0) inherits the calibration error one for one**, at minimum, and usually
  worse, because a scale error on k also moves the window the slope is fitted
  over. fc(0) is far less sensitive to the same error. fc'(0) is never better
  known than the nk table it came from.

The practical consequence: quoting one interval for both numbers is wrong in both
directions. If you report fc'(0), you must state how well k is known.

**When the slope is not resolved.** The spread of fc'(0) is often comparable to
fc'(0) itself. The dialog says so and withholds the relative figure, because a
percentage of a quantity indistinguishable from zero is meaningless. In that
regime the sign of the slope is not established either, so the consistency check
that grades a positive fc'(0) as a failure is uninformative. Collection is simply
flat over the fit window.

**Do not add this to `fc(0) syst`.** The window search runs inside every
realization, so the interval reported here already contains the window-choice
term. Adding them would double count, and would assume an independence that does
not hold: perturbing k moves the points, which changes which windows are
statistically indistinguishable.

**Two limitations, both stated in the dialog.** n is held fixed by default, so the
result is a lower bound: n and k are linked by Kramers-Kronig, and a k that is 5%
low implies an n that is wrong too. Perturbing them independently is not
consistent either, which is why the option is off rather than on. And the defaults,
5% and 3 nm, are placeholders, not measurements. Replace them with what your own
ellipsometry or the source publication supports, and say in the paper which you
used.

**The decomposition.** Ticking the extra box repeats the run with one perturbation
active at a time, to answer which measurement would have to improve. Three
warnings apply. The terms do not sum to the total and must not be added in
quadrature, because all of them act through the same refitted thickness and the
same window search. The order below the leading term needs realizations to mean
anything: measured across three seeds, it permuted freely at 50 draws and was
stable at 200 and above, which is why the default is 200. And terms within about
20% of each other stayed tied even at 400 draws, so read a close pair as a tie.

**Export.** "Export realizations..." writes every draw, not just the summary, so a
different quantile or the correlation between fc(0) and the refitted thickness can
be had without re-running anything. The header records the assumed uncertainties,
the seed and the build.

### Roughness scan

Sigma stays manual. The scan sweeps it and reports, at each value, the RMSE
against the measured reflectance, the refitted thickness, Tf, and fc(0). The
shaded band marks the sigma values whose RMSE is within 5% of the best, which is
the range the measurement genuinely cannot distinguish. Report the fc(0) spread
across that band as a systematic uncertainty.

### Cost landscapes

On the fC tab the lengths (La, d and the others) are scanned in nm, as they are
entered in the parameter table, and the From and To fields take engineering notation
such as 1.3e-1.

The same idea, generalized. "Cost landscape..." in the thickness-fit dialog and on
the fC tab walks one or two parameters and shows the surface the fit is
minimizing, rather than the single point it lands on. One axis answers "does the
data determine this parameter"; two answer "do these trade against each other".

What matters is not the minimum but the region within a tolerance of it, outlined
on the plot, and how far the reported quantity moves across that region. That
spread is the systematic uncertainty to quote. A region covering more than half an
axis is flagged as not determined, meaning the scan range rather than the data is
setting the answer.

The scanner (`src/tmm/landscape.py`) knows nothing about optics or transport: it
takes a cost callable, the axes, and an optional callable reporting derived
quantities. `validate_landscape_loss.py` checks it against analytic surfaces whose
degeneracy is known, including a ridge valley, which is the shape both the
σ-versus-thickness and the u-versus-w problems take.

Run on the reflectance fit of a real device it reproduces the dedicated sigma
scan independently: σ from 20 to 25 nm and absorber thickness 617 to 648 nm all
fit within 5% of the best cost.

### Kramers-Kronig quality grading

Every material carries a verdict on whether its tabulated `n` follows from its own
`k`. It is shown per layer in the stack table, in the Sources dialog and in the
workbook's Sources sheet, as Consistent or Inconsistent.

The verdict reads a local number: the largest rms of the residual over
any 0.3 eV of the central 80% of the window's photon-energy span. The
limit is 1.5%, the level 95% of 47 of the 49 exactly causal Palm model columns stay
under once the background described below is removed. The other two each hold a
Tauc-Lorentz line 0.0001 to 0.0003 eV wide, an artifact of the source's fit that no
1 nm grid resolves, and are left out. The whole-window rms is also computed and shown beside it. It is not cut into grade
bands (Excellent under 1% through Bad over 10%), because negative controls showed such
bands carried no evidence: faults put into the exact Palm columns were detected at
the 5% rate the unperturbed columns already reach. With the two-pole background and
the 1.5% limit the local number detects a bump of 0.05 in `n` on nine in ten
exact columns and two in three well-measured ones, and a 0.08 eV shift of `k`
against `n` on three in four well-measured ones. An offset, a
tilt or a scaling of `n`, or a baseline in `k`, passes whatever its size, because
those are the shapes the background removes, so a pass is weak evidence.

A second control tests whether that limit transfers to absorbers with a band edge and an exciton,
which the transparent conductors behind it do not have: 9,600 exactly causal synthetic perovskite spectra
(`tools/make_perovskite_control.py`) over four windows, grids of 1 to 10 nm and exciton widths of 0.005 to
0.05 eV. Where the narrowest peak of `k` spans three grid steps or more, the 95th percentile of the local
number is 1.11% and 2.6% of the spectra exceed the limit, so the limit is kept. Where a feature is narrower the
transform cannot see it and exact data fail (95th percentile 2.94%, 22.3% above the limit; 21% at widths of 0.005
and 0.01 eV, 30% on a 10 nm grid): the verdict is valid only with that many steps across the narrowest peak. The Sources sheet records the step of
the file each column was imported from ("Native step (nm)"), and for a traced figure the step of the trace.

Only the `k -> n` direction is used. Over the same window it is about two orders
of magnitude more accurate than `n -> k`, so grading with the other direction
would mostly grade the window.

The residual is measured after removing a three-term background, `1`, `λ²` and
`1/λ²`. Those are the leading terms of the truncation error a finite window
introduces: weight above the window contributes a constant, weight below it, which
is free-carrier absorption, contributes `1/ω²`. Removing only the constant is the
ordinary anchored transform and it is not enough. Crystalline silicon has its E2
critical point at 288 nm, just outside the blue end of the grid, and Green's
reference dataset scores 13.8% against a constant background and 4.8% against all
three.

The background is the two poles themselves rather than their leading
terms: a constant plus `1/(E_uv² − E²)` and `1/(E_ir² − E²)`, with `E_uv` and
`E_ir` fitted on a grid and kept outside the window by 5% of its photon-energy
span. A distant `E_uv` and `E_ir = 0` give back the three terms, so nothing the old
background removed is kept. What changes is a feature just outside the window,
whose curvature the leading terms could not follow. On the exact Palm columns the
median local residual falls from 3.0% to 0.9%. Of the two crystalline silicon
tabulations that failed the 4.7% limit, Jellison 1992 falls from 5.6% to 1.6%,
just above the 1.5% limit, and Green 2008 to 3.5%, near its blue edge, where `k` is
3.7 at 250 nm.

Two kinds of column are refused rather than scored, and both refusals matter.

A metal cannot be graded from a visible-to-NIR window at all. Its response is
dominated by free carriers whose oscillator strength sits decades into the
infrared, so the measured `k` contains almost none of the integral that produces
`n`. Graded anyway, silver comes out at 2332% against a constant background and
534% against all three, which says nothing about silver. The screen is physical:
`ε₁ = n² - k²` is negative wherever the response is metallic, and a material
negative across more than half its window is refused. The four metals in the
workbook are at 99.9% or above; the next material down is at 26%.

A column with `k = 0` transforms to a constant, so after the background is removed
its residual is exactly zero and it would pass perfectly. It has not passed; it
is untested.

`MaterialDatabase.kk_quality` computes and caches the verdict on demand, so a
material registered at runtime is graded like one that shipped. The workbook
column is a precomputed copy, refreshed by `tools/refresh_kk_column.py`, so the
Sources table can be opened without running a hundred O(N²) transforms. This is
independent of provenance and answers a different question: a column can be
exactly some paper's published numbers and still fail, and one can be verified to
floating-point against a public catalog and be ungradeable here.

### Choosing the incident spectrum

Every photocurrent is computed against the spectrum chosen in the toolbar, at the
level beside it. AM1.5G at 1000 W/m² is the default and reproduces every earlier
version of this tool.

Bundled in `data/spectra.csv`: AM1.5G (ASTM G173-03 global tilt, 1000.371 W/m²),
AM0 (ASTM E-490, truncated at 4000 nm, 1354.35 of the 1366.09 W/m² solar
constant) and the CIE 1924 photopic V(λ) from cvrl.org, which peaks at exactly
1.0 at 555 nm.

The level can be set as an irradiance in W/m² or an illuminance in lux, the
latter through `lux = 683 ∫E(λ)V(λ)dλ`. The conversion depends on the shape of
the spectrum, so the same lux is a very different power for different lights:
AM1.5G at one sun is 109,454 lx, or 109.5 lm/W.

No indoor spectrum is bundled. The CIE white LED illuminants LED-B1 to B5 are
published in CIE 15 and not freely redistributable, and a color temperature does
not determine a spectrum: generating one would give a blackbody, which is not
what a phosphor-converted LED emits. The 2026 consensus on indoor photovoltaic
measurement (doi:10.1038/s41560-026-02101-x) recommends measuring the lamp
itself, adopting LED-B3 or LED-B4 as the reference with LED-B1 for warm
residential work, and testing at 50, 200 and 1000 lx. Load the measured spectral
power distribution through "Load spectrum..." and set the illuminance: the file
carries the shape, the lux carries the level. Scaling AM1.5G down to an indoor
lux is not a substitute, and the size of the error is easy to see: 200 lx is
about 183 µW/cm² with AM1.5G's shape against the 62.6 to 65.5 µW/cm² (380 to
780 nm) the consensus gives for the LED illuminants.

#### Testing a stack under indoor light, step by step

Indoor photovoltaics is not solar photovoltaics at a lower brightness. The
spectrum is different, not just dimmer, and the single most common mistake is to
take AM1.5G and turn it down. This is the procedure, following the 2026 consensus
on indoor photovoltaic measurement (doi:10.1038/s41560-026-02101-x).

**1. Measure your lamp's spectrum.** This is the step that cannot be skipped.
Put a calibrated spectroradiometer where the device will sit, facing the light as
the device will, and save the result as two columns: wavelength in nm, then
spectral irradiance. A color temperature is not a substitute. CCT does not
determine a spectrum, and two lamps both sold as 2700 K can differ by several
percent in the photocurrent they produce, because the phosphor mix is the
manufacturer's own.

**2. Load it.** Toolbar, `Light` → `Load spectrum...`. Any two-column text file
is accepted: tabs, commas, semicolons or spaces, and header lines are skipped.
The units of the second column do not matter, because step 3 rescales it. Only
the shape of the spectrum survives that, which is all the file is being asked
for.

**3. Set the level in lux.** Change the unit box from `W/m²` to `lux` and enter
the illuminance. The consensus asks for three: **50 lx**, a dim room; **200 lx**,
the primary reporting condition and typical of an office desk; and **1,000 lx**,
a bright commercial space such as a supermarket. Report all three. The conversion
from lux to irradiance runs through the eye's response V(λ), so it depends on the
shape of the spectrum you loaded and not on any assumption made here.

**4. Narrow the wavelength range to the lamp.** In Stack settings, set the range
to roughly the band the lamp actually emits in, usually 380 to 780 nm, rather
than the 325 to 850 nm default. Not strictly required, since wavelengths outside
the loaded spectrum receive no light and contribute no current, but it removes
the warning in step 5 and keeps the figures to the region where there is
something to see.

**5. Read the Consistency tab.** It reports whether the spectrum covers the
computed range:

    The spectrum covers the computed range
      led_2700K stops at 380-780 nm; 325-380 nm and 780-850 nm is outside it
      (24% of the points)

For a white LED that is expected and needs no action: the lamp emits nothing
there and the photocurrent correctly excludes it. It matters when the file was
truncated rather than finished, because then the missing band is light the device
would really see. The tab says which case it cannot tell apart, and step 4 makes
the question go away.

**6. If you want a reference lamp rather than your own.** The consensus names
**LED-B3 (4,000 K)** or **LED-B4 (5,000 K)** as the best-practice reference, with
**LED-B1 (2,700 K)** for work aimed at warm residential lighting. Those five CIE
white LED illuminants are published in CIE 15; obtain them and load them exactly
as in step 2. They are deliberately not bundled here: they are not freely
redistributable, and generating one from its color temperature would produce a
blackbody, which is not what a phosphor-converted LED emits.

**What not to do, with the number attached.** Do not dim AM1.5G to an indoor
illuminance. It is the obvious shortcut and it is wrong by about a factor of
three: AM1.5G's shape set to 200 lx comes to **183 µW/cm²**, where the consensus
gives **62.6 to 65.5 µW/cm²** (380 to 780 nm) for the LED illuminants at the same
200 lx (35 to 37 µW/cm² in the consensus are maximum power
densities, not irradiances). Sunlight
puts most of its power in the infrared, where the eye scores it as nothing, so
matching the lux badly mismatches the power. The application will let you do it,
and the resulting J_SC,max will be too large.


**A free-carrier crossover can be graded instead of refused.** The rule above,
refusal, is the default and is what the grades stored in the workbook were
computed with. The Sources window carries a switch, "Grade free-carrier
crossovers", that changes it: with the switch on, each of those columns is
graded over the part of its window below the crossover and the verdict says
where it stopped, as "Inconsistent (1.66%, graded to 1260 nm)".

The argument for the switch is the same measurement that justifies the refusal.
If the residual moves by a factor of forty while the data does not, the window
is wrong rather than the data, and the remedy that follows is to stop the window
at the crossover and grade what is left. What that returns is an upper bound
rather than a best estimate, because the transform is already being stretched as
the window approaches the crossover: the same indium tin oxide has an rms of 1.76% to
its crossover at 1260 nm and 0.3% over 325 to 1000 nm. The material is at least
that self-consistent.

It is a switch rather than the default because the published rule is refusal and
a stock build should reproduce the published numbers. The survey tool
takes `--grade-crossovers` for the same reason.

### Sub-gap floor: the second data-quality axis

Kramers-Kronig grading answers whether `n` and `k` agree with each other. It is
close to blind to a slowly varying baseline added to `k`, because such a baseline
barely perturbs the dispersion of `n`. A dataset can therefore be entirely
self-consistent and still claim absorption a hundred nanometers below its own
edge: `CsPbI₃:Eu γ-phase [1.74] (Valastro 2021)` is Consistent on
Kramers-Kronig and its absorption never falls below 6.0e3 /cm in the 104 nm of
data past its edge.

The second measure is dynamic range in decades, from the absorption peak to the
lowest value reached in the tail past the edge. Clean above 4.5 decades, Slight
to 3, Floor to 2, Severe below.

Three rules make the depth one the data actually resolve. The edge
is where absorption falls to 1e4 /cm, the E04 threshold, or to a tenth of the
peak if that is lower; the tenth alone would lie far above the gap for a strong
absorber (656 nm on a FA-Cs PbI3 film whose E04 falls at
797 nm), so data stopping before the gap would pass the 100 nm rule. A tail shorter
than 100 nm is still graded once it has fallen three decades below the edge,
which a tail measured by photothermal deflection does within 30 to 50 nm. And a
tail that ends in exact zeros is graded at its last nonzero value: measuring
it down to the 0.1 /cm floor would grade 94 of 100 Clean tails in
the survey workbook on zeros that resolve nothing, from a traced curve below one
pixel, a clipped fit or a model with nothing below its gap.

Two screens keep it honest, both physical and both calibrated against the
workbook. A material peaking under 1e4 /cm has no absorption edge to fall from
and is refused: soda-lime glass peaks at 0.8 /cm and an earlier version graded it
Severe. A material whose absorption climbs more than 2x from its minimum by the
red end of its data is refused too, because that is free-carrier absorption
rather than a floor; IZO rises by a factor of 18. A transport layer with a
genuine plateau is *not* refused, because parasitic absorption that is not really
there is exactly as misleading as sub-gap absorption that is not really there.
The third screen refuses a tail that falls to exactly zero
and then absorbs again. The depth such a tail reaches is where its numbers
were clipped rather than where its absorption stopped, so grading it measures
the clipping: `MAPbI₃ [1.61] (Ghimire 2017)` read Clean at 6.7 decades with a
third of its tail at exactly zero. A tail that reaches zero and stays there is
graded at its last nonzero value (see above).

`MaterialDatabase.sub_gap_quality` computes and caches it; `data_quality` returns
the worse of the two verdicts, which is what the stack table's `Data` column
shows so that a cell can never report a pass another check contradicts. The
Consistency tab goes further and prices the finding in photocurrent: with a
floored absorber it reports how much of the layer's J_SC,max comes from redward of
its own edge, which for Ball over 325-1000 nm is 7.65 of 28.98 mA/cm².

### Checking that a change moved no number

`python tools/fingerprint.py` prints, at full double precision, every number the
application computes: the optical constants of every bundled material on a fixed
grid, all three data-quality grades, a transfer-matrix solve with its energy
check and generation profile, the photocurrent of every layer, the oscillator
model, all five collection models, the linear window search, the Kramers-Kronig
transform and the band gaps. Arrays are reported as a hash of their exact bits
and scalars are printed in full.

Nothing in it is random, nothing is timed and the material list is sorted, so
two runs of the same code give byte-identical output:

    python tools/fingerprint.py > before.txt
    ... make the change ...
    python tools/fingerprint.py > after.txt
    diff before.txt after.txt

A validation script says whether a part still behaves as specified. This says
whether the answers are the same ones, which is a stricter question and the one
that matters when the object is to clean up or speed up rather than to change
what the program does. The 5.0 revision was carried out against it.

### Reflectance geometry, and why front surface only often wins

The extraction has to be told what the reflectance measurement collected,
because the two possibilities differ by several percent and no fit can tell them
apart from the numbers alone.

**front surface only** counts the light reflected by the film and by the
film/substrate interface, and not the light that crosses the substrate and comes
back off its rear face: the substrate is treated as though it went on forever.
**total** includes that rear reflection, added incoherently, which is roughly 4%
of whatever reached it.

An integrating sphere collects everything leaving the front of the sample, so
total is the physically complete description and is what most instruments are
set up to measure. Front surface only is nonetheless the better fit on many real
samples, and when it is, that is a fact about the measurement rather than about
the film: the rear reflection did not reach the detector. It does not when the
back face is frosted, taped, index-matched or resting on a dark mount, when the
sample is tilted enough for the rear beam to miss the port, and when the
instrument's own baseline already removed it.

The setting is checkable against the data, which is what the tab does on import:
a total reflectance of a film on glass cannot fall below the bare substrate's
own value, about 8%. A curve that dips under that came from a front-surface
measurement whatever the instrument called it, and the status line says so.

### Unresolved k: the third data-quality axis

Both checks above read a column as though every number in it were a measurement.
A third asks whether the numbers are there at all. A run of exact zeros in `k`
with real absorption on both sides of it is not a measurement of transparency:
absorption returns, so the material absorbs across the band too, and the zeros
are whatever the source could not resolve.

The check that started this was a plot of three indium tin oxides on a
logarithmic axis, two of which dropped to the bottom across the visible and
climbed back out in the infrared. Both come from a published figure whose `k`
axis is linear from 0 to 3 over 751 pixels, so one pixel is 0.004 and the axis
line itself is four pixels thick; any `k` under about 0.016 lies inside that
line and cannot be traced. For a 100 nm film at 600 nm that bound is 3.4% of the
incident light, which is the size of the error a zero there hides.

Neither older check sees it. The transform integrates `k` over the whole window,
so a band of zeros barely moves it, and the sub-gap floor reads the tail past
the absorption edge rather than the middle of the range: both ITO columns pass
on Kramers-Kronig, and the front one would read a Clean sub-gap
floor of 6.1 decades.

Such bands come from figures digitized with a linear `k` axis and from tabulated
dielectric functions whose sub-gap noise crosses zero and was clipped, which has
the same consequence for anyone running a stack. Six further columns carried the
same defect from traced artifacts, which were removed:
see `tools/cut_chen_glyph_tails.py` and `tools/cut_column_tail.py` for what was
cut and why. Run `python tools/survey_unresolved.py` for the current list.

Two things are deliberately not flagged. A zero tail at either end of a column
is the range ending rather than a hole. And a hole whose own neighbors sit
within a decade of the workbook's absorption floor is the 4.22 floor rule doing
its job: clear glass and an optical silicone have holes of that kind, 200 and
600 nm wide, and calling them unresolved would be calling the rule a fault.

**Filled bands.** `tools/fill_zero_bands.py` filled every such band in the
shipped library, eighteen columns, each by the method that fits how its zeros
arose, and each column's note says what was done:

- A figure trace whose `k` ran under the figure's resolution (a pixel, or an
  axis line) is bridged. Each flank is continued into the band at its own
  logarithmic slope, held under the resolution and over the 0.1 cm⁻¹ floor:
  the ITO of Liu 2021 and both of Manzoor 2018, PBQx-TF:ASe-5 of Xiao 2023, and
  the rounded MoOₓ table of Macco 2015.
- A trace that is pixel noise near its axis is replaced by a smooth fit to the
  whole trace: MoO₃ of Zhang 2024, whose triangle markers also notched it.
- A tabulated sub-gap region that is the fit's own noise is replaced by the edge
  continued at its Urbach slope down to the floor: the six Ghimire 2017 columns
  and the MAPbBr₃ crystal of Ishteev 2022.
- Holes of one to three points are interpolated in ln `k`.

Every stretch a tool wrote is listed in the workbook's **Modelled k** sheet,
together with two tails continued by hand earlier, and the sub-gap grade reads a
column only up to its first modeled stretch. A filled tail is used in a solve,
but it is never graded as if it were measured. The only
zeros left inside a column are the optical silicone's, which are the floor rule
described above.

`MaterialDatabase.unresolved_k` computes and caches it. The Sources window marks
the affected sub-gap verdict with an asterisk and explains it on hover, and the
stack table's `Data` column reads `Consistent + gap` when a flagged band overlaps
the range being computed, because that is where it costs something: the layer's
parasitic absorption over that band is a lower bound, not an estimate.

### Appearance

A light, a dark and a colorblind palette, chosen from the application toolbar
and remembered between sessions. The toolbar carries what applies to the whole
session: the project, the materials workbook, the sources and the theme. The
incident spectrum used to sit there too and does not any more, because it
applies to a calculation rather than to a session; it is on the Single Stack
tab, in the Solar cell operation box, directly above the currents it decides. Switching repaints the interface and recolours
the figures already on screen, since matplotlib rcParams only affect figures
created afterwards.
**There are two text sizes**, Normal and Large, beside the theme. Normal is the
size every width in this window was measured against; Large is 13 point, for a
projector or a large screen. It is not a zoom: the table columns, the settings
boxes and the info dots are measured again from the new font, and the figures
take their axis labels from it too, so nothing is clipped and nothing is left
behind at the old size. Switching theme or language does not put it back.
**Three interface languages**, English, Spanish and Mandarin Chinese, from the
same toolbar. The menus, labels, tooltips and the figures in this manual all
follow the choice, and so does this manual: it is translated in full. A document
that is not, the changelog among them, falls back to English and says so under
the search box. Material names are never translated, because they are database
keys the code reads back rather than labels.

Each entry carries an icon: a sun, a crescent moon, and a disc split by fill for
the colorblind theme, which is the same statement that theme makes about
curves. They are painted with `QPainter` rather than typed as characters. A
character for a sun lands in whichever emoji font the machine happens to have,
at whichever size that font thinks is right, in color, beside text that is not.
Painted, they match the weight of the label and take the palette's own
foreground color, so the icon is dark on a light theme and light on a dark one,
and they are redrawn whenever the theme changes.

The colorblind theme is worth describing precisely, because the obvious
description would be wrong. The plotted colors are already IBM's five
colorblind safe hues in *every* theme, and the consistency verdicts are already
blue, amber and magenta rather than green and red. What that leaves missing is
that two curves are separated by hue alone. This theme adds a second channel:
every curve carries a dash pattern and a marker as well as a color, fixed per
quantity so reflectance is solid, transmittance long-dashed, absorptance dash-dot
and a residual dotted on every tab, and cycling over five distinct patterns for
the series that have no fixed meaning. It survives a black-and-white printout,
which no choice of palette does. The color order also changes from hue order to
luminance order, since the published order puts purple next to magenta and those
two differ by 0.002 in relative luminance; the best a five-color set can do is a
smallest neighboring gap of 0.11, which is an improvement rather than a fix, and
the reason the dashes carry the real weight.

`series_style(i)` and `role_line(role)` return the keyword arguments for a plot
call, so a call site is written once and behaves correctly in all three themes.
Each tags its line with a `gid`, which is what lets `restyle_figures` reach into
a figure already drawn and change its patterns. Only tagged lines are touched:
an axes also holds threshold rules, fit overlays and measured-point series whose
dashes mean something specific, and rewriting those would turn a deliberately
dotted threshold into a curve.

All three palettes live in `src/gui/theme.py` as dictionaries with identical keys,
so adding a fourth is a matter of adding a dictionary. Every widget sub-control is
styled explicitly, not just the widgets: once a stylesheet touches a QComboBox or
QSpinBox, Qt stops drawing its arrows and indicators natively and falls back to
bare black primitives, which is what leaves stray dark marks in an otherwise light
interface.

Figure styling is applied at import of `plot_canvas` rather than from `main()`, so
a canvas built by a script or a test matches one built by the application, and
data markers take their color from the palette rather than hardcoding black.

The Qt palette is set from the same dictionary as the stylesheet. That looks
redundant, since the stylesheet paints everything the user sees, and it is not:
anything that asks Qt what color the interface is gets the palette. On a desktop
in dark mode Qt hands out a dark palette while this application paints itself
light, and matplotlib's navigation toolbar asks exactly that question to decide
whether to invert its icons. The result was a toolbar drawn white on white, empty
apart from its two disabled arrows.

**Narrow screens.** No tab needs sideways scrolling down to a 1024 px wide window (1280 px is a 1920 px screen at 150% scaling). Rows of buttons and fields wrap onto a second line, two-column blocks stack, and on the Optical stack tab the plots move under the stack table when there is less than 380 px for them beside it. A splitter handle you drag keeps its place. The Sources window keeps the materials ticked under an earlier search, "Materials in stack" starts unticked, and its n,k plot reads out λ and n or k of every curve under the pointer.

**Searching.** The Sources window has two search boxes side by side: Find material and Find author. Find material lists the material itself first, then names that begin with what is typed, and looks inside names only when none begins with it, as the stack dropdowns always did: ITO lists the ITO datasets and no longer MAPbI3 on glass/ITO or the films [on ITO]. Find author reads only the author and year in the name, for example Palm or Holman 2013; a word of it must begin with what is typed (Li finds Li, Liu and Lin), and accents need not be typed. Both boxes apply together. The filter of Try other materials uses the same rule. The window no longer opens with a count of verified materials.

The toolbar names the database in use. It shows only the material count ("685 materials", with "(external file)" for a workbook dropped beside the program); the file name, its date and its path are in the tooltip. In the Sources window, Copy references and Copy as BibTeX take the ticked materials only.

### Reading the interface

**Explanations are behind a circled i.** Each one is a sentence worth reading
once and clutter thereafter, and as standing paragraphs they pushed the controls
and results off the screen. Hovering shows the text; clicking also shows it, for
a touchpad where hovering long enough is awkward.

**The page is gray and the boxes on it are white**, so a group of
controls reads as one card with its title above it. The selected tab carries a
bar in the accent color under its name, and the pages inside a tab (Stack
definition and Fit R / T, the Help pages) are chosen with rounded buttons. The
toolbar actions carry icons; New, Open session, Open recent and Save session show
the icon alone, and the tooltip gives the name and the shortcut. The database
label in the toolbar shortens itself with an ellipsis when the window is narrow;
its tooltip has the whole text.

**The button that does the work is orange**, the one color nothing else uses.
Not the conventional green: green and red are the pair that disappears under the
common forms of color blindness, which is what the whole palette is chosen to
avoid. Blue is already the interactive accent and the OK verdict, gold is the
warning, magenta is the failure, so orange is what remains and it reads as an
action rather than as a state. All five are orange, on every tab: Compute R/T/A,
Run analysis, Calculate fC(x), Extract n and k and Run all checks.

**The material list is ordered, and typing searches the material.** Inside each
shelf the materials are alphabetical by the material itself, so the eleven ITO
datasets sit together instead of being scattered by whose surname follows ITO,
and within one material the best data comes first, graded by the worse of the two
data-quality checks, with an ungraded column last. Typing into an open dropdown
matches the material name with its source and any bracketed qualifier stripped
and its subscripts flattened, so "Ag" reaches silver and "MAPbI3" reaches
"MAPbI₃". The author is searched only when the material gives nothing, which is
what keeps "Song" reaching the nine Song 2021 perovskites while stopping "Ag"
landing on ZnO (Aguilar 2019). The Sources dialog has the same search as a box
of its own, and typing anywhere in that table goes to it rather than to whichever
column the cursor was in.

**Layered perovskites have a shelf of their own.** The two-dimensional
and quasi-2D lead-halide perovskites sit on Quasi-2D perovskites, and their names
carry the layer number, the count of PbI₆ octahedra in each inorganic slab, as
"[n=2]". The shelf heading says so, because everywhere else in this application n
is the refractive index. Song 2021 states the n of each of its films. Jung 2021
does not, so its names carry the nominal n of the formula, and each note checks
it against the film's own excitonic peak.

**An empty panel says what it is waiting for.** A figure that has not been given
anything to draw carries one line of gray text rather than a frame ruled from 0.0
to 1.0, and so does a results table before its button has been pressed. Axes
labeled with matplotlib's defaults are not a statement about this application,
and a reader should not have to work out whether a panel is empty because there
is no data or because the data is all zero.

**The wheel always scrolls the page.** Combo boxes, spin boxes and plot canvases
all consume a wheel event by default, which on a tall form means the page stops
dead at the first control and quietly edits it. They now hand the event to the
page instead, with no exception for a control that already has focus: that
exception was what let a fit bound the user had clicked earlier swallow the
scroll. Values are typed, dragged on the arrows, or stepped with the keys.

Tables were the third case and the one that took longest to find, because the
scroll range was correct all along and only the delivery was not. A
`QTableWidget` is itself a scroll area: it accepts a wheel event whether or not
it has anywhere to scroll and does not pass an unused one on, so every tall tab
stopped where its table sat and the plots below stayed unreachable. These are
not swallowed like the controls above, since a table with more rows than it can
show should still scroll. It keeps the wheel while it has somewhere to go in the
direction asked for, and hands it to the page once it does not.

**Plots zoom from their toolbar.** The magnifier draws a
rectangle to enlarge, the crossed arrows pan, the house returns to the full view,
and the disk saves the figure at publication resolution. Wheel zoom would trap
the scroll exactly where a user is trying to get past a figure.

**A Python error shows itself instead of killing the application.** PyQt does not
let an exception leave a slot: it calls `qFatal`, and the process disappears with
no window, no message and no log line, so an ordinary programming mistake
presents as "the program suddenly closed". Two shipped builds could not open the
bandgap dialog for exactly that reason. An exception hook now suppresses the
abort, names the error in a dialog, writes the traceback to `error_log.txt`
beside the executable, and leaves the window running. If you ever see that
dialog, the file is what to send.

**The result table is squeezed to the window width.** Eighteen columns at
their natural width run well past any window, and a table scrolled sideways
cannot be read across, which is what these columns are for: fC(0) against one
abscissa beside fC(0) against the other. Headers carry a short form with the full
name and unit in a tooltip, and a fitting pass takes the surplus off the widest
columns. The exported CSV keeps the full names, since those are what a saved file
is headed with.

**The manual is set in a serif, justified, in a measured column.** The interface
is set in a sans because an interface is read in glances; this tab is the one
place in the application where somebody reads continuously, and a serif is easier
for that, which is why nearly every book is set in one. The column is held to
about three and a half lowercase alphabets, roughly ninety characters, because
the eye loses its place returning from the end of a line much longer than that:
on a maximized window the text was running to a hundred and eighty characters a
line. Headings stay ranged left, and so does anything preformatted or inside a
table, where justification would only open rivers.

**Numbers are written to three decimals**, in whichever notation carries them.
Taken literally the rule destroys half the quantities here: fc'(0) is around
-7e-5 and a fixed three-decimal format renders that as "-0.000", which is not a
rounded value but a wrong one. So plain decimal where the magnitude allows it,
scientific where it does not, and integers left as integers, because "600.000 nm"
claims a precision the thickness does not have.

### Changelog

The Changelog tab renders `CHANGELOG.md`, which lists every version with its date
and marks the entries that changed numbers earlier versions had already reported.
Read those before comparing old results against new ones. Like the documentation,
an external copy next to the executable takes precedence over the bundled one.

That precedence is what lets a correction ship without a rebuild, and it is also
a way to read a stale document without noticing. Two things prevent it. The build
rewrites both external copies after linking, so they are never older than the
executable. And `--selftest` reports which copy of each document is resolved and
fails if an external one differs from the bundled copy while being older than the
build, since that can only be a leftover. A newer external copy is still
honored, because that is the point of the feature.

If the Help or Changelog tab ever looks out of date, delete `DOCUMENTATION.md`
and `CHANGELOG.md` from beside the executable: the bundled copies then take over
and are guaranteed to match the build.

### Bandgap alignment

Two different gaps appear here:

```
Eg,PV     photon energy at the peak of dEQE/dE          a property of the device
Eg,Tauc   x-intercept of the linear part of (αE)^p      a property of the n,k file
          versus E, with p = 2 direct, p = 1/2 indirect
```

When they disagree, the TMM is computing the absorption edge for a material with
the wrong gap, and Tf, the generation profile, and everything downstream inherit
that error. The tab reports both and the mismatch in meV.

"Update n,k of the absorber to match the bandgap" solves for the rigid
wavelength shift Δλ that moves Eg,Tauc onto Eg,PV, registers the shifted pair as
a new material, points the active layer at it, and recomputes. The shift is
solved numerically rather than taken from hc/Eg differences, because shifting λ
also rescales α = 4πk/λ and reweights the (αE)^p axis, so an analytic estimate
from hc/Eg alone lands a fraction of a nanometer off.

The shift compares like with like. Eg,PV of the measurement is set
against the same quantity computed from the modeled absorptance of the absorber,
the peak of its derivative with photon energy, and the Tauc target is moved by the
difference. Setting Eg,Tauc of the file against Eg,PV of the device directly mixes
two definitions of the gap: on the bundled example they differ by 9 nm, although
the example's constants describe its own device.

One press is enough. The shift is solved on the modeled edge itself: the optics are
run again with the shifted n,k on the thicknesses of the last analysis until Eg,PV of the modeled
absorptance sits on the target. Before, the distance between the two Eg,PV was carried onto the Tauc
gap as if a rigid shift moved the modeled edge nanometer for nanometer; in a 480 nm film it moves
it less (7.7 nm of shift moved the edge 2.7 nm on the worked example), so each press left a residual.
The reflectance fit also trades the absorber thickness against its n: a 1 nm shift moves the fitted
thickness by about 2 nm, which moves the edge again. With "Refit the thicknesses and repeat until the
edges agree" (on by default) the tab refits and aligns again, up to 5 rounds, until the two Eg,PV
agree within 0.5 meV, and the status line says how many rounds it took. On the worked example with
the absorber's n,k off by 5 or 8 nm, two rounds close a 10 to 17 meV mismatch to under 0.5 meV. If
the status line says NOT aligned, look at the thickness fit first: n,k far off (20 nm) can put it on
another fringe order.

Two things to keep in mind:

- **Eg,Tauc is the x-intercept of the fitted line**, −b/m, never the point where
  the data itself leaves the axis.
- **The Tauc window is found by a search.** Every window of at least 5 points
  that *begins* within 0.05 eV of the absorption onset is fitted, and among those
  whose R² falls within 0.001 of the best, the longest wins. The onset is where α
  reaches 1e4 cm⁻¹, the E04 threshold, which is an absolute level rather than a
  fraction of the dataset's own peak because a dataset with a sub-gap floor never
  gets low enough for a fraction to mean anything.

  Each of those three choices is load-bearing. R² rather than the residual
  scatter, because (αE)² crosses four or five decades over an edge and a
  scatter criterion is not scale free, so it prefers a flat piece of sub-gap tail;
  a scatter criterion will happily fit a flat piece of sub-gap tail at a perfect
  R² and return a gap half the real one. The longest window inside a tolerance
  rather than the best R² outright, because on a curve sampled every 0.002 eV any
  five consecutive points score 1.0000 and the answer would be decided by which
  five sit at the onset. And a window that must start near the onset, because a
  real absorber's Tauc curve is straighter well above its gap than at its own band
  edge, so a search free to start higher walks off into the UV.

- **No edge, no gap.** A material with no absorption edge inside its data gets
  no Tauc gap, only the reason: α is still at or above the onset at the longest
  measured wavelength, or never reaches it. The fit reads only the wavelengths
  the dataset was measured at, never the edge values held beyond them. To fit
  such data on purpose, move the onset in the dialog: lower it for a weak
  absorber, or raise it past a sub-gap floor.
- **A suspect fit says so.** The result carries a warning when nothing with
  k > 0 lies below the onset, when the line is poor, when Eg sits more than
  0.30 eV below the window it was extrapolated from, or when it disagrees with
  the E04 gap of the same data by more than 0.15 eV. The dialog and the IQE
  tab's gap readout both show it.
- **Shifting is an assumption**, namely that the absorber is the same material
  with a displaced gap. Reasonable for a composition tweak, wrong for a
  genuinely different absorber. Nothing is applied without confirmation, and the
  thicknesses on record were fitted against the old constants, so refit after
  applying.

![A Tauc plot of a bundled absorber. The highlighted span is the window the search chose, and the dashed line is the fit whose x-intercept is the gap.](figure:tauc)

---

### Parasitic absorption on the plots

The control above the figures, **Shade red where A_par/A_act >**, shades red the
wavelengths where A_par/A_act exceeds a limit. A_par is the modeled absorptance of
every layer outside the absorber and A_act that of the absorber. The default is
10%.

The band is drawn on the two strong-absorption panels, against α⁻¹ and ⟨x⟩. In
the weak-absorption and Urbach range the absorber takes little light, so the
ratio is above any useful limit there, and the weak fit models A_par itself.

The same limit bounds the strong-absorption window: points inside the band are
left out of the automatic fit against α⁻¹ and ⟨x⟩ (see "The strong-absorption
window" above). There the IQE is a measured EQE divided by an absorptance the
optical model had to apportion, so it carries the error of the model. The band
is redrawn at once when the limit changes; the fit follows at the next Run
analysis. The limit is saved with the project.

---

## 4. Collection Model fC(x)

The analytical collection-efficiency expressions, as a calculator and as a fit.

![Collection efficiency against depth for four diffusion lengths, from the diffusion model. A short L bends the curve away from unity near the back contact.](figure:fc)
Works with no measurement loaded, which makes it usable for exploring the models
before any data exists. Calculate then also draws the IQE the model implies,
through the current stack's own generation profile, since that needs only the
optics. The status line says the profile came from the stack, and Copy adds
that IQE against wavelength.

"Fit against" offers a third level, **Front stack**, IQE = EQE / [(1 - R - T) Tf], the IQE tab's
default: Tf removes the front layers' losses for one pass and leaves those behind the absorber in. The
parameter table is as tall as its rows, so the four-interface ambipolar model needs no scroll bar. The
brackets (min and max) of the lengths and diffusion coefficients follow the absorber in the stack: perovskite,
crystalline Si, thin-film Si, chalcogenide, III-V or organic, set again when the class changes and left alone
otherwise; they are starting brackets, not literature values, and a fit that stops on one should be widened.
Under the plots, "fC(x) axis" sets the y range of the fC(x) panel: 0 to 1, the curve alone (so a shallow U
shape fills the panel) or by hand.

A saved project keeps the "Fit against" level; a project saved before the level was stored opens at the level already selected.

### Definition

fC(x) is the probability that an electron-hole pair generated at depth x
contributes to the terminal current. Contacts are not assumed perfectly
extracting: a finite extraction velocity S_ext enters as the boundary condition
J = q·S_ext·Δn at the contact, and S_ext → ∞ recovers the classical
perfectly-collecting result.

### The equations

Numbered as in the paper, so the numbers the model selector shows can be looked
up here. Everything below is what the code evaluates.

**Symbols.** x is depth into the absorber, 0 at the illuminated face and d at
the back. L is the minority-carrier diffusion length and D its diffusion
coefficient; L_a and D_a are the ambipolar pair. S_ext is an extraction velocity
at a collecting contact and S a recombination velocity at the opposite one; the
general case distinguishes all four as S_{ext,f}, S_{ext,b}, S_f and S_b. ℰ is the
field across the absorber, V_t = kT/q, and ℓ_f = 2·V_t/ℰ.

Each f_C(x) below is written as a quotient of a numerator N and a denominator D,
so that no expression has to be read across two lines.

**eq 15. Minority carrier, diffusion only.** One extracting contact at x = 0,
one recombining contact at x = d.

```fixed
N = cosh((d−x)/L) + (L·S/D)·sinh((d−x)/L)
D = (1 + S/S_ext)·cosh(d/L) + (D/(S_ext·L) + L·S/D)·sinh(d/L)

f_C(x) = N / D
```

S_ext → ∞ recovers the textbook perfectly-collecting result.

**eq 17, with eq 18. Minority carrier, uniform field.** The field points so that
it drives collected carriers toward x = 0.

```fixed
g = 1/ℓ_f + S/D

N = cosh((d−x)/L*) + L*·g·sinh((d−x)/L*)
D = cosh(d/L*) + (L*/(S_ext+S))·(g·S_ext − S/ℓ_f + D/L²)·sinh(d/L*)

f_C(x) = [S_ext/(S_ext+S)] · exp(x/ℓ_f) · N / D
```

**eq 18. The field-shortened length.**

```fixed
L* = L / sqrt(1 + (L/ℓ_f)²)        ℓ_f = 2V_t/ℰ
```

L* reduces to L as ℰ → 0, which is why eq 17 falls back to eq 15 there.

**eq 19. Strong-field limit at the contact**, valid for d/ℓ_f ≫ 1.

```fixed
f_C(0) ≈ 1 − D·V_t/(L²·S_ext·ℰ)
```

This inverts directly for S_ext from a measured f_C(0), with no fitting, which
is the route to use with a bias series since ℰ changes with bias.

**eq 20. Ambipolar, no interface recombination.** Both interfaces clean,
S_{ext,f} = S_{ext,b}.

```fixed
u = d/L_a        w = D_a/(L_a·S_{ext,eff})

N = cosh((d−x)/L_a) + cosh(x/L_a)
D = 1 + cosh(u) + (2w + u/2)·sinh(u)

f_C(x) = N / D
```

Symmetric in x → d − x, as it must be. It depends on only the two dimensionless
groups u and w, so it is a two-parameter model whatever the absolute values of
d, L_a, D_a and S_ext are.

**eq 21. The effective extraction velocity**, when the two contacts differ.

```fixed
S_{ext,eff} = 2·S_{ext,f}·S_{ext,b} / (S_{ext,f} + S_{ext,b})
```

**eq 25. Ambipolar, back recombination only.** S_f = 0 and
S_{ext,f} = S_{ext,b} = S_ext.

```fixed
N = cosh((d−x)/L_a) + 2(L_a·S_b/D_a)·sinh((d−x)/L_a) + cosh(x/L_a)
D = 1 + (d·S_b/D_a + 1 + 2S_b/S_ext)·cosh(u)
      + (2D_a/(L_a·S_ext) + L_a·S_b/D_a + u/2)·sinh(u)

f_C(x) = N / D
```

**eq 23, with eq 24. The general ambipolar result.** Four independent interface
velocities, no symmetry assumed.

```fixed
N = D_a·σ₁·cosh((d−x)/L_a) + 2L_a·σ₃·sinh((d−x)/L_a)
      + D_a·σ₂·cosh(x/L_a) + 2L_a·σ₄·sinh(x/L_a)

D = D_a·σ₁₀ + (d·σ₇ + D_a·σ₉)·cosh(u)
      + (2d·L_a·σ₅/D_a + D_a²·σ₆/L_a + L_a·σ₇ + d·D_a·σ₈/(2L_a))·sinh(u)

f_C(x) = N / D
```

**eq 24. The ten interface combinations.**

| | |
|---|---|
| σ₁ = (S_{ext,b} + S_b)(S_{ext,f} − S_f) | σ₆ = S_{ext,b} + S_{ext,f} + S_b + S_f |
| σ₂ = (S_{ext,b} − S_b)(S_{ext,f} + S_f) | σ₇ = S_{ext,b}·S_b(S_{ext,f} + S_f) + S_{ext,f}·S_f(S_{ext,b} + S_b) |
| σ₃ = S_{ext,b}·S_b(S_{ext,f} − S_f) | σ₈ = (S_{ext,b} + S_b)(S_{ext,f} + S_f) |
| σ₄ = S_{ext,f}·S_f(S_{ext,b} − S_b) | σ₉ = σ₈ + 2S_{ext,b}·S_b + 2S_{ext,f}·S_f |
| σ₅ = S_{ext,b}·S_{ext,f}·S_b·S_f | σ₁₀ = (S_{ext,b} − S_b)(S_{ext,f} − S_f) |

**How they nest.** eq 23 reduces exactly to eq 20 when S_f = S_b = 0 and
S_{ext,f} = S_{ext,b}.

**eq 25 is not an exact special case of eq 23**, and the difference is worth
knowing before choosing between them. Reducing eq 23 under the same assumptions
gives a numerator carrying the coefficients (1 + S_b/S_ext), 2·L_a·S_b/D_a and
(1 − S_b/S_ext), where eq 25 as published carries 1, 2·L_a·S_b/D_a and 1. The two
agree to first order in S_b/S_ext and drift apart as that ratio grows. Prefer the
general form unless S_b is known to be far below S_ext.

### Models

**Canonical forms.** The tab opens on fC(x) written through the values the
IQE tab measures at the front, with no interface velocity:

| Transport | From fC(0) and fC'(0) | From fC(0) and ⟨fC⟩ |
|---|---|---|
| Ambipolar diffusion (La) | fC(0) cosh(x/La) + fC'(0) La sinh(x/La) | fC(0) K0(x) + ⟨fC⟩ K1(x) |
| Minority-carrier diffusion (L) | the same with L | the same with L |
| Minority-carrier drift-diffusion (L, E) | [(d fC'(0) + b fC(0)) exp(a x/d) + (a fC(0) - d fC'(0)) exp(-b x/d)] / (a + b) | fC(0) K0(x) + ⟨fC⟩ K1(x) |

with a·b = d²/L², a - b = E·d/Vt, Φ(z) = (exp(z) - 1)/z,
K0 = [Φ(a) exp(-b x/d) - Φ(-b) exp(a x/d)] / [Φ(a) - Φ(-b)] and
K1 = [exp(a x/d) - exp(-b x/d)] / [Φ(a) - Φ(-b)]; without a field a = b = d/L.
No form uses fC(d) or fC'(d). The values come from the IQE tab on their own and
the diffusion length is ticked to fit. Each value has a Min and Max of ±3σ of its
error on the IQE tab: it is held unless its Fit box is ticked, and ticked it moves
only inside that bracket. A value whose error is not under a third of itself gets
no bracket, and the status line says so. For the field-free forms fC(0), fC'(0)
and ⟨fC⟩ give the length with no fit, and the status line reports it. With a
field they fix one combination of L and E: hold one. The drift-diffusion form
with fC'(0) is not usable above E·d/Vt of about 12 (it multiplies any error in
the slope by exp(E·d/Vt)); use the form with ⟨fC⟩ there. The models in the table
below are shown by ticking **Advanced**.

| Model | Equation | Assumes |
|---|---|---|
| Minority carrier, diffusion only | 15 | field-free, one extracting and one recombining contact |
| Minority carrier, uniform field | 17 + 18 | adds a uniform drift field |
| Ambipolar, no interface recombination | 20 | intrinsic absorber, both interfaces clean |
| Ambipolar, back recombination | 25 | Sf = 0, equal extraction velocities |
| Ambipolar, general | 23 + 24 | four independent interface velocities |

The minority-carrier drift model and the ambipolar diffusion models describe
**mutually exclusive** situations: an unscreened field versus a field screened by
mobile ions. Applying both to the same short-circuit spectrum is inconsistent.
The software does not choose; that is a physical judgement about the device.

The field-dependent case uses the shortened length L* of eq 18 above, and in
the strong-field limit reduces to eq 19, which inverts directly for S_ext from a
measured fc(0) with no fitting. That is the route to use with a bias series,
since ℰ changes with bias.

### Coupling to the measurement, at the IQE level

```
IQE(λ) = ∫ fC(x) · G(x, λ) dx        over the absorber, G normalized to 1
EQE(λ) = A_active(λ) · IQE(λ)
```

using the TMM generation profile. Written as ⟨fC⟩_G the integral is independent
of the integration step and returns exactly 1 when fC ≡ 1, so the second line
reproduces the tool's own absorptance. The Beer-Lambert approximation is gone,
since the real interference profile is used.

**The fit works at the IQE level.** The model returns
`⟨fC⟩_G` and the measurement enters as `EQE / (1 − R − T − A_par)`, where
`1 − R − T − A_par` is the absorber's own absorptance, which the transfer-matrix
solve already knows.

The reason is that fC(x) is a transport quantity: it says what fraction of the
carriers generated at depth x reach a contact, and nothing about how many were
generated. Asking a model of fC to reproduce an EQE asks it to account for the
optics as well, when the optics are already known and can simply be divided out
of the measurement instead.

The two are not a rescaling of each other. Residuals at the IQE level carry a
1/A_active weight, so the band edge, where the absorptance is small and the
optical model is least certain, counts for far more than it did. That is the
correct weighting for a question about transport, and it is why points whose
modeled absorptance falls below `MIN_A_ACTIVE_FOR_IQE` are dropped. The
cost landscape and the export follow the fit onto the same level.

`MIN_A_ACTIVE_FOR_IQE` is 0.05, and the number comes from what happens past the
absorption edge. The absorber's modeled absorptance collapses over a few tens of
nanometers there, while the measured EQE has a tail that does not fall as fast,
because the tabulated k stops falling below the gap and the model therefore stops
absorbing before the device does. Dividing one by the other produces IQE values
in the tens or hundreds, which describe the gap between the model and the
measurement rather than anything about collection. The number of points dropped
and the band they occupied are reported with the fit, and the fit wavelength
range on the tab is the deliberate control if a different cut is wanted.

### Starting values

Every extraction velocity starts at 1e6 cm/s, the thermal-velocity scale. The
starting curve is therefore flat at 1, and any departure from it in the fitted
result is something the measurement put there rather than something the starting
point carried in. The recombination velocities S, Sf and Sb keep their own defaults, since
assuming those large would assume a bad device.

### Fitting, and why two parameters

At most two parameters float at once, enforced in the interface. This is not
arbitrary. In dimensionless form the symmetric ambipolar model depends on exactly
two groups,

```
u = d/La                 thickness in diffusion lengths
w = Da/(La·S_ext)        extraction versus transport
```

The back-recombination case adds s = La·Sb/Da, three groups. The general case has
five (u plus four velocities scaled by Da/La), so a single short-circuit spectrum
cannot determine all of them: fix what you know and float at most two. Separating
four interface velocities needs more data, for example front versus rear
illumination or a bias series.

### Diagnostics

Before any transport conclusion, the fit reports the largest fC the optics
permit, EQE/A_active. **If that exceeds 1, the fit gives a warning and suggests
revising the stack definition.** The fit also flags parameters resting on a bound (a limit,
not a value) and parameters whose uncertainty exceeds their value.

### Validity domain

Every closed form here assumes each contact extracts faster than it recombines,
S_ext ≥ S at the same interface. Outside that, the σ coefficients change sign and
fC can leave [0,1]. That condition is the one to check when a model returns a
collection efficiency it should not be able to return. The tab warns when a
parameter set crosses it.

### Constraining the fit to fC(0) and fC′(0)

The strong-absorption analysis on the IQE tab measures exactly two properties of
fC(x), from

```
IQE ≈ fC(0) + fC′(0)·⟨x⟩
```

Those are the value and the slope of the same fC(x) this tab models, so requiring
the model to reproduce them forces the transport model, the TMM generation
profile and the linear-limit analysis to agree with one another. The tick box
does that.

**The slope is taken against ⟨x⟩.** The expansion above is exact to
first order in ⟨x⟩, the first moment of the generation profile. α⁻¹ is the
semi-infinite Beer-Lambert special case in which ⟨x⟩ happens to equal 1/α
(strong absorption).

**Weighted is the default.** The two numbers are appended as extra data points,
each divided by its own measured sigma, so the constraint weighs exactly what its
error bar says it should. This matters because fC′(0) is often not resolved at
all, and a hard constraint would then impose a number consistent with zero as
though it were known. Hard mode is available for when the pair is well resolved
and the point is to cut the parameter count.

**Ambipolar models: La alone.** In the ambipolar case fC(x) = fC(0)·cosh(x/La)
+ fC′(0)·La·sinh(x/La), whatever the interfaces do: the velocities of eq 20, 23 and
25 only decide what fC(0) and fC′(0) are. With the box ticked on an ambipolar
model the two measured numbers are therefore taken as exact, La is the only free
parameter, and every Fit box is grayed out, with La's own box shown ticked. Only
La's bracket and the fit wavelength range stay editable; the other parameters are
not used, and your own Fit ticks come back when the box is unticked. The
weighted/hard choice does not apply. The other models keep the weighted or hard
constraint described here. This is the general solution, so for the symmetric
(eq 20) and back-recombination (eq 25) models it leaves out the extra condition
each makes at the interfaces; the table below says how many parameters those
conditions would remove.

**How many parameters it removes.** Fewer than the parameter list suggests,
because the models have fewer independent degrees of freedom than they have
parameters:

| model | dimensionless groups | free after the constraints |
|---|---|---|
| eq 20 ambipolar symmetric | 2 | **0** |
| eq 15 diffusion | 3 | 1 |
| eq 25 ambipolar back | 3 | 1 |
| eq 17 drift–diffusion | 4 | 2 |
| eq 23 general | 3 well-determined | 1 |

eq 20 collapses completely. Its ratio

```
fC′(0)/fC(0) = −tanh(u/2)/La,     u = d/La
```

contains only La and is strictly monotonic, so La is unique; fC(0) then fixes the
denominator, and the denominator is the only other thing fC(x) depends on. With d
known from the reflectance fit, the two measurements determine fC(x) outright. It
is no longer a fit but a prediction the EQE spectrum either reproduces or does
not.

**D and Da can never be free.** fC(x) is invariant under a common rescaling of the
diffusion coefficient and every velocity, exactly, in all five models, because
each enters only through dimensionless ratios of the form D/(L·S). The diffusion
coefficient is therefore *exactly* degenerate with the extraction and
recombination velocities, not merely correlated with them, and fitting it
alongside them returns whatever the optimizer's starting point happened to
favor. Fix it and fit the velocities, or the reverse, but never both.

**When the model cannot reach the measurement.** Both fC(0) and fC′(0) carry the
same denominator, so changing the extraction velocity slides the pair along a
straight ray through the origin whose slope depends only on La. Perfect contacts
put the pair at the far end of that ray; going past it needs a negative extraction
velocity, a contact that injects rather than collects. The boundary of the
reachable set is therefore the bulk-recombination limit, and a measured pair
outside it says the collection falls off steeply near the surface while almost
nothing is lost overall, which the model forbids. The tab reports the model as
excluded and does not fit, because a constrained fit to an unreachable target
measures nothing.

**That verdict is in sigma.** fC(0) and fC′(0) are measurements with
error bars and the boundary is curved, so a pair whose central values fall
outside can still be reachable by moving both a little over one sigma. The tab
minimizes the sigma-normalized mismatch over every parameter and excludes a model
only past three sigma. A device sitting outside a boundary at its central values
but consistent at one or two sigma is a tension worth noting, not a refutation.

**One caveat that belongs with the numbers.** fC′(0) is the quantity that absorbs
optical-constant calibration error. Scaling the absorber k rescales the ⟨x⟩ axis,
leaving the intercept alone and multiplying the slope by the same factor, so a
systematic error in the absorber k propagates almost entirely into fC′(0) and
from there into whatever the constraint determines. Check the absorber's
Kramers-Kronig residual on the Consistency tab before reading a constrained La as
physics.

---

## 5. Optical constants (n, k)

This is a window opened from the **n,k tools** menu in the
toolbar, to the right of Sources, rather than a tab: it is used once per new
material, not once per analysis. The menu has two entries. **From measured R and
T** fits both constants to a measurement of the actual film. **Kramers-Kronig**
transforms one constant you already have into the other. The first produces
database entries; the second checks them.

![n and k of one bundled absorber. k is drawn logarithmically, which is the only scale on which a dataset that floors at 1e-3 looks different from one that falls cleanly through 1e-6.](figure:nk)

**Past a column's data.** A material with a gap is continued past the last wavelength its source reports with k = 1e-8, the floor the sub-gap grade counts to, and n held at its last value. Holding the last k flat instead would make a C₆₀ column ending at 999 nm with k = 0.011 absorb like that across the infrared. Metals, transparent conductors and other free-carrier absorbers (their shelf in Sources, or k above 0.05 and not falling at the red end, as in PEDOT:PSS) are not continued: their free carriers absorb more further out, so the calculation range is cut to their data and the status line says which layer cut it.

**Import raw data.** The n,k tools menu has "Import raw data": tabulated n and k from one file (wavelength, n, k) or from two (wavelength and n, then wavelength and k, combined over their common range). Each is read through the same column picker as R and T, which asks for the abscissa unit (nm, µm, Å, eV or cm⁻¹) and previews the converted numbers. The result is drawn as the Sources window draws n,k, with "Add to current database" above the plot.

### 5.1 From measured R and T

Every layer in the stack needs an n and a k, and those normally come from a
published table measured on somebody else's film. The mismatch is invisible until
something downstream becomes impossible. This tab closes the loop: measure the
bare layer on its substrate in an integrating sphere, fit its own constants, and
put them into the materials database so the stack uses them.

**What is fitted.** Not a table of n and k, but a dielectric function built from
oscillators:

```
ε(E) = ε∞ + Σ Tauc-Lorentz terms + Drude
```

The Drude term carries the free carriers, which in a conducting oxide is what
makes k rise and n fall toward the infrared. Each Tauc-Lorentz term carries an
interband absorption edge; its defining property is that ε₂ is identically zero
below the gap, which an ordinary Lorentz oscillator cannot do. ε∞ stands in for
the oscillators above the measured window.

**Why a model and not a pointwise inversion.** Two measurements and two unknowns
per wavelength look like a solved problem, and it is what a quick script does. It
has three failure modes:

- *It is not single valued.* The map (n, k) → (R, T) folds over near the
  interference extrema, so two different pairs reproduce the same measurement.
  A pointwise solver picks whichever root its starting guess is nearest, and the
  answer jumps between branches from one wavelength to the next. In this project
  that produced an ITO whose n appeared to rise to 3.5 in the infrared, entirely
  an artifact of carrying each guess forward to the next wavelength.
- *It has no causality constraint.* Nothing ties n at one wavelength to k at
  another, so noise lands directly in the answer and the result can violate
  Kramers-Kronig while fitting the data perfectly.
- *It cannot be extrapolated.* A table that stops where the measurement stopped
  is exactly what produces flat-held tails like the one described under **Known
  data issues** below.

The oscillator model has none of these: every term is causal by construction, so
ε₁ and ε₂ are a Kramers-Kronig pair analytically rather than numerically; a
handful of parameters describes hundreds of wavelengths, so noise is averaged
rather than propagated; and it extrapolates on physics rather than on the last
tabulated row.

**The three settings that cannot be guessed.** How the instrument was operated
changes the forward model, and getting one of them backwards produces a fit that
converges cleanly to the wrong constants. Two of the three can be checked against
the data rather than trusted:

- **Reflectance geometry**, front-surface or total. A film whose index exceeds
  the substrate's cannot make the *total* reflectance fall below the bare
  substrate's own value, about 8% for glass: at a half-wave point the film is an
  absentee layer and reflects exactly like bare glass, and at a quarter-wave
  point it reflects more. A measured curve that dips below 8% is therefore a
  front-surface measurement whatever the instrument called it. The tab warns when
  the setting and the data disagree.
- **Transmittance reference**, absolute or referenced to a bare substrate slide.
  At a half-wave point the film can only cost its own absorption, a few percent
  for a transparent conductor. If reading the curve as substrate-referenced
  implies a much larger cost there, it is absolute.
- **Illuminated face.** Transmittance is the same from either side.
  Reflectance is not, once the film absorbs.

**The reflectance calibration factor** is a diagnostic, off by default. A
reflectance that reads uniformly low is indistinguishable from a film with a low
refractive index, and the fit will happily lower n and raise the thickness to
compensate, producing an excellent-looking fit that is wrong in both. Turning the
factor on and seeing it return near 1.0 is evidence the reflectance is sound.
Seeing it return far from 1.0 says the instrument, not the film, is what
disagrees. It is not a correction to apply and forget: a free multiplier on one
of two measurements can absorb real signal, so a value far from 1.0 is a reason
to re-measure.

**Coherence length**, in the row of the Gaussian thickness spread. A
spectrophotometer reports each wavelength as a band set by its slit, and a band
of width Δλ has a coherence length L_c = λ²/Δλ: a 2 nm band at 550 nm is about
150 µm. With the box ticked, R and T are averaged over that band at every
wavelength, which is what partially coherent light does to a film's fringes. The
fringes fade once the round trip 2nd is a fair fraction of L_c, so for a film
under a micrometer it changes nothing, and for one tens of micrometers thick it
decides whether the model has fringes at all. Where the band holds about ten
fringes the film is solved as fully incoherent, which is that limit exactly. It
is a property of the instrument, set from its bandwidth and never fitted.

**Thickness.** With it free, the fit determines n·d well and splits it into n and
d using the reflectance amplitude, which is the weaker handle. If the thickness
has been measured independently, fix it: fitting a quantity you already measured
is the first thing a referee will ask about. When the two disagree, the round-trip
validation below is what tells you the disagreement is real rather than a fitting
artifact.

**Read the band residuals first.** They sit beside the result rather than behind
a button, because a fit that is good everywhere except one band is saying
something specific about that band, while one that is uniformly mediocre means
the model is too small or the sample is not a single uniform film. Neither is
visible in the R and T curves themselves, where both look fine.

**What the substrate choice is worth.** Substituting one glass for another moves
the fitted thickness by about 2 nm and leaves roughly 0.7 pp of residual, which is
the same size as the gap between competing published datasets for the film. Pick
the slide actually used.

**Validation.** `tests/validate_nk_extract.py` builds R and T from a known model
at a known thickness and checks that both come back, through each of the three
measurement conventions. On clean data n and k return to machine precision and
the thickness to 0.00 nm; with 0.2 pp of noise, the level a real integrating
sphere delivers, the thickness returns to within 0.06 nm. `tests/validate_
oscillator.py` checks the closed-form Tauc-Lorentz ε₁ against a numerical
Kramers-Kronig transform of its own ε₂, which agree to 5×10⁻⁶.

### 5.2 Kramers-Kronig

Computes one optical constant from the other:

![The measured n against the n the transform implies from k alone. The gap between them is what the consistency grade reports.](figure:kk)

```
n(ω) − 1 = (2/π) P ∫₀^∞ ω′k(ω′)/(ω′² − ω²) dω′
k(ω)     = −(2ω/π) P ∫₀^∞ (n(ω′) − 1)/(ω′² − ω²) dω′
```

The principal value is evaluated by singularity subtraction: the integrand minus
its value at the pole is regular and integrated by trapezoid, the removable
singularity is filled with the limit h′(ω)/2ω, and the subtracted term is added
back in closed form.

### Direction matters

k → n is well conditioned; n → k is not. Against a Lorentz oscillator with
closed-form constants over the same window, mean errors are 5×10⁻⁴ and 3×10⁻²
respectively, about two orders of magnitude apart. The ω′k(ω′) weighting
suppresses the missing far-infrared contribution; the (n−1) integrand does not.
Use n → k as a sanity check, not to generate database values.

### Anchoring, which you almost always need

The exact relations integrate from 0 to ∞. Over a 325 to 1000 nm window the
missing spectral weight is most of the integral, so the plain transform returns
values near n = 1 for materials whose real index is 2 or more. The singly-
subtractive form fixes this:

```
n(ω) − n(ω₁) = (2/π)(ω² − ω₁²) P ∫ ω′k(ω′) dω′ / [(ω′² − ω²)(ω′² − ω₁²)]
```

which by partial fractions is the plain result rigidly shifted through one known
index. One independently known n at a transparent wavelength is enough. Anchoring
cuts the residual against tabulated values by 4 to 10 times.

### Consistency check

With a database material as input, the tabulated value of the computed constant
is overlaid and the residual reported, both over the full window and over the
central 80%. Residuals peak at the window edges for every material, which is
where the unmeasured spectrum contributes most, so **judge by the central
value**. A large central residual means the n and k in that file are not
Kramers-Kronig consistent, and every R, T and Tf computed from it inherits the
error.

### Feeding results back

"Add to stack materials" registers the computed pair as a selectable layer
immediately, on its own wavelength grid. "Save materials database as" writes
everything, including runtime additions, in the paired `<Name>_n`/`<Name>_k`
layout the loader reads. Naming that file `nk_data.xlsx` next to the executable
makes it load automatically at startup, in preference to the bundled default.

A Kramers-Kronig result is always slightly narrower than its input, because edge
points are trimmed where truncation error is worst. Outside its own range a
material is clamped to its edge values, so keep the computation range inside the
overlap; the tool warns when it would not be.

---

## 6. Consistency

Runs every self-test the tool can perform and reports them together, failures
first. It computes no physics of its own: it reads results the other tabs already
produced and grades them. That is deliberate, because a check that re-derived a
number could disagree with the tab that reported it and there would be no way to
tell which was right.

Press **Run all checks** after computing a stack, and again after running an IQE
analysis. Anything whose input is missing is reported as `n/a` rather than passed.

The check that k keeps falling below the gap reads the absorber's measured range only. Its message names the material and says what the limit means: a constant stretch longer than 20 nm fails, because a real band tail changes k by at least 1.7% per nm. A failure tells you to end the IQE analysis range there or choose another dataset for the absorber.

### Why this tab exists

Almost every wrong number this tool has produced came from a wrong input, not a
wrong fit. A layer missing from the stack, optical constants describing a
different bandgap, a padded column in the materials workbook: none of those make a
fit fail. They make it converge and return something plausible. The checks below
are chosen to catch that class of problem, and each one is validated by injecting
the fault it claims to catch and confirming it fires (`tests/validate_checks.py`).

### Two kinds of check

**Hard checks** violate a conservation law or a definition, so a failure means
something is definitely wrong: absorptance outside [0, 1], EQE larger than the
light the model says the absorber absorbed, energy not conserved.

**Soft checks** compare a number against a threshold that is a judgement, not a
law: a fit R² below 0.95, a 30 meV bandgap mismatch. A warning there means look,
not that the result is void.

Every check states its threshold in the Detail column and what to do about it in
the pane below. Select a row to read it.

### What is checked

| Group | Check | Fails when |
|---|---|---|
| Optical model | Energy conservation | \|R+T+ΣA−1\| above 2% |
| Optical model | No negative layer absorptance | any layer below 0 |
| Optical model | R, T inside [0, 1] | R+T above 1 |
| Optical model | Tf inside [0, 1] | truncated-stack R reaches 1 |
| Measurement vs model | **EQE ≤ modeled A of the absorber** | above 2% of points violate it |
| Measurement vs model | Absorbed fraction stays positive | above 2% of points at or below 0 |
| Measurement vs model | Measured R+T ≤ 1 | above 1% of points exceed it |
| Measurement vs model | IQE ≤ 1 | above 5% of points exceed it |
| Measurement vs model | Modeled R matches measured R | RMSE above 0.05 |
| Measurement vs model | Energy conservation of this device's own solve | worst error above 2% |
| Measurement vs model | Thickness fit stopped on a minimum, not on a bracket | a fitted thickness rests on a bracket |
| Collection fits | fc(0) inside [0, 1] | outside |
| Collection fits | fc(0) determined by data, not window choice | systematic spread above 0.15 |
| Collection fits | fc′(0) negative | positive |
| Collection fits | Strong-fit quality | R² below 0.85 |
| Collection fits | ⟨fc⟩ ≤ 1 | above 1.05 |
| Collection fits | Urbach energy plausible | outside 5 to 200 meV |
| Collection fits | fc(0) stays below 1 within its error bar | fc(0) plus its total error exceeds 1 |
| Collection fits | Fit reported a problem | the fit returned a warning of its own |
| Optical constants | Measured gap matches tabulated n,k | mismatch above 50 meV |
| Optical constants | Tabulated k keeps falling below the gap | constant over more than 20 nm |
| Optical constants | Kramers-Kronig consistency | central RMSE above 0.25 |
| Optical constants | Sub-gap absorption is not a floor | a layer's dataset floors below its own edge |
| Optical constants | Optical constants cover the computed range | a layer's n,k is clamped past the end of its own data |
| Optical constants | The spectrum covers the computed range | the illuminant stops inside the computed range |
| Photocurrent budget | Budget closes | residual above 1% of incident |
| Build and data | Bundled data matches this build | a bundled file's hash differs from the one recorded at build time |

### The one that matters most

**EQE ≤ modeled absorptance of the absorber.** A device cannot collect more
electrons than the absorber absorbed photons, so measured EQE above the modeled
A of the active layer is proof that the optical model is wrong, independently of
every fit downstream. It is the only check that tests the stack architecture
itself, and it is what fires when a layer is missing, mislabelled, or given the
wrong optical constants.

Fix it before quoting fc(0), A_par or the loss budget, because all three come out
of the same solve. Points below EQE = 0.05 are excluded: past the absorption edge
the ratio is noise divided by noise.

### Two thresholds that are deliberately not the ones used elsewhere

The **Urbach bounds here are 5 to 200 meV**, not the 10 to 40 meV of the traffic
light on the IQE tab. The narrow window is a perovskite expectation and does not
belong in a check meant to be material agnostic. Outside 5 to 200 meV, though, no
band tail of any material is being measured and the fit has latched onto something
else, which is a statement about the fit rather than about the material.

The **sub-gap k test looks for the flat run itself** rather than comparing k
across a fixed window. A padded column holds one value, and finding where that
starts is what tells you where to trim. A fixed window is easy to fool: on the
bundled absorber the padding starts at 850 nm, so a window from the gap edge to
100 nm past it straddles the transition, sees a factor of 97 and passes, while the
region the weak fit actually reads is entirely constant.

The threshold comes from the physics of a band tail. With k ∝ exp(−(Eg−E)/E_U),
the relative change of k per nanometer is |dE/dλ|/E_U, which near 850 nm is about
7% per nm for a 25 meV tail and still 1.7% per nm for an unusually broad 100 meV
one. Below 0.1% per nm is therefore not a tail of any width.

### Export

**Export report** writes the whole thing as plain text, including the checks that
passed and the thresholds each was graded against, so a result can be archived
with the evidence that it was checked.

---

## Exporting data

Every "Export..." button opens the same dialog: tick the columns, choose the
independent variable and the step, and write a `.txt` (tab separated) or `.csv`
(comma separated, UTF-8 with a BOM so Excel reads the superscripts).

### Column names

Two kinds of bracket, and the rule is mechanical:

| Bracket | Means | Example |
|---|---|---|
| round | what the quantity depends on | `Total reflectance (λ)` |
| square | what the quantity is measured in | `Absorption coefficient (λ) [cm⁻¹]` |

The variable goes immediately after the quantity and before any unit. The first
column is the variable itself, `Wavelength [nm]` or `Photon energy [eV]`.

Quantities that exist once per stack are named by their **role**, not by the
material currently filling it: "reaching the absorber", not "reaching MAPIK". A
role name means the same thing in every stack, so the same column lines up across
exports from different devices and does not silently rename itself when the active
layer changes. Which material that was is recorded in the file header. Per-layer
columns are the exception and do name the material, since a layer index alone says
nothing.

### Wavelength or photon energy

```
E = hc/λ,   hc = 1239.841984 eV·nm
```

Switching to energy re-sorts the rows ascending in energy, which reverses them,
and renames every column from `(λ)` to `(E)`. Nothing else changes: the same
values, indexed differently. The option is offered only where it means something,
so the fC(x) export, whose variable is a position inside the absorber, does not
show it.

### Step

By default the file is written on the grid the data was computed on, which for a
measurement is its own instrument grid and may not be uniform. Tick "Resample to a
uniform step" to write it on a fixed step instead, by linear interpolation. That
is what lets two measurements taken on different grids be compared row by row, and
what most plotting programs want.

The step cannot be set finer than the computed grid. Interpolating below it does
not recover detail, it invents it. Resampling is always recorded in the file
header, with the original and final point counts, so a resampled file cannot be
mistaken for raw output.

### Header

Everything above the column names is a `#` comment line recording what produced
the file: the stack with its thicknesses, which layer was the absorber, the
wavelength range, the slab and roughness treatment, the materials file, and for an
IQE export the device, the IQE method, the fitted thicknesses with any that were
pinned on a bracket, Eg,PV and fC(0) with its error bar.

---

## Publication report

**Publication...** in the toolbar writes a Word document with what a
methods section and its supporting information need, so none of it has to be
copied out of the tabs by hand. A dialog lists the parts that can contribute and
ticks the ones that hold a result; a part with nothing to report yet is grayed
out and says why.

| Part | What it reports |
|---|---|
| Software and method | Version, and the method paper, cited |
| Optical stack | Every layer with its dataset, thickness and treatment, the wavelength grid, illumination, roughness and thickness spread |
| Optical constants and their sources | Each dataset's publication with its DOI as a link, how its provenance was checked, its Kramers-Kronig and sub-gap grades and its range |
| Solar operation results | The photocurrents, including Jsc,EQE when fC(x) is calculated, and the photocurrent absorbed in each layer |
| Fit R / T | The fitted thicknesses, the cost, and any parameter that stopped on its bracket |
| IQE analysis | Per device, fC(0) with its statistical and systematic errors, fC'(0), the average collection efficiency, the Urbach energy and the fit windows, and whether they were shared |
| Collection model fC(x) | The model and its equation, each parameter with its error and whether it was fitted, and the wavelength window of the fit |
| n,k tools, Kramers-Kronig, SEM | The oscillator fit, the transform, and the traced interfaces, when used |

Options add the figures as they are on screen (redrawn in the light theme for
print), each dataset's full provenance note, and a draft methods paragraph with
the reference numbers in place. The draft is a starting point to edit, not text
to paste unread.

References are numbered in order of first citation. Beside the `.docx` the
report can write the same references as BibTeX (`.bib`), RIS (`.ris`) and a
plain list of DOIs (`_DOIs.txt`): Zotero's "Add Item by Identifier", Mendeley and
EndNote all take a DOI and fetch the full record themselves, which is more
reliable than any record this program could write.

"Consistency checks" runs the checks when the report is written and lists every warning and failure with what it found and what to change, and how many checks passed.

## 7. About

Authors, institutions, how to cite, and the environment report.

**Citation.** The collection analysis and the fC(x) models implement:

> Taretto, K.; Heffner, H.; Bautista-Quijano, J. R.; Córdoba, M.; Olguín, E.;
> Bou, A.; Du, Y.; Rivkin, B.; Vaynzof, Y. Simple Detection of Imperfect Charge
> Extraction at Contacts – Application to Perovskite Solar Cells.
> *Adv. Energy Mater.* **2025**, *15* (48), e04734.
> https://doi.org/10.1002/aenm.202504734

Cite it for fC(0), fC'(0), the Urbach extraction and the fC(x) models. The
transfer matrix implementation and the Tf correction are this tool's own and need
no separate citation. "Copy the citation" puts the reference on the clipboard in
ACS style.

**Logos.** The tab reads them from a `logos/` folder next to the executable,
falling back to the copy bundled inside it. The file name does not have to be
exact: any image containing "ifw" or "leibniz" is taken as the IFW logo, and any
containing "probien", "unco" or "comahue" as the Comahue one (shown as
Universidad Nacional del Comahue, PROBIEN CONICET institute, with the
PROBIEN logo), so a download works under the
name the institution gave it. The preferred name (`uncomahue_probien` for
Comahue) is looked for in both places before any keyword, so an old logo left in
a `logos/` folder does not hide a newer one bundled in the build. `.png`, `.jpg`, `.jpeg`, `.svg`, `.svgz` and
`.webp` are accepted. Aspect ratio does not matter: both are scaled into a common
box, so a wide wordmark and a square emblem end up the same visual weight. Until
a file is present the tab shows a placeholder naming what it wants.

They are loaded rather than embedded on purpose. A logo is the institution's
trademark, and the application should not carry a copy it was not handed.

**Environment report.** Version and build, data integrity, Python, NumPy,
SciPy, Matplotlib and openpyxl versions, and the materials workbook in use (its
file name, material count and wavelength coverage). It leaves out
what does not change a number: the folder the program runs from, the logo files,
the theme and the Qt version. "Copy this report" puts it on the clipboard.

This is worth using. Most of what makes a result hard to reconstruct a year later
is not the physics but the context: which executable, which materials file,
whether the optical constants were the bundled ones or a workbook dropped beside
the exe. Paste the report next to any number you keep.

---

## Distribution: what this does and does not prevent

### Can someone rebuild this program from the .exe?

**Yes.**

A PyInstaller executable is a normal program with a compressed archive appended to
it. The archive has a locatable marker, and public tools extract the whole thing
in seconds: every module as Python bytecode, plus every bundled data file as
itself. Function names, class names, and the structure of the program survive
intact, because the bytecode needs them to run.

Two consequences follow specifically for this tool:

- `DOCUMENTATION.md` is bundled as a readable file, because the Documentation tab
  displays it. It is 50 kB describing the entire method, equations included. A
  competent person could rebuild a working equivalent from that document alone,
  without touching the bytecode at all.
- Everything in the Consistency tab and the changelog documents not just what the
  tool does but why each choice was made, which is the expensive part to redo.

### What is implemented

Three things, none of which is copy protection, all of which are useful:

| Measure | What it achieves |
|---|---|
| `LICENSE.txt` | States the terms. Copyright, permitted use, citation requirement, no warranty |
| Build stamping | Every build carries an id, a UTC time and an optional licensee, in the About tab and in every exported file header |
| Integrity manifest | Every bundled data file is hashed at build time and checked at run time |
| Docstrings stripped | `optimize=2` removes the explanatory text from the frozen bytecode |

Build for a specific recipient by setting the licensee first:

```bash
set TMM_LICENSEE=A. Colleague, TU Dresden && pyinstaller build_v3.spec
```

That name is then stamped into the About tab and into the header of every file
that copy exports, so a spreadsheet that appears somewhere unexpected can be
traced back.

### Why there is no license key

A license check, an expiry date, an activation code and an anti-debug trap all
share one property: **the check and the secret both live on the user's machine**.
Whoever holds the executable can find the branch that decides yes or no, and
change it. This is not a limitation of a particular implementation; it is what
happens when the verifier is in the hands of the person it is meant to constrain.

Adding one would buy hours against a determined person, and would cost you real
things: a colleague locked out mid-analysis, a result that cannot be reproduced
after a license lapses, and a false sense that the software is protected when it
is not. The integrity manifest is honest about this too: its hashes sit inside the
same binary they protect, so they detect accidental and casual modification, not
deliberate tampering.

### What actually protects the work

- **The license terms**, which make unauthorised use actionable rather than
  merely difficult. For academic software this is the effective instrument.
- **Publication**, which the method already has: *Adv. Energy Mater.* **2025**,
  *15* (48), e04734. Priority is established by the paper, not by the binary.
  Note the corollary: the physics is already public, so what secrecy around the
  executable protects is the implementation, not the science.
- **Not distributing it**, where that is an option. Nothing extracted from a copy
  you did not hand out.
- **Compiling to machine code** if you need a higher bar. Building with Nuitka
  instead of PyInstaller produces compiled C rather than Python bytecode, which
  moves the task from "extract and read" to "disassemble". It is a real increase
  in effort, not an impossibility, and it is a larger change to the build than
  anything above.

### Before distributing at all

Work carried out at an institution is usually subject to that institution's
intellectual property rules. Confirm the position with **IFW Dresden** and with
**Universidad Nacional del Comahue** before giving the executable to anyone
outside your own group. That question is prior to every technical measure on this
page, and the copyright notice as written names the two authors, which may not be
the whole picture.

---

## Material sources and how to cite them

Every optical constant in the workbook is somebody's measurement, and a published
result computed from them owes those measurements a citation. **Sources...** in
the toolbar is where to get one.

**Attributions were made by matching numbers.** Each material was
compared against the refractiveindex.info catalog over the range the two share,
and a citation is recorded only where the values agree. The column names do hint
at authors, and those hints turned out to be right wherever a match exists, but a
hint is not a reference: citing a paper because a column name resembles an
author's puts an unverifiable entry in someone's bibliography.

The status column says how strong the attribution is:

| status | meaning |
|---|---|
| `exact` | identical to the published values, to floating-point round-off |
| `3dp`, `2dp` | the published values rounded to three or two decimals. Same data, fewer digits |
| `close` | consistent, but not provably the same file. Cite with care |
| `declared` | stated by whoever assembled the workbook, with a DOI; testimony rather than a numerical proof |
| `communicated` | proven against a catalog entry whose numbers came from the authors by private communication |
| `derived` | one of n and k computed from the other by this application, so the pair cannot test each other |
| `assumed` | a stated constant, not a measurement (Meo2PACZ, n = 1.8 and k = 0) |
| `unverified` | no match found. The note may say what the name hints at; do not cite on that basis |

Of the 685 bundled materials, 260 are verified (255 exact, five to two or three
decimals), 269 close, 146 declared, five communicated, two derived and one assumed.
683 carry a DOI. The two without one are air, n = 1 and k = 0 by definition, and the
Pilkington Optiwhite glass, tabulated from its source's own table. Columns that named
no source at all were removed rather than shipped unattributed. A material with a
source **is
named after it**: `AgC` is now `Ag (A. Ciesielski 2017)`. A stack therefore names
its sources on sight. Two were established to floating-point equality and had not
been recorded anywhere before: the ITO is the Minenkov ITO-on-glass dataset and
the silver is Ciesielski et al.

**The old names still work.** A name is a key, not a label, so saved projects and
existing scripts keep resolving through an alias table. A workbook that still uses
an old spelling takes precedence over the alias, so opening an older file never
silently redirects to a different dataset.

A match must agree in **both** n and k. An earlier version classified on the
refractive index alone and attributed `PEDOTCh` to Chen et al.; its n does match at
two decimals but its k differs by 24% of the k range, so it is a different sample
and carries no citation.


**Exports carry the references.** The header of every exported file lists the
distinct sources for the materials that stack actually used, deduplicated by DOI,
followed by a line naming the materials that have none. Only citable
attributions are written: verified, close, declared and communicated.

**BibTeX export is DOI-only** by design, with the free-text reference as a
comment. Splitting a citation string into BibTeX fields by pattern is how a
reference list acquires wrong authors; resolve the DOI in a reference manager
instead.

A workbook with no Sources sheet is normal. Anything you assemble yourself will
lack one, and every material in it is reported as unverified rather than the file
being rejected.

---

## Materials database

An `.xlsx` with a wavelength column followed by paired `<Name>_n` and
`<Name>_k` columns. Interpolation is linear, and out-of-range wavelengths are
clamped to the edge values rather than extrapolated.

Materials added at runtime (Kramers-Kronig results, bandgap-shifted absorbers)
carry their own wavelength grid and are interpolated per material.

The front layer is treated incoherently if its material is one of the window
materials, so material naming is functional, not cosmetic.

---

## Validation

Each script is runnable directly and prints what it checked.

| Script | Checks |
|---|---|
| `tests/validate_stack.py` | energy conservation; model R against a measured RS |
| `tests/validate_fit.py` | thickness fit convergence and RMSE improvement |
| `tests/validate_collection.py` | full EQE → Tf → IQE → fc(0) chain on real logs |
| `tests/validate_kk.py` | Lorentz benchmark; KK consistency of every material |
| `tests/validate_fc.py` | every reduction and limit among equations 15 to 25 |
| `tests/validate_back_slab.py` | incoherent exit slab: energy, limits, fringe suppression |
| `tests/validate_incoherent_layers.py` | incoherent layers inside the stack: against Kurt Taretto's code, phase averaging, energy |
| `tests/validate_incoherent_gui.py` | the Incoh. column, and the fC tab's IQE with no measurement |
| `tests/validate_zero_bands.py` | no k = 0 band left, fills inside their sources' resolution, grades on measured values |
| `tests/validate_landscape_loss.py` | landscape degeneracy detection; loss-budget closure |

Linear-range selection is shared, in `src/tmm/fitutils.py`, and offers two
criteria because the fits need different ones.

The default, used by the collection and Urbach fits, is the **residual standard
error**: among windows statistically indistinguishable from the best by an F test
on the variance ratio, the longest wins. R² is not comparable across windows of
different span, so maximizing it silently means preferring the widest one.

The Tauc fit uses **R² instead**, taking the longest window within 0.001 of the
best. The argument above does not transfer to a y axis that spans decades: the
residual standard error is in the units of y, and (αE)² crosses four or five
decades over an absorption edge, so it always prefers a flat piece of sub-gap
tail to the edge itself. R² is scale free. It needs the length rule alongside it,
since on a smooth densely sampled curve any minimum-length window scores a
spurious 1.0000.

`best_linear_window`'s `search` argument bounds where a window may **start**, not
where it must end; its length is bounded by `max_points`.

---

## Known data issues

- **`FAPI_K` is padded below 850 nm.** Its k is held at a constant 4.367e-04 from
  850 to 1000 nm rather than continuing to fall, so α stops changing there while
  the EQE keeps dropping. Any fit reading that region is fitting a constant, and
  the weak-absorption result from it is meaningless. End the analysis range at
  850 nm, or replace the column. The Consistency tab detects this and names the
  wavelength.
- **`PCBM2` and `PCBM` are different datasets, not a rename.** The workbook
  carries both, and they differ by up to 0.053 in n and 0.019 in k. Pick one
  deliberately and record which, because a stack silently switched between them
  will shift its results.
- **`PCBM` and `C60` are flat-held above 850 nm**, the same clamped
  extrapolation described for `ITOM` below. Analyses ending at 850 nm are
  unaffected.
- **`ITOM` is flat-held above 850 nm.** Its n stays at 1.48019 and its k at
  0.03606, constant, from 851 to 1000 nm. That is a clamped extrapolation rather
  than data: below 851 nm the column matches the Minenkov ITO-on-glass dataset
  exactly, and that dataset keeps falling to n = 1.216 and k = 0.0713 at 1000 nm.
  Any analysis running past 850 nm with an `ITOM` layer is using invented
  constants there. Analyses ending at 850 nm are unaffected.
- **`ITOM` has the largest Kramers-Kronig residual among the non-metals** and it
  is not concentrated at the window edges. Part of this is the flat tail above.
  The rest may be genuine truncation, since ITO's free-carrier absorption extends
  well past 1000 nm and its Drude contribution to n is broad, but it is worth
  checking against nk data reaching past the plasma edge.
- **No published ITO in this workbook describes a commercial ITO-on-glass
  electrode between 330 and 400 nm.** Measured front-surface reflectance of one
  such film peaks at 11.7% near 370 nm; every bundled dataset predicts 21 to 23%
  at the same wavelength and thickness. The discrepancy is in n, not k, since the
  transmittance agrees to a few pp while the reflectance is biased by +10.5 pp.
  Use section 5.1 to fit the electrode actually in the device. This band is where
  impossible EQE points concentrate when they appear at all.
